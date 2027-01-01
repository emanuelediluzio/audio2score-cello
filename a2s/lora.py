"""Adapt the encoder too: LoRA on every attention and feed-forward layer + the melody head, on ORCHSET with whole compositions held out.
Self-contained, made for a 2-GPU machine: python lora.py  -> OUT/f{0..3}.npz (posteriors of the held-out excerpts, 7 transpositions), OUT/all.safetensors (trained on everything)"""
import json, math, os, re, subprocess, sys, time, zipfile
from pathlib import Path
OUT = Path(os.environ.get("OUT", "/kaggle/working")); TMP = Path(os.environ.get("TMPD", "/tmp/a2s")); SR, T, SH = 24000, 300, (-5, -3, -1, 0, 2, 4, 6); STEPS, BS = int(os.environ.get("STEPS", 400)), int(os.environ.get("BS", 8)); RANK = 16
COMMIT = "edb9e7562be134aac92d1eadf5bfe868453d9386"; HF = "https://huggingface.co/anime-song/SheetSage2-Refined/resolve/main"


def setup():
    TMP.mkdir(parents=True, exist_ok=True); get = lambda u, f: f.exists() or subprocess.run(["curl", "-fsSL", "--retry", "8", "--retry-all-errors", "--retry-delay", "20", u, "-o", str(f)], check=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", f"git+https://github.com/anime-song/SheetSage2-Refined@{COMMIT}", "soundfile", "safetensors"], check=True)
    get(f"{HF}/heads/melody-m4.safetensors", TMP / "head.safetensors"); get(f"{HF}/sheetsage2/model.safetensors", TMP / "encoder.safetensors"); get("https://zenodo.org/api/records/1289786/files/Orchset_dataset_0.zip/content", TMP / "orchset.zip")
    if not (TMP / "Orchset").exists(): zipfile.ZipFile(TMP / "orchset.zip").extractall(TMP)


def work(n): m = re.match(r".*?-(S\d+|Scheherazade|PeerGynt|PicturesExhibition)", n); return m[0] if m else re.sub(r"-ex\d+$", "", n)


def train(fold, dev):
    import numpy as np, torch, torch.nn as nn, torch.nn.functional as F, soundfile as sf, torchaudio
    from safetensors.torch import save_file; from sheetsage2_refined.beats import load_encoder; from sheetsage2_refined.heads import load_head, LINE
    cuda = dev.startswith("cuda"); torch.manual_seed(0); rng = np.random.default_rng(0); D = TMP / "Orchset"; names = sorted(p.stem for p in (D / "GT").glob("*.mel")); ws = sorted({work(n) for n in names}); np.random.default_rng(0).shuffle(ws); fd = {n: ws.index(work(n)) % 4 for n in names}
    wav, lab = {}, {}
    for n in names:
        x, sr = sf.read(D / f"audio/mono/{n}.wav", dtype="float32", always_2d=True); wav[n] = torchaudio.functional.resample(torch.from_numpy(x.mean(1)), sr, SR); a = np.loadtxt(D / f"GT/{n}.mel"); lab[n] = np.where(a[:, 1] > 0, np.round(69 + 12 * np.log2(np.maximum(a[:, 1], 1) / 440)), 0).astype(int)
    tune = lambda x, sh: x if sh == 0 else torchaudio.functional.resample(x, round(SR * 2 ** (sh / 12) / 10) * 10, SR)

    class Lora(nn.Module):
        on = True
        def __init__(s, base): super().__init__(); s.base = base; s.a = nn.Parameter(torch.randn(RANK, base.in_features) / math.sqrt(base.in_features)); s.b = nn.Parameter(torch.zeros(base.out_features, RANK)); s.drop = nn.Dropout(.05)
        def forward(s, x): y = s.base(x); return y + F.linear(F.linear(s.drop(x).to(s.a.dtype), s.a), s.b).to(y.dtype) if Lora.on else y
    enc = load_encoder(TMP / "encoder.safetensors", "cpu")
    if cuda: enc.half(); enc.frontend.float()
    for l in enc.layers:
        for m, ks in ((l.attn, ("q", "k", "v", "out")), (l.ffn1, ("fc1", "fc2")), (l.ffn2, ("fc1", "fc2"))):
            for k in ks: setattr(m, k, Lora(getattr(m, k)))
    enc.to(dev); head = load_head(TMP / "head.safetensors", "cpu").to(dev); ref = load_head(TMP / "head.safetensors", "cpu").to(dev); hp = [p for m in (head.inp, head.convs, head.rnn, head.line) for p in m.parameters()] + [head.mix]; h0 = [p.detach().clone() for p in hp]; lp = [p for n, p in enc.named_parameters() if n.endswith((".a", ".b"))]
    for p in hp + lp: p.requires_grad_(True)
    amp = lambda: torch.autocast("cuda", torch.float16, enabled=cuda)

    def run(h, w):
        with amp(): st = enc(w)
        st = [s.float() for s in st]; x = h.norm(sum(a * s for a, s in zip(torch.softmax(h.mix, -1), st))); x = F.gelu(h.inp(x))
        for c in h.convs: x = x + F.gelu(c(x.transpose(1, 2)).transpose(1, 2))
        l = h.line(h.rnn(x)[0]); return l[..., : LINE["melody_pitch"]], l[..., -3], l[..., -2]
    tr = [n for n in names if fd[n] != fold]; W = sorted({work(n) for n in tr}); opt = torch.optim.AdamW([dict(params=lp, lr=2e-4, weight_decay=.01), dict(params=hp, lr=1e-4, weight_decay=0)]); sch = torch.optim.lr_scheduler.OneCycleLR(opt, [2e-4, 1e-4], STEPS, pct_start=.1); sc = torch.amp.GradScaler("cuda", enabled=cuda); t0 = time.time()
    for st in range(1, STEPS + 1):
        X, Y, M = [], [], []
        for _ in range(BS):
            n = tr[rng.integers(len(tr))] if rng.random() < .5 else (lambda c: c[rng.integers(len(c))])([m for m in tr if work(m) == W[rng.integers(len(W))]] or tr)  # excerpts and compositions both get a say
            sh = int(rng.integers(-6, 7)); r = round(SR * 2 ** (sh / 12) / 10) * 10 / SR; x = tune(wav[n], sh); N = int(len(x) / 960); s = int(rng.integers(0, max(1, N - T + 1))); c = np.minimum(((s + np.arange(T) + .5) / 25 * r * 100).astype(int), 10 ** 9); ok = (c < len(lab[n])) & (s + np.arange(T) < N); q = lab[n][np.minimum(c, len(lab[n]) - 1)]; q = np.where((q > 0) & (q + sh >= 21) & (q + sh <= 108), q + sh - 20, 0)
            x = x[s * 960 : (s + T) * 960]; x = F.pad(x, (0, T * 960 - len(x))) * float(10 ** rng.uniform(-.6, .15)); X.append(x); Y.append(q); M.append(ok)
        x = torch.stack(X).to(dev); y = torch.from_numpy(np.stack(Y)).to(dev); m = torch.from_numpy(np.stack(M)).float().to(dev)
        with torch.no_grad(): Lora.on = False; enc.eval(); on0 = torch.sigmoid(run(ref, x)[1]); Lora.on = True
        enc.train(); head.train(); p, on, _ = run(head, x); k = min(p.shape[1], T); ce = (F.cross_entropy(p[:, :k].transpose(1, 2), y[:, :k], reduction="none", label_smoothing=.02) * m[:, :k]).sum() / m[:, :k].sum(); bo = (F.binary_cross_entropy_with_logits(on[:, :k], on0[:, :k], reduction="none") * m[:, :k]).sum() / m[:, :k].sum()  # ORCHSET has no onsets: keep those of the released model
        L = ce + 2 * bo + 1e-3 * sum(((a - b) ** 2).sum() for a, b in zip(hp, h0)); sc.scale(L).backward(); sc.unscale_(opt); nn.utils.clip_grad_norm_(hp + lp, 1.0); sc.step(opt); sc.update(); opt.zero_grad(); sch.step()
        if st % 20 == 0 or st == STEPS: print(f"fold {fold} step {st} ce {ce.item():.3f} onset {bo.item():.3f} {time.time()-t0:.0f}s", flush=True)
    enc.eval(); head.eval(); S = {}; te = [n for n in names if fd[n] == fold] if fold >= 0 else names[: int(os.environ.get("CHECK", 4))]
    with torch.no_grad():
        for n in te:
            for sh in SH:
                x = tune(wav[n], sh); p, on, off = (v[0].cpu() for v in run(head, x[None].to(dev))); k = max(1, round(len(x) / 960)); S[f"{n}__{sh}"] = torch.cat([torch.softmax(p, -1), torch.sigmoid(on)[:, None], off[:, None]], 1)[:k].half().numpy()
    np.savez_compressed(OUT / f"{'all' if fold < 0 else f'f{fold}'}.npz", **S)
    if fold < 0: save_file({"enc." + n: p.detach().half().cpu().contiguous() for n, p in enc.named_parameters() if n.endswith((".a", ".b"))} | {"head." + n: p.detach().cpu().contiguous() for n, p in head.state_dict().items()}, OUT / "all.safetensors")
    print("done fold", fold, f"{time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 1: [train(int(k), sys.argv[1]) for k in sys.argv[2:]]; sys.exit()
    setup(); import torch; g = max(1, torch.cuda.device_count()); print("gpus", g, torch.cuda.get_device_name(0), flush=True); J = [["0", "2", "-1"], ["1", "3"]] if g > 1 else [["0", "1", "2", "3", "-1"]]
    P = [subprocess.Popen([sys.executable, __file__, f"cuda:{i}", *j]) for i, j in enumerate(J)]; sys.exit(max(p.wait() for p in P))
