"""Exact pitch of the melody, 100 times a second. The melody model answers in semitones, 25 times a second; a voice glides and vibrates, and even perfect semitones
reach 80.5% on the sung half of ADC2004 and MIREX05. This small network reads the exact pitch in the spectrum, near the melody that the large model hears.

  python -m a2s.follow prepare DATA ITEMS        spectra, exact pitch and the melody model's posteriors of the pieces made by a2s.new_data (songs, MedleyDB)
  python -m a2s.follow train   ITEMS OUT [STEPS] trains without fold 0, reports on it; fold -1 in OUT's name trains on everything
  python -m a2s.follow public  MODEL DIR         ADC2004 and MIREX05 (DIR as in a2s.melody_sets)
"""
import json, sys, time
from pathlib import Path
import numpy as np

SR, HOP, BINS, SPEC = 24000, 240, 440, 515                      # five bins per semitone from A0: bin b = MIDI 21 + b / 5
HARM = (-60, 0, 60, 95, 120, 139, 155)                          # half the frequency, itself, and its harmonics up to the sixth, in bins


def spectrum(y):
    """constant-Q magnitudes in dB, 0-255"""
    import librosa
    C = np.abs(librosa.cqt(y, sr=SR, hop_length=HOP, fmin=27.5, n_bins=SPEC, bins_per_octave=60, filter_scale=.6)); D = 20 * np.log10(C + 1e-7); return np.clip((D - D.max() + 80) * 255 / 80, 0, 255).astype(np.uint8).T


def coarse(p):
    """posterior (time at 25 Hz, silence + 88 semitones) -> log-probability at 100 Hz on the fine bins, and of silence"""
    l = np.log(np.maximum(p, 1e-4)); x = np.arange(BINS) / 5; i = np.minimum(x.astype(int), 86); w = x - i; f = (1 - w) * l[:, 1 + i] + w * l[:, 2 + i]
    t = np.clip((np.arange(len(l) * 4) + .5) / 4 - .5, 0, len(l) - 1); a = t.astype(int); b = np.minimum(a + 1, len(l) - 1); v = (t - a)[:, None]; return ((1 - v) * f[a] + v * f[b]).astype(np.float32), ((1 - v) * l[a, :1] + v * l[b, :1]).astype(np.float32)[:, 0]


def exact(D, n, m):
    """the annotated pitch of a piece (MIDI, fractional; 0 = none)"""
    k = int(n.rsplit("_", 1)[1]); q = n.rsplit("_", 1)[0]; g = k * 40 + np.arange(4000) / 100
    if m["src"] == "song": a = np.loadtxt(D / f"rwc-annotations/01_annotations_preprocessed/melody/RWC-P/{q}.csv", delimiter=";", skiprows=1)
    else: a = np.loadtxt(next((D / "mdb/MDB-melody-synth/annotation_melody").glob(q[4:] + "_*.csv")), delimiter=",")
    i = np.searchsorted(a[:, 0], g - 1e-6).clip(0, len(a) - 1); f = np.where(g <= a[-1, 0], a[i, 1], 0); return np.where(f > 0, 69 + 12 * np.log2(np.maximum(f, 1) / 440), 0).astype(np.float32)


def one(a):
    import soundfile as sf
    D, I, n, m = a; o = I / f"fine/{n}.npz"
    if not o.exists(): y, _ = sf.read(I / f"{n}.flac", dtype="float32"); np.savez(o, spec=spectrum(y), f0=exact(D, n, m))


def net():
    import torch, torch.nn as nn, torch.nn.functional as F
    class Follow(nn.Module):
        def __init__(s, c=32):
            super().__init__(); g = lambda a, b, k, d=(1, 1): nn.Sequential(nn.Conv2d(a, b, k, padding=(k[0] // 2 * d[0], k[1] // 2 * d[1]), dilation=d), nn.GroupNorm(4, b), nn.GELU())
            s.a = g(len(HARM) + 1, c, (5, 5)); s.b = nn.ModuleList([g(c, c, (5, 5)), g(c, c, (3, 15)), g(c, c, (5, 3), (4, 1)), g(c, c, (5, 3), (8, 1))]); s.out = nn.Conv2d(c, 1, 1); s.w = nn.Parameter(torch.tensor(1.0)); s.v = nn.Sequential(nn.Conv1d(2 * c + 1, 48, 9, padding=4), nn.GELU(), nn.Conv1d(48, 1, 9, padding=4))
        def forward(s, spec, c, sil):
            """spec (batch, time, SPEC) 0-1, c (batch, time, BINS) log-probabilities, sil (batch, time) -> logits over the bins, logit of a melody being there"""
            P = F.pad(spec, (60, 160)); H = torch.stack([P[..., 60 + h: 60 + h + BINS] for h in HARM] + [c / 9 + 1], 1); x = s.a(H)
            for l in s.b: x = x + l(x)
            y = s.out(x)[:, 0] + s.w * c; z = torch.cat([x.mean(3), x.amax(3), sil[:, None] / 9 + 1], 1); return y, s.v(z)[:, 0]
    return Follow()


def pitch(y):
    """logits (time, BINS) -> MIDI: mean of the bins around the best one"""
    import torch
    p = torch.softmax(y, -1); i = p.argmax(-1, keepdim=True); j = (i + torch.arange(-4, 5, device=y.device)).clamp(0, BINS - 1); w = p.gather(-1, j); return (21 + (w * j).sum(-1) / w.sum(-1) / 5)


def follow(M, spec, p, dev, size=1500, pad=100):
    """whole recording -> MIDI at 100 Hz and probability that there is a melody"""
    import torch
    c, s = coarse(p); n = min(len(c), len(spec)); A, V = [], []
    with torch.no_grad():
        for a in range(0, n, size): i = slice(max(0, a - pad), min(n, a + size + pad)); y, v = M(*[torch.from_numpy(np.ascontiguousarray(x[i]))[None].to(dev) for x in (spec[:n].astype(np.float32) / 255, c, s)]); k = slice(a - i.start, min(n, a + size) - i.start); A.append(pitch(y[0])[k].cpu()); V.append(torch.sigmoid(v[0])[k].cpu())
    return torch.cat(A).numpy(), torch.cat(V).numpy()


def prepare(D, I):
    import shutil, soundfile as sf, torch
    from multiprocessing import Pool
    from a2s.feats import Extractor; from a2s.listen import adapt; from a2s.model import probs
    (I / "fine").mkdir(exist_ok=True); (I / "coarse").mkdir(exist_ok=True); meta = {n: m for s in ("song", "mdb") for n, m in json.load(open(I / f"{s}.json")).items()}
    with Pool(2) as P:
        r = P.map_async(one, [(D, I, n, m) for n, m in meta.items()], 4); ex = Extractor(); h = adapt(ex); t = time.time()
        with torch.no_grad():
            for j, n in enumerate(meta):
                o = I / f"coarse/{n}.npy"
                if not o.exists(): y, _ = sf.read(I / f"{n}.flac", dtype="float32"); np.save(o, probs(h, ex(torch.from_numpy(y)))["melody_pitch"].astype(np.float16)); torch.mps.empty_cache()
                assert shutil.disk_usage("/").free > 4e9, "the system disk is filling up (memory is being swapped out): stopped"
                if j % 50 == 0: print(j, len(meta), f"{time.time() - t:.0f}s", flush=True)
        r.get(); print("PREPARED", flush=True)


def train(I, out, steps):
    import torch, torch.nn.functional as F
    dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"; torch.manual_seed(0); rng = np.random.default_rng(0); full = "all" in Path(out).stem; meta = {}; Z = {}
    for s in ("song", "mdb", "stem"):
        if (I / f"{s}.json").exists(): meta |= json.load(open(I / f"{s}.json")); L = np.load(I / f"{s}.npz"); Z |= {n: [L[n]] for n in L.files}
    for n in meta: z = np.load(I / f"fine/{n}.npz"); c = np.load(I / f"coarse/{n}.npy"); k = min(len(c) * 4, len(z["spec"]), len(Z[n][0])) // 4 * 4; Z[n] = (z["spec"][:k], c[:k // 4], z["f0"][:k], Z[n][0][:k])
    tr = {}; [tr.setdefault(m["src"], []).append(n) for n, m in meta.items() if full or m["fold"] != 0]; te = [n for n, m in meta.items() if m["fold"] == 0]; M = net().to(dev); opt = torch.optim.AdamW(M.parameters(), 2e-3, weight_decay=.01); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, steps, pct_start=.1); T, B = 300, 12; t0 = time.time(); print({s: len(v) for s, v in tr.items()}, len(te), sum(p.numel() for p in M.parameters()), "parameters", flush=True)
    for st in range(1, steps + 1):
        X = [[] for _ in range(5)]
        for _ in range(B):
            s = list(tr)[rng.integers(len(tr))]; S, c, f, l = Z[tr[s][rng.integers(len(tr[s]))]]; a = int(rng.integers(0, (len(S) - T) // 4 + 1)) * 4; i = slice(a, a + T); c, q = coarse(c[a // 4: (a + T) // 4].astype(np.float32)); d = int(rng.integers(-30, 31)); R = lambda x, v: np.pad(x, ((0, 0), (max(d, 0), max(-d, 0))), constant_values=v)[:, max(-d, 0): max(-d, 0) + x.shape[1]]
            f = np.where(f[i] > 0, f[i] + d / 5, 0); X[0].append(R(S[i].astype(np.float32) / 255 * rng.uniform(.7, 1.1), 0)); X[1].append(R(c, -9.2)); X[2].append(q); X[3].append(f); X[4].append(np.where(l[i] < 0, -1, f > 0))
        S, c, q, f, l = (torch.from_numpy(np.stack(x).astype(np.float32)).to(dev) for x in X); y, v = M(S, c, q); b = (f - 21) * 5; ok = (f > 21) & (b < BINS - 1); g = torch.exp(-.5 * ((torch.arange(BINS, device=dev) - b[..., None]) / 1.2) ** 2); g = g / g.sum(-1, keepdim=True).clamp(min=1e-6)
        L = (-(g * F.log_softmax(y, -1)).sum(-1) * ok).sum() / ok.sum().clamp(min=1) + .5 * (F.binary_cross_entropy_with_logits(v, l.clamp(min=0), reduction="none") * (l >= 0)).sum() / (l >= 0).sum().clamp(min=1); opt.zero_grad(); L.backward(); torch.nn.utils.clip_grad_norm_(M.parameters(), 1.0); opt.step(); sch.step()
        if st % 100 == 0 or st == 20: print(st, f"{L.item():.3f} {time.time() - t0:.0f}s", flush=True)
    torch.save(M.state_dict(), out); M.eval(); R = {}
    for n in te:
        m, v = follow(M, Z[n][0], np.load(I / f"coarse/{n}.npy").astype(np.float32), dev); S, c, f, l = Z[n]; k = min(len(m), len(f)); m, v, f, l = m[:k], v[:k], f[:k], l[:k]; ok = f > 0; s = 21. + c[:, 1:].argmax(1).repeat(4)[:k]; q = c[:, 0].repeat(4)[:k]; kn = l >= 0
        if ok.any(): R.setdefault(meta[n]["src"], []).append([np.mean(abs(s - f)[ok] < .5), np.mean(abs(m - f)[ok] < .5), np.mean(abs((m - f + 6) % 12 - 6)[ok] < .5), np.mean((q < .5)[kn] == ok[kn]), np.mean((v > .5)[kn] == ok[kn])])
    for s, r in R.items(): print("held out", s, len(r), dict(zip(("semitones", "followed", "followed, any octave", "voicing before", "voicing now"), (100 * np.mean(r, 0)).round(1).tolist())), flush=True)


def public(model, D):
    import librosa, torch
    from a2s.paper_melody import track
    M = net(); M.load_state_dict(torch.load(model, map_location="cpu", weights_only=True)); M.eval(); R = {}; sung = lambda n: n.startswith(("daisy", "opera", "pop")) or n in [f"train{i:02d}" for i in range(1, 10)]; (D / "spec").mkdir(exist_ok=True)
    for f in sorted((D / "ours").glob("*.npz")):
        n = f.stem; s = D / f"spec/{n}.npy"
        if not s.exists(): np.save(s, spectrum(librosa.load(D / f"wav/{n}.wav", sr=SR)[0]))
        a = np.loadtxt(D / f"ref/{n}.txt"); z = np.load(f); m, v = follow(M, np.load(s), z["ours|melody_pitch"], "cpu"); i = np.clip(np.round(a[:, 0] * 100).astype(int), 0, len(m) - 1); h = 440 * 2 ** ((m - 69) / 12); q = z["ours|melody_pitch"][:, 0].repeat(4)[:len(m)]; R[n] = [track(np.where(v > .5, h, -h)[i], a[:, 0], a[:, 1])[:3], track(np.where(q < .5, h, -h)[i], a[:, 0], a[:, 1])[:3]]
    for s, k in (("sung", True), ("instrumental", False)): print(s, *["%s RPA %.1f RCA %.1f OA %.1f" % (w, *100 * np.mean([R[n][j] for n in R if sung(n) == k], 0)) for j, w in enumerate(("| own voicing", "| voicing of the melody model"))])


if __name__ == "__main__":
    a = sys.argv
    if a[1] == "prepare": prepare(Path(a[2]), Path(a[3]))
    if a[1] == "train": train(Path(a[2]), a[3], int(a[4]) if len(a) > 4 else 3000)
    if a[1] == "public": public(a[2], Path(a[3]))
