"""One melody model for many instruments: LoRA on the encoder + head, on ORCHSET and on real recordings of guitar, violin, cello and flute, plus rendered piano, whole symphonies and songs.
Kaggle, 2 GPUs, with the datasets alonhaviv/guitarset, imsparsh/musicnet-dataset, jbraga/traditional-flute-dataset and the pieces made by a2s.new_data attached.
-> OUT/meta.json, OUT/f{0..3}.npz (held-out posteriors), OUT/base.npz and OUT/orch.npz (released model, model of the first version of the paper), OUT/all.safetensors, OUT/test_audio.zip"""
import json, math, os, re, subprocess, sys, time, zipfile
from pathlib import Path
OUT = Path(os.environ.get("OUT", "/kaggle/working")); TMP = Path(os.environ.get("TMPD", "/tmp/a2s")); IN = Path(os.environ.get("INP", "/kaggle/input")); SR, T, SH = 24000, 300, (-5, -3, -1, 0, 2, 4, 6); STEPS, BS, RANK = int(os.environ.get("STEPS", 2400)), 8, 16
COMMIT = "edb9e7562be134aac92d1eadf5bfe868453d9386"; HF = "https://huggingface.co/anime-song/SheetSage2-Refined/resolve/main"; GH = "https://github.com/emanuelediluzio/audio2score-parts/raw/01e2ee6/models"
MIX = dict(orch=.26, symph=.08, bsd=.14, song=.14, stem=.1, mdb=.06, guitar=.07, piano=.05, violin=.04, cello=.03, flute=.03)  # share of each source in a batch; fixed before any result
NEW = dict(symph=3, bsd=1, song=2, stem=1, mdb=1)  # sources made by a2s.new_data, with the pieces of each recording that are heard in the test
NOTES = ("guitar", "piano", "violin", "cello", "flute")  # sources whose note onsets are annotated; elsewhere the released model says where notes begin


def setup():
    TMP.mkdir(parents=True, exist_ok=True); get = lambda u, f: f.exists() or subprocess.run(["curl", "-fsSL", "--retry", "10", "--retry-all-errors", "--retry-delay", "30", u, "-o", str(f)], check=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", f"git+https://github.com/anime-song/SheetSage2-Refined@{COMMIT}", "soundfile", "safetensors", "mido"], check=True)
    get(f"{HF}/heads/melody-m4.safetensors", TMP / "head.safetensors"); get(f"{HF}/sheetsage2/model.safetensors", TMP / "encoder.safetensors"); get(f"{GH}/lora.safetensors", TMP / "orch.safetensors"); get("https://zenodo.org/api/records/1289786/files/Orchset_dataset_0.zip/content", TMP / "orchset.zip")
    if not (TMP / "Orchset").exists(): zipfile.ZipFile(TMP / "orchset.zip").extractall(TMP)
    subprocess.run("apt-get -qq update; apt-get -qq install -y fluidsynth fluid-soundfont-gm timgm6mb-soundfont > /dev/null", shell=True, check=True); (TMP / "pop909").exists() or subprocess.run(["git", "clone", "-q", "--depth", "1", "https://github.com/music-x-lab/POP909-Dataset", str(TMP / "pop909")], check=True)


def work(n): m = re.match(r".*?-(S\d+|Scheherazade|PeerGynt|PicturesExhibition)", n); return m[0] if m else re.sub(r"-ex\d+$", "", n)


def top(notes, n, rate=100):
    """[(start, end, midi)] -> the highest note sounding at each hundredth of a second (0 = silence)"""
    import numpy as np
    y = np.zeros(n, int)
    for a, b, p in notes: s = slice(max(0, round(a * rate)), max(0, round(b * rate))); y[s] = np.maximum(y[s], round(p))
    return y


def prepare():
    """-> TMP/items/<name>.npz {wav 24 kHz, lab, on} and meta {name: source, fold, group}. Whole works (or players, or songs) share a fold."""
    import numpy as np, soundfile as sf, torch, torchaudio, csv, mido; from multiprocessing.pool import ThreadPool
    D = TMP / "items"; D.mkdir(exist_ok=True); meta = {}; rng = np.random.default_rng(0)
    def read(p, a=0.0, d=None): i = sf.info(p); x, sr = sf.read(p, start=int(a * i.samplerate), frames=-1 if d is None else int(d * i.samplerate), dtype="float32", always_2d=True); return torchaudio.functional.resample(torch.from_numpy(x.mean(1)), sr, SR).numpy()
    def put(name, x, notes, src, fold, group, **k): n = int(len(x) / SR * 100); np.savez(D / f"{name}.npz", wav=(x / (np.abs(x).max() + 1e-6) * .9).astype(np.float16), lab=(y := top(notes, n)), on=np.array(sorted(a for a, b, p in notes if y[min(n - 1, round(a * 100) + 1)] == round(p)), np.float32)); meta[name] = dict(src=src, fold=fold, group=group, **k)
    # ORCHSET: pitch only
    O = TMP / "Orchset"; names = sorted(p.stem for p in (O / "GT").glob("*.mel")); ws = sorted({work(n) for n in names}); np.random.default_rng(0).shuffle(ws)
    for n in names:
        x = read(O / f"audio/mono/{n}.wav"); a = np.loadtxt(O / f"GT/{n}.mel"); np.savez(D / f"{n}.npz", wav=x.astype(np.float16), lab=np.where(a[:, 1] > 0, np.round(69 + 12 * np.log2(np.maximum(a[:, 1], 1) / 440)), 0).astype(int), on=np.zeros(0, np.float32)); meta[n] = dict(src="orch", fold=ws.index(work(n)) % 4, group=work(n))
    # guitar: the solo takes, alone and over the same player's accompaniment
    G = {p.stem: p for p in IN.rglob("*_solo.jams")}; W = {p.name: p for p in IN.rglob("*_mic.wav")}
    def jams(p):
        out = []
        for an in json.load(open(p))["annotations"]:
            if an["namespace"] != "note_midi": continue
            d = an["data"]; d = [dict(time=t, duration=u, value=v) for t, u, v in zip(d["time"], d["duration"], d["value"])] if isinstance(d, dict) else d; out += [(z["time"], z["time"] + z["duration"], z["value"]) for z in d]
        return out
    for s, p in sorted(G.items()):
        pl = int(s[:2]); nt = jams(p); x = read(W[s + "_mic.wav"]); y = read(W[s.replace("_solo", "_comp") + "_mic.wav"]); m = min(len(x), len(y)); put(s, x, nt, "guitar", pl % 4, f"player{pl}", kind="alone"); g = np.sqrt((x ** 2).mean() / ((y ** 2).mean() + 1e-9)) * 10 ** (-rng.uniform(0, 6) / 20); put(s + "_mix", x[:m] + g * y[:m], nt, "guitar", pl % 4, f"player{pl}", kind="accompanied")
    # violin, cello, flute: MusicNet solos, 30 s pieces
    M = {r["id"]: r for r in csv.DictReader(open(next(IN.rglob("musicnet_metadata.csv"))))}; FW = {"Violin Partita No 3 in E major": 0, "Violin Sonata No 1 in G minor": 1, "Violin Partita No 1 in B minor": 2, "Cello Suite 3": 1, "Cello Suite 4": 3, "Partita in A minor": 0}; wavs = {p.stem: p for p in IN.rglob("*.wav") if p.stem.isdigit()}; labs = {p.stem: p for p in IN.rglob("*.csv") if p.stem.isdigit()}
    for i, r in M.items():
        if r["ensemble"] not in ("Solo Violin", "Solo Cello", "Solo Flute"): continue
        nt = [(int(z["start_time"]) / 44100, int(z["end_time"]) / 44100, int(z["note"])) for z in csv.DictReader(open(labs[i]))]; L = float(r["seconds"])
        for k, a in enumerate(np.arange(0, L - 15, 30)): d = min(30, L - a); put(f"mn{i}_{k}", read(wavs[i], a, d), [(max(0, s - a), min(d, e - a), q) for s, e, q in nt if e > a and s < a + d], r["ensemble"].split()[1].lower(), FW[r["composition"]], r["composition"])
    # flute: four pieces; the Allemande is the same work as MusicNet's partita
    for p in sorted({p.stem: p for p in IN.rglob("*.gt") if "synth" not in p.parts}.values()):
        w = p.stem.split("_")[0]; f, nt = gt(p); x = read(f); put("fl_" + p.stem, x, nt, "flute", ["allemande", "syrinx", "density", "sequenza"].index(w), "Partita in A minor" if w == "allemande" else w)
    # piano: POP909 (vocal line, second line and accompaniment all on the piano); another sound bank for the held-out songs
    ids = [f"{int(i):03d}" for i in rng.choice(np.arange(1, 910), 240, replace=False)]; tmp = TMP / "pop"; tmp.mkdir(exist_ok=True)
    def pop(j):
        i = ids[j]; test = j < 48; m = mido.MidiFile(TMP / f"pop909/POP909/{i}/{i}.mid"); tp = [t for t in m.tracks if any(e.type == "set_tempo" for e in t)]; tm = [(0, 500000)]; c = 0
        for e in tp[0] if tp else []:
            c += e.time
            if e.type == "set_tempo": tm.append((c, e.tempo))
        tk = np.array([a for a, _ in tm]); us = np.array([b for _, b in tm]); cum = np.r_[0, np.cumsum(np.diff(tk) * us[:-1])] / m.ticks_per_beat / 1e6; sec = lambda q: (lambda h: float(cum[h] + (q - tk[h]) * us[h] / m.ticks_per_beat / 1e6))(np.searchsorted(tk, q, "right") - 1); N = {}
        for t in m.tracks:
            c = 0; op = {}
            for e in t:
                c += e.time
                if e.type == "note_on" and e.velocity: op[e.note] = (c, e.velocity)
                elif e.type in ("note_on", "note_off") and e.note in op: s, v = op.pop(e.note); N.setdefault(t.name, []).append((sec(s), sec(c), e.note, v))
        st = N["MELODY"][len(N["MELODY"]) // 4][0] - 1; d = 30; mid = mido.MidiFile(); tr = mido.MidiTrack(); mid.tracks.append(tr); ev = []
        for name, ns in N.items():
            for a, b, p, v in ns:
                if b > st and a < st + d: v = min(110, v + 8) if name == "MELODY" else max(25, v - 12); ev += [(max(0, a - st), 1, p, v), (min(d, b - st), 0, p, 0)]
        now = 0
        for a, k, p, v in sorted(ev): q = round(a * 960); tr.append(mido.Message("note_on" if k else "note_off", note=p, velocity=v, time=q - now)); now = q
        mid.save(tmp / f"{i}.mid"); subprocess.run(["fluidsynth", "-ni", "-q", "-g", "0.7", "-r", str(SR), "-F", str(tmp / f"{i}.wav"), "/usr/share/sounds/sf2/" + ("TimGM6mb.sf2" if test else "FluidR3_GM.sf2"), str(tmp / f"{i}.mid")], check=True, capture_output=True); x = read(tmp / f"{i}.wav")[: d * SR]; put(f"pop{i}", x, [(max(0, a - st), min(d, b - st), p) for a, b, p, v in N["MELODY"] if b > st and a < st + d], "piano", j % 4 if test else -1, i)
    with ThreadPool(4) as P: P.map(pop, range(len(ids)))
    extra(D, meta)
    json.dump(meta, open(OUT / "meta.json", "w"), indent=0); print({s: sum(m["src"] == s for m in meta.values()) for s in MIX}, flush=True)


def extra(D, meta):
    """pieces of symphonies and songs (a2s.new_data, a2s.voice_pitch). Symphonies with excerpts in ORCHSET go to the fold of these; the others are in every training set"""
    import numpy as np, soundfile as sf
    home = {m["group"]: m["fold"] for m in meta.values() if m["src"] == "orch"}
    for s in NEW:
        j = next(IN.rglob(f"{s}.json")); L = np.load(j.with_suffix(".npz")); W = {p.stem: p for p in j.parent.glob("*.flac")}
        for n, m in json.load(open(j)).items():
            x, sr = sf.read(W[n], dtype="float32"); assert sr == SR and abs(len(x) / SR - len(L[n]) / 100) < .5, (n, sr, len(x), len(L[n]))
            m["fold"] = home.get(m["group"], -9) if s in ("symph", "bsd") else m["fold"]; np.savez(D / f"{n}.npz", wav=(x / (np.abs(x).max() + 1e-6) * .9).astype(np.float16), lab=L[n].astype(int), on=np.zeros(0, np.float32)); meta[n] = m


def gt(p):
    """ground truth of the flute fragments (onset, Hz, duration) -> audio file, notes. Recordings on a period instrument come with a version brought to modern pitch by resampling: the times follow it"""
    import numpy as np, soundfile as sf
    a = p.parent.parent / "audio" / f"{p.stem}.wav"; b = a.with_name(p.stem + "_resampled.wav"); k = sf.info(b).duration / sf.info(a).duration if b.exists() else 1
    return (b if b.exists() else a), [(t * k, (t + d) * k, 69 + 12 * np.log2(f / 440)) for t, f, d in np.loadtxt(p, delimiter=",")[:, :3] if f > 0]

def train(fold, dev):
    """fold 0-3: trains on the others and listens to the held-out recordings; -1: trains on everything; -2, -3: no training, the released model and the one of the first version of the paper (held out on the new sources only)"""
    import numpy as np, torch, torch.nn as nn, torch.nn.functional as F, torchaudio
    from safetensors.torch import save_file, load_file; from sheetsage2_refined.beats import load_encoder; from sheetsage2_refined.heads import load_head, LINE
    torch.manual_seed(0); rng = np.random.default_rng(0); meta = json.load(open(OUT / "meta.json")); Z = {n: dict(np.load(TMP / f"items/{n}.npz")) for n in meta}; tune = lambda x, sh: x if sh == 0 else torchaudio.functional.resample(x, round(SR * 2 ** (sh / 12) / 10) * 10, SR); wav = lambda n: torch.from_numpy(Z[n]["wav"].astype(np.float32))

    class Lora(nn.Module):
        on = True
        def __init__(s, base): super().__init__(); s.base = base; s.a = nn.Parameter(torch.randn(RANK, base.in_features) / math.sqrt(base.in_features)); s.b = nn.Parameter(torch.zeros(base.out_features, RANK)); s.drop = nn.Dropout(.05)
        def forward(s, x): y = s.base(x); return y + F.linear(F.linear(s.drop(x).to(s.a.dtype), s.a), s.b).to(y.dtype) if Lora.on else y
    enc = load_encoder(TMP / "encoder.safetensors", "cpu"); enc.half(); enc.frontend.float()
    for l in enc.layers:
        for m, ks in ((l.attn, ("q", "k", "v", "out")), (l.ffn1, ("fc1", "fc2")), (l.ffn2, ("fc1", "fc2"))):
            for k in ks: setattr(m, k, Lora(getattr(m, k)))
    enc.to(dev); head = load_head(TMP / "head.safetensors", "cpu").to(dev); ref = load_head(TMP / "head.safetensors", "cpu").to(dev)

    def run(h, w):
        with torch.autocast("cuda", torch.float16): st = enc(w)
        st = [s.float() for s in st]; x = h.norm(sum(a * s for a, s in zip(torch.softmax(h.mix, -1), st))); x = F.gelu(h.inp(x))
        for c in h.convs: x = x + F.gelu(c(x.transpose(1, 2)).transpose(1, 2))
        l = h.line(h.rnn(x)[0]); return l[..., : LINE["melody_pitch"]], l[..., -3], l[..., -2]
    t0 = time.time(); hp = [p for m in (head.inp, head.convs, head.rnn, head.line) for p in m.parameters()] + [head.mix]; lp = [p for n, p in enc.named_parameters() if n.endswith((".a", ".b"))]
    if fold == -2: Lora.on = False
    if fold == -3: S = load_file(str(TMP / "orch.safetensors")); enc.load_state_dict({k[4:]: v.float() for k, v in S.items() if k.startswith("enc.")}, strict=False); head.load_state_dict({k[5:]: v for k, v in S.items() if k.startswith("head.")})
    if fold >= -1:
        h0 = [p.detach().clone() for p in hp]
        for p in hp + lp: p.requires_grad_(True)
        by = {s: {} for s in MIX}
        for n, m in meta.items():
            if fold < 0 or m["fold"] != fold: by[m["src"]].setdefault(m["group"] if m["src"] != "piano" else "pop", []).append(n)
        src = [s for s in MIX if by[s]]; pr = np.array([MIX[s] for s in src]); pr /= pr.sum(); opt = torch.optim.AdamW([dict(params=lp, lr=2e-4, weight_decay=.01), dict(params=hp, lr=1e-4, weight_decay=0)]); sch = torch.optim.lr_scheduler.OneCycleLR(opt, [2e-4, 1e-4], STEPS, pct_start=.1); sc = torch.amp.GradScaler("cuda"); print("fold", fold, {s: (len(by[s]), sum(map(len, by[s].values()))) for s in src}, flush=True)
        for st in range(1, STEPS + 1):
            X, Y, M, N, K, V = [], [], [], [], [], []
            for _ in range(BS):
                u = src[rng.choice(len(src), p=pr)]; g = list(by[u].values()); allx = [n for c in g for n in c]; n = allx[rng.integers(len(allx))] if rng.random() < .5 else (lambda c: c[rng.integers(len(c))])(g[rng.integers(len(g))]); lab = Z[n]["lab"]  # recordings and works both get a say
                sh = int(rng.integers(-6, 7)); r = round(SR * 2 ** (sh / 12) / 10) * 10 / SR; x = tune(wav(n), sh); L = int(len(x) / 960); s = int(rng.integers(0, max(1, L - T + 1))); c = ((s + np.arange(T) + .5) / 25 * r * 100).astype(int); ok = (c < len(lab)) & (s + np.arange(T) < L); q = lab[np.minimum(c, len(lab) - 1)]; ok &= q >= 0; q = np.where((q > 0) & (q + sh >= 21) & (q + sh <= 108), q + sh - 20, 0)
                o = np.zeros(T, np.float32); i = (Z[n]["on"] / r * 25).astype(int) - s; o[i[(i >= 0) & (i < T)]] = 1; x = x[s * 960 : (s + T) * 960]; x = F.pad(x, (0, T * 960 - len(x))) * float(10 ** rng.uniform(-.6, .15)); X.append(x); Y.append(q); M.append(ok); N.append(o); K.append(u in NOTES); V.append(u == "bsd")
            x = torch.stack(X).to(dev); f = lambda v, d: torch.from_numpy(np.stack(v)).to(dev, d); y, m, o, k1, fr = f(Y, torch.long), f(M, torch.float32), f(N, torch.float32), torch.tensor(K, device=dev)[:, None], torch.tensor(V, device=dev)[:, None]
            with torch.no_grad(): Lora.on = False; enc.eval(); on0 = torch.sigmoid(run(ref, x)[1]); Lora.on = True
            enc.train(); head.train(); p, on, _ = run(head, x); k = min(p.shape[1], T); tg = torch.where(k1, o[:, :k], on0[:, :k]); near = F.max_pool1d(o[:, None], 3, 1, 1)[:, 0, :k]; w = m[:, :k] * torch.where(k1 & (near > 0) & (o[:, :k] == 0), .3, 1.0) * torch.where(k1 & (o[:, :k] > 0), 2.0, 1.0)
            ce = F.cross_entropy(p[:, :k].transpose(1, 2), y[:, :k], reduction="none", label_smoothing=.02)
            if fr.any():  # automatic labels of symphonies: the note counts, in whichever of the three octaves around it
                lp = F.log_softmax(p[:, :k].float(), -1); z = y[:, :k]; oc = torch.stack([torch.where((z > 0) & (z + d >= 1) & (z + d <= 88), lp.gather(-1, (z + d).clamp(1, 88)[..., None])[..., 0], torch.full_like(ce, -30)) for d in (-12, 0, 12)]); ce = torch.where(fr & (z > 0), -torch.logsumexp(oc, 0), ce)
            ce = (ce * m[:, :k]).sum() / m[:, :k].sum(); bo = (F.binary_cross_entropy_with_logits(on[:, :k], tg, reduction="none") * w).sum() / m[:, :k].sum()  # onsets: annotated ones where there are any, otherwise those of the released model
            L = ce + 2 * bo + 1e-3 * sum(((a - b) ** 2).sum() for a, b in zip(hp, h0)); sc.scale(L).backward(); sc.unscale_(opt); nn.utils.clip_grad_norm_(hp + lp, 1.0); sc.step(opt); sc.update(); opt.zero_grad(); sch.step()
            if st % 50 == 0: print(f"fold {fold} step {st} ce {ce.item():.3f} onset {bo.item():.3f} {time.time()-t0:.0f}s", flush=True)
    enc.eval(); head.eval(); S = {}; te = [n for n in tests(meta) if fold < -1 or meta[n]["fold"] == fold or fold == -1 and meta[n]["src"] == "orch"][: 2 if fold == -1 else None]
    with torch.no_grad():
        for n in te:
            for sh in SH: x = tune(wav(n), sh); p, on, off = (v[0].cpu() for v in run(head, x[None].to(dev))); k = max(1, round(len(x) / 960)); S[f"{n}__{sh}"] = torch.cat([torch.softmax(p, -1), torch.sigmoid(on)[:, None], off[:, None]], 1)[:k].half().numpy()
    np.savez_compressed(OUT / ({-1: "all", -2: "base", -3: "orch"}.get(fold, f"f{fold}") + ".npz"), **S)
    if fold == -1: save_file({"enc." + n: p.detach().half().cpu().contiguous() for n, p in enc.named_parameters() if n.endswith((".a", ".b"))} | {"head." + n: p.detach().cpu().contiguous() for n, p in head.state_dict().items()}, OUT / "all.safetensors")
    print("done fold", fold, len(te), f"{time.time()-t0:.0f}s", flush=True)


def tests(meta):
    """two pieces of each held-out song, three of each movement of Beethoven 9, one of each MedleyDB song; every ORCHSET excerpt, flute fragment and held-out piano song; five solos per guitarist, alone and accompanied; up to four pieces of each violin, cello and flute movement"""
    import collections
    c = collections.Counter(); out = []
    for n, m in meta.items():
        k = (m["group"], m.get("kind")) if m["src"] == "guitar" else n.rsplit("_", 1)[0] if m["src"] in NEW else n.split("_")[0] if n.startswith("mn") else None
        if m["fold"] >= 0 and (k is None or c[k] < NEW.get(m["src"], 5 if m["src"] == "guitar" else 4)): c[k] += 1; out.append(n)
    return out


if __name__ == "__main__":
    if len(sys.argv) > 1: [train(int(k), sys.argv[1]) for k in sys.argv[2:]]; sys.exit()
    setup(); prepare(); import numpy as np, soundfile as sf; meta = json.load(open(OUT / "meta.json"))
    with zipfile.ZipFile(OUT / "test_audio.zip", "w") as z:
        for n in tests(meta):
            if meta[n]["src"] in NOTES: d = np.load(TMP / f"items/{n}.npz"); sf.write(TMP / "x.flac", d["wav"].astype(np.float32), SR); z.write(TMP / "x.flac", f"{n}.flac"); np.savez(TMP / "x.npz", lab=d["lab"], on=d["on"]); z.write(TMP / "x.npz", f"{n}.npz")
    P = [subprocess.Popen([sys.executable, __file__, f"cuda:{i}"] + j) for i, j in enumerate([["0", "2", "-1"], ["1", "3", "-2", "-3"]])]; sys.exit(max(p.wait() for p in P))
