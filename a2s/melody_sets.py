"""Our melody model on ADC2004 and MIREX05, the public sets of the melody extraction field (none of it was used in training).
python -m a2s.melody_sets listen DIR             DIR/wav/*.wav -> DIR/ours/*.npz, the melody posteriors of the released model and of ours
python -m a2s.melody_sets score DIR RIVALS_OUT   against the networks of a2s.rivals"""
import sys
from pathlib import Path
import numpy as np


def refine(f, t, y, sr=22050, hop=256):
    """notes give one pitch per semitone, the annotation follows vibrato and glides: inside each note, take the strongest harmonic sum within a semitone of it"""
    import librosa
    C = [np.abs(librosa.cqt(y, sr=sr, hop_length=hop, fmin=32.7 * h, n_bins=360, bins_per_octave=60)) for h in (1, 2, 3, 4)]; n = min(c.shape[1] for c in C); S = sum(c[:, :n] * .8 ** i for i, c in enumerate(C)); g = np.log2(32.7) + np.arange(360) / 60; o = f.copy(); j = np.minimum(np.round(t * sr / hop).astype(int), n - 1)
    for i in np.flatnonzero(f > 0): a = np.flatnonzero(np.abs(g - np.log2(f[i])) <= 1 / 12 + 1e-6); o[i] = 2 ** g[a[S[a, j[i]].argmax()]] if len(a) else f[i]
    return o


def listen_all(D):
    import librosa
    from a2s.listen import listen
    from a2s.feats import HEAD
    (D / "ours").mkdir(exist_ok=True)
    for f in sorted((D / "wav").glob("*.wav")):
        o = D / f"ours/{f.stem}.npz"
        if o.exists(): continue
        y, _ = librosa.load(f, sr=24000); r = {}
        for k, a in (("released", dict(heads=[HEAD], lora=False)), ("ours", {})): r |= {f"{k}|{x}": v for x, v in listen(y, **a).items()}
        np.savez(o, **r); print(f.stem, flush=True)


def job(a):
    import librosa
    from a2s.model import DEC, note_f0; from a2s.paper_melody import track; from sheetsage2_refined.melody import line_notes
    D, out, n = a; r = np.loadtxt(D / f"ref/{n}.txt"); t, r = r[:, 0], r[:, 1]; o = {}; z = np.load(D / f"ours/{n}.npz"); y, _ = librosa.load(D / f"wav/{n}.wav", sr=22050)
    for k in ("released", "ours"): f = note_f0(line_notes({x.split("|")[1]: z[x] for x in z.files if x.startswith(k + "|")}, **DEC), t); o[k + ", notes"] = track(f, t, r)[:3]; o[k + ", refined"] = track(refine(f, t, y), t, r)[:3]
    for e, hop, sr, th in (("", 256, 22050, .3), (".chime", 512, 44100, .731)):
        p = out / f"{n}{e}.npz"
        if not p.exists(): continue
        z = np.load(p)
        for k in z.files:
            if k.endswith("conf"): continue
            i = np.minimum(np.round(t * sr / hop).astype(int), len(z[k]) - 1); f = z[k][i]; c = z[k + " conf"][i] if k + " conf" in z.files else None; o[k] = track(f if c is None else np.where(c < th, -f, f), t, r)[:3]
    return n, o


if __name__ == "__main__":
    D = Path(sys.argv[2])
    if sys.argv[1] == "listen": listen_all(D)
    else:
        from multiprocessing import Pool
        N = sorted(f.stem for f in (D / "ours").glob("*.npz"))
        with Pool(3) as p: R = dict(p.imap_unordered(job, [(D, Path(sys.argv[3]), n) for n in N]))
        rng = np.random.default_rng(0); sung = lambda n: n.startswith(("daisy", "opera", "pop")) or n in [f"train{i:02d}" for i in range(1, 10)]
        for s, q in (("ADC2004", lambda n: not n.startswith("train")), ("ADC2004 sung", lambda n: sung(n) and not n.startswith("train")), ("ADC2004 instrumental", lambda n: not sung(n) and not n.startswith("train")), ("MIREX05", lambda n: n.startswith("train")), ("MIREX05 sung", lambda n: sung(n) and n.startswith("train")), ("MIREX05 instrumental", lambda n: not sung(n) and n.startswith("train"))):
            ns = [n for n in N if q(n)]; B = rng.integers(0, len(ns), (5000, len(ns))); print(f"\n{s}: {len(ns)} recordings"); O = np.array([R[n]["ours, refined"] for n in ns])
            for k in R[ns[0]]: v = np.array([R[n][k] for n in ns]); d = O - v; print(f"  {k:22s} RPA {v[:, 0].mean():.3f} RCA {v[:, 1].mean():.3f} OA {v[:, 2].mean():.3f}   ours refined - this: RPA {d[:, 0].mean():+.3f} {np.percentile(d[B, 0].mean(1), [2.5, 97.5]).round(3)}")
