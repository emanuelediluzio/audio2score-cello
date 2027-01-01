"""Guitar, violin, cello, flute and piano: the melody on held-out recordings, before and after training on those instruments.
python -m a2s.paper_inst notes DIR    MuScriptor on the test recordings (slow; what is already there is kept)
python -m a2s.paper_inst pyin DIR     the classical pitch tracker, as a reference
python -m a2s.paper_inst DIR          tables, with 95% intervals from a bootstrap over players, works or songs
DIR holds the output of a2s/lora_inst.py, with test_audio.zip extracted in DIR/test"""
import json, sys, subprocess
from pathlib import Path
import numpy as np
from a2s.ensemble import SH, back, combine
HINT = dict(guitar="acoustic_guitar", violin="violin", cello="cello", flute="flute", piano="acoustic_piano"); M = ("RPA", "RCA", "OA", "shift", "onset F1")


def posts(Z, n):
    pr = {s: dict(melody_pitch=Z[f"{n}__{s}"][:, :89].astype(np.float32), melody_on=Z[f"{n}__{s}"][:, 89].astype(np.float32)) for s in SH}; N = len(pr[0]["melody_on"]); return combine([back(pr[s], s, N) for s in SH]), Z[f"{n}__0"][:, 90].astype(np.float32)


def onset(a, p, r, on):
    """notes found: right pitch, onset within 50 ms (F1)"""
    import mir_eval
    if not len(on): return np.nan
    i = np.minimum((on * 100).astype(int) + 1, len(r) - 1); ok = r[i] > 0; iv = lambda x: np.stack([x, x + .1], 1)
    return mir_eval.transcription.precision_recall_f1_overlap(iv(on[ok].astype(float)), r[i][ok], iv(np.maximum(0, np.array(a, float))), 440 * 2 ** ((np.array(p, float) - 69) / 12), offset_ratio=None)[2] if len(a) else 0.0


def measure(ns, t, r, on):
    from a2s.model import score; from a2s.ensemble import shifted
    s = score(ns, t, r); return [s["RPA"], s["RCA"], s["OA"], float(shifted(ns, t, r)), onset([n["start"] for n in ns], [n["pitch"] for n in ns], r, on)]


def pyin(a):
    """the classical tracker for one voice, on the same recordings"""
    import librosa
    f, n = a; z = f.parent.parent / f"pyin/{n}.npy"
    if not z.exists(): x, sr = librosa.load(f, sr=16000); y, v, _ = librosa.pyin(x, fmin=32.7, fmax=2793, sr=sr, frame_length=2048, hop_length=160); np.save(z, np.where(v, np.nan_to_num(y), 0))


def job(a):
    import torch; torch.set_num_threads(1)
    from a2s.evaluate import ref, R; from a2s.voices import poly; from a2s.fuse import fuse; from a2s.model import DEC; from a2s.complete import octaves, fill; from a2s.paper_melody import skyline, track; from a2s.finetune import topline; from sheetsage2_refined.melody import line_notes
    D, n, m = a; orch = m["src"] == "orch"; k = m["fold"]; z = lambda f: np.load(f)
    # the ORCHSET-only model was trained on all of ORCHSET: there, its held-out folds are used instead
    Q = {"released": posts(z(D / "base.npz"), n), "ORCHSET": posts(z(R / f"out/lora/f{k}.npz" if orch else D / "orch.npz"), n), "all": posts(z(D / f"f{k}.npz"), n)}; off = Q["released"][1]; Q = {a: b[0] for a, b in Q.items()}; Q["released+ORCHSET"] = combine([Q["released"], Q["ORCHSET"]]); Q["released+all"] = combine([Q["released"], Q["all"]]); Q["all three"] = combine([Q["released"], Q["ORCHSET"], Q["all"]])
    if orch: t, r = ref(n); on = np.zeros(0); pj = R / f"out/poly/orchset/{n}.json"
    else: d = np.load(D / f"test/{n}.npz"); r = np.where(d["lab"] > 0, 440 * 2 ** ((d["lab"] - 69) / 12), 0.0); t = np.arange(len(r)) / 100; on = d["on"]; pj = D / f"poly/{n}.json"
    P = poly(pj) if pj.exists() else None; o = {}; yp = D / f"pyin/{n}.npy"
    if P is not None: l = topline([(x["start"], x["end"], x["pitch"]) for x in P]); o["highest note"] = track(skyline(P, t), t, r)[:3] + [np.nan, onset([a for a, *_ in l], [p for *_, p in l], r, on)]
    if yp.exists(): y = np.load(yp); o["pYIN"] = track(y[np.minimum(np.round(t * 100).astype(int), len(y) - 1)], t, r)[:3] + [np.nan, np.nan]
    for a, (p, e) in Q.items():
        pr = dict(melody_pitch=p.astype(np.float32), melody_on=e, melody_offset=off, melody_vocal=e * 0); o[a] = measure(line_notes(pr, **DEC), t, r, on)
        if P is not None: l = line_notes(fuse(pr, P, 1, 1), **DEC); o[a + " +vote"] = measure(l, t, r, on); o[a + " +vote+completion"] = measure(fill(octaves(l, P), P, len(e) / 25) if len(l) > 1 else l, t, r, on)
    return n, o


def main():
    if sys.argv[1] == "pyin":
        from multiprocessing import Pool
        D = Path(sys.argv[2]); (D / "pyin").mkdir(exist_ok=True)
        with Pool(4) as p: p.map(pyin, [(f, f.stem) for f in sorted((D / "test").glob("*.flac"))], 1)
        return
    if sys.argv[1] == "notes":
        from a2s.score import muscriptor
        D = Path(sys.argv[2]); meta = json.load(open(D / "meta.json")); (D / "poly").mkdir(exist_ok=True)
        for f in sorted((D / "test").glob("*.flac")):
            j = D / f"poly/{f.stem}.json"
            if not j.exists(): r = subprocess.run([muscriptor(), "transcribe", str(f), "--model", "medium", "-f", "json", "-o", str(j), "--instruments", HINT[meta[f.stem]["src"]]], capture_output=True, text=True); print(f.stem, r.returncode, r.stderr[-200:] if r.returncode else "", flush=True)
        return
    from multiprocessing import Pool
    D = Path(sys.argv[1]); meta = json.load(open(D / "meta.json")); N = sorted({k.rsplit("__", 1)[0] for k in np.load(D / "base.npz").files})
    with Pool(6) as p: R = dict(p.imap_unordered(job, [(D, n, meta[n]) for n in N], 4))
    kind = lambda n: meta[n]["src"] + (" " + meta[n]["kind"] if "kind" in meta[n] else ""); rng = np.random.default_rng(0)
    for s in ("orch", "guitar alone", "guitar accompanied", "violin", "cello", "flute", "piano"):
        ns = [n for n in N if kind(n) == s]
        if not ns: continue
        G = np.array([meta[n]["group"] for n in ns]); gs = sorted(set(G)); I = {g: np.flatnonzero(G == g) for g in gs}; B = [np.concatenate([I[g] for g in rng.choice(gs, len(gs))]) for _ in range(5000)]; S = [a for a in R[ns[0]] if all(a in R[n] for n in ns)]; X = {a: np.array([R[n][a] for n in ns]) for a in S}; print(f"\n{s}: {len(ns)} recordings, {len(gs)} groups")
        for a in S: print(f"  {a:30s}", *[f"{m} {v:.3f}" for m, v in zip(M, X[a].mean(0))])
        for v in ("", " +vote", " +vote+completion"):
            for a, b in ((f"all{v}", "released"), (f"all{v}", "highest note"), (f"all{v}", f"ORCHSET{v}"), (f"all{v}", f"released+all{v}"), (f"all{v}", "all")):
                if a in X and b in X and a != b: d = X[a] - X[b]; print(f"  {a} - {b}:", *[f"{m} {d[:, j].mean():+.3f} {np.percentile([d[i, j].mean() for i in B], [2.5, 97.5]).round(3)}" for j, m in enumerate(M) if j in (0, 2, 4)])
    json.dump(R, open(D / "scores.json", "w"))


if __name__ == "__main__": main()
