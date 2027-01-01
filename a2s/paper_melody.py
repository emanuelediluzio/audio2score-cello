"""Every melody comparison in the paper on ORCHSET, with 95% intervals from a bootstrap over works.
python -m a2s.paper_melody [MELODIA_DIR]   (MELODIA_DIR: <excerpt>.npy pitch tracks in Hz on the annotation's 10 ms grid)"""
import json, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
M = ("RPA", "RCA", "OA", "VR", "VFA")


def skyline(P, t):
    """the highest note MuScriptor hears at each instant, as a pitch track in Hz"""
    f = np.zeros(len(t))
    for n in sorted(P, key=lambda n: n["pitch"]): f[(t >= n["start"]) & (t < n["end"])] = 440 * 2 ** ((n["pitch"] - 69) / 12)
    return f


def track(f, t, r):
    import mir_eval
    s = mir_eval.melody.evaluate(t, r, t, f); return [s["Raw Pitch Accuracy"], s["Raw Chroma Accuracy"], s["Overall Accuracy"], s["Voicing Recall"], s["Voicing False Alarm"]]


def job(k):
    import torch; torch.set_num_threads(1)
    from a2s.evaluate import R, ref, names; from a2s.train import folds; from a2s.voices import poly; from a2s.model import notes, note_f0; from a2s.fuse import fused_notes; from a2s.complete import octaves, fill; from sheetsage2_refined.heads import load_head
    fd = folds(); H = {"base": "models/ss2r/melody-m4", "synthetic": "models/A_synth", "orchset": f"models/W_orch_f{k}", "both": f"models/W_both_f{k}"}; H = {a: load_head(R / f"{b}.safetensors") for a, b in H.items() if (R / f"{b}.safetensors").exists()}; o = {}
    for n in names():
        if fd[n] != k: continue
        f = np.load(R / f"data/feats/orchset/{n}.npy"); P = poly(R / f"out/poly/orchset/{n}.json"); t, r = ref(n); v = fused_notes(H["orchset"], f, P, 1, 0)
        o[n] = {a: track(note_f0(notes(h, f), t), t, r) for a, h in H.items()} | {"highest note": track(skyline(P, t), t, r), "orchset+vote": track(note_f0(v, t), t, r), "orchset+completion": track(note_f0(fill(octaves(v, P), P, len(f) / 25), t), t, r)}
        if len(sys.argv) > 1: m = np.load(Path(sys.argv[1]) / f"{n}.npy"); o[n]["melodia"] = track(m[np.minimum(np.round(t * 100).astype(int), len(m) - 1)], t, r)
    return o


if __name__ == "__main__":
    from a2s.train import work
    with Pool(4) as p: r = {k: v for d in p.map(job, range(4), 1) for k, v in d.items()}
    N = sorted(r); W = np.array([work(n) for n in N]); ws = sorted(set(W)); S = list(r[N[0]]); X = {s: np.array([r[n][s] for n in N]) for s in S}; I = {w: np.flatnonzero(W == w) for w in ws}
    rng = np.random.default_rng(0); B = [np.concatenate([I[w] for w in rng.choice(ws, len(ws))]) for _ in range(5000)]; ci = lambda d: np.percentile([d[b].mean() for b in B], [2.5, 97.5])
    print("works", len(ws), "excerpts", len(N)); print("system", *M)
    for s in S: print(f"{s:20s}", X[s].mean(0).round(3), "RPA CI", ci(X[s][:, 0]).round(3))
    for a, b in [x for x in [("synthetic", "base"), ("orchset", "base"), ("both", "base"), ("both", "orchset"), ("orchset", "highest note"), ("base", "highest note"), ("orchset+vote", "orchset"), ("orchset+completion", "orchset"), ("orchset+completion", "base"), *([("orchset", "melodia")] if "melodia" in S else [])] if set(x) <= set(S)]:
        for j in (0, 1): d = X[a][:, j] - X[b][:, j]; print(f"{a} - {b}: d{M[j]} {d.mean():+.3f}", ci(d).round(3), f"better on {sum(d[I[w]].mean() > 0 for w in ws)}/{len(ws)} works")
    json.dump(r, open("out/paper_melody.json", "w"), indent=1)
