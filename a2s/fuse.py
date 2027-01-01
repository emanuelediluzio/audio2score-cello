"""Melody + MuScriptor's polyphonic notes: pitches MuScriptor does not hear are penalised, pitches it hears are favoured.
python -m a2s.fuse : test on ORCHSET, each work with the fold that never saw it; weight chosen on the other folds"""
import json, sys
import numpy as np
from sheetsage2_refined.melody import line_notes
from a2s.model import probs, DEC


def fuse(pr, P, minus=0.0, plus=0.0, pad=2):
    p = np.array(pr["melody_pitch"], np.float64); n = len(p); A = np.zeros_like(p, bool)
    for x in P:
        if 21 <= x["pitch"] <= 108: A[max(0, int(x["start"] * 25) - pad) : int(x["end"] * 25) + pad, x["pitch"] - 20] = True
    any_ = A[:, 1:].any(1); g = np.where(A, np.exp(plus), np.exp(-minus)); g[:, 0] = 1; g[~any_] = 1
    return dict(pr, melody_pitch=(p * g).astype(np.float32))


def fused_notes(head, feat, P, minus, plus, **kw): return line_notes(fuse(probs(head, feat), P, minus, plus), **(DEC | kw))


def job(a):
    k, grid = a
    import torch; torch.set_num_threads(1)
    from a2s.evaluate import R, ref, names, score
    from a2s.train import folds; from a2s.voices import poly; from sheetsage2_refined.heads import load_head
    fd = folds(); h = load_head(R / f"models/W_orch_f{k}.safetensors"); out = {}
    for n in names():
        if fd[n] != k: continue
        pr = probs(h, np.load(R / f"data/feats/orchset/{n}.npy")); P = poly(R / f"out/poly/orchset/{n}.json"); t, f = ref(n)
        out[n] = [score(line_notes(fuse(pr, P, *g[:2]), **DEC, interval_weight=g[2] if len(g) > 2 else 0), t, f) for g in grid]
    return out


if __name__ == "__main__":
    from multiprocessing import Pool
    from a2s.train import folds, work
    G = [(0, 0), (.5, 0), (1, 0), (2, 0), (3, 0), (5, 0), (0, 1), (1, 1), (2, 1), (2, 2), (1, 0, 2), (2, 0, 2), (1, 0, 5), (2, 0, 5), (1, 0, 10)]
    with Pool(4) as p: r = {k: v for d in p.map(job, [(k, G) for k in range(4)], 1) for k, v in d.items()}
    fd = folds(); N = sorted(r); M = ("RPA", "RCA", "OA", "VR", "VFA"); X = np.array([[[r[n][i][m] for m in M] for i in range(len(G))] for n in N]); K = np.array([fd[n] for n in N])
    for i, g in enumerate(G): print(g, dict(zip(M, X[:, i].mean(0).round(3))))
    pick = {k: int(X[K != k][:, :, 2].mean(0).argmax()) for k in range(4)}; Y = np.array([X[i, pick[k]] for i, k in enumerate(K)]); print("chosen on the other folds", {k: G[v] for k, v in pick.items()}, dict(zip(M, Y.mean(0).round(3))))
    W = [work(n) for n in N]; ws = sorted(set(W)); rng = np.random.default_rng(0); d = Y - X[:, 0]
    for j in (0, 2): b = [np.concatenate([d[[x == w for x in W], j] for w in rng.choice(ws, len(ws))]).mean() for _ in range(2000)]; print("Δ", M[j], round(d[:, j].mean(), 3), np.percentile(b, [2.5, 97.5]).round(3))
    json.dump({n: dict(zip(M, map(float, y))) for n, y in zip(N, Y)}, open("out/orchset_B_fuse.json", "w"), indent=1)
