"""Development of the rhythm: which mix of notes and heard beats works, on songs kept apart from the test. python -m a2s.tunebeats"""
import json, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from a2s.notate import metric; from a2s.beats import grid, line
R = Path(__file__).resolve().parent.parent / "data"; W = [(0, 0), (.5, 0), (1, 0), (2, 0), (1, .5), (2, .5), (2, 1), (3, 1)]; QD = ("haydn_opus1no1_movement3", "mozart_k155_movement1", "mozart_k156_movement2", "mozart_k80_movement1", "beethoven_opus18no1_movement2"); QM = (4, 4, 4, 3, 3)


def one(a):
    kind, f, m = a
    if kind == "quartet": ns = json.load(open(R / f"e2e/{f}.json"))[0]; B = json.load(open(R / f"e2e/{f}.beats.json")); on = [n["start"] for n in ns] + [ns[-1]["end"]]; tr = np.diff(on)
    else: s = json.load(open(R / f"folk_dev/{f}.json")); on, tr, m = s["on"], np.array(s["ql"]), s["m"]; B = json.load(open(R / f"folk_dev/{f}_{kind}.beats"))
    B = [np.array(x) for x in B]; ns = [dict(start=x, end=y, pitch=60) for x, y in zip(on, on[1:])]; t = np.maximum(tr[:-1], 1e-3); right = lambda b: float(max(np.mean(np.abs(np.asarray(b, float) / (t * k) - 1) < .08) for k in np.unique(np.round(np.asarray(b, float) / t, 3)) if k > 0)); pf = float(np.clip(60 / (np.median(np.diff(on)) / 2), 50, 100)); o = []
    for wd, wb in W: r = {q: metric(ns, q, pf, heard=B, wd=wd, wb=wb) for q in (3, 4, 5, 6)}; M = min(r, key=lambda q: r[q][0]); o += [right(r[M][1][:-1]), (M % 3 == 0) == (m == 3)]
    if len(B[1]) > 3:
        g = grid(ns, B); e = np.diff([x["start"] for x in g["ev"]]); L = np.diff([x for x, _ in g["mt"]] + [g["end"]]); w = {}
        for (_, q), l in zip(g["mt"], L): w[q] = w.get(q, 0) + l
        o += [right(e), (max(w, key=w.get) % 3 == 0) == (m == 3)]; p, T = line(B[0]); d = np.diff(B[0]); z = 60 * np.diff(p) / d; o += [float(np.average(np.abs(np.log(z / T)) < .05, weights=d)), float(np.mean(np.abs(np.log(z / T))))]; y = np.interp(on[:-1], B[0], p); q4 = np.abs(y * 2 - np.round(y * 2)) / 2; o += [float(q4.mean())]
    else: o += [o[0], o[1], 0, 9, 9]
    return o


if __name__ == "__main__":
    F = sorted(f.stem for f in (R / "folk_dev").glob("*.json") if (R / f"folk_dev/{f.stem}_solo.beats").exists() and (R / f"folk_dev/{f.stem}_chords.beats").exists())
    J = [(k, f, 0) for k in ("solo", "chords") for f in F] + [("quartet", f, m) for f, m in zip(QD, QM)]
    with Pool(6) as p: X = np.array(p.map(one, J, 2), float)
    K = np.array([j[0] for j in J]); np.savez(R.parent / "out/tunebeats.npz", X=X, K=K)
    for k in ("solo", "chords", "quartet"):
        x = X[K == k]; print(k, len(x)); [print("   search, weights", w, x[:, 2 * i : 2 * i + 2].mean(0).round(3)) for i, w in enumerate(W)]; n = 2 * len(W); print("   bars heard", x[:, n : n + 2].mean(0).round(3), "best of both", np.maximum(x[:, 8], x[:, n]).mean().round(3))
        for c, name in ((n + 2, "steady"), (n + 3, "wander"), (n + 4, "misfit")): q = np.argsort(x[:, c]); print("   by", name, [(x[h, c].mean().round(3), (x[h, n] - x[h, 8]).mean().round(3)) for h in np.array_split(q, 4)])
