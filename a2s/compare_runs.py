"""New training run against the one before, on the same held-out recordings.  python -m a2s.compare_runs OLD NEW ITEMS
Old sets: both runs as four held-out models. Songs, symphonies and MedleyDB (labels in ITEMS): the old final model, which never heard them. No threshold is tuned here."""
import json, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np


def job(a):
    import torch; torch.set_num_threads(1)
    from a2s.evaluate import ref; from a2s.model import DEC, note_f0; from a2s.paper_melody import track; from a2s.paper_inst import posts, measure; from sheetsage2_refined.melody import line_notes
    A, B, L, n, m = a; new = m["src"] in ("symph", "bsd", "song", "stem", "mdb"); z = np.load
    if m["src"] == "orch": t, r = ref(n); on = np.zeros(0)
    else:
        if new: lab = z(L / f"{m['src']}.npz")[n]; on = np.zeros(0)
        else: d = z(A / f"test/{n}.npz"); lab = d["lab"]; on = d["on"]
        r = np.where(lab > 0, 440 * 2 ** ((lab - 69) / 12), 0.0); t = np.arange(len(r)) / 100; k = lab >= 0; t, r = t[k], r[k]
    o = {}
    for w, f in (("released", B / "base.npz"), ("before", B / "orch.npz" if new else A / f"f{m['fold']}.npz"), ("now", B / f"f{m['fold']}.npz")):
        (p, e), off = posts(z(f), n); q = np.minimum((t * 25).astype(int), len(p) - 1); best = 440 * 2 ** ((p[:, 1:].argmax(1) + 21 - 69) / 12)[q]; pr = dict(melody_pitch=p.astype(np.float32), melody_on=e, melody_offset=off, melody_vocal=e * 0); l = line_notes(pr, **DEC); h = note_f0(l, t) if len(l) else t * 0; o[w] = track(np.where(h > 0, h, -best), t, r)[:3] + (measure(l, t, r, on)[3:] if len(l) else [0, np.nan])
    return n, o


if __name__ == "__main__":
    A, B, L = map(Path, sys.argv[1:4]); mo, mn = (json.load(open(x / "meta.json")) for x in (A, B)); N = sorted({k.rsplit("__", 1)[0] for k in np.load(B / "base.npz").files})
    assert all(mo[n]["fold"] == mn[n]["fold"] for n in N if n in mo), "folds moved"
    with Pool(4) as p: R = dict(p.imap_unordered(job, [(A, B, L, n, mn[n]) for n in N], 2))
    rng = np.random.default_rng(0); S = {}
    for n in N: S.setdefault((mn[n]["src"] + " " + mn[n].get("kind", "")).strip() if mn[n]["src"] != "symph" else "symph", []).append(n)
    for s, ns in S.items():
        G = np.array([mn[n]["group"] if s != "symph" else n.rsplit("_", 1)[0] for n in ns]); g = sorted(set(G)); I = {x: np.flatnonzero(G == x) for x in g}; bs = [np.concatenate([I[x] for x in rng.choice(g, len(g))]) for _ in range(5000)]; print(f"{s}: {len(ns)} recordings, {len(g)} groups")
        X = {w: np.array([R[n][w] for n in ns], float) for w in ("released", "before", "now")}
        for w, v in X.items(): print(f"   {w:9s}", " ".join(f"{k} {100 * x:.1f}" for k, x in zip(("RPA", "RCA", "OA", "octave-shifted", "onset F1"), np.nanmean(v, 0) if np.isfinite(v[:, 4]).any() else v[:, :4].mean(0))))
        d = X["now"] - X["before"]; print("    now - before", " ".join(f"{k} {100 * d[:, j].mean():+.1f} [{', '.join(f'{100 * q:+.1f}' for q in np.percentile([d[b, j].mean() for b in bs], [2.5, 97.5]))}]" for j, k in enumerate(("RPA", "RCA", "OA"))), flush=True)
    json.dump(R, open(B / "compare.json", "w"))
