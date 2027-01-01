"""Averaging: several heads, and the same recording heard in several transpositions. python -m a2s.ensemble  -> ORCHSET, whole compositions held out"""
import json
from pathlib import Path
import numpy as np
FINAL = "base+orch+lora x7"  # the three members and the seven transpositions were fixed before the adapted encoder was scored
SH = (-5, -3, -1, 0, 2, 4, 6)


def back(pr, sh, n):
    """posterior of a recording resampled by sh semitones -> time and pitch of the original, n frames"""
    r = 2 ** (sh / 12); p = pr["melody_pitch"]; i = (np.arange(n) + .5) / r - .5; a = np.clip(np.floor(i).astype(int), 0, len(p) - 1); b = np.minimum(a + 1, len(p) - 1); f = np.clip(i - a, 0, 1); q = p[a] * (1 - f[:, None]) + p[b] * f[:, None]; o = np.zeros_like(q); o[:, 0] = q[:, 0]; k = q[:, 1:]
    if sh >= 0: o[:, 1 : 89 - sh] = k[:, sh:]
    else: o[:, 1 - sh :] = k[:, :sh]
    on = pr["melody_on"]; j = np.minimum(a, len(on) - 1); return o, on[j] * (1 - f) + on[b] * f


def combine(L):
    """[(pitch, onset)] -> mean"""
    return np.mean([x[0] for x in L], 0), np.mean([x[1] for x in L], 0)


def shifted(s, t, r):
    """pitch accuracy if the whole line may move by octaves: what matters for a solo part, which is moved to the cello's range anyway"""
    from a2s.model import note_f0
    f = note_f0(s, t); v = r > 0; c = np.where(f > 0, 12 * np.log2(np.maximum(f, 1) / np.maximum(r, 1)), 999); return max(np.mean(np.abs(c[v] + 12 * k) < .5) for k in range(-3, 4))


def job(k):
    import torch; torch.set_num_threads(1)
    from a2s.evaluate import R, ref, names, score; from a2s.train import folds; from a2s.voices import poly; from a2s.model import probs, DEC; from a2s.fuse import fuse; from a2s.complete import octaves, fill; from a2s.feats import HEAD; from sheetsage2_refined.heads import load_head; from sheetsage2_refined.melody import line_notes
    fd = folds(); H = {"base": [HEAD], "orch": sorted((R / "models").glob(f"W_orch_f{k}*.safetensors")), "both": sorted((R / "models").glob(f"W_both_f{k}*.safetensors"))}; H = {a: [load_head(x) for x in b] for a, b in H.items() if b}; out = {}; z = R / f"out/lora/f{k}.npz"; Z = np.load(z) if z.exists() else None  # a2s/lora.py
    for n in names():
        if fd[n] != k: continue
        P = poly(R / f"out/poly/orchset/{n}.json"); g = ref(n); F = {s: np.load(R / f"data/feats/orchset_aug/{n}__{s}.npy") for s in SH}; N = len(F[0]); Q = {}; off = None
        for a, hs in H.items():
            pr = {s: [probs(h, F[s]) for h in hs] for s in SH}; off = off if off is not None else pr[0][0]["melody_offset"]; Q[a] = combine([back(x, 0, N) for x in pr[0]]); Q[a + " x7"] = combine([back(x, s, N) for s in SH for x in pr[s]])
        if Z is not None:
            pr = {s: dict(melody_pitch=Z[f"{n}__{s}"][:, :89].astype(np.float32), melody_on=Z[f"{n}__{s}"][:, 89].astype(np.float32)) for s in SH}; Q["lora"] = back(pr[0], 0, N); Q["lora x7"] = combine([back(pr[s], s, N) for s in SH])
        for x in ("", " x7"):
            for c in (("base", "orch"), ("orch", "both"), ("base", "orch", "both"), ("base", "lora"), ("base", "orch", "lora"), ("base", "orch", "both", "lora")):
                if all(i in Q for i in c): Q["+".join(c) + x] = combine([Q[i + x] for i in c])
        for a, (p, on) in Q.items():
            for v in (0, 1):
                l = line_notes(fuse(dict(melody_pitch=p.astype(np.float32), melody_on=on, melody_offset=off, melody_vocal=on * 0), P, v, v), **DEC); out.setdefault(a + (" vote" if v else ""), {})[n] = score(l, *g) | {"shift": float(shifted(l, *g))}
                if v and a in ("orch", FINAL): l = fill(octaves(l, P), P, N / 25); out.setdefault(a + " vote+completion", {})[n] = score(l, *g) | {"shift": float(shifted(l, *g))}
    return out


if __name__ == "__main__":
    from multiprocessing import Pool
    from a2s.train import work
    with Pool(4) as p: R = p.map(job, range(4), 1)
    T = [t for t in R[0] if all(t in r for r in R)]; out = {t: {n: v for r in R for n, v in r[t].items()} for t in T}; N = sorted(out["base"]); W = np.array([work(n) for n in N]); ws = sorted(set(W)); I = {w: np.flatnonzero(W == w) for w in ws}; rng = np.random.default_rng(0); B = [np.concatenate([I[w] for w in rng.choice(ws, len(ws))]) for _ in range(5000)]
    A = lambda t, m: np.array([out[t][n][m] for n in N])
    for t in T: print(f"{t:26s}", *[f"{m} {A(t, m).mean():.3f}" for m in ("RPA", "RCA", "OA", "shift")], *[f"d{m} {d.mean():+.3f} {np.percentile([d[i].mean() for i in B], [2.5, 97.5]).round(3)} {sum(d[I[w]].mean() > 0 for w in ws)}/{len(ws)}" for m in ("RPA", "shift") for d in [A(t, m) - A("base", m)]])
    for a, b in (("lora", "orch"), ("orch x7", "orch"), ("lora x7", "lora"), (FINAL, "orch"), (FINAL, "lora"), (FINAL + " vote", FINAL), (FINAL + " vote", "base vote"), (FINAL + " vote", "base x7 vote"), (FINAL + " vote+completion", FINAL + " vote"), (FINAL + " vote+completion", "base"), (FINAL + " vote+completion", "orch")):
        print(f"{a} - {b}:", *[f"d{m} {d.mean():+.3f} {np.percentile([d[i].mean() for i in B], [2.5, 97.5]).round(3)} {sum(d[I[w]].mean() > 0 for w in ws)}/{len(ws)}" for m in ("RPA", "RCA", "OA", "shift") for d in [A(a, m) - A(b, m)]])
    json.dump(out, open("out/ensemble.json", "w"))
