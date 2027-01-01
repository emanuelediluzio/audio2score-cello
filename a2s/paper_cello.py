"""Every cello comparison in the paper on the quartets. python -m a2s.paper_cello notes | audio
notes: parts recovered from the exact notes. audio: from rendered audio, for each way of naming the instruments to MuScriptor."""
import json, sys
from itertools import product
from pathlib import Path
import numpy as np
from a2s.testvoices import SET, quartet, roll as beats, f1
from a2s.teste2e import D, roll
from a2s.voices import poly, assign, RANGE
B = ("vc system", "vc lowest note", "vl2", "vla")


def lowest(P, mel, roll):
    """the lowest sounding note other than the melody, if the cello can play it"""
    hi = roll([dict(start=0, end=0, pitch=0)]); o = np.zeros_like(hi)
    for n in sorted(P, key=lambda n: -n["pitch"]): r = roll([n]); o[(r > 0) & (r != mel)] = n["pitch"]
    return np.where((o >= RANGE[3][0]) & (o <= RANGE[3][1]), o, 0)


def show(tag, names, X):
    """exact sign-flip test over pieces, system against lowest note"""
    X = np.array(X); d = X[:, 0] - X[:, 1]; p = np.mean([abs(np.mean(d * s)) >= abs(d.mean()) - 1e-12 for s in product((1, -1), repeat=len(d))])
    print(tag, dict(zip(B, X.mean(0).round(3))), f"system - lowest {d.mean():+.3f} p={p:.3f} better on {(d > 0).sum()}/{len(d)}", "extra", X[:, 4:].mean(0).round(3), flush=True)
    for n, x in zip(names, X): print("   ", n, x.round(3), flush=True)


def one(a):
    s, name = a; q = quartet(name); T = max(n["end"] for p in q for n in p); r = lambda ns: beats(ns, T); rest = sorted([n for p in q[1:] for n in p], key=lambda n: n["start"]); o = assign(q[0], rest); R = [r(p) for p in q]
    return [f1(R[3], r(o[3])), f1(R[3], lowest(rest, R[0] * 0 - 1, r)), f1(R[1], r(o[1])), f1(R[2], r(o[2]))]


if __name__ == "__main__":
    from multiprocessing import Pool
    if sys.argv[1] == "notes":
        with Pool(4) as p: X = p.map(one, [(s, n) for s in SET for n in SET[s]], 1)
        k = len(SET["dev"]); show("notes dev", SET["dev"], X[:k]); show("notes test", SET["test"], X[k:])
    else:
        from a2s.feats import load_waveform, SR; from a2s.listen import listen; from a2s.fuse import fuse; from a2s.model import DEC; from a2s.ghost import spec, support; from a2s.notate import clean; from a2s.complete import octaves, fill, repeats; from sheetsage2_refined.melody import line_notes
        C = {}
        for s in SET:
            for n in SET[s]: t = n.replace("/", "_"); w = D / f"{t}.wav"; pr = listen(load_waveform(w, SR)); C[n] = (json.load(open(D / f"{t}.json")), pr, len(pr["melody_pitch"]) / 25, spec(w))
        for s, d, flt in product(SET, ("poly", "poly_orc", "poly_arc"), (False, True)):
            X = []
            for n in SET[s]:
                q, pr, end, S = C[n]; P = poly(D / d / f"{n.replace('/', '_')}.json"); T = [roll(p) for p in q]
                if flt: P = [x for x, v in zip(P, support(P, *S)) if x["pitch"] >= 60 or v is None or v > -20]
                o = assign(q[0], P); m = fill(octaves(repeats(clean(line_notes(fuse(pr, P, 1, 1), **DEC)), P, pr["melody_on"]), P), P, end); e = assign(m, P)
                X.append([f1(T[3], roll(o[3])), f1(T[3], lowest(P, T[0], roll)), f1(T[1], roll(o[1])), f1(T[2], roll(o[2])), f1(T[3], roll(e[3])), f1(T[0], roll(m))])
            show(f"audio {s} {d} filter={flt} (extra: cello and melody with everything transcribed)", SET[s], X)
