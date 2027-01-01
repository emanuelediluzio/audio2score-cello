"""Real quartets: remove the instrument labels, keep the melody, and check that each part returns to its instrument.
python -m a2s.testvoices dev|test ; time-weighted F1, sampled every quarter of a beat"""
import sys, json
from multiprocessing import Pool
import numpy as np
SET = {"dev": ["haydn/opus1no1/movement3", "mozart/k155/movement1", "mozart/k156/movement2", "mozart/k80/movement1", "beethoven/opus18no1/movement2"],
       "test": ["haydn/opus74no1/movement2", "haydn/opus74no1/movement1", "mozart/k458/movement3", "mozart/k155/movement2", "mozart/k156/movement4", "beethoven/opus18no1/movement1", "beethoven/opus59no1/movement3"]}


def quartet(name, bars=(1, 40)):
    from music21 import corpus
    s = corpus.parse(name); ps = list(s.parts)[:4]; out = []
    assert len(ps) == 4, (name, len(ps))
    for p in ps:
        L = []
        for n in p.measures(*bars).stripTies().flatten().notes:
            if n.duration.isGrace: continue
            L.append(dict(start=float(n.offset), end=float(n.offset + n.quarterLength), pitch=max(x.midi for x in n.pitches)))
        out.append(L)
    return out


def roll(ns, T, f=4):
    r = np.zeros(int(T * f) + 1, int)
    for n in ns: r[int(round(n["start"] * f)) : int(round(n["end"] * f))] = n["pitch"]
    return r


def f1(a, b): return 2 * ((a == b) & (a > 0)).sum() / max(1, (a > 0).sum() + (b > 0).sum())


def one(a):
    name, w = a; from a2s.voices import assign
    q = quartet(name); T = max(n["end"] for p in q for n in p); o = assign(q[0], sorted([n for p in q[1:] for n in p], key=lambda n: n["start"]), w)
    R = [roll(p, T) for p in q]; low = np.array([min([x for x in c if x] or [0]) for c in zip(*R[1:])])
    return name, [round(f1(r, roll(p, T)), 3) for r, p in zip(R, o)][1:], round(f1(R[3], low), 3)


if __name__ == "__main__":
    w = json.loads(sys.argv[2]) if len(sys.argv) > 2 else {}
    with Pool(4) as p: r = p.map(one, [(n, w) for n in SET[sys.argv[1]]], 1)
    for x in r: print(*x)
    print("MEAN vl2 vla vlc", np.round(np.mean([x[1] for x in r], 0), 3), "| always the lowest note:", round(np.mean([x[2] for x in r]), 3))
