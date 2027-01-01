import json, random, sys, numpy as np
from multiprocessing import Pool
from a2s.synth import warp
from a2s.notate import metric, rhythm
def one(seed):
    from music21 import corpus
    r = random.Random(seed); P = [p for p in corpus.getComposer("essenFolksong")]
    from music21 import converter
    sc = converter.parse(r.choice(P)).scores; out = []
    for x in r.sample(list(sc), min(14, len(sc))):
        t = x.flatten().getElementsByClass("TimeSignature"); n = [q for q in x.flatten().stripTies().notes if q.isNote and q.quarterLength > 0][:30]
        if len(t) != 1 or t[0].ratioString not in ("3/4", "4/4") or len(n) < 20: continue
        W = warp(n[-1].offset + n[-1].quarterLength + 1, r); on = [W(q.offset) + r.gauss(0, .02) for q in n] + [W(n[-1].offset + n[-1].quarterLength)]
        ns = [dict(start=a, end=b, pitch=0) for a, b in zip(on, on[1:])]; tr = np.array([float(q.quarterLength) for q in n]); med = float(np.median(np.diff(on))); pf = float(np.clip(60 / (med / 2), 50, 100))
        R = {m: metric(ns, m, pf) for m in (3, 4, 5, 6)}; M = min(R, key=lambda m: R[m][0]); f = lambda b: max(np.mean(np.isclose(np.array(b)[:-1], tr[:-1] * g)) for g in (.5, 1, 2, 4))
        out.append((int(t[0].numerator), M, f(R[M][1]), f(rhythm(ns)[0])))
    return out
if __name__ == "__main__":
    s0 = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    with Pool(4) as p: o = [x for y in p.map(one, range(s0, s0 + 10), chunksize=1) for x in y]
    print("brani", len(o), "durate giuste: congiunto", round(np.mean([x[2] for x in o]), 3), "| prima", round(np.mean([x[3] for x in o]), 3))
    for t in (3, 4): s = [x[1] for x in o if x[0] == t]; print(f"{t}/4 vero ->", {m: s.count(m) for m in (3, 4, 5, 6)})
