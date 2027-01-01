import json, random, numpy as np, sys
from a2s.synth import warp
from a2s.notate import rhythm, meter
it = json.load(open("data/corpus.json")); r = random.Random(5); res = {}
def trial(kw, jit, n=150):
    r = random.Random(5); acc = []; 
    for _ in range(n):
        mel = r.choice(it)[0]; i = r.randrange(max(1, len(mel) - 30)); m = mel[i:i+30]
        W = warp(m[-1][0] + m[-1][1] + 1, r); on = [W(o) + r.gauss(0, jit) for o, *_ in m] + [W(m[-1][0] + m[-1][1])]
        ns = [dict(start=a, end=b, pitch=p) for a, b, (_, _, p) in zip(on, on[1:], m) if b - a > .05]
        if len(ns) != len(m): continue
        true = np.diff([o for o, *_ in m] + [m[-1][0] + m[-1][1]]); b, bpm, c = rhythm(ns, **kw); b = np.array(b)
        acc.append(max(np.mean(np.isclose(b, true * f)) for f in (.5, 1, 2, 1.5, 3, 4, .25)))
    return round(float(np.mean(acc)), 3), round(float(np.median(acc)), 3)
for fl in (.02, .035, .05, .08, .12): print("flex", fl, trial(dict(flex=fl), .02))
for lo, hi in ((40, 100), (45, 120), (50, 144)): print(lo, hi, trial(dict(lo=lo, hi=hi), .02))
