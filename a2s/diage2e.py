"""Where does the cello part get lost from audio: missing note, wrong octave, timing, or wrong part?"""
import json
from pathlib import Path
import numpy as np
from collections import Counter
from a2s.voices import poly, assign
from a2s.teste2e import roll, f1, D
nm = "C Db D Eb E F Gb G Ab A Bb B".split()
for w in sorted(D.glob("*.wav")):
    q = json.load(open(w.with_suffix(".json"))); J = D / f"poly/{w.stem}.json"; P = poly(J); R = np.zeros((750, 128), bool)
    for n in P: R[int(n["start"] * 25) : int(round(n["end"] * 25)), n["pitch"]] = True
    t = roll(q[3]); i = np.flatnonzero(t); o = roll(assign(q[0], P)[3]); c = t[i]; x = R[i]
    has = x[np.arange(len(i)), c]; up = x[np.arange(len(i)), c + 12]; dn = x[np.arange(len(i)), c - 12]
    sh = {d: round(f1(np.roll(t, d), o), 2) for d in (-4, -2, 0, 2, 4, 8)}; wrong = Counter((int(b) - int(a)) if b else None for a, b in zip(c, o[i])).most_common(6)
    cov = [round(float(np.mean([R[k, p] for k, p in enumerate(roll(v)) if p])), 2) for v in q]
    ins = Counter(e["instrument"] for e in json.load(open(J)) if e["type"] == "start")
    print(w.stem, "| nota vera presente", round(has.mean(), 2), "solo 8va sopra", round((~has & up).mean(), 2), "solo 8va sotto", round((~has & dn).mean(), 2), "| ritardo", sh, "| coperte vl1..vlc", cov, "| scarti", [(k, round(v / len(i), 2)) for k, v in wrong], dict(ins))
