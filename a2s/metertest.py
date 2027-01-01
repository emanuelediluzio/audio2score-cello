import json, sys, numpy as np
from a2s.notate import rhythm, meter
ns = json.load(open(sys.argv[1]))["note"]; th = [n for n in ns if 60 < n["start"] < 102]
for lab, x in (("tutto", ns), ("tema 60-102s", th)):
    for lo, hi in ((40, 70), (45, 85), (60, 100), (80, 130)):
        b, bpm, c = rhythm(x, lo=lo, hi=hi, prefer=(lo*hi)**.5); m = meter(b); print(lab, (lo, hi), "bpm", round(np.median(bpm)), "costo", round(c, 2), [(round(float(a), 2), M, p) for a, M, p in m[:3]], b if x is th else "")
