"""python -m a2s.testghost dev|test poly_folder... : cello F1 from audio, per filter threshold (true melody given)"""
import sys, json
from multiprocessing import Pool
import numpy as np
from a2s.testvoices import SET
from a2s.teste2e import D, roll, f1
from a2s.voices import poly, assign
from a2s.ghost import spec, support
import os
W = json.loads(os.environ.get('W', '{}'))
TH = (-20,) if W else (None, -30, -25, -20, -16, -13, -10, -7)


def one(a):
    d, name = a; t = name.replace("/", "_"); q = json.load(open(D / f"{t}.json")); P = poly(D / d / f"{t}.json"); s = support(P, *spec(D / f"{t}.wav")); T = [roll(p) for p in q]; r = []
    for th in TH: o = assign(q[0], [n for n, v in zip(P, s) if th is None or n["pitch"] >= 60 or v is None or v > th], W); r.append([f1(a, roll(b)) for a, b in zip(T, o)][1:])
    return r


if __name__ == "__main__":
    for d in sys.argv[2:]:
        with Pool(4) as p: R = np.array(p.map(one, [(d, n) for n in SET[sys.argv[1]]], 1))
        for i, th in enumerate(TH): print(d, th, "vl2 vla vlc", R[:, i].mean(0).round(3), "vlc", R[:, i, 2].round(2))
