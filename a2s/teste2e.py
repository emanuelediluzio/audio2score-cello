"""End to end: real quartets, rendered -> audio -> melody + notes -> cello part, against the score.
python -m a2s.teste2e render | eval HEAD [minus interval_weight]"""
import sys, json
from pathlib import Path
import numpy as np, soundfile as sf
from a2s.testvoices import SET, quartet
D = Path("data/e2e"); BPM = {"haydn/opus74no1/movement1": 110, "beethoven/opus18no1/movement1": 130, "mozart/k156/movement4": 110}; PR = (40, 40, 41, 42); f1 = lambda a, b: 2 * ((a == b) & (a > 0)).sum() / max(1, (a > 0).sum() + (b > 0).sum())


def roll(ns, n=750):
    r = np.zeros(n, int)
    for x in ns: r[int(round(x["start"] * 25)) : int(round(x["end"] * 25))] = x["pitch"]
    return r


def render_one(name):
    from a2s.synth import render, SR
    b = 60 / BPM.get(name, 60); q = [[dict(start=n["start"] * b, end=min(30, n["end"] * b), pitch=n["pitch"]) for n in p if n["start"] * b < 29.5] for p in quartet(name, (1, 30))]
    x = render([(g, [(n["start"], n["end"] - .02, n["pitch"], 95 if i == 0 else 78, None) for n in p]) for i, (g, p) in enumerate(zip(PR, q))]); t = name.replace("/", "_")
    sf.write(D / f"{t}.wav", x / np.abs(x).max() * .8, SR); json.dump(q, open(D / f"{t}.json", "w")); return t, [len(p) for p in q]


if __name__ == "__main__":
    D.mkdir(parents=True, exist_ok=True)
    if sys.argv[1] == "render":
        from multiprocessing import Pool
        with Pool(3) as p: print(*p.map(render_one, SET[sys.argv[2]], 1), sep="\n")
    else:
        from a2s.feats import Extractor, load_waveform, SR; from sheetsage2_refined.heads import load_head; from a2s.fuse import fused_notes; from a2s.voices import poly, assign; from a2s.notate import clean
        ex = Extractor(); h = load_head(Path(f"models/{sys.argv[2]}.safetensors")); mi, iw = (float(x) for x in (sys.argv[3:5] + ["0", "0"])[:2]); R = []
        for w in sorted(D.glob("*.wav")):
            q = json.load(open(w.with_suffix(".json"))); P = poly(D / f"poly/{w.stem}.json"); m = clean(fused_notes(h, ex(load_waveform(w, SR)), P, mi, 0, interval_weight=iw)); T = [roll(p) for p in q]
            o = assign(m, P); t = assign(q[0], P); R.append([f1(a, roll(b)) for a, b in zip(T, o)] + [f1(T[3], roll(t[3]))]); print(w.stem, np.round(R[-1], 2), flush=True)
        print("MEAN vl1 vl2 vla vlc | vlc given the true melody", np.round(np.mean(R, 0), 3))
