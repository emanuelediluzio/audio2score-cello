"""A stretch of the melody alone, with a cello sound: python -m a2s.tema NOTES.json START END OUT.wav"""
import sys, json
import numpy as np, soundfile as sf
import a2s.synth as S
from a2s.score import cello_shift, nm
j, a, b, out = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), sys.argv[4]
N = json.load(open(j))["note"]; k = cello_shift(N); ns = [n for n in N if a <= n["start"] < b]; S.DUR = b - a + 2
x = S.render([(42, [(n["start"] - a, min(n["end"], b) - a, n["pitch"] + k, 100, None) for n in ns])]); sf.write(out, x / np.abs(x).max() * .85, S.SR)
print(len(ns), "note:", " ".join(f"{n['start']:.1f}:{nm(n['pitch']+k)}({n['end']-n['start']:.1f})" for n in ns), "| durata", round(len(x) / S.SR, 1), "s, rms", round(float(np.sqrt(np.mean(x**2)) / np.abs(x).max()), 3))
