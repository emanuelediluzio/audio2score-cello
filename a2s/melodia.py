"""Melodia (Salamon and Gomez 2012, Essentia's implementation) on ORCHSET, for comparison. Run with a Python that has essentia:
python a2s/melodia.py OUTDIR file.wav...   Negative = pitch guessed where it hears no melody (mir_eval's convention)."""
import sys
from pathlib import Path
import numpy as np, essentia.standard as es
d = Path(sys.argv[1]); d.mkdir(parents=True, exist_ok=True)
for f in map(Path, sys.argv[2:]):
    x = es.EqualLoudness()(es.MonoLoader(filename=str(f), sampleRate=44100)()); p, c = es.PredominantPitchMelodia(frameSize=2048, hopSize=128, guessUnvoiced=True, minFrequency=55, maxFrequency=2500)(x)
    p = np.where(c > 0, p, -np.abs(p)); i = np.arange(0, len(x) / 44100, .01); np.save(d / f"{f.stem}.npy", p[np.minimum((i * 44100 / 128).astype(int), len(p) - 1)])
