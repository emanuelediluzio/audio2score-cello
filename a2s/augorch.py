"""ORCHSET transposed by resampling (pitch and tempo together): python -m a2s.augorch"""
import numpy as np, torch, torchaudio
from a2s.feats import *
D = ROOT / "data/feats/orchset_aug"; D.mkdir(parents=True, exist_ok=True); ex = Extractor()
for a in sorted((ROOT / "data/orchset/Orchset/audio/mono").glob("*.wav")):
    w = load_waveform(a, SR)
    for sh in (-5, -3, -1, 0, 2, 4, 6):
        f = D / f"{a.stem}__{sh}.npy"
        if f.exists(): continue
        r = 2 ** (sh / 12); np.save(f, ex(w if sh == 0 else torchaudio.functional.resample(w, round(24000 * r / 10) * 10, 24000)))
print("fatto", len(list(D.glob("*.npy"))))
