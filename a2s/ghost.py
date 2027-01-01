"""Remove ghost bass notes: notes whose sound is fully explained by the harmonics of higher notes sounding with them.
For each note: mean energy at harmonics that belong to NO other sounding note, relative to the harmonics it shares."""
import numpy as np


def spec(path, sr=12000, n=8192, hop=480):
    import librosa
    x, _ = librosa.load(path, sr=sr); return np.abs(librosa.stft(x, n_fft=n, hop_length=hop)), sr / n  # 25 Hz, 1.46 Hz per bin


def support(P, S, df, nh=8):
    """-> per note: energy of its own (dB relative to the peak of the shared harmonics), None if it cannot be judged"""
    f0 = lambda p: 440 * 2 ** ((p - 69) / 12); out = []
    pk = lambda a, b, f: float(np.median(S[max(0, int(f * .98 / df)) : int(f * 1.02 / df) + 2, a:b].max(0)))
    for n in P:
        a = min(int(n["start"] * 25) + 2, S.shape[1] - 2); b = max(a + 1, min(int(n["end"] * 25) - 1, a + 75)); up = [m["pitch"] for m in P if m["pitch"] > n["pitch"] and min(m["end"], n["end"]) - max(m["start"], n["start"]) > .5 * (n["end"] - n["start"])]
        own, sh = [], []
        for h in range(1, nh + 1):
            f = f0(n["pitch"]) * h
            if f * 1.02 / df + 2 >= len(S): break
            near = any(abs(f / f0(u) - max(1, round(f / f0(u)))) < .03 * max(1, round(f / f0(u))) for u in up); (sh if near else own).append(pk(a, b, f))
        out.append(20 * np.log10((np.mean(sorted(own)[-2:]) + 1e-6) / (max(sh) + 1e-6)) if own and sh else None)
    return out


def clean_poly(P, path, thr=-20.0, low=60):
    """drop notes below middle C that have no energy of their own"""
    S, df = spec(path); s = support(P, S, df); return [n for n, v in zip(P, s) if n["pitch"] >= low or v is None or v > thr]
