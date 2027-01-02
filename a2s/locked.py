"""Reference melodies of the locked test (docs/locked_test.md). Uses scores and annotations only, no system under test.

  python -m a2s.locked build DATA LOCKED ALIGNED OUT     -> OUT/<recording>.npz and OUT/recordings.json
  python -m a2s.locked check OUT                         is the energy where the references say? (spectrum only)
  python -m a2s.locked sum OUT                           what is in it, and the fingerprint of the references

Each reference has, at 100 Hz: `f0` (Hz, 0 = no melody, -1 = left out) and `any` (128 bits: every pitch played by an instrument marked as melody; for the voice, its note).
"""
import csv, hashlib, json, sys
from pathlib import Path
import numpy as np
from a2s.new_data import far, hold, rwc

hz = lambda m, cents=0.0: 440 * 2 ** ((np.asarray(m, float) - 69 + cents / 100) / 12)


def bits(T, notes):
    a = np.zeros((T, 128), bool)
    for s, e, k in notes: a[int(s * 100):max(int(s * 100) + 1, int(e * 100)), int(round(k))] = True
    return np.packbits(a, 1)


def orchestra(D, L, S):
    au = {f"mo{i}": L / f"mo{i}.ogg" for i in range(1, 5)} | {f"tc{i + 1}": f for i, f in enumerate(sorted((L / "Musopen DVD/Tchaikovsky - Symphony Pathetique").glob("*.mp3")))}
    for n, f in au.items():
        if not (S / f"{n}.npz").exists(): continue
        z = np.load(S / f"{n}.npz"); T = int(z["secs"][-1] * 100); y = np.zeros(T)
        for a, b, k in z["line"]: y[int(a * 100):int(b * 100)] = hz(k, z["cents"])
        t = np.arange(T) / 100; bad = np.abs(z["bar_secs"] - z["bar_secs2"]) > .25; out = np.zeros(T, bool)
        for i in np.flatnonzero(bad[:-1] | bad[1:]): out[int(z["bar_secs"][i] * 100):int(z["bar_secs"][i + 1] * 100)] = True
        y[out] = -1; yield n, f, y, bits(T, z["any"]), dict(part="orchestra", group=n, bars_left_out=int((bad[:-1] | bad[1:]).sum()), bars=len(bad) - 1)


def popular(D):
    who = {x: s for s, v in rwc(D)[0].items() for x in v}
    for r in rwc(D)[1]:
        f = np.loadtxt(D / f"rwc-annotations/01_annotations_preprocessed/melody/RWC-P/{r}.csv", delimiter=";", skiprows=1)[:, 1]; l = hold(f); y = np.where(far(l) < 0, -1, f)
        a = np.zeros((len(f), 128), bool); i = np.flatnonzero(l > 0); a[i, l[i]] = True; yield r, D / f"rwcp/{r}.wav", y, np.packbits(a, 1), dict(part="popular", group=who[r])


def classical(D):
    W = D / "swd"; tune = {}
    for r in csv.DictReader(open(W / "03_ExtraMaterial/ann_audio_globalkey-tuning.csv"), delimiter=";"): tune[r["WorkID"], r["PerformanceID"]] = r
    for f in sorted((W / "01_RawData/audio_wav").glob("*.wav")):
        w, p = f.stem.rsplit("_", 1); N = [(float(r["start"]), float(r["end"]), int(r["pitch"])) for r in csv.DictReader(open(W / f"02_Annotations/ann_audio_note/{f.stem}.csv"), delimiter=";") if r["instrument"] == "voice"]
        T = int(max(e for _, e, _ in N) * 100) + 100; l = np.zeros(T, int)
        for a, b, k in N: l[int(a * 100):int(b * 100)] = np.maximum(l[int(a * 100):int(b * 100)], k)
        c = 1200 * np.log2(float(tune[w, p]["Tuning"]) / 440); y = np.where(far(l) < 0, -1, np.where(l > 0, hz(l, c), 0)); yield f.stem, f, y, bits(T, N), dict(part="classical", group=w, singer=p, cents=c)


def energy(a):
    """share of frames in which the harmonics of the reference are stronger than those one and two semitones away, in place and with the reference moved by 3 s"""
    import librosa
    n, f, ref = a; y = np.load(ref)["f0"]; i = np.flatnonzero(y > 0); i = i[np.random.default_rng(0).permutation(len(i))[:1500]]; x, sr = librosa.load(f, sr=11025); pad = np.pad(x, 2048); w = np.hanning(4096)
    def share(t, f0):
        t = np.minimum((t * sr / 100).astype(int), len(x) - 1); S = np.log1p(np.abs(np.fft.rfft(np.stack([pad[k:k + 4096] * w for k in t]), 1 << 14)) * 10); g = []
        for d in (0, -2, -1, 1, 2):
            b = np.round(np.outer(f0 * 2 ** (d / 12), np.arange(1, 7)) * (1 << 14) / sr).astype(int); g.append(np.where(b < S.shape[1], np.take_along_axis(S, np.minimum(b, S.shape[1] - 1), 1), 0) @ (.85 ** np.arange(6)))
        return float((np.argmax(g, 0) == 0).mean())
    return n, share(i, y[i]), share((i + 300) % len(y), y[i])


if __name__ == "__main__":
    if sys.argv[1] == "check":
        from multiprocessing import Pool
        O = Path(sys.argv[2]); J = json.load(open(O / "recordings.json"))
        with Pool(3) as P: R = P.map(energy, [(n, m["audio"], O / f"{n}.npz") for n, m in J.items()], 1)
        for p in ("orchestra", "popular", "classical"):
            r = [x for x in R if J[x[0]]["part"] == p]; v = np.array([x[1:] for x in r]); print(f"{p}: in place {v[:, 0].mean():.2f}, moved by 3 s {v[:, 1].mean():.2f} (chance .20); weakest", [(x[0], round(x[1], 2), round(x[2], 2)) for x in sorted(r, key=lambda x: x[1])[:7]])
        sys.exit()
    O = Path(sys.argv[5] if sys.argv[1] == "build" else sys.argv[2]); J = {}
    if sys.argv[1] == "build":
        D, L, S = map(Path, sys.argv[2:5]); O.mkdir(parents=True, exist_ok=True)
        for g in (orchestra(D, L, S), popular(D), classical(D)):
            for n, f, y, a, m in g: np.savez_compressed(O / f"{n}.npz", f0=y.astype(np.float32), any=a); J[n] = dict(m, audio=str(f), sha256=hashlib.sha256(y.astype(np.float32).tobytes() + a.tobytes()).hexdigest()[:16])
        json.dump(J, open(O / "recordings.json", "w"), indent=0)
    J = json.load(open(O / "recordings.json")); print(hashlib.sha256("".join(J[n]["sha256"] for n in sorted(J)).encode()).hexdigest()[:16], len(J), "recordings")
    for p in ("orchestra", "popular", "classical"):
        R = [(n, np.load(O / f"{n}.npz")["f0"]) for n in J if J[n]["part"] == p]
        if p == "orchestra": print("\n".join(f"  {n}: {len(y) / 100:.0f} s, melody {(y > 0).mean():.2f}, left out {(y < 0).mean():.2f}, bars {J[n]['bars_left_out']}/{J[n]['bars']}" for n, y in R))
        y = np.concatenate([x for _, x in R]); m = 69 + 12 * np.log2(y[y > 0] / 440); print(p, len(R), f"{len(y) / 3600 / 100:.2f} h, melody {(y > 0).mean():.2f}, none {(y == 0).mean():.2f}, left out {(y < 0).mean():.2f}, MIDI {np.percentile(m, [5, 50, 95]).round(1)}")
