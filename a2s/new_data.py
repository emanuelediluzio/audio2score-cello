"""Training pieces from whole symphonies and songs, kept apart from the locked test (docs/locked_test.md).

  python -m a2s.new_data songs  DATA                the 20 locked songs of RWC-P (whole singers, ten songs each by men and women, drawn once)
  python -m a2s.new_data build  DATA SYM OUT SRC    40 s pieces: OUT/<name>.flac (24 kHz, mono) and OUT/<SRC>.npz with the labels at 100 Hz

Labels are MIDI numbers, 0 = no melody, -1 = not known (the loss skips it). SRC: symph (Beethoven 9, MCTL scores aligned by a2s.symphony), song (RWC-P), mdb (MDB-melody-synth),
bsd (Beethoven's other eight symphonies; SYM is then the model of a2s.selector): a label only where the learned choice of the melody instrument and the plain rule
"highest but flutes" give the same note, which on symphonies the choice was not trained on is right about 87% of the time.
"""
import csv, json, random, subprocess, sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np

SEC = 40


def rwc(D):
    """-> {singer: [song]} by sex, and the locked songs"""
    R = [r for r in csv.DictReader(open(D / "rwc-annotations/metadata.csv"), delimiter=";") if r["CollID"] == "P"]; by = defaultdict(lambda: defaultdict(list)); locked = []
    for r in R: by["F" if "female" in r["SingerInformation"].lower() and "1 male" not in r["SingerInformation"] else "M"][r["Artist"]].append(r["RWCID"])
    for s in "FM":
        a = sorted(by[s]); random.Random(0).shuffle(a); n = 0
        for x in a:
            if n + len(by[s][x]) <= 10: locked += by[s][x]; n += len(by[s][x])
    return {**by["F"], **by["M"]}, sorted(locked)


def hold(f, width=15):
    """f0 (Hz, 0 = unvoiced) at 100 Hz -> the semitone of each frame: running median of the pitch, so that vibrato does not change the note"""
    m = np.where(f > 0, 69 + 12 * np.log2(np.maximum(f, 1) / 440), np.nan); p = np.pad(m, width, constant_values=np.nan); w = np.lib.stride_tricks.sliding_window_view(p, 2 * width + 1)
    import warnings
    with warnings.catch_warnings(): warnings.simplefilter("ignore"); q = np.nanmedian(w, 1)
    return np.where(f > 0, np.round(q), 0).astype(int)


def far(lab, sec=1.0):
    """silences longer than 2 x sec: another instrument may have the tune there, which these annotations do not say"""
    n = int(sec * 100); v = np.convolve(lab > 0, np.ones(2 * n + 1), "same") > 0; return np.where(v | (lab > 0), lab, -1)


def cut(src, wav, lab, out, name, **meta):
    lab = np.asarray(lab); K = []
    for k in range(int(np.ceil(len(lab) / 100 / SEC))):
        y = lab[k * SEC * 100:(k + 1) * SEC * 100]
        if len(y) < 1000 or (y > 0).mean() < .1: continue
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", str(k * SEC), "-t", str(len(y) / 100), "-i", str(wav), "-ac", "1", "-ar", "24000", "-sample_fmt", "s16", str(out / f"{name}_{k}.flac")], check=True); K.append((f"{name}_{k}", y.astype(np.int16), dict(src=src, **meta)))
    return K


def apart(D, z, n, c):
    """seconds between our bar starts and those of the Beethoven Symphony Dataset (nan where unknown); its bar numbers may run one or two off ours"""
    R = [r for r in csv.DictReader(open(D / f"BSD_1.0/03_NoteAnnotations/Note-Level-Alignment/Beethoven_Op125-0{n[2]}_{c}.csv"), delimiter=";") if r["start_sec"]]; by = defaultdict(list); T = z["bar_secs"]; best = np.full(len(T), np.nan)
    for r in R:
        m = float(r["start_meas"])
        if abs(m - round(m)) < 1e-3: by[round(m)].append(float(r["start_sec"]))
    if n == "be2": return best                                                                                   # repeats: numbers do not tell which time
    import warnings
    E = np.array([[abs(T[j] - np.median(by[no + 1 + o])) if len(by[no + 1 + o]) > 2 else np.nan for j, no in enumerate(z["bar_no"])] + [np.nan] for o in range(-3, 4)]); w = 20; P = np.pad(E, ((0, 0), (w, w)), constant_values=np.nan)
    with warnings.catch_warnings(): warnings.simplefilter("ignore"); near = np.nanmedian(np.lib.stride_tricks.sliding_window_view(P, 2 * w + 1, 1), 2)      # the shift of the numbers is that of the 40 bars around, never of a single bar
    return E[np.nan_to_num(near, nan=1e9).argmin(0), np.arange(len(T))]


PARTS = {"Violin 1": "vn1", "Violin 2": "vn2", "Viola": "va", "Violoncello": "vc", "Cello": "vc", "Contrabassoon": "cb", "Contrabass": "db", "Double Bass": "db", "Piccolo": "pi", "Timpani": "ti"}
WINDS = {"Flute": "fl", "Oboe": "oboe", "Clarinet": "cl", "Bassoon": "bn", "Horn": "hn", "Trumpet": "tp", "Trombone": "tb"}


def staff(p):
    p = p.strip()
    for k, v in PARTS.items():
        if p.startswith(k): return v
    for k, v in WINDS.items():
        if k in p: return v.replace("oboe", "ob") + "".join(c for c in p.split("in")[0] if c.isdigit())
    return "xx"


def beethoven(f, M):
    """aligned notes of one recording -> line [(start, end, midi)] in seconds where the two choices agree, and [(start, end)] of everything that sounds"""
    from a2s.selector import table, choose
    from a2s.symphony import top
    R = [r for r in csv.DictReader(open(f), delimiter=";") if r["start_sec"] and r["pitch"]]; N0 = sorted({staff(r["part"]) for r in R} - {"xx", "ti"}); N = []; q = defaultdict(list)
    for r in R:
        a, d = float(r["start_quarter"]), 4 * float(r["duration_quarter"]);      # onsets are in quarters, durations in whole notes
        q[round(a * 24)].append(float(r["start_sec"]))
        if staff(r["part"]) in N0: N.append((a, a + max(d, .05), int(float(r["pitch"])), N0.index(staff(r["part"]))))
    end = max(n[1] for n in N); s, b, X = table(N, N0, end); P = np.full((len(N0), int(np.ceil(end)) + 1), np.nan); P[s, b] = M.predict_proba(X)[:, 1]
    k = np.array(sorted(q)); t = np.maximum.accumulate([np.median(q[x]) for x in k]); last = float(max(float(r["end_sec"]) for r in R)); sec = lambda x: np.interp(x, np.r_[k / 24, max(end, k[-1] / 24 + .01)], np.r_[t, max(last, t[-1] + .01)])
    r = 12; G = []
    for L in (top(N, N0), top(choose(P, N, N0), N0)):
        y = np.zeros(int(end * r) + 2, int)
        for a, b, m in L: y[int(round(a * r)):int(round(b * r))] = m
        G.append(y)
    y = np.where((G[0] == G[1]), G[0], -1); T = int(last * 100) + 1; g = (np.interp(np.arange(T) / 100, sec(np.arange(len(y)) / r), np.arange(len(y)))).astype(int); return y[g.clip(0, len(y) - 1)]


def jobs(D, sym, src):
    if src == "bsd":
        import joblib
        M = joblib.load(sym); B = D.parent / "new2/BSD_1.0"; W = {"55": "Beethoven-S3", "67": "Beethoven-S5", "92": "Beethoven-S7"}
        for w in sorted((B / "02_Audio/wav_44100").glob("*.wav")):
            n = w.stem; f = B / f"03_NoteAnnotations/Note-Level-Alignment/{n}.csv"
            if f.exists(): yield w, beethoven(f, M), n.replace("-", "m"), dict(fold=-9, group=W.get(str(int(n.split("Op")[1][:3])), n.split("-")[0]))        # ORCHSET has excerpts of 3, 5 and 7: the training script gives them their fold
    if src == "song":
        singers, locked = rwc(D); a = sorted(s for s in singers if not set(singers[s]) & set(locked)); random.Random(0).shuffle(a)
        for i, s in enumerate(a):
            for r in singers[s]:
                f = np.loadtxt(D / f"rwc-annotations/01_annotations_preprocessed/melody/RWC-P/{r}.csv", delimiter=";", skiprows=1)[:, 1]; yield D / f"rwcp/{r}.wav", far(hold(f)), r, dict(fold=i % 4, group=s)
    if src == "mdb":
        B = D / "mdb/MDB-melody-synth"; W = sorted(p for p in (B / "audio_mix").glob("*.wav") if not p.name.startswith("._") and not any(x in p.name for x in ("Beethoven", "Grieg")))   # these two may be works of ORCHSET
        g = sorted({p.name.split("_")[0] if "MusicDelta" not in p.name else p.name.split("_MIX")[0] for p in W}); random.Random(0).shuffle(g)
        for p in W:
            q = p.name.split("_MIX")[0]; w = q.split("_")[0] if "MusicDelta" not in q else q; a = np.loadtxt(next((B / "annotation_melody").glob(q + "_*.csv")), delimiter=","); t = np.arange(int(a[-1, 0] * 100)) / 100; f = a[np.searchsorted(a[:, 0], t).clip(0, len(a) - 1), 1]; yield p, far(hold(f)), "mdb_" + q, dict(fold=g.index(w) % 4, group=w)
    if src == "symph":
        for p in sorted(Path(sym).glob("be*.npz")):
            z = np.load(p); n, c = p.stem.split("_"); T = int(z["secs"][-1] * 100); y = np.zeros(T, int); wav = D / f"BSD_1.0/02_Audio/wav_44100/Beethoven_Op125-0{n[2]}_{c}.wav"
            for a, b, k in z["line"]: y[int(a * 100):int(b * 100)] = k
            bad = (np.abs(z["bar_secs"] - z["bar_secs2"]) > .25) | (np.nan_to_num(apart(D, z, n, c)) > .25)
            for i in np.flatnonzero(bad[:-1] | bad[1:]): y[int(z["bar_secs"][i] * 100):int(z["bar_secs"][i + 1] * 100)] = -1
            yield wav, y, p.stem, dict(fold=-9, group="Beethoven-S9", kind=n)                                    # the fold of ORCHSET's Beethoven 9, set by the training script


if __name__ == "__main__":
    D = Path(sys.argv[2])
    if sys.argv[1] == "songs": s, l = rwc(D); print(len(l), " ".join(x[4:] for x in l)); print({k: len(v) for k, v in s.items() if set(v) & set(l)}); sys.exit()
    out, src = Path(sys.argv[4]), sys.argv[5]; out.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(4) as P: R = [x for r in P.map(lambda j: cut(src, j[0], j[1], out, j[2], **j[3]), jobs(D, sys.argv[3], src)) for x in r]
    np.savez_compressed(out / f"{src}.npz", **{n: y for n, y, _ in R}); json.dump({n: m for n, _, m in R}, open(out / f"{src}.json", "w"))
    L = np.concatenate([y for _, y, _ in R]); print(src, len(R), "pieces", f"{len(L) / 360000:.1f} h; melody {(L > 0).mean():.2f}, none {(L == 0).mean():.2f}, unknown {(L < 0).mean():.2f}; median {np.median(L[L > 0]):.0f}; folds", np.bincount([max(0, m["fold"]) for *_, m in R]))
