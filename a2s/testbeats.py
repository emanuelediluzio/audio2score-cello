"""Written rhythm of folk songs rendered with a free tempo: rhythm search on the notes alone against the beats heard in the recording.
python -m a2s.testbeats render|track|score [dev]   (data/folk; dev: other songs, to develop on; "solo" is the melody alone, "chords" adds one held chord per bar)"""
import json, random, sys
from pathlib import Path
import numpy as np
DEV = "dev" in sys.argv; D = Path(__file__).resolve().parent.parent / ("data/folk_dev" if DEV else "data/folk"); SEEDS = [k for s in ((0, 500, 900) if DEV else (1000, 2000, 3000)) for k in range(s, s + 10)]  # the songs of a2s.testmeter


def build(seed):
    import soundfile as sf; from music21 import corpus, converter; from a2s import synth
    r = random.Random(seed); P = list(corpus.getComposer("essenFolksong")); sc = converter.parse(r.choice(P)).scores; out = []
    for j, x in enumerate(r.sample(list(sc), min(14, len(sc)))):
        t = x.flatten().getElementsByClass("TimeSignature"); n = [q for q in x.flatten().stripTies().notes if q.isNote and q.quarterLength > 0][:30]
        if len(t) != 1 or t[0].ratioString not in ("3/4", "4/4") or len(n) < 20: continue
        m = int(t[0].numerator); end = n[-1].offset + n[-1].quarterLength; W = synth.warp(end + 1, r); on = [W(q.offset) + r.gauss(0, .02) for q in n] + [W(end)]
        bar = sorted({float(z.offset) for z in x.recurse().getElementsByClass("Measure") if z.offset < end}); pcs = {q.pitch.pitchClass for q in n}; ch = []
        for a, b in zip(bar, bar[1:] + [end]):
            seg = [(min(q.offset + q.quarterLength, b) - max(q.offset, a), q.pitch.midi) for q in n if q.offset < b and q.offset + q.quarterLength > a]
            if seg: top = max(seg)[1] % 12; ch += [(a, b, pc) for pc in max(([(top - i + k) % 12 for k in c] for c in ((0, 3, 7), (0, 4, 7)) for i in c), key=lambda c: sum(p in pcs for p in c) + .1 * r.random())]
        synth.DUR = on[-1] + 1; lead = (r.choice([40, 42, 68, 71, 73]), [(a, max(a + .08, b - .02), q.pitch.midi, 92, None) for a, b, q in zip(on, on[1:], n)]); pad = (r.choice([48, 49, 19, 0]), [(W(a), W(b) - .03, 48 + pc, 66, None) for a, b, pc in ch])
        for k, tr in (("solo", [lead]), ("chords", [lead, pad])): y = synth.render(tr); sf.write(D / f"{seed}_{j}_{k}.wav", y / np.abs(y).max() * .8, synth.SR)
        json.dump(dict(on=on, ql=[float(q.quarterLength) for q in n], m=m), open(D / f"{seed}_{j}.json", "w")); out.append(j)
    return len(out)


def score(f):
    """[true metre, then for each condition: share of right durations, metre]"""
    from a2s.notate import metric; from a2s.beats import grid, steady, STEADY
    s = json.load(open(f)); on, tr = s["on"], np.array(s["ql"]); ns = [dict(start=a, end=b, pitch=60) for a, b in zip(on, on[1:])]; pf = float(np.clip(60 / (np.median(np.diff(on)) / 2), 50, 100))
    right = lambda b: float(max(np.mean(np.isclose(np.asarray(b, float), tr[:-1] * g)) for g in (.25, .5, 1, 2, 4)))
    def search(B=None): r = {m: metric(ns, m, pf, heard=B) for m in (3, 4, 5, 6)}; M = min(r, key=lambda m: r[m][0]); return [right(r[M][1][:-1]), M]
    base = search(); o = [s["m"], *base]
    for k in ("solo", "chords"):
        B = [np.array(x) for x in json.load(open(f.with_name(f"{f.stem}_{k}.beats")))]
        if len(B[1]) <= 3: o += base * 3 + [0]; continue  # too few downbeats heard: notes alone, as in the application
        g = grid(ns, B); mt = g["mt"]; L = np.diff([a for a, _ in mt] + [g["end"]]); w = {}
        for (_, m), l in zip(mt, L): w[m] = w.get(m, 0) + l
        bars, mix = [right(np.diff([x["start"] for x in g["ev"]])), max(w, key=w.get)], search(B); st = steady(B[0]) >= STEADY; o += bars + mix + (bars if st else mix) + [st]
    return o


if __name__ == "__main__":
    from multiprocessing import Pool
    D.mkdir(parents=True, exist_ok=True); F = sorted(D.glob("*.json"))
    if sys.argv[1] == "render":
        with Pool(6) as p: print("songs", sum(p.imap_unordered(build, SEEDS, 1)))
    elif sys.argv[1] == "track":
        from a2s.beats import tracker; from a2s.feats import load_waveform, SR
        T = tracker()
        for f in F:
            for k in ("solo", "chords"):
                c = D / f"{f.stem}_{k}.beats"
                if not c.exists(): json.dump([x.tolist() for x in T(load_waveform(D / f"{f.stem}_{k}.wav", SR))], open(c, "w"))
    else:
        with Pool(6) as p: o = np.array(p.map(score, F, 4), float)
        rng = np.random.default_rng(0); I = [rng.integers(len(o), size=len(o)) for _ in range(5000)]; ci = lambda d: np.percentile([d[i].mean() for i in I], [2.5, 97.5]).round(3); ok = lambda c: ((o[:, c + 1] % 3 == 0) == (o[:, 0] % 3 == 0)) * 1.0
        print("songs", len(o), "| always duple:", np.mean(o[:, 0] == 4).round(3), "| steady beat: solo", o[:, 9].mean().round(3), "chords", o[:, 16].mean().round(3))
        for k, c in (("notes alone", 1), ("solo: bars heard", 3), ("solo: search + beats", 5), ("solo: system", 7), ("chords: bars heard", 10), ("chords: search + beats", 12), ("chords: system", 14)):
            d, e, q = o[:, c] - o[:, 1], ok(c) - ok(1), ok(c); print(f"{k:23s} durations {o[:, c].mean():.3f} ({d.mean():+.3f} {ci(d)}) | duple or triple right {q.mean():.3f} ({e.mean():+.3f} {ci(e)}), in 3/4 {q[o[:, 0] == 3].mean():.3f}, in 4/4 {q[o[:, 0] == 4].mean():.3f}")
