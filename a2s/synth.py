"""Synthetic orchestral/cinematic clips with a known melody. Usage: python -m a2s.synth OUT N SEED0 PROCS"""
import sys, json, random, multiprocessing as mp
from pathlib import Path
import numpy as np, soundfile as sf
from scipy.signal import fftconvolve, butter, sosfilt
SF = "/Applications/MuseScore 4.app/Contents/Resources/sound/MS Basic.sf3"
SR, DUR = 24000, 30.0
LEAD = [52, 53, 54, 52, 53, 40, 40, 41, 42, 42, 48, 49, 68, 69, 70, 71, 73, 60, 56, 57, 110, 79]
PAD = [48, 49, 50, 51, 52, 89, 91, 92, 94, 95, 19, 48, 49, 61, 42, 41, 60]
PLUCK = [46, 45, 0, 11, 47, 8]


def corpus_items():
    """[(melody[(beat, dur, midi)], accompaniment[(beat, dur, midi)] or None)]. Bach chorales and folk songs from the music21 corpus."""
    from music21 import corpus, converter
    items = []
    for i, c in enumerate(corpus.chorales.Iterator(returnType="stream")):
        parts = [[(float(n.offset), float(n.quarterLength), n.pitch.midi) for n in p.flatten().stripTies().notes if n.isNote] for p in c.parts]
        if len(parts) >= 4 and all(parts[:4]): items.append((parts[0], [x for p in parts[1:4] for x in p], [p for p in parts[1:4]]))
    folk = 0
    for path in corpus.getComposer("essenFolksong") + corpus.getComposer("ryansMammoth")[:150]:
        try: s = converter.parse(path)
        except Exception: continue
        for sc in (s.scores if hasattr(s, "scores") else [s]):
            m = [(float(n.offset), float(n.quarterLength), n.pitch.midi) for n in sc.flatten().stripTies().notes if n.isNote and n.quarterLength > 0]
            if len(m) > 16: items.append((m, None, None)); folk += 1
            if folk > 2500: return items
    return items


def harmonise(mel, r):
    """Held chords of 2-8 beats containing the longest melody note of the stretch (scale estimated from the notes)."""
    pcs = {p % 12 for _, _, p in mel}; end = mel[-1][0] + mel[-1][1]; out = []; b = mel[0][0]; prev = None
    while b < end:
        L = r.choice([2, 3, 4, 4, 6, 8]); seg = [(min(o + d, b + L) - max(o, b), p) for o, d, p in mel if o < b + L and o + d > b]
        if seg:
            top = max(seg)[1] % 12; c = []
            for q in ((0, 3, 7), (0, 4, 7)):
                for inv in q:
                    root = (top - inv) % 12; ch = [(root + i) % 12 for i in q]
                    c.append((sum(x in pcs for x in ch) + r.random() + (.5 if prev and set(ch) & set(prev) else 0), ch))
            prev = max(c)[1]
            if r.random() < .25: prev = prev + [(prev[0] + r.choice([2, 5, 10])) % 12]  # suspensions and ninths, typical of film music
            out += [(b, L, pc) for pc in prev]
        b += L
    return out


def warp(n_beats, r):
    """beat -> seconds, free tempo: wandering bpm plus holds."""
    bpm = np.exp(r.uniform(np.log(38), np.log(120))); amt = r.choice([0, .05, .12, .25]); x = 0; t = [0.0]
    for _ in range(int(n_beats * 4) + 8):
        x = .9 * x + r.gauss(0, amt * .45); hold = r.uniform(1.5, 4) if r.random() < amt * .08 else 1
        t.append(t[-1] + 60 / bpm / 4 * np.exp(np.clip(x, -.7, .7)) * hold)
    t = np.array(t); return lambda b: float(np.interp(b * 4, np.arange(len(t)), t))


def render(tracks):
    """tracks: [(program, [(t0, t1, midi, vel, slide_da|None)])] -> mono"""
    import tinysoundfont
    s = render.s = getattr(render, "s", None) or tinysoundfont.Synth(samplerate=SR, gain=0)
    if not hasattr(render, "id"): render.id = s.sfload(SF)
    ev = []
    for ch, (prog, ns) in enumerate(tracks):
        ch = ch + (ch >= 9); s.program_select(ch, render.id, 0, prog); s.pitchbend_range(ch, 12); s.pitchbend(ch, 8192)
        for a, b, p, v, sl in ns:
            if a >= DUR: continue
            ev.append((b, 0, ch, p, 0)); ev.append((a, 2, ch, p, v))
            if sl:
                d, w = sl
                for k in range(9): ev.append((a + w * k / 8, 1, ch, None, int(8192 + 8191 * np.clip(d * (1 - k / 8) / 12, -1, 1))))
    ev.sort(key=lambda e: (e[0], e[1])); out = []; pos = 0
    for t, kind, ch, p, v in ev:
        n = int(min(t, DUR) * SR) - pos
        if n > 0: out.append(np.frombuffer(bytes(s.generate(n)), np.float32).reshape(-1, 2).mean(1)); pos += n
        if kind == 0: s.noteoff(ch, p)
        elif kind == 1: s.pitchbend(ch, v)
        else: s.noteon(ch, p, v)
    n = int(DUR * SR) - pos
    if n > 0: out.append(np.frombuffer(bytes(s.generate(n)), np.float32).reshape(-1, 2).mean(1))
    s.sounds_off() if hasattr(s, "sounds_off") else [s.notes_off(c) for c in range(16)]
    s.generate(SR)
    return np.concatenate(out)[: int(DUR * SR)].astype(np.float64)


def rms(x): return np.sqrt(np.mean(x ** 2)) + 1e-9


def make(args):
    out, seed, item = args; r = random.Random(seed); rng = np.random.default_rng(seed); mel, acc, parts = item
    if parts and r.random() < .45:  # the melody may sit in the tenor or bass, not only on top
        k = r.choice([1, 2]); acc = [x for i, p in enumerate(parts) if i != k for x in p] + mel; mel = parts[k]
    lead = r.choice(LEAD); W = warp(mel[-1][0] + mel[-1][1], r)
    i0 = r.randrange(max(1, len(mel) - 12)); b0 = mel[i0][0]; T0 = W(b0) - r.uniform(0, 3); tr = r.randint(-6, 6)
    mean = np.mean([p for _, _, p in mel]); lo, hi = {42: (45, 62), 70: (45, 60), 57: (48, 62), 60: (50, 65), 41: (55, 70), 53: (55, 76), 52: (55, 78)}.get(lead, (60, 82))
    octs = [o for o in range(-3, 4) if lo <= mean + tr + 12 * o <= hi]; octv = r.choice(octs) if octs else round((np.mean([lo, hi]) - mean - tr) / 12)
    gliss = r.random() < .35; ns, lab, prev = [], [], None
    for o, d, p in mel[i0:]:
        a, b = W(o) - T0, W(o + d) - T0
        if a >= DUR: break
        q = p + tr + 12 * octv; gap = r.uniform(0, .06) * (b - a); sl = None
        if gliss and prev and 0 < abs(prev - q) <= 7 and r.random() < .6: sl = (prev - q, min(.35, .4 * (b - a)))
        ns.append((max(a, 0), b - gap, q, r.randint(60, 115), sl)); lab.append((max(a, 0), b - gap, q)); prev = q
    if r.random() < .3 and len(ns) > 4:  # a stretch without melody: the model must also know when to stay silent
        c = r.uniform(6, 22); L = r.uniform(3, 7); keep = [not (c < n[0] < c + L) for n in ns]; ns = [n for n, k in zip(ns, keep) if k]; lab = [n for n, k in zip(lab, keep) if k]
    x = render([(lead, ns)]); x /= rms(x)
    if r.random() < .15:  # weaker octave doubling: the label stays on the strong line
        y = render([(r.choice(LEAD), [(a, b, p + r.choice([12, -12]), v, s) for a, b, p, v, s in ns])]); x += y / rms(y) * 10 ** (r.uniform(-14, -6) / 20)
    if r.random() > .06:
        ac = acc if acc else harmonise(mel, r); tracks = {}
        for o, d, p in ac:
            a, b = W(o) - T0, W(o + d) - T0
            if b <= 0 or a >= DUR: continue
            v = r.randrange(3); p = p + tr if acc else p + tr % 12 + 12 * r.choice([3, 4, 4, 5, 5, 6])
            if acc: p += 12 * r.choice([0, 0, 0, -1, 1])
            tracks.setdefault(v, []).append((max(a, 0), b, int(np.clip(p, 24, 100)), r.randint(45, 100), None))
        tr2 = [(r.choice(PAD if r.random() < .8 else PLUCK), t) for t in tracks.values()]
        if r.random() < .35: q = (min((p for _, _, p in ac), default=0) + tr) % 12 + 24 + r.choice([0, 12]); tr2.append((r.choice([43, 48, 89, 95]), [(0, DUR, q, 90, None)]))  # drone
        if r.random() < .2: g = r.uniform(.25, 1.2); tr2.append((47, [(g * k, g * k + .2, 36 + r.randint(0, 7), 80, None) for k in range(int(DUR / g))]))
        if tr2: y = render(tr2); x += y / rms(y) * 10 ** (r.uniform(-10, 3) / 20)
    if r.random() < .85:
        rt = np.exp(r.uniform(np.log(.6), np.log(6))); n = int(min(rt, 5) * SR); ir = rng.standard_normal(n) * 10 ** (-3 * np.arange(n) / SR / rt); ir = sosfilt(butter(2, r.uniform(2500, 9000), fs=SR, output="sos"), ir)
        w = fftconvolve(x, ir)[: len(x)]; x = x + w / rms(w) * rms(x) * r.uniform(.15, 1.1)
    if r.random() < .3: x = sosfilt(butter(1, r.uniform(1500, 8000), fs=SR, output="sos"), x)
    x = x / rms(x) + rng.standard_normal(len(x)) * 10 ** (r.uniform(-60, -28) / 20)
    x = x / np.abs(x).max() * r.uniform(.1, .95)
    sf.write(out / f"s{seed:06d}.flac", x, SR); json.dump(lab, open(out / f"s{seed:06d}.json", "w"))


if __name__ == "__main__":
    out, n, s0, procs = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]); out.mkdir(parents=True, exist_ok=True)
    cache = out.parent / "corpus.json"
    if not cache.exists(): json.dump(corpus_items(), open(cache, "w"))
    items = json.load(open(cache)); r = random.Random(0); r.shuffle(items)
    ch = [i for i in items if i[1]]; fo = [i for i in items if not i[1]]
    val = s0 >= 900000  # validation uses pieces never seen in training
    pick = lambda L, rr: rr.choice(L[-len(L) // 10:] if val else L[: -len(L) // 10])
    jobs = [(out, s0 + k, pick(ch if random.Random(s0 + k).random() < .55 else fo, random.Random(s0 + k + 7))) for k in range(n) if not (out / f"s{s0+k:06d}.json").exists()]
    with mp.get_context("spawn").Pool(procs) as p:
        for i, _ in enumerate(p.imap_unordered(make, jobs)):
            if i % 100 == 0: print(i, len(jobs), flush=True)
    print("corali", len(ch), "canti", len(fo), "fatti", len(jobs))
