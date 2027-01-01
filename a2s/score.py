"""Recording -> score: python -m a2s.score song.mp3 --out FOLDER [--title T] [--ensemble]"""
import argparse, json, subprocess
from pathlib import Path
import numpy as np, soundfile as sf
from sheetsage2_refined.heads import load_head
from a2s.notate import clean, layout
from a2s.instruments import ALL, shift, left_hand
from a2s.beats import grid as beat_grid, steady, STEADY
N = "C C♯ D E♭ E F F♯ G A♭ A B♭ B".split(); nm = lambda p: N[p % 12] + str(p // 12 - 1)


def grid(ns, M=None, heard=None):
    """melody in seconds -> written grid shared by all parts: notes in beats, metres, tempo marks and a seconds->beats map"""
    Ms, L, votes = layout(ns, M, heard=heard); pos = 0.0; cur = last = None; ev, mt, tm, A = [], [], [], []
    for sec, b, bpm, ph, empty, M in L:
        if M != cur: mt.append((pos, M)); cur = M
        at0 = pos; pos += empty * M + ph
        for n, d, q0 in zip(sec, b, bpm):
            q = round(q0)
            if last is None or abs(q - last) / last > .12: tm.append((pos, q)); last = q
            sound = min(d, max(.5, round((n["end"] - n["start"]) * q0 / 60 * 2) / 2)); sound = d if d - sound <= max(.5, .2 * d) else sound
            A.append((n["start"], pos)); ev.append(dict(start=pos, end=pos + sound, pitch=n["pitch"])); pos += d
        A.append((max(sec[-1]["end"], A[-1][0] + .05), A[-1][1] + sound)); pos += -(pos - at0) % M
    t, p = map(np.array, zip(*A)); lastM = L[-1][5]
    def to_beat(x):
        x = np.asarray(x, float); y = np.interp(x, t, p); return np.where(x < t[0], p[0] + (x - t[0]) * tm[0][1] / 60, np.where(x > t[-1], p[-1] + (x - t[-1]) * last / 60, y))
    to_sec = lambda y: np.where(np.asarray(y) > p[-1], t[-1] + (np.asarray(y) - p[-1]) * 60 / last, np.interp(y, p, t))
    info = dict(meters=[f"{x}/4" for x in Ms], bpm=round(float(np.median([q for x in L for q in x[2]]))))
    return dict(ev=ev, mt=mt, tm=tm, end=pos, M=lastM, to_beat=to_beat, to_sec=to_sec, info=info)


def key_of(ns):
    """key signature needing the fewest accidentals, weighted by duration"""
    from music21 import key
    w = np.bincount([n["pitch"] % 12 for n in ns], [n["end"] - n["start"] for n in ns], 12); w = w / w.sum()
    return key.KeySignature(min(range(-6, 7), key=lambda k: sum(w[p] for p in range(12) if (p - 7 * k) % 12 not in (0, 2, 4, 5, 7, 9, 11)) + .002 * abs(k)))


def barlines(g):
    b = [0.0]
    while b[-1] < g["end"] - 1e-6: b.append(b[-1] + [M for at, M in g["mt"] if at <= b[-1] + 1e-6][-1])
    return b


def keys(ns, g, change=9.0):
    """key signatures along the piece, [(beat, KeySignature)]: a new one only at a barline and only if it saves many accidentals (beats of notes outside the key)"""
    from music21 import key
    b = np.array(barlines(g)); W = np.zeros((len(b) - 1, 12))
    for n in ns:
        for i in range(max(0, np.searchsorted(b, n["start"], "right") - 1), len(W)):
            if b[i] >= n["end"]: break
            W[i, n["pitch"] % 12] += min(b[i + 1], n["end"]) - max(b[i], n["start"])
    K = range(-6, 7); O = np.array([[p for p in range(12) if (p - 7 * k) % 12 not in (0, 2, 4, 5, 7, 9, 11)] for k in K]); C = W[:, O].sum(2) / max(1, W.sum() / b[-1]) + .002 * np.abs(np.array(K)) / len(W); D = C[0]; H = []
    for c in C[1:]: z = D[:, None] + change * (1 - np.eye(len(K))); H.append(z.argmin(0)); D = z.min(0) + c
    q = [int(D.argmin())]
    for h in H[::-1]: q.append(int(h[q[-1]]))
    q = q[::-1]; return [(float(b[i]), key.KeySignature(K[k])) for i, k in enumerate(q) if i == 0 or k != q[i - 1]]


def compound(ev, g):
    """are the bars of three beats really two groups of three half beats (6/8)? yes if the middle of the bar is struck more often than beats two and three"""
    b = np.array(barlines(g)); M = np.diff(b); s = np.array([e["start"] for e in ev]); i = np.clip(np.searchsorted(b, s + 1e-6) - 1, 0, len(M) - 1); f = (s - b[i])[M[i] == 3]; n = lambda x: int((np.abs(f - x) < .01).sum())
    return n(1.5) >= 8 and n(1.5) > .5 * (n(1) + n(2))  # folk songs of known metre: 1% of those in 3/4 are misread, and all in 6/8 with enough notes are found


nks = lambda k: f"{abs(k.sharps)} {'flat' if k.sharps < 0 else 'sharp'}{'' if abs(k.sharps) == 1 else 's'}" if k.sharps else "no sharps or flats"


def metre(g):
    """decides between 3/4 and 6/8 and updates what the app shows"""
    g["six"] = compound(g["ev"], g)
    if g["six"]: g["info"] = dict(g["info"], meters=["6/8" if m == "3/4" else m for m in g["info"]["meters"]], bpm=round(g["info"]["bpm"] / 1.5))


def accidentals(m, K):
    """a sharp, flat or natural is written only when the key signature, or the bar so far, does not already say it"""
    from music21 import pitch
    for b in m.getElementsByClass("Measure"):
        k = [k for x, k in K if x <= b.offset + 1e-6][-1]; said = {}
        for x in b.notes:
            for q, t in [(n.pitch, n.tie) for n in (x.notes if x.isChord else [x])]:
                alt = q.accidental.alter if q.accidental else 0; sig = k.accidentalByStep(q.step); now = said.get((q.step, q.octave), sig.alter if sig else 0); held = t is not None and t.type in ("stop", "continue")
                if q.accidental is None: q.accidental = pitch.Accidental("natural")
                q.accidental.displayStatus = alt != now and not held
                if not held: said[q.step, q.octave] = alt


def part(ns, g, ks, name, cl, k=0, marks=True, staff=False):
    """notes in beats -> music21 part; checks that every bar is full and no notes overlap"""
    from music21 import stream, note, chord, meter as mt, key, clef, tempo, expressions, instrument
    K = ks if isinstance(ks, list) else [(0.0, ks)]; six = g.get("six")
    def sp(m, at): return (["C", "D-", "D", "E-", "E", "F", "G-", "G", "A-", "A", "B-", "B"] if [k for x, k in K if x <= at + 1e-6][-1].sharps < 0 else ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"])[m % 12] + str(m // 12 - 1)
    P = (stream.PartStaff if staff else stream.Part)(); P.partName = name; I = getattr(instrument, next((v.xml for v in ALL.values() if v.name == name), "Viola" if name == "Viola" else "Violin"))(); I.partName = name; P.insert(0, I); P.insert(0, getattr(clef, cl)()); [P.insert(at, key.KeySignature(k.sharps)) for at, k in K]
    for at, M in g["mt"]: P.insert(at, mt.TimeSignature("6/8" if six and M == 3 else f"{M}/4"))
    if marks:
        for at, q in g["tm"]: P.insert(at, tempo.MetronomeMark(number=round(q / 1.5), referent=1.5) if six else tempo.MetronomeMark(number=q))
    bars = barlines(g)
    assert abs(bars[-1] - g["end"]) < 1e-6, (bars[-1], g["end"])
    def rest(a, b):  # rests split at barlines
        cut = [a] + [x for x in bars if a < x < b] + [b]
        for x, y in zip(cut, cut[1:]): P.insert(x, note.Rest(quarterLength=y - x))
    pos = 0.0
    for n in sorted(ns, key=lambda n: n["start"]):
        assert n["start"] >= pos - 1e-6, (name, n, pos)
        if n["start"] > pos: rest(pos, n["start"])
        x = chord.Chord([sp(p, n["start"]) for p in n["pitches"]], quarterLength=n["end"] - n["start"]) if len(n.get("pitches", ())) > 1 else note.Note(sp(n["pitch"] + k, n["start"]), quarterLength=n["end"] - n["start"])
        if n.get("trem"): x.expressions.append(expressions.Tremolo(numberOfMarks=3))
        P.insert(n["start"], x); pos = n["end"]
    if pos < g["end"]: rest(pos, g["end"])
    m = P.makeMeasures().makeTies()
    for b in m.getElementsByClass("Measure"):  # no double dots: 3.5 beats = 3 + 0.5 tied
        for x in list(b.notesAndRests):
            if x.quarterLength == 3.5: o = x.offset; u, v = x.splitAtQuarterLength(.5 if o % 1 else 3); b.remove(x) if u is not x else None; (b.insert(o, u) if u is not x else None); b.insert(o + u.quarterLength, v)
        if six and b.barDuration.quarterLength == 3:  # in 6/8 the middle of the bar must be visible
            for x in list(b.notesAndRests):
                if x.offset < 1.5 - 1e-6 and x.offset + x.quarterLength > 1.5 + 1e-6 and x.quarterLength < 3: o = x.offset; u, v = x.splitAtQuarterLength(1.5 - o); b.remove(x) if u is not x else None; (b.insert(o, u) if u is not x else None); b.insert(1.5, v)
    accidentals(m, K)
    for b in m.getElementsByClass("Measure"): assert abs(sum(x.quarterLength for x in b.notesAndRests) - b.barDuration.quarterLength) < 1e-6, (name, b.number)
    return m


def save(parts, path, title, composer):
    from music21 import stream, metadata, layout as ly
    s = stream.Score(); s.metadata = metadata.Metadata(title=title, composer=composer)
    for p in parts: s.insert(0, p)
    if len(parts) > 1: s.insert(0, ly.StaffGroup(parts, symbol="bracket" if len(parts) > 2 else "brace", name=None if len(parts) > 2 else parts[0].partName))
    s.write("musicxml", str(path)); return len(parts[0].getElementsByClass("Measure"))


def snapper(g, S):
    """seconds -> beats: the melody onset if one is near; otherwise whole beats where things move slowly, half beats where they are dense"""
    on = np.array([e["start"] for e in g["ev"]]); S = np.sort(g["to_beat"](S)) if len(S) else np.zeros(0); S = S[np.r_[True, np.diff(S) > .2]] if len(S) else S
    def h(x):
        y = float(g["to_beat"](x)); k = on[np.abs(on - y).argmin()]
        if abs(k - y) <= .5: return float(k)
        slow = not ((np.abs(S - y) > .2) & (np.abs(S - y) < 1.5)).any(); return float(round(y)) if slow else round(y * 2) / 2
    return h


def plan(ns, M=None, B=None):
    """rhythm and metre come from the melody the model found; notes added in gaps sit on that grid"""
    core = [dict(n, end=n.get("fine0", n["end"])) for n in ns if not n.get("riempita")]; ok = B is not None and len(B[1]) > 3; g = beat_grid(core, B, M) if ok and steady(B[0]) >= STEADY else grid(core, M, B if ok else None)  # a steady beat is followed as it is heard; a free one only helps the search
    h = snapper(g, [n["start"] for n in ns]); ev = []; it = iter(g["ev"])
    for n in ns:
        if n.get("riempita"): a, b = h(n["start"]), h(n["end"])
        else: e = next(it); a, b = e["start"], h(n["end"]) if "fine0" in n else e["end"]; b = max(b, e["end"])
        if b > a: ev.append(dict(start=a, end=b, pitch=n["pitch"]))
    for x, y in zip(ev, ev[1:]): x["end"] = min(x["end"], y["start"])
    g["ev"] = [e for e in ev if e["end"] > e["start"]]; over = g["ev"][-1]["end"] - g["end"]; g["end"] += max(0, int(np.ceil(over / g["M"] - 1e-6))) * g["M"]
    assert len(g["ev"]) >= len(core), "melody notes lost"
    return g


def solo(ns, path, title, M=None, composer="", B=None, inst="cello", P=()):
    """one instrument: the main melody. The piano also gets the notes underneath, for the left hand"""
    I = ALL[inst]; ns = clean(ns) if not any(k in n for n in ns for k in ("riempita", "fine0", "struck")) else ns; k = shift(ns, inst); g = plan(ns, M, B); left = []
    if inst == "piano":
        h = snapper(g, [n["start"] for n in P]); near = [dict(start=max(0.0, h(n["start"])), end=min(g["end"], h(n["end"])), pitch=n["pitch"]) for n in P]; near = [n for n in near if n["end"] > n["start"] and not any(m["pitch"] % 12 == n["pitch"] % 12 and abs(m["pitch"] - n["pitch"]) < 1 and m["start"] < n["end"] and n["start"] < m["end"] for m in g["ev"])]
        left = left_hand([dict(m, pitch=m["pitch"] + k) for m in g["ev"]], near)
    ks = keys(g["ev"] + [dict(x, pitch=p) for x in left for p in x["pitches"]], g); metre(g); parts = [part(g["ev"], g, ks, I.name, I.clef, k, staff=bool(left))] + ([part(left, g, ks, I.name, "BassClef", marks=False, staff=True)] if left else [])
    nb = save(parts, path, title, composer); p = [n["pitch"] + k for n in ns]; sec = lambda x: [dict(start=float(g["to_sec"](x["start"])), end=float(g["to_sec"](x["end"])), pitch=q) for q in x["pitches"]]
    return dict(bars=nb, **g["info"], key=", then ".join(nks(q) for _, q in ks), octave_shift=k // 12, range=[nm(min(p)), nm(max(p))]), ns, k, g, [y for x in left for y in sec(x)]


def quartet(ns, P, out, stem, title, M=None, composer="", B=None):
    """quartet: melody to violin I, the other notes shared out between the parts; the cello has its own line"""
    from a2s.voices import assign, V, RANGE
    ns = clean(ns) if not any(k in n for n in ns for k in ("riempita", "fine0", "struck")) else ns; g = plan(ns, M, B); B = []; h = snapper(g, [n["start"] for n in P])
    for n in P:
        p = n["pitch"]; p += 12 * max(0, -(-(36 - p) // 12)); a, b = max(0.0, h(n["start"])), h(n["end"])
        if b > a and not any(x["pitch"] == p and x["start"] < b and a < x["end"] for x in B): B.append(dict(start=a, end=b, pitch=p, trem=n["trem"]))
    e = max([n["end"] for n in B] + [g["end"]]); g["end"] += max(0, int(np.ceil((e - g["end"]) / g["M"] - 1e-6))) * g["M"]
    vs = assign(g["ev"], B); ks = keys(g["ev"] + B, g); metre(g); cl = ("TrebleClef", "TrebleClef", "AltoClef", "BassClef"); src = {(n["pitch"]) for n in B + g["ev"]}
    for v in vs: assert all(n["pitch"] in src for n in v)
    nb = save([part(v, g, ks, V[i], cl[i], marks=i == 0) for i, v in enumerate(vs)], out / f"{stem}_quartet.musicxml", title, composer)
    save([part(vs[3], g, ks, V[3], cl[3])], out / f"{stem}_cello.musicxml", title, composer)
    sec = [[dict(start=float(g["to_sec"](n["start"])), end=float(g["to_sec"](n["end"])), pitch=n["pitch"]) for n in v] for v in vs]
    c = [n["pitch"] for n in vs[3]] or [0]
    return dict(bars=nb, **g["info"], key=", then ".join(nks(k) for _, k in ks), range=[nm(min(c)), nm(max(c))], parts={V[i]: len(v) for i, v in enumerate(vs)}), sec, g


def sound(parts, dur, sr=24000):
    """[(midi program, notes, velocity)] -> mono audio; MuseScore's sounds if installed, otherwise a plain synthetic tone"""
    import a2s.synth as S
    if Path(S.SF).exists():
        old, S.DUR = S.DUR, dur
        try: return S.render([(g, [(n["start"], min(dur, n["end"]), n["pitch"], v, None) for n in ns if n["start"] < dur - .05]) for g, ns, v in parts])
        finally: S.DUR = old
    y = np.zeros(int(dur * sr) + sr)
    for _, ns, vel in parts:
        for n in ns:
            i = int(n["start"] * sr); t = np.arange(int((n["end"] - n["start"] + .12) * sr)) / sr; f = 440 * 2 ** ((n["pitch"] - 69) / 12)
            g = vel / 100 * sum(np.sin(h * 2 * np.pi * f * t) / h ** 1.6 for h in range(1, 9) if h * f < sr / 2) * np.minimum(1, t / .06) * np.minimum(1, (len(t) / sr - t) / .12); y[i : i + len(t)] += g[: len(y) - i]
    return y[: int(dur * sr)]


def overlay(audio, parts, out, sr=24000):
    """left channel: the recording; right channel: the score, on the recording's own timing"""
    import librosa
    x, _ = librosa.load(audio, sr=sr); y = sound(parts, len(x) / sr, sr)[: len(x)]; y = np.pad(y, (0, len(x) - len(y)))
    norm = lambda z, a: z / (np.abs(z).max() + 1e-9) * a; sf.write(out, np.stack([norm(x, .8), norm(y, .8)], 1), sr)


ORCHESTRA = "violin,viola,cello,contrabass,string_ensemble,french_horn,trombone,voice,timpani"
STEPS = ("Listening for the melody", "Picking out every note", "Working out the rhythm", "Engraving the score")


class NoMelody(ValueError): pass


def muscriptor():
    import shutil
    return shutil.which("muscriptor") or next((str(p) for p in [Path.home() / ".local/bin/muscriptor"] if p.exists()), None)


ALONE = ("acoustic_guitar", "flute", "acoustic_piano")  # one of these playing alone: the melody model does better without the vote of MuScriptor (results/instruments.txt)


def transcribe(audio, out, title=None, composer="", ensemble=False, meter=None, instruments=ORCHESTRA, melody_only=False, poly_json=None, poly_melody=None, keep=None, feat=None, head=None, vote=1.0, inst="cello", tuned=None, step=lambda i: None):
    """recording -> files in `out`. Returns the summary, also saved as <name>.json"""
    audio, o = Path(audio), Path(out); o.mkdir(parents=True, exist_ok=True); st = audio.stem; T = title or st; step(0)
    from a2s.model import probs, DEC
    from a2s.feats import HEAD
    from sheetsage2_refined.melody import line_notes
    B = None
    if feat: pr = probs(load_head(Path(head or HEAD)), np.load(feat))
    else:
        from a2s.feats import load_waveform, SR
        from a2s.listen import listen
        from a2s.beats import track
        w = load_waveform(audio, SR); pr = listen(w, [head] if head else (), lora=not head, tuned=tuned); B = track(w)
    end = len(pr["melody_pitch"]) / 25; P = None; step(1)
    if ensemble or not melody_only:
        from a2s.voices import poly
        from a2s.ghost import clean_poly
        pj = Path(poly_json or o / f"{st}_poly.json")
        if not pj.exists():
            m = muscriptor()
            if not m: raise RuntimeError("MuScriptor is not installed. Run `uv tool install muscriptor`, then try again.")
            r = subprocess.run([m, "transcribe", str(audio), "--model", "medium", "-f", "json", "-o", str(pj)] + (["--instruments", instruments] if instruments else []), capture_output=True, text=True)
            if r.returncode: raise RuntimeError("MuScriptor could not read this recording: " + (r.stderr.strip().splitlines() or ["no details"])[-1][:200])
        P = clean_poly(poly(pj), str(audio))
    step(2)
    if melody_only or instruments in ALONE: ns = clean(line_notes(pr, **DEC))
    else:
        from a2s.fuse import fuse
        from a2s.complete import octaves, fill, repeats
        Q = clean_poly(poly(poly_melody), str(audio)) if poly_melody else P; ns = repeats(clean(line_notes(fuse(pr, Q, vote, vote), **DEC)), Q, pr["melody_on"])
        if keep: x, y = map(float, keep[1:]); ns = sorted([n for n in ns if not x <= n["start"] < y] + [n for n in json.load(open(keep[0]))["note"] if x <= n["start"] < y], key=lambda n: n["start"])
        if len(ns) > 1: ns = fill(octaves(ns, Q), P, end)
    if len(ns) < 2: raise NoMelody("No melody found. Try a recording where one tune stands out clearly.")
    if ensemble:
        info, parts, g = quartet(ns, P, o, st, T, meter, composer, B); line = parts[3]; step(3)
        overlay(audio, [(40, parts[0], 100), (40, parts[1], 72), (41, parts[2], 72), (42, line, 84)], o / f"{st}_quartet.wav"); overlay(audio, [(42, line, 100)], o / f"{st}_cello.wav"); N_ = parts; inst, left = "cello", []
    else:
        info, ns, k, g, left = solo(ns, o / f"{st}_{inst}.musicxml", T, meter, composer, B, inst, P or ()); line = [dict(start=n["start"], end=n["end"], pitch=n["pitch"] + k) for n in ns]; step(3)
        overlay(audio, [(ALL[inst].midi, line, 100)] + ([(0, left, 66)] if left else []), o / f"{st}_{inst}.wav"); N_ = ns
    r = dict(title=T, ensemble=bool(ensemble), instrument=inst, info=info, note=N_, line=line, left=left, beats=[round(float(g["to_sec"](q / 2)), 3) for q in range(int(g["end"] * 2) + 1)])
    json.dump(r, open(o / f"{st}.json", "w"), ensure_ascii=False, indent=1); return r


if __name__ == "__main__":
    a = argparse.ArgumentParser(description="Recording -> score. Default: solo cello playing the main melody; --for picks another instrument. With --ensemble: string quartet, and the cello gets its own part.")
    a.add_argument("audio"); a.add_argument("--out", required=True, help="folder for the results"); a.add_argument("--title", "--titolo"); a.add_argument("--composer", "--autore", default="")
    a.add_argument("--for", "--per", dest="inst", default="cello", choices=list(ALL), help="instrument that will play the part"); a.add_argument("--ensemble", nargs="?", const="quartet", choices=["quartet", "quartetto"]); a.add_argument("--meter", "--misura", type=int, choices=(3, 4, 5, 6), help="beats per bar, if you know it")
    a.add_argument("--instruments", "--strumenti", default=ORCHESTRA, help="instruments in the recording (names from `muscriptor list-instruments`); naming them helps a lot")
    a.add_argument("--melody-only", "--semplice", action="store_true", help="melody model alone, without MuScriptor"); a.add_argument("--poly", help="MuScriptor notes already computed (JSON)"); a.add_argument("--poly-melody", "--poly-melodia"); a.add_argument("--keep", "--fisso", nargs=3, metavar=("JSON", "FROM", "TO"), help="keep this stretch of an earlier result"); a.add_argument("--feat"); a.add_argument("--head", help="use this melody head alone, once (default: all the models, averaged)"); a.add_argument("--tuned", help="a model made with a2s.finetune, averaged with the others"); a.add_argument("--vote", "--voto", type=float, default=1); a = a.parse_args()
    r = transcribe(a.audio, a.out, a.title, a.composer, bool(a.ensemble), a.meter, a.instruments, a.melody_only, a.poly, a.poly_melody, a.keep, a.feat, a.head, a.vote, a.inst, a.tuned, lambda i: print(STEPS[i], flush=True)); print(json.dumps(r["info"], ensure_ascii=False))
