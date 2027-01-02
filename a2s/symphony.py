"""Melody lines of whole symphonies, from the MCTL score annotations, in the time of a recording.

  python -m a2s.symphony check MCTL            how well the scores were read
  python -m a2s.symphony align MCTL PIECE AUDIO OUT.npz

The MCTL Symphony Dataset says, for every instrument, in which beats it carries the melody. The reference is the
highest marked instrument other than flute and piccolo, which mostly double the tune an octave above it, and these
where they are alone: on the passages of Beethoven 9 and Dvorak 9 that ORCHSET also has, this gives the octave its
listeners chose for 86% of the notes, against 52% for the plain highest. `any` keeps every marked instrument. Repeats are written out in the scores, and
performances leave some of them out, so every combination is aligned coarsely and the cheapest one is kept.
Needs synctoolbox for `align`.
"""
import csv, itertools, re, sys, xml.etree.ElementTree as ET
from fractions import Fraction
from pathlib import Path
import numpy as np

STEP = dict(C=0, D=2, E=4, F=5, G=7, A=9, B=11)
# instruments of the staves, in score order; fl12 = both flutes on one staff, vn1-2 = lower half of divided first violins
M = "fl1 ob1 ob2 bn1 bn2 hn1 hn2 hn1 hn2 tp1 tp2 ti vn1 vn2 va vc db"
D = "fl1 fl2 ob1 ob2 cl1 cl2 bn1 bn2 hn1 hn2 hn3 hn4 tp1 tp2"
STAVES = {
 "mo1": M, "mo2": M, "mo3": M, "mo4": M,
 "be1": "fl1 fl2 ob1 ob2 cl1 cl2 bn1 bn2 hn12 hn34 tp12 ti vn1 vn2 va vc db",
 "be2": "fl12 ob12 cl12 bn12 hn12 hn34 tp12 tb12 tb3 ti vn1 vn2 va vc db",
 "be3": "fl12 ob12 cl12 bn12 hn12 hn34 tp12 ti vn1 vn2 va vc db",
 "be4": "pi fl12 ob12 cl12 bn12 cb hn12 hn34 tp12 tb12 tb3 ti xx xx xx vn1 vn2 va vc db so ao to bo sc ac tc bc",
 "tc1": "pi fl123 ob12 cl12 bn12 hn12 hn34 tp12 tb12 tb3 tu ti vn1 vn2 va vc db",
 "tc2": "fl123 ob12 cl12 bn12 hn12 hn34 tp12 tb12 tb3 tu ti vn1 vn2 va vc db",
 "tc3": "fl1 fl2 pi ob12 cl1 cl2 bn12 hn12 hn34 tp12 tb12 tb3 tu ti xx xx vn1-1 vn1-2 vn2-1 vn2-2 va-1 va-2 vc-1 vc-2 db-1 db-2 vn1 vn2 va vc db",
 "tc4": "fl1 fl2 fl3 ob12 cl1 cl2 bn12 hn12 hn34 tp12 tb12 tb3 tu ti xx vn1 vn2 va va-1 va-2 vc vc-1 vc-2 db db-1 db-2",
 "dv1": D + " tb1 tb2 tb3 ti vn1 vn2 va vc db",
 "dv2": "fl1 fl2 ob1 ob2 ca cl1 cl2 bn1 bn2 hn1 hn2 hn3 hn4 tp1 tp2 tb1 tb3 tb2 tu ti vn1 vn2 va vc db",
 "dv3": D + " ti xx vn1 vn2 va vc db",
 "dv4": D + " tb1 tb2 tb3 ti xx vn1 vn2 va vc db"}
FAMILY = [("altotrombone", "tb1"), ("tenortrombone", "tb2"), ("basstrombone", "tb3"), ("trombone", "tb"), ("contrabassoon", "cb"), ("bassoon", "bn"), ("bassdrum", "xx"),
 ("sopranosolo", "so"), ("altosolo", "ao"), ("tenorsolo", "to"), ("baritonesolo", "bo"), ("basssolo", "bo"), ("sopranochoir", "sc"), ("altochoir", "ac"), ("tenorchoir", "tc"), ("basschoir", "bc"),
 ("englishhorn", "ca"), ("coranglais", "ca"), ("flute", "fl"), ("piccolo", "pi"), ("oboe", "ob"), ("clarinet", "cl"), ("horn", "hn"), ("piccolotrumpet", "tp"), ("trumpet", "tp"), ("tuba", "tu"), ("timpani", "ti"),
 ("violin", "vn"), ("violoncello", "vc"), ("cello", "vc"), ("viola", "va"), ("doublebass", "db"), ("bass", "db"), ("cymbal", "xx"), ("tamtam", "xx"), ("triangle", "xx"), ("piatti", "xx")]
DACAPO = {"mo3": (0, 59), "dv3": None}


def code(layer):
    """flute1 -> fl1, violin1-2 -> vn1-2, viola2 -> va-2 (the strings below the violins are numbered when divided)"""
    n = re.sub(r"[ _]", "", layer.lower())
    for k, c in sorted(FAMILY, key=lambda x: -len(x[0])):
        if n.startswith(k):
            r = n[len(k):]
            return c + ("-" + r if c in ("va", "vc", "db") and r and "-" not in r else r)
    raise SystemExit(f"unknown layer {layer}")


def match(staff, layer):
    a, b = (re.fullmatch(r"([a-z]+)(\d*)(?:-(\d))?", x).groups() for x in (staff, layer))
    return a[0] == b[0] and (not a[1] or not b[1] or bool(set(a[1]) & set(b[1]))) and (not a[2] or not b[2] or a[2] == b[2])


def num(s): return float(Fraction(s))


def read_xml(path, stretch=False):
    """staves [[(bar, onset, duration, midi, tied from before)]] in quarter notes inside the bar at sounding pitch, bar lengths, and the order of the bars with repeats.
    `stretch`: staves in different meters (12/8 against 4/4) share the bar, which then has the length of 4/4."""
    root = ET.parse(path).getroot(); staves = []; lengths = []; nominal = []; beat = 4.0
    for bar in root.find("part").findall("measure"):
        q = bar.find("attributes/time")
        if q is not None and q.findtext("beats"): beat = 4 * sum(map(int, q.findtext("beats").split("+"))) / int(q.findtext("beat-type"))
        nominal.append(beat)
    for p in root.findall("part"):
        div, shift, rows, L = 1, {}, [], []
        for m, bar in enumerate(p.findall("measure")):
            t = last = top = 0.0
            for e in bar:
                if e.tag == "attributes":
                    if e.findtext("divisions"): div = float(e.findtext("divisions"))
                    for tr in e.findall("transpose"): shift[tr.get("number", "")] = int(tr.findtext("chromatic") or 0) + 12 * int(tr.findtext("octave-change") or 0)
                elif e.tag in ("backup", "forward"): t += (1 if e.tag == "forward" else -1) * float(e.findtext("duration")) / div
                elif e.tag == "note":
                    if e.find("grace") is not None: continue
                    d = float(e.findtext("duration") or 0) / div
                    if e.find("chord") is None: last = t; t += d
                    q = e.find("pitch")
                    if q is not None:
                        k = 12 * (int(q.findtext("octave")) + 1) + STEP[q.findtext("step")] + int(float(q.findtext("alter") or 0)) + shift.get(e.findtext("staff") or "", shift.get("", 0))
                        rows.append([m, last, d, k, "stop" in {x.get("type") for x in e.findall("tie")}])
                top = max(top, t)
            L.append(round(top * 48) / 48)
        staves.append(rows); lengths.append(L)
    lengths = np.array(lengths)
    size = np.array([n if (c >= n - .05).any() else c.max() for c, n in zip(lengths.T, nominal)])      # shorter only where no staff fills the bar
    if stretch:
        whole = np.where(lengths.max(0) >= 3.95, 4, lengths.max(0))
        for rows, L in zip(staves, lengths):
            for r in rows: f = whole[r[0]] / L[r[0]]; r[1] *= f; r[2] *= f
        size = whole
    # order with repeats, and for every repeated section the places of its first pass
    bars = root.find("part").findall("measure"); order = []; first = []; i = begin = 0; done = set(); at = 0
    ends = {}; cur = None
    for m, bar in enumerate(bars):
        for l in bar.findall("barline"):
            e = l.find("ending")
            if e is not None and e.get("type") == "start": cur = e.get("number")
        if cur: ends[m] = cur
        for l in bar.findall("barline"):
            e = l.find("ending")
            if e is not None and e.get("type") != "start": cur = None
    while i < len(bars):
        q = [l.find("repeat").get("direction") for l in bars[i].findall("barline") if l.find("repeat") is not None]
        if "forward" in q and i != begin: begin, at = i, len(order)
        if ends.get(i) == "1" and any(j in done for j in range(i, len(bars)) if all(ends.get(x) == "1" for x in range(i, j + 1))): i += 1; begin, at = i, len(order); continue
        order.append(i)
        if "backward" in q and i not in done: done.add(i); first.append((at, len(order))); i = begin; continue
        if "backward" in q: begin, at = i + 1, len(order)
        i += 1
    return staves, size, order, first


def read_csv(folder):
    out = {}
    for f in sorted(Path(folder).glob("*.csv")):
        rows = [{k.lower(): v for k, v in r.items() if k} for r in csv.DictReader(open(f, encoding="utf-8", errors="replace"))]
        out[f.stem] = [[num(r["onset"]), num(r["offset"]), int(r["midi_number"])] for r in rows if r["midi_number"]]
    return out


def layers(folder):
    out = {}
    for f in sorted(Path(folder).glob("*.csv")):
        if f.stem == "all": continue
        out[f.stem] = [(num(r["onset"]), num(r["offset"]), "mel" in (r["role"] or "")) for r in csv.DictReader(open(f)) if r["onset"] and r["offset"]]
    return out


class Piece:
    def __init__(self, root, name):
        d = Path(root) / "mctl_symphony_dataset" / name; self.name = name; self.names = STAVES[name].split()
        self.staves, self.size, self.order, self.first = read_xml(d / "sheet.xml", stretch=name == "tc3")
        assert len(self.names) == len(self.staves), (name, len(self.names), len(self.staves))
        self.roles = {code(k): v for k, v in layers(d / "annotations/layers").items() if v}
        self.layers = {k: [x[:2] for x in v if x[2]] for k, v in self.roles.items() if any(x[2] for x in v)}
        self.start = np.r_[0, np.cumsum(self.size[self.order])]                       # beats of every place of the unfolded score
        self.bars = [[] for _ in self.size]
        for s, rows in enumerate(self.staves):
            for m, a, n, k, tie in rows: self.bars[m].append((a, n, k, s, tie))
        self.slip = self.slips()

    def slips(self, reach=32, price=100.0):
        """In places the role tables run some beats early or late against the notes. For every beat of the unfolded score, the shift that makes
        the instruments play when the tables say they have a role (any role), changing as rarely as possible."""
        v = list(range(len(self.order))); notes, t = self.play(v); T = int(np.ceil(t[-1])); S = 2 * reach + 1; gain = np.zeros((T, S))
        for s, n in enumerate(self.names):
            spans = [x for l, sp in self.roles.items() if n != "xx" and match(n, l) for x in sp]
            if not spans: continue
            on = np.zeros(T, bool); role = np.zeros(T + 2 * reach, bool)
            for a, b, _, q, _ in notes:
                if q == s: on[int(a + 1e-3):max(int(a + 1e-3) + 1, int(np.ceil(b - 1e-3)))] = True
            for a, b, _ in spans: role[max(0, int(round(a)) + reach):max(0, int(round(b)) + reach)] = True
            for d in range(S): gain[:, d] += on == role[d:d + T]
        best = gain[0] - price * (np.arange(S) != reach); back = np.zeros((T, S), int)
        for i in range(1, T):
            j = best.argmax(); stay = best >= best[j] - price; back[i] = np.where(stay, np.arange(S), j); best = np.where(stay, best, best[j] - price) + gain[i]
        path = [int(best.argmax())]
        for i in range(T - 1, 0, -1): path.append(int(back[i][path[-1]]))
        self.agree = (gain[:, reach].sum() / gain.shape[0], gain[np.arange(T), path[::-1]].sum() / gain.shape[0])
        return np.array(path[::-1]) - reach

    def variants(self):
        """orders of the places of the unfolded score that a performance may follow"""
        n = len(self.order); out = []
        for keep in itertools.product((1, 0), repeat=len(self.first)):
            drop = {i for (a, b), k in zip(self.first, keep) if not k for i in range(a, b)}; v = [i for i in range(n) if i not in drop]; tag = "".join(map(str, keep)) or "-"
            if self.name == "mo3":                                                    # minuet again after the trio, usually without repeats
                once = [max(i for i in range(n) if self.order[i] == m) for m in range(59)]
                twice = [i for i in range(n) if self.order[i] < 59]
                out += [(tag + "+dc", v + once), (tag + "+dcrep", v + twice)]
            else: out.append((tag, v))
        return out

    def play(self, v):
        """all notes [onset, offset, midi, staff, place] in beats along the order v, and the start of every place"""
        t = np.r_[0, np.cumsum([self.size[self.order[i]] for i in v])]; notes = []; held = {}
        for j, i in enumerate(v):
            for a, n, k, s, tie in sorted(self.bars[self.order[i]]):
                a += t[j]; h = held.get((s, k))
                if tie and h is not None and abs(notes[h][1] - a) < .03: notes[h][1] = a + n
                else: held[s, k] = len(notes); notes.append([a, a + n, k, s, i])
        return notes, t

    def marked(self, notes, v, t):
        """notes whose staff carries the melody at that place of the score"""
        place = {i: t[j] for j, i in enumerate(v)}; by = {}; out = []
        for s, n in enumerate(self.names): by[s] = [(l, span) for l, span in self.layers.items() if n != "xx" and match(n, l)]
        groups = {}
        for x in notes: groups.setdefault((x[3], round(x[0] * 48), x[4]), []).append(x)
        for (s, _, i), g in groups.items():
            # the same place may be heard twice (da capo): onset relative to the bar
            j = max(k for k in range(len(t) - 1) if t[k] <= g[0][0] + 1e-6) if v.count(i) > 1 else None
            b = self.start[i] + g[0][0] - (t[j] if j is not None else place[i]) + 1e-3
            b += self.slip[min(int(b), len(self.slip) - 1)]
            who = {l for l, span in by[s] for a, e in span if a <= b < e}
            if not who: continue
            players = re.sub(r"\D", "", self.names[s].split("-")[0]); lead = len(players) < 2 or any(re.sub(r"\D", "", l.split("-")[0])[:1] in ("", players[0]) for l in who)
            out += g if lead else [min(g, key=lambda x: x[2])]
        return sorted(out)


def top(notes, names=None, least=0.0):
    """the note that leads at every moment, as notes: the highest one, flutes and piccolo only when nothing else sounds (`names`: staves)"""
    high = (lambda i: 0) if names is None else (lambda i: names[notes[i][3]][:2] not in ("fl", "pi"))
    cut = sorted({x for n in notes for x in n[:2]}); out = []; live = []; todo = sorted(range(len(notes)), key=lambda i: notes[i][0]); q = 0
    for a, b in zip(cut, cut[1:]):
        while q < len(todo) and notes[todo[q]][0] <= a + 1e-9: live.append(todo[q]); q += 1
        live = [i for i in live if notes[i][1] > a + 1e-9]
        if not live: continue
        i = max(live, key=lambda i: (high(i), notes[i][2], notes[i][0]))
        if out and out[-1][3] == i and abs(out[-1][1] - a) < 1e-9: out[-1][1] = b
        else: out.append([a, b, notes[i][2], i])
    return [(a, b, k) for a, b, k, _ in out if b - a > least]


def align(piece, audio, say=print):
    """best order, seconds of every beat (beats, seconds), semitones by which the recording is sharp, cost"""
    import librosa, pandas as pd
    from synctoolbox.dtw.mrmsdtw import sync_via_mrmsdtw
    from synctoolbox.dtw.utils import compute_optimal_chroma_shift, shift_chroma_vectors, make_path_strictly_monotonic
    from synctoolbox.feature.chroma import pitch_to_chroma, quantize_chroma, quantized_chroma_to_CENS
    from synctoolbox.feature.csv_tools import df_to_pitch_features, df_to_pitch_onset_features
    from synctoolbox.feature.dlnco import pitch_onset_features_to_DLNCO
    from synctoolbox.feature.pitch import audio_to_pitch_features
    from synctoolbox.feature.pitch_onset import audio_to_pitch_onset_features
    from synctoolbox.feature.utils import estimate_tuning
    FS, R = 22050, 50
    y, _ = librosa.load(audio, sr=FS, mono=True); dur = len(y) / FS; cents = estimate_tuning(y, FS)
    P = audio_to_pitch_features(f_audio=y, Fs=FS, tuning_offset=cents, feature_rate=R, verbose=False); C = quantize_chroma(f_chroma=pitch_to_chroma(f_pitch=P))
    O = pitch_onset_features_to_DLNCO(f_peaks=audio_to_pitch_onset_features(f_audio=y, Fs=FS, tuning_offset=cents, verbose=False), feature_rate=R, feature_sequence_length=C.shape[1], visualize=False)
    small = quantized_chroma_to_CENS(C, 101, 25, R)[0]; found = []
    def frame(v):
        notes, t = piece.play(v); k = dur / t[-1]
        return notes, t, k, pd.DataFrame([(a * k, max(b * k - a * k, .02), m, 1.0, "x") for a, b, m, *_ in notes if b > a], columns=["start", "duration", "pitch", "velocity", "instrument"])
    for tag, v in piece.variants():
        c = quantize_chroma(f_chroma=pitch_to_chroma(f_pitch=df_to_pitch_features(frame(v)[3], feature_rate=R))); q = quantized_chroma_to_CENS(c, 101, 25, R)[0]
        s = int(compute_optimal_chroma_shift(small, q)); cost = 1 - small.T @ np.roll(q, s, 0)
        D, wp = librosa.sequence.dtw(C=cost, step_sizes_sigma=np.array([[1, 1], [1, 2], [2, 1], [1, 0], [0, 1]]), weights_add=np.array([0, 0, 0, .15, .15]), weights_mul=np.array([1, 1.5, 1.5, 1, 1]))
        found.append((float(D[-1, -1] / sum(cost.shape)), tag, v, s))
    found.sort(key=lambda x: x[0]); say(piece.name, Path(audio).name, f"{dur:.0f}s tuning {cents:+d} cents;", " ".join(f"{t}:{c:.4f}(shift {s})" for c, t, _, s in found[:4]))
    cost, tag, v, s = found[0]; notes, t, k, df = frame(v); semis = (s + 6) % 12 - 6
    c = quantize_chroma(f_chroma=pitch_to_chroma(f_pitch=df_to_pitch_features(df, feature_rate=R)))
    o = pitch_onset_features_to_DLNCO(f_peaks=df_to_pitch_onset_features(df), feature_rate=R, feature_sequence_length=c.shape[1], visualize=False)
    c2 = shift_chroma_vectors(c, s); arg = dict(input_feature_rate=R, step_weights=np.array([1.5, 1.5, 2.0]), threshold_rec=10 ** 6, verbose=False)
    wp = make_path_strictly_monotonic(sync_via_mrmsdtw(f_chroma1=C, f_onset1=O, f_chroma2=c2, f_onset2=shift_chroma_vectors(o, s), **arg))
    # a second opinion without onsets, on smoothed chroma: where the two disagree the times are not to be trusted
    w2 = make_path_strictly_monotonic(sync_via_mrmsdtw(f_chroma1=quantized_chroma_to_CENS(C, 21, 1, R)[0], f_chroma2=quantized_chroma_to_CENS(c2, 21, 1, R)[0], **arg))
    return dict(order=tag, v=v, beats=wp[1] / R / k, secs=wp[0] / R, beats2=w2[1] / R / k, secs2=w2[0] / R, semis=semis, cents=cents, cost=cost, others=[(x[1], x[0]) for x in found[1:4]])


if __name__ == "__main__" and sys.argv[1] == "check":
    for n in sys.argv[3:] or STAVES:
        p = Piece(sys.argv[2], n); last = max(b for v in layers(Path(sys.argv[2]) / "mctl_symphony_dataset" / n / "annotations/layers").values() for _, b, _ in v)
        v = list(range(len(p.order))); notes, t = p.play(v); mel = p.marked(notes, v, t); line = top(mel, p.names)
        lone = [l for l in p.layers if not any(match(s, l) for s in p.names)]
        print(f"{n} bars {len(p.size)} unfolded {len(p.order)} beats {t[-1]:.1f} melody layers end {last:.1f} repeats {p.first} notes {len(notes)} marked {len(mel)} line {len(line)} covers {sum(b - a for a, b, _ in line) / t[-1]:.2f} median {np.median([k for *_, k in line]):.0f} layers without staff {lone}", flush=True)
        c = np.flatnonzero(np.diff(np.r_[99, p.slip])); print("   instruments in agreement per beat %.2f -> %.2f of %d; shifts" % (*p.agree, len(p.names)), [(int(i), int(p.slip[i])) for i in c], flush=True)

if __name__ == "__main__" and sys.argv[1] == "align":
    p = Piece(sys.argv[2], sys.argv[3]); r = align(p, sys.argv[4]); notes, t = p.play(r["v"]); sec = lambda b: np.interp(b, r["beats"], r["secs"])
    mel = p.marked(notes, r["v"], t); line = top(mel, p.names); conv = lambda N: np.array([(sec(a), sec(b), k + r["semis"]) for a, b, k, *_ in N])
    np.savez_compressed(sys.argv[5], line=conv(line), any=conv(mel), all=conv(notes), any_staff=np.array([p.names[n[3]] for n in mel]), bar_secs=sec(t), bar_secs2=np.interp(t, r["beats2"], r["secs2"]), bar_no=np.array([p.order[i] for i in r["v"]]), cents=r["cents"], semis=r["semis"], cost=r["cost"], order=r["order"], v=r["v"], beats=r["beats"], secs=r["secs"])
