"""What each instrument can play, and how its part is written."""
from types import SimpleNamespace as I
# name, clef (music21), General MIDI program, range, comfortable range, centre (MIDI, sounding pitch)
ALL = dict(
    cello=I(name="Cello", clef="BassClef", midi=42, lo=36, hi=76, a=43, b=69, mid=57, xml="Violoncello"),
    violin=I(name="Violin", clef="TrebleClef", midi=40, lo=55, hi=100, a=57, b=86, mid=71, xml="Violin"),
    flute=I(name="Flute", clef="TrebleClef", midi=73, lo=60, hi=96, a=64, b=88, mid=76, xml="Flute"),
    guitar=I(name="Guitar", clef="Treble8vbClef", midi=24, lo=40, hi=83, a=48, b=76, mid=62, xml="AcousticGuitar"),
    piano=I(name="Piano", clef="TrebleClef", midi=0, lo=48, hi=108, a=60, b=88, mid=74, xml="Piano"))


def shift(ns, k):
    """one octave shift for the whole line, so that the shape of the melody does not change"""
    import numpy as np
    k = ALL[k]; w = np.array([n["end"] - n["start"] for n in ns]); p = np.array([n["pitch"] for n in ns])
    f = lambda o: (w * ((p + o < k.lo) * 20 + (p + o > k.hi) * 20 + np.maximum(0, p + o - k.b) * .3 + np.maximum(0, k.a - p - o) * .3 + np.abs(p + o - k.mid) * .02)).sum() + abs(o) * .003 * w.sum()
    return min((-36, -24, -12, 0, 12, 24), key=f)


def left_hand(mel, P, span=14, most=3):
    """notes under the melody -> [{start, end, pitches}] for one hand: at every new attack the lowest note and up to two more within 14 semitones. Beats. Only notes of the transcription."""
    top = lambda t: next((m["pitch"] for m in mel if m["start"] <= t < m["end"]), 200); N = [n for n in P if n["pitch"] < min(top(n["start"]), 67) and n["pitch"] >= 21]; out = []
    for t in sorted({n["start"] for n in N}):
        S = sorted({n["pitch"] for n in N if n["start"] == t}); held = sorted({n["pitch"] for n in N if n["start"] < t < n["end"]})
        if held and S[0] - held[0] > span: continue  # the hand is holding a bass note and cannot reach: the bass matters more
        low = S[0]; c = [low] + [p for p in S[1:] if p - low <= span]; c = c if len(c) <= most else [c[0], *c[-(most - 1):]]
        out.append(dict(start=t, end=max(n["end"] for n in N if n["start"] == t and n["pitch"] in c), pitches=c, held=held))
    for x, y in zip(out, out[1:]): x["end"] = min(x["end"], y["start"])
    return [dict(start=x["start"], end=x["end"], pitch=x["pitches"][0], pitches=x["pitches"]) for x in out if x["end"] > x["start"]]
