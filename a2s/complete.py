"""Complete the melody with notes that are really in the recording (MuScriptor): consistent octaves, gaps filled with the top voice."""
import numpy as np


def has(P, a, b, p, q=.5):
    return sum(max(0, min(b, n["end"]) - max(a, n["start"])) for n in P if n["pitch"] == p) >= q * (b - a)


def octaves(ns, P, gain=12):
    """move a note by an octave only if the line leaps much less AND that octave really sounds in the recording"""
    ns = [dict(n) for n in ns]
    for _ in range(2):
        for i, n in enumerate(ns):
            nb = [ns[j]["pitch"] for j in (i - 1, i + 1) if 0 <= j < len(ns)]; c = lambda p: sum(abs(p - x) for x in nb); o = min((-12, 12), key=lambda d: c(n["pitch"] + d))
            if len(nb) == 2 and c(n["pitch"]) - c(n["pitch"] + o) >= gain and has(P, n["start"], n["end"], n["pitch"] + o): n["pitch"] += o
    return ns


def fill(ns, P, end, gap=1.5, short=.5, lo=55):
    """where the melody is silent for long: the highest sounding note"""
    ns = [dict(n) for n in sorted(ns, key=lambda n: n["start"])]
    for i, n in enumerate(ns):  # if the note is still sounding, hold it first
        b = ns[i + 1]["start"] if i + 1 < len(ns) else end
        if b - n["end"] >= gap: n["fine0"] = n["end"]; n["end"] = max([n["end"]] + [min(b, m["end"]) for m in P if m["pitch"] == n["pitch"] and m["start"] <= n["end"] < m["end"]])
    out = list(ns); t = [0.0] + [n["end"] for n in ns]; s = [n["start"] for n in ns] + [end]
    for a, b in zip(t, s):
        if b - a < gap * (.5 if a else 1): continue
        cut = sorted({a, b, *[x for n in P for x in (n["start"], n["end"]) if a < x < b]}); cur = None; new = []
        for x, y in zip(cut, cut[1:]):
            S = [n for n in P if n["start"] <= (x + y) / 2 < n["end"] and n["pitch"] >= lo]
            if not S: cur = None; continue
            m = max(S, key=lambda n: n["pitch"])
            if cur is not None and (m is cur or m["pitch"] == cur["pitch"] and y - x < short): new[-1]["end"] = y
            else: new.append(dict(start=x, end=y, pitch=m["pitch"], riempita=True)); cur = m
        out += [n for n in new if n["end"] - n["start"] >= short]
    out.sort(key=lambda n: n["start"]); res = []
    for n in out:  # same pitch carrying on without a new attack is the same note
        on = any(abs(m["start"] - n["start"]) < .15 and m["pitch"] == n["pitch"] for m in P)
        if res and res[-1]["pitch"] == n["pitch"] and n["start"] - res[-1]["end"] < .1 and not on and n.get("riempita"): res[-1].setdefault("fine0", res[-1]["end"]); res[-1]["end"] = n["end"]
        else: res.append(dict(n))
    return res


def repeats(ns, P, on=None, th=.3, edge=.2):
    """a held melody note is split where the same pitch is clearly struck again in the full transcription and the melody model half-hears an attack (on: its onset probability, 25 per second)"""
    out = []
    for n in ns:
        cut = [m["start"] for m in P if m["pitch"] == n["pitch"] and not m.get("trem") and n["start"] + edge < m["start"] < n["end"] - edge and any(k["pitch"] == m["pitch"] and abs(k["end"] - m["start"]) < .15 and k["start"] < m["start"] for k in P)]
        if on is not None: cut = [c for c in cut if on[max(0, int(c * 25) - 2) : int(c * 25) + 4].max(initial=0) >= th]
        t = [n["start"]]
        for c in sorted(cut):
            if c - t[-1] > edge: t.append(c)
        for i, a in enumerate(t): out.append(dict(n, start=a, end=t[i + 1] if i + 1 < len(t) else n["end"], **({"struck": True} if i else {})))
    return out
