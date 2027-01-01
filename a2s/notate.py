"""Notes in seconds -> written rhythm: tempo may vary, simple durations, metre chosen from the data."""
import numpy as np
DUR = [.5, 1, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6, 7, 8, 9, 10, 12, 14, 16, 20, 24, 30, 36, 40, 48]  # beats, from one onset to the next
COST = {.5: .9, 1.5: .9, 2.5: 1.8, 3.5: 1.8, 1: 0, 2: 0, 3: 0, 4: 0, 6: .1, 8: .1}


def clean(ns, short=.14):
    """drop tiny fragments and rejoin a note that was broken up"""
    out = []
    for n in sorted(ns, key=lambda n: n["start"]):
        n = dict(n)
        if out and n["pitch"] == out[-1]["pitch"] and n["start"] - out[-1]["end"] < .25 and min(n["end"] - n["start"], out[-1]["end"] - out[-1]["start"]) < .5: out[-1]["end"] = n["end"]; continue
        if n["end"] - n["start"] < short: continue
        out.append(n)
    return out


def rhythm(ns, lo=40, hi=132, flex=.05, prefer=None):
    """Viterbi over local tempo: picks a duration in beats for each inter-onset interval, with a slowly changing tempo."""
    s = np.array([n["start"] for n in ns] + [ns[-1]["end"]]); ioi = np.diff(s)
    prefer = prefer or float(np.clip(60 / (np.median(ioi) / 2), 50, 100))  # typical note = 2 beats: no 112 bpm on a slow piece
    beat = np.geomspace(60 / hi, 60 / lo, 90); lb = np.log(beat)
    emit = np.empty((len(ioi), len(beat))); pick = np.empty_like(emit, int); d = np.array(DUR); c = np.array([COST.get(x, .25) for x in DUR])
    for i, x in enumerate(ioi):
        e = (np.log(x) - np.log(d)[None] - lb[:, None]) ** 2 / (2 * np.maximum(.03, .05 / x) ** 2) + c[None]; e = np.minimum(e, 14 + c[None]); pick[i] = e.argmin(1); emit[i] = e.min(1)
    tr = np.minimum((lb[:, None] - lb[None]) ** 2 / (2 * flex ** 2), 9); D = emit[0] + .5 * ((lb - np.log(60 / prefer)) / .25) ** 2; back = []
    for i in range(1, len(ioi)): m = D[None] + tr; back.append(m.argmin(1)); D = m.min(1) + emit[i]
    p = [int(D.argmin())]
    for b in back[::-1]: p.append(int(b[p[-1]]))
    p = p[::-1]; return [DUR[pick[i, k]] for i, k in enumerate(p)], [60 / beat[k] for k in p], float(D.min() / len(ioi))


def meter(beats, options=(3, 4, 5, 6)):
    """metre and pickup for which downbeats fall on notes, long ones above all"""
    on = np.concatenate([[0], np.cumsum(beats)[:-1]]); w = np.minimum(beats, 4); best = []
    for M in options:
        for ph in np.arange(0, M, .5):
            hit = np.isclose((on + ph) % M, 0); bars = np.ceil((on[-1] + beats[-1] + ph) / M); held = sum(max(0, np.floor((o + ph + b - 1e-6) / M) - np.floor((o + ph) / M)) for o, b in zip(on, beats))
            P = w[hit].sum() / w.sum(); R = hit.sum() / max(1, bars - .5 * held); best.append((2 * P * R / (P + R + 1e-9) - (.03 if ph else 0), M, float(ph)))
    return sorted(best, reverse=True)


PO = (.75, .38, .07, .5)  # downbeat, other beats, offbeat, inner strong beat


def metric(ns, M, prefer, flex=.05, lo=40, hi=132, K=60, heard=None, wd=1, wb=.5):
    """Joint Viterbi over local tempo and position in the bar (half beats). Returns cost, durations, bpm, pickup.
    heard: (beats, downbeats) found in the recording, in seconds: a note struck on a downbeat should open a bar, one on a beat should not be off the beat.
    """
    s = np.array([n["start"] for n in ns] + [ns[-1]["end"]]); ioi = np.maximum(np.diff(s), .05); lb = np.linspace(np.log(60 / hi), np.log(60 / lo), K); d = np.array(DUR); c = np.array([COST.get(x, .25) for x in DUR])
    # probability of an onset at each half beat; beats without an onset count too, so metres are comparable
    Q = 2 * M; po = np.full(Q, PO[2]); po[::2] = PO[1]; po[0] = PO[0]
    if M == 4: po[4] = PO[3]
    if M == 5: po[6] = PO[3]
    if M == 6: po[6] = PO[3]
    pc = -np.log(po); no = -np.log(1 - po); st = (2 * d).astype(int); hold = np.array([[no[(q + np.arange(1, h)) % Q].sum() for h in st] for q in range(Q)])
    tr = np.minimum((lb[:, None] - lb[None]) ** 2 / (2 * flex ** 2), 9)
    X = np.zeros((len(ioi), Q))
    if heard is not None and len(heard[1]) > 1:
        near = lambda b: np.array([np.abs(b - t).min() < .07 for t in s[:-1]]); d1, d2 = near(heard[1]), near(heard[0]); inside = (s[:-1] >= heard[0][0] - .1) & (s[:-1] <= heard[0][-1] + .1); first = np.arange(Q) == 0; off = np.arange(Q) % 2 == 1
        X = inside[:, None] * (wd * (d1[:, None] != first[None]) + wb * (d2[:, None] & off[None]))
    D = np.repeat((.5 * ((lb - np.log(60 / prefer)) / .25) ** 2)[:, None], Q, 1) + pc[None] + X[0][None]; hist = []
    for i, x in enumerate(ioi):
        if i: m = D[None] + tr[:, :, None]; bt = m.argmin(1); D = np.take_along_axis(m, bt[:, None], 1)[:, 0]
        else: bt = np.repeat(np.arange(K)[:, None], Q, 1)
        e = np.minimum((np.log(x) - np.log(d)[None] - lb[:, None]) ** 2 / (2 * max(.03, .05 / x) ** 2), 14) + c[None]
        if i == len(ioi) - 1: e = np.minimum(e, 2 + c[None])  # the end of the last note is uncertain
        N = np.full((K, Q), np.inf); pk = np.zeros((K, Q), int)
        for j, h in enumerate(st):  # position q -> q+h
            v = np.roll(D + hold[None, :, j], h % Q, 1) + e[:, j : j + 1]; b = v < N; N[b] = v[b]; pk[b] = j
        hist.append((bt, pk)); D = N + (pc[None] + X[i + 1][None] if i < len(ioi) - 1 else 0)
    k, q = np.unravel_index(D.argmin(), D.shape); cost = float(D.min()); dur, bpm = [], []
    for bt, pk in hist[::-1]:
        j = pk[k, q]; dur.append(DUR[j]); bpm.append(60 / float(np.exp(lb[k]))); q = (q - st[j]) % Q; k = bt[k, q]
    dur, bpm = dur[::-1], bpm[::-1]; dur[-1] = max(.5, round(ioi[-1] * bpm[-1] / 60))  # last note: measured duration
    return cost, dur, bpm, q / 2


def sections(ns, gap=2.5):
    """phrases separated by a long silence: the free time in between must not spoil the rhythm of the phrases"""
    out = [[ns[0]]]
    for n in ns[1:]:
        if n["start"] - out[-1][-1]["end"] > gap: out.append([])
        out[-1].append(n)
    return out


def layout(ns, M=None, switch=2.0, heard=None):
    """-> metre, [(section, durations, bpm, pickup, empty bars before)]"""
    S = sections(ns); I = np.concatenate([np.diff([n["start"] for n in x]) for x in S if len(x) > 1] or [np.array([1.0])])
    prefer = float(np.clip(60 / (np.median(I) / 2), 50, 100)); tot, res = {}, {}
    for m in (M,) if M else (3, 4, 5, 6): res[m] = [metric(x, m, prefer, heard=heard) for x in S]; tot[m] = sum(r[0] for r in res[m])
    # metre may change between sections, but each change costs: it needs evidence (phrases of 1-3 notes do not vote)
    ms = list(res); D = {m: (0.0, []) for m in ms}; w = [float(len(x) > 3) for x in S]
    for i in range(len(S)): D = {m: min(((D[p][0] + (p != m) * switch * (i > 0) + w[i] * res[m][i][0], D[p][1] + [m]) for p in ms), key=lambda v: v[0]) for m in ms}
    path = min(D.values(), key=lambda v: v[0])[1]; out = []; prev = None
    for i, (x, M) in enumerate(zip(S, path)):
        _, b, bpm, ph = res[M][i]
        rest = 0 if prev is None else max(0, round((x[0]["start"] - prev) / (60 / bpm[0] * M) - .3)); out.append((x, b, bpm, ph, rest, M)); prev = x[-1]["end"]
    return path, out, {k: round(v / len(ns), 2) for k, v in tot.items()}
