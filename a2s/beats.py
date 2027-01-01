"""Written rhythm from the beats heard in the recording: barlines come from a trained beat tracker, the number of beats in a bar is checked against the notes.
python -m a2s.beats  -> test on the rendered quartets, against the rhythm search that uses the notes alone"""
import json, sys
from pathlib import Path
import numpy as np
STEADY = .85  # chosen on development songs, see a2s/tunebeats.py
HEAD = Path(__file__).resolve().parent.parent / "models/ss2r/beat-v7u.safetensors"


def tracker(device="mps"):
    """SheetSage2-Refined's beat head: 24 kHz mono -> (beat times, downbeat times)"""
    import torch; from sheetsage2_refined.beats import HeadBeats, load_encoder; from sheetsage2_refined.heads import load_head; from a2s.feats import ENC
    H = HeadBeats(load_encoder(ENC, device), load_head(HEAD, torch.device(device)), torch.device(device))
    def f(wave): r = H.track_probabilities(H.probabilities(torch.as_tensor(np.asarray(wave, np.float32)).squeeze())); return np.array(r["beats"]), np.array(r["downbeats"])
    return f


def track(wave): return tracker()(wave)


def line(b):
    """beat times -> position of each in beats of one steady unit (the tracker may jump to double or half time), and the unit's tempo"""
    d = np.maximum(np.diff(b), .05); f = 60 / d; u = np.array([x * 2.0 ** -np.round(np.log2(x / 84)) for x in f]); h = np.exp(np.arange(np.log(50), np.log(140), .01)); T = h[np.argmax([(d * (np.abs(np.log(u / x)) < .05)).sum() for x in h])]  # most common folded tempo
    R = np.array([.25, 1 / 3, .5, 2 / 3, .75, 1, 1.5, 2, 3, 4]); p = [0.0]; loc = T; k0 = None
    for i, x in enumerate(d):
        q = np.abs(np.log(x * loc / 60 / R)) + .04 * (R != k0); k0 = R[q.argmin()]; p.append(p[-1] + k0); z = k0 * 60 / x
        if abs(np.log(z / loc)) < .12: loc *= (z / loc) ** .15  # follows slow changes of tempo
    return np.array(p), float(T)


def steady(b):
    """share of the time in which the tracker keeps the piece's own tempo"""
    p, T = line(b); d = np.diff(b); return float(np.average(np.abs(np.log(60 * np.diff(p) / d / T)) < .05, weights=d))


def bars(p, dn, M=None):
    """barlines [(position, beats)] that agree best with the downbeats; the metre changes only for a good reason"""
    g = 4; lo, hi = int(np.floor(p[0] * g)), int(np.ceil(p[-1] * g)); D = np.zeros(hi - lo + 1)
    for x in dn: D[int(round(x * g)) - lo] = 1
    C = np.r_[0, np.cumsum(D)]; Ms = (M,) if M else (2, 3, 4, 5, 6, 7); n = len(D); best = {m: np.full(n, -1e9) for m in Ms}; back = {m: np.full((n, 2), -1) for m in Ms}; own = {2: -.15, 3: 0, 4: 0, 5: -.1, 6: -.1, 7: -.2}
    for i in range(n):
        for m in Ms:
            if i < m * g: best[m][i] = -.3 * i / g + D[i] * 1.0 - .6 * C[i]; back[m][i] = (-1, -1)  # pickup
            for dl, cost in ((0, 0), (-1, 1.2), (1, 1.2), (-2, 1.2), (2, 1.2), (-4, 1.6), (4, 1.6)):  # a bar may breathe: its beats are then stretched
                j = i - m * g - dl
                if j < 0 or cost and not D[i]: continue
                v, pm = max((best[q][j] - (2.5 if q != m else 0), q) for q in Ms); v += (1 if D[i] else -.6) - .6 * (C[i] - C[j + 1]) + own[m] - cost
                if v > best[m][i]: best[m][i] = v; back[m][i] = (j, pm)
    e, m = max(((best[m][i] - .3 * (n - 1 - i) / g, i, m) for m in Ms for i in range(max(0, n - 7 * g), n)))[1:]; out = [((e + lo) / g, m)]; i = e
    while back[m][i][0] >= 0: j, q = back[m][i]; out.append(((j + lo) / g, int(m))); i, m = int(j), int(q)
    return [(float(a), int(b)) for a, b in out[::-1]]  # (start, beats of the bar that starts here; the last one closes)


def grid(ns, B, M=None):
    """same output as score.grid, with the tracker's bars"""
    b, dn = B; p, T = line(b); q = np.interp(dn, b, p); L = bars(p, q, M); S = np.array([n["start"] for n in ns] + [ns[-1]["end"]]); t0 = lambda x: np.where(x < p[0], b[0] + (x - p[0]) * 60 / T, np.where(x > p[-1], b[-1] + (x - p[-1]) * 60 / T, np.interp(x, p, b)))
    X = [a for a, _ in L]; W = [m for _, m in L[:-1]] + [L[-1][1]]
    end = S[-1] + .1
    while t0(X[-1]) < end: X.append(X[-1] + W[-1]); W.append(W[-1])
    while t0(X[0]) > S[0] + .06: X.insert(0, X[0] - W[0]); W.insert(0, W[0])
    E = t0(np.array(X)).astype(float); keep = [i for i in range(len(X)) if i + 1 >= len(X) or E[i + 1] > S[0] + .06]; X, W, E = [X[i] for i in keep], [W[i] for i in keep], E[keep]; n = len(X) - 1  # n bars, edges in seconds
    runs = []; i = 0
    while i < n:  # stretches with the same metre
        j = i
        while j < n and W[j] == W[i]: j += 1
        runs.append([i, j, W[i]]); i = j
    def err(i, j, m):
        s = S[:-1][(S[:-1] >= E[i] - .05) & (S[:-1] < E[j] - .05)]; k = np.clip(np.searchsorted(E, s + .05) - 1, i, j - 1); f = (s - E[k]) / (E[k + 1] - E[k]) * m; bt = (E[k + 1] - E[k]) / m; x = np.abs(f * 2 - np.round(f * 2)) / 2; return np.minimum((x * bt / .05) ** 2, 4), np.round(f * 2) % 2, k
    N = np.zeros(n, int)
    for i, j, m in runs:  # in the bar just found, would another number of beats fit the notes better? judged on windows of 4 bars, changing seldom
        c = [m] if M else [x for x in range(2, 8) if x == m or 50 <= 60 * x / np.median(np.diff(E[i : j + 1])) <= 132]; Q = np.zeros((j - i, len(c)))
        for a, x in enumerate(c):
            e, o, k = err(i, j, x); np.add.at(Q[:, a], k - i, e + .15 * o); Q[:, a] += .5 * (x != m)
        D = Q[0]; bk = []
        for r in Q[1:]: z = D[:, None] + 8 * (1 - np.eye(len(c))); bk.append(z.argmin(0)); D = z.min(0) + r
        y = [int(D.argmin())]
        for r in bk[::-1]: y.append(int(r[y[-1]]))
        N[i:j] = [c[v] for v in y[::-1]]
    P = np.r_[0, np.cumsum(N)].astype(float); fine = lambda x: 0
    inner_t, inner_p = [], []  # beats inside each bar: the tracker's own, where it has as many
    for i in range(n):
        inner_t.append(E[i]); inner_p.append(P[i]); m = W[i]
        if N[i] == m and abs(X[i + 1] - X[i] - m) < 1e-6:
            for k in range(1, int(m)): inner_t.append(float(t0(X[i] + k))); inner_p.append(P[i] + k)
    t, pos = np.array(inner_t + [E[n]]), np.array(inner_p + [P[n]]); o = np.r_[True, np.diff(t) > .02]; t, pos = t[o], pos[o]; s0, s1 = (pos[1] - pos[0]) / (t[1] - t[0]), (pos[-1] - pos[-2]) / (t[-1] - t[-2])
    to_beat = lambda x: np.where(np.asarray(x, float) < t[0], pos[0] + (np.asarray(x, float) - t[0]) * s0, np.where(np.asarray(x, float) > t[-1], pos[-1] + (np.asarray(x, float) - t[-1]) * s1, np.interp(x, t, pos))); to_sec = lambda y: np.where(np.asarray(y, float) > pos[-1], t[-1] + (np.asarray(y, float) - pos[-1]) / s1, np.interp(y, pos, t))
    y = to_beat(S[:-1]); h = np.round(y * 2) / 2; f = np.round(y * 4) / 4; a = np.where((np.abs(y - h) > .17) & (np.abs(y - f) < .1), f, h); a = np.maximum(a, 0)
    for i in range(1, len(a)):  # every note keeps its own place
        if a[i] <= a[i - 1]: a[i] = a[i - 1] + (.25 if y[i] - a[i - 1] < .4 else .5)
    total = P[-1]; lastM = int(N[-1])
    while a[-1] + .5 > total: total += lastM
    ev = []
    for i, x in enumerate(ns):
        nx = a[i + 1] if i + 1 < len(a) else total; e = float(to_beat(x["end"])); e = nx if nx - e <= max(.5, .2 * (nx - a[i])) else max(a[i] + .5, round(e * 2) / 2); ev.append(dict(start=float(a[i]), end=float(min(e, nx)), pitch=x["pitch"]))
    if M is None and 6 in N: k = np.where(N == 6, 2, 1); E, N = np.r_[np.concatenate([np.linspace(E[i], E[i + 1], k[i] + 1)[:-1] if k[i] == 1 else [E[i], float(to_sec(P[i] + 3))] for i in range(n)]), E[n]], np.repeat(np.where(N == 6, 3, N), k); n = len(N); P = np.r_[0, np.cumsum(N)].astype(float); lastM = int(N[-1])  # six beats are two bars of three
    mt = [(float(P[i]), int(N[i])) for i in range(n) if i == 0 or N[i] != N[i - 1]]; bpm = 60 * N / np.diff(E[: n + 1]); tm = []
    for i in range(n):  # tempo marks: only changes that last
        v = float(np.median(bpm[i : i + 4]))
        if not tm or abs(v / tm[-1][1] - 1) > .08 and (N[i] != N[i - 1] or abs(float(np.median(bpm[i : i + 8])) / tm[-1][1] - 1) > .08): tm.append((float(P[i]), round(v)))
    return dict(ev=ev, mt=mt, tm=tm, end=float(total), M=lastM, to_beat=to_beat, to_sec=to_sec, info=dict(meters=[f"{m}/4" for _, m in mt], bpm=round(float(np.median(np.repeat(bpm, 1))))))


if __name__ == "__main__":
    from a2s.testvoices import SET; from a2s.teste2e import D; from a2s.feats import load_waveform, SR; from a2s.score import plan; from music21 import corpus
    R = {}
    for s in SET:
        for name in SET[s]:
            w = D / f"{name.replace('/', '_')}.wav"; c = D / f"{w.stem}.beats.json"
            if not c.exists(): json.dump([x.tolist() for x in track(load_waveform(w, SR))], open(c, "w"))
            ns = json.load(open(w.with_suffix(".json")))[0]; B = [np.array(x) for x in json.load(open(c))]; ts = corpus.parse(name).parts[0].flatten().getElementsByClass("TimeSignature")[0].ratioString; r = []
            d = np.diff([n["start"] for n in ns])
            for g in (plan(ns), plan(ns, None, B)):
                v = np.diff([e["start"] for e in g["ev"]]); k = v / np.maximum(d, 1e-3); k = k[k > 0]; r += [max(np.mean(np.abs(v / (d * x) - 1) < .08) for x in k), g["info"]["meters"], g["info"]["bpm"]]  # right up to one factor for the whole piece
            R[name] = (s, r[0], r[3]); print(s, name, ts, "notes alone", round(r[0], 2), r[1][:4], r[2], "| system", round(r[3], 2), r[4][:4], r[5], flush=True)
    for s in SET: print(s, "durations right: notes alone, system", np.mean([v[1:] for v in R.values() if v[0] == s], 0).round(3))
