"""Polyphonic notes -> string quartet. Every part plays only notes found in the recording; no invented doublings."""
import json, itertools
import numpy as np
V = ("Violin I", "Violin II", "Viola", "Cello")
RANGE = ((55, 100), (55, 93), (48, 84), (36, 74)); MID = (74, 67, 60, 48)
W = dict(rest=.4, lost=1.5, bass=.5, cross=.3, leap=.05, leave=3.0, mid=.06, vc=1.0, low=0.0, leapc=.1)  # chosen on testvoices dev


def poly(path, trem=.28):
    """MuScriptor JSON -> notes; very fast repeats = one held note marked tremolo"""
    st, out = {}, []
    for e in json.load(open(path)):
        if e["type"] == "start": st[e["index"]] = e
        elif e["type"] == "end":
            s = st.pop(e["start_event_index"])
            if s["instrument"] != "drums" and e["end_time"] - s["start_time"] > .03: out.append(dict(start=s["start_time"], end=e["end_time"], pitch=s["pitch"]))
    res, run = [], {}
    for n in sorted(out, key=lambda n: (n["start"], n["pitch"])):
        r = run.get(n["pitch"])
        if r and n["start"] - r["end"] < .06 and n["end"] - n["start"] < trem and r["last"] < trem: r.update(end=n["end"], last=n["end"] - n["start"], k=r["k"] + 1); continue
        if r and n["start"] < r["end"]:  # same pitch overlapping (two instruments): one note
            if n["start"] - r["start"] < .1: r["end"] = max(r["end"], n["end"]); continue
            r["end"] = n["start"]
        r = dict(n, last=n["end"] - n["start"], k=1); run[n["pitch"]] = r; res.append(r)
    return [dict(start=r["start"], end=r["end"], pitch=r["pitch"], trem=r["k"] >= 4) for r in res if r["end"] - r["start"] > .1]


def assign(mel, P, w=None, beam=160):
    """mel, P: notes with start/end (any unit). mel goes to violin I; where the melody is silent violin I is free.
    Viterbi over the segments between changes. -> 4 lists of notes"""
    w = W | (w or {}); ends = sorted({round(x, 4) for n in mel + P for x in (n["start"], n["end"])}); segs = list(zip(ends[:-1], ends[1:])); opts = []
    N = []
    for n in P:  # a note the melody already plays is not repeated in another part
        ov = sum(max(0, min(n["end"], m["end"]) - max(n["start"], m["start"])) for m in mel if m["pitch"] == n["pitch"])
        if ov < .5 * (n["end"] - n["start"]): N.append(n)
    for a, b in segs:
        c = (a + b) / 2; S = sorted([i for i, n in enumerate(N) if n["start"] <= c < n["end"]], key=lambda i: N[i]["pitch"]); m = next((x["pitch"] for x in mel if x["start"] <= c < x["end"]), None)
        fit = lambda v: [-1] + [i for i in S if RANGE[v][0] <= N[i]["pitch"] <= RANGE[v][1]]
        st = [s for s in itertools.product([-1] if m is not None else fit(0), fit(1), fit(2), fit(3)) if len({x for x in s if x >= 0}) == sum(x >= 0 for x in s)]
        u = []
        for s in st:
            p = [N[i]["pitch"] if i >= 0 else None for i in s]
            if m is not None: p[0] = m
            q = [x for x in p if x is not None]; c_ = w["rest"] * (4 - len(q)) + w["lost"] * (len(S) - sum(i >= 0 for i in s)) + sum((w["mid"] if v < 3 or x > MID[3] else w["low"]) * abs(x - MID[v]) for v, x in enumerate(p) if x is not None and (v or m is None))
            c_ += w["cross"] * sum(max(0, y - x) > 0 for x, y in zip(q, q[1:]))
            if S and s[3] != S[0]: c_ += w["bass"]
            if len(S) == 1 and s[3] < 0 and RANGE[3][0] <= N[S[0]]["pitch"] <= RANGE[3][1]: c_ += w["vc"]  # a single note under the melody goes to the cello
            u.append(c_)
        k = np.argsort(u)[:beam]; opts.append((np.array([st[i] for i in k]), np.array([u[i] for i in k]), set(S)))
    pt = np.array([n["pitch"] for n in N] + [0]); D = opts[0][1]; back = []
    for (A, _, Sa), (B, ub, Sb) in zip(opts, opts[1:]):
        T = np.zeros((len(A), len(B)))
        for v in range(4):
            x, y = A[:, v][:, None], B[:, v][None]; same = x == y; both = (x >= 0) & (y >= 0)
            T += np.where(both & ~same, (w["leapc"] if v == 3 else w["leap"]) * np.minimum(np.abs(pt[x] - pt[y]), 14), 0) + np.where(~same & np.isin(x, list(Sb)) & (x >= 0), w["leave"], 0) + np.where(~same & np.isin(y, list(Sa)) & (y >= 0), w["leave"], 0)
        T += D[:, None]; back.append(T.argmin(0)); D = T.min(0) + ub
    k = int(D.argmin()); path = [k]
    for b in back[::-1]: k = int(b[k]); path.append(k)
    out = [[dict(m) for m in mel], [], [], []]; cur = [-1] * 4
    for (a, b), (A, _, _), k in zip(segs, opts, path[::-1]):
        for v in range(4):
            i = int(A[k, v])
            if i >= 0 and i == cur[v]: out[v][-1]["end"] = b
            elif i >= 0: out[v].append(dict(N[i], start=a, end=b))
            cur[v] = i
    out[0].sort(key=lambda n: n["start"]); return out
