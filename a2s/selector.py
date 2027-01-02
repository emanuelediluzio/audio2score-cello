"""Which instruments carry the melody, learned from the MCTL layers and applied to symphonies that have a score but no such layers.

  python -m a2s.selector test  MCTL            train on Beethoven 9, try on Dvorak 9, and the other way round
  python -m a2s.selector fit   MCTL OUT        model on both (Mozart 41 and Tchaikovsky 6 are in the locked test and stay out)

One decision for each staff and beat, from what can be read in the score around it. The line is then the one of a2s.symphony.top: highest marked staff other than flutes.
"""
import sys
import numpy as np
from a2s.symphony import Piece, top

FAM = ["fl", "pi", "ob", "cl", "bn", "hn", "tp", "tb", "ti", "vn1", "vn2", "va", "vc", "db", "so", "ao", "to", "bo", "sc", "ac", "tc", "bc"]
TRAIN = dict(beethoven=("be1", "be2", "be3", "be4"), dvorak=("dv1", "dv2", "dv4"))


def table(notes, names, beats):
    """notes [onset, offset, midi, staff] -> (staff, beat) rows where the staff sounds, and their features"""
    S, T = len(names), int(np.ceil(beats)) + 1; A = np.zeros((S, T)); hi = np.full((S, T), np.nan); on = np.zeros((S, T)); dur = np.zeros((S, T)); chg = np.zeros((S, T)); step = np.zeros((S, T)); twin = np.zeros((S, T)); by = {}
    for s in range(S):
        N = sorted((a, b, k) for a, b, k, q, *_ in notes if q == s); last = None
        for a, b, k in N:
            i, j = int(a + 1e-3), max(int(a + 1e-3) + 1, int(np.ceil(b - 1e-3))); A[s, i:j] = 1; hi[s, i:j] = np.fmax(hi[s, i:j], k); on[s, i] += 1; dur[s, i] += b - a; by.setdefault((round(a * 12), k % 12), set()).add(s)
            if last is not None: chg[s, i] += k != last; step[s, i] += 0 < abs(k - last) <= 4
            last = k
    for (a, _), q in by.items():
        for s in q: twin[s, min(T - 1, int(a / 12 + 1e-3))] += len(q) - 1
    def around(X, w): c = np.cumsum(np.pad(X, ((0, 0), (w + 1, w))), 1); return c[:, 2 * w + 1:] - c[:, :-2 * w - 1]
    F = []; h = np.nan_to_num(hi)
    for w in (1, 4, 12):
        act = around(A, w); n = around(on, w) + 1e-6; m = around(h * A, w) / np.maximum(act, 1); v = around(h ** 2 * A, w) / np.maximum(act, 1) - m ** 2; X = np.where(act > 0, m, -1)
        F += [act / (2 * w + 1), n / (2 * w + 1), around(dur, w) / n, around(chg, w) / n, around(step, w) / n, around(twin, w) / n, np.sqrt(np.maximum(v, 0)), m, m - X.max(0), (X[:, None] < X[None]).sum(1) if S < 40 else X * 0, n / n.max(0), around(chg, w) / (around(chg, w).max(0) + 1e-6)]
    F += [A.sum(0) * np.ones((S, 1)), h - h.max(0)]; fam = np.array([[FAM.index(n if n in FAM else n[:3] if n[:3] in FAM else n[:2]) if (n in FAM or n[:3] in FAM or n[:2] in FAM) else -1] for n in names]) * np.ones((1, T)); F.append(fam)
    s, t = np.nonzero(A); return s, t, np.stack([f[s, t] for f in F], 1)


def truth(p, notes, v, t, T):
    Y = np.zeros((len(p.names), T))
    for a, b, k, s, *_ in p.marked(notes, v, t): Y[s, int(a + 1e-3):max(int(a + 1e-3) + 1, int(np.ceil(b - 1e-3)))] = 1
    return Y


def model():
    from sklearn.ensemble import HistGradientBoostingClassifier
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=.05, max_leaf_nodes=15, min_samples_leaf=200, l2_regularization=5, random_state=0)


def choose(prob, notes, names, smooth=3, th=.5):
    """notes of the staves that carry the melody: probability averaged over neighbouring beats, and always the most likely staff when none passes"""
    k = np.ones(smooth) / smooth; P = np.stack([np.convolve(np.nan_to_num(x), k, "same") for x in prob]); best = P.max(0); M = (P >= th) | ((P == best) & (best > .25))
    return [n for n in notes if M[n[3], min(M.shape[1] - 1, int(n[0] + 1e-3))]]


def grid(line, T, r=12):
    y = np.zeros(T * r, int)
    for a, b, k in line: y[int(round(a * r)):int(round(b * r))] = k
    return y


if __name__ == "__main__":
    D = {}
    for g, ps in TRAIN.items():
        for n in ps: p = Piece(sys.argv[2], n); v = list(range(len(p.order))); N, t = p.play(v); s, b, X = table(N, p.names, t[-1]); Y = truth(p, N, v, t, int(np.ceil(t[-1])) + 1); D[n] = (p, N, t, s, b, X, Y[s, b])
    cat = lambda ps, i: np.concatenate([D[n][i] for n in ps])
    if sys.argv[1] == "fit": import joblib; m = model().fit(cat(sum(TRAIN.values(), ()), 5), cat(sum(TRAIN.values(), ()), 6)); joblib.dump(m, sys.argv[3]); sys.exit()
    for a, b in (("beethoven", "dvorak"), ("dvorak", "beethoven")):
        m = model().fit(cat(TRAIN[a], 5), cat(TRAIN[a], 6))
        for n in TRAIN[b]:
            p, N, t, s, bt, X, y = D[n]; T = int(np.ceil(t[-1])) + 1; q = m.predict_proba(X)[:, 1]; P = np.full((len(p.names), T), np.nan); P[s, bt] = q; v = list(range(len(p.order))); G = grid(top(p.marked(N, v, t), p.names), T); ok = G > 0; out = []
            for nm, L in (("learned", choose(P, N, p.names)), ("highest but flutes", N), ("first violins", [x for x in N if p.names[x[3]].startswith("vn1")])): g = grid(top([x[:4] for x in L], p.names), T); out.append(f"{nm}: same pitch {(g == G)[ok].mean():.2f}, same note name {((g % 12 == G % 12) & (g > 0))[ok].mean():.2f}")
            H, g = grid(top([x[:4] for x in N], p.names), T), grid(top([x[:4] for x in choose(P, N, p.names)], p.names), T); R = []
            for th in (0, .5, .7, .8):
                c = np.array([np.nanmax(P[:, i]) if np.isfinite(P[:, i]).any() else 0 for i in range(T)]).repeat(12); h = (g == H) & (g > 0) & (c >= th); R.append(f"{th}: keeps {h.mean():.0%} right {(g == G)[h & ok].mean():.2f} no melody there {(~ok)[h].mean():.2f}")
            print(f"{a} -> {n} |", " | ".join(out), "| both agree, by confidence", " ; ".join(R), flush=True)
