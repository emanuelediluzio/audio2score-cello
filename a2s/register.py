"""Register CRF: keeps the name of every melody note and chooses its octave, for the whole phrase at once.
State of a note = octaves to move it by (-2..2). Evidence at the moved pitch: melody head, MuScriptor's notes and instruments, spectrum; at the note, around it and over the piece.
Between notes: the size of the leap and the change of state. About 50 weights, trained by exact maximum likelihood.
python -m a2s.register cv"""
import json, sys
import numpy as np, torch
K = np.arange(-2, 3); LO, NP = 21, 88
NAMES = ["head", "logp", "sounding", "top", "above", "strings", "low strings", "winds", "brass", "other", "level", "level+12", "level+19", "level+24", "level-12"]


def maps(lp, R, C):
    a = R.max(0); up = np.flip(np.cumsum(np.flip(a, -1), -1), -1) - a; s = lambda k: np.concatenate([np.zeros((len(C), max(0, -k)), np.float32), C[:, max(0, k) : NP + k]], 1)[:, :NP]
    return np.stack([np.exp(lp[:, 1:]), (np.clip(lp[:, 1:], -12, 0) + 12) / 12, a, a * (up == 0), up / 4, *R, s(0), s(12), s(19), s(24), s(-12)], -1)  # [T, 88, F]


def features(ns, M):
    """-> X [notes, states, features], ok [notes, states], pitch, for the notes of one piece"""
    T = len(M); X = np.zeros((len(ns), len(K), M.shape[-1]), np.float32); p = np.array([n["pitch"] for n in ns]); ok = (p[:, None] + 12 * K >= LO) & (p[:, None] + 12 * K < LO + NP); w = np.array([n["end"] - n["start"] for n in ns]); c = np.array([(n["end"] + n["start"]) / 2 for n in ns])
    for i, n in enumerate(ns):
        a = min(T - 1, int(n["start"] * 25)); b = max(a + 1, min(T, int(round(n["end"] * 25)))); m = M[a:b].mean(0)
        for j, k in enumerate(K):
            if ok[i, j]: X[i, j] = m[p[i] + 12 * k - LO]
    g = np.exp(-.5 * ((c[:, None] - c[None]) / 2.5) ** 2) * w; near = np.einsum("ij,jkf->ikf", g / g.sum(1, keepdims=True), X); q = (p[:, None] + 12 * K - 72) / 12
    own = np.stack([np.broadcast_to(K == 0, ok.shape), np.broadcast_to(np.abs(K) == 2, ok.shape), np.broadcast_to(K, ok.shape) / 2, q, q ** 2 / 4], -1)
    return np.concatenate([X, near, own], -1).astype(np.float32), ok, p


def pack(S, std=None):
    """pieces -> padded tensors"""
    n = max(len(s["p"]) for s in S); F = S[0]["X"].shape[-1]; B = len(S); X = np.zeros((B, n, len(K), F), np.float32); ok = np.zeros((B, n, len(K)), bool); ok[:, :, 2] = True; y = np.ones((B, n, len(K)), bool); leap = np.zeros((B, n, len(K), len(K)), np.float32); on = np.zeros((B, n), np.float32)
    for b, s in enumerate(S):
        m = len(s["p"]); X[b, :m] = s["X"]; ok[b, :m] = s["ok"]; on[b, :m] = 1; q = s["p"][:, None] + 12 * K
        if "y" in s: y[b, :m] = s["y"]
        if m > 1: leap[b, 1:m] = np.abs(q[:-1, :, None] - q[1:, None, :]) / 12
    return [torch.from_numpy(v) for v in (X, ok, y, leap, on)]


def logz(u, pair, on):
    a = u[:, 0]
    for i in range(1, u.shape[1]): a = torch.where(on[:, i, None] > 0, torch.logsumexp(a[:, :, None] + pair[:, i], 1) + u[:, i], a)
    return torch.logsumexp(a, 1)


def scores(w, X, ok, leap): return (X @ w[:-2]).masked_fill(~ok, -1e4), -w[-2] * leap - w[-1] * (1 - torch.eye(len(K)))


def fit(S, l2=.03):
    X, ok, y, leap, on = pack(S); sd = X[on > 0].reshape(-1, X.shape[-1]).std(0) + 1e-3; X = X / sd; w = torch.zeros(X.shape[-1] + 2, requires_grad=True); opt = torch.optim.LBFGS([w], max_iter=150, line_search_fn="strong_wolfe"); N = on.sum()
    def step():
        opt.zero_grad(); u, pr = scores(w, X, ok, leap); L = (logz(u, pr, on) - logz(u.masked_fill(~y, -1e4), pr, on)).sum() / N + l2 * (w ** 2).sum(); L.backward(); return L
    opt.step(step); v = w.detach().clone(); v[:-2] /= sd; return v


def decode(w, s):
    X, ok, _, leap, _ = pack([s]); u, pr = (v[0].numpy() for v in scores(w, X, ok, leap)[:1] + (scores(w, X, ok, leap)[1],)); D = u[0]; bk = []
    for i in range(1, len(u)): m = D[:, None] + pr[i]; bk.append(m.argmax(0)); D = m.max(0) + u[i]
    k = [int(D.argmax())]
    for b in bk[::-1]: k.append(int(b[k[-1]]))
    return K[k[::-1]]


def apply(w, ns, M):
    if not ns: return ns
    X, ok, p = features(ns, M); return [dict(n, pitch=int(n["pitch"] + 12 * k)) for n, k in zip(ns, decode(w, dict(X=X, ok=ok, p=p)))]


def truth(ns, y):
    """allowed states of each note: the octave the annotators wrote, or any if the note's name is wrong"""
    Y = np.ones((len(ns), len(K)), bool)
    for i, n in enumerate(ns):
        v = y[int(n["start"] * 25) : max(int(n["start"] * 25) + 1, int(round(n["end"] * 25)))]; v = v[v > 0] + LO - 1; v = v[(v - n["pitch"]) % 12 == 0]
        if len(v): k = int(np.median(v) - n["pitch"]) // 12; Y[i] = K == k if abs(k) <= 2 else True
    return Y


if __name__ == "__main__":
    from multiprocessing import Pool
    from a2s.evaluate import R as ROOT, names, ref, score; from a2s.train import folds, work; from a2s.model import DEC, probs; from a2s.fuse import fuse; from a2s.voices import poly; from sheetsage2_refined.melody import line_notes; from sheetsage2_refined.heads import load_head
    torch.set_num_threads(4); fd = folds(); N = names(); Z = {n: dict(np.load(ROOT / f"data/feats/octave/{n}.npz")) for n in N}; P = {n: poly(ROOT / f"out/poly/orchset/{n}.json") for n in N}; H = {k: load_head(ROOT / f"models/W_orch_f{k}.safetensors") for k in range(4)}
    base = {n: dict(melody_pitch=np.exp(z["lp"]), melody_on=z["on"], melody_offset=z["off"], melody_vocal=z["on"] * 0) for n, z in Z.items()}; ada = {n: probs(H[fd[n]], np.load(ROOT / f"data/feats/orchset/{n}.npy")) for n in N}
    mean = {n: dict(base[n], **{k: (base[n][k] + ada[n][k]) / 2 for k in ("melody_pitch", "melody_on", "melody_offset")}) for n in N}
    L = {t: {n: line_notes(fuse(r[n], P[n], *v), **DEC) for n in N} for t, r, v in (("base", base, (0, 0)), ("base+vote", base, (1, 1)), ("adapted", ada, (0, 0)), ("adapted+vote", ada, (1, 1)), ("mean", mean, (0, 0)), ("mean+vote", mean, (1, 1)))}
    M = {n: maps(Z[n]["lp"], Z[n]["R"], Z[n]["C"]) for n in N}; out = {t: {n: score(l[n], *ref(n)) for n in N} for t, l in L.items()}
    def seq(ns, n): X, ok, p = features(ns, M[n]); return dict(X=X, ok=ok, p=p, y=truth(ns, Z[n]["y"]) & ok | ~(truth(ns, Z[n]["y"]) & ok).any(1, keepdims=True) & ok)
    S = {n: [seq(L["base"][n], n), seq(L["base+vote"][n], n)] for n in N}; G = (.0003, .001, .003, .01, .03, .1); rpa = lambda w, t, n: score(apply(w, L[t][n], M[n]), *ref(n))  # trained only on lines of heads that never saw ORCHSET
    for k in range(4):
        tr = [n for n in N if fd[n] != k]; inner = [np.mean([rpa(w, "base+vote", n)["RPA"] for j in range(4) if j != k for w in [fit([s for n in tr if fd[n] != j for s in S[n]], g)] for n in tr if fd[n] == j]) for g in G]; g = G[int(np.argmax(inner))]; w = fit([s for n in tr for s in S[n]], g); print("fold", k, "l2", g, np.round(inner, 3), flush=True)
        for t in L:
            for n in N:
                if fd[n] == k: out.setdefault(t + "+register", {})[n] = rpa(w, t, n)
    W = np.array([work(n) for n in N]); ws = sorted(set(W)); I = {w: np.flatnonzero(W == w) for w in ws}; rng = np.random.default_rng(0); B = [np.concatenate([I[w] for w in rng.choice(ws, len(ws))]) for _ in range(5000)]; A = lambda t, m: np.array([out[t][n][m] for n in N])
    def line(a, b): d = A(a, "RPA") - A(b, "RPA"); return f"vs {b} {d.mean():+.3f} {np.percentile([d[i].mean() for i in B], [2.5, 97.5]).round(3)} {sum(d[I[w]].mean() > 0 for w in ws)}/{len(ws)}"
    for t in out: print(f"{t:22s}", *[A(t, m).mean().round(3) for m in ("RPA", "RCA", "OA")], line(t, "base"), line(t, t.replace("+register", "")) if "register" in t else "")
    w = fit([s for n in N for s in S[n]], .01); nm = NAMES + ["near " + x for x in NAMES] + ["stay", "two octaves", "up", "height", "height^2", "-leap", "-change"]; print({a: round(float(b), 2) for a, b in sorted(zip(nm, w), key=lambda x: -abs(x[1]))[:16]}); json.dump(out, open(ROOT / "out/register_cv.json", "w"))
