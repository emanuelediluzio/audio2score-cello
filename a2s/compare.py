"""All models on the same 64 excerpts; B and C score each excerpt with the fold that never saw its work. 95% CI: bootstrap over works."""
import json, numpy as np
from a2s.train import folds, work
from a2s.evaluate import R, mean
L = lambda n: json.load(open(R / f"out/orchset_{n}.json")); base = L("melody-m4"); fd = folds()
M = {"base": base, "A synthetic": L("A_synth")}
for t, n in (("B orchset", "B_orch"), ("C both", "C_both")): M[t] = {k: v for f in range(4) for k, v in L(f"{n}_f{f}").items()}
ws = sorted({work(n) for n in base}); g = {w: [n for n in base if work(n) == w] for w in ws}; rng = np.random.default_rng(0)
for t, r in M.items():
    assert set(r) == set(base); line = f"{t:12s} {mean(r)}"
    if t != "base":
        for m in ("RPA", "RCA"):
            d = []
            for _ in range(2000): s = [n for w in rng.choice(ws, len(ws)) for n in g[w]]; d.append(np.mean([r[n][m] - base[n][m] for n in s]))
            line += f" | Δ{m} {np.mean([r[n][m]-base[n][m] for n in base]):+.3f} [{np.percentile(d,2.5):+.3f},{np.percentile(d,97.5):+.3f}]"
    print(line)
print("works", len(ws), "excerpts", len(base))
