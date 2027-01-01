"""Evaluate one or more heads on ORCHSET (64 real symphonic excerpts, melody annotated every 10 ms)."""
import sys, json, csv
from pathlib import Path
import numpy as np
from sheetsage2_refined.heads import load_head
from a2s.model import notes, score
R = Path(__file__).resolve().parent.parent
GT = R / "data/orchset/Orchset/GT"


def ref(name):
    a = np.loadtxt(GT / f"{name}.mel"); return a[:, 0], a[:, 1]


def names(): return sorted(p.stem for p in GT.glob("*.mel"))


def run(head, which=None, **kw):
    rows = {}
    for n in which or names():
        t, f = ref(n); rows[n] = score(notes(head, np.load(R / f"data/feats/orchset/{n}.npy"), **kw), t, f)
    return rows


def mean(rows): return {k: round(float(np.mean([r[k] for r in rows.values()])), 3) for k in next(iter(rows.values()))}


if __name__ == "__main__":
    for h in sys.argv[1:]:
        r = run(load_head(Path(h))); print(Path(h).stem, mean(r))
        json.dump(r, open(R / f"out/orchset_{Path(h).stem}.json", "w"), indent=1)
        s = sorted(r.items(), key=lambda x: x[1]["RPA"]); print(" peggiori", [(k, round(v["RPA"], 2)) for k, v in s[:6]]); print(" migliori", [(k, round(v["RPA"], 2)) for k, v in s[-4:]])
