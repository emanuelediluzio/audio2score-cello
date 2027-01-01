import sys, itertools, numpy as np
from pathlib import Path
from sheetsage2_refined.heads import load_head
from sheetsage2_refined.melody import line_notes
from a2s.model import probs, score, DEC
from a2s.evaluate import ref, names, mean, R
h = load_head(Path(sys.argv[1])); P = {n: probs(h, np.load(R / f"data/feats/orchset/{n}.npy")) for n in names()}; G = {n: ref(n) for n in P}
for iw, op in ((0,0),(1,0),(2,0),(4,0),(2,2),(4,4),(8,4)):
    print(iw, op, mean({n: score(line_notes(P[n], **DEC, interval_weight=iw, octave_penalty=op), *G[n]) for n in P}), flush=True)
