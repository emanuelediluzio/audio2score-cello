"""How much a silent or leaping cello should cost: dev pieces only."""
import numpy as np
from multiprocessing import Pool
from a2s.testvoices import SET, one
if __name__ == "__main__":
    ws = [dict(leapc=x) for x in (.05, .08, .1, .15, .2)]
    with Pool(4) as p: r = np.array([x[1] for x in p.map(one, [(n, w) for w in ws for n in SET["dev"]], 1)]).reshape(len(ws), -1, 3)
    for w, x in zip(ws, r): print(w, x.mean(0).round(3), "vlc", x[:, 2])
