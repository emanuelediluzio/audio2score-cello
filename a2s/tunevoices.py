"""Voice assignment weights: one parameter at a time, dev pieces only."""
import numpy as np
from multiprocessing import Pool
from a2s.testvoices import SET, one
from a2s.voices import W
G = dict(rest=(.1, .4, 1), lost=(.8, 1.5, 3), bass=(.5, 1, 2, 4), cross=(.3, 1, 2.5), leap=(.02, .05, .1, .2), leave=(1, 3, 6), mid=(.01, .03, .06, .1))
if __name__ == "__main__":
    with Pool(4) as p:
        ev = lambda ws: np.array([x[1] for x in p.map(one, [(n, w) for w in ws for n in SET["dev"]], 1)]).reshape(len(ws), 5, 3).mean(1)
        w = dict(W); s = ev([w])[0]; print("inizio", s.round(3))
        for g in range(2):
            for k, v in G.items():
                c = [w | {k: x} for x in v]; r = ev(c); i = int(r.mean(1).argmax())
                if r[i].mean() > s.mean() + .001: w, s = c[i], r[i]; print(k, v[i], s.round(3), flush=True)
        print(w)
