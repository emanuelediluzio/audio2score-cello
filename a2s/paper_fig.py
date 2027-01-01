"""Figure: melody accuracy per composition, released head and adapted model (prints pgfplots code). python -m a2s.paper_fig SCORES.json   (made by a2s.paper_inst; the released head comes from out/ensemble.json)"""
import json, sys
import numpy as np
from a2s.train import work
T = {"Beethoven-S3": "Beethoven, Symphony 3", "Beethoven-S5": "Beethoven, Symphony 5", "Beethoven-S7": "Beethoven, Symphony 7", "Beethoven-S9": "Beethoven, Symphony 9", "Brahms-HungarianDance-n5": "Brahms, Hungarian Dance 5", "Brahms-S3": "Brahms, Symphony 3", "Dvorak-S9": "Dvo\\v{r}\\'ak, Symphony 9", "Grieg-PeerGynt": "Grieg, Peer Gynt", "Haydn-S94": "Haydn, Symphony 94", "Holst-ThePlanets-Jupiter": "Holst, The Planets", "Musorgski-Ravel-PicturesExhibition": "Mussorgsky/Ravel, Pictures", "Profofiev-Romeo&Juliet-DanceKnights": "Prokofiev, Romeo and Juliet", "Ravel-Bolero": "Ravel, Bol\\'ero", "Rimski-Korsakov-Scheherazade": "Rimsky-Korsakov, Scheherazade", "Schubert-S8": "Schubert, Symphony 8", "Smetana-MaVlast-Vltava": "Smetana, The Moldau", "Strauss-BlueDanube": "Strauss, The Blue Danube", "Tchaikovsky-SwanLake-Scene": "Tchaikovsky, Swan Lake", "Wagner-Tannhauser-Act2": "Wagner, Tannh\\\"auser"}
r = json.load(open("out/ensemble.json")); S = "all"; q = json.load(open(sys.argv[1])); r[S] = {n: dict(RPA=q[n][S][0]) for n in r["base"]}; G = {}
for n in r[S]: G.setdefault(work(n), []).append(n)
X = sorted(((np.mean([r[S][n]["RPA"] for n in N]), np.mean([r["base"][n]["RPA"] for n in N]), w, len(N)) for w, N in G.items()), key=lambda x: x[0] - x[1]); c = lambda v: "".join(f"({100*a:.1f},{i})" for i, a in enumerate(v, 1))
print(r"""\begin{tikzpicture}
\begin{axis}[width=.5\columnwidth,height=66mm,scale only axis,xmin=0,xmax=100,ymin=.3,ymax=%.1f,xlabel={Raw pitch accuracy (\%%)},ytick={1,...,%d},
 yticklabels={%s},tick label style={font=\scriptsize},label style={font=\footnotesize},axis line style={draw=none},tick style={draw=none},xmajorgrids,grid style={sgrid},
 legend style={font=\scriptsize,draw=none,at={(0,1.01)},anchor=south west,legend columns=2,column sep=4pt},clip=false]""" % (len(X) + .7, len(X), ",".join("{%s (%d)}" % (T[w], k) for *_, w, k in X)))
for i, (a, b, *_) in enumerate(X, 1): print(r"\draw[smute,line width=.8pt] (axis cs:%.1f,%d) -- (axis cs:%.1f,%d);" % (100 * b, i, 100 * a, i))
print(r"\addplot[only marks,mark=*,mark size=2pt,draw=smute,fill=white,line width=.8pt] coordinates {%s}; \addlegendentry{Released head}" % c([b for _, b, *_ in X])); print(r"\addplot[only marks,mark=*,mark size=2.2pt,sone] coordinates {%s}; \addlegendentry{Ours}" % c([a for a, *_ in X])); print(r"\end{axis}\end{tikzpicture}")
