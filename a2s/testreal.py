"""The cello line on real quartet recordings: 45 s from each of the 57 in MusicNet (21 works). Nothing was tuned on them.
python -m a2s.testreal notes DIR [named|free]   MuScriptor, told "violin, viola, cello" or nothing (slow; what is there is kept)
python -m a2s.testreal listen DIR [LORA] [pair]  the melody model; pair: averaged with the released one
python -m a2s.testreal DIR                       tables, with 95% intervals from a bootstrap over works
DIR: <id>.flac and <id>.json {work, movement, notes: [start, end, pitch, inst]} (General MIDI from 1: 41 violin, 42 viola, 43 cello)"""
import json, sys, subprocess
from pathlib import Path
import numpy as np
N = 1125; HINT = dict(named=["--instruments", "violin,viola,cello"], free=[])


def line(ns, low=False):
    """one pitch per 40 ms frame: the highest note sounding, or the lowest"""
    r = np.zeros(N, int)
    for x in sorted(ns, key=lambda n: -n["pitch"] if low else n["pitch"]): r[int(round(x["start"] * 25)) : int(round(x["end"] * 25))] = x["pitch"]
    return r


def held(r):
    """frames -> notes"""
    c = np.r_[0, np.flatnonzero(np.diff(r)) + 1, len(r)]; return [dict(start=a / 25, end=b / 25, pitch=int(r[a])) for a, b in zip(c, c[1:]) if r[a]]


def job(a):
    D, i = a; from a2s.voices import poly, assign; from a2s.fuse import fuse; from a2s.model import DEC; from a2s.ghost import clean_poly; from a2s.notate import clean; from a2s.complete import octaves, fill, repeats; from a2s.teste2e import f1, roll; from a2s.paper_cello import lowest; from sheetsage2_refined.melody import line_notes
    q = json.load(open(D / f"{i}.json")); Q = {k: [n for n in q["notes"] if n["inst"] == k] for k in (41, 42, 43)}; vc = line(Q[43], True); top = line(Q[41]); rl = lambda ns: roll(ns, N); pr = dict(np.load(D / f"post/{i}.npz")); o = {}
    for h in HINT:
        P0 = poly(D / h / f"{i}.json")
        for flt in (False, True):
            P = clean_poly(P0, str(D / f"{i}.flac")) if flt else P0; m = repeats(clean(line_notes(fuse(pr, P, 1, 1), **DEC)), P, pr["melody_on"]); m = fill(octaves(m, P), P, N / 25) if len(m) > 1 else m; t = assign(held(top), P); e = assign(m, P); mel = rl(m)
            o[f"{h}{' filter' if flt else ''}"] = [f1(vc, rl(t[3])), f1(vc, lowest(P, top, rl)), f1(vc, rl(e[3])), f1(vc, lowest(P, mel, rl)), f1(top, mel), float(((mel == top) & (top > 0)).sum() / max(1, (top > 0).sum())), float(((mel % 12 == top % 12) & (top > 0) & (mel > 0)).sum() / max(1, (top > 0).sum()))]
    return i, q["work"], o


def main():
    k = sys.argv[1]
    if k == "notes":
        from a2s.score import muscriptor
        D = Path(sys.argv[2])
        for h in sys.argv[3:] or HINT:
            (D / h).mkdir(exist_ok=True)
            for f in sorted(D.glob("*.flac")):
                j = D / h / f"{f.stem}.json"
                if not j.exists(): r = subprocess.run([muscriptor(), "transcribe", str(f), "--model", "medium", "-f", "json", "-o", str(j), *HINT[h]], capture_output=True, text=True); print(h, f.stem, r.returncode, r.stderr[-200:] if r.returncode else "", flush=True)
    elif k == "listen":
        from a2s.feats import load_waveform, SR, HEAD; from a2s.listen import listen
        D = Path(sys.argv[2]); (D / "post").mkdir(exist_ok=True)
        for f in sorted(D.glob("*.flac")):
            z = D / f"post/{f.stem}.npz"
            if not z.exists(): np.savez_compressed(z, **listen(load_waveform(f, SR), [HEAD] if "pair" in sys.argv else (), lora=next((a for a in sys.argv[3:] if a != "pair"), True))); print(f.stem, flush=True)
    else:
        from multiprocessing import Pool
        D = Path(k); I = sorted(f.stem for f in D.glob("*.flac") if (D / f"post/{f.stem}.npz").exists() and all((D / h / f"{f.stem}.json").exists() for h in HINT) and any(n["inst"] == 43 for n in json.load(open(D / f"{f.stem}.json"))["notes"]))  # in one of them the cello is silent for the whole excerpt, or not annotated
        with Pool(6) as p: R = p.map(job, [(D, i) for i in I], 1)
        W = np.array([w for _, w, _ in R]); ws = sorted(set(W)); J = {w: np.flatnonzero(W == w) for w in ws}; rng = np.random.default_rng(0); B = [np.concatenate([J[w] for w in rng.choice(ws, len(ws))]) for _ in range(5000)]; ci = lambda d: np.percentile([d[b].mean() for b in B], [2.5, 97.5]).round(3)
        print(f"{len(R)} recordings, {len(ws)} works\ncello F1: top violin line given (ours, lowest note) | everything from audio (ours, lowest note) | melody against the top violin line: F1, right pitch, right note in any octave")
        X = {c: np.array([o[c] for *_, o in R]) for c in R[0][2]}
        for c, x in X.items(): print(f"{c:14s}", x.mean(0).round(3), "ours", ci(x[:, 0]), "| ours - lowest", (x[:, 0] - x[:, 1]).mean().round(3), ci(x[:, 0] - x[:, 1]), "| from audio", (x[:, 2] - x[:, 3]).mean().round(3), ci(x[:, 2] - x[:, 3]))
        for a, b in (("named", "free"), ("free filter", "free"), ("named filter", "named"), ("named filter", "free filter")): d = X[a][:, 0] - X[b][:, 0]; e = X[a][:, 2] - X[b][:, 2]; print(f"{a} - {b}: {d.mean():+.3f} {ci(d)} | from audio {e.mean():+.3f} {ci(e)}")
        for i, w, o in R: print("   ", i, w, *[f"{c} {np.round(v, 2)}" for c, v in o.items() if c == "named filter"])


if __name__ == "__main__": main()
