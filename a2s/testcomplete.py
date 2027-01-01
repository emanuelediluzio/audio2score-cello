"""The completion steps on ORCHSET, each work with the fold that never saw it"""
import numpy as np
from multiprocessing import Pool


def job(k):
    import torch; torch.set_num_threads(1)
    from a2s.evaluate import R, ref, names, score; from a2s.train import folds; from a2s.voices import poly; from a2s.model import notes; from a2s.fuse import fused_notes; from a2s.complete import octaves, fill; from sheetsage2_refined.heads import load_head
    fd = folds(); h = load_head(R / f"models/B_orch_f{k}.safetensors"); o = {}
    for n in names():
        if fd[n] != k: continue
        f = np.load(R / f"data/feats/orchset/{n}.npy"); P = poly(R / f"out/poly/orchset/{n}.json"); g = ref(n); a = notes(h, f); b = fused_notes(h, f, P, 1, 0); e = len(f) / 25
        o[n] = [list(score(x, *g).values()) for x in (a, octaves(a, P), fill(a, P, e), b, octaves(b, P), fill(octaves(b, P), P, e))]
    return o


if __name__ == "__main__":
    with Pool(4) as p: r = {k: v for d in p.map(job, range(4), 1) for k, v in d.items()}
    X = np.array(list(r.values())); print("RPA RCA OA VR VFA")
    for t, x in zip(("base", "octaves", "fill", "vote", "vote+octaves", "vote+octaves+fill"), X.transpose(1, 0, 2)): print(f"{t:20s}", x.mean(0).round(3))
