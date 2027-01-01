"""How much annotated music does a2s.finetune need? Solo guitar and flute, learning from a few minutes of other players (or works).
python -m a2s.paper_tune feats DIR [LORA] | fit DIR guitar|flute SPLIT [LORA] | DIR [LORA]
DIR: output of a2s/lora_inst.py with test_audio.zip in DIR/test. LORA: the encoder adapted to ORCHSET only, which has heard neither instrument; without it, the released model."""
import json, sys, time
from pathlib import Path
import numpy as np
MIN = (1, 3, 10)  # minutes of training music; the last one is everything there is, if there is less


def notes(z):
    """labels every 10 ms + onsets -> [start, end, midi]"""
    d = np.load(z); lab, on = d["lab"], d["on"]; out = []; k = (on * 100).astype(int) + 1
    for i, a in enumerate(k):
        if a >= len(lab) or not lab[a]: continue
        b = a; stop = k[i + 1] - 1 if i + 1 < len(k) else len(lab)
        while b < min(stop, len(lab)) and lab[b] == lab[a]: b += 1
        out.append((float(on[i]), b / 100, int(lab[a])))
    return [n for n in out if n[1] - n[0] > .03]


def main():
    k = sys.argv[1]; D = Path(sys.argv[2] if k in ("feats", "fit") else k); meta = json.load(open(D / "meta.json")); T = {"guitar": sorted(f.stem for f in (D / "test").glob("*.npz") if meta[f.stem].get("kind") == "alone"), "flute": sorted(f.stem for f in (D / "test").glob("*.npz") if meta[f.stem]["src"] == "flute")}; lora = next((a for a in sys.argv if a.endswith(".safetensors")), None); F = D / ("tune_" + Path(lora).stem if lora else "tune"); F.mkdir(exist_ok=True)
    from a2s.ensemble import SH
    if k == "feats":
        from a2s.feats import Extractor, load_waveform, SR; from a2s.listen import tune, adapt; import torch
        ex = Extractor(); lora and adapt(ex, lora)
        for n in T["guitar"] + T["flute"]:
            if (F / f"{n}.npz").exists(): continue
            w = torch.as_tensor(load_waveform(D / f"test/{n}.flac", SR)).squeeze(); np.savez(F / f"{n}.npz", **{str(s): ex(tune(w, s)) for s in SH}); print(n, flush=True)
    elif k == "fit":
        import torch; from a2s.finetune import fit, measure; from a2s.feats import HEAD; from sheetsage2_refined.heads import load_head; from safetensors.torch import load_file
        torch.set_num_threads(3); src, sp = sys.argv[3], int(sys.argv[4]); ns = T[src]; gs = sorted({meta[n]["group"] for n in ns}); te = {g for i, g in enumerate(gs) if i % 3 == sp} if src == "guitar" else {gs[sp]}; X = lambda L: [(n, {s: np.load(F / f"{n}.npz")[str(s)] for s in SH}, notes(D / f"test/{n}.npz")) for n in L]
        E, pool = X([n for n in ns if meta[n]["group"] in te]), [n for n in ns if meta[n]["group"] not in te]; np.random.default_rng(sp).shuffle(pool); pool = X(pool); base = load_head(HEAD); lora and base.load_state_dict({k[5:]: v for k, v in load_file(lora).items() if k.startswith("head.")}); R = {"groups": sorted(te), "n": len(E), "0": measure([base], E).tolist()}; print(src, sp, R, flush=True)
        for m in (MIN[1:2] if lora else MIN):
            tr, s = [], 0
            for x in pool:
                if s < m * 60: tr.append(x); s += len(x[1][0]) / 25
            t = time.time(); h = fit(tr, base, log=False); R[str(m)] = dict(minutes=s / 60, clips=len(tr), seconds=time.time() - t, tuned=measure([h], E).tolist(), together=measure([base, h], E).tolist()); print(src, sp, m, R[str(m)], flush=True)
        json.dump(R, open(F / f"{src}_{sp}.json", "w"))
    else:
        for src in T:
            R = [json.load(open(f)) for f in sorted(F.glob(f"{src}_?.json"))]; w = np.array([r["n"] for r in R]); av = lambda v: np.average(v, axis=0, weights=w).round(3)
            print(f"{src}: {w.sum()} recordings tested, {len(R)} splits (right pitch, any octave, notes found)\n  before          ", av([r["0"] for r in R]))
            for m in (m for m in map(str, MIN) if m in R[0]): print(f"  {np.mean([r[m]['minutes'] for r in R]):4.1f} min, {np.mean([r[m]['seconds'] for r in R]):.0f} s  tuned", av([r[m]["tuned"] for r in R]), "averaged with the one before", av([r[m]["together"] for r in R]), "better in", sum(r[m]["together"][2] > r["0"][2] for r in R), "splits")


if __name__ == "__main__": main()
