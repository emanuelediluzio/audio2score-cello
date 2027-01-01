"""Fine-tune only the melody head (frozen encoder) on cached features.
python -m a2s.train NAME --synth DIR [--orch --fold k] ; validates on unseen synthetic clips, never on the test set."""
import argparse, json, re, time, copy
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
from safetensors.torch import save_file
from sheetsage2_refined.heads import load_head
from a2s.model import forward
from a2s.feats import ROOT, HEAD
from a2s.evaluate import ref, names, run, mean
T = 750


def grid(lab, n):
    """[(t0,t1,midi)] -> pitch[n], on[n], off[n]"""
    p, on, off = np.zeros(n, np.int64), np.zeros(n, np.float32), np.zeros(n, np.float32); c = (np.arange(n) + .5) / 25
    for a, b, q in lab:
        if not 21 <= q <= 108: continue
        p[(c >= a) & (c < b)] = q - 20; k = int(a * 25)
        if k < n and a > 0: on[k] = 1; off[k] = a * 25 - (k + .5); p[k] = q - 20
    return p, on, off


def orch_notes(name, shift=0, rate=1.0):
    t, f = ref(name); m = np.where(f > 0, np.round(69 + 12 * np.log2(np.maximum(f, 1) / 440)), 0).astype(int); out = []; s = 0
    for i in range(1, len(m) + 1):
        if i == len(m) or m[i] != m[s]:
            if m[s]: out.append((t[s] / rate, (t[i - 1] + .01) / rate, int(m[s]) + shift))
            s = i
    return out


def work(n):
    """the whole composition: movements of one symphony or suite count as one work"""
    m = re.match(r".*?-(S\d+|Scheherazade|PeerGynt|PicturesExhibition)", n); return m[0] if m else re.sub(r"-ex\d+$", "", n)


def folds(k=4):  # excerpts of one work always share a fold
    ws = sorted({work(n) for n in names()}); np.random.default_rng(0).shuffle(ws); return {n: ws.index(work(n)) % k for n in names()}


def load(dirs):
    X = []
    for d in dirs:
        for f in sorted(Path(d).glob("*.npy")):
            j = Path(str(f).replace("/feats/", "/")).with_suffix(".json"); x = np.load(f); X.append((x, *grid(json.load(open(j)), len(x)), 1.0))
    return X


def batch(items, rng):
    B = [np.zeros((len(items), T, 1024), np.float32), np.zeros((len(items), T), np.int64), np.zeros((len(items), T), np.float32), np.zeros((len(items), T), np.float32), np.zeros((len(items), T), np.float32), np.zeros((len(items), T), np.float32)]
    for i, (x, p, on, off, w) in enumerate(items):
        s = rng.integers(0, max(1, len(x) - T + 1)); n = min(T, len(x))
        for b, v in zip(B, (x, p, on, off)): b[i, :n] = v[s : s + n]
        B[4][i, :n] = 1; B[5][i, :n] = w
    return [torch.from_numpy(b) for b in B]


def loss_fn(o, p, on, off, mask, won):
    ce = (F.cross_entropy(o["melody_pitch"].transpose(1, 2), p, reduction="none", label_smoothing=.02) * mask).sum() / mask.sum()
    # one-frame tolerance on onsets: the penalty is reduced next to an onset
    near = F.max_pool1d(on[:, None], 3, 1, 1)[:, 0]; w = mask * won * torch.where((near > 0) & (on == 0), .3, 1.0)
    b = (F.binary_cross_entropy_with_logits(o["melody_on"], on, pos_weight=torch.tensor(2.0), reduction="none") * w).sum() / mask.sum()
    h = on * mask * won; d = (F.smooth_l1_loss(o["melody_offset"], off, reduction="none") * h).sum() / h.sum().clamp(min=1)
    return ce + 2 * b + .2 * d, ce


def main():
    a = argparse.ArgumentParser(); a.add_argument("name"); a.add_argument("--synth", nargs="*", default=[]); a.add_argument("--val", default="data/feats/synth_val")
    a.add_argument("--orch", action="store_true"); a.add_argument("--fold", type=int, default=-1); a.add_argument("--steps", type=int, default=1500)
    a.add_argument("--lr", type=float, default=3e-4); a.add_argument("--anchor", type=float, default=1e-3); a.add_argument("--orch-frac", type=float, default=.35); a.add_argument("--bs", type=int, default=16); a = a.parse_args()
    torch.set_num_threads(4); torch.manual_seed(0); rng = np.random.default_rng(0)
    head = load_head(HEAD); par = [p for m in (head.inp, head.convs, head.rnn, head.line) for p in m.parameters()]; p0 = [p.detach().clone() for p in par]
    for p in par: p.requires_grad_(True)
    S = load(a.synth); V = load([a.val]); O = []; fd = folds()
    if a.orch:
        for f in sorted((ROOT / "data/feats/orchset_aug").glob("*.npy")):
            n, sh = f.stem.rsplit("__", 1); sh = int(sh)
            if fd[n] == a.fold: continue
            x = np.load(f); O.append((x, *grid(orch_notes(n, sh, 2 ** (sh / 12)), len(x)), 0.0))  # onsets are not annotated: only pitches count
    print(f"synth {len(S)} val {len(V)} orch {len(O)}", flush=True)
    opt = torch.optim.AdamW(par, lr=a.lr, weight_decay=0); sch = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, a.steps, pct_start=.1)

    def val():
        head.eval(); L = A = N = 0
        with torch.no_grad():
            for i in range(0, len(V), 16):
                b = batch(V[i : i + 16], np.random.default_rng(1)); o = forward(head, b[0]); L += loss_fn(o, *b[1:])[0].item(); ok = (o["melody_pitch"].argmax(-1) == b[1]) * b[4]; A += ok.sum().item(); N += b[4].sum().item()
        return L / max(1, len(range(0, len(V), 16))), A / max(N, 1)
    best = (val()[0], None); print("initial val", [round(v, 3) for v in val()], flush=True); t0 = time.time()
    for st in range(1, a.steps + 1):
        head.train(); k = [O[rng.integers(len(O))] if O and (not S or rng.random() < a.orch_frac) else S[rng.integers(len(S))] for _ in range(a.bs)]
        x, *y = batch(k, rng); x = x * (torch.rand(len(x), 1, 1024) > .1) / .9
        if rng.random() < .5:  # time masking: keep the line even when the audio is covered
            for i in range(len(x)): c = rng.integers(0, T - 20); x[i, c : c + rng.integers(3, 20)] = 0
        o = forward(head, x); L, ce = loss_fn(o, *y); R = sum(((p - q) ** 2).sum() for p, q in zip(par, p0)); (L + a.anchor * R).backward()
        torch.nn.utils.clip_grad_norm_(par, 1.0); opt.step(); opt.zero_grad(); sch.step()
        if st % 100 == 0 or st == a.steps:
            v = val(); print(f"{st} loss {L.item():.3f} val {v[0]:.3f} acc {v[1]:.3f} {time.time()-t0:.0f}s", flush=True)
    head.eval(); dst = ROOT / f"models/{a.name}.safetensors"; save_file({k: v.contiguous() for k, v in head.state_dict().items()}, dst)
    te = [n for n in names() if fd[n] == a.fold] if a.fold >= 0 else names(); r = run(head, te); json.dump(r, open(ROOT / f"out/orchset_{a.name}.json", "w"), indent=1)
    b = run(load_head(HEAD), te); print("ORCHSET test", len(te), "base", mean(b), "| new", mean(r), flush=True)


if __name__ == "__main__": main()
