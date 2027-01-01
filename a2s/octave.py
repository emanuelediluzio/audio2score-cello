"""Octave resolver: a small network that re-scores the melody posterior, mostly to choose the right octave.
The same weights look at every pitch, so nothing has to be learnt twice; evidence: the melody head, MuScriptor's notes with their instruments, the spectrum.
python -m a2s.octave prepare | cv TAG"""
import json, sys
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
LO, NP, SR, HOP = 21, 88, 24000, 960
FAM = (("violin", "string_ensemble"), ("viola", "cello", "contrabass"), ("flutes", "oboe", "clarinet", "bassoon", "soprano_and_alto_sax", "tenor_sax", "baritone_sax"), ("trumpet", "french_horn", "trombone", "tuba"))


def rolls(path, n):
    """[families + 1, n, 88]: notes sounding, by family of instruments (last: all the others)"""
    R = np.zeros((len(FAM) + 1, n, NP), np.float32); st = {}
    for e in json.load(open(path)):
        if e["type"] == "start": st[e["index"]] = e
        else:
            s = st.pop(e["start_event_index"])
            if s["instrument"] == "drums" or not 0 <= s["pitch"] - LO < NP: continue
            k = next((i for i, f in enumerate(FAM) if s["instrument"] in f), len(FAM)); R[k, int(s["start_time"] * 25) : max(int(s["start_time"] * 25) + 1, int(round(e["end_time"] * 25))), s["pitch"] - LO] = 1
    return R


def spectrum(wave, n):
    """[n, 88 + 24] level of each semitone, dB below the loudest of the frame, scaled to 0..1"""
    import librosa
    C = np.abs(librosa.cqt(np.asarray(wave, np.float32), sr=SR, hop_length=HOP, fmin=librosa.midi_to_hz(LO), n_bins=100, filter_scale=.8)).T; C = np.pad(C, ((0, max(0, n - len(C))), (0, NP + 24 - 100)))[:n]
    return np.clip(1 + 20 * np.log10(C / (C.max(1, keepdims=True) + 1e-9) + 1e-9) / 60, 0, 1).astype(np.float32)


def shift(x, k):
    """value k semitones above, zero outside the keyboard"""
    y = torch.zeros_like(x)
    if k >= 0: y[..., : x.shape[-1] - k] = x[..., k:]
    else: y[..., -k:] = x[..., :k]
    return y


def smooth(x, s):
    k = torch.exp(-.5 * (torch.arange(-3 * s, 3 * s + 1, device=x.device) / s) ** 2); k = k / k.sum(); return F.conv1d(F.pad(x[:, None], (3 * s, 3 * s), mode="replicate"), k[None, None])[:, 0]


def stack(lp, R, C):
    """lp [B,T,89] log-posterior, R [B,fam,T,88], C [B,T,112] -> [B,channels,T,88]"""
    p = lp[..., 1:].exp(); l = (lp[..., 1:].clamp(min=-12) + 12) / 12; a = R.amax(1); q = torch.arange(NP, device=lp.device, dtype=torch.float32)
    above = (a.flip(-1).cumsum(-1).flip(-1) - a) / 4; top = a * (above == 0); m = p.sum(-1) + 1e-3; mu = smooth((p * q).sum(-1), 75) / smooth(m, 75)  # local register, about 3 s each way
    d = (q - mu[..., None]) / 12; pc = torch.stack([shift(p, 12 * k) for k in range(-7, 8)]).sum(0); g = (q - 43) / 24; mean = p.mean(1, keepdim=True).expand_as(p) * 10
    ch = [l, p, pc, a, top, above, d, d.abs(), g.expand_as(p), (g ** 2).expand_as(p), mean, *R.unbind(1), C[..., :NP], C[..., 12 : NP + 12], C[..., 19 : NP + 19], C[..., 24 : NP + 24], shift(C[..., :NP], -12)]
    ch += [shift(x, k) for x in (l, a, top, mean) for k in (-24, -12, 12, 24)]; return torch.stack(ch, 1)


class Resolver(nn.Module):
    def __init__(self, n=37, h=32):
        super().__init__(); self.inp = nn.Conv2d(n, h, 1); self.t = nn.ModuleList(nn.Conv2d(h, h, (9, 1), padding=(4 * d, 0), dilation=(d, 1)) for d in (1, 4, 12)); self.mix = nn.ModuleList(nn.Conv2d(h, h, 1) for _ in range(3)); self.out = nn.Conv2d(h, 1, 1); self.rest = nn.Parameter(torch.zeros(1)); self.drop = nn.Dropout2d(.1)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)

    def forward(self, lp, R, C):
        x = F.gelu(self.inp(stack(lp, R, C)))
        for c, m in zip(self.t, self.mix): x = x + self.drop(F.gelu(m(F.gelu(c(x)))))
        return torch.cat([lp[..., :1] + self.rest, lp[..., 1:].clamp(min=-12) + self.out(x)[:, 0]], -1)


def fit(D, steps=600, lr=2e-3, seed=0, dev="mps", T=300, bs=12):
    """D: [(lp, R, C, label)] numpy; labels 0 = silence, else pitch + 1"""
    torch.manual_seed(seed); rng = np.random.default_rng(seed); m = Resolver().to(dev); opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=.02); sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, steps, pct_start=.1)
    for _ in range(steps):
        B = []
        for i in rng.integers(len(D), size=bs):
            lp, R, C, y = D[i]; s = rng.integers(0, max(1, len(y) - T + 1)); k = int(rng.integers(-5, 6)); cut = lambda x: np.pad(x[s : s + T], ((0, T - len(x[s : s + T])),) + ((0, 0),) * (x.ndim - 1))
            l, r, c, z = cut(lp), cut(R.transpose(1, 0, 2)), cut(C), cut(y); w = np.zeros(T, np.float32); w[: len(y[s : s + T])] = 1  # transposed by k semitones
            def roll(x, fill):
                o = np.full_like(x, fill); n = x.shape[-1]
                if k >= 0: o[..., k:] = x[..., : n - k]
                else: o[..., :k] = x[..., -k:]
                return o
            l = np.concatenate([l[:, :1], roll(l[:, 1:], -12)], 1); z = np.where((z > 0) & (z + k >= 1) & (z + k <= NP), z + k, 0)
            if rng.random() < .15: r = r * 0  # must also work when the transcription misses everything
            B.append((l, roll(r, 0).transpose(1, 0, 2), roll(c, 0), z, w))
        l, r, c, z, w = (torch.from_numpy(np.stack(b)).to(dev) for b in zip(*B)); o = m(l, r, c); L = (F.cross_entropy(o.transpose(1, 2), z, reduction="none", label_smoothing=.02) * w).sum() / w.sum()
        L.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); opt.zero_grad(); sch.step()
    return m.eval()


@torch.no_grad()
def rescore(ms, lp, R, C, dev="mps"):
    """average of the networks -> new melody posterior [T, 89]"""
    a = [torch.from_numpy(x)[None].to(dev) for x in (lp, R, C)]; return torch.stack([torch.softmax(m(*a), -1) for m in ms]).mean(0)[0].cpu().numpy()


def prepare():
    from a2s.evaluate import R as ROOT, names, ref; from a2s.feats import HEAD, load_waveform; from a2s.model import probs; from sheetsage2_refined.heads import load_head
    d = ROOT / "data/feats/octave"; d.mkdir(exist_ok=True); h = load_head(HEAD)
    for n in names():
        f = np.load(ROOT / f"data/feats/orchset/{n}.npy"); pr = probs(h, f); N = len(f); t, g = ref(n); c = np.minimum(((np.arange(N) + .5) * 4).astype(int), len(g) - 1); g = np.where((np.arange(N) + .5) / 25 <= t[-1] + .01, g[c], 0)
        y = np.where(g > 0, np.round(69 + 12 * np.log2(np.maximum(g, 1) / 440)) - LO + 1, 0).astype(np.int64); w = load_waveform(ROOT / f"data/orchset/Orchset/audio/mono/{n}.wav", SR)
        np.savez_compressed(d / f"{n}.npz", lp=np.log(np.clip(pr["melody_pitch"], 1e-9, 1)).astype(np.float32), on=pr["melody_on"], off=pr["melody_offset"], R=rolls(ROOT / f"out/poly/orchset/{n}.json", N), C=spectrum(np.asarray(w).squeeze(), N), y=y)
    print("prepared", len(names()))


if __name__ == "__main__":
    if sys.argv[1] == "prepare": prepare(); sys.exit()
    from a2s.evaluate import R as ROOT, names, ref, score; from a2s.train import folds, work; from a2s.model import DEC; from sheetsage2_refined.melody import line_notes
    import time
    tag, seeds = sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 1; fd = folds(); Z = {n: dict(np.load(ROOT / f"data/feats/octave/{n}.npz")) for n in names()}; res = {}; t0 = time.time()
    for k in range(4):
        D = [(Z[n]["lp"], Z[n]["R"], Z[n]["C"], Z[n]["y"]) for n in Z if fd[n] != k]; ms = [fit(D, seed=s) for s in range(seeds)]
        for n in Z:
            if fd[n] == k: z = Z[n]; p = rescore(ms, z["lp"], z["R"], z["C"]); res[n] = score(line_notes(dict(melody_pitch=p, melody_on=z["on"], melody_offset=z["off"], melody_vocal=z["on"] * 0), **DEC), *ref(n)); np.save(ROOT / f"data/feats/octave/{n}.{tag}.npy", p)
        print("fold", k, {m: round(float(np.mean([v[m] for a, v in res.items() if fd[a] == k])), 3) for m in ("RPA", "RCA", "OA")}, f"{time.time()-t0:.0f}s", flush=True)
    from a2s.model import notes; json.dump(res, open(ROOT / f"out/octave_{tag}.json", "w")); b = {n: score(line_notes(dict(melody_pitch=np.exp(z["lp"]), melody_on=z["on"], melody_offset=z["off"], melody_vocal=z["on"] * 0), **DEC), *ref(n)) for n, z in Z.items()}
    N = sorted(res); W = np.array([work(n) for n in N]); ws = sorted(set(W)); I = {w: np.flatnonzero(W == w) for w in ws}; rng = np.random.default_rng(0); B = [np.concatenate([I[w] for w in rng.choice(ws, len(ws))]) for _ in range(5000)]
    for m in ("RPA", "RCA", "OA"): x, y = (np.array([r[n][m] for n in N]) for r in (b, res)); d = y - x; print(tag, m, x.mean().round(3), "->", y.mean().round(3), f"{d.mean():+.3f}", np.percentile([d[i].mean() for i in B], [2.5, 97.5]).round(3), f"better on {sum(d[I[w]].mean() > 0 for w in ws)}/{len(ws)}", flush=True)
