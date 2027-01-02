"""Earlier melody networks with their authors' weights, ported from Keras to PyTorch and run on our recordings.
  Deep Salience (Bittner et al., ISMIR 2017), multitask salience (Bittner et al., 2018), source-filter NMF + C-RNN (Basaran et al., ISMIR 2018)
python -m a2s.rivals check RIVALS            compare the port with the outputs the authors published for one MedleyDB track
python -m a2s.rivals run RIVALS OUT FILE...  write OUT/<name>.npz with the pitch track of every network (negative Hz = unvoiced)
python -m a2s.rivals score INST OUT          the table, with intervals from a bootstrap over works"""
import sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
SR, HOP, HARM = 22050, 256, (.5, 1, 2, 3, 4, 5)
FREQ = 32.7 * 2 ** (np.arange(360) / 60)


def hcqt(y):
    import librosa
    C = [np.abs(librosa.cqt(y, sr=SR, hop_length=HOP, fmin=32.7 * h, n_bins=360, bins_per_octave=60)) for h in HARM]; n = min(c.shape[1] for c in C)
    return np.stack([c[:, :n] for c in C]).astype(np.float32)


def sfnmf(y, wf0, iters=40):
    """Durrieu's source-filter model as configured by Basaran et al.: activation of 301 pitches (5 per semitone from 55 Hz)"""
    import torch
    L, e = 1024, 1e-20; w = np.sin(np.pi * np.arange(L) / L); y = np.r_[np.zeros(L // 2), y]; N = int(np.ceil((len(y) - L) / HOP + 1) + 1); y = np.r_[y, np.zeros((N - 1) * HOP + L - len(y))]
    SX = np.maximum(np.abs(np.fft.rfft(w * np.lib.stride_tricks.sliding_window_view(y, L)[::HOP][:N], axis=1).T) ** 2, 1e-9); F = L // 2 + 1
    W0 = np.load(wf0)["WF0"][:F]; W0 = W0 / W0.max(0)
    P, K, R = 30, 10, 40; ov = .75; ls = int(2 * np.floor(np.ceil(F / ((1 - ov) * (P - 1) + 1 - 2 * ov)) / 2)); c = np.round(np.arange(-3, P - 3) * (1 - ov) * ls + ls / 2); big = np.zeros(4 * F); big[2 * F - ls // 2:2 * F + ls // 2] = np.hanning(ls); G = np.stack([big[(np.arange(F) - q + 2 * F).astype(int)] for q in c], 1)
    T = lambda a: torch.from_numpy(np.ascontiguousarray(a)).double(); SX, W0, G = T(SX), T(W0), T(G); g = torch.Generator().manual_seed(0); rnd = lambda *s: torch.randn(*s, generator=g, dtype=torch.float64).abs()
    HG, HP, H0, HM, WM = rnd(P, K), rnd(K, N), rnd(W0.shape[1], N), rnd(R, N), rnd(F, R); s = HG.sum(0); HG = HG / s; HP = HP * s[:, None]
    WP = G @ HG; SP = WP @ HP; S0 = W0 @ H0; SM = WM @ HM; X = S0 * SP + SM; mx = lambda a: a.clamp_min(e)
    for _ in range(iters):
        H0 = H0 * (W0.T @ (SP * SX / mx(X ** 2)) / mx(W0.T @ (SP / mx(X)))); S0 = mx(W0 @ H0); X = mx(S0 * SP + SM)
        HP = HP * (WP.T @ (S0 * SX / mx(X ** 2)) / mx(WP.T @ (S0 / mx(X)))); SP = mx(WP @ HP); X = mx(S0 * SP + SM)
        HM = mx(HM * (WM.T @ (SX / mx(X ** 2)) / mx(WM.T @ (1 / mx(X))))); SM = mx(WM @ HM); X = mx(S0 * SP + SM)
        HG = mx(HG * (G.T @ ((S0 * SX / mx(X ** 2)) @ HP.T) / mx(G.T @ ((S0 / mx(X)) @ HP.T)))); s = HG.sum(0); HG = HG / s; HP = HP * s[:, None]; WP = mx(G @ HG); SP = mx(WP @ HP); X = mx(S0 * SP + SM)
        WM = mx(WM * ((SX / mx(X ** 2)) @ HM.T / mx((1 / mx(X)) @ HM.T))); s = WM.sum(0); WM = WM / s; HM = HM * s[:, None]; SM = mx(WM @ HM); X = mx(S0 * SP + SM)
    return H0.numpy().astype(np.float32)


class Net:
    """layers by position in the Keras file: conv with TensorFlow's 'same' padding, batch normalisation with its moving statistics"""
    def __init__(s, path, dev):
        import torch
        z = np.load(path); s.W = {}; s.dev = dev
        for k in z.files: i, l, n = k.split("|"); s.W.setdefault(l, []).append(torch.from_numpy(z[k]).float())
        s.L = list(s.W)

    def conv(s, l, x, act="relu"):
        import torch, torch.nn.functional as F
        k, b = (a.to(s.dev) for a in s.W[l]); k = k.permute(3, 2, 0, 1); h, w = k.shape[2] - 1, k.shape[3] - 1
        x = F.conv2d(F.pad(x, (w // 2, w - w // 2, h // 2, h - h // 2)), k, b); return x.relu() if act == "relu" else x.sigmoid()

    def bn(s, l, x):
        g, b, m, v = (a.to(s.dev)[None, :, None, None] for a in s.W[l]); return (x - m) / (v + 1e-3).sqrt() * g + b


def salience(net, x):
    L = net.L
    for i in range(0, 12, 2): x = net.conv(L[i + 1], net.bn(L[i], x), "relu" if i < 10 else "sigmoid")
    return x


def multitask(net, x):
    import torch
    b = lambda n: f"batch_normalization_{n}"; y = x
    for i, l in enumerate(("pitch_layer1", "pitch_layer2", "smoothy2", "distribute")): y = net.bn(b(i + 1), net.conv(l, y))
    p = net.conv("multif0_presqueeze", y, "sigmoid"); y = net.bn(b(6), torch.cat([p, net.bn(b(5), net.conv("timbre_layer1", p * x))], 1))
    for i, l in enumerate(("melody_filters", "melody_filters2", "melody_filters3", "melody_filters4", "melody_filters5")):
        y = net.conv(l, y); y = net.bn(b(7 + i), y) if b(7 + i) in net.W else y
    return net.conv("melody_presqueeze", y, "sigmoid")


def blocks(f, net, x, dev, n=250, c=20):
    """a long recording in small pieces: the context is wider than what the networks see, so the result is that of the whole recording"""
    import torch
    o = []
    for t in range(0, x.shape[2], n): a = max(0, t - c); y = f(net, x[None, :, :, a:t + n + c].to(dev))[0, 0].cpu().numpy(); o.append(y[:, t - a:t - a + n])
    if dev == "mps": torch.mps.empty_cache()
    return np.concatenate(o, 1)


def crnn(net, H):
    import torch, torch.nn.functional as F
    n = H.shape[1]
    if n < 500: H = np.pad(H, ((0, 0), (0, 500 - n)))
    m = H.shape[1]; X = np.concatenate([H[:, :m // 500 * 500], H[:, -500:]], 1); X = X / np.maximum(np.abs(X).sum(0), 1e-12); x = torch.from_numpy(X.T.reshape(-1, 1, 25, 301).copy()).float(); L = net.L; W = net.W
    for i, (c, pad) in enumerate(((0, (2, 2, 0, 0)), (2, (2, 2, 1, 1)), (4, (1, 1, 1, 1)), (6, (7, 7, 1, 1)))): k, b = W[L[c]]; x = net.bn(L[c + 1], F.conv2d(F.pad(x, pad), k.permute(3, 2, 0, 1), b, stride=(1, 5) if i == 0 else 1).relu())
    k, b = W[L[8]]; x = F.conv2d(x, k.permute(3, 2, 0, 1), b).relu()[:, 0].reshape(-1, 500, 61)
    hs = lambda a: (.2 * a + .5).clamp(0, 1)

    def gru(x, k, u, b):
        h = torch.zeros(len(x), 128); o = []; q = x @ k + b
        for t in range(x.shape[1]): z, r = hs(q[:, t, :128] + h @ u[:, :128]), hs(q[:, t, 128:256] + h @ u[:, 128:256]); h = z * h + (1 - z) * torch.tanh(q[:, t, 256:] + (r * h) @ u[:, 256:]); o.append(h)
        return torch.stack(o, 1)
    w = W["rnn1"]; x = torch.cat([gru(x, *w[:3]), gru(x.flip(1), *w[3:]).flip(1)], 2); k, b = W["output"]; p = (x @ k + b).reshape(-1, 62).softmax(1).numpy()
    f = 55 * 2 ** (p[:, 1:].argmax(1) / 12) * np.where(p.argmax(1) == 0, -1, 1); f[m - 500:m] = f[-500:].copy(); return f[:n]


def chime(a):
    """CHIME (George, 2026), a convolutional and recurrent network; features, windows and weights as in the authors' notebook, here with both window lengths found there"""
    import librosa, torch, torch.nn as nn
    torch.set_num_threads(2); f, out, R = a; o = Path(out) / f"{Path(f).stem}.chime.npz"
    if o.exists(): return
    C, B, L, A, D = nn.LazyConv2d, nn.LazyBatchNorm2d, nn.LazyLinear, nn.ReLU, nn.Dropout; m = nn.Module(); m.finalLayer = nn.Sequential(C(12, 5, padding="same"), B(), A(), C(6, (53, 3), padding="same"), B(), A(), C(4, (3, 7), padding="same"), B(), A(), C(2, 1))
    m.pitch = nn.Sequential(A(), D(), L(288)); m.plstm = nn.Sequential(A(), D(), L(288), nn.GRU(288, 288, batch_first=True, bidirectional=True)); m.vlstm = nn.GRU(48, 36, bidirectional=True, batch_first=True, num_layers=3); m.final = nn.Sequential(L(16), A(), D(), L(1))
    m.analyze = nn.Sequential(C(12, 5, padding=(0, 2), stride=(2, 1)), B(), A(), C(6, (53, 3), padding=(0, 1), stride=(3, 1)), B(), A(), C(6, (5, 1), stride=(2, 1)), B(), A(), nn.AdaptiveMaxPool2d((8, None)))
    y, _ = librosa.load(f, sr=44100); F0 = librosa.note_to_hz("C2"); H = [librosa.amplitude_to_db(np.abs(librosa.cqt(y, sr=44100, n_bins=288, bins_per_octave=48, fmin=h * F0, hop_length=512)), ref=np.max) for h in HARM]; n = min(h.shape[1] for h in H); x = torch.from_numpy(np.stack([(np.maximum(h[:, :n], -80) + 80) / 80 for h in H])).float(); r = {}
    for k, w in (("PaperCHIME", 86), ("PaperCHIME", 172), ("UltimateCHIME", 86)):
        m.load_state_dict(torch.load(Path(R) / f"chime/{k}.pt", weights_only=True, map_location="cpu")); m.eval(); P, V, c = np.zeros((n, 288)), np.zeros(n), np.zeros(n)
        with torch.no_grad():
            for i in [*range(0, n - w + 1, w // 2), n - w]: z = x[None, :, :, i:i + w]; p = m.pitch(m.plstm(m.finalLayer(z).flatten(1, 2).transpose(1, 2))[0]); v = m.final(m.vlstm(m.analyze(torch.cat([p.softmax(-1).transpose(1, 2)[:, None], z], 1)).flatten(1, 2).transpose(1, 2))[0]); P[i:i + w] += p[0].numpy(); V[i:i + w] += v[0, :, 0].numpy(); c[i:i + w] += 1
        r[f"{k} {w}"] = F0 * 2 ** (P.argmax(1) / 48); r[f"{k} {w} conf"] = 1 / (1 + np.exp(-V / c))
    np.savez(o, **r)


def feats(a):
    import librosa, torch
    torch.set_num_threads(2); f, out, R = a; o = Path(out) / f"{Path(f).stem}.feat.npz"
    if not o.exists(): y, _ = librosa.load(f, sr=SR); np.savez(o, hcqt=hcqt(y), hf0=sfnmf(y, Path(R) / "crnn/wf0.npz"))
    return o


def run(R, out, files):
    import torch, librosa
    R, out = Path(R), Path(out); out.mkdir(parents=True, exist_ok=True); dev = "mps" if torch.backends.mps.is_available() else "cpu"; todo = [f for f in files if not (out / f"{Path(f).stem}.npz").exists()]
    N = {"ds " + m: Net(R / f"ds/{m}.npz", dev) for m in ("melody1", "melody2", "melody3")} | {"mt " + m: Net(R / f"mt/multitask_{m}.npz", dev) for m in ("base_experiment", "mf0_melody", "all_plus_guitar")}; C = Net(R / "crnn/weights_C-RNN.npz", "cpu")
    with Pool(2) as p, torch.no_grad():
        for j, o in enumerate(p.imap(feats, [(f, str(out), str(R)) for f in todo])):
            z = np.load(o); h = z["hcqt"]; r = {}
            for k, net in N.items():
                ds = k[0] == "d"; x = h if ds else h[1:]; P = blocks(salience if ds else multitask, net, torch.from_numpy(librosa.amplitude_to_db(x, ref=np.max) / 80 + 1).float(), dev); r[k] = FREQ[P.argmax(0)]; r[k + " conf"] = P.max(0)
            r["crnn"] = crnn(C, z["hf0"]); r["sfnmf"] = 55 * 2 ** (z["hf0"].argmax(0) / 60); np.savez(out / o.name.replace(".feat", ""), **r); o.unlink(); print(j + 1, len(todo), o.name, flush=True)


def score(D, out):
    """every network against ours, by kind of recording; the voicing threshold is the authors' (0.3; 0.731 for CHIME) and, in brackets, the best one for this very test"""
    import json
    from a2s.evaluate import ref
    from a2s.paper_melody import track
    D, out = Path(D), Path(out); meta = json.load(open(D / "meta.json")); S = json.load(open(D / "scores.json")); rng = np.random.default_rng(0); TH = np.r_[0, .05:.95:.05]; kinds = {}
    for n in S: kinds.setdefault(" ".join([meta[n]["src"], meta[n].get("kind", "")]).strip(), []).append(n)
    for kind, ns in kinds.items():
        ns = [n for n in ns if (out / f"{n}.chime.npz").exists()]; full = all((out / f"{n}.npz").exists() for n in ns)
        if not ns: continue
        X, B = {a: np.array([S[n][b][:3] for n in ns]) for a, b in (("ours", "all"), ("released", "released"), ("highest note", "highest note"), ("pYIN", "pYIN")) if all(b in S[n] for n in ns)}, {}
        for n in ns:
            z = dict(np.load(out / f"{n}.npz")) if full else {}
            if (D / f"test/{n}.npz").exists(): d = np.load(D / f"test/{n}.npz"); r = np.where(d["lab"] > 0, 440 * 2 ** ((d["lab"] - 69) / 12), 0.0); t = np.arange(len(r)) / 100
            else: t, r = ref(n)
            if (out / f"{n}.chime.npz").exists(): z |= dict(np.load(out / f"{n}.chime.npz"))
            for k in z:
                if k.endswith("conf"): continue
                i = np.minimum(np.round(t * (44100 / 512 if "CHIME" in k else SR / HOP)).astype(int), len(z[k]) - 1); f = z[k][i]; c = z[k + " conf"][i] if k + " conf" in z else None
                X.setdefault(k, []).append(track(f if c is None else np.where(c < (.731 if "CHIME" in k else .3), -f, f), t, r)[:3])
                if c is not None: B.setdefault(k, []).append([track(np.where(c < h, -f, f), t, r)[2] for h in TH])
        G = np.array([meta[n]["group"] for n in ns]); gs = sorted(set(G)); I = {g: np.flatnonzero(G == g) for g in gs}; bs = [np.concatenate([I[g] for g in rng.choice(gs, len(gs))]) for _ in range(5000)]; print(f"\n{kind}: {len(ns)} recordings, {len(gs)} groups")
        for k, v in X.items():
            v = np.array(v); d = X["ours"] - v; ci = lambda j: np.percentile([d[b, j].mean() for b in bs], [2.5, 97.5]).round(3); m = v.mean(0).round(3); o = f" ({np.mean(B[k], 0).max():.3f})" if k in B else ""
            print(f"  {k:20s} RPA {m[0]} RCA {m[1]} OA {m[2]}{o}   ours - this: RPA {d[:, 0].mean():+.3f} {ci(0)} RCA {d[:, 1].mean():+.3f} {ci(1)} OA {d[:, 2].mean():+.3f} {ci(2)}")


if __name__ == "__main__":
    R = Path(sys.argv[2])
    if sys.argv[1] == "chime":
        Path(sys.argv[3]).mkdir(parents=True, exist_ok=True)
        with Pool(2) as p: p.map(chime, [(f, sys.argv[3], sys.argv[2]) for f in sys.argv[4:]], 1)
    elif sys.argv[1] == "run": run(R, sys.argv[3], sys.argv[4:])
    elif sys.argv[1] == "score": score(R, sys.argv[3])
    else:
        import tempfile
        with tempfile.TemporaryDirectory() as d: run(R, d, [str(R / "crnn/AClassicEducation_NightOwl.wav")]); z = dict(np.load(Path(d) / "AClassicEducation_NightOwl.npz"))
        for k, f, s in (("ds melody2", R / "ds/ref_mel2.txt", np.where(z["ds melody2 conf"] < .3, -1, 1)), ("crnn", R / "crnn/AClassicEducation_NightOwl.csv", 1)):
            a, b = np.loadtxt(f, delimiter=",")[:, 1], z[k] * s; n = min(len(a), len(b)); a, b = a[:n], b[:n]; v = a > 0; c = np.abs(1200 * np.log2(np.abs(a) / np.abs(b)))
            print(f"{k}: frames {n}, same voicing {np.mean((a > 0) == (b > 0)):.3f}, same pitch within 50 cents on the authors' voiced frames {np.mean(c[v] < 50):.3f}, on all {np.mean(c < 50):.3f}")
