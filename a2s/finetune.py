"""Teach the melody model a new instrument or style from your own recordings, on this Mac.
python -m a2s.finetune NAME DIR [--test DIR] [--steps 600]

DIR holds recordings (wav, mp3, flac) and, with the same name, their melody: a MIDI file, or a JSON list of [start, end, midi] in seconds.
The encoder stays as it is and only the melody head is trained (2 M parameters), starting from the one used by the app and held close to it. Each recording is heard in seven transpositions.
Without --test, one recording in five is kept aside and used only to compare the model before and after.
-> models/NAME.safetensors, to be used with: python -m a2s.score song.mp3 --tuned models/NAME.safetensors"""
import argparse, json, time
from pathlib import Path
import numpy as np, torch
from a2s.feats import ROOT, SR
from a2s.ensemble import SH
AUDIO = (".wav", ".mp3", ".flac")


def labels(f):
    """notes of the melody, in seconds"""
    j, m = f.with_suffix(".json"), next((f.with_suffix(x) for x in (".mid", ".midi") if f.with_suffix(x).exists()), None)
    if j.exists(): N = [tuple(x[:3]) for x in json.load(open(j))]
    elif m:
        import mido
        N, on, t = [], {}, 0.0
        for e in mido.MidiFile(m):  # the times come out in seconds, tempo changes included
            t += e.time
            if e.type in ("note_on", "note_off") and e.channel != 9:
                if (e.channel, e.note) in on: N.append((on.pop((e.channel, e.note)), t, e.note))
                if e.type == "note_on" and e.velocity: on[e.channel, e.note] = t
    else: return None
    return topline(N)


def topline(N):
    """[(start, end, midi)] -> one line: where notes overlap the highest one is kept"""
    out = []
    for a, b, p in sorted(N, key=lambda n: (n[0], -n[2])):
        if out and a < out[-1][1]:
            if p <= out[-1][2]: a = out[-1][1]  # hidden under a higher note
            else: out[-1] = (out[-1][0], a, out[-1][2])
        if b - a > .03: out.append((a, b, int(round(p))))
    return [n for n in out if n[1] - n[0] > .03]


def read(d, ex, shifts):
    """-> [(name, {shift: features}, notes)], features kept next to the recordings"""
    from a2s.feats import load_waveform; from a2s.listen import tune
    out = []; c = Path(d) / ".features"; c.mkdir(exist_ok=True)
    for f in sorted(p for p in Path(d).iterdir() if p.suffix.lower() in AUDIO):
        n = labels(f)
        if not n: print("no melody file for", f.name); continue
        w = None; X = {}
        for s in shifts:
            z = c / f"{f.stem}__{s}.npy"
            if not z.exists(): w = load_waveform(f, SR) if w is None else w; np.save(z, ex(tune(torch.as_tensor(w).squeeze(), s)))
            X[s] = np.load(z)
        out.append((f.stem, X, n))
    return out


def measure(heads, items):
    """share of frames with the right pitch; the same in any octave; notes found, onset within 50 ms (F1)"""
    import mir_eval; from a2s.model import probs, DEC, score; from a2s.ensemble import back, combine; from sheetsage2_refined.melody import line_notes
    R = []
    for _, X, N in items:
        n = len(X[0]); off = probs(heads[0], X[0])["melody_offset"]; p, on = combine([combine([back(probs(h, X[s]), s, n) for s in X]) for h in heads]); L = line_notes(dict(melody_pitch=p.astype(np.float32), melody_on=on.astype(np.float32), melody_offset=off, melody_vocal=on * 0), **DEC)
        t = np.arange(int(n * 4)) / 100; r = np.zeros(len(t)); hz = lambda m: 440 * 2 ** ((m - 69) / 12)
        for a, b, q in N: r[(t >= a) & (t < b)] = hz(q)
        s = score(L, t, r); iv = lambda a: np.stack([a, a + .1], 1); f = mir_eval.transcription.precision_recall_f1_overlap(iv(np.array([a for a, *_ in N])), np.array([hz(q) for *_, q in N]), iv(np.maximum(0, [x["start"] for x in L])), np.array([hz(x["pitch"]) for x in L]), offset_ratio=None)[2] if L else 0.0
        R.append((s["RPA"], s["RCA"], f))
    return np.mean(R, 0)


def fit(items, base, steps=600, lr=3e-4, anchor=1e-3, bs=16, seed=0, log=True):
    """a copy of the head `base`, trained on items"""
    from copy import deepcopy; from a2s.train import grid, batch, loss_fn; from a2s.model import forward
    torch.manual_seed(seed); rng = np.random.default_rng(seed); head = deepcopy(base); par = [p for m in (head.inp, head.convs, head.rnn, head.line) for p in m.parameters()]; p0 = [p.detach().clone() for p in par]
    for p in par: p.requires_grad_(True)
    S = [(X[s], *grid([(a / 2 ** (s / 12), b / 2 ** (s / 12), q + s) for a, b, q in N], len(X[s])), 1.0) for _, X, N in items for s in X]; w = np.array([len(x[0]) for x in S], float); w /= w.sum()
    opt = torch.optim.AdamW(par, lr=lr, weight_decay=0); sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, steps, pct_start=.1); t0 = time.time(); head.train()
    for st in range(1, steps + 1):
        x, *y = batch([S[i] for i in rng.choice(len(S), bs, p=w)], rng); x = x * (torch.rand(len(x), 1, 1024) > .1) / .9; L, _ = loss_fn(forward(head, x), *y); (L + anchor * sum(((p - q) ** 2).sum() for p, q in zip(par, p0))).backward(); torch.nn.utils.clip_grad_norm_(par, 1.0); opt.step(); opt.zero_grad(); sch.step()
        if log and st % 100 == 0: print(f"step {st} of {steps}, loss {L.item():.3f}, {time.time() - t0:.0f} s", flush=True)
    return head.eval()


def main():
    from a2s.feats import Extractor; from a2s.listen import adapt; from safetensors.torch import save_file
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); a.add_argument("name"); a.add_argument("dir"); a.add_argument("--test"); a.add_argument("--steps", type=int, default=600); a = a.parse_args(); torch.set_num_threads(4)
    print("Listening to the recordings. This is the slow part, and it is done only once.", flush=True); ex = Extractor(); base = adapt(ex); X = read(a.dir, ex, SH); te = read(a.test, ex, SH) if a.test else X[::5]; tr = X if a.test else [x for i, x in enumerate(X) if i % 5]
    if not tr or not te: raise SystemExit("At least two recordings with their melody are needed.")
    print(f"training on {len(tr)} recordings ({sum(len(x[1][0]) for x in tr) / 1500:.1f} minutes), testing on {len(te)}", flush=True); head = fit(tr, base, a.steps); f = lambda r: f"right pitch {r[0]:.1%}, in any octave {r[1]:.1%}, notes found (F1) {r[2]:.1%}"
    print("before:", f(measure([base], te))); print("after: ", f(measure([base, head], te)), "  (the new head averaged with the one before, as the app uses it)")
    dst = ROOT / f"models/{a.name}.safetensors"; save_file({k: v.contiguous() for k, v in head.state_dict().items()}, dst); print("saved", dst)


if __name__ == "__main__": main()
