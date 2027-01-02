"""Pitch of isolated voices with RMVPE (Wei et al., Interspeech 2023; weights rmvpe.onnx, MIT), to label songs whose vocal track is available apart.

  python -m a2s.voice_pitch check RMVPE MDB        against the exact pitch of resynthesised melody tracks (MDB-melody-synth)
  python -m a2s.voice_pitch build RMVPE MUSDB MDB_JSON OUT   songs of MUSDB18-HQ -> pieces as in a2s.new_data, source "stem"
"""
import json, random, sys
from pathlib import Path
import numpy as np


class Rmvpe:
    def __init__(s, path):
        import librosa, onnxruntime as ort
        o = ort.SessionOptions(); o.intra_op_num_threads = 4; s.net = ort.InferenceSession(str(path), o, providers=["CPUExecutionProvider"]); s.mel = librosa.filters.mel(sr=16000, n_fft=1024, n_mels=128, fmin=30, fmax=8000, htk=True)

    def __call__(s, y, size=3200):
        """16 kHz mono -> Hz at 100 Hz, and confidence"""
        import librosa
        S = np.abs(librosa.stft(y, n_fft=1024, hop_length=160, win_length=1024, pad_mode="reflect")); M = np.log(np.maximum(s.mel @ S, 1e-5)).astype(np.float32); n = M.shape[1]; H = []
        for a in range(0, n, size):
            i, j = max(0, a - 64), min(n, a + size + 64); m = M[:, i:j]; p = -m.shape[1] % 32; h = s.net.run(None, {s.net.get_inputs()[0].name: np.pad(m, ((0, 0), (0, p)), mode="constant", constant_values=np.log(1e-5))[None]})[0][0]; H.append(h[a - i: a - i + min(size, n - a)])
        h = np.concatenate(H); c = h.argmax(1); k = (c[:, None] + np.arange(-4, 5)).clip(0, 359); w = np.take_along_axis(h, k, 1); cents = (w * (20 * k + 1997.3794084376191)).sum(1) / np.maximum(w.sum(1), 1e-9); return 10 * 2 ** (cents / 1200), h.max(1)


def load(f, sr):
    import librosa
    return librosa.load(f, sr=sr, mono=True)[0]


def check(path, D):
    R = Rmvpe(path); out = []
    for f in sorted((D / "audio_melody").glob("[!.]*.wav"))[::4]:
        a = np.loadtxt(next((D / "annotation_melody").glob(f.name.split("_STEM")[0].split("_MIX")[0] + "*.csv")), delimiter=","); h, c = R(load(f, 16000)); t = np.arange(len(h)) / 100; r = a[np.searchsorted(a[:, 0], t).clip(0, len(a) - 1), 1]; v = r > 0; e = abs(1200 * np.log2(h[v] / r[v])); out.append([(e < 50).mean(), (e < 25).mean(), ((c > .3) == v).mean()]); print(f.name[:40], np.round(out[-1], 3), flush=True)
    print("within 50 cents, within 25 cents, voicing:", np.mean(out, 0).round(3))


def build(path, U, J, O):
    import soundfile as sf
    from a2s.new_data import cut, far, hold
    R = Rmvpe(path); K = []; (O / "fine").mkdir(exist_ok=True); fold = {n[4:].split("_")[0].lower(): m["fold"] for n, m in json.load(open(J)).items()}; key = lambda s: "".join(c for c in s.split(" - ")[0].lower() if c.isalnum()); W = sorted(U.rglob("vocals.wav")); names = sorted({key(w.parent.name) for w in W}); random.Random(0).shuffle(names); P = {}
    for w in W:
        y = load(w, 16000); h, c = R(y); e = np.sqrt(np.convolve(y ** 2, np.ones(640) / 640, "same"))[::160][:len(h)]; e = np.pad(e, (0, len(h) - len(e))); loud = e > max(np.percentile(e, 95) * .03, 1e-4); v = (c > .3) & loud
        v = np.convolve(v, np.ones(7), "same") > 3.5; f = np.where(v, h, 0); l = far(hold(f)); l = np.where((l == 0) & (c > .1) & loud, -1, l); a = key(w.parent.name); n = "st_" + "".join(x if x.isalnum() else "" for x in w.parent.name); m = dict(fold=fold.get(a, names.index(a) % 4), group=a)
        if (l > 0).mean() < .05: continue
        K += cut("stem", w.with_name("mixture.wav"), l, O, n, **m); P[n] = f; print(n, f"{(l > 0).mean():.2f} {(l < 0).mean():.2f}", flush=True)
    np.savez_compressed(O / "stem.npz", **{n: y for n, y, _ in K}); json.dump({n: m for n, _, m in K}, open(O / "stem.json", "w")); np.savez_compressed(O / "stem_f0.npz", **P); print("stem", len(K), "pieces")


if __name__ == "__main__": a = sys.argv; check(a[2], Path(a[3])) if a[1] == "check" else build(a[2], Path(a[3]), a[4], Path(a[5]))
