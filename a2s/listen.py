"""The melody model as used by the app: the recording is heard in several transpositions by several heads, and the posteriors are averaged.
Members: the released head and the one adapted on ORCHSET, on the frozen encoder; and, if models/lora.safetensors is there, the adapted encoder with its own head."""
from pathlib import Path
import numpy as np, torch
from a2s.feats import ROOT, HEAD, SR, Extractor
from a2s.ensemble import SH, back, combine
from a2s.model import probs
LORA = ROOT / "models/lora.safetensors"


def add_lora(enc, S):
    """adds the low-rank corrections to the weights themselves, so the adapted encoder is as fast as the original"""
    for i, l in enumerate(enc.layers):
        for m, ks in (("attn", ("q", "k", "v", "out")), ("ffn1", ("fc1", "fc2")), ("ffn2", ("fc1", "fc2"))):
            for k in ks: w = getattr(getattr(l, m), k).weight; a, b = (S[f"enc.layers.{i}.{m}.{k}.{x}"].float() for x in "ab"); w.data = (w.data.float().cpu() + b @ a).to(w.dtype).to(w.device)


def tune(x, sh):
    import torchaudio
    return x if sh == 0 else torchaudio.functional.resample(x, round(SR * 2 ** (sh / 12) / 10) * 10, SR)


def listen(wave, heads=None, shifts=SH, lora=True):
    """24 kHz mono -> posterior dictionary for line_notes"""
    from safetensors.torch import load_file; from sheetsage2_refined.heads import load_head
    w = torch.as_tensor(np.asarray(wave, np.float32)).squeeze(); ex = Extractor(); H = [load_head(Path(h)) for h in (heads or (HEAD, ROOT / "models/B_all.safetensors"))]; L = [[] for _ in H]; off = None; n = None
    with torch.no_grad():
        for sh in sorted(shifts, key=abs):
            f = ex(tune(w, sh))
            for l, h in zip(L, H):
                p = probs(h, f)
                if off is None: off, n = p["melody_offset"], len(f)
                l.append(back(p, sh, n))
        if lora and LORA.exists():
            S = load_file(str(LORA)); h = load_head(HEAD); h.load_state_dict({k[5:]: v for k, v in S.items() if k.startswith("head.")}); add_lora(ex.enc, S); ex.w = torch.softmax(h.mix, -1).to(ex.device); ex.norm = h.norm.to(ex.device); l = []
            for sh in sorted(shifts, key=abs): l.append(back(probs(h, ex(tune(w, sh))), sh, n))
            L.append(l)
    p, on = combine([combine(l) for l in L]); return dict(melody_pitch=p.astype(np.float32), melody_on=on.astype(np.float32), melody_offset=off, melody_vocal=on * 0)
