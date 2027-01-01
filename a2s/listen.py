"""The melody model as used by the app: the encoder adapted to orchestra and single instruments, with its own head (models/lora.safetensors). It hears the recording in seven transpositions and the posteriors are averaged.
Other heads on the original encoder can join the average: that is how the experiments compare the models."""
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


def adapt(ex, lora=LORA):
    """turns the extractor into the adapted encoder; returns the adapted head"""
    from safetensors.torch import load_file; from sheetsage2_refined.heads import load_head
    S = load_file(str(lora)); h = load_head(HEAD); h.load_state_dict({k[5:]: v for k, v in S.items() if k.startswith("head.")}); add_lora(ex.enc, S); ex.w = torch.softmax(h.mix, -1).to(ex.device); ex.norm = h.norm.to(ex.device); return h


def listen(wave, heads=(), shifts=SH, lora=True, tuned=None):
    """24 kHz mono -> posterior dictionary for line_notes. heads: more heads, on the original encoder; lora: another file, or False for none; tuned: a head made by a2s.finetune, averaged with the adapted one"""
    from sheetsage2_refined.heads import load_head
    w = torch.as_tensor(np.asarray(wave, np.float32)).squeeze(); ex = Extractor(); L = []; ref = {}

    def hear(H):
        l = [[] for _ in H]
        for sh in sorted(shifts, key=abs):  # the untransposed one comes first: it sets length and timing
            f = ex(tune(w, sh))
            for x, h in zip(l, H): p = probs(h, f); ref.setdefault("off", p["melody_offset"]); ref.setdefault("n", len(f)); x.append(back(p, sh, ref["n"]))
        L.extend(l)
    with torch.no_grad():
        if heads: hear([load_head(Path(h)) for h in heads])
        if lora: h = adapt(ex, LORA if lora is True else lora); hear([h] + ([load_head(Path(tuned))] if tuned else []))
    p, on = combine([combine(l) for l in L]); return dict(melody_pitch=p.astype(np.float32), melody_on=on.astype(np.float32), melody_offset=ref["off"], melody_vocal=on * 0)
