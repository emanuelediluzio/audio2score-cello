"""The melody head starting from the mixed features, plus decoding and metrics."""
import numpy as np, torch, torch.nn.functional as F, mir_eval
from sheetsage2_refined.heads import load_head, LINE
from sheetsage2_refined.melody import line_notes

DEC = dict(onset_weight=2.0, start_penalty=0.5)


def forward(head, x):  # x [B,T,1024] float32
    x = F.gelu(head.inp(x))
    for c in head.convs: x = x + F.gelu(c(x.transpose(1, 2)).transpose(1, 2))
    l = head.line(head.rnn(x)[0])
    out = dict(zip(LINE, l[..., :-3].split(list(LINE.values()), -1)))
    return out | {"melody_on": l[..., -3], "melody_offset": l[..., -2], "melody_vocal": l[..., -1]}


@torch.no_grad()
def probs(head, feat):
    o = {k: v[0] for k, v in forward(head, torch.from_numpy(feat).float()[None]).items()}
    p = {k: torch.softmax(o[k], -1).numpy() for k in LINE}
    return p | {k: torch.sigmoid(o[k]).numpy() for k in ("melody_on", "melody_vocal")} | {"melody_offset": o["melody_offset"].numpy()}


def notes(head, feat, **kw): return line_notes(probs(head, feat), **(DEC | kw))


def note_f0(ns, t):
    f = np.zeros(len(t))
    for n in ns: f[(t >= n["start"]) & (t < n["end"])] = 440 * 2 ** ((n["pitch"] - 69) / 12)
    return f


def score(ns, ref_t, ref_f):
    s = mir_eval.melody.evaluate(ref_t, ref_f, ref_t, note_f0(ns, ref_t))
    return {"RPA": s["Raw Pitch Accuracy"], "RCA": s["Raw Chroma Accuracy"], "OA": s["Overall Accuracy"], "VR": s["Voicing Recall"], "VFA": s["Voicing False Alarm"]}
