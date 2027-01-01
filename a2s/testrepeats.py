"""Melody note onsets on the rendered quartets, before and after splitting repeated notes (onset within 0.1 s, right pitch)"""
import json
from pathlib import Path
import numpy as np, mir_eval
from a2s.feats import Extractor, load_waveform, SR
from a2s.fuse import fuse
from a2s.model import probs, DEC
from sheetsage2_refined.melody import line_notes
from a2s.voices import poly
from a2s.ghost import clean_poly
from a2s.notate import clean
from a2s.complete import octaves, repeats
from a2s.testvoices import SET
from sheetsage2_refined.heads import load_head
D = Path("data/e2e"); ex = Extractor(); h = load_head(Path("models/B_all.safetensors"))


def prf(q, e):
    f = lambda ns: (np.array([[n["start"], max(n["end"], n["start"] + .02)] for n in ns]), np.array([440 * 2 ** ((n["pitch"] - 69) / 12) for n in ns])); return mir_eval.transcription.precision_recall_f1_overlap(*f(q), *f(e), onset_tolerance=.1, offset_ratio=None)[:3]


TH = (None, 0, .02, .05, .1, .2, .3)
for s in ("dev", "test"):
    R = []
    for name in SET[s]:
        t = name.replace("/", "_"); w = D / f"{t}.wav"; P = clean_poly(poly(D / f"poly_arc/{t}.json"), str(w)); q = [n for n in json.load(open(D / f"{t}.json"))[0] if n["end"] > n["start"]]; pr = probs(h, ex(load_waveform(w, SR))); a = octaves(clean(line_notes(fuse(pr, P, 1, 0), **DEC)), P)
        R.append([prf(q, a if th is None else repeats(a, P, pr["melody_on"], th)) for th in TH])
    for th, x in zip(TH, np.mean(R, 0)): print(s, th, "P R F1", x.round(3))
