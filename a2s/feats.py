"""Features of the frozen encoder (SheetSage2), already mixed with the melody head's layer weights: [frames, 1024] fp16, 25 Hz.
With mix and norm fixed these are the exact input of head.inp, so the head trains without running the encoder again."""
import json, sys, time
from pathlib import Path
import numpy as np, torch
from sheetsage2_refined.beats import load_encoder
from sheetsage2_refined.heads import load_head
from sheetsage2_refined.transcribe import load_waveform

ROOT = Path(__file__).resolve().parent.parent
ENC, HEAD = ROOT / "models/ss2r/encoder.safetensors", ROOT / "models/ss2r/melody-m4.safetensors"
SR, WIN = 24000, 30  # 30 s windows: ORCHSET excerpts last 10-32 s, and memory stays low


class Extractor:
    def __init__(self, device="mps", half=True):
        self.device = torch.device(device)
        enc = load_encoder(ENC, "cpu")
        self.dtype = torch.float16 if half else torch.float32
        self.enc = enc.to(self.dtype).to(self.device)
        head = load_head(HEAD, "cpu")
        self.w = torch.softmax(head.mix, -1).to(self.device)
        self.norm = head.norm.to(self.device)

    @torch.no_grad()
    def __call__(self, wave):  # wave: [samples] 24 kHz mono
        out = []
        for s in range(0, len(wave), WIN * SR):
            p = wave[s : s + WIN * SR]; keep = max(1, round(len(p) / 960))
            if len(p) < SR: p = torch.nn.functional.pad(p, (0, SR - len(p)))
            st = self.enc(p[None].to(self.device))
            m = sum(w * x.float() for w, x in zip(self.w, st))
            out.append(self.norm(m)[0, :keep].half().cpu())
        return torch.cat(out).numpy()


if __name__ == "__main__":
    dst = Path(sys.argv[1]); dst.mkdir(parents=True, exist_ok=True)
    ex = Extractor()
    for a in map(Path, sys.argv[2:]):
        f = dst / f"{a.stem}.npy"
        if f.exists(): continue
        t = time.time(); w = load_waveform(a, SR); np.save(f, ex(w))
        print(f"{a.stem} {len(w)/SR:.1f}s in {time.time()-t:.1f}s", flush=True)
