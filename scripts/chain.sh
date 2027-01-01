P=.venv/bin/python
while pgrep -f "[a]2s.augorch" >/dev/null; do sleep 3; done
$P -m a2s.feats data/feats/synth_val data/synth_val/*.flac > out/f_val.log 2>&1
$P - <<"Q" > out/f_syn.log 2>&1
import time, json, numpy as np
from pathlib import Path
from a2s.feats import *
D=ROOT/"data/feats/synth"; D.mkdir(parents=True,exist_ok=True); ex=Extractor(); idle=0
while idle<20:
    todo=[p for p in sorted((ROOT/"data/synth").glob("*.json")) if not (D/f"{p.stem}.npy").exists()]
    if not todo: idle+=1; time.sleep(3); continue
    idle=0
    for p in todo: np.save(D/f"{p.stem}.npy", ex(load_waveform(p.with_suffix(".flac"),SR)))
print("fatto",len(list(D.glob("*.npy"))))
Q
echo ok > out/chain.done
