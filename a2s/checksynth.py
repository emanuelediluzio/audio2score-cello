import sys, json, numpy as np, librosa, soundfile as sf
from pathlib import Path
for f in sorted(Path(sys.argv[1]).glob("*.flac"))[:int(sys.argv[2])]:
    x, sr = sf.read(f); lab = json.load(open(f.with_suffix(".json")))
    C = np.abs(librosa.cqt(x, sr=sr, hop_length=240, fmin=librosa.midi_to_hz(30), n_bins=78, filter_scale=.7)); L = 20*np.log10(C+1e-7)
    d, win, ons = [], 0, []
    for a, b, p in lab:
        i, j = int((a+.06)*100), int(min(b, 29.9)*100)
        if j - i < 8 or not 32 <= p <= 105: continue
        v = L[:, i:j].mean(1); k = p-30; d.append(v[k] - np.median(v)); win += v[k] >= max(v[max(0,k-1)], v[k+1])
        e = L[k, max(0,int(a*100)-15):int(a*100)+25]; ons.append(np.argmax(np.diff(e)) - min(15,int(a*100)))
    print(f.stem, f"dur {len(x)/sr:.0f} finito {np.isfinite(x).all()} note {len(d)} sopra-mediana {np.median(d):.0f}dB picco-locale {win/max(1,len(d)):.2f} attacco-mediano {np.median(ons)*10:.0f}ms midi {min(p for *_,p in lab)}-{max(p for *_,p in lab)}")
