"""MuScriptor on many files with one model load: python polyall.py OUTDIR file... (run with muscriptor's own python)"""
import os, sys, json, time
from pathlib import Path
from muscriptor import TranscriptionModel, NoteStartEvent, NoteEndEvent
d = Path(sys.argv[1]); d.mkdir(parents=True, exist_ok=True); m = TranscriptionModel.load_model("medium", device=os.environ.get("DEV")); t = time.time()
for f in map(Path, sys.argv[2:]):
    if (d / f"{f.stem}.json").exists(): continue
    E = []
    for e in m.transcribe(str(f), instruments=os.environ["INS"].split(",") if os.environ.get("INS") else None):
        if isinstance(e, NoteStartEvent): E.append(dict(type="start", pitch=e.pitch, start_time=e.start_time, index=e.index, instrument=e.instrument))
        elif isinstance(e, NoteEndEvent): E.append(dict(type="end", end_time=e.end_time, start_event_index=e.start_event.index))
    json.dump(E, open(d / f"{f.stem}.json", "w")); print(f.stem, len(E), round(time.time() - t), flush=True)
