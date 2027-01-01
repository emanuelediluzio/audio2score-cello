"""Local web app: python -m a2s.app [--port 7860] [--no-browser]. Everything stays on this computer."""
import argparse, json, mimetypes, os, queue, re, shutil, subprocess, threading, time, traceback, uuid, webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse, parse_qs
import numpy as np
from a2s.instruments import ALL as INSTRUMENTS

ROOT = Path(__file__).resolve().parent.parent
WEB, JOBS, DEMO = ROOT / "a2s/web", ROOT / "out/app", ROOT / "examples/ode_to_joy.mp3"
MAX = 200 * 2 ** 20; AUDIO = {".mp3", ".wav", ".flac", ".ogg", ".m4a", ".aac", ".aif", ".aiff"}; Q = queue.Queue(); LOCK = threading.Lock()
CSP = "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; font-src 'self' data:; img-src 'self' data:; media-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'"


def load(i): return json.load(open(JOBS / i / "job.json"))


def save(i, **kw):
    with LOCK:
        p = JOBS / i / "job.json"; j = (json.load(open(p)) if p.exists() else {}) | kw; t = p.with_suffix(".tmp"); t.write_text(json.dumps(j, ensure_ascii=False)); t.replace(p); return j


def mscore():
    return shutil.which("mscore") or next((p for p in ("/opt/homebrew/bin/mscore", "/Applications/MuseScore 4.app/Contents/MacOS/mscore") if Path(p).exists()), None)


def engrave(xml, beats, stem):
    """MusicXML -> SVG pages, MIDI and the moment in the recording at which each note sounds"""
    import verovio, base64
    v = verovio.toolkit(); v.setOptions(dict(pageWidth=2100, pageHeight=2970, scale=42, adjustPageHeight=True, svgViewBox=True, footer="none", header="auto", breaks="auto", pageMarginTop=80, pageMarginBottom=60, spacingSystem=10)); v.loadData(xml.read_text())
    n = v.getPageCount(); d = xml.parent
    for k in range(1, n + 1): (d / f"{stem}-{k}.svg").write_text(v.renderToSVG(k))
    (d / f"{stem}.mid").write_bytes(base64.b64decode(v.renderToMIDI())); sec = lambda q: round(float(np.interp(q * 2, np.arange(len(beats)), beats)), 3)
    return n, [dict(t=sec(e["qstamp"]), on=e.get("on", []), off=e.get("off", [])) for e in v.renderToTimemap(dict(includeMeasures=False, includeRests=False)) if e.get("on") or e.get("off")]


def work(i):
    from a2s.score import transcribe, NoMelody, ALL
    j = load(i); inst = j.get("instrument", "cello"); d = JOBS / i; src = d / j["file"]; t0 = time.time(); save(i, state="running", step=0, started=t0)
    try:
        if src.suffix in {".m4a", ".aac", ".aif", ".aiff"}:
            if not shutil.which("afconvert"): raise RuntimeError("This format needs macOS to convert it. Save the recording as MP3 or WAV and try again.")
            w = d / "song.wav"; r = subprocess.run(["afconvert", "-f", "WAVE", "-d", "LEI16", str(src), str(w)], capture_output=True)
            if r.returncode: raise RuntimeError("This file could not be read as audio. Save it as MP3 or WAV and try again.")
            src = w
        r = transcribe(src, d, j["title"], j["composer"], j["ensemble"], j["meter"], **({"instruments": j["instruments"]} if j["instruments"] else {}), inst=inst, step=lambda s: save(i, step=s))
        views = []
        for key, label in ([("quartet", "Full score")] if j["ensemble"] else []) + [("cello", "Cello part") if j["ensemble"] else (inst, ALL[inst].name)]:
            xml = d / f"{src.stem}_{key}.musicxml"; n, ev = engrave(xml, r["beats"], f"{src.stem}_{key}"); files = {"MusicXML": xml.name, "MIDI": f"{src.stem}_{key}.mid"}
            if mscore():
                pdf = xml.with_suffix(".pdf"); subprocess.run([mscore(), "-o", str(pdf), str(xml)], capture_output=True, timeout=120)
                if pdf.exists(): files = {"PDF": pdf.name} | files
            views.append(dict(key=key, label=label, pages=[f"{src.stem}_{key}-{k}.svg" for k in range(1, n + 1)], audio=f"{src.stem}_{key}.wav", files=files, events=ev))
        json.dump(dict(views=views, instrument=r["instrument"], **{k: [[round(n["start"], 3), round(n["end"], 3), n["pitch"]] for n in r[k]] for k in ("line", "left")}, info=r["info"]), open(d / "result.json", "w")); save(i, state="done", took=round(time.time() - t0))
    except (NoMelody, RuntimeError) as e: save(i, state="failed", error=str(e))
    except Exception as e: traceback.print_exc(); save(i, state="failed", error="This recording could not be turned into a score. The details are in the terminal window.")


def worker():
    while True:
        i = Q.get()
        if (JOBS / i / "job.json").exists(): work(i)


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def log_message(self, *a): pass

    def send(self, code, body=b"", ctype="application/json", extra=None):
        if not isinstance(body, bytes): body = json.dumps(body, ensure_ascii=False).encode()
        self.send_response(code)
        for k, v in {"Content-Type": ctype, "Content-Length": len(body), "Cache-Control": "no-store", "X-Content-Type-Options": "nosniff", "Content-Security-Policy": CSP, "Referrer-Policy": "no-referrer", **(extra or {})}.items(): self.send_header(k, str(v))
        self.end_headers()
        if self.command != "HEAD": self.wfile.write(body)

    def ok(self, write=False):
        """only pages served from this computer may talk to the app"""
        if (self.headers.get("Host") or "").rsplit(":", 1)[0] not in {"localhost", "127.0.0.1", "[::1]"}: self.close_connection = True; self.send(403, dict(error="Open the app at http://localhost")); return False
        if write and self.headers.get("X-Audio2Score") != "1": self.close_connection = True; self.send(403, dict(error="Request refused")); return False
        return True

    def file(self, p, download=None):
        if not p.is_file(): return self.send(404, dict(error="Not found"))
        ct = {".svg": "image/svg+xml", ".musicxml": "application/vnd.recordare.musicxml+xml", ".mid": "audio/midi", ".js": "text/javascript"}.get(p.suffix) or mimetypes.guess_type(p.name)[0] or "application/octet-stream"; n = p.stat().st_size; ex = {"Accept-Ranges": "bytes"}
        if download: ex["Content-Disposition"] = f'attachment; filename="{download}"'
        m = re.fullmatch(r"bytes=(\d+)-(\d*)", self.headers.get("Range") or "")
        if not m: return self.send(200, p.read_bytes(), ct, ex)
        a = int(m[1]); b = min(int(m[2] or n - 1), n - 1)
        if a > b: return self.send(416, b"", ct, {"Content-Range": f"bytes */{n}"})
        with open(p, "rb") as f: f.seek(a); self.send(206, f.read(b - a + 1), ct, ex | {"Content-Range": f"bytes {a}-{b}/{n}"})

    def do_GET(self):
        if not self.ok(): return
        u = urlparse(self.path); p = u.path
        if p in ("/", "/app.js", "/app.css"): return self.file(WEB / {"/": "index.html"}.get(p, p[1:]))
        if p == "/api/jobs": return self.send(200, sorted([json.load(open(f)) for f in JOBS.glob("*/job.json")], key=lambda j: -j["created"])[:50])
        m = re.fullmatch(r"/api/jobs/([0-9a-f]{12})(?:/(result|files/([\w-]+\.(?:svg|wav|pdf|mid|musicxml))))?", p)
        if not m or not (JOBS / m[1]).is_dir(): return self.send(404, dict(error="Not found"))
        if not m[2]: return self.send(200, load(m[1]))
        if m[2] == "result": return self.file(JOBS / m[1] / "result.json")
        name = None
        if "download" in parse_qs(u.query): name = (re.sub(r"[^A-Za-z0-9 _-]", "", load(m[1])["title"]).strip() or "score") + " - " + Path(m[3]).stem.rsplit("_", 1)[-1] + Path(m[3]).suffix
        self.file(JOBS / m[1] / m[3], name)
    do_HEAD = do_GET

    def do_POST(self):
        if not self.ok(True): return
        u = urlparse(self.path); q = {k: v[0] for k, v in parse_qs(u.query).items()}; n = int(self.headers.get("Content-Length") or 0); demo = q.get("demo") == "1"; ext = Path(q.get("name", "")).suffix.lower()
        bad = "Not found" if u.path != "/api/jobs" else "This file is over 200 MB. Use a shorter or compressed recording." if n > MAX else None if demo else "That isn't an audio file this app can read. Use MP3, WAV, FLAC, OGG, M4A or AIFF." if ext not in AUDIO else "This file is empty." if not n else None
        if bad: self.close_connection = True; return self.send(400, dict(error=bad))
        i = uuid.uuid4().hex[:12]; d = JOBS / i; d.mkdir(parents=True)
        if demo: shutil.copy(DEMO, d / "song.mp3"); ext = ".mp3"
        else:
            with open(d / f"song{ext}", "wb") as f:
                while n: b = self.rfile.read(min(n, 1 << 20)); f.write(b); n = n - len(b) if b else 0
        play = q.get("play", "cello"); play = play if play in INSTRUMENTS or play == "quartet" else "cello"; meter = int(q["meter"]) if q.get("meter") in {"3", "4", "5", "6"} else None; ins = q.get("instruments", ""); ins = ins if re.fullmatch(r"[a-z_,]{0,400}", ins) else ""
        j = save(i, id=i, file=f"song{ext}", created=time.time(), state="waiting", step=0, title="Ode to Joy" if demo else (q.get("title") or Path(q["name"]).stem)[:120], composer="Ludwig van Beethoven" if demo else q.get("composer", "")[:120], ensemble=play == "quartet", instrument="cello" if play == "quartet" else play, meter=meter, instruments="violin,viola,cello" if demo else ins); Q.put(i); self.send(201, j)

    def do_DELETE(self):
        if not self.ok(True): return
        m = re.fullmatch(r"/api/jobs/([0-9a-f]{12})", self.path)
        if not m or not (JOBS / m[1]).is_dir(): return self.send(404, dict(error="Not found"))
        if load(m[1])["state"] == "running": return self.send(409, dict(error="Wait until this score is finished, then delete it."))
        shutil.rmtree(JOBS / m[1]); self.send(200, {})


def main():
    a = argparse.ArgumentParser(description=__doc__); a.add_argument("--port", type=int, default=7860); a.add_argument("--no-browser", action="store_true"); a = a.parse_args(); os.chdir(ROOT); JOBS.mkdir(parents=True, exist_ok=True)
    for f in JOBS.glob("*/job.json"):  # interrupted by a restart
        j = json.load(open(f))
        if j["state"] == "waiting": Q.put(j["id"])
        elif j["state"] == "running": save(j["id"], state="failed", error="The app was closed before this score was finished. Start it again from the recording.")
    s = ThreadingHTTPServer(("127.0.0.1", a.port), H); threading.Thread(target=worker, daemon=True).start(); url = f"http://localhost:{a.port}"; print(f"Audio2Score is running at {url}\nPress Ctrl+C to stop.", flush=True)
    if not a.no_browser: threading.Timer(.5, webbrowser.open, [url]).start()
    try: s.serve_forever()
    except KeyboardInterrupt: pass


if __name__ == "__main__": main()
