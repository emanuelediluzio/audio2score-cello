"use strict";
const $ = s => document.querySelector(s), body = document.body, audio = $("#audio"), still = matchMedia("(prefers-reduced-motion: reduce)");
const STEPS = ["Listening for the melody", "Picking out every note", "Working out the rhythm", "Engraving the score"];
const NAMES = ["C", "C♯", "D", "E♭", "E", "F", "F♯", "G", "A♭", "A", "B♭", "B"];
const KIND = { cello: { open: [57, 50, 43, 36], label: "ADGC", width: [1.4, 2, 2.9, 4] }, violin: { open: [76, 69, 62, 55], label: "EADG", width: [1, 1.4, 2, 2.7] }, guitar: { open: [64, 59, 55, 50, 45, 40], label: "EBGDAE", width: [1, 1.3, 1.7, 2.2, 2.7, 3.3], frets: 19 }, flute: { staff: 1, width: [1.5, 1.5, 1.5, 1.5, 1.5] }, piano: { keys: [36, 96] } };
const LABEL = { cello: "Solo cello", violin: "Solo violin", flute: "Solo flute", guitar: "Solo guitar", piano: "Piano", quartet: "String quartet" };
const plays = j => j.ensemble ? "quartet" : j.instrument || "cello";
let kind = KIND.cello;
const api = async (path, opt = {}) => { const r = await fetch("/api/" + path, { ...opt, headers: { "X-Audio2Score": "1" } }); const j = await r.json().catch(() => ({})); if (!r.ok) throw Error(j.error || "The app did not answer. Check that its terminal window is still open."); return j; };
const clock = s => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;
const el = (tag, props = {}, ...kids) => { const e = Object.assign(document.createElement(tag), props); e.append(...kids); return e; };
let file = null, job = null, data = null, view = null, poll = 0, pick = 0;

/* the strings: they wait, show progress, then show where each note is stopped. The flute has a stave instead and the piano its keys */
const cv = $("#strings"), cx = cv.getContext("2d"), amp = [0, 0, 0, 0, 0, 0]; let stop = null, last = 0, H = 0, W = 0;
const busy = () => body.dataset.view === "busy", count = () => busy() || kind.keys ? 4 : kind.width.length;
const row = i => kind.staff && !busy() ? H * (.5 + i * .08) : H * (.16 + i * .681 / (count() - 1));
const DEG = [0, 0, 1, 2, 2, 3, 3, 4, 5, 5, 6, 6], below = p => 45 - Math.floor(p / 12) * 7 - DEG[p % 12]; /* steps below the top line of the stave, F5 */
const where = p => { if (!kind.open) return { s: -1 }; const s = kind.open.findIndex(o => o <= p); return s < 0 ? null : { s, x: 1 - 2 ** ((kind.open[s] - p) / 12), name: NAMES[p % 12] }; };
const face = (w = 500, z = 15) => cx.font = `${w} ${z}px 'Avenir Next',Avenir,sans-serif`, black = p => [1, 3, 6, 8, 10].includes(p % 12);
function keyboard(now) { /* gold: the tune; red: the left hand */
  const [a, b] = kind.keys, whites = []; for (let p = a; p <= b; p++) if (!black(p)) whites.push(p); const w = W / whites.length, top = H * .1, h = H * .8, on = new Map();
  if (now >= 0 && data) for (const [k, c] of [["left", "#c4483a"], ["line", "#f0b13f"]]) for (const n of data[k] || []) if (n[0] <= now && now < n[1]) on.set(n[2], c);
  whites.forEach((p, i) => { cx.fillStyle = on.get(p) || "#f3efe6"; cx.beginPath(); cx.roundRect(i * w + .75, top, w - 1.5, h, [0, 0, 4, 4]); cx.fill(); if (p % 12 === 0 && w > 14) { cx.fillStyle = "#6b5a55"; face(500, 12); cx.textAlign = "center"; cx.fillText("C" + (p / 12 - 1), (i + .5) * w, top + h - 12); } });
  whites.forEach((p, i) => { if (black(p + 1) && p < b) { cx.fillStyle = on.get(p + 1) || "#1d1a1f"; cx.beginPath(); cx.roundRect((i + 1) * w - w * .3, top, w * .6, h * .6, [0, 0, 3, 3]); cx.fill(); } });
}
function stave(now) { /* the tune runs past a fixed point, so the next notes can be read */
  const at = W * .3, sp = H * .04, r = sp * .95; cx.textAlign = "center"; cx.strokeStyle = "rgba(240,177,63,.55)"; cx.lineWidth = 2; cx.beginPath(); cx.moveTo(at, H * .03); cx.lineTo(at, H * .97); cx.stroke();
  for (const n of data ? data.line : []) {
    if (n[1] < now - 3 || n[0] > now + 8) continue; const x = at + (n[0] - now) * W * .09, k = below(n[2]), y = row(0) + k * sp, on = n[0] <= now && now < n[1];
    cx.strokeStyle = "#dfe5e8"; cx.lineWidth = 1.5; for (let l = -2; l >= k; l -= 2) { cx.beginPath(); cx.moveTo(x - r * 1.9, row(0) + l * sp); cx.lineTo(x + r * 1.9, row(0) + l * sp); cx.stroke(); } for (let l = 10; l <= k; l += 2) { cx.beginPath(); cx.moveTo(x - r * 1.9, row(0) + l * sp); cx.lineTo(x + r * 1.9, row(0) + l * sp); cx.stroke(); }
    cx.fillStyle = on ? "#f0b13f" : "#fff"; cx.globalAlpha = n[1] < now ? .45 : 1; cx.beginPath(); cx.ellipse(x, y, r * 1.25, r, -.3, 0, 7); cx.fill(); if (on) { face(600, 15); cx.fillText(NAMES[n[2] % 12], x, y - r - 14 > 6 ? y - r - 14 : y + r + 14); } cx.globalAlpha = 1;
  }
}
function draw(t) {
  const dt = Math.min(.05, (t - last) / 1000 || 0); last = t; const dpr = devicePixelRatio || 1, w = cv.clientWidth, h = cv.clientHeight;
  if (w !== W || h !== H || cv.width !== Math.round(w * dpr)) { W = w; H = h; cv.width = w * dpr; cv.height = h * dpr; $("#steps").querySelectorAll("li").forEach((li, i) => li.style.top = row(i) + "px"); }
  cx.setTransform(dpr, 0, 0, dpr, 0, 0); cx.clearRect(0, 0, W, H); cx.lineCap = "round"; cx.textBaseline = "middle"; const score = body.dataset.view === "score", wait = busy(), neck = score && kind.open, left = neck ? Math.min(64, W * .09) : 0, len = W - left, step = job ? job.step : 0, N = count(), width = wait ? KIND.cello.width : kind.width;
  if (score) follow(); if (kind.keys && !wait) { keyboard(score ? audio.currentTime : -1); return requestAnimationFrame(draw); }
  if (neck) {
    if (kind.frets) { cx.strokeStyle = "rgba(223,229,232,.3)"; cx.lineWidth = 2; for (let f = 1; f <= kind.frets; f++) { const x = left + len * (1 - 2 ** (-f / 12)); cx.beginPath(); cx.moveTo(x, row(0) - 8); cx.lineTo(x, row(N - 1) + 8); cx.stroke(); } }
    cx.fillStyle = "#2a0908"; cx.fillRect(left - 5, 0, 5, H); face();
  }
  for (let i = 0; i < N; i++) {
    const y = row(i), on = neck && stop && stop.s === i; if (wait && i === step && job.state === "running") amp[i] = 1; amp[i] *= on && !audio.paused ? .5 ** (dt * .8) : .5 ** (dt * 3.5);
    const from = on ? left + len * stop.x : left, a = still.matches ? 0 : amp[i] * Math.min(11, H * .05) * 3 / (N - 1), c = wait && i < step || on ? "#f0b13f" : "#dfe5e8";
    cx.strokeStyle = c; cx.lineWidth = width[i]; cx.shadowColor = "rgba(20,0,0,.55)"; cx.shadowOffsetY = 4; cx.shadowBlur = 3; cx.beginPath(); cx.moveTo(left, y); cx.lineTo(from, y);
    for (let x = 0; x <= 90; x++) { const u = x / 90; cx.lineTo(from + (W - from) * u, y + a * Math.sin(Math.PI * u) * Math.sin(t / 1000 * (34 - i * 5)) + a * .3 * Math.sin(3 * Math.PI * u) * Math.cos(t / 1000 * 47)); }
    cx.stroke(); cx.shadowColor = "transparent";
    if (neck) {
      cx.fillStyle = "#f4dfd9"; cx.textAlign = "center"; cx.fillText(kind.label[i], left / 2, y);
      if (on) { const r = Math.min(15, H * (N > 4 ? .09 : .11)), x = Math.max(from, left + r + 4); cx.fillStyle = "#f0b13f"; cx.beginPath(); cx.arc(x, y, r, 0, 7); cx.fill(); cx.fillStyle = "#2b0c08"; face(600, N > 4 ? 12 : 14); cx.fillText(stop.name, x, y + 1); face(); }
    }
  }
  if (score && kind.staff) stave(audio.currentTime); requestAnimationFrame(draw);
}
$("#neck").addEventListener("pointermove", e => { if (body.dataset.view !== "start") return; const y = e.clientY - cv.getBoundingClientRect().top; for (let i = 0; i < count(); i++) if (Math.abs(y - row(i)) < 9) amp[i] = Math.max(amp[i], .8); });
const chosen = () => new FormData($("#setup")).get("play"), tune = k => { kind = KIND[k] || KIND.cello; W = 0; };
$("#mode").addEventListener("change", () => { tune(chosen()); amp.fill(.8); });

/* start */
const fail = m => { const a = $("#alert"); a.hidden = !m; a.textContent = m || ""; };
function show(name) { body.dataset.view = name; if (name !== "score") { audio.pause(); stop = null; } scrollTo(0, 0); }
function choose(f) { if (!f) return; file = f; fail(); $("#dropText").textContent = f.name; $("#dropHint").textContent = "Choose another recording"; $("#write").disabled = false; const t = $("[name=title]"); if (!t.value || t.dataset.auto) { t.value = f.name.replace(/\.[^.]+$/, "").replace(/[_]+/g, " "); t.dataset.auto = 1; } amp.fill(1); }
$("[name=title]").addEventListener("input", e => delete e.target.dataset.auto);
$("#file").addEventListener("change", e => choose(e.target.files[0]));
let depth = 0; addEventListener("dragenter", e => { e.preventDefault(); depth++; body.classList.add("over"); amp.fill(.7); }); addEventListener("dragleave", () => { if (--depth <= 0) body.classList.remove("over"); }); addEventListener("dragover", e => e.preventDefault());
addEventListener("drop", e => { e.preventDefault(); depth = 0; body.classList.remove("over"); if (body.dataset.view === "start") choose(e.dataTransfer.files[0]); });
async function send(params, payload) { fail(); $("#write").disabled = $("#demo").disabled = true; try { const j = await api("jobs?" + new URLSearchParams(params), { method: "POST", body: payload }); location.hash = j.id; } catch (e) { fail(e.message); } finally { $("#write").disabled = !file; $("#demo").disabled = false; } }
$("#setup").addEventListener("submit", e => { e.preventDefault(); if (file) send({ ...Object.fromEntries(new FormData(e.target)), name: file.name }, file); });
$("#demo").addEventListener("click", () => send({ demo: 1, play: chosen() }));
$("#home").onclick = $("#again").onclick = () => { history.pushState(null, "", "/"); route(); };
async function library() {
  const jobs = (await api("jobs").catch(() => [])), say = { waiting: "Waiting", running: "In progress", failed: "Not finished" };
  $("#library").hidden = !jobs.length; $("#list").replaceChildren(...jobs.map(j => {
    const del = el("button", { type: "button", className: "del", textContent: "Delete", ariaLabel: "Delete " + j.title });
    del.onclick = async () => { if (del.textContent === "Delete") { del.textContent = "Delete for good?"; setTimeout(() => del.textContent = "Delete", 4000); return; } try { await api("jobs/" + j.id, { method: "DELETE" }); library(); } catch (e) { fail(e.message); } };
    return el("li", {}, el("button", { type: "button", className: "open", onclick: () => location.hash = j.id }, el("b", { textContent: j.title }), el("span", { textContent: [LABEL[plays(j)], say[j.state] || new Date(j.created * 1000).toLocaleDateString("en-GB", { day: "numeric", month: "long" })].join(", ") })), del);
  }));
}

/* progress */
function progress() {
  $("#headline").textContent = job.state === "waiting" ? "Waiting for the score before this one" : "Writing “" + job.title + "”"; $("#sub").textContent = "A three-minute song takes about four minutes. You can leave this page open and come back.";
  $("#steps").replaceChildren(...STEPS.map((s, i) => el("li", { textContent: s + (i < job.step ? ", done" : ""), className: i < job.step ? "ok" : i === job.step && job.state === "running" ? "on" : "" }))); W = 0;
}
async function route() {
  clearTimeout(poll); const id = (location.hash.match(/^#([0-9a-f]{12})/) || [])[1];
  if (!id) { job = null; tune(chosen()); $("#headline").textContent = "Drop in a song and get the part you play"; $("#sub").textContent = "Cello, violin, flute, guitar or piano, written in the right range and clef."; document.title = "Audio2Score"; show("start"); return library(); }
  try { const was = job && job.id === id ? job.step + job.state : ""; job = await api("jobs/" + id); fail();
    if (job.state === "done") return open(); if (job.state === "failed") { const m = job.error; history.replaceState(null, "", "/"); await route(); return fail(m); }
    if (body.dataset.view !== "busy") show("busy"); if (was !== job.step + job.state) progress(); poll = setTimeout(route, 1000);
  } catch (e) { history.replaceState(null, "", "/"); await route(); fail(e.message); }
}

/* score */
async function open() {
  data = await api(`jobs/${job.id}/result`); data.line = data.line || data.cello; tune(plays(job)); document.title = `${job.title}, ${LABEL[plays(job)].toLowerCase()} score`; $("#headline").textContent = job.title; show("score"); const f = data.info;
  const facts = { Metre: [...new Set(f.meters)].join(", "), Tempo: "about " + f.bpm + " beats a minute", Key: f.key, Bars: f.bars, [job.ensemble || plays(job) === "cello" ? "Cello range" : "Range"]: f.range.join(" to ") };
  $("#facts").replaceChildren(...Object.entries(facts).map(([k, v]) => el("div", {}, el("dt", { textContent: k }), el("dd", { textContent: v }))));
  $("#tabs").replaceChildren(...data.views.map((v, i) => { const b = el("button", { type: "button", textContent: v.label, onclick: () => part(i) }); b.setAttribute("role", "tab"); return b; }));
  await part(0); const t = +(new URLSearchParams(location.hash.split("&").slice(1).join("&")).get("t") || 0); if (t) { const go = () => audio.currentTime = t; audio.readyState ? go() : audio.addEventListener("loadedmetadata", go, { once: true }); }
}
async function part(i) {
  const url = n => `/api/jobs/${job.id}/files/${n}`, at = audio.currentTime || 0, run = !audio.paused, me = ++pick; view = data.views[i];
  [...$("#tabs").children].forEach((b, k) => b.setAttribute("aria-selected", k === i)); $("#files").replaceChildren(...Object.entries(view.files).map(([k, n]) => el("a", { href: url(n) + "?download", textContent: k })));
  audio.src = url(view.audio); audio.addEventListener("loadedmetadata", () => { if (me !== pick) return; if (at) audio.currentTime = at; if (run) audio.play(); $("#seek").max = audio.duration; $("#total").textContent = clock(audio.duration); }, { once: true });
  const svgs = await Promise.all(view.pages.map(p => fetch(url(p)).then(r => r.text()))); if (me !== pick) return;
  $("#pages").replaceChildren(...svgs.map((s, k) => { const d = el("div", { className: "page" }), x = new DOMParser().parseFromString(s, "image/svg+xml").documentElement; x.setAttribute("role", "img"); x.setAttribute("aria-label", `${view.label}, page ${k + 1}`); d.append(document.importNode(x, true)); return d; }));
  view.marks = []; const live = new Map(); view.start = new Map();
  for (const e of view.events) { for (const id of e.off) { const m = live.get(id); if (m) { m[1] = e.t; live.delete(id); } } for (const id of e.on) { const m = [e.t, 1e9, document.getElementById(id), false]; view.marks.push(m); live.set(id, m); view.start.set(id, e.t); } }
}
$("#pages").addEventListener("click", e => { const n = e.target.closest(".note"); if (n && view.start.has(n.id)) audio.currentTime = view.start.get(n.id) + .01; });
let scrolled = 0;
function follow() {
  const t = audio.currentTime; $("#now").textContent = clock(t); if (document.activeElement !== $("#seek") || audio.paused) $("#seek").value = t;
  const c = data && data.line.find(n => n[0] <= t && t < n[1]), w = c && where(c[2]); if (w && (!stop || stop.at !== c[0]) && !audio.paused) amp[w.s] = 1; stop = w ? { ...w, at: c[0] } : null;
  let first = null; for (const m of view && view.marks || []) { const on = m[0] <= t && t < m[1] && t > 0; if (on !== m[3]) { m[3] = on; if (m[2]) m[2].classList.toggle("on", on); if (on && !first) first = m[2]; } }
  if (first && !audio.paused && Date.now() - scrolled > 900) { const r = first.getBoundingClientRect(), top = $("#body").getBoundingClientRect().bottom; if (r.top < top + 20 || r.bottom > innerHeight - 60) { scrolled = Date.now(); scrollTo({ top: scrollY + r.top - top - (innerHeight - top) * .3, behavior: still.matches ? "auto" : "smooth" }); } }
}

/* sound: left channel is the recording, right channel the score; the slider blends them into both ears */
let ctx = null, gl, gr; const blend = () => { if (!ctx) return; const m = +$("#mix").value; gl.gain.value = Math.cos(m * Math.PI / 2); gr.gain.value = Math.sin(m * Math.PI / 2); };
function wire() { if (ctx) return; ctx = new AudioContext(); const s = ctx.createMediaElementSource(audio), sp = ctx.createChannelSplitter(2), mg = ctx.createChannelMerger(2); gl = ctx.createGain(); gr = ctx.createGain(); s.connect(sp); sp.connect(gl, 0); sp.connect(gr, 1); for (const g of [gl, gr]) { g.connect(mg, 0, 0); g.connect(mg, 0, 1); } mg.connect(ctx.destination); blend(); }
const toggle = async () => { wire(); await ctx.resume(); audio.paused ? audio.play() : audio.pause(); };
$("#play").onclick = toggle; $("#mix").oninput = blend; $("#seek").oninput = e => audio.currentTime = +e.target.value; $("#seek").onchange = e => e.target.blur();
for (const e of ["play", "pause"]) audio.addEventListener(e, () => { body.classList.toggle("playing", !audio.paused); $("#play").ariaLabel = audio.paused ? "Play" : "Pause"; });
addEventListener("keydown", e => { if (body.dataset.view !== "score" || e.metaKey || e.ctrlKey || e.target.closest("input,select,button,a")) return; if (e.code === "Space") { e.preventDefault(); toggle(); } if (e.code === "ArrowLeft") audio.currentTime -= 5; if (e.code === "ArrowRight") audio.currentTime += 5; });
addEventListener("hashchange", route); addEventListener("popstate", route); requestAnimationFrame(draw); route();
