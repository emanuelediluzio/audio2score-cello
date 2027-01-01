"use strict";
const $ = s => document.querySelector(s), body = document.body, audio = $("#audio"), still = matchMedia("(prefers-reduced-motion: reduce)");
const STEPS = ["Listening for the melody", "Picking out every note", "Working out the rhythm", "Engraving the score"];
const NAMES = ["C", "C♯", "D", "E♭", "E", "F", "F♯", "G", "A♭", "A", "B♭", "B"], OPEN = [57, 50, 43, 36], WIDTH = [1.4, 2, 2.9, 4];
const api = async (path, opt = {}) => { const r = await fetch("/api/" + path, { ...opt, headers: { "X-Audio2Score": "1" } }); const j = await r.json().catch(() => ({})); if (!r.ok) throw Error(j.error || "The app did not answer. Check that its terminal window is still open."); return j; };
const clock = s => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;
const el = (tag, props = {}, ...kids) => { const e = Object.assign(document.createElement(tag), props); e.append(...kids); return e; };
let file = null, job = null, data = null, view = null, poll = 0, pick = 0;

/* the four strings: they wait, show progress, then show where each note is stopped */
const cv = $("#strings"), cx = cv.getContext("2d"), amp = [0, 0, 0, 0]; let stop = null, last = 0, H = 0, W = 0;
const row = i => H * (.16 + i * .227);
const where = p => { const s = OPEN.findIndex(o => o <= p); return s < 0 ? null : { s, x: 1 - 2 ** ((OPEN[s] - p) / 12), name: NAMES[p % 12] }; };
function draw(t) {
  const dt = Math.min(.05, (t - last) / 1000 || 0); last = t; const dpr = devicePixelRatio || 1, w = cv.clientWidth, h = cv.clientHeight;
  if (w !== W || h !== H || cv.width !== Math.round(w * dpr)) { W = w; H = h; cv.width = w * dpr; cv.height = h * dpr; $("#steps").querySelectorAll("li").forEach((li, i) => li.style.top = row(i) + "px"); }
  cx.setTransform(dpr, 0, 0, dpr, 0, 0); cx.clearRect(0, 0, W, H); cx.lineCap = "round"; const score = body.dataset.view === "score", left = score ? Math.min(64, W * .09) : 0, len = W - left, step = job ? job.step : 0;
  if (score) { cx.fillStyle = "#2a0908"; cx.fillRect(left - 5, 0, 5, H); cx.font = "500 15px 'Avenir Next',Avenir,sans-serif"; cx.textBaseline = "middle"; }
  for (let i = 0; i < 4; i++) {
    const y = row(i), on = stop && stop.s === i, busy = body.dataset.view === "busy"; if (busy && i === step && job.state === "running") amp[i] = 1; amp[i] *= on && !audio.paused ? .5 ** (dt * .8) : .5 ** (dt * 3.5);
    const from = score && on ? left + len * stop.x : left, a = still.matches ? 0 : amp[i] * Math.min(11, H * .05), c = busy && i < step || on ? "#f0b13f" : "#dfe5e8";
    cx.strokeStyle = c; cx.lineWidth = WIDTH[i]; cx.shadowColor = "rgba(20,0,0,.55)"; cx.shadowOffsetY = 4; cx.shadowBlur = 3; cx.beginPath(); cx.moveTo(left, y); cx.lineTo(from, y);
    for (let x = 0; x <= 90; x++) { const u = x / 90; cx.lineTo(from + (W - from) * u, y + a * Math.sin(Math.PI * u) * Math.sin(t / 1000 * (34 - i * 5)) + a * .3 * Math.sin(3 * Math.PI * u) * Math.cos(t / 1000 * 47)); }
    cx.stroke(); cx.shadowColor = "transparent";
    if (score) {
      cx.fillStyle = "#f4dfd9"; cx.textAlign = "center"; cx.fillText("ADGC"[i], left / 2, y);
      if (on) { const r = Math.min(15, H * .11), x = Math.max(from, left + r + 4); cx.fillStyle = "#f0b13f"; cx.beginPath(); cx.arc(x, y, r, 0, 7); cx.fill(); cx.fillStyle = "#2b0c08"; cx.font = "600 14px 'Avenir Next',Avenir,sans-serif"; cx.fillText(stop.name, x, y + 1); cx.font = "500 15px 'Avenir Next',Avenir,sans-serif"; }
    }
  }
  if (score) follow(); requestAnimationFrame(draw);
}
$("#neck").addEventListener("pointermove", e => { if (body.dataset.view !== "start") return; const y = e.clientY - cv.getBoundingClientRect().top; for (let i = 0; i < 4; i++) if (Math.abs(y - row(i)) < 9) amp[i] = Math.max(amp[i], .8); });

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
$("#demo").addEventListener("click", () => send({ demo: 1, ensemble: new FormData($("#setup")).get("ensemble") }));
$("#home").onclick = $("#again").onclick = () => { history.pushState(null, "", "/"); route(); };
async function library() {
  const jobs = (await api("jobs").catch(() => [])), say = { waiting: "Waiting", running: "In progress", failed: "Not finished" };
  $("#library").hidden = !jobs.length; $("#list").replaceChildren(...jobs.map(j => {
    const del = el("button", { type: "button", className: "del", textContent: "Delete", ariaLabel: "Delete " + j.title });
    del.onclick = async () => { if (del.textContent === "Delete") { del.textContent = "Delete for good?"; setTimeout(() => del.textContent = "Delete", 4000); return; } try { await api("jobs/" + j.id, { method: "DELETE" }); library(); } catch (e) { fail(e.message); } };
    return el("li", {}, el("button", { type: "button", className: "open", onclick: () => location.hash = j.id }, el("b", { textContent: j.title }), el("span", { textContent: [j.ensemble ? "String quartet" : "Solo cello", say[j.state] || new Date(j.created * 1000).toLocaleDateString("en-GB", { day: "numeric", month: "long" })].join(", ") })), del);
  }));
}

/* progress */
function progress() {
  $("#headline").textContent = job.state === "waiting" ? "Waiting for the score before this one" : "Writing “" + job.title + "”"; $("#sub").textContent = "A three-minute song takes about four minutes. You can leave this page open and come back.";
  $("#steps").replaceChildren(...STEPS.map((s, i) => el("li", { textContent: s + (i < job.step ? ", done" : ""), className: i < job.step ? "ok" : i === job.step && job.state === "running" ? "on" : "" }))); W = 0;
}
async function route() {
  clearTimeout(poll); const id = (location.hash.match(/^#([0-9a-f]{12})/) || [])[1];
  if (!id) { job = null; $("#headline").textContent = "Drop in a song and get the cello part"; $("#sub").textContent = "Solo cello plays the main tune. In a quartet, it gets its own line."; document.title = "Audio2Score for cello"; show("start"); return library(); }
  try { const was = job && job.id === id ? job.step + job.state : ""; job = await api("jobs/" + id); fail();
    if (job.state === "done") return open(); if (job.state === "failed") { const m = job.error; history.replaceState(null, "", "/"); await route(); return fail(m); }
    if (body.dataset.view !== "busy") show("busy"); if (was !== job.step + job.state) progress(); poll = setTimeout(route, 1000);
  } catch (e) { history.replaceState(null, "", "/"); await route(); fail(e.message); }
}

/* score */
async function open() {
  data = await api(`jobs/${job.id}/result`); document.title = job.title + ", cello score"; $("#headline").textContent = job.title; show("score"); const f = data.info;
  const facts = { Metre: [...new Set(f.meters)].join(", "), Tempo: "about " + f.bpm + " beats a minute", Key: f.key, Bars: f.bars, "Cello range": f.range.join(" to ") };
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
  const c = data && data.cello.find(n => n[0] <= t && t < n[1]), w = c && where(c[2]); if (w && (!stop || stop.at !== c[0]) && !audio.paused) amp[w.s] = 1; stop = w ? { ...w, at: c[0] } : null;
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
