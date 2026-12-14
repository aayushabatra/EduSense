// EduSense dashboard: plain JS, no build step, no external libraries.
// All user-provided text is inserted with textContent (never innerHTML) to avoid XSS.
"use strict";

const REFRESH_MS = 5000;
const ATTENTIVE_THRESHOLD = 0.6;
let selectedId = new URLSearchParams(location.search).get("session");

const $ = (id) => document.getElementById(id);
const pct = (x) => (x == null ? "–" : `${Math.round(x * 100)}%`);

async function getJSON(path) {
  const res = await fetch(path);
  if (!res.ok) throw new Error(`${path} → ${res.status}`);
  return res.json();
}

function fmtDuration(seconds) {
  const s = Math.round(seconds);
  const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), r = s % 60;
  return h ? `${h}h ${m}m` : m ? `${m}m ${r}s` : `${r}s`;
}

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text != null) node.textContent = text;
  return node;
}

async function loadSessions() {
  const sessions = await getJSON("/api/sessions");
  const list = $("sessions");
  list.replaceChildren();
  if (!sessions.length) {
    list.append(el("li", "muted", "No sessions yet. Start the agent to create one."));
    return;
  }
  for (const s of sessions) {
    const li = el("li", "item" + (s.id === selectedId ? " active" : ""));
    li.append(el("span", "name", s.name));
    const when = new Date(s.started_at).toLocaleString();
    li.append(el("span", "meta", `${when} · ${s.sample_count} samples${s.ended_at ? "" : " · live"}`));
    li.onclick = () => select(s.id);
    list.append(li);
  }
  if (!selectedId) select(sessions[0].id);
}

function select(id) {
  selectedId = id;
  history.replaceState(null, "", `?session=${encodeURIComponent(id)}`);
  for (const li of $("sessions").querySelectorAll("li.item")) li.classList.remove("active");
  loadSessions().catch(console.error);
  loadDetail().catch(console.error);
}

async function loadDetail() {
  if (!selectedId) return;
  const id = encodeURIComponent(selectedId);
  const bucket = $("bucket").value;
  const [session, summary, timeline] = await Promise.all([
    getJSON(`/api/sessions/${id}`),
    getJSON(`/api/sessions/${id}/summary`),
    getJSON(`/api/sessions/${id}/timeline?bucket_seconds=${bucket}`),
  ]);

  $("empty").hidden = true;
  $("content").hidden = false;
  $("s-name").textContent = session.name;
  const live = !session.ended_at;
  $("s-status").textContent = live ? "LIVE" : "Ended";
  $("s-status").className = "badge" + (live ? " live" : "");
  $("s-meta").textContent =
    (session.student ? `${session.student} · ` : "") +
    `${new Date(session.started_at).toLocaleDateString()} · ${summary.sample_count} samples`;

  $("c-eng").textContent = pct(summary.avg_engagement);
  $("c-att").textContent = pct(summary.attention_rate);
  $("c-face").textContent = pct(summary.face_presence_rate);
  $("c-dur").textContent = fmtDuration(summary.duration_seconds);

  drawChart(timeline);
  drawEmotions(summary.emotions);
}

function svg(tag, attrs, text) {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  if (text != null) node.textContent = text;
  return node;
}

function drawChart(points) {
  const chart = $("chart");
  chart.replaceChildren();
  const W = 800, H = 260, L = 40, R = 10, T = 10, B = 28;
  const x = (i) => L + (points.length < 2 ? (W - L - R) / 2 : (i / (points.length - 1)) * (W - L - R));
  const y = (v) => T + (1 - v) * (H - T - B);

  for (const v of [0, 0.25, 0.5, 0.75, 1]) {
    chart.append(svg("line", { class: "grid", x1: L, x2: W - R, y1: y(v), y2: y(v) }));
    chart.append(svg("text", { class: "axis", x: L - 6, y: y(v) + 4, "text-anchor": "end" }, `${v * 100}%`));
  }
  chart.append(svg("line", { class: "threshold", x1: L, x2: W - R,
                             y1: y(ATTENTIVE_THRESHOLD), y2: y(ATTENTIVE_THRESHOLD) }));
  if (!points.length) {
    chart.append(svg("text", { class: "axis", x: W / 2, y: H / 2, "text-anchor": "middle" }, "No samples yet"));
    return;
  }

  const coords = points.map((p, i) => [x(i), y(p.avg_engagement)]);
  const line = coords.map(([cx, cy], i) => `${i ? "L" : "M"}${cx.toFixed(1)},${cy.toFixed(1)}`).join(" ");
  const area = `${line} L${coords.at(-1)[0].toFixed(1)},${y(0)} L${coords[0][0].toFixed(1)},${y(0)} Z`;
  chart.append(svg("path", { class: "area", d: area }));
  chart.append(svg("path", { class: "line", d: line }));

  const ticks = Math.min(6, points.length);
  for (let t = 0; t < ticks; t++) {
    const i = Math.round((t / Math.max(ticks - 1, 1)) * (points.length - 1));
    const label = new Date(points[i].start).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
    const anchor = ticks > 1 && t === 0 ? "start" : ticks > 1 && t === ticks - 1 ? "end" : "middle";
    chart.append(svg("text", { class: "axis", x: x(i), y: H - 8, "text-anchor": anchor }, label));
  }
}

function drawEmotions(emotions) {
  const box = $("emotions");
  box.replaceChildren();
  if (!emotions.length) {
    box.append(el("p", "muted", "No emotion data (agent ran without the emotion model)."));
    return;
  }
  for (const e of emotions) {
    const row = el("div", "bar-row");
    row.append(el("span", null, e.emotion));
    const track = el("div", "bar-track");
    const fill = el("div", "bar-fill");
    fill.style.width = `${(e.share * 100).toFixed(1)}%`;
    track.append(fill);
    row.append(track, el("span", "pct", pct(e.share)));
    box.append(row);
  }
}

$("bucket").onchange = () => loadDetail().catch(console.error);
loadSessions().catch(console.error);
if (selectedId) loadDetail().catch(console.error);
setInterval(() => { loadSessions().catch(console.error); loadDetail().catch(console.error); }, REFRESH_MS);
