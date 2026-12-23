"use strict";

const $ = (id) => document.getElementById(id);
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const VERDICT_TEXT = {
  typical: "Typical proportions",
  unusual: "Somewhat unusual proportions",
  atypical: "Atypical proportions",
  insufficient: "Not enough of the body is visible",
};
const STATUS_TEXT = { typical: "Typical", unusual: "Unusual", atypical: "Atypical", inconclusive: "Inconclusive" };
const FLAGGED = (st) => st === "unusual" || st === "atypical";
const MEASURE_LABEL = {
  stature: "height", head_height: "head", torso: "torso", shoulder_width: "shoulders", face_width: "head width",
  neck: "neck", hip_width: "hips", leg: "legs", thigh: "thigh", shank: "lower leg", arm: "arms",
  upper_arm: "upper arm", forearm: "forearm", hand: "hand",
};

const state = {
  meta: null, items: [], selected: null, profile: "adult", view: "details", hover: null,
  common: null, // result of /api/compare for the current set
  nextId: 1,
};

// ---------------------------------------------------------------- startup
async function init() {
  $("add").onclick = () => $("file").click();
  $("file").onchange = (e) => { addFiles(e.target.files); e.target.value = ""; };
  $("clear").onclick = () => { state.items.forEach((it) => URL.revokeObjectURL(it.url)); state.items = []; state.selected = null; state.common = null; render(); };
  $("profile").onchange = (e) => { state.profile = e.target.value; render(); };
  $("tab-details").onclick = () => { state.view = "details"; render(); };
  $("tab-compare").onclick = () => { state.view = "compare"; render(); };

  let depth = 0;
  window.addEventListener("dragenter", (e) => { e.preventDefault(); depth++; document.body.classList.add("dragging"); });
  window.addEventListener("dragleave", () => { if (--depth <= 0) { depth = 0; document.body.classList.remove("dragging"); } });
  window.addEventListener("dragover", (e) => e.preventDefault());
  window.addEventListener("drop", (e) => { e.preventDefault(); depth = 0; document.body.classList.remove("dragging"); addFiles(e.dataTransfer.files); });
  window.addEventListener("paste", (e) => addFiles(e.clipboardData.files));
  window.addEventListener("resize", drawCanvas);

  await loadMeta();
  render();
}

const OFFLINE_TEXT = "The Proportions server is not running, so the image could not be sent for analysis. Start it with “uv run proportions”; the image is analysed automatically as soon as the server is back.";

let metaTimer = null;
function scheduleMeta(ms) {
  if (metaTimer === null) metaTimer = setTimeout(() => { metaTimer = null; loadMeta(); }, ms);
}

function serverDown() {
  $("engine").textContent = "Server not running"; $("engine").className = "engine err";
  scheduleMeta(2000);
}

async function loadMeta() {
  try {
    state.meta = await (await fetch("/api/meta")).json();
  } catch {
    serverDown();
    return;
  }
  // The server is (back) up: retry images that could not be sent.
  const unsent = state.items.filter((it) => it.offline);
  if (unsent.length) {
    for (const it of unsent) { it.status = "pending"; it.error = null; it.offline = false; }
    render();
    pump();
  }
  const sel = $("profile");
  if (!sel.options.length) {
    for (const p of state.meta.profiles) sel.add(new Option(`${p.label}`, p.id));
    sel.value = state.profile = state.meta.default_profile;
  }
  const m = state.meta.models;
  const el = $("engine");
  if (m.error) { el.textContent = "Models failed to load"; el.title = m.error; el.className = "engine err"; }
  else if (!m.ready) { el.textContent = "Loading models…"; el.className = "engine"; scheduleMeta(1000); }
  else { el.textContent = m.device === "cuda" ? "Running on GPU" : "Running on CPU"; el.className = "engine"; }
}

// ---------------------------------------------------------------- analysis
function addFiles(fileList) {
  const files = [...fileList].filter((f) => f.type.startsWith("image/"));
  if (!files.length) return;
  for (const file of files) {
    state.items.push({ id: state.nextId++, name: file.name, file, url: URL.createObjectURL(file), status: "pending", result: null, error: null, person: 0, img: null });
  }
  if (state.selected === null) state.selected = state.items[0].id;
  render();
  pump();
}

let running = false;
async function pump() {
  if (running) return;
  running = true;
  for (;;) {
    const it = state.items.find((x) => x.status === "pending");
    if (!it) break;
    it.status = "running";
    renderList();
    try {
      const body = new FormData();
      body.append("file", it.file, it.name);
      let res;
      try {
        res = await fetch("/api/analyze", { method: "POST", body });
      } catch {
        // fetch only rejects when the server cannot be reached at all.
        throw Object.assign(new Error(OFFLINE_TEXT), { offline: true });
      }
      const json = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(json.detail || `Analysis failed (${res.status})`);
      it.result = json; it.status = "done";
    } catch (err) {
      it.error = err.message || String(err); it.status = "error"; it.offline = Boolean(err.offline);
      if (it.offline) serverDown();
    }
    render();
  }
  running = false;
  refreshCommon();
}

// How many measured ratios can be judged in at least one direction in this pose.
const judged = (p) => p.ratios.filter((r) => r.low_ok || r.high_ok).length;
const person = (it) => (it && it.result && it.result.persons[it.person]) || null;
const profileOf = (it) => { const p = person(it); return p ? p.profiles[state.profile] : null; };

// Re-score all analysed people on the ratios they have in common.
async function refreshCommon() {
  const done = state.items.filter((it) => person(it));
  state.common = null;
  if (done.length >= 2) {
    try {
      const res = await fetch("/api/compare", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ items: done.map((it) => person(it).ratios) }),
      });
      if (res.ok) {
        const json = await res.json();
        state.common = { ids: json.common, byItem: new Map(done.map((it, i) => [it.id, json.results[i]])) };
      }
    } catch { /* comparison falls back to individual scores */ }
  }
  if (state.view === "compare") renderCompare();
}

// ---------------------------------------------------------------- rendering
function render() {
  const has = state.items.length > 0;
  $("empty").hidden = has; $("workspace").hidden = !has; $("clear").hidden = !has;
  if (has && !state.items.some((it) => it.id === state.selected)) state.selected = state.items[0].id;
  renderList();
  if (!has) return;
  const n = state.items.filter((it) => person(it)).length;
  $("compare-count").textContent = n >= 2 ? `(${n})` : "";
  $("tab-details").classList.toggle("active", state.view === "details");
  $("tab-compare").classList.toggle("active", state.view === "compare");
  $("details").hidden = state.view !== "details"; $("compare").hidden = state.view !== "compare";
  if (state.view === "details") { renderPanel(); drawCanvas(); } else renderCompare();
}

function chip(verdict, text) {
  const cls = ["typical", "unusual", "atypical"].includes(verdict) ? verdict : "none";
  return `<span class="chip ${cls}">${esc(text)}</span>`;
}

function itemSummary(it) {
  if (it.status === "pending") return `<span class="sub">Waiting…</span>`;
  if (it.status === "running") return `<span class="sub">Analysing…</span>`;
  if (it.status === "error") return `<span class="sub error">${esc(it.offline ? "Server not running" : it.error)}</span>`;
  if (!it.result.person_detected) return chip("none", "No person found");
  const pr = profileOf(it);
  if (!pr || pr.score === null) return chip("none", "Too little visible");
  return chip(pr.verdict, `${STATUS_TEXT[pr.verdict]} · ${pr.score}`);
}

function renderList() {
  const list = $("list");
  list.innerHTML = state.items.map((it) => `
    <div class="item ${it.id === state.selected ? "selected" : ""}" data-id="${it.id}">
      <img src="${it.url}" alt="">
      <div class="meta"><div class="name" title="${esc(it.name)}">${esc(it.name)}</div>${itemSummary(it)}</div>
      <button class="remove" data-remove="${it.id}" title="Remove">×</button>
    </div>`).join("");
  list.querySelectorAll(".item").forEach((el) => {
    el.onclick = (e) => {
      const rm = e.target.dataset.remove;
      if (rm) {
        const i = state.items.findIndex((x) => x.id === +rm);
        URL.revokeObjectURL(state.items[i].url); state.items.splice(i, 1);
        render(); refreshCommon();
      } else { state.selected = +el.dataset.id; state.view = "details"; state.hover = null; render(); }
    };
  });
}

const fmt = (v) => (v >= 10 ? v.toFixed(1) : v >= 1 ? v.toFixed(2) : v.toFixed(3));
const defOf = (id) => state.meta.ratios.find((r) => r.id === id);

function finding(def, value, ref) {
  const high = ref.z > 0;
  const what = high ? def.high_text : def.low_text;
  return `<b>${esc(def.label)}</b> is ${high ? "high" : "low"} (${fmt(value)}; typical ${fmt(ref.low)}–${fmt(ref.high)})${what ? `: ${esc(what)}` : ""}.`;
}

function renderPanel() {
  const it = state.items.find((x) => x.id === state.selected);
  const panel = $("panel");
  if (!it || it.status === "pending" || it.status === "running") { panel.innerHTML = `<div class="placeholder">Analysing…</div>`; return; }
  if (it.status === "error") { panel.innerHTML = `<div class="card error">${esc(it.error)}</div>`; return; }
  const res = it.result;
  if (!res.person_detected) {
    panel.innerHTML = `<div class="card"><div class="verdict"><div class="score none">–</div><div><h2>No person found</h2><p>No person was detected in this image, so there is nothing to measure.</p></div></div></div>`;
    return;
  }
  const p = person(it), pr = profileOf(it);
  const profLabel = state.meta.profiles.find((x) => x.id === state.profile).label;
  let html = "";

  if (res.persons.length > 1) {
    html += `<div class="people">${res.persons.map((q, i) => `<button data-person="${i}" class="${i === it.person ? "active" : ""}">Person ${i + 1}</button>`).join("")}</div>`;
  }

  const v = pr.verdict, cls = pr.score === null ? "none" : v;
  let sentence;
  if (pr.score === null) sentence = "Fewer than three ratios could be measured. Use an image showing at least the head, shoulders and hips.";
  else {
    const pct = Math.round(pr.percentile * 100), ref = esc(profLabel.toLowerCase());
    sentence = pct < 50
      ? `Closer to typical ${ref} proportions than <b>${100 - pct}%</b> of real photos.`
      : `Further from typical ${ref} proportions than <b>${pct}%</b> of real photos.`;
  }
  html += `<div class="card"><div class="verdict">
      <div class="score ${cls}">${pr.score === null ? "–" : pr.score}<small>of 100</small></div>
      <div><h2>${VERDICT_TEXT[pr.score === null ? "insufficient" : v]}</h2><p>${sentence}</p></div></div>`;

  const flagged = p.ratios.filter((r) => pr.ratios[r.id] && FLAGGED(pr.ratios[r.id].status))
    .sort((a, b) => Math.abs(pr.ratios[b.id].z) - Math.abs(pr.ratios[a.id].z));
  if (flagged.length) html += `<ul class="findings">${flagged.map((r) => `<li>${finding(defOf(r.id), r.value, pr.ratios[r.id])}</li>`).join("")}</ul>`;

  const best = p.best_profile && p.profiles[p.best_profile];
  if (best && p.best_profile !== state.profile && pr.score !== null && best.score - pr.score >= 15) {
    const bl = state.meta.profiles.find((x) => x.id === p.best_profile).label;
    html += `<div class="hintbox">These proportions fit the <b>${esc(bl)}</b> reference better (score ${best.score} vs ${pr.score}). If the person is clearly an adult, that mismatch is itself a sign of child-like proportions.</div>`;
  }
  const notes = [p.coverage_text, ...p.notes];
  if (pr.score !== null && judged(p) < p.ratios.length) notes.push(`The score rests on ${judged(p)} of the ${p.ratios.length} measured ratios; the others cannot be judged in this pose.`);
  html += `<ul class="notes">${notes.map((n) => `<li>${esc(n)}</li>`).join("")}</ul></div>`;

  html += `<div class="card">`;
  let group = null;
  for (const r of p.ratios) {
    const def = defOf(r.id), ref = pr.ratios[r.id];
    if (!ref) continue;
    if (def.group !== group) { group = def.group; html += `<div class="group">${esc(group)}</div>`; }
    const pos = Math.max(0, Math.min(100, 50 + (ref.z / 4) * 50));
    // Which directions the pose leaves open to judgement.
    let tag = "";
    if (!r.low_ok && !r.high_ok) tag = `<span class="tag" title="The pose may have shortened both lengths, so this ratio is shown but not judged">not judged</span>`;
    else if (!r.low_ok) tag = `<span class="tag" title="The pose may have shortened the ${esc(MEASURE_LABEL[def.numerator])}, so only a high value counts">high only</span>`;
    else if (!r.high_ok) tag = `<span class="tag" title="The pose or framing may have shortened the ${esc(MEASURE_LABEL[def.denominator])}, so only a low value counts">low only</span>`;
    const st = STATUS_TEXT[ref.status];
    html += `<div class="ratio" data-ratio="${r.id}" title="${esc(def.description)}">
        <div class="label"><b><span class="n">${esc(MEASURE_LABEL[def.numerator])}</span> / <span class="d">${esc(MEASURE_LABEL[def.denominator])}</span></b>
          <span class="range">typical ${fmt(ref.low)}–${fmt(ref.high)} ${tag}</span></div>
        <div class="value">${fmt(r.value)}</div>
        <div class="gauge" title="Deviation ${ref.z > 0 ? "+" : ""}${ref.z.toFixed(1)} tolerance units"><i class="${ref.status}" style="left:${pos}%"></i></div>
        <div>${chip(ref.status, st)}</div>
      </div>`;
  }
  if (!p.ratios.length) html += `<div class="placeholder">No ratios could be measured for this person.</div>`;
  html += `<div class="foot">“Typical” spans about 95% of real photos of ${esc(profLabel.toLowerCase())} subjects as measured by this tool. A flagged ratio is a reason to look closer, not proof that an image is generated: camera angle, lens and clothing also shift these numbers. “Inconclusive” means the pose alone could explain the value, so it is not counted.</div></div>`;

  panel.innerHTML = html;
  panel.querySelectorAll("[data-person]").forEach((b) => (b.onclick = () => { it.person = +b.dataset.person; state.hover = null; render(); refreshCommon(); }));
  panel.querySelectorAll(".ratio").forEach((el) => {
    el.onmouseenter = () => { state.hover = el.dataset.ratio; drawCanvas(); };
    el.onmouseleave = () => { state.hover = null; drawCanvas(); };
  });
}

// ---------------------------------------------------------------- canvas
function loadImage(it) {
  if (it.img) return Promise.resolve(it.img);
  return new Promise((resolve) => { const img = new Image(); img.onload = () => { it.img = img; resolve(img); }; img.src = it.url; });
}

async function drawCanvas() {
  if (state.view !== "details") return;
  const it = state.items.find((x) => x.id === state.selected);
  const canvas = $("canvas"), ctx = canvas.getContext("2d");
  const dpr = window.devicePixelRatio || 1, w = canvas.clientWidth, h = canvas.clientHeight;
  if (!w || !h) return;
  canvas.width = w * dpr; canvas.height = h * dpr;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  if (!it) return;
  const img = await loadImage(it);
  if (it.id !== state.selected) return;
  // Server coordinates refer to the EXIF-oriented image, which is what the browser draws.
  const iw = (it.result && it.result.image.width) || img.naturalWidth, ih = (it.result && it.result.image.height) || img.naturalHeight;
  const s = Math.min(w / iw, h / ih), ox = (w - iw * s) / 2, oy = (h - ih * s) / 2;
  ctx.drawImage(img, ox, oy, iw * s, ih * s);
  if (!it.result) return;
  const X = (x) => ox + x * s, Y = (y) => oy + y * s;
  const lines = (ls, color, width) => {
    ctx.strokeStyle = color; ctx.lineWidth = width; ctx.lineCap = "round"; ctx.beginPath();
    for (const [x1, y1, x2, y2] of ls) { ctx.moveTo(X(x1), Y(y1)); ctx.lineTo(X(x2), Y(y2)); }
    ctx.stroke();
  };

  it.result.persons.forEach((p, i) => {
    const active = i === it.person, [x1, y1, x2, y2] = p.bbox;
    ctx.setLineDash(active ? [] : [5, 4]);
    ctx.strokeStyle = active ? "rgba(255,255,255,.85)" : "rgba(255,255,255,.45)"; ctx.lineWidth = active ? 1.5 : 1;
    ctx.strokeRect(X(x1), Y(y1), (x2 - x1) * s, (y2 - y1) * s);
    ctx.setLineDash([]);
    if (it.result.persons.length > 1) {
      ctx.font = "600 12px system-ui"; ctx.fillStyle = "rgba(0,0,0,.6)"; ctx.fillRect(X(x1), Y(y1) - 17, 62, 17);
      ctx.fillStyle = "#fff"; ctx.fillText(`Person ${i + 1}`, X(x1) + 5, Y(y1) - 5);
    }
  });

  const p = person(it);
  if (!p) return;
  const def = state.hover && defOf(state.hover);
  lines(p.skeleton, "rgba(0,0,0,.55)", def ? 3 : 4.5);
  lines(p.skeleton, def ? "rgba(255,255,255,.5)" : "rgba(255,255,255,.95)", def ? 1.5 : 2.5);
  if (def) {
    for (const [key, color] of [[def.denominator, "#ff8a1f"], [def.numerator, "#00d2f0"]]) {
      const m = p.measurements[key];
      if (m) { lines(m.lines, "rgba(0,0,0,.6)", 7); lines(m.lines, color, 4); }
    }
  }
}

// ---------------------------------------------------------------- compare
function renderCompare() {
  const el = $("compare");
  const done = state.items.filter((it) => person(it));
  if (done.length < 2) {
    el.innerHTML = `<div class="placeholder">Add at least two images containing a person to compare them.</div>`;
    return;
  }
  // Each image's own score is calibrated against real photos for exactly the
  // ratios visible in it, so it is what the ranking uses. When framing differs,
  // a second column re-scores everyone on the ratios they all share.
  const shared = state.common && done.every((it) => state.common.byItem.has(it.id)) ? state.common : null;
  const sameSet = !shared || done.every((it) => person(it).ratios.length === shared.ids.length);
  const showShared = shared && !sameSet && shared.ids.length >= 3;
  const rows = done.map((it) => ({ it, s: profileOf(it), c: shared ? shared.byItem.get(it.id)[state.profile] : null }))
    .sort((a, b) => (b.s.score ?? -1) - (a.s.score ?? -1));
  const ids = state.meta.ratios.map((r) => r.id).filter((id) => done.some((it) => person(it).ratios.some((r) => r.id === id)));
  const profLabel = state.meta.profiles.find((x) => x.id === state.profile).label;

  let note = `Ranked by score against the ${profLabel} reference; higher means closer to typical real proportions.`;
  if (showShared) note += ` These images show different parts of the body, so each score rests on the ratios visible in that image; “Shared ratios” re-scores all of them on the ${shared.ids.length} ratios measured in every image.`;
  else if (!sameSet) note += " These images show different parts of the body, so each score rests on the ratios visible in that image.";

  let html = `<div class="bar"><span>${esc(note)}</span><span class="spacer"></span><button id="csv">Export CSV</button></div><table><thead><tr>
      <th>#</th><th></th><th style="text-align:left">Image</th><th>Result</th><th>Score</th><th title="Ratios that could be judged in this pose, out of those measured. A score resting on few ratios is weaker evidence.">Ratios judged</th>${showShared ? `<th title="Score using only the ratios measured in every image">Shared ratios</th>` : ""}
      ${ids.map((id) => `<th class="r" title="${esc(defOf(id).description)}">${esc(defOf(id).label)}</th>`).join("")}</tr></thead><tbody>`;
  rows.forEach(({ it, s, c }, i) => {
    const p = person(it);
    const label = s.score === null ? "Too little visible" : STATUS_TEXT[s.verdict];
    html += `<tr class="${i === 0 && s.score !== null ? "best" : ""}"><td class="rank">${i + 1}</td><td class="thumb"><img src="${it.url}" alt=""></td>
      <td class="name" data-id="${it.id}" title="${esc(it.name)}">${esc(it.name)}</td><td>${chip(s.score === null ? "none" : s.verdict, label)}</td>
      <td class="sc">${s.score ?? "–"}</td><td>${judged(p)} of ${p.ratios.length}</td>${showShared ? `<td>${c.score ?? "–"}</td>` : ""}`;
    for (const id of ids) {
      const r = p.ratios.find((x) => x.id === id), ref = r && s.ratios[id];
      html += ref ? `<td class="cell ${ref.status}" title="typical ${fmt(ref.low)}–${fmt(ref.high)}">${fmt(r.value)}<small>${ref.z > 0 ? "+" : ""}${ref.z.toFixed(1)}</small></td>` : `<td class="na">–</td>`;
    }
    html += `</tr>`;
  });
  html += `</tbody></table><div class="foot">Each cell shows the ratio and, below it, its deviation in tolerance units (beyond ±2 is unusual, beyond ±3 atypical; grey cells deviate in a direction the pose could explain and are not counted). A score that rests on few judged ratios is weaker evidence than one resting on many.</div>`;
  el.innerHTML = html;
  el.querySelectorAll("td.name").forEach((td) => (td.onclick = () => { state.selected = +td.dataset.id; state.view = "details"; render(); }));
  $("csv").onclick = () => exportCsv(rows, ids);
}

function exportCsv(rows, ids) {
  const q = (v) => `"${String(v ?? "").replace(/"/g, '""')}"`;
  const head = ["rank", "image", "reference", "result", "score", "ratios_judged", ...ids.flatMap((id) => [id, `${id}_deviation`])];
  const out = [head.map(q).join(",")];
  rows.forEach(({ it, s }, i) => {
    const p = person(it);
    const cells = ids.flatMap((id) => { const r = p.ratios.find((x) => x.id === id); return r && s.ratios[id] ? [r.value, s.ratios[id].z] : ["", ""]; });
    out.push([i + 1, it.name, state.profile, s.score === null ? "" : s.verdict, s.score, judged(p), ...cells].map(q).join(","));
  });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([out.join("\n")], { type: "text/csv" }));
  a.download = "proportions.csv";
  document.body.appendChild(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(a.href), 10000);  // revoking at once can cancel the download
}

init();
