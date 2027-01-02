"use strict";
const $ = s => document.querySelector(s);
const $$ = s => [...document.querySelectorAll(s)];
const esc = s => String(s).replace(/[&<>"']/g, c => `&#${c.charCodeAt(0)};`);
const fix = (x, n = 2) => x.toLocaleString("en", {minimumFractionDigits: n, maximumFractionDigits: n});
const day = d => new Date(d).toLocaleDateString("en", {day: "numeric", month: "short", year: "numeric", timeZone: "UTC"});
const time = d => new Date(d).toLocaleTimeString("en-GB", {hour: "2-digit", minute: "2-digit", timeZone: "UTC"});
const pr = v => v.pr ? "#" + v.pr : "Run";
const trials = v => v.samples.length ? `${v.samples.length} ${v.samples.length === 1 ? "trial" : "trials"}` : "";
const PHASES = {verify: "GPU verification", draft: "MTP proposals", serial: "Final serial steps", cache: "MTP cache update", input: "Input preparation", other: "Other"};
// ByteSpec, llama.cpp on Vulkan, llama.cpp on the processor.
const FEATURES = [
  ["This model on this laptop"],
  ["Runs this ternary model", 1, 1, 1],
  ["Computes on this laptop's GPU", 1, 1, 0],
  ["Uses the GPU's matrix units (XMX) on this laptop", 0, 0, 0],
  ["Can use the model's draft head (MTP)", 1, 1, 1],
  ["Keeps full 32-bit values in all products with ternary weights", 1, 0, 0],
  ["Can store its attention cache in 16 bits", 1, 1, 1],
  ["Long prompts"],
  ["Reads more than 3 prompt tokens at a time", 0, 1, 1],
  ["Keeps a prompt it has read, so the next request can skip it", 0, 1, 1],
  ["Saves that prompt cache to disk", 0, 1, 1],
  ["Contexts longer than 2,048 tokens", 0, 1, 1],
  ["Everyday use"],
  ["Takes text and returns text, from a command line", 0, 1, 1],
  ["Server with an OpenAI-compatible API", 0, 1, 1],
  ["Stops when the answer is finished", 0, 1, 1],
  ["Random sampling", 0, 1, 1],
  ["Chat templates and tool calls", 0, 1, 1],
  ["Output that follows a grammar or a JSON schema", 0, 1, 1],
  ["Several requests at the same time", 0, 1, 1],
  ["Other models and systems"],
  ["Runs other models", 0, 1, 1],
  ["Runs on other GPUs", 0, 1, 0],
  ["Runs on Windows and macOS", 0, 1, 1]];
let data = [], longRuns = [], range = "all", selected = 0;

// A missing value is always shown as a dash, never as an empty cell.
const NONE = '<span class="none">–</span>';
const table = (head, rows, left = []) => `<table><thead><tr>${head.map((h, i) => `<th scope="col"${left.includes(i) ? ' class="left"' : ""}>${h}</th>`).join("")}</tr></thead><tbody>${rows.join("").replaceAll("<td></td>", `<td>${NONE}</td>`).replaceAll('<td class="left"></td>', `<td class="left">${NONE}</td>`)}</tbody></table>`;
const bar = share => `<td class="bar" aria-hidden="true"><i style="width:${Math.max(1, share * 100).toFixed(1)}%"></i></td>`;

function controlText(v) {
  if (!v.control) return "";
  const c = v.control, change = (v.tok_s / c.tok_s - 1) * 100;
  const won = c.wins ? ` It was faster in ${c.wins[0]} of ${c.wins[1]} paired trials.` : "";
  return ` Same-session control: ${fix(c.tok_s)} tok/s (${change < 0 ? "−" : "+"}${fix(Math.abs(change), 1)}%).${won}`;
}

function stats() {
  const last = data.at(-1), best = data.reduce((a, b) => b.tok_s > a.tok_s ? b : a), long = longRuns.at(-1);
  const items = [["Short test, latest version", fix(last.tok_s), "tok/s", `${pr(last)}, ${trials(last)}`],
    ["Short test, best median", fix(best.tok_s), "tok/s", best === last ? "Set by the latest version" : `${pr(best)}, ${day(best.date)}`]];
  if (long) items.push(["Long test, generation", fix(mid(long.decode_tok_s)), "tok/s", `#${long.pr}, after a long prompt`],
    ["Long test, prompt reading", fix(mid(long.prefill_tok_s), 1), "tok/s", `${fix(mid(long.first_token_s), 1)} s before the first token`]);
  $("#stats").innerHTML = items.map(([a, b, u, c]) => `<div><span>${a}</span><b>${b}</b><em>${u}</em><small>${esc(c)}</small></div>`).join("");
  $("#period").textContent = `${day(data[0].date)} to ${day(last.date)}`;
}

function detail(i) {
  selected = i;
  const v = data[i];
  const runs = v.runs.map((r, j) => `<a href="${r.url}">Run${v.runs.length > 1 ? " " + (j + 1) : ""}${r.private ? " (private)" : ""}</a>`).join("");
  $("#detail").innerHTML = `<div><span class="sub">${pr(v)}, ${day(v.date)}</span><div><b>${fix(v.tok_s)}</b><em>tok/s</em></div></div>
    <div><h3>${esc(v.title)}${v.reviewed ? "" : '<span class="tag">Not reviewed</span>'}</h3><p>${esc(v.note)}${controlText(v)}</p></div>
    <div class="links">${v.code ? `<a href="${v.code}">Code</a>` : ""}${runs}</div>`;
  $$(".hit").forEach(h => {
    const on = +h.dataset.i === i;
    h.setAttribute("aria-pressed", on);
    h.querySelector(".guide").style.visibility = on ? "visible" : "hidden";
  });
}

function niceStep(span) {
  const raw = span / 5, power = 10 ** Math.floor(Math.log10(raw));
  return [1, 2, 5, 10].map(m => m * power).find(s => s >= raw);
}

function chart() {
  const view = $("#chart"), W = view.clientWidth;
  if (!W) return;
  const narrow = W < 620, H = narrow ? 290 : 340, left = 38, right = 24, top = 46, bottom = H - 34;
  const b3 = Math.max(0, data.findIndex(v => v.protocol === "B3"));
  const first = range === "all" ? 0 : range === "b3" ? b3 : Math.max(0, data.length - 10), last = data.length - 1;
  const shown = data.slice(first), values = shown.map(v => v.tok_s);
  const low = range === "all" ? 0 : Math.min(...values), high = Math.max(...values), step = niceStep(high - low || 1);
  const min = Math.floor(low / step) * step, max = Math.ceil(high / step) * step;
  // One stalled trial must not flatten the chart. The tooltip keeps the full range.
  const clip = r => Math.max(min, Math.min(max, r));
  const dx = (W - left - right) / Math.max(1, last - first);
  const X = i => left + (i - first) * dx, Y = r => bottom - (r - min) * (bottom - top) / (max - min);
  const best = data.reduce((a, v, i) => v.tok_s > data[a].tok_s ? i : a, 0);
  let s = `<text x="0" y="14">tok/s</text>`;
  for (let k = 0; min + k * step <= max + step / 100; k++) {
    const t = min + k * step;
    s += `<line class="grid" x1="${left}" x2="${W - right}" y1="${Y(t)}" y2="${Y(t)}"/><text x="${left - 8}" y="${Y(t) + 4}" text-anchor="end">${fix(t, step < 1 ? 1 : 0)}</text>`;
  }
  for (let i = first + 1; i <= last; i++) {
    const gap = (data[i].protocol === "Short CPU test") !== (data[i - 1].protocol === "Short CPU test");
    s += `<line class="${gap ? "break" : "line " + data[i].backend}" x1="${X(i - 1)}" y1="${Y(data[i - 1].tok_s)}" x2="${X(i)}" y2="${Y(data[i].tok_s)}"/>`;
  }
  // Newest labels take priority. Older ones appear where they do not collide.
  const labels = [];
  const room = (x, y, w) => labels.every(l => Math.abs(l.x - x) > (l.w + w) / 2 + 10 || Math.abs(l.y - y) > 42);
  [...new Set([last, best, ...shown.map((_, k) => last - k).filter(i => data[i].milestone)])].filter(i => i >= first).forEach(i => {
    const v = data[i], name = v.milestone || "", w = Math.max(44, name.length * 7), py = Y(v.tok_s);
    const x = Math.min(W - w / 2, Math.max(left + w / 2, X(i)));
    const near = data.map((o, j) => j >= first && j !== i && Math.abs(X(j) - x) < w / 2 + 6 ? Y(o.tok_s) : null).filter(q => q !== null);
    // Above the point if nothing is there, else below it with a short line.
    const above = near.every(q => q >= py - 8) || i === last || i === best;
    const below = [44, 66, 88, 110].find(d => py + d < bottom - 6 && near.every(q => q < py + d - 34) && room(x, py + d, w));
    const y = above && room(x, py - 22, w) ? py - 22 : name && below ? py + below : null;
    if (y === null) return;
    labels.push({x, y, w});
    if (y > py) s += `<line class="leader" x1="${X(i)}" x2="${X(i)}" y1="${py + 9}" y2="${y - 30}"/>`;
    s += `<text class="value" x="${x}" y="${y - (name ? 15 : 0)}" text-anchor="middle">${fix(v.tok_s)}</text>${name ? `<text class="name" x="${x}" y="${y}" text-anchor="middle">${esc(name)}</text>` : ""}`;
  });
  const every = Math.ceil((narrow ? 48 : 40) / dx);
  for (let i = first; i <= last; i++) {
    const v = data[i], x = X(i), y = Y(v.tok_s), w = Math.max(dx, 8);
    if ((last - i) % every === 0) s += `<text x="${x}" y="${bottom + 22}" text-anchor="middle">${pr(v)}</text>`;
    s += `<g class="hit ${v.backend}" data-i="${i}" tabindex="${i === selected ? 0 : -1}" role="button" aria-label="${esc(`${pr(v)}, ${v.title}, ${fix(v.tok_s)} tokens per second`)}">
      <line class="guide" x1="${x}" x2="${x}" y1="${y}" y2="${bottom}"/>`;
    if (range !== "all" && v.samples.length) s += `<line class="whisker" x1="${x}" x2="${x}" y1="${Y(clip(Math.max(...v.samples)))}" y2="${Y(clip(Math.min(...v.samples)))}"/>`;
    s += `<circle class="dot${v.reviewed ? "" : " open"}" cx="${x}" cy="${y}" r="${narrow ? 4 : 5}"/>`;
    if (v.milestone && !narrow) s += `<circle class="ring-mark" cx="${x}" cy="${y}" r="7.5"/>`;
    s += `<circle class="focus" cx="${x}" cy="${y}" r="11"/><rect x="${x - w / 2}" y="${top - 20}" width="${w}" height="${bottom - top + 20}" fill="transparent"/></g>`;
  }
  view.innerHTML = `<svg viewBox="0 0 ${W} ${H}" height="${H}" role="group" aria-label="Tokens per second by version. Use the arrow keys to move between versions.">${s}</svg>`;
  const tip = $("#tip"), hide = () => { tip.hidden = true; };
  $$(".hit").forEach(h => {
    const i = +h.dataset.i, v = data[i];
    const show = () => {
      tip.innerHTML = `<b>${fix(v.tok_s)} tok/s</b>${pr(v)}, ${esc(v.title)}${v.samples.length > 1 ? `<br>Range ${fix(Math.min(...v.samples))} to ${fix(Math.max(...v.samples))}` : ""}`;
      tip.hidden = false;
      const box = view.getBoundingClientRect();
      tip.style.left = Math.max(8, Math.min(innerWidth - tip.offsetWidth - 8, box.left + X(i) - tip.offsetWidth / 2)) + "px";
      tip.style.top = box.top + Y(v.tok_s) + 18 + "px";
    };
    h.onpointerenter = e => { if (e.pointerType === "mouse") show(); };
    h.onpointerleave = h.onblur = hide;
    h.onclick = () => { detail(i); hide(); };
    h.onkeydown = e => {
      const next = {ArrowRight: Math.min(i + 1, last), ArrowLeft: Math.max(i - 1, first), Home: first, End: last, Enter: i, " ": i}[e.key];
      if (next === undefined) return;
      e.preventDefault(); detail(next);
      $$(".hit").forEach(o => o.setAttribute("tabindex", +o.dataset.i === next ? 0 : -1));
      $(`.hit[data-i="${next}"]`).focus();
    };
  });
  const has = b => shown.some(v => v.backend === b);
  $("#legend").innerHTML = (has("cpu") ? '<span><i style="background:var(--cpu)"></i>CPU and Vulkan</span>' : "") + (has("gpu") ? '<span><i style="background:var(--gpu)"></i>Native Intel GPU</span>' : "") +
    (narrow ? "" : '<span><i class="ring"></i>Milestone</span>') + (range === "all" ? "" : '<span><i class="range"></i>Range of trials</span>') + (shown.some(v => !v.reviewed) ? "<span>Hollow point: not reviewed</span>" : "");
  $("#hint").textContent = range === "all" ? "Select a version to see what changed. Versions are in the order they were measured. The dashed line marks a change of test protocol." : "The vertical scale does not start at zero, to make small differences visible. Trial ranges that go beyond it are cut off. Point to a version to see its full range.";
  if (selected < first) selected = last;
  detail(selected);
}

const mid = a => { const s = [...a].sort((x, y) => x - y), h = s.length >> 1; return s.length % 2 ? s[h] : (s[h - 1] + s[h]) / 2; };

// Horizontal bars from zero. Every value is printed, so the chart also works without hover.
function bars(title, hint, items, digits = 1) {
  const top = Math.max(...items.map(i => Math.max(i.value, ...(i.samples || [])))), at = x => (x / top * 100).toFixed(2) + "%";
  return `<figure><figcaption><b>${esc(title)}</b> <span>${esc(hint)}</span></figcaption>${items.map(i => `<div class="row"><span>${i.label}</span><span class="track" aria-hidden="true"><i class="${i.old ? "old" : ""}" style="width:${at(i.value)}"></i>${i.samples ? `<u style="left:${at(Math.min(...i.samples))};width:${at(Math.max(...i.samples) - Math.min(...i.samples))}"></u>` : ""}</span><b>${fix(i.value, digits)}</b></div>`).join("")}</figure>`;
}

function comparison(i) {
  const v = data[i], arms = [...v.panel].sort((a, b) => b.tok_s - a.tok_s);
  const count = Math.max(...arms.map(a => a.samples.length)), same = arms.every(a => a.samples.length === count);
  const all = arms.flatMap(a => a.samples), step = niceStep(Math.max(...all) - Math.min(...all) || 1);
  const min = Math.floor(Math.min(...all) / step) * step, max = Math.max(min + step, Math.ceil(Math.max(...all) / step) * step);
  const at = x => ((x - min) / (max - min) * 100).toFixed(2) + "%";
  $("#compare-note").textContent = `${v.title}, ${day(v.date)}. ${v.note}${controlText(v)}`;
  const ticks = [];
  for (let k = 0; min + k * step <= max + step / 100; k++) ticks.push(min + k * step);
  $("#compare-plot").innerHTML = `<div class="dots">${arms.map(a => `<div class="row"><span><code>${esc(a.arm)}</code></span><span class="track" aria-hidden="true">${ticks.map(t => `<s style="left:${at(t)}"></s>`).join("")}${a.samples.map(x => `<i style="left:${at(x)}" title="${fix(x)} tok/s"></i>`).join("")}<u class="${a.arm === v.arm ? "" : "old"}" style="left:${at(a.tok_s)}"></u></span><b>${fix(a.tok_s)}</b></div>`).join("")}
    <div class="row axis" aria-hidden="true"><span></span><span class="track">${ticks.map(t => `<em style="left:${at(t)}">${fix(t, step < 1 ? 1 : 0)}</em>`).join("")}</span><b></b></div></div>
    <p class="hint">Tokens per second in the short test. Each light dot is one trial and the vertical bar is the median. The green bar is the version in the speed chart. The scale does not start at zero. Every version uses its last session only.</p>`;
  $("#compare").innerHTML = table(["Configuration", "Median", "Verification, ms per block", ...(same ? Array.from({length: count}, (_, k) => `Trial ${k + 1}`) : [])],
    arms.map(a => `<tr class="${a.arm === v.arm ? "chosen" : ""}"><td><code>${esc(a.arm)}</code></td><td>${fix(a.tok_s, 3)}</td><td>${a.verify_ms ? fix(a.verify_ms) : ""}</td>${same ? a.samples.map(x => `<td>${fix(x)}</td>`).join("") : ""}</tr>`));
}

function comparisons() {
  const usable = data.map((v, i) => i).filter(i => data[i].panel?.length > 1).reverse(), pick = $("#compare-pick");
  $("#comparisons").hidden = !usable.length;
  if (!usable.length) return;
  pick.innerHTML = usable.map(i => `<option value="${i}">${pr(data[i])}, ${esc(data[i].title)}</option>`).join("");
  pick.onchange = () => comparison(+pick.value);
  comparison(usable[0]);
}

// Small line charts by version, from zero. A point is [value, lowest trial, highest trial] or null.
function lines(target, sets, versions) {
  target.innerHTML = sets.map(([name, unit]) => `<figure><figcaption><b>${name}</b> <span>${unit}</span></figcaption><div></div></figure>`).join("");
  const tip = $("#tip");
  sets.forEach(([name, unit, get, digits], k) => {
    const view = target.querySelectorAll("figure > div")[k], points = versions.map(v => [v, get(v)]).filter(p => p[1]);
    if (!points.length) { view.textContent = "Not measured"; return; }
    const few = points.length <= 6, last = points.length - 1, side = few ? 44 : 0;
    const W = view.clientWidth || 320, H = 170, left = 30, right = few ? 0 : 40, high = Math.max(...points.map(p => p[1][2])), step = niceStep(high), max = Math.ceil(high / step) * step;
    const X = i => last ? left + side + i * (W - left - right - 2 * side) / last : (left + W - right) / 2, Y = y => 140 - y / max * 125, value = i => points[i][1][0];
    let s = "";
    for (let t = 0; t <= max + step / 100; t += step) s += `<line class="grid" x1="${left}" x2="${W - right}" y1="${Y(t)}" y2="${Y(t)}"/><text x="${left - 6}" y="${Y(t) + 4}" text-anchor="end">${fix(t, 0)}</text>`;
    s += `<polyline class="line gpu" points="${points.map((p, i) => `${X(i)},${Y(value(i))}`).join(" ")}"/>`;
    // With few versions, every point has its value and name.
    points.forEach(([v, [, low, top]], i) => {
      if (!few && i !== last) return;
      s += `<line class="whisker gpu" x1="${X(i)}" x2="${X(i)}" y1="${Y(top)}" y2="${Y(low)}"/><circle class="dot gpu" r="4.5" cx="${X(i)}" cy="${Y(value(i))}"/>` +
        (few ? `<text class="value" x="${X(i)}" y="${Y(value(i)) + 22}" text-anchor="middle">${fix(value(i), digits)}</text>` : `<text class="value" x="${X(i) + 8}" y="${Y(value(i)) + 5}">${fix(value(i), digits)}</text>`);
    });
    (few ? points.map((_, i) => i) : [0, last]).forEach(i => { s += `<text x="${X(i)}" y="162" text-anchor="${few ? "middle" : i ? "end" : "start"}">${pr(points[i][0])}</text>`; });
    s += '<circle class="dot gpu mark" r="5" visibility="hidden"/>';
    view.innerHTML = `<svg viewBox="0 0 ${W} ${H}" height="${H}" role="img" aria-label="${name}, ${unit}: from ${fix(value(0), digits)} in ${pr(points[0][0])} to ${fix(value(last), digits)} in ${pr(points[last][0])}">${s}</svg>`;
    const mark = view.querySelector(".mark");
    view.onpointermove = e => {
      const box = view.getBoundingClientRect(), i = Math.max(0, Math.min(last, Math.round((e.clientX - box.left - X(0)) / (last ? X(1) - X(0) : 1)))), [v, [y, low, top]] = points[i];
      mark.setAttribute("cx", X(i)); mark.setAttribute("cy", Y(y)); mark.setAttribute("visibility", "visible");
      tip.innerHTML = `<b>${fix(y, digits)} ${unit.split(",")[0]}</b>${pr(v)}${v.title ? `, ${esc(v.title)}` : ""}${top > low ? `<br>Range ${fix(low, digits)} to ${fix(top, digits)}` : ""}`; tip.hidden = false;
      tip.style.left = Math.max(8, Math.min(innerWidth - tip.offsetWidth - 8, box.left + X(i) - tip.offsetWidth / 2)) + "px";
      tip.style.top = box.top + Y(y) + 16 + "px";
    };
    view.onpointerleave = () => { tip.hidden = true; mark.setAttribute("visibility", "hidden"); };
  });
}

function trends() {
  const one = y => y ? [y, y, y] : null, all = a => [mid(a), Math.min(...a), Math.max(...a)];
  lines($("#trends"), [["GPU verification", "ms per block", v => one(v.verify_ms), 1],
    ["MTP proposals", "ms per block", v => one(v.phases_ms && v.speculation?.blocks ? v.phases_ms.draft / v.speculation.blocks : 0), 1],
    ["Peak system memory", "GB", v => one(v.memory_bytes?.peak_use / 1e9), 1]], data);
  if (longRuns.length) lines($("#long-lines"), [["Generating 256 tokens", "tok/s, higher is better", r => all(r.decode_tok_s), 2],
    ["Reading the prompt", "tok/s, higher is better", r => all(r.prefill_tok_s), 1],
    ["Wait for the first token", "seconds, lower is better", r => all(r.first_token_s), 1],
    ["Whole test", "seconds, lower is better", r => all(r.total_s), 1]], longRuns);
}

function engineSizes(sizes) {
  if (!sizes) return;
  $("#size-link").href = sizes.url;
  $("#size-own-link").href = sizes.bytespec_url;
  $("#size-own-link").textContent = `the long test of #${sizes.bytespec_pr}`;
  const cells = values => (values || [null, null, null]).map((x, i) => `<td>${x == null ? '<span class="none">–</span>' : fix(x, i === 1 && x < 10 ? 2 : 1)}</td>`).join("");
  $("#engine-sizes").innerHTML = table(["Test", "ByteSpec: prompt, tok/s", "First token, s", "Generation, tok/s", "Processor: prompt, tok/s", "First token, s", "Generation, tok/s", "Vulkan: prompt, tok/s", "First token, s", "Generation, tok/s"],
    sizes.rows.map(r => `<tr><td>${esc(r.test)}</td>${cells(r.bytespec)}${cells(r.processor)}${cells(r.vulkan)}</tr>`));
  $("#engine-agreement").innerHTML = table(["Program", "Same choice as ByteSpec", "Share"],
    sizes.agreement.map(a => `<tr><td>${esc(a.name)}</td><td>${a.same} of ${a.of}</td><td>${fix(a.same / a.of * 100, 1)}%</td></tr>`));
}

function engines(others, runs) {
  const long = runs.at(-1), short = data.at(-1), serial = data.filter(v => v.arm === "fp16" && !v.speculation).at(-1);
  $("#engines").hidden = !others.length || !long;
  if ($("#engines").hidden) return;
  const link = o => `<a href="${o.url}">${esc(o.name)}</a>`;
  const chart = (title, hint, value, get, digits) => bars(title, hint,
    [{label: value[0], value: value[1]}, ...others.map(o => ({label: link(o), value: o[get], old: true}))].sort((a, b) => hint.includes("lower") ? a.value - b.value : b.value - a.value), digits);
  $("#engine-bars").innerHTML = [
    chart("Long test, generating 256 tokens", "tok/s, higher is better", [`ByteSpec #${long.pr}`, mid(long.decode_tok_s)], "long_decode_tok_s", 1),
    chart("Long test, reading the prompt", "tok/s, higher is better", [`ByteSpec #${long.pr}`, mid(long.prefill_tok_s)], "long_prompt_tok_s", 1),
    chart("Long test, wait for the first token", "seconds, lower is better", [`ByteSpec #${long.pr}`, mid(long.first_token_s)], "first_token_s", 1),
    chart("Short test, generating 64 tokens", "tok/s, higher is better", [`ByteSpec ${pr(short)}`, short.tok_s], "decode_tok_s", 1)].join("");
  const row = (name, own, get) => `<tr><td>${name}</td>${[own, ...others.map(get)].map(x => `<td>${x ? fix(x, 1) : '<span class="none">not measured</span>'}</td>`).join("")}</tr>`;
  $("#engine-serial").innerHTML = table(["tok/s", "ByteSpec", ...others.map(link)], [
    row(`Generating 64 tokens without the draft model${serial ? ` (ByteSpec ${pr(serial)})` : ""}`, serial && serial.tok_s, o => o.serial_tok_s)]);
  $("#engine-settings").textContent = others.map(o => `${o.name}: ${o.settings}`).join(". ") + ".";
  const mark = x => x ? `<td class="yes"><span aria-hidden="true">✓</span><span class="sr">yes</span></td>` : `<td class="no"><span aria-hidden="true">✗</span><span class="sr">no</span></td>`;
  $("#engine-features").innerHTML = table(["Feature", "ByteSpec", "llama.cpp, Vulkan", "llama.cpp, processor"],
    FEATURES.map(([name, ...has]) => !has.length ? `<tr class="group"><th colspan="4" scope="colgroup">${name}</th></tr>` : `<tr><td>${name}</td>${has.map(mark).join("")}</tr>`));
}

function costs() {
  const timed = data.filter(v => v.phases_ms), v = timed.at(-1), old = timed.at(-2);
  if (!v) { $("#costs").hidden = true; return; }
  const sum = p => Object.values(p).reduce((a, b) => a + b, 0), total = sum(v.phases_ms), s = v.speculation;
  $("#cost-note").textContent = `Mean of the two central trials by duration. ${pr(v)} accepted ${s.accepted} of ${s.proposals} proposals in ${s.blocks} blocks.` + (old ? ` ${pr(old)} comes from a different session, so GPU frequency also affects the difference.` : "");
  const keys = Object.keys(PHASES).sort((a, b) => v.phases_ms[b] - v.phases_ms[a]);
  const row = (n, p, q, c = "") => `<tr class="${c}"><td>${n}</td>${old ? `<td>${fix(q)}</td>` : ""}<td>${fix(p)}</td><td>${fix(p / 64, 3)}</td><td>${fix(p / total * 100, 1)}%</td>${bar(p / total)}</tr>`;
  $("#phases").innerHTML = table(["Phase", ...(old ? [`${pr(old)}, ms`] : []), `${pr(v)}, ms`, "ms per token", "Share of total", "Share, as a bar"],
    [...keys.map(k => row(PHASES[k], v.phases_ms[k], old?.phases_ms[k])), row("Total", total, old && sum(old.phases_ms), "chosen")], [old ? 5 : 4]);
  const k = v.kernels_ms, before = old?.kernels_ms?.forward;
  if (!k?.forward) { $("#kernels").textContent = "No kernel profile was recorded for this version."; return; }
  const names = Object.keys(k.forward).sort((a, b) => k.forward[b] - k.forward[a]), top = k.forward[names[0]];
  const head = ["Kernel", ...(before ? [`${pr(old)}, ms`] : []), `${pr(v)}, ms`, ...(k.reverse ? ["Reverse order, ms"] : []), "Compared with the slowest"];
  const line = n => `<tr><td><code>${esc(n)}</code></td>${before ? `<td>${n in before ? fix(before[n], 3) : ""}</td>` : ""}<td>${fix(k.forward[n], 3)}</td>${k.reverse ? `<td>${n in k.reverse ? fix(k.reverse[n], 3) : ""}</td>` : ""}${bar(k.forward[n] / top)}</tr>`;
  $("#kernels").innerHTML = table(head, names.slice(0, 10).map(line), [head.length - 1]) + (names.length > 10 ? `<details><summary>${names.length - 10} more kernels</summary>${table(head, names.slice(10).map(line), [head.length - 1])}</details>` : "");
}

function memory() {
  const v = data.filter(v => v.memory_bytes?.peak_use).at(-1);
  if (!v) { $("#memory").hidden = true; return; }
  const m = v.memory_bytes, parts = [["Model weights, packed for the GPU", m.target_weights], ["MTP weights", m.draft_weights],
    ["Extra weight copies for faster kernels", m.signed_copies]].filter(p => p[1]);
  const newest = v === data.at(-1) ? "" : " Newer runs did not record memory.";
  $("#memory-note").textContent = `From the session for ${pr(v)}.${newest} The first rows are the sizes of the packed weights. Peak system use is measured separately: it is the largest drop in available system memory during the session, so it also covers model state, buffers, the host process and anything else that ran at the time.`;
  const top = Math.max(m.peak_use, ...parts.map(p => p[1]));
  const row = (n, b, c = "") => `<tr class="${c}"><td>${n}</td><td>${fix(b / 1e9)}</td>${bar(b / top)}</tr>`;
  $("#memory-table").innerHTML = table(["Item", "GB", "Compared with peak use"], [...parts.map(p => row(...p)), row("Peak system use", m.peak_use, "chosen")], [2]);
}

function log() {
  const rows = data.map((v, i) => `<tr data-milestone="${!!v.milestone}"><td>${day(v.date)}<br><span class="sub">${time(v.date)}</span></td><td class="left">${v.code ? `<a href="${v.code}">${pr(v)}</a>` : ""}</td>
    <td class="text"><button type="button" data-jump="${i}">${esc(v.title)}</button>${v.reviewed ? "" : '<span class="tag">Not reviewed</span>'}<small>${esc(v.note)}${controlText(v)}</small></td>
    <td><b>${fix(v.tok_s)}</b></td><td>${v.memory_bytes?.peak_use ? fix(v.memory_bytes.peak_use / 1e9, 1) : ""}</td><td class="left">${esc(v.protocol)}${trials(v) ? ", " + trials(v) : ""}<br>${v.runs.map(r => `<a href="${r.url}">${r.id}</a>${r.private ? " (private)" : ""}`).join("<br>")}</td></tr>`).reverse();
  $("#log").innerHTML = table(["Date, UTC", "PR", "Change", "tok/s", "Peak memory, GB", "Test and run"], rows, [1, 2, 5]);
}

function longTests(runs) {
  $("#long-test").hidden = !runs.length;
  if (!runs.length) return;
  const parts = runs.filter(r => r.section_tok_s), top = Math.max(...parts.flatMap(r => r.section_tok_s));
  $("#long-parts").innerHTML = `<div class="columns">${[0, 1, 2, 3].map(k => `<div><div class="pair">${parts.map((r, i) => `<span><b>${fix(r.section_tok_s[k], 1)}</b><i class="${i < parts.length - 1 ? "old" : ""}" style="height:${(r.section_tok_s[k] / top * 120).toFixed(1)}px"></i><small>#${r.pr}</small></span>`).join("")}</div><p>Part ${k + 1}</p></div>`).join("")}</div>`;
  $("#long").innerHTML = table(["Date", "PR", "Configuration", "Prompt, tok/s", "Wait for first token, s", "Generation, tok/s", "Whole test, s", "Proposals accepted", "Trials", "Log"], runs.map(r => `<tr><td>${day(r.date)}</td><td class="left"><a href="${r.code}">#${r.pr}</a></td><td class="left"><code>${esc(r.configuration)}</code></td>
    <td>${fix(mid(r.prefill_tok_s), 1)}</td><td><b>${fix(mid(r.first_token_s), 1)}</b></td><td><b>${fix(mid(r.decode_tok_s))}</b></td><td>${fix(mid(r.total_s), 1)}</td><td>${r.accepted} of ${r.proposals}</td><td>${r.decode_tok_s.length}</td><td><a href="${r.url}">Private</a></td></tr>`), [1, 2]);
}

function milestones() {
  const rows = data.map((v, i) => v.milestone ? `<li><div><b>${fix(v.tok_s)}</b><em>tok/s</em><span class="sub">${pr(v)}, ${day(v.date)}</span></div>
    <div><h3><button type="button" data-jump="${i}">${esc(v.milestone)}</button></h3><p>${esc(v.title === v.milestone ? "" : v.title + ". ")}${esc(v.note)}</p></div></li>` : "").reverse();
  $("#milestones").hidden = !rows.some(Boolean);
  $("#milestone-list").innerHTML = rows.join("");
}

function setRange(value) {
  range = value;
  $$("[data-range]").forEach(b => b.setAttribute("aria-pressed", b.dataset.range === value));
  chart();
}

// Each page is a [data-page] element. The address holds the id of a page, or of something inside it.
function route() {
  const pages = $$("[data-page]"), target = document.getElementById(location.hash.slice(1)), page = target?.closest("[data-page]") || pages[0];
  pages.forEach(p => { p.hidden = p !== page; });
  $$("nav a").forEach(a => a.hash === "#" + page.id ? a.setAttribute("aria-current", "page") : a.removeAttribute("aria-current"));
  document.title = `${page.querySelector("h1").textContent} | ByteSpec`;
  $("#tip").hidden = true;
  // Charts need the width of a visible page.
  chart(); trends();
  if (target && target !== page) target.scrollIntoView(); else scrollTo(0, 0);
}

function exportCSV() {
  const rows = [["PR", "Date", "tok/s", "ms/token", "Peak memory, bytes", "Change", "Note", "Protocol", "Trials", "Reviewed", "Runs"],
    ...data.map(v => [v.pr ?? "", v.date, v.tok_s, 1000 / v.tok_s, v.memory_bytes?.peak_use ?? "", v.title, v.note, v.protocol, v.samples.join(" "), v.reviewed, v.runs.map(r => r.url).join(" ")])];
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([rows.map(r => r.map(c => `"${String(c).replaceAll('"', '""')}"`).join(",")).join("\r\n")], {type: "text/csv"}));
  a.download = "bytespec-versions.csv"; a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 5000);
}

fetch("data.json").then(r => { if (!r.ok) throw Error(r.status); return r.json(); }).then(json => {
  data = json.versions; longRuns = json.long_runs; selected = data.length - 1;
  $("#report").hidden = false;
  stats(); comparisons(); costs(); memory(); longTests(json.long_runs); engines(json.other_engines, json.long_runs); engineSizes(json.engine_sizes); milestones(); log();
  $$("[data-jump]").forEach(b => b.onclick = () => { selected = +b.dataset.jump; setRange("all"); if (location.hash === "#progress") route(); else location.hash = "progress"; });
  $$("[data-range]").forEach(b => b.onclick = () => setRange(b.dataset.range));
  $$("[data-log]").forEach(b => b.onclick = () => {
    $$("[data-log]").forEach(o => o.setAttribute("aria-pressed", o === b));
    $$("#log tbody tr").forEach(r => r.hidden = b.dataset.log === "milestones" && r.dataset.milestone !== "true");
  });
  $("#export").onclick = exportCSV;
  addEventListener("hashchange", route);
  route();
  $$(".scroll").forEach(e => { e.tabIndex = 0; e.setAttribute("role", "region"); e.setAttribute("aria-label", `Table: ${e.closest(".card").querySelector("h2").textContent}`); });
  let width = $("#report").clientWidth;
  new ResizeObserver(() => { const w = $("#report").clientWidth; if (w !== width) { width = w; chart(); trends(); } }).observe($("#report"));
}).catch(() => { $("#error").hidden = false; });
