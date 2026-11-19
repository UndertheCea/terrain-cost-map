"use strict";
const D = JSON.parse(document.getElementById("data").textContent);
const W = D.w, H = D.h, N = D.terms.length, P = W * H;
const $ = (id) => document.getElementById(id);
function bytes(b64) { const s = atob(b64), a = new Uint8Array(s.length); for (let i = 0; i < s.length; i++) a[i] = s.charCodeAt(i); return a; }
function field(o) { const q = bytes(o.q), v = new Float32Array(q.length), k = (o.hi - o.lo) / 255; for (let i = 0; i < q.length; i++) v[i] = o.lo + q[i] * k; return v; }
const terms = D.terms.map((t) => Object.assign({}, t, { v: field(t), m: Math.max(Math.abs(t.lo), Math.abs(t.hi), 1e-9) }));
const inp = {}; for (const k in D.inputs) inp[k] = field(D.inputs[k]);
const shade = bytes(D.shade), obst = bytes(D.obstacle);
const on = new Array(N).fill(true);
const darkQ = matchMedia("(prefers-color-scheme: dark)");
const isDark = () => document.documentElement.dataset.theme === "dark" || (document.documentElement.dataset.theme !== "light" && darkQ.matches);
const fmt = (x, d = 2) => (Math.abs(x) < 0.5 * Math.pow(10, -d) ? 0 : x).toFixed(d);
const signed = (x) => { const r = Math.round(x * 100) / 100; return (r > 0 ? "+" : r < 0 ? "−" : "") + Math.abs(r).toFixed(2); };
const anyNeg = terms.some((t) => t.lo < 0) || D.base < 0;

// Lead text, notes, ramps
const c = D.count;
$("lead").textContent = `cost = clamp(${D.base} + the ticked terms, 0, 1). ${c.functions} functions (of at most ${D.max_functions}) in ${c.terms} terms: ` +
  Object.entries(c.by_name).map(([k, v]) => `${k} ×${v}`).join(", ") + `. Maps here are ${fmt(D.px_m, 2)} m block means.`;
$("notes").textContent = D.notes || "(none)";
function ramp(id, lut) { const cv = $(id), x = cv.getContext("2d"), im = x.createImageData(256, 1);
  for (let i = 0; i < 256; i++) { im.data.set([lut[3 * i], lut[3 * i + 1], lut[3 * i + 2], 255], 4 * i); } x.putImageData(im, 0, 0); }

// Main map
const main = $("main"); main.width = W; main.height = H;
const mctx = main.getContext("2d"), mimg = mctx.createImageData(W, H), total = new Float32Array(P);
function draw() {
  total.fill(D.base);
  for (let j = 0; j < N; j++) if (on[j]) { const v = terms[j].v; for (let i = 0; i < P; i++) total[i] += v[i]; }
  const L = D.lut_cost, p = mimg.data, sh = $("shadeBox").checked, ob = $("obsBox").checked;
  let s = 0, n = 0;
  for (let i = 0; i < P; i++) {
    const cost = Math.min(1, Math.max(0, total[i])), k = Math.round(cost * 255) * 3, m = sh ? 0.55 + 0.45 * shade[i] / 255 : 1;
    if (!obst[i]) { s += cost; n++; }
    if (ob && obst[i]) p.set([26, 26, 26, 255], 4 * i); else p.set([L[k] * m, L[k + 1] * m, L[k + 2] * m, 255], 4 * i);
  }
  mctx.putImageData(mimg, 0, 0);
  const k = on.filter(Boolean).length;
  $("mainCap").textContent = `${k} of ${N} terms ticked. Mean cost on free ground ${fmt(s / Math.max(n, 1))}.`;
  if (here !== null) readout(here);
}

// Pointer readout
const rows = $("rows"), rowEls = [];
function addRow(name) {
  const r = document.createElement("div"); r.className = "row";
  const nm = document.createElement("span"); nm.className = "name"; nm.textContent = name;
  const val = document.createElement("span"); val.className = "val";
  const tr = document.createElement("div"); tr.className = "track";
  const z = document.createElement("div"); z.className = "zero"; z.style.left = anyNeg ? "50%" : "0";
  const b = document.createElement("div"); b.className = "bar";
  tr.append(z, b); r.append(nm, val, tr); rows.append(r); rowEls.push({ val, b, name: nm });
}
addRow("base");
terms.forEach((t) => addRow(t.label));
let here = null;
function readout(i) {
  here = i;
  const x = ((i % W) + 0.5) * D.px_m, y = (Math.floor(i / W) + 0.5) * D.px_m;
  $("where").textContent = `x ${fmt(x, 1)} m, y ${fmt(y, 1)} m · slope ${fmt(inp.slope[i], 1)}° · height ${fmt(inp.height[i])} m · ` +
    `clearance ${fmt(inp.clearance[i])} m${obst[i] ? " · obstacle cell" : ""}`;
  const vals = [D.base].concat(terms.map((t) => t.v[i]));
  const scale = Math.max(0.05, ...vals.map(Math.abs));
  let sum = 0;
  vals.forEach((v, j) => {
    const live = j === 0 || on[j - 1]; if (live) sum += v;
    const e = rowEls[j], w = (Math.abs(v) / scale) * (anyNeg ? 50 : 100);
    e.val.textContent = signed(v); e.val.style.color = live ? "" : "var(--muted)";
    e.b.className = "bar " + (v >= 0 ? "up" : "down") + (live ? "" : " offbar");
    e.b.style.width = w + "%"; e.b.style.left = v >= 0 ? (anyNeg ? "50%" : "0") : (anyNeg ? 50 - w : 0) + "%";
  });
  $("sumRaw").textContent = signed(sum);
  $("cost").textContent = fmt(Math.min(1, Math.max(0, sum)));
  const ring = $("ring"); ring.style.left = ((i % W) + 0.5) / W * 100 + "%"; ring.style.top = (Math.floor(i / W) + 0.5) / H * 100 + "%";
}
function track(cv) {
  cv.addEventListener("pointermove", (ev) => {
    const r = cv.getBoundingClientRect();
    const col = Math.min(W - 1, Math.max(0, Math.floor((ev.clientX - r.left) / r.width * W)));
    const row = Math.min(H - 1, Math.max(0, Math.floor((ev.clientY - r.top) / r.height * H)));
    readout(row * W + col);
  });
}
track(main);

// One row per term
const meanScale = Math.max(1e-9, ...terms.map((t) => Math.abs(t.stats.free)));
const thumbs = [], boxes = [];
terms.forEach((t, j) => {
  const row = document.createElement("div"); row.className = "term";
  const box = document.createElement("input"); box.type = "checkbox"; box.checked = true; box.setAttribute("aria-label", "tick " + t.label);
  box.addEventListener("change", () => { on[j] = box.checked; syncSlider(); draw(); }); boxes.push(box);
  const tw = document.createElement("div"); const cv = document.createElement("canvas"); cv.width = W; cv.height = H; track(cv); thumbs.push(cv);
  const sc = document.createElement("div"); sc.className = "scale"; sc.textContent = `scale ±${fmt(t.m)}`; tw.append(cv, sc);
  const text = document.createElement("div");
  const h = document.createElement("div"); h.style.fontWeight = "600"; h.textContent = t.label;
  const why = document.createElement("div"); why.className = "why"; why.textContent = t.why || "";
  const f = document.createElement("div"); f.className = "formula"; f.textContent = t.formula;
  const only = document.createElement("button"); only.textContent = "show only this";
  only.addEventListener("click", () => { on.fill(false); on[j] = true; boxes.forEach((b, k) => (b.checked = on[k])); syncSlider(); draw(); });
  text.append(h, why, f, only);
  const mb = document.createElement("div"); mb.className = "meanbox";
  const lab = document.createElement("div"); lab.className = "nums"; lab.innerHTML = "mean on free ground <b></b>"; lab.querySelector("b").textContent = signed(t.stats.free);
  const tr = document.createElement("div"); tr.className = "track"; tr.style.margin = "4px 0 6px";
  const z = document.createElement("div"); z.className = "zero"; z.style.left = anyNeg ? "50%" : "0";
  const b = document.createElement("div"); const w = Math.abs(t.stats.free) / meanScale * (anyNeg ? 50 : 100);
  b.className = "bar " + (t.stats.free >= 0 ? "up" : "down"); b.style.width = w + "%";
  b.style.left = t.stats.free >= 0 ? (anyNeg ? "50%" : "0") : (anyNeg ? 50 - w : 0) + "%"; tr.append(z, b);
  const nums = document.createElement("div"); nums.className = "nums";
  nums.textContent = `flat (<${D.flat_deg}°) ${signed(t.stats.flat)} · steep (≥${D.steep_deg}°) ${signed(t.stats.steep)} · range ${signed(t.stats.min)} to ${signed(t.stats.max)}`;
  mb.append(lab, tr, nums);
  row.append(box, tw, text, mb); $("terms").append(row);
});
function drawThumbs() {
  const L = isDark() ? D.div_dark : D.div_light, obc = isDark() ? [0, 0, 0] : [40, 40, 40];
  terms.forEach((t, j) => {
    const x = thumbs[j].getContext("2d"), im = x.createImageData(W, H), p = im.data;
    for (let i = 0; i < P; i++) {
      if (obst[i]) { p.set([obc[0], obc[1], obc[2], 255], 4 * i); continue; }
      const k = Math.round(Math.min(1, Math.max(-1, t.v[i] / t.m)) * 127.5 + 127.5) * 3;
      p.set([L[k], L[k + 1], L[k + 2], 255], 4 * i);
    }
    x.putImageData(im, 0, 0);
  });
  ramp("divRamp", L);
}

// Controls
const upto = $("upto"); upto.max = N; upto.value = N;
function syncSlider() {
  const k = on.filter(Boolean).length, prefix = on.every((v, j) => v === j < k);
  if (prefix) upto.value = k; $("uptoOut").textContent = prefix ? String(k) : "(custom)";
}
upto.addEventListener("input", () => { const k = +upto.value; for (let j = 0; j < N; j++) on[j] = j < k; boxes.forEach((b, j) => (b.checked = on[j])); syncSlider(); draw(); });
$("all").addEventListener("click", () => { on.fill(true); boxes.forEach((b) => (b.checked = true)); syncSlider(); draw(); });
$("none").addEventListener("click", () => { on.fill(false); boxes.forEach((b) => (b.checked = false)); syncSlider(); draw(); });
$("shadeBox").addEventListener("change", draw); $("obsBox").addEventListener("change", draw);
darkQ.addEventListener("change", drawThumbs);

ramp("costRamp", D.lut_cost);
// Start the readout on the free cell nearest the centre
let start = Math.floor(H / 2) * W + Math.floor(W / 2), best = Infinity;
for (let i = 0; i < P; i++) { if (obst[i]) continue; const d = (i % W - W / 2) ** 2 + (Math.floor(i / W) - H / 2) ** 2; if (d < best) { best = d; start = i; } }
syncSlider(); drawThumbs(); here = start; draw();
