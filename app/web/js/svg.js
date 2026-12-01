// Hand-written SVG chart toolkit. Every chart is wrapped by figure(): title, unit and a one-line caption.
const NS = "http://www.w3.org/2000/svg";
export const L = 105, W = 68;
export const CAT = ["var(--c1)", "var(--c2)", "var(--c3)", "var(--c4)", "var(--c5)", "var(--c6)", "var(--c7)", "var(--c8)"];

export function s(tag, attrs = {}, kids = []) {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) if (v !== undefined && v !== null) e.setAttribute(k, v);
  for (const k of [].concat(kids)) if (k !== null && k !== undefined) e.append(k instanceof Node ? k : document.createTextNode(String(k)));
  return e;
}
export function h(tag, attrs = {}, kids = []) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v === undefined || v === null || v === false) continue;
    if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
    else if (k === "html") e.innerHTML = v;
    else e.setAttribute(k, v === true ? "" : v);
  }
  for (const k of [].concat(kids)) if (k !== null && k !== undefined && k !== false) e.append(k instanceof Node ? k : document.createTextNode(String(k)));
  return e;
}
export const tip = (t) => s("title", {}, t);
// a row of meta items: each item is its own flex child (strings wrapped in spans, nulls dropped)
export const metaRow = (items, cls = "row small muted") => h("div", { class: cls }, items.filter((x) => x !== null && x !== undefined && x !== false)
  .map((x) => (x instanceof Node ? x : h("span", {}, String(x)))));
export const fmt = (v, d = 3) => (v === null || v === undefined || Number.isNaN(v)) ? "–" : Number(v).toFixed(d);
export const sgn = (v, d = 3) => (v === null || v === undefined) ? "–" : (v >= 0 ? "+" : "−") + Math.abs(v).toFixed(d);
export const pct = (v) => (v === null || v === undefined) ? "–" : `${Math.round(v)}`;
export function scale(d0, d1, r0, r1) { const k = (r1 - r0) / ((d1 - d0) || 1); const f = (v) => r0 + (v - d0) * k; f.inv = (p) => d0 + (p - r0) / k; return f; }
export function ticks(lo, hi, n = 5) {
  const span = hi - lo || 1, step0 = span / n, mag = 10 ** Math.floor(Math.log10(step0));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((x) => span / x <= n) || step0;
  const out = []; for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9; v += step) out.push(+v.toFixed(10)); return out;
}

export function figure(title, unit, caption, body, extra) {
  const id = "c" + Math.random().toString(36).slice(2, 8);
  if (body instanceof SVGElement) { body.setAttribute("role", "img"); body.setAttribute("aria-labelledby", id); body.prepend(s("title", {}, `${title} (${unit})`)); }
  return h("figure", { class: "chart" }, [h("h3", { id }, title), h("div", { class: "unit" }, unit), extra || null, body,
    h("figcaption", {}, caption)]);
}
export function legend(items) {
  return h("div", { class: "legend" }, items.map(([c, t]) => h("span", {}, [h("i", { style: `background:${c}` }), t])));
}

// ------------------------------------------------------------------------------------------------ axes
function xAxis(g, x, y0, tk, fmtf = (v) => v) {
  for (const t of tk) { g.append(s("line", { x1: x(t), x2: x(t), y1: 0, y2: y0, class: "gridline" })); g.append(s("text", { x: x(t), y: y0 + 14, "text-anchor": "middle" }, fmtf(t))); }
}
function yAxis(g, y, x0, x1, tk, fmtf = (v) => v) {
  for (const t of tk) { g.append(s("line", { x1: x0, x2: x1, y1: y(t), y2: y(t), class: "gridline" })); g.append(s("text", { x: x0 - 6, y: y(t) + 4, "text-anchor": "end" }, fmtf(t))); }
}

// horizontal intervals: rows [{label, value, ci:[lo,hi], color}]
export function intervals(rows, { zero = true, width = 560, left = 230, d = 3 } = {}) {
  const rh = 30, H = rows.length * rh + 26;
  const vals = rows.flatMap((r) => [r.value, ...(r.ci || [])]).filter((v) => v !== null && v !== undefined);
  let lo = Math.min(...vals, zero ? 0 : Infinity), hi = Math.max(...vals, zero ? 0 : -Infinity); const pad = (hi - lo) * 0.08 || 0.01; lo -= pad; hi += pad;
  const x = scale(lo, hi, left, width - 70), svg = s("svg", { viewBox: `0 0 ${width} ${H}` }), g = s("g");
  xAxis(g, x, H - 22, ticks(lo, hi, 5), (v) => +v.toFixed(4));
  if (zero && lo < 0 && hi > 0) g.append(s("line", { x1: x(0), x2: x(0), y1: 0, y2: H - 22, stroke: "var(--ink)", "stroke-width": 1 }));
  rows.forEach((r, i) => {
    const yy = i * rh + 14, c = r.color || CAT[0];
    g.append(s("text", { x: left - 10, y: yy + 4, "text-anchor": "end", class: "ink" }, r.label));
    if (r.ci) g.append(s("line", { x1: x(r.ci[0]), x2: x(r.ci[1]), y1: yy, y2: yy, stroke: c, "stroke-width": 3, "stroke-linecap": "round" }, tip(`${r.label}: ${fmt(r.value, d)} [${fmt(r.ci[0], d)}, ${fmt(r.ci[1], d)}]`)));
    g.append(s("circle", { cx: x(r.value), cy: yy, r: 5.5, fill: c, stroke: "var(--card)", "stroke-width": 1.5 }, tip(`${r.label}: ${fmt(r.value, d)}`)));
    g.append(s("text", { x: width - 64, y: yy + 4, class: "ink" }, zero ? sgn(r.value, d) : fmt(r.value, d)));
  });
  svg.append(g); return svg;
}

// grouped horizontal bars: rows [{label, k1, k2..}], series [{key, label, color}]
export function bars(rows, series, { width = 560, left = 90, d = 3, max = null } = {}) {
  const bh = 12, gap = 10, rh = series.length * bh + gap, H = rows.length * rh + 24;
  const hi = max ?? Math.max(...rows.flatMap((r) => series.map((sr) => r[sr.key] ?? 0))) * 1.08;
  const x = scale(0, hi, left, width - 40), svg = s("svg", { viewBox: `0 0 ${width} ${H}` }), g = s("g");
  xAxis(g, x, H - 20, ticks(0, hi, 5), (v) => +v.toFixed(3));
  rows.forEach((r, i) => {
    const y0 = i * rh + 4;
    g.append(s("text", { x: left - 8, y: y0 + (series.length * bh) / 2 + 4, "text-anchor": "end", class: "ink" }, r.label));
    series.forEach((sr, j) => {
      const v = r[sr.key]; if (v === null || v === undefined) return;
      g.append(s("rect", { x: left, y: y0 + j * bh, width: Math.max(0, x(v) - left), height: bh - 2, rx: 2, fill: sr.color }, tip(`${r.label} · ${sr.label}: ${fmt(v, d)}`)));
    });
  });
  svg.append(g); return svg;
}

// percentile bars with colour by meaning
export function pctBars(rows, { width = 560, left = 250 } = {}) {
  const rh = 26, H = rows.length * rh + 22, x = scale(0, 100, left, width - 40), svg = s("svg", { viewBox: `0 0 ${width} ${H}` }), g = s("g");
  xAxis(g, x, H - 20, [0, 25, 50, 75, 100]);
  rows.forEach((r, i) => {
    const yy = i * rh + 4;
    g.append(s("text", { x: left - 8, y: yy + 13, "text-anchor": "end", class: "ink" }, r.label));
    g.append(s("rect", { x: left, y: yy + 2, width: x(100) - left, height: 16, rx: 3, fill: "var(--mid)" }));
    g.append(s("rect", { x: left, y: yy + 2, width: Math.max(0, x(r.pct) - left), height: 16, rx: 3, fill: r.color || CAT[0] }, tip(`${r.label}: ${pct(r.pct)}th percentile${r.value !== undefined ? ` (value ${fmt(r.value, 3)})` : ""}`)));
    g.append(s("text", { x: x(100) + 6, y: yy + 14, class: "ink" }, pct(r.pct)));
  });
  svg.append(g); return svg;
}

// line chart with optional band: series [{name, color, pts:[{x,y,lo,hi,label}]}]; marks [{x,label}]
export function lines(series, { width = 720, height = 230, left = 46, xfmt = (v) => v, yfmt = (v) => +v.toFixed(2), marks = [], zero = false, xs = null, markColor = "var(--c2)", xticks = null } = {}) {
  const all = series.flatMap((sr) => sr.pts);
  const X = all.map((p) => p.x), Y = all.flatMap((p) => [p.y, p.lo ?? p.y, p.hi ?? p.y]).filter((v) => v !== null && v !== undefined);
  let ylo = Math.min(...Y, zero ? 0 : Infinity), yhi = Math.max(...Y, zero ? 0 : -Infinity); const pad = (yhi - ylo) * 0.06 || 0.1; ylo -= pad; yhi += pad;
  const xlo = xs ? xs[0] : Math.min(...X), xhi = xs ? xs[1] : Math.max(...X);
  const x = scale(xlo, xhi, left, width - 12), y = scale(ylo, yhi, height - 22, 8);
  const svg = s("svg", { viewBox: `0 0 ${width} ${height}` }), g = s("g");
  yAxis(g, y, left, width - 12, ticks(ylo, yhi, 4), yfmt);
  for (const t of (xticks || ticks(xlo, xhi, 6))) g.append(s("text", { x: x(t), y: height - 6, "text-anchor": "middle" }, xfmt(t)));
  marks.forEach((m, i) => { g.append(s("line", { x1: x(m.x), x2: x(m.x), y1: 4, y2: height - 22, stroke: markColor, "stroke-width": 1.5, "stroke-dasharray": "5 3" }, tip(m.label))); g.append(s("text", { x: x(m.x) + 4, y: 14 + 13 * (i % 2), fill: markColor, style: "font-weight:600" }, m.label)); });
  for (const sr of series) {
    const P = sr.pts.filter((p) => p.y !== null && p.y !== undefined);
    if (P.length && P[0].lo !== undefined) {
      const top = P.map((p) => `${x(p.x)},${y(p.hi)}`), bot = P.slice().reverse().map((p) => `${x(p.x)},${y(p.lo)}`);
      g.append(s("polygon", { points: top.concat(bot).join(" "), fill: sr.color, opacity: 0.16 }));
    }
    g.append(s("polyline", { points: P.map((p) => `${x(p.x)},${y(p.y)}`).join(" "), fill: "none", stroke: sr.color, "stroke-width": sr.width ?? 2, "stroke-linejoin": "round", "stroke-dasharray": sr.dash || null }));
    if (sr.dots) for (const p of P) g.append(s("circle", { cx: x(p.x), cy: y(p.y), r: 2.6, fill: sr.color }, tip(p.label || `${xfmt(p.x)}: ${yfmt(p.y)}`)));
  }
  svg.append(g); return svg;
}

// histogram with marked values
export function histogram(values, marks, { width = 560, height = 180, bins = 30, xfmt = (v) => +v.toFixed(3) } = {}) {
  const lo0 = Math.min(...values, ...marks.map((m) => m.x)), hi0 = Math.max(...values, ...marks.map((m) => m.x)), pad = (hi0 - lo0) * 0.04;
  const lo = lo0 - pad, hi = hi0 + pad, bw = (hi - lo) / bins, cnt = new Array(bins).fill(0);
  for (const v of values) cnt[Math.min(bins - 1, Math.floor((v - lo) / bw))]++;
  const x = scale(lo, hi, 10, width - 10), y = scale(0, Math.max(...cnt) * 1.15, height - 22, 6);
  const svg = s("svg", { viewBox: `0 0 ${width} ${height}` }), g = s("g");
  cnt.forEach((c, i) => g.append(s("rect", { x: x(lo + i * bw) + 0.5, y: y(c), width: Math.max(0, x(lo + bw) - x(lo) - 1), height: y(0) - y(c), fill: "var(--faint)", opacity: 0.6 })));
  for (const t of ticks(lo, hi, 6)) g.append(s("text", { x: x(t), y: height - 6, "text-anchor": "middle" }, xfmt(t)));
  for (const m of marks) {
    g.append(s("line", { x1: x(m.x), x2: x(m.x), y1: 4, y2: height - 22, stroke: m.color || "var(--c2)", "stroke-width": 2.5, "stroke-dasharray": m.dash || null }, tip(`${m.label}: ${xfmt(m.x)}`)));
    g.append(s("text", { x: x(m.x) + 5, y: 16 + (m.row || 0) * 13, fill: m.color || "var(--c2)" }, m.label));
  }
  svg.append(g); return svg;
}

// ------------------------------------------------------------------------------------------------ pitch
// x: 0-105 attacking left to right; y: 0-68 with 0 = right touchline -> drawn with the team's left at the top.
export const py = (y) => W - y;
export function pitch(svg, { stripes = false } = {}) {
  const g = s("g", { fill: "none", stroke: "var(--pitch-line)", "stroke-width": 0.35 });
  svg.append(s("rect", { x: 0, y: 0, width: L, height: W, fill: "var(--pitch)" }));
  if (stripes) for (let i = 0; i < 10; i += 2) svg.append(s("rect", { x: i * 10.5, y: 0, width: 10.5, height: W, fill: "var(--mid)", opacity: 0.45 }));
  g.append(s("rect", { x: 0, y: 0, width: L, height: W }));
  g.append(s("line", { x1: L / 2, x2: L / 2, y1: 0, y2: W }));
  g.append(s("circle", { cx: L / 2, cy: W / 2, r: 9.15 }));
  for (const [x0, dir] of [[0, 1], [L, -1]]) {
    g.append(s("rect", { x: dir > 0 ? 0 : L - 16.5, y: W / 2 - 20.16, width: 16.5, height: 40.32 }));
    g.append(s("rect", { x: dir > 0 ? 0 : L - 5.5, y: W / 2 - 9.16, width: 5.5, height: 18.32 }));
    g.append(s("circle", { cx: x0 + dir * 11, cy: W / 2, r: 0.4, fill: "var(--pitch-line)" }));
    g.append(s("rect", { x: dir > 0 ? -1.2 : L, y: W / 2 - 3.66, width: 1.2, height: 7.32 }));
  }
  svg.append(g); return svg;
}
export function pitchSvg(opts = {}) { return pitch(s("svg", { viewBox: `-2 -2 ${L + 4} ${W + 4}`, class: "pitch" }), opts); }

// 6 x 3 zone grid (order ix*3+iy, iy 0 = right) on a pitch
export function zoneMap(values, { diverging = false, vmax = null } = {}) {
  const svg = pitchSvg(), g = s("g");
  const vm = vmax || Math.max(...values.map((v) => Math.abs(v))) || 1;
  values.forEach((v, i) => {
    const ix = Math.floor(i / 3), iy = i % 3, x = ix * L / 6, y = (2 - iy) * W / 3;
    const t = Math.max(-1, Math.min(1, v / vm));
    const fill = diverging ? (t >= 0 ? "var(--over)" : "var(--under)") : "var(--c1)";
    const op = diverging ? Math.abs(t) * 0.85 : 0.08 + 0.82 * Math.max(0, t);
    g.append(s("rect", { x, y, width: L / 6, height: W / 3, fill, opacity: op.toFixed(3) }, tip(diverging ? `${sgn(v * 100, 1)} pts` : `${(v * 100).toFixed(1)}%`)));
    g.append(s("text", { x: x + L / 12, y: y + W / 6 + 1.6, "text-anchor": "middle", style: "font-size:4.2px", class: "ink" }, diverging ? sgn(v * 100, 1) : `${Math.round(v * 100)}%`));
  });
  svg.insertBefore(g, svg.children[1]); return svg;
}
