// v6.3: one shared interaction layer for every chart in the app (plain ES module, no libraries).
//
// A chart mark (SVG shape or HTML bar) carries data-ci = JSON {t, s, r, rng, rank, href, n, note}:
//   t     the item's name (player / team / match / model / measure)        s     club and season, or the sample
//   r     [[plain label, formatted value], ...] - every plotted value        rng   its 90% range, already formatted
//   rank  e.g. "3rd of 20"                                                  href  click-through page (player / team / tab)
//   n     Analyst-only extra (exact value, n)                               note  one plain line
// Marks that only have an SVG <title> (older charts) are upgraded: the title becomes the tooltip and the aria-label.
//
// All behaviour runs from ONE set of document-level listeners (event delegation), so a pitch chart with hundreds of shots
// costs no extra listeners. enhance(root) only tags marks (tabindex, role, aria-label) and is idempotent; a MutationObserver
// on #main calls it for charts that render later.
//   hover (mouse/pen)        tooltip by the pointer, never under it, inside the viewport; the mark is emphasised, the rest dimmed
//   tap (touch)              tooltip anchored to the mark (with an "Open" link when it has a page); tap again or elsewhere to close
//   keyboard                 Tab reaches each chart (each mark when the chart has 60 marks or fewer; otherwise the arrow keys move
//                            between marks); Enter or Space shows the tooltip, Enter again opens the page, Escape closes
//   line charts              a vertical guide with every series' value at the nearest x (pointer or arrow keys)
//   legends                  [data-legend-series] buttons hide / show [data-series] marks in the same figure (one always stays)
//   tables                   rows highlight on hover / focus (CSS); column headers whose label is a known measure explain it
import { h, s } from "./svg.js";
import { MEANINGS } from "./meanings.js";

const VIEW_ANALYST = () => document.documentElement.dataset.view === "analyst";
const BAD = /\b(None|null|NaN|undefined)\b/;
const MAX_TAB = 60;
const SHAPES = "circle,rect,line,path,polyline,polygon,ellipse";

export function ci(info) {
  const o = {};
  for (const [k, v] of Object.entries(info || {})) {
    if (v === null || v === undefined || v === "" || (Array.isArray(v) && !v.length)) continue;
    o[k] = k === "r" ? v.filter((x) => x && x[1] !== null && x[1] !== undefined && x[1] !== "" && !BAD.test(String(x[1]))) : v;
  }
  return JSON.stringify(o);
}
export const ciAttrs = (info) => ({ "data-ci": ci(info) });

function info(el) {
  try { return JSON.parse(el.getAttribute("data-ci") || "{}"); } catch (e) { return {}; }
}
export function plain(I) {
  const parts = [I.t, I.s, ...(I.r || []).map(([a, b]) => (a ? `${a}: ${b}` : String(b))), I.rng ? `90% range ${I.rng}` : null, I.rank ? `Rank ${I.rank}` : null,
    I.note, VIEW_ANALYST() && I.n ? I.n : null, I.href ? "Click to open" : null];
  return parts.filter(Boolean).join(". ").replace(/\.\./g, ".");
}

// ---------------------------------------------------------------------------------------------- tagging (idempotent)
export function enhance(root = document) {
  // 1. SVG marks with a <title> only: the title becomes the tooltip
  root.querySelectorAll(`svg :is(${SHAPES}):not([data-ci])`).forEach((el) => {
    const t = Array.from(el.children).find((c) => c.tagName.toLowerCase() === "title");
    if (!t) return;
    const lines = t.textContent.split("\n").map((x) => x.trim()).filter(Boolean);
    el.setAttribute("data-ci", ci({ t: lines[0], r: lines.slice(1).map((x) => ["", x]) }));
    t.remove();
  });
  // 2. charts: the closest svg / [data-chart] holding marks
  root.querySelectorAll("[data-ci]").forEach((el) => {
    if (el.dataset.ciDone) return;
    el.dataset.ciDone = "1";
    const I = info(el);
    const chart = el.closest("[data-chart]") || el.closest("svg") || el.parentElement;
    chart.classList.add("ci-chart");
    el.classList.add("ci-mark");
    el.setAttribute("aria-label", plain(I));
    el.setAttribute("role", I.href ? "link" : "img");
    if (I.href) el.classList.add("ci-link");
  });
  root.querySelectorAll(".ci-chart").forEach((chart) => {
    const marks = (chart.matches(".ci-mark") ? [chart] : []).concat(Array.from(chart.querySelectorAll(".ci-mark")));   // a one-value chart is its own mark
    if (!marks.length || chart.dataset.ciTabs === String(marks.length)) return;   // re-run when marks were added (redrawn or animated charts)
    chart.dataset.ciTabs = String(marks.length);
    const roving = marks.length > MAX_TAB;
    if (roving) chart.dataset.ciRoving = "1";
    const cur = roving ? marks.find((m) => m.getAttribute("tabindex") === "0") || marks[0] : null;
    marks.forEach((m) => m.setAttribute("tabindex", !roving || m === cur ? "0" : "-1"));
    if (chart.tagName.toLowerCase() === "svg" && (!chart.getAttribute("aria-label") || chart.dataset.ciAuto) && !chart.getAttribute("aria-labelledby")) {
      const fig = chart.closest("figure, section");
      const hd = fig && fig.querySelector("h2, h3, figcaption");
      chart.dataset.ciAuto = "1";
      chart.setAttribute("aria-label", `${hd ? hd.textContent.trim() : "Chart"}: ${marks.length} items${roving ? "; use the arrow keys to move between them" : ""}`);
    }
    if (chart.tagName.toLowerCase() === "svg" && !chart.getAttribute("role")) chart.setAttribute("role", "group");
  });
  // 3. legends: keep a button only when its series exists in the same figure
  root.querySelectorAll("[data-legend-series]").forEach((b) => {
    if (b.dataset.ciLeg) return;
    b.dataset.ciLeg = "1";
    const fig = b.closest("figure, section, [data-chart-wrap]") || document;
    const has = fig.querySelector(`[data-series="${CSS.escape(b.dataset.legendSeries)}"]`);
    if (!has) { b.removeAttribute("data-legend-series"); b.setAttribute("aria-disabled", "true"); b.classList.add("ci-static"); b.tabIndex = -1; return; }
    b.setAttribute("aria-pressed", "true");
    b.title = "Click to hide or show this series";
  });
  // 4. line-chart guides
  root.querySelectorAll("[data-ci-guide]").forEach((z) => { if (!z.hasAttribute("tabindex")) { z.setAttribute("tabindex", "0"); z.setAttribute("role", "img"); } });
  // 5. table headers that name a known measure
  root.querySelectorAll("table th").forEach((th) => {
    if (th.dataset.ciTh) return;
    th.dataset.ciTh = "1";
    const lab = headLabel(th);
    const m = lab && MEANINGS[lab.toLowerCase()];
    if (!m) return;
    const target = th.querySelector("button") || th;
    target.setAttribute("data-ci-head", ci({ t: lab, r: [["", m]] }));
    if (target === th && !th.hasAttribute("tabindex")) th.setAttribute("tabindex", "0");
    target.setAttribute("aria-describedby", "ci-tip");
  });
}
function headLabel(th) {
  const c = th.cloneNode(true);
  c.querySelectorAll(".badge-noisy, .tiny, .muted").forEach((x) => x.remove());
  return c.textContent.replace(/[▲▼]/g, "").replace(/\((bar flipped|noisy)\)/g, "").replace(/\s+/g, " ").trim();
}

// ---------------------------------------------------------------------------------------------- tooltip
let TIP = null, CUR = null, PINNED = false, LASTPTR = "mouse";
function tipEl() {
  if (TIP && document.body.contains(TIP)) return TIP;
  TIP = h("div", { id: "ci-tip", class: "ci-tip", role: "tooltip", hidden: true });
  document.body.append(TIP);
  return TIP;
}
function fill(I, touch) {
  const T = tipEl();
  T.replaceChildren(...[
    h("strong", {}, I.t || ""), I.s ? h("div", { class: "ci-sub" }, I.s) : null,
    (I.r || []).length ? h("dl", {}, (I.r || []).flatMap(([a, b]) => (a ? [h("dt", {}, a), h("dd", {}, String(b))] : [h("dd", { class: "ci-wide" }, String(b))]))) : null,
    I.rng ? h("div", { class: "ci-sub" }, `90% range ${I.rng}`) : null,
    I.rank ? h("div", { class: "ci-sub" }, `Rank ${I.rank}`) : null,
    I.note ? h("div", { class: "ci-sub" }, I.note) : null,
    VIEW_ANALYST() && I.n ? h("div", { class: "ci-sub ci-n" }, I.n) : null,
    I.href ? (touch ? h("a", { href: I.href, class: "ci-open" }, "Open →") : h("div", { class: "ci-hint" }, "Click to open")) : null].filter(Boolean));
  T.classList.toggle("ci-touch", !!touch);
  T.hidden = false;
  return T;
}
function place(T, x, y, box) {
  const vw = document.documentElement.clientWidth, vh = window.innerHeight, w = T.offsetWidth, ht = T.offsetHeight, g = 14;
  let left, top;
  if (box) {                                                     // anchored to a mark (keyboard / touch): below it, else above
    left = box.left + box.width / 2 - w / 2;
    top = box.bottom + 8 + ht <= vh ? box.bottom + 8 : box.top - 8 - ht;
  } else {                                                       // by the pointer, never covering it
    left = x + g + w <= vw - 8 ? x + g : x - g - w;
    top = y + g + ht <= vh - 8 ? y + g : y - g - ht;
  }
  left = Math.max(8, Math.min(left, vw - w - 8));
  top = Math.max(8, Math.min(top, vh - ht - 8));
  if (!box && x >= left && x <= left + w && y >= top && y <= top + ht) top = y - g - ht >= 8 ? y - g - ht : y + g;   // clamped onto the pointer: move off it
  T.style.left = `${left + scrollX}px`;
  T.style.top = `${top + scrollY}px`;
}
function show(el, ev, touch = false, I = null) {
  I = I || info(el);
  if (!I.t && !(I.r || []).length) return;
  if (CUR && CUR !== el) unhot();
  CUR = el;
  const chart = el.closest(".ci-chart");
  if (chart && el.classList.contains("ci-mark")) { chart.classList.add("ci-dim"); el.classList.add("ci-hot"); }
  const T = fill(I, touch);
  if (ev && !touch && ev.clientX !== undefined) place(T, ev.clientX, ev.clientY);
  else place(T, 0, 0, el.getBoundingClientRect());
}
function unhot() {
  if (!CUR) return;
  CUR.classList.remove("ci-hot");
  const chart = CUR.closest(".ci-chart");
  if (chart) chart.classList.remove("ci-dim");
}
export function hide() {
  unhot();
  CUR = null; PINNED = false;
  if (TIP) { TIP.hidden = true; TIP.replaceChildren(); }
  document.querySelectorAll(".ci-guide-line").forEach((l) => l.remove());
}
function go(href) {
  hide();
  if (/^https?:/.test(href)) return;
  history.pushState(null, "", href);
  dispatchEvent(new PopStateEvent("popstate"));
}

// ---------------------------------------------------------------------------------------------- line-chart guide
function guideAt(z, idx, ev) {
  const G = JSON.parse(z.getAttribute("data-ci-guide"));
  idx = Math.max(0, Math.min(G.pts.length - 1, idx));
  z.dataset.ciIdx = String(idx);
  const P = G.pts[idx], svg = z.ownerSVGElement;
  svg.querySelectorAll(".ci-guide-line").forEach((l) => l.remove());
  svg.append(s("line", { class: "ci-guide-line", x1: P.px, x2: P.px, y1: G.top, y2: G.bottom }));
  if (CUR && CUR !== z) unhot();
  CUR = z;
  const T = fill({ t: P.label, s: G.sub, r: P.vals }, false);
  if (ev && ev.clientX !== undefined) place(T, ev.clientX, ev.clientY);
  else { const b = z.getBoundingClientRect(), k = b.width / (G.right - G.left); place(T, 0, 0, { left: b.left + (P.px - G.left) * k - 1, width: 2, top: b.top, bottom: b.bottom }); }
  z.setAttribute("aria-label", plain({ t: P.label, s: G.sub, r: P.vals }));
}
function guideIdx(z, ev) {
  const G = JSON.parse(z.getAttribute("data-ci-guide"));
  const svg = z.ownerSVGElement, pt = svg.createSVGPoint();
  pt.x = ev.clientX; pt.y = ev.clientY;
  const p = pt.matrixTransform(svg.getScreenCTM().inverse());
  let best = 0, bd = Infinity;
  G.pts.forEach((q, i) => { const d = Math.abs(q.px - p.x); if (d < bd) { bd = d; best = i; } });
  return best;
}

// ---------------------------------------------------------------------------------------------- delegated listeners (installed once)
let INSTALLED = false;
export function install() {
  if (INSTALLED) return;
  INSTALLED = true;
  const mark = (e) => (e.target && e.target.closest ? e.target.closest("[data-ci]") : null);
  const head = (e) => (e.target && e.target.closest ? e.target.closest("[data-ci-head]") : null);
  document.addEventListener("pointerdown", (e) => {
    LASTPTR = e.pointerType || "mouse";
    if (LASTPTR !== "touch") return;
    const m = mark(e);
    if (TIP && !TIP.hidden && TIP.contains(e.target)) return;
    if (!m) { if (CUR) hide(); return; }
    if (CUR === m && PINNED) { hide(); m.dataset.ciTapped = "1"; return; }
    show(m, e, true); PINNED = true; m.dataset.ciTapped = "1";
  }, true);
  document.addEventListener("pointerover", (e) => {
    if (e.pointerType === "touch") return;
    const m = mark(e) || head(e);
    if (m && !PINNED) show(m, e, false, m.hasAttribute("data-ci-head") ? JSON.parse(m.getAttribute("data-ci-head")) : null);
  });
  document.addEventListener("pointermove", (e) => {
    if (e.pointerType === "touch") return;
    const z = e.target && e.target.closest ? e.target.closest("[data-ci-guide]") : null;
    if (z) { guideAt(z, guideIdx(z, e), e); return; }
    if (CUR && !PINNED && TIP && !TIP.hidden && (mark(e) === CUR || head(e) === CUR)) place(TIP, e.clientX, e.clientY);
  });
  document.addEventListener("pointerout", (e) => {
    if (e.pointerType === "touch" || PINNED) return;
    const m = mark(e) || head(e) || (e.target.closest && e.target.closest("[data-ci-guide]"));
    if (m && m === CUR && !(e.relatedTarget && m.contains(e.relatedTarget))) hide();
  });
  document.addEventListener("click", (e) => {
    const lb = e.target.closest && e.target.closest("[data-legend-series]");
    if (lb) { toggleSeries(lb); e.preventDefault(); return; }
    const m = mark(e);
    if (!m) return;
    if (m.dataset.ciTapped) { delete m.dataset.ciTapped; e.preventDefault(); e.stopPropagation(); return; }   // a tap only opens / closes the tooltip
    const I = info(m);
    if (I.href) { e.preventDefault(); e.stopPropagation(); go(I.href); }
  }, true);
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && TIP && !TIP.hidden) { const c = CUR; hide(); if (c && c.focus) c.focus(); return; }
    const z = e.target && e.target.closest ? e.target.closest("[data-ci-guide]") : null;
    if (z && ["ArrowLeft", "ArrowRight", "Enter", " "].includes(e.key)) {
      e.preventDefault();
      const i = +(z.dataset.ciIdx ?? -1);
      guideAt(z, e.key === "ArrowLeft" ? i - 1 : e.key === "ArrowRight" ? i + 1 : Math.max(0, i));
      return;
    }
    const m = mark(e) || head(e);
    if (!m) return;
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      const isHead = m.hasAttribute("data-ci-head");
      const I = isHead ? JSON.parse(m.getAttribute("data-ci-head")) : info(m);
      if (isHead && e.key === "Enter" && m.tagName === "BUTTON") { m.click(); return; }
      if (CUR === m && TIP && !TIP.hidden && I.href && e.key === "Enter") { go(I.href); return; }
      show(m, null, false, I); PINNED = true;
      return;
    }
    const chart = m.closest(".ci-chart");
    if (chart && ["ArrowRight", "ArrowLeft", "ArrowDown", "ArrowUp", "Home", "End"].includes(e.key)) {
      const marks = Array.from(chart.querySelectorAll(".ci-mark")).filter((x) => !x.closest(".ci-off"));
      const i = marks.indexOf(m);
      if (i < 0) return;
      e.preventDefault();
      const j = e.key === "Home" ? 0 : e.key === "End" ? marks.length - 1 : (i + (e.key === "ArrowRight" || e.key === "ArrowDown" ? 1 : -1) + marks.length) % marks.length;
      if (chart.dataset.ciRoving) { m.setAttribute("tabindex", "-1"); marks[j].setAttribute("tabindex", "0"); }
      marks[j].focus();
      if (TIP && !TIP.hidden) show(marks[j], null, false);
    }
  });
  document.addEventListener("focusout", (e) => {
    const m = e.target && e.target.closest ? e.target.closest("[data-ci], [data-ci-guide], [data-ci-head]") : null;
    if (m && m === CUR && !(e.relatedTarget && (m.contains(e.relatedTarget) || (e.relatedTarget.closest && e.relatedTarget.closest("[data-ci]"))))) hide();
  });
  addEventListener("scroll", () => { if (CUR && !PINNED) hide(); }, { passive: true });
  addEventListener("popstate", hide);
  const main = document.getElementById("main");
  if (main) {
    let q = false;
    new MutationObserver(() => { if (q) return; q = true; requestAnimationFrame(() => { q = false; enhance(main); }); }).observe(main, { childList: true, subtree: true });
  }
}

function toggleSeries(b) {
  const fig = b.closest("figure, section, [data-chart-wrap]") || document;
  const key = b.dataset.legendSeries;
  const btns = Array.from(fig.querySelectorAll("[data-legend-series]"));
  const on = b.getAttribute("aria-pressed") !== "false";
  if (on && btns.filter((x) => x.getAttribute("aria-pressed") !== "false").length <= 1) return;   // at least one series stays visible
  b.setAttribute("aria-pressed", String(!on));
  fig.querySelectorAll(`[data-series="${CSS.escape(key)}"]`).forEach((el) => el.classList.toggle("ci-off", on));
  hide();
}

// ---------------------------------------------------------------------------------------------- helpers for chart code
// a legend whose items toggle series: items [[color, label, key?]]
export function legendToggle(items) {
  return h("div", { class: "legend ci-legend", role: "group", "aria-label": "Series (click to hide or show)" }, items.map(([c, t, k]) =>
    h("button", { type: "button", class: "ci-leg", "data-legend-series": k || t }, [h("i", { style: `background:${c}` }), t])));
}
// the guide zone for a line chart: pts [{px, label, vals:[[series, value]]}] in SVG units
export function guideZone({ left, right, top, bottom, sub, pts }) {
  return s("rect", { class: "ci-guide-zone", x: left, y: top, width: right - left, height: bottom - top, fill: "transparent",
    "data-ci-guide": JSON.stringify({ left, right, top, bottom, sub, pts }) });
}
