// App v3 "Matchday" shared components: view state, PhotoSlot, club chips/bands, count-up, verdict chips, metric lines, tabs, combobox.
import { get } from "./api.js";
import { h } from "./svg.js";
import { kvList } from "./format.js";
import { ci } from "./chart_interact.js";

// ---------------------------------------------------------------------------------------------- view (Scout / Analyst)
let VIEW = "scout", PAGE = "";
const storedView = () => { try { return localStorage.getItem("matchday.view") === "analyst" ? "analyst" : "scout"; } catch (e) { return "scout"; } };
VIEW = storedView();
export const view = () => VIEW;
export const analyst = () => VIEW === "analyst";
// v3.2: /models defaults to Analyst view; a choice made there is remembered for the browser session only (sessionStorage).
// Every other page keeps the site-wide choice (localStorage).
const PAGE_VIEW = { models: { key: "matchday.models.view", fallback: "analyst" } };
export function enterPage(page) {
  PAGE = page;
  const pv = PAGE_VIEW[page];
  let v = storedView();
  if (pv) { let sv = null; try { sv = sessionStorage.getItem(pv.key); } catch (e) { /* storage blocked */ } v = sv === "scout" || sv === "analyst" ? sv : pv.fallback; }
  VIEW = v;
  document.documentElement.dataset.view = VIEW;
}
export function setView(v) {
  VIEW = v === "analyst" ? "analyst" : "scout";
  const pv = PAGE_VIEW[PAGE];
  try { if (pv) sessionStorage.setItem(pv.key, VIEW); else localStorage.setItem("matchday.view", VIEW); } catch (e) { /* storage blocked */ }
  document.documentElement.dataset.view = VIEW;
  dispatchEvent(new CustomEvent("viewchange", { detail: VIEW }));
}
export const reducedMotion = () => matchMedia("(prefers-reduced-motion: reduce)").matches;

let META = null;
export async function meta() { if (!META) META = await get("/v3/meta"); return META; }

// ---------------------------------------------------------------------------------------------- text helpers
export const n1 = (v) => (v === null || v === undefined ? "–" : Number(v).toFixed(1).replace(/^-0\.0$/, "0.0"));
export const n2 = (v) => (v === null || v === undefined ? "–" : Number(v).toFixed(2).replace(/^-0\.00$/, "0.00"));
export const n3 = (v) => (v === null || v === undefined ? "–" : Number(v).toFixed(3));
export const sg = (v, d = 1) => (v === null || v === undefined ? "–" : (v >= 0 ? "+" : "−") + Math.abs(v).toFixed(d));
export const likely = (lo, hi, f = n1) => `likely between ${f(lo)} and ${f(hi)}`;
export const fold = (s) => String(s).replace(/[øØ]/g, "o").replace(/[æÆ]/g, "ae").replace(/ß/g, "ss").replace(/[łŁ]/g, "l")
  .normalize("NFKD").replace(/[̀-ͯ]/g, "").toLowerCase();
export function initials(name) {
  const p = String(name).replace(/-/g, " ").split(/\s+/).filter((w) => /\p{L}/u.test(w[0] || ""));
  return (p.length > 1 ? p[0][0] + p[p.length - 1][0] : String(name).slice(0, 2)).toUpperCase();
}

// ---------------------------------------------------------------------------------------------- club colours
function luminance(hex) {
  const c = [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16) / 255).map((v) => (v <= 0.03928 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4));
  return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
}
// v5: the source footer (every page: index.html, home, About, game cards, READMEs, report)
export const SOURCE_FOOTER = "Data: match event data from WhoScored (Opta). Estimated values: FootballTransfers. Estimated wages: Salary Sport (value date 2026-12-07). Independent analysis, not affiliated with or endorsed by any club, league or data provider.";
// v5: game-card bars = the key measures for his position, each on the OVR scale (75 = position average), value printed
export const CARD_LINE = "OVR compares him with the average regular in his position (75 = average), using the key measures below.";
export function keyAttrs(blocks, who = {}) {      // v6.3: each bar carries a tooltip (player, club and season, rating, value)
  if (!blocks || !blocks.length) return null;
  return h("div", { class: "attrs", role: "list", "data-chart": "key-measures", "aria-label": "Key measures (75 = the average regular in his position)", "data-key-measures": blocks.map((b) => b.metric).join(",") },
    blocks.map((b) => h("div", { class: "attr", role: "listitem", "data-metric": b.metric }, [h("b", {}, b.rating == null ? "–" : String(Math.round(b.rating))),
      b.block, b.value_text ? h("span", { class: "muted" }, ` · ${b.value_text}`) : null,
      h("div", { class: "bar", "data-ci": ci({ t: who.name ? `${who.name}: ${b.block}` : b.block, s: [who.team, who.season].filter(Boolean).join(", "),
        r: [["Rating (75 = average regular)", b.rating == null ? null : String(Math.round(b.rating))], ["Value", b.value_text]], note: b.risk ? "Lower is better; the bar is flipped." : null }) },
        h("i", { style: `width:${b.rating == null ? 0 : Math.max(2, b.rating)}%` }))])));
}

export function kitStyle(col) {
  if (!col) return "";
  const ink = luminance(col.primary) > 0.35 ? "#0B1020" : "#F2F5FA";
  return `--kit1:${col.primary};--kit2:${col.secondary};--kit-ink:${ink}`;
}
export async function colours(team_id) { const M = await meta(); return M.clubs[String(team_id)] || null; }
export function chip(team, team_id, col, href = true) {
  const kids = [h("span", { class: "kit", style: kitStyle(col), "aria-hidden": "true" }), team];
  return href && team_id ? h("a", { class: "chip", href: `#/club/${team_id}`, style: kitStyle(col) }, kids) : h("span", { class: "chip", style: kitStyle(col) }, kids);
}

// ---------------------------------------------------------------------------------------------- PhotoSlot
// Shows initials on kit colours; an image only when the server reports app/web/img/players/<player_id>.jpg exists (none are shipped).
export function photoSlot({ name, initials: ini, photo, col, size = 64 }) {
  const box = h("div", { class: "photo", style: `${kitStyle(col)};width:${size}px;height:${size}px;font-size:${Math.round(size * 0.36)}px` });
  const fallback = () => { box.replaceChildren(ini || initials(name)); box.setAttribute("role", "img"); box.setAttribute("aria-label", `${name} (initials)`); };
  if (photo) {
    const img = h("img", { src: photo, alt: name, width: size, height: size, loading: "lazy" });
    img.addEventListener("error", fallback, { once: true });
    box.append(img);
  } else fallback();
  return box;
}

// ---------------------------------------------------------------------------------------------- motion
export function countUp(el, target, decimals = 1, prefix = "") {
  const end = Number(target);
  if (!Number.isFinite(end) || reducedMotion()) { el.textContent = prefix + end.toFixed(decimals); return el; }
  const t0 = performance.now(), dur = 700;
  const step = (t) => {
    const k = Math.min(1, (t - t0) / dur), e = 1 - (1 - k) ** 3;
    el.textContent = prefix + (end * e).toFixed(decimals);
    if (k < 1) requestAnimationFrame(step);
  };
  requestAnimationFrame(step);
  return el;
}
export function num(v, d = 1, cls = "pts") { return countUp(h("span", { class: cls }), v, d); }

// ---------------------------------------------------------------------------------------------- verdicts
export function verdictChip(verdict, word) {
  return h("span", { class: `verdict v-${String(verdict).replace(/ /g, "-")}`, title: analyst() ? verdict : null }, analyst() ? `${word} · ${verdict}` : word);
}

// ---------------------------------------------------------------------------------------------- one metric (Scout: sentence + meaning; Analyst: exact numbers)
export function metricLine(it) {
  const tech = [];
  if (it.value !== null && it.value !== undefined) tech.push(`exact value ${n3(it.value)}`);            // v3.2: no raw field names on the page
  if (it.lo !== null && it.lo !== undefined) tech.push(`90% interval ${n3(it.lo)}–${n3(it.hi)}`);
  if (it.reliability !== null && it.reliability !== undefined) tech.push(`reliability ${n2(it.reliability)}${it.reliability < 0.4 ? " (below 0.4: hidden in Scout view)" : ""}`);
  else if (it.reliability_label) tech.push(`reliability: ${it.reliability_label}`);
  if (it.flag) tech.push(it.flag);
  const extra = analyst() && it.analyst && Object.keys(it.analyst).length
    ? h("details", { class: "tiny muted" }, [h("summary", {}, "inputs"), numList(it.analyst)]) : null;
  return h("div", { class: "metric" }, [
    h("div", { class: "say" }, analyst() ? [h("strong", {}, it.plain_name), it.noisy ? h("span", { class: "badge-noisy" }, "noisy") : "", it.scout ? ` — ${it.scout}` : ""] : [h("strong", {}, `${it.plain_name}: `), it.scout]),
    h("div", { class: "mean" }, it.meaning),
    analyst() ? h("div", { class: "tech" }, tech.join(" · ")) : null, extra]);
}
// readable key/value list: delegated to the single formatter (format.js); raw field names are never rendered
export function numList(o) { return kvList(o); }

// ---------------------------------------------------------------------------------------------- tabs (arrow keys, Home/End)
export function tabs(items, active, onPick, label = "Sections") {
  const list = h("div", { role: "tablist", "aria-label": label });
  const btns = items.map(([id, text]) => h("button", { type: "button", role: "tab", id: `tab-${id}`, "aria-selected": String(id === active),
    "aria-controls": "tabpanel", tabindex: id === active ? "0" : "-1", onclick: () => onPick(id) }, text));
  list.addEventListener("keydown", (e) => {
    const i = btns.indexOf(document.activeElement);
    if (i < 0) return;
    let j = null;
    if (e.key === "ArrowRight") j = (i + 1) % btns.length; else if (e.key === "ArrowLeft") j = (i - 1 + btns.length) % btns.length;
    else if (e.key === "Home") j = 0; else if (e.key === "End") j = btns.length - 1;
    if (j !== null) { e.preventDefault(); btns[j].focus(); onPick(items[j][0], true); }
  });
  list.append(...btns);
  return list;
}

// ---------------------------------------------------------------------------------------------- combobox (type to filter, arrows + Enter)
export function combobox({ label, items, value, onPick, placeholder = "Type a name", describe = (x) => "" }) {
  const id = "cb" + Math.random().toString(36).slice(2, 7);
  const input = h("input", { type: "search", id, role: "combobox", "aria-expanded": "false", "aria-controls": `${id}-l`, "aria-autocomplete": "list",
    autocomplete: "off", placeholder, value: value ? value.name : "" });
  const ul = h("ul", { id: `${id}-l`, role: "listbox", hidden: true, "aria-label": label });
  let shown = [], k = -1;
  const close = () => { ul.hidden = true; input.setAttribute("aria-expanded", "false"); input.removeAttribute("aria-activedescendant"); };
  const pick = (x) => { input.value = x.name; close(); onPick(x); };
  const draw = () => {
    const q = fold(input.value.trim());
    shown = items.filter((x) => !q || x.key.includes(q)).slice(0, 40);
    k = -1;
    ul.replaceChildren(...shown.map((x, i) => h("li", { role: "option", id: `${id}-${i}`, "aria-selected": "false", onmousedown: (e) => { e.preventDefault(); pick(x); } },
      [h("span", {}, x.name), h("span", { class: "muted tiny" }, describe(x))])));
    ul.hidden = !shown.length; input.setAttribute("aria-expanded", String(!ul.hidden));
  };
  const mark = () => [...ul.children].forEach((li, i) => { li.setAttribute("aria-selected", String(i === k)); if (i === k) { li.scrollIntoView({ block: "nearest" }); input.setAttribute("aria-activedescendant", li.id); } });
  input.addEventListener("input", draw);
  input.addEventListener("focus", () => { input.select(); });
  input.addEventListener("blur", () => setTimeout(close, 120));
  input.addEventListener("keydown", (e) => {
    if (e.key === "ArrowDown") { e.preventDefault(); if (ul.hidden) draw(); k = Math.min(shown.length - 1, k + 1); mark(); }
    else if (e.key === "ArrowUp") { e.preventDefault(); k = Math.max(0, k - 1); mark(); }
    else if (e.key === "Enter") { if (k >= 0 && shown[k]) { e.preventDefault(); pick(shown[k]); } else if (shown.length === 1) { e.preventDefault(); pick(shown[0]); } }
    else if (e.key === "Escape") close();
  });
  return h("div", { class: "field" }, [h("label", { for: id }, h("span", {}, label)), h("div", { class: "combo" }, [input, ul])]);
}

export function sectionTitle(kicker, title, right) {
  return h("div", { class: "section-title" }, [h("div", {}, [kicker ? h("div", { class: "kicker" }, kicker) : null, h("h2", {}, title)]), right || null]);
}
