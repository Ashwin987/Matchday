import { get } from "../api.js";
import { h, s } from "../svg.js";
import { analyst, sectionTitle } from "../ui.js";
import { ci, legendToggle } from "../chart_interact.js";

// MODEL RESULTS (/models), v3.2: summary table of all 17 models, "How we test", one card per model, a glossary.
// Content comes from app/content/model_results_v32.json (src/model_results_v32.py): every number read from a saved file.
// Analyst view (default on this page): six technical sections with formulas and charts. Scout view: what it measures,
// what it means for players and a one-line verdict, with no formulas.
const VCLASS = { Passed: "SUCCESS", Failed: "FAILURE", Exploratory: "EXPLORATORY", Pending: "PENDING", "Not testable": "NOT-TESTABLE" };
const ROLE = { strength: "Strengths", risk: "Risks", context: "Context" };

const chipV = (v) => h("span", { class: `verdict v-${VCLASS[v] || "PENDING"}` }, v);
const rich = (tag, html, attrs = {}) => h(tag, { ...attrs, html });           // analyst text: small HTML written by the builder (sub/sup)

function jump(id, instant = false) {
  const t = document.getElementById(id);
  if (!t) return;
  t.scrollIntoView({ behavior: instant || matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth", block: "start" });
  t.focus({ preventScroll: true });
}

// ---------------------------------------------------------------------------------------------- charts (small inline SVG, no library)
const CW = 520;
// v6.3: each chart states its sample (taken from the card's own results text) and every mark carries a tooltip
const SAMPLE = { xg: "Test set: 2,712 shots the model never saw", xpass: "Test set: 97,279 passes", pv: "Test set: held-out actions",
  psxg_xduel: "Pooled out-of-fold (cross-validated) predictions", style: "Held-out 2026-27 matches (rounds 1-10)", roles: "Bootstrap resamples of player-seasons",
  relevance: "Split-half reliability by position, players with 900+ minutes", turnover_danger: "Pooled out-of-fold turnovers", transitions: "Split-half correlations, player-seasons",
  promising: "Pooled out-of-fold predictions", m0: "52 movers", system_fit: "52 movers (pre-registered, previously used sample)", par: "40 team-seasons",
  club_value: "52 past transfers (post-hoc, previously used sample)", gems: "Retro check: the 2024-25 gems list" };
let CH = {};
const tip = (t, rows, note = null, n = null) => ci({ t, s: [CH.model, CH.sample].filter(Boolean).join("; "), r: rows, note, n });
function frame(title, body, hgt, note, width = CW, leg = null) {
  const svg = s("svg", { viewBox: `0 0 ${width} ${hgt}`, class: "mchart", "data-chart": `model-${CH.type}` }, body);
  return h("figure", { class: "mfig", "data-fig": `model-${CH.id}`, style: width < CW ? `max-width:${Math.round(width * 1.05)}px` : null }, [h("figcaption", { class: "small" }, title),
    CH.sample ? h("div", { class: "tiny muted scope", "data-scope": "1" }, CH.sample) : null, leg, svg, note ? h("div", { class: "tiny muted" }, note) : null]);
}
function bars(ch) {
  const it = ch.items, max = Math.max(...it.map((d) => d.value), ch.ref || 0) * 1.08 || 1, x0 = 150, w = CW - x0 - 60, rh = 24;
  const g = [];
  it.forEach((d, i) => {
    const y = 6 + i * rh, bw = Math.max(1, (d.value / max) * w);
    g.push(s("text", { x: x0 - 8, y: y + 15, "text-anchor": "end", class: "lab" }, d.label));
    g.push(s("rect", { x: x0, y: y + 3, width: bw, height: rh - 8, rx: 3, class: d.model ? "bm" : "bb", "data-ci": tip(d.label, [[ch.title.replace(/ \(.*\)$/, ""), d.text]], d.model ? "The model used." : null, `exact ${d.value.toPrecision(5)}`) }));
    g.push(s("text", { x: x0 + bw + 6, y: y + 15, class: "val" }, d.text));
  });
  const hgt = 12 + it.length * rh;
  if (ch.ref) { const x = x0 + (ch.ref / max) * w; g.push(s("line", { x1: x, x2: x, y1: 2, y2: hgt - 4, class: "ref" })); }
  return frame(ch.title, g, hgt, `${ch.lower_better ? "Lower is better. " : ch.lower_better === false ? "Higher is better. " : ""}Gold bar: the model used.`
    + (ch.ref ? ` Dashed line: ${ch.ref}.` : ""));
}
function pairs(ch) {
  const it = ch.items, max = Math.max(...it.flatMap((d) => [d.model.value, d.base.value])) * 1.08, x0 = 120, w = CW - x0 - 60, gh = 40;
  const g = [];
  it.forEach((d, i) => {
    const y = 6 + i * gh;
    g.push(s("text", { x: x0 - 8, y: y + 20, "text-anchor": "end", class: "lab" }, d.label));
    [[d.model, "bm", 0], [d.base, "bb", 17]].forEach(([b, cls, dy]) => {
      const bw = (b.value / max) * w;
      g.push(s("rect", { x: x0, y: y + dy + 2, width: bw, height: 14, rx: 3, class: cls, "data-series": cls === "bm" ? "model" : "baseline",
        "data-ci": tip(`${d.label}: ${b.label}`, [[cls === "bm" ? "Model" : "Baseline", b.text], [cls === "bm" ? "Baseline" : "Model", (cls === "bm" ? d.base : d.model).text]], null, `exact ${b.value.toPrecision(5)}`) }));
      g.push(s("text", { x: x0 + bw + 6, y: y + dy + 13, class: "val" }, `${b.text} ${b.label}`));
    });
  });
  return frame(ch.title, g, 12 + it.length * gh, `${ch.lower_better ? "Lower is better. " : ""}Gold: model; grey: baseline.`, CW,
    legendToggle([["var(--gold)", "Model", "model"], ["var(--muted)", "Baseline", "baseline"]]));
}
function groups(ch) {
  const it = ch.items, x0 = 70, w = CW - x0 - 60, gh = 40, max = 1;
  const g = [];
  it.forEach((d, i) => {
    const y = 6 + i * gh;
    g.push(s("text", { x: x0 - 8, y: y + 20, "text-anchor": "end", class: "lab" }, d.label));
    [[d.a, "bm", 0, ch.series[0]], [d.b, "bb", 17, ch.series[1]]].forEach(([b, cls, dy, name]) => {
      if (!b) { g.push(s("text", { x: x0, y: y + dy + 13, class: "val" }, `${name}: not estimable`)); return; }
      const bw = Math.max(1, (Math.max(0, b.value) / max) * w);
      g.push(s("rect", { x: x0, y: y + dy + 2, width: bw, height: 14, rx: 3, class: cls, "data-series": name,
        "data-ci": tip(`${d.label}: ${name.toLowerCase()}`, [["Reliability", b.text]], `${ch.ref} is the floor for use.`, `exact ${b.value.toPrecision(4)}`) }));
      g.push(s("text", { x: x0 + bw + 6, y: y + dy + 13, class: "val" }, `${b.text} ${name.toLowerCase()}`));
    });
  });
  const hgt = 12 + it.length * gh, x = x0 + ch.ref * w;
  g.push(s("line", { x1: x, x2: x, y1: 2, y2: hgt - 4, class: "ref" }));
  return frame(ch.title, g, hgt, `Gold: ${ch.series[0].toLowerCase()}; grey: ${ch.series[1].toLowerCase()}. Dashed line: ${ch.ref}, the floor for use.`, CW,
    legendToggle([["var(--gold)", ch.series[0]], ["var(--muted)", ch.series[1]]]));
}
function interval(ch) {
  const it = ch.items, lo = Math.min(...it.map((d) => d.lo), ch.ref ?? Infinity), hi = Math.max(...it.map((d) => d.hi), ch.ref ?? -Infinity);
  const pad = (hi - lo) * 0.1 || 0.1, a = lo - pad, b = hi + pad, x0 = 150, w = CW - x0 - 70, X = (v) => x0 + ((v - a) / (b - a)) * w, rh = 34;
  const g = [];
  it.forEach((d, i) => {
    const y = 10 + i * rh;
    g.push(s("text", { x: x0 - 8, y: y + 14, "text-anchor": "end", class: "lab" }, d.label));
    g.push(s("line", { x1: X(d.lo), x2: X(d.hi), y1: y + 10, y2: y + 10, class: "ci", "pointer-events": "none" }));
    g.push(s("circle", { cx: X(d.est), cy: y + 10, r: 5, class: "pt", "data-ci": ci({ t: d.label, s: [CH.model, CH.sample].filter(Boolean).join("; "), r: [["Estimate", d.text]],
      rng: `${d.lo.toFixed(3)} to ${d.hi.toFixed(3)} (95%)` }) }));
    g.push(s("text", { x: X(d.hi) + 8, y: y + 14, class: "val" }, d.text));
  });
  const hgt = 16 + it.length * rh;
  if (ch.ref !== null && ch.ref !== undefined) g.push(s("line", { x1: X(ch.ref), x2: X(ch.ref), y1: 2, y2: hgt - 2, class: "ref" }));
  return frame(ch.title, g, hgt, ch.ref !== null && ch.ref !== undefined ? `Dot: estimate; line: interval; dashed line: ${ch.ref}.` : "Dot: estimate; line: interval.");
}
function calib(ch) {
  const P = ch.points, sz = 260, x0 = 44, y0 = 12, X = (v) => x0 + v * sz, Y = (v) => y0 + sz - v * sz;
  const g = [s("rect", { x: x0, y: y0, width: sz, height: sz, class: "box" }),
    s("line", { x1: X(0), y1: Y(0), x2: X(1), y2: Y(1), class: "ref" })];
  for (const t of [0, 0.5, 1]) {
    g.push(s("text", { x: X(t), y: y0 + sz + 16, "text-anchor": "middle", class: "val" }, String(t)));
    g.push(s("text", { x: x0 - 6, y: Y(t) + 4, "text-anchor": "end", class: "val" }, String(t)));
  }
  const nmax = Math.max(...P.map((p) => p.n));
  g.push(s("polyline", { points: P.map((p) => `${X(p.pred)},${Y(p.obs)}`).join(" "), class: "cl", "pointer-events": "none" }));
  P.forEach((p, i) => g.push(s("circle", { cx: X(p.pred), cy: Y(p.obs), r: 2.5 + 6 * Math.sqrt(p.n / nmax), class: "pt",
    "data-ci": tip(`Band ${i + 1} of ${P.length}`, [["Predicted scoring rate", `${(100 * p.pred).toFixed(1)}%`], ["Observed scoring rate", `${(100 * p.obs).toFixed(1)}%`], ["Shots", p.n.toLocaleString("en-GB")]]) })));
  g.push(s("text", { x: X(0.5), y: y0 + sz + 32, "text-anchor": "middle", class: "lab" }, "Predicted scoring rate"));
  g.push(s("text", { x: 10, y: Y(0.5), class: "lab", transform: `rotate(-90 10 ${Y(0.5)})`, "text-anchor": "middle" }, "Observed"));
  return frame(ch.title, g, sz + 44, "Dot size: number of shots in the band. Dashed diagonal: perfect calibration.", x0 + sz + 16);
}
const CHART = { bars, pairs, groups, interval, calib };

// ---------------------------------------------------------------------------------------------- the position matrix (relevance card)
function matrixBlock(M) {
  if (!M || !M.groups) return null;
  const A = analyst();
  const counts = h("div", { class: "tw" }, h("table", {}, [
    h("caption", { class: "small muted", style: "text-align:left" }, "Measures per position after the data check"),
    h("thead", {}, h("tr", {}, ["Position", "Used", "Noisy (Analyst only)", "Not relevant"].map((x) => h("th", { scope: "col" }, x)))),
    h("tbody", {}, M.groups.map((g) => h("tr", {}, [h("th", { scope: "row" }, g.group), h("td", {}, String(g.n_used)), h("td", {}, String(g.n_noisy)),
      h("td", {}, String(g.n_not_relevant))])))]));
  const lists = M.groups.map((g) => {
    const by = {};
    for (const u of g.used) (by[u.role] = by[u.role] || []).push(u);
    const nm = (u) => (A && typeof u.reliability === "number" ? `${u.name} (${u.reliability.toFixed(2)})` : u.name);
    return h("details", { class: "small" }, [h("summary", {}, `${g.group}: what we judge him on`),
      ...Object.keys(ROLE).filter((r) => by[r]).map((r) => h("p", {}, [h("strong", {}, `${ROLE[r]}: `), by[r].map(nm).join(", ")])),
      g.noisy.length ? h("p", { class: "muted" }, [h("strong", {}, "Too noisy to use: "), g.noisy.map(nm).join(", ")]) : null]);
  });
  return h("div", { class: "relm" }, [h("h4", {}, "The table"), counts, ...lists,
    A ? h("p", { class: "tiny muted" }, `Numbers in brackets: split-half reliability. Rule: ${M.rule}`) : null]);
}

// ---------------------------------------------------------------------------------------------- one model card
function budgetBlock(c, A) {                                             // v6.4: spending bands and the Signing Score (club value card)
  const B = c.budget;
  if (!B) return null;
  return h("div", { class: "callout small", "data-v64": "budget", style: "margin-top:12px" }, [h("strong", {}, B.title),
    h("ul", {}, [...B.scout.map((x) => h("li", {}, x)), ...(A ? B.analyst.map((x) => h("li", { class: "muted" }, x)) : [])])]);
}

function roleFitBlock(c, A) {                                           // v6.7: club role fit on the tactic fit card
  const B = c.role_fit;
  if (!B) return null;
  return h("div", { class: "callout small", "data-v67": "models", style: "margin-top:12px" }, [h("strong", {}, B.title),
    h("ul", {}, [...B.scout.map((x) => h("li", {}, x)), ...(A ? B.analyst.map((x) => h("li", { class: "muted" }, x)) : [])])]);
}

function card(c, M) {
  const A = analyst(), id = `m-${c.id}`;
  const head = h("div", { class: "row", style: "justify-content:space-between;align-items:flex-start;gap:10px;flex-wrap:wrap" }, [
    h("h2", { id: `${id}-t` }, c.title), chipV(c.verdict)]);
  const back = h("p", { class: "small", style: "margin-top:12px" }, [c.page_href ? h("a", { href: c.page_href, "data-link": "page" }, `${c.page_label || "Open the page"} →`) : null, c.page_href ? " · " : null,
    h("a", { href: c.report_href }, "Read this section in the Technical Report →")].filter(Boolean));
  const P = c.players;
  if (!A) {
    return h("article", { class: "panel mcard", id, tabindex: "-1", "aria-labelledby": `${id}-t` }, [head,
      h("p", { class: "vline" }, c.verdict_line),
      h("h3", {}, "What it measures"), h("p", {}, c.what.scout),
      h("h3", {}, "What it means for players"), h("ul", {}, P.scout.map((x) => h("li", {}, x))),
      h("p", { class: "small" }, [h("strong", {}, "How to read it: "), P.read]),
      h("p", { class: "small muted" }, [h("strong", {}, "What it does not say: "), P.not_say]), budgetBlock(c, A), roleFitBlock(c, A), back]);
  }
  const R = c.results, L = c.limits;
  return h("article", { class: "panel mcard", id, tabindex: "-1", "aria-labelledby": `${id}-t` }, [head,
    h("p", { class: "vline" }, c.verdict_line),
    h("h3", {}, "1 · What it measures"), h("p", {}, c.what.scout), rich("p", c.what.analyst, { class: "small muted" }),
    h("h3", {}, "2 · How it is calculated"), rich("p", c.how), c.formula ? rich("div", c.formula, { class: "formula", role: "math", "aria-label": "Formula" }) : null,
    h("h3", {}, "3 · Why this model"), rich("p", c.why),
    h("h3", {}, "4 · Results"), rich("p", R.text),
    R.metrics && R.metrics.length ? h("dl", { class: "mdefs small" }, R.metrics.flatMap((m) => [h("dt", {}, m.name), h("dd", {}, m.definition)])) : null,
    R.chart && CHART[R.chart.type] ? ((CH = { ...R.chart, id: c.id, model: c.title, sample: SAMPLE[c.id] }), CHART[R.chart.type](R.chart)) : null,
    c.matrix ? matrixBlock(M) : null,
    h("h3", {}, "5 · What it means for players"), h("ul", {}, [...P.scout.map((x) => h("li", {}, x)), ...P.analyst.map((x) => h("li", { class: "small muted" }, x))]),
    h("p", { class: "small" }, [h("strong", {}, "How a scout should read it: "), P.read]),
    h("p", { class: "small" }, [h("strong", {}, "What it does not say: "), P.not_say]),
    h("h3", {}, "6 · Limitations and status"), h("p", {}, L.text),
    L.pending.length ? h("p", { class: "small" }, [h("strong", {}, "Pending: "), L.pending.join(" ")]) : null,
    L.amendments.length ? h("p", { class: "small" }, [h("strong", {}, "Amendment history: "), L.amendments.join(" ")]) : null,
    budgetBlock(c, A), roleFitBlock(c, A), back]);
}

// ---------------------------------------------------------------------------------------------- summary table (B1)
function summaryTable(D) {
  const A = analyst();
  const cols = A ? D.columns : ["Model", "What it predicts or measures", "Verdict", "Report"];
  const link = (c) => h("a", { href: c.card_href, onclick: (e) => { e.preventDefault(); history.replaceState(null, "", c.card_href); jump(`m-${c.id}`); } }, c.title);
  return h("div", { class: "tw msum" }, h("table", {}, [
    h("caption", { class: "small muted", style: "text-align:left" }, `All ${D.cards.length} models, in the order of the cards below`),
    h("thead", {}, h("tr", {}, cols.map((x) => h("th", { scope: "col" }, x)))),
    h("tbody", {}, D.cards.map((c) => {
      const S = c.summary;
      const cells = A
        ? [h("th", { scope: "row" }, link(c)), h("td", {}, S.measures), h("td", {}, S.method), h("td", {}, S.data), h("td", {}, S.metric), h("td", {}, S.validation),
          h("td", {}, chipV(S.verdict)), h("td", {}, h("a", { href: c.report_href }, "Report"))]
        : [h("th", { scope: "row" }, link(c)), h("td", {}, S.measures), h("td", {}, chipV(S.verdict)), h("td", {}, h("a", { href: c.report_href }, "Report"))];
      return h("tr", {}, cells);
    }))]));
}

export async function render(el) {
  const D0 = await get("/v3/models");
  let V6 = null;
  try { V6 = await get("/v6/models"); } catch (e) { V6 = null; }   // v6: six more cards and glossary terms (app/v6.py)
  let V65 = null;
  try { V65 = await get("/v65/models"); } catch (e) { V65 = null; }   // v6.5: "Shot maps and zones" card and glossary terms (app/v65.py)
  const D1 = V6 ? { ...D0, cards: [...D0.cards, ...V6.cards], glossary: [...D0.glossary, ...V6.glossary] } : D0;
  const D = V65 ? { ...D1, cards: [...D1.cards, ...V65.cards], glossary: [...D1.glossary, ...V65.glossary] } : D1;
  const A = analyst();
  el.append(h("div", { class: "kicker" }, "Models"), h("h1", {}, "Model results"),
    h("p", { class: "muted" }, A
      ? `${D.cards.length} models: what each measures, how it is calculated, why it was chosen, how it did against its baseline, and what is still pending. `
        + `Every number is read from a saved result file (${D.n_numbers} numbers, each with its source recorded in ${D.source_file}).`
      : "What each model measures, what it means for players, and whether it passed its test. Switch to Analyst view for methods, formulas and metrics."));
  const H = D.how_we_test;
  el.append(h("section", { class: "panel howtest", "aria-labelledby": "howtest-t" }, [h("h2", { id: "howtest-t", style: "margin-top:0" }, "How we test"),
    h("ul", {}, H.plain.map((x) => h("li", {}, x))), A ? h("p", { class: "small muted" }, H.technical) : null]));
  el.append(sectionTitle("Summary", "All models at a glance"), summaryTable(D));
  el.append(h("nav", { class: "toc-models", "aria-label": "Models on this page" }, [
    ...D.cards.map((c) => h("a", { href: c.card_href, onclick: (e) => { e.preventDefault(); history.replaceState(null, "", c.card_href); jump(`m-${c.id}`); } },
      c.title.replace(/ \(.*\)$/, ""))),
    h("a", { href: "/models#glossary", onclick: (e) => { e.preventDefault(); jump("glossary"); } }, "Glossary")]));
  el.append(h("div", { class: "mcards" }, D.cards.map((c) => card(c, D.matrix))));
  el.append(h("section", { class: "panel gloss", id: "glossary", tabindex: "-1", style: "margin-top:18px" }, [
    sectionTitle("Reference", "Glossary"),
    h("dl", {}, D.glossary.flatMap((g) => [h("dt", {}, g.term),
      h("dd", {}, [g.plain, A ? rich("div", `Technical: ${g.technical}`, { class: "small muted" }) : null,
        h("div", { class: "small" }, ["Good value: ", g.good])])]))]));
  if (location.hash.startsWith("#m-") || location.hash === "#glossary") setTimeout(() => jump(location.hash.slice(1), true), 50);
}
