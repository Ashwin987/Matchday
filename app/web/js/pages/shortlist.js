import { get } from "../api.js";
import { h } from "../svg.js";
import { ci } from "../chart_interact.js";
import { analyst, kitStyle, numList, photoSlot, sectionTitle, view } from "../ui.js";
import { infoTip } from "../format.js";

// v6.4: the club's Full shortlist (/club/<id>/shortlist) and the "Why he's recommended for <Club>" section (player page, only with ?for=).
// Every number and sentence comes from /api/v64 (app/v64.py, built from app/data/v64 by app/build_data_v64.py).
const nn = (...xs) => xs.flat().filter((x) => x !== null && x !== undefined && x !== false && x !== "");
const AFF = { within: "within budget", stretch: "stretch" };

// four component bars (Impact, Style fit, Value, Risk): each bar is a v6.3 chart mark with a tooltip
export function scoreBars(comps, ctx, id) {
  return h("div", { class: "sbars", "data-chart": id, role: "list", "aria-label": `Signing Score components${ctx.name ? ` for ${ctx.name}` : ""}` }, comps.map((c) => {
    const v = c.value;
    const cls = v == null ? "ctx" : v >= 66 ? "hi" : v <= 33 ? "lo" : "mid";
    const tip = ci({ t: `${ctx.name}: ${c.label}`, s: ctx.scope, r: [["Score (0–100)", v == null ? "not available" : String(v)], ["From", c.raw], ["Weight", `${c.weight}%`]],
      note: c.missing ? `Not used: ${c.missing}` : "Percentile among this club's affordable candidates for the position" });
    return h("div", { class: "sbar", role: "listitem" }, [h("span", { class: "tiny sblab" }, c.label),
      h("span", { class: "pbar-wrap" }, [h("span", { class: `pbar ${cls}`, "data-ci": tip }, h("i", { style: `width:${Math.max(2, v == null ? 0 : v)}%` })),
        h("span", { class: "tiny pnum" }, v == null ? "n/a" : String(v))])]);
  }));
}

// v6.8: next to every Signing Score: "Rank n of N options for <Club>. Compared within this club's options; ..." (Scout: tooltip; Analyst: visible)
export function scoreContext(text, A = analyst()) {
  if (!text) return null;
  return A ? h("p", { class: "tiny muted", style: "margin:2px 0", "data-score-context": "visible" }, text)
    : h("span", { "data-score-context": "tooltip" }, infoTip(text, "About this score"));
}

const badge = (b) => h("span", { class: `tag tiny${b.key === "stretch" ? " stretch" : b.key === "minutes" ? " risk" : ""}`, "data-badge": b.key }, b.text);

function topCard(x, S, sec, A) {
  const ctx = { name: x.name, scope: `${S.team} · ${sec.noun} · signing score` };
  return h("article", { class: "panel scard", "data-player": String(x.player_id) }, nn(
    h("div", { class: "row", style: "justify-content:space-between;align-items:flex-start" }, [
      h("a", { class: "row", href: x.href, style: "gap:10px;align-items:center;text-decoration:none" }, [
        photoSlot({ name: x.name, initials: x.initials, col: null, size: 40 }),
        h("span", {}, [h("strong", {}, x.name), h("span", { class: "tiny muted", style: "display:block" }, `${x.club} · age ${x.age}`)])]),
      h("div", { class: "sscore", "aria-label": `Signing Score ${x.score} of 100` }, [h("span", { class: "big" }, String(x.score)), h("span", { class: "tiny muted" }, "/100"), A ? null : scoreContext(x.context, A)])]),
    A ? scoreContext(x.context, A) : null,
    h("div", { class: "row", style: "gap:6px;margin:6px 0" }, [h("span", { class: "tag tiny", "data-aff": x.affordability }, x.affordability_text), ...x.badges.filter((b) => b.key !== "stretch").map(badge)]),
    scoreBars(x.components, ctx, `shortlist-card-${sec.group.replace("/", "")}-${x.rank}`),
    h("p", { class: "small", style: "margin:8px 0 2px" }, x.points.text),
    h("p", { class: "tiny muted", style: "margin:2px 0" }, `Role: ${x.role}. ${x.takes}`),
    h("p", { class: "tiny", style: "margin:2px 0" }, `Fee ${x.fee} + wages ${x.wages} = ${x.total} · contract until ${x.contract}`),
    h("p", { class: "tiny muted", style: "margin:2px 0" }, x.fit),
    h("p", { class: "small callout", style: "margin:8px 0 0" }, x.reason),
    A && x.analyst ? h("details", { class: "tiny muted" }, [h("summary", {}, "Raw values"), numList(x.analyst)]) : null,
    h("p", { class: "small", style: "margin:8px 0 0" }, h("a", { href: x.href }, `Why he's recommended →`))));
}

const SORTS = { rank: (r) => r.rank, name: (r) => r.name, club: (r) => r.club, age: (r) => r.age, score: (r) => r.score, impact: (r) => r.impact, style: (r) => r.style,
  value: (r) => r.value, risk: (r) => r.risk, points: (r) => r.points, role: (r) => r.role, fee: (r) => r.fee_m, wages: (r) => r.wages_m, total: (r) => r.total_m,
  contract: (r) => r.contract_year, aff: (r) => r.affordability };
const COLS = [["#", "rank", 1], ["Player", "name", 0], ["Current club", "club", 0], ["Age", "age", 1], ["Score", "score", 1], ["Impact", "impact", 1], ["Style fit", "style", 1],
  ["Value", "value", 1], ["Risk", "risk", 1], ["Points here", "points", 1], ["Role", "role", 0], ["Fee", "fee", 1], ["Wages a year", "wages", 1], ["Total", "total", 1],
  ["Contract until", "contract", 0], ["Affordability", "aff", 0]];
const m1 = (v) => (v == null ? "n/a" : `£${v.toFixed(1)}m`);
const pc = (v) => (v == null ? "n/a" : String(Math.round(v)));

function readState(params) {
  return { age_min: params.get("age_min") || "", age_max: params.get("age_max") || "", aff: params.get("aff") === "within" ? "within" : "all",
    starter: params.get("starter") === "1", contract: params.get("contract") || "", all: params.get("all") === "1",
    sort: SORTS[params.get("sort")] ? params.get("sort") : "rank", dir: params.get("dir") === "desc" ? "desc" : (params.get("sort") ? "asc" : "asc") };
}
function writeState(tid, st) {
  const q = new URLSearchParams();
  if (st.age_min) q.set("age_min", st.age_min);
  if (st.age_max) q.set("age_max", st.age_max);
  if (st.aff === "within") q.set("aff", "within");
  if (st.starter) q.set("starter", "1");
  if (st.contract) q.set("contract", st.contract);
  if (st.all) q.set("all", "1");
  if (st.sort !== "rank" || st.dir !== "asc") { q.set("sort", st.sort); q.set("dir", st.dir); }
  history.replaceState(null, "", `/club/${tid}/shortlist${q.toString() ? `?${q}` : ""}`);
}
function filterRows(rows, st) {
  return rows.filter((r) => (!st.age_min || (r.age != null && r.age >= +st.age_min)) && (!st.age_max || (r.age != null && r.age <= +st.age_max))
    && (st.aff === "all" || r.affordability === "within") && (!st.starter || r.starter) && (!st.contract || String(r.contract_year) === st.contract));
}

function table(sec, st, redraw) {
  let rows = filterRows(sec.rows, st);
  const f = SORTS[st.sort], sgn = st.dir === "desc" ? -1 : 1;
  rows = rows.slice().sort((a, b) => { const x = f(a), y = f(b); if (x == null && y == null) return a.rank - b.rank; if (x == null) return 1; if (y == null) return -1; return (x < y ? -sgn : x > y ? sgn : 0) || a.rank - b.rank; });
  const n = rows.length;
  const shown = st.all ? rows : rows.slice(0, 50);
  const th = ([t, k, num]) => h("th", { scope: "col", class: num ? "num" : "", "aria-sort": st.sort === k ? (st.dir === "desc" ? "descending" : "ascending") : "none" },
    h("button", { type: "button", class: "linkish", "data-sort": k, onclick: () => { st.dir = st.sort === k && st.dir !== "desc" ? "desc" : "asc"; st.sort = k; redraw(); } },
      `${t}${st.sort === k ? (st.dir === "desc" ? " ▼" : " ▲") : ""}`));
  return h("div", {}, nn(
    h("p", { class: "tiny muted", "data-count": String(n) }, `${n} of ${sec.rows.length} affordable ${sec.plural} match the filters${!st.all && n > 50 ? "; top 50 shown" : ""}.`),
    n ? (analyst() ? h("p", { class: "tiny muted", "data-score-context": "table" }, `Score column: rank of ${sec.rows.length} options for this position. ${sec.context_rule || ""}`)
      : null) : null,
    n ? h("div", { class: "tw" }, h("table", { class: "ptable sltable", "data-group": sec.group }, [h("thead", {}, h("tr", {}, COLS.map(th))),
      h("tbody", {}, shown.map((r) => h("tr", { "data-player": String(r.player_id) }, [
        h("td", { class: "num" }, String(r.rank)), h("td", {}, h("a", { href: r.href }, r.name)), h("td", {}, r.club), h("td", { class: "num" }, r.age == null ? "n/a" : String(r.age)),
        h("td", { class: "num", title: r.context, "data-score-context": "cell" }, h("strong", {}, String(Math.round(r.score)))), h("td", { class: "num" }, pc(r.impact)), h("td", { class: "num" }, pc(r.style)),
        h("td", { class: "num" }, pc(r.value)), h("td", { class: "num" }, pc(r.risk)),
        h("td", { class: "num", title: `90% range ${r.points_lo90.toFixed(1)} to ${r.points_hi90.toFixed(1)}` }, `${r.points >= 0 ? "+" : "−"}${Math.abs(r.points).toFixed(1)}`),
        h("td", {}, r.role), h("td", { class: "num" }, m1(r.fee_m)), h("td", { class: "num" }, m1(r.wages_m)), h("td", { class: "num" }, m1(r.total_m)),
        h("td", {}, r.contract), h("td", {}, h("span", { class: `tag tiny${r.affordability === "stretch" ? " stretch" : ""}` }, AFF[r.affordability]))])))]))
      : h("p", { class: "small muted" }, sec.rows.length ? "No candidate matches these filters." : sec.empty),
    !st.all && n > 50 ? h("button", { type: "button", class: "ghost small", "data-show-all": "1", onclick: () => { st.all = true; redraw(); } }, `Show all ${n}`) : null));
}

function filters(st, redraw, years) {
  const inp = (label, k) => h("label", { class: "small" }, [label, h("input", { type: "number", min: "15", max: "45", inputmode: "numeric", value: st[k], style: "width:64px",
    "aria-label": label.trim(), "data-filter": k, onchange: (e) => { st[k] = e.target.value; redraw(); } })]);
  return h("div", { class: "controls", role: "group", "aria-label": "Shortlist filters" }, [inp("Age from ", "age_min"), inp(" to ", "age_max"),
    h("label", { class: "small" }, ["Budget ", h("select", { "data-filter": "aff", "aria-label": "Budget", onchange: (e) => { st.aff = e.target.value; redraw(); } }, [
      h("option", { value: "all", selected: st.aff === "all" }, "Include stretch"), h("option", { value: "within", selected: st.aff === "within" }, "Within budget only")])]),
    h("label", { class: "small" }, [h("input", { type: "checkbox", "data-filter": "starter", checked: st.starter, onchange: (e) => { st.starter = e.target.checked; redraw(); } }), " Starters only"]),
    h("label", { class: "small" }, ["Contract until ", h("select", { "data-filter": "contract", "aria-label": "Contract until", onchange: (e) => { st.contract = e.target.value; redraw(); } }, [
      h("option", { value: "", selected: !st.contract }, "Any"), ...years.map((y) => h("option", { value: String(y), selected: st.contract === String(y) }, String(y)))])])]);
}

export async function renderShortlist(el, tid, params) {
  const S = await get(`/v64/shortlist/${tid}?view=${view()}`);
  const A = analyst();
  const st = readState(params);
  const years = [...new Set(S.sections.flatMap((s) => s.rows.map((r) => r.contract_year)).filter((y) => y != null))].sort();
  el.append(h("section", { class: "cband", style: kitStyle(S.colours) }, [h("div", { class: "stripe", "aria-hidden": "true" }), h("div", { class: "in" }, nn(
    h("p", { class: "small" }, h("a", { href: `/club/${S.team_id}`, "data-back": "club" }, `← Back to ${S.team}`)),
    h("div", { class: "kicker" }, "Full shortlist"), h("h1", {}, `${S.team}: who to sign`),
    h("p", { class: "small", "data-band": S.band.method }, [S.band.text, " ", S.band.stretch_text, S.band.set_by_user ? h("span", { class: "tag tiny" }, "set by user") : null]),
    S.band.floor_text ? h("p", { class: "small muted" }, S.band.floor_text) : null,
    h("p", { class: "small" }, S.main_tactic.text),
    h("p", { class: "small muted", "data-score-line": "1" }, S.score_line),
    h("p", { class: "tiny muted" }, `${S.sentence} ${S.gap_note}`),
    A && S.band.analyst ? h("details", { class: "tiny muted" }, [h("summary", {}, "Band inputs"), numList(S.band.analyst)]) : null))]));
  if (A && S.analyst) {
    el.append(h("details", { class: "panel small", style: "margin-top:12px" }, [h("summary", {}, "Formulas and sources"),
      h("ul", {}, nn(Object.entries(S.analyst.formulas).map(([k, v]) => h("li", {}, [h("strong", {}, `${k.replace(/_/g, " ")}: `), v])),
        h("li", {}, [h("strong", {}, "percentile: "), S.analyst.percentile]), h("li", {}, [h("strong", {}, "goalkeepers: "), S.analyst.goalkeepers]),
        h("li", {}, [h("strong", {}, "eligible: "), S.analyst.eligible]), ...Object.entries(S.analyst.budget).map(([k, v]) => h("li", {}, [h("strong", {}, `${k.replace(/_/g, " ")}: `), v])),
        ...Object.entries(S.analyst.sources).map(([k, v]) => h("li", {}, [h("strong", {}, `source, ${k}: `), v]))))]));
  }
  const fbox = h("div", { style: "margin-top:12px" });
  const secs = S.sections.map((sec) => ({ sec, body: h("div") }));
  const redraw = () => {
    writeState(S.team_id, st);
    fbox.replaceChildren(filters(st, redraw, years));
    for (const { sec, body } of secs) body.replaceChildren(table(sec, st, redraw));
  };
  el.append(fbox);
  for (const { sec, body } of secs) {
    el.append(h("section", { class: "slsec", id: `pos-${sec.group.replace("/", "")}`, "data-group": sec.group }, nn(
      sectionTitle(sec.weakest ? "Weakest" : "Position", sec.noun.charAt(0).toUpperCase() + sec.noun.slice(1), sec.weakest ? h("span", { class: "tag risk", "data-weakest": "1" }, "Weakest") : null),
      h("p", { class: "small", "data-gap": "1" }, sec.gap_text),
      sec.top3.length ? h("div", { class: "grid3" }, sec.top3.map((x) => topCard(x, S, sec, A))) : h("p", { class: "small muted", "data-empty": "1" }, sec.empty || "No affordable option for this position."),
      sec.rows.length ? h("h3", { style: "margin-top:14px" }, `Full list (${sec.rows.length})`) : null,
      sec.rows.length ? body : null,
      A && sec.analyst ? h("p", { class: "tiny muted" }, `Not shown: ${sec.analyst.excluded.no_value} without an estimated value, ${sec.analyst.excluded.beyond} beyond the band, ${sec.analyst.excluded.fee_floor} below the fee floor, ${sec.analyst.excluded.at_club} already at the club (of ${sec.analyst.club_value_rows} club-value rows).`) : null)));
  }
  redraw();
}

// ---------------------------------------------------------------------------------------------- "Why he's recommended for <Club>"
export async function whySection(P, forId, from) {
  let W;
  try { W = await get(`/v64/why/${P.player_id || P.id}?for=${forId}&view=${view()}`); } catch (e) { return h("section", { class: "panel", "data-why": "error" }, h("p", { class: "err" }, e.message)); }
  const A = analyst();
  const back = from === "shortlist" ? W.links.shortlist : W.links.club;
  const box = h("section", { class: "panel why", id: "why-recommended", "data-why": W.available ? "1" : "0", style: "margin-bottom:18px" });
  box.append(h("div", { class: "kicker" }, "Recommendation"), h("h2", { style: "margin-top:2px" }, W.title));
  if (!W.available) { box.append(h("p", { class: "small" }, W.message), h("p", { class: "small" }, h("a", { href: back.href, "data-back": from || "club" }, `← ${back.text}`))); return box; }
  const name = P.name;
  box.append(h("p", { class: "summary", "data-why-summary": "1" }, W.summary),
    h("div", { class: "row", style: "gap:14px;align-items:center;flex-wrap:wrap" }, [
      h("div", { class: "sscore", "aria-label": `Signing Score ${W.score.value} of 100` }, [h("span", { class: "big" }, String(W.score.value)), h("span", { class: "tiny muted" }, "/100")]),
      h("div", {}, [h("p", { class: "small", style: "margin:0" }, [W.score.text, A ? null : " ", A ? null : scoreContext(W.score.context, A)]), A ? scoreContext(W.score.context, A) : null,
        h("p", { class: "tiny muted", style: "margin:0" }, W.score.label)]),
      ...W.badges.map(badge)]),
    scoreBars(W.score.components, { name, scope: `${W.team} · signing score` }, "why-score"));
  const block = (title, lines, extra) => h("div", { class: "whyblk" }, nn(h("h3", {}, title), h("ul", { class: "small" }, lines.filter(Boolean).map((l) => h("li", {}, l))), extra || null));
  const parts = [block("What he adds", [W.adds.points, `Role: ${W.adds.role}. ${W.adds.takes}`, W.adds.minutes, W.adds.gap])];
  if (W.improves) {
    parts.push(block("Where he improves them", [...W.improves.better.map((x) => x.text + "."), ...W.improves.weaker.map((x) => x.text + ".")],
      h("p", { class: "tiny muted" }, `Compared with ${W.improves.against}. ${W.improves.note}`)));
  } else parts.push(block("Where he improves them", ["No key-measure comparison is available for him or the players he'd replace."]));
  const S = W.style;
  if (S.gk) parts.push(block("How he fits their style", [S.text]));
  else if (S.fit != null) {
    parts.push(block("How he fits their style", [S.text, S.helps.length ? `Helps: ${S.helps.map((x) => x.replace(/ helps$/, "")).join(", ")}.` : null,
      S.hurts.length ? `Hurts: ${S.hurts.map((x) => x.replace(/ hurts$/, "")).join(", ")}.` : null, S.vs_replaced],
      h("div", { "data-chart": "why-tactic-shares", class: "sbars", role: "list", "aria-label": "Share of league matches by tactic" }, S.shares.map((x) => h("div", { class: "sbar", role: "listitem" }, [
        h("span", { class: "tiny sblab" }, x.label), h("span", { class: "pbar-wrap" }, [h("span", { class: "pbar ctx", "data-ci": ci({ t: `${W.team}: ${x.label}`, s: "2025-26 and 2026-27 (rounds 1-10) league matches", r: [["Share of matches", `${x.share}%`]] }) },
          h("i", { style: `width:${Math.max(2, x.share)}%` })), h("span", { class: "tiny pnum" }, `${x.share}%`)])])))));
  } else parts.push(block("How he fits their style", [S.text]));
  parts.push(block("Cost", [`Fee ${W.cost.fee}; wages ${W.cost.wages}; total ${W.cost.total}.`, `Contract until ${W.cost.contract}.`, `${W.cost.per10m}.`,
    `${W.cost.affordability_text.charAt(0).toUpperCase()}${W.cost.affordability_text.slice(1)}. ${W.cost.band}`, A ? `Sources: ${W.cost.source}.` : null]));
  parts.push(block("Risks", W.risks));
  box.append(h("div", { class: "grid2 whygrid" }, parts));
  if (A && W.analyst) box.append(h("details", { class: "tiny muted" }, [h("summary", {}, "Numbers and sources"), numList(Object.fromEntries(Object.entries(W.analyst).filter(([k]) => k !== "formulas" && k !== "sources"))),
    h("ul", {}, [...Object.entries(W.analyst.formulas).map(([k, v]) => h("li", {}, `${k.replace(/_/g, " ")}: ${v}`)), ...Object.entries(W.analyst.sources).map(([k, v]) => h("li", {}, `source, ${k}: ${v}`))])]));
  box.append(h("p", { class: "small", style: "margin-top:10px" }, [h("a", { href: back.href, "data-back": from || "club" }, `← ${back.text}`), from === "shortlist" ? null : [" · ", h("a", { href: W.links.shortlist.href }, "Full shortlist →")]]));
  return box;
}
