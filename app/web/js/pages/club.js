import { get } from "../api.js";
import * as F from "../format.js";
import { h, s, figure, bars, intervals } from "../svg.js";
import { analyst, kitStyle, meta, metricLine, n1, numList, photoSlot, sectionTitle, sg, verdictChip, view } from "../ui.js";
import { teamV6 } from "./v6.js";
import { renderShortlist } from "./shortlist.js";
import { teamShots } from "./shots.js";

// CLUB: band, one-sentence summary, XI board, "If <MVP> left", where to strengthen (bargains, hidden gems, most points added), rest defence.
const SPOT = { GK: [[50, 91]], FB: [[13, 70], [87, 70]], CB: [[35, 77], [65, 77]], "DM/CM": [[34, 56], [66, 56]], W: [[14, 30], [86, 30]], AM: [[50, 36]], ST: [[50, 12]] };

function board(C, M) {
  const col = M.clubs[String(C.team_id)];
  const wrap = h("div", { class: "board", role: "group", "aria-label": `${C.team} most-used XI (${C.formation}); select a player to open his page` });
  const lines = s("svg", { viewBox: "0 0 68 100", preserveAspectRatio: "none", "aria-hidden": "true" }, [
    s("rect", { x: 1, y: 1, width: 66, height: 98, fill: "none", stroke: "#4D5F8F", "stroke-width": 0.4 }),
    s("line", { x1: 1, x2: 67, y1: 50, y2: 50, stroke: "#4D5F8F", "stroke-width": 0.4 }),
    s("circle", { cx: 34, cy: 50, r: 8, fill: "none", stroke: "#4D5F8F", "stroke-width": 0.4 }),
    s("rect", { x: 14, y: 83, width: 40, height: 16, fill: "none", stroke: "#4D5F8F", "stroke-width": 0.4 }),
    s("rect", { x: 14, y: 1, width: 40, height: 16, fill: "none", stroke: "#4D5F8F", "stroke-width": 0.4 })]);
  wrap.append(lines);
  for (const p of C.xi) {
    const [x, y] = SPOT[p.slot][p.index] || [50, 50];
    if (!p.player_id) { wrap.append(h("div", { class: "token", style: `left:${x}%;top:${y}%` }, h("span", { class: "nm muted" }, `no ${p.slot}`))); continue; }
    wrap.append(h("a", { class: "token", href: `#/player/${p.player_id}?season=${C.season}`, style: `left:${x}%;top:${y}%`,
      "aria-label": `${p.name}, ${p.group}${p.out_of_position ? " (out of position)" : ""}, ${n1(p.PAR)} points above a fringe player` }, [
      photoSlot({ name: p.name, initials: p.initials, photo: p.photo, col, size: 42 }), h("span", { class: "nm" }, p.name.split(" ").slice(-1)[0]),
      h("span", { class: "pb" }, analyst() ? `${sg(p.PAR)} [${n1(p.PAR_lo)}, ${n1(p.PAR_hi)}]` : sg(p.PAR)), p.out_of_position ? h("span", { class: "oop" }, "out of position") : null]));
  }
  return wrap;
}

async function ifLeft(C) {
  const m = C.mvp;
  const box = h("section", { class: "panel" }, [h("h2", { style: "margin-top:0" }, `If ${m.mvp} left`)]);
  try {
    const D = await get(`/v3/departure?player=${m.mvp_player_id}&season=${encodeURIComponent(C.season)}&team_id=${C.team_id}`);
    box.append(h("p", { class: "small muted" }, `He carries ${Math.round(100 * m.dependency)}% of the squad's positive value.`),
      ...D.sentences.map((x) => h("p", { class: "callout", style: "margin:8px 0" }, x.scout)),
      analyst() ? h("p", { class: "small" }, [`Versus replacement: ${F.interval(D.vs_replacement.points, D.vs_replacement.lo90, D.vs_replacement.hi90)} points · Versus average: ${F.interval(D.vs_average.points, D.vs_average.lo90, D.vs_average.hi90)} points · Minutes: ${F.minutes(D.minutes)} · Share of the squad's positive value: ${F.pct(100 * m.dependency)}`, F.infoTip(D.k_note)]) : "",
      h("p", { class: "small" }, h("a", { href: `#/player/${m.mvp_player_id}?season=${C.season}` }, `Try other replacements on ${m.mvp}'s page →`)));
  } catch (e) { box.append(h("p", { class: "err" }, e.message)); }
  return box;
}

export async function render(el, [tid, sub], params) {
  if (!tid) { location.hash = "#/clubs"; return; }
  if (sub === "shortlist") return renderShortlist(el, tid, params);          // v6.4: the club's Full shortlist
  const M = await meta();
  const season = params.get("season");
  const C = await get(`/v3/club/${tid}?view=${view()}${season ? `&season=${encodeURIComponent(season)}` : ""}`);
  const col = C.colours;
  const A = analyst();
  el.append(h("section", { class: "cband", style: kitStyle(col) }, [h("div", { class: "stripe", "aria-hidden": "true" }), h("div", { class: "in" }, [
    h("div", { class: "row", style: "justify-content:space-between" }, [h("div", { class: "kicker" }, `${C.season}${C.partial ? " (rounds 1-10)" : ""} · ${C.table.rank}. place · ${C.table.points} pts`),
      h("label", { class: "small muted" }, ["Season ", h("select", { "aria-label": "Season", onchange: (e) => (location.hash = `#/club/${tid}?season=${e.target.value}`) },
        C.seasons.map((x) => h("option", { value: x, selected: x === C.season }, x)))])]),
    h("h1", {}, C.team), h("p", { class: "small muted" }, C.managers.length ? `Manager${C.managers.length > 1 ? "s" : ""}: ${C.managers.join(", ")}` : ""),
    h("p", { class: "small" }, h("a", { href: `/styles/team/${C.team_id}?season=${encodeURIComponent(C.season)}` }, "How they play: Teams & styles page →")),
    h("div", { class: "row" }, C.tags.map((t) => h("span", { class: "tag" }, t))),
    h("p", { class: "summary", style: "margin-top:12px" }, [h("span", { class: "kicker", style: "display:block" }, `${C.team} in one sentence`), C.sentence]),
    A ? h("details", { class: "small muted" }, [h("summary", {}, "Sentence inputs"), numList({ style: C.sentence_analyst.style, mvp: C.sentence_analyst.mvp, dependency: C.sentence_analyst.dependency, need: C.sentence_analyst.need, archetype: C.analyst.archetype })]) : null])]));
  el.append(h("div", { class: "grid2", style: "margin-top:18px;align-items:start" }, [
    h("section", { class: "panel" }, [h("h2", { style: "margin-top:0" }, `Most-used XI (${C.formation})`), board(C, M),
      h("p", { class: "tiny muted", style: "margin-top:8px" }, "Most minutes per position slot this season; gold badge = points above a fringe player. Select a player to open his page.")]),
    await ifLeft(C)]));
  // where to strengthen: best club value (Part 1), then hidden gems with their club value
  const CV = C.club_value || {};
  const pts = (x) => (x ? `${sg(x.club_points)} pts${A ? ` [${n1(x.club_points_lo90)}, ${n1(x.club_points_hi90)}]` : ""}` : "");
  const pchip = (d, extra) => h("a", { class: "chip", href: d.href || `#/player/${d.player_id}`, style: "margin:4px 6px 0 0" }, [h("span", { class: "photo", style: "width:20px;height:20px;font-size:9px", "aria-hidden": "true" }, d.initials), `${d.name} · ${d.team}${extra ? ` · ${extra}` : ""}`,
    d.stretch ? h("span", { class: "tag tiny stretch", "data-badge": "stretch", style: "margin-left:6px" }, "stretch") : null]);
  const BU = C.budget;                                                    // v6.4: lists within the club's spending band
  const none = (old) => h("p", { class: "small muted", "data-empty": "1" }, BU ? (BU.available ? BU.empty : BU.note) : old);
  el.append(sectionTitle("Where to strengthen", "Three weakest positions"),
    ...(CV.available ? [h("p", { class: "small muted" }, [verdictChip("DESCRIPTIVE", CV.verdict_plain), " ", CV.copy, " ", CV.note, BU ? ` ${BU.sentence}` : "", A && CV.ppg ? ` Club points per goal ${CV.ppg.ppg.toFixed(3)} [${CV.ppg.ppg_lo90.toFixed(3)}, ${CV.ppg.ppg_hi90.toFixed(3)}].` : ""])] : []),
    h("div", { class: "grid3" }, C.strengthen.map((w) => h("section", { class: "panel" }, [
    h("h3", {}, w.noun.charAt(0).toUpperCase() + w.noun.slice(1)), h("p", {}, w.scout), A ? h("p", { class: "tiny muted" }, `positional strength ${sg(w.points_per38, 2)} points per 38 vs a league-average group`) : null,
    h("div", { class: "kicker", style: "margin-top:8px" }, "Bargains (value for money)"),
    ...((w.bargains || []).length ? w.bargains.map((d) => pchip(d, `£${(d.market_value_gbp / 1e6).toFixed(1)}m (${d.value_source}, ${d.value_date})${d.club_value ? ` · ${pts(d.club_value)} here` : ""}${A && d.club_value_per_10m != null ? ` · ${d.club_value_per_10m.toFixed(2)} per £10m` : ""}`))
      : [none("Waiting for market values.")]),
    h("div", { class: "kicker", style: "margin-top:8px" }, "Hidden gems (by performance)"),
    w.diamonds.some((d) => d.price_note) ? h("p", { class: "tiny muted" }, w.diamonds.find((d) => d.price_note).price_note) : null,
    ...(w.diamonds.length ? w.diamonds.map((d) => pchip(d, `${d.age}${A ? ` · gem score ${sg(d.score_par38)}` : ""}${d.club_value ? ` · ${pts(d.club_value)} here` : ""}`)) : [none("No hidden gem in this position.")]),
    CV.available ? h("div", { class: "kicker", style: "margin-top:8px" }, `Most points added to ${C.team}`) : null,
    ...(CV.available ? (w.best_value.length ? w.best_value.map((d) => pchip(d, `${pts(d)} · ${d.label}`)) : [none("Nobody would add points here.")]) : [])]))),
    ...(BU && BU.available ? [h("p", { style: "margin-top:12px" }, h("a", { class: "btn-outline", href: BU.shortlist_href, "data-shortlist": "1" }, "Full shortlist →"))] : []));
  // v6: set pieces and the three named tactics
  try { const box = h("div", { id: "setpieces" }); await teamV6(box, tid, C.season, ["setpieces", "tactics"]); if (box.childNodes.length) { el.append(sectionTitle("Set pieces and tactics", "Set pieces · tactic fit"), box); if (location.hash === "#setpieces") setTimeout(() => box.scrollIntoView({ block: "start" }), 50); } } catch (e) { /* no v6 data */ }
  try { await teamShots(el, tid, C.season, "club"); } catch (e) { /* no v6.5 data */ }   // v6.5: Shots for / against
  // rest defence
  if (C.rest_defence) {
    const R = C.rest_defence;
    el.append(sectionTitle("After losing the ball", "Rest defence", h("span", { class: "row" }, [verdictChip("DESCRIPTIVE", R.verdict_plain), h("span", { class: "small muted" }, R.label)])),
      h("section", { class: "panel" }, [...R.items.map(metricLine), h("p", { class: "tiny muted" }, `${R.turnovers.toLocaleString()} turnovers. ${R.note}`),
        A ? numList({ rest_defence_score: R.analyst.rest_defence_score, rest_defence_rank: R.analyst.rest_defence_rank, ...Object.fromEntries(Object.entries(R.analyst.all).map(([k, v]) => [`above_${k}`, v])) }) : null]));
  }
  if (A) {
    const ax = Object.entries(C.analyst.axes).map(([k, v], i) => ({ label: `${k}: ${C.analyst.axis_names[k] || v.phrase}`, value: v.z, color: v.z >= 0 ? "var(--blue)" : "var(--orange)" }));
    el.append(sectionTitle("Analyst", "Style axes and positional ratings"), h("div", { class: "grid2" }, [
      h("section", { class: "panel" }, figure("Style axes (season z-scores)", "z-score vs league teams, opponent-adjusted ratings", "Phrases in the tags above come from these axes.",
        intervals(ax.map((r) => ({ ...r, what: "z-score vs league teams" })), { left: 260, d: 2, sub: `${C.team} · ${C.season}` }), null, { id: "club-style-axes", scope: `${C.season} · ${C.team}, all league matches` })),
      h("section", { class: "panel" }, figure("Positional strength", "points per 38 matches vs a league-average group", "Below zero = weaker than an average group.",
        intervals(C.analyst.positions.filter((p) => p.ranked).map((p) => ({ label: p.group, value: p.points_per38, what: "Points per 38 matches vs an average group", color: p.points_per38 >= 0 ? "var(--blue)" : "var(--orange)" })),
          { left: 90, d: 2, sub: `${C.team} · ${C.season}` }), null, { id: "club-positions", scope: `${C.season} · ${C.team}, ranked position groups` }))]),
      h("p", { class: "small" }, [h("a", { href: `/styles/team/${tid}?season=${C.season}` }, "Full style page (match by match, manager changes, block height) →"), " · ",
        h("a", { href: `#/value?season=${C.season}` }, "PAR tables →")]));
  }
}
