import { get } from "../api.js";
import { h, s, legend, CAT } from "../svg.js";
import { ci } from "../chart_interact.js";
import { analyst, sectionTitle } from "../ui.js";

// v6.5 SHOTS: shot maps and shot zones (app/v65.py; config/shot_zones_v1.json).
//   playerShots(el, pid, season)        the "Shots" panel on a player's Overview (every player with 1+ non-penalty shot)
//   teamShots(el, tid, season)          the "Shots" section (tabs Shots for / Shots against) on the team page and the club page
//   leagueShots(el, season)             the league view on Teams & styles: zone profiles of every team, where goals come from
// Every table is aggregated in the browser from the shot list and the league cube with the same filters; with no filter the
// numbers equal the saved tables (checked by app/screens_v65.py), and team rows then carry their 90% match-bootstrap ranges.

const ZID = ["six_yard", "central_box", "left_box", "right_box", "edge_central", "outside_central", "outside_wide"];
const SID = ["open_play", "counter", "set_piece", "direct_fk"];
const BODYCOL = { foot: "var(--text)", header: "var(--gold)", other: "var(--c5)" };
const BODYLAB = { foot: "Foot", header: "Header", other: "Other" };
const MIN_COLOUR = 5;                                                    // zones with fewer shots are not coloured
const PL = 68, PD = 36;                                                  // drawn goal-up: width 68 m, 36 m from the goal line (longer shots sit on the bottom edge)
const sx = (y) => PL - y;                                                // the shooter's left (y > 34) on the left of the drawing
const sy = (x) => Math.min(PD - 0.6, 105 - x);
const ok = (v) => v !== null && v !== undefined && Number.isFinite(+v);
const f = (v, d = 2) => (ok(v) ? Number(v).toFixed(d) : "–");
const pc = (v, d = 0) => (ok(v) ? `${Number(v).toFixed(d)}%` : "–");
const sgn = (v, d = 2) => (ok(v) ? `${v > 0 ? "+" : v < 0 ? "−" : "±"}${Math.abs(v).toFixed(d)}` : "–");
const seasonLabel = (se) => (se === "2026-27" ? "2026-27 (rounds 1-10)" : se);
const pair = (a, b, d) => { let x = f(a, d), y = f(b, d); if (x === y && ok(a) && ok(b)) { x = f(a, d + 1); y = f(b, d + 1); } return [x, y]; };

// zone rectangles in drawing coordinates (x = across, y = metres from the goal line)
const RECTS = {
  six_yard: [[34 - 9.16, 0, 18.32, 5.5]],
  central_box: [[34 - 9.16, 5.5, 18.32, 11]],
  left_box: [[34 - 20.16, 0, 11, 16.5]],
  right_box: [[34 + 9.16, 0, 11, 16.5]],
  edge_central: [[34 - 20.16, 16.5, 40.32, 8.5]],
  outside_central: [[34 - 20.16, 25, 40.32, PD - 25]],
  outside_wide: [[0, 0, 34 - 20.16, PD], [34 + 20.16, 0, 34 - 20.16, PD]],
};

// ---------------------------------------------------------------------------------------------- aggregation
function blank() { return { n: 0, g: 0, x: 0 }; }
function filt(F) {
  return (sh) => (F.sit === "all" || sh.s === F.sit) && (F.body === "all" || sh.b === F.body) && (F.state === "all" || sh.st === F.state);
}
export function aggregate(shots, cube, F) {
  const U = { total: blank(), zones: {}, sits: {}, cells: {} }, L = { total: blank(), zones: {}, sits: {}, cells: {} };
  for (const z of ZID) { U.zones[z] = blank(); L.zones[z] = blank(); }
  for (const t of SID) { U.sits[t] = blank(); L.sits[t] = blank(); }
  const add = (o, n, g, x) => { o.n += n; o.g += g; o.x += x; };
  const keep = filt(F);
  for (const sh of shots) {
    if (sh.se !== F.season || !keep(sh)) continue;
    add(U.total, 1, sh.g, sh.xg); add(U.zones[sh.z], 1, sh.g, sh.xg); add(U.sits[sh.s], 1, sh.g, sh.xg);
    add(U.cells[`${sh.z}|${sh.s}`] ||= blank(), 1, sh.g, sh.xg);
  }
  for (const [z, t, b, st, n, g, x] of cube) {
    if ((F.sit !== "all" && t !== F.sit) || (F.body !== "all" && b !== F.body) || (F.state !== "all" && st !== F.state)) continue;
    add(L.total, n, g, x); add(L.zones[z], n, g, x); add(L.sits[t], n, g, x); add(L.cells[`${z}|${t}`] ||= blank(), n, g, x);
  }
  return { U, L };
}
function measures(o, tot, lo, ltot, k, matches, lmatches) {
  const r = { shots: o.n, goals: o.g, npxg: o.x, nps: o.n ? o.x / o.n : null, conv: o.n ? (100 * o.g) / o.n : null,
    share: tot.n ? (100 * o.n) / tot.n : null, gshare: tot.g ? (100 * o.g) / tot.g : null,
    l_nps: lo.n ? lo.x / lo.n : null, l_conv: lo.n ? (100 * lo.g) / lo.n : null, l_share: ltot.n ? (100 * lo.n) / ltot.n : null, l_gshare: ltot.g ? (100 * lo.g) / ltot.g : null };
  r.shrunk = o.n && lo.n ? (100 * (o.g + (k * lo.g) / lo.n)) / (o.n + k) : null;   // not shown for a zone with no shots
  r.diff = ok(r.nps) && ok(r.l_nps) ? r.nps - r.l_nps : null;
  if (matches) { r.pm = o.n / matches; r.l_pm = lmatches ? lo.n / lmatches : null; }
  return r;
}

// ---------------------------------------------------------------------------------------------- pitch
function zoneFill(r) {
  if (!r || r.shots < MIN_COLOUR || !ok(r.nps) || !ok(r.l_nps) || !r.l_nps) return { fill: "none", op: 0 };
  const t = Math.max(-1, Math.min(1, (r.nps / r.l_nps - 1) / 0.5));
  return { fill: t >= 0 ? "var(--over)" : "var(--under)", op: 0.08 + 0.6 * Math.abs(t) };
}
function pitch(view, rows, shots, F, labels, sub, onZone) {
  const svg = s("svg", { viewBox: `-1 -3 ${PL + 2} ${PD + 4}`, class: "pitch shotpitch", "data-chart": "shot-map", style: "width:100%;max-width:560px" });
  svg.append(s("rect", { x: 0, y: 0, width: PL, height: PD, fill: "var(--pitch)" }));
  const zl = Object.fromEntries(labels.zones.map((z) => [z.id, z.label]));
  const zg = s("g", { "data-layer": "zones" });
  for (const z of ZID) {
    const r = rows[z], { fill, op } = zoneFill(r);
    for (const [x, y, w, hh] of RECTS[z]) {
      const rect = s("rect", { x, y, width: w, height: hh, fill: fill === "none" ? "var(--pitch)" : fill, "fill-opacity": op.toFixed(3), stroke: "var(--pitch-line)", "stroke-width": 0.25,
        class: `szone${F.zone === z ? " on" : ""}`, "data-zone": z, "data-series": "zone",
        "data-ci": ci({ t: zl[z], s: sub, r: [["Shots", String(r.shots)], ["Goals", String(r.goals)], ["npxG", f(r.npxg, 2)], ["npxG per shot", f(r.nps, 3)],
          ["League npxG per shot", f(r.l_nps, 3)], ["Share of shots", pc(r.share)], r.shots < MIN_COLOUR ? ["Colour", `none (fewer than ${MIN_COLOUR} shots)`] : null].filter(Boolean),
          note: "Click to list these shots" }) });
      rect.addEventListener("click", () => onZone(z));
      rect.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); onZone(z); } });
      zg.append(rect);
    }
  }
  svg.append(zg);
  const lab = s("g", { "data-layer": "zone-labels", "pointer-events": "none" });
  const LPOS = { six_yard: [34, 3.6], central_box: [34, 15.4], left_box: [34 - 14.66, 15.4], right_box: [34 + 14.66, 15.4], edge_central: [34, 23.9], outside_central: [34, PD - 1.2], outside_wide: [6.9, PD - 1.2] };
  for (const z of ZID) {
    const r = rows[z];
    if (!r.shots) continue;
    lab.append(s("text", { x: LPOS[z][0], y: LPOS[z][1], "text-anchor": "middle", class: "zlab" }, `${f(r.nps, 2)}${ok(r.l_nps) ? ` (${f(r.l_nps, 2)})` : ""}`));
  }
  const lines = s("g", { fill: "none", stroke: "var(--pitch-line)", "stroke-width": 0.35, "pointer-events": "none" });
  lines.append(s("rect", { x: 0, y: 0, width: PL, height: PD }), s("rect", { x: 34 - 20.16, y: 0, width: 40.32, height: 16.5 }), s("rect", { x: 34 - 9.16, y: 0, width: 18.32, height: 5.5 }),
    s("line", { x1: 34 - 3.66, x2: 34 + 3.66, y1: -0.8, y2: -0.8, "stroke-width": 1.2 }), s("circle", { cx: 34, cy: 11, r: 0.3, fill: "var(--pitch-line)" }),
    s("path", { d: `M ${34 - 7.3} 16.5 A 9.15 9.15 0 0 0 ${34 + 7.3} 16.5` }));
  svg.append(lines);
  const g = s("g", { "data-layer": "shots" });
  const keep = filt(F);
  const sel = shots.filter((sh) => sh.se === F.season && keep(sh)).sort((a, b) => b.xg - a.xg);   // big circles first, small ones on top
  for (const sh of sel) {
    const col = BODYCOL[sh.b] || BODYCOL.other;
    g.append(s("circle", { cx: sx(sh.y), cy: sy(sh.x), r: Math.max(0.45, 2.8 * Math.sqrt(sh.xg)), fill: sh.g ? col : "none", "fill-opacity": sh.g ? 0.9 : null,
      stroke: col, "stroke-width": 0.32, class: `shot${F.zone && sh.z !== F.zone ? " dim" : ""}`, "data-shot": sh.id, "data-zone": sh.z, "data-series": sh.b,
      "data-ci": ci({ t: `${labels.outcomes[sh.o]}${sh.p ? `: ${sh.p}` : ""}`, s: `${sh.t} v ${sh.opp} (${sh.h ? "home" : "away"}), ${sh.d}`,
        r: [["xG", sh.xg.toFixed(3)], ["Outcome", labels.outcomes[sh.o]], ["Zone", zl[sh.z]], ["Situation", sitLab(labels, sh.s)], ["Body part", labels.body[sh.bp] || sh.bp],
          ["Match", `${sh.h ? `${sh.t} v ${sh.opp}` : `${sh.opp} v ${sh.t}`}, ${sh.d}`], ["Opponent", sh.opp], ["Minute", `${sh.min}'`], ["Game state", labels.states[sh.st]]] }) }));
  }
  svg.append(g, lab);
  return { svg, n: sel.length };
}
const sitLab = (labels, id) => (labels.situations.find((x) => x.id === id) || {}).label || id;

// ---------------------------------------------------------------------------------------------- tables
function zoneTable(view, rows, labels, opts) {
  const A = analyst(), team = !!opts.matches, R = opts.ranges;          // R: server rows with range90 (full-season view only)
  const head = ["Zone", "Shots", "Goals", "npxG", "npxG per shot", "League npxG per shot", "vs league", "Share of shots", "League share",
    team ? "Per match" : null, team ? "League per match" : null, "Conversion (noisy)", A ? "Shrunk conversion" : null, A ? "Share of goals" : null, A ? "League conversion" : null,
    A && R ? "90% range (npxG per shot vs league)" : null].filter(Boolean);
  const zl = Object.fromEntries(labels.zones.map((z) => [z.id, z.label]));
  const tr = (z, r) => h("tr", { "data-zone": z, class: opts.zone === z ? "on" : "", tabindex: "0", onclick: () => opts.onZone(z), onkeydown: (e) => { if (e.key === "Enter") opts.onZone(z); } }, [
    h("th", { scope: "row" }, zl[z]), td("shots", String(r.shots)), td("goals", String(r.goals)), td("npxg", f(r.npxg, 2)), td("nps", f(r.nps, A ? 3 : 2)), td("l_nps", f(r.l_nps, A ? 3 : 2)),
    td("diff", sgn(r.diff, A ? 3 : 2)), td("share", pc(r.share)), td("l_share", pc(r.l_share)),
    team ? td("pm", f(r.pm, 2)) : null, team ? td("l_pm", f(r.l_pm, 2)) : null,
    td("conv", pc(r.conv, 1)), A ? td("shrunk", pc(r.shrunk, 1)) : null, A ? td("gshare", pc(r.gshare)) : null, A ? td("l_conv", pc(r.l_conv, 1)) : null,
    A && R ? td("rng", rng(R.zones[z])) : null].filter(Boolean));
  return h("div", { class: "tw" }, h("table", { class: "small stable", "data-shot-table": "zones" }, [
    h("caption", { class: "tiny muted", style: "text-align:left" }, `By zone. League = ${opts.compare}. Conversion is ${labels.noisy}${A ? `; shrunk toward the league zone rate with k = ${labels.k} shots` : ""}. Click a zone to list its shots.`),
    h("thead", {}, h("tr", {}, head.map((x, i) => h("th", { scope: "col", class: i ? "num" : "" }, x)))), h("tbody", {}, ZID.map((z) => tr(z, rows[z])))]));
}
const td = (k, v) => h("td", { class: "num", "data-k": k }, v);
const rng = (row) => { const r = row && row.range90 && row.range90.npxg_per_shot; return r ? `${sgn(r[0], 3)} to ${sgn(r[1], 3)}${row.clear.npxg_per_shot ? " (clear)" : ""}` : "–"; };

function sitTable(rows, labels, opts) {
  const A = analyst();
  return h("div", { class: "tw" }, h("table", { class: "small stable", "data-shot-table": "situations" }, [
    h("caption", { class: "tiny muted", style: "text-align:left" }, `By situation. Penalties are not included (${opts.pen}).`),
    h("thead", {}, h("tr", {}, ["Situation", "Shots", "Goals", "npxG", "npxG per shot", "League npxG per shot", "Share of shots", "League share", A ? "Share of goals" : null, A ? "League share of goals" : null]
      .filter(Boolean).map((x, i) => h("th", { scope: "col", class: i ? "num" : "" }, x)))),
    h("tbody", {}, SID.map((t) => { const r = rows[t]; return h("tr", { "data-sit": t }, [h("th", { scope: "row" }, sitLab(labels, t)), td("shots", String(r.shots)), td("goals", String(r.goals)),
      td("npxg", f(r.npxg, 2)), td("nps", f(r.nps, A ? 3 : 2)), td("l_nps", f(r.l_nps, A ? 3 : 2)), td("share", pc(r.share)), td("l_share", pc(r.l_share)),
      A ? td("gshare", pc(r.gshare)) : null, A ? td("l_gshare", pc(r.l_gshare)) : null].filter(Boolean)); }))]));
}

function cellTable(cells, labels) {
  const zl = Object.fromEntries(labels.zones.map((z) => [z.id, z.label]));
  return h("div", { class: "tw" }, h("table", { class: "small stable", "data-shot-table": "cells" }, [
    h("caption", { class: "tiny muted", style: "text-align:left" }, "Goals (shots) by zone and situation; below: share of non-penalty goals, league share in brackets."),
    h("thead", {}, h("tr", {}, [h("th", { scope: "col" }, "Zone"), ...SID.map((t) => h("th", { scope: "col", class: "num" }, sitLab(labels, t)))])),
    h("tbody", {}, ZID.map((z) => h("tr", { "data-zone": z }, [h("th", { scope: "row" }, zl[z]), ...SID.map((t) => { const r = cells[`${z}|${t}`];
      return h("td", { class: "num", "data-cell": `${z}|${t}`, "data-goals": String(r.goals), "data-shots": String(r.shots) },
        [h("div", {}, `${r.goals} (${r.shots})`), r.goals || r.l_gshare >= 1 ? h("div", { class: "tiny muted" }, `${pc(r.gshare)} (${pc(r.l_gshare)})`) : null]); })])))]));
}

// ---------------------------------------------------------------------------------------------- shot-by-shot list
function shotList(shots, labels, F, who) {
  const zl = Object.fromEntries(labels.zones.map((z) => [z.id, z.label]));
  const keep = filt(F);
  const rows = shots.filter((sh) => sh.se === F.season && keep(sh) && (!F.zone || sh.z === F.zone));
  const st = { k: "d", dir: "asc" };
  const COLS = [["d", "Date"], ["opp", "Opponent"], ...(who ? [["p", "Player"]] : []), ["min", "Minute"], ["z", "Zone"], ["s", "Situation"], ["bp", "Body part"], ["st", "Game state"], ["xg", "xG"], ["o", "Outcome"]];
  const box = h("div", { "data-shot-list": F.zone || "all" });
  const txt = (sh, k) => (k === "z" ? zl[sh.z] : k === "s" ? sitLab(labels, sh.s) : k === "bp" ? labels.body[sh.bp] || sh.bp : k === "st" ? labels.states[sh.st]
    : k === "o" ? labels.outcomes[sh.o] : k === "xg" ? sh.xg.toFixed(3) : k === "min" ? `${sh.min}'` : k === "opp" ? `${sh.opp} (${sh.h ? "H" : "A"})` : String(sh[k]));
  const draw = () => {
    const sorted = rows.slice().sort((a, b) => { const x = a[st.k], y = b[st.k]; const c = typeof x === "string" ? x.localeCompare(y) : x - y || a.d.localeCompare(b.d) || a.min - b.min; return st.dir === "asc" ? c : -c; });
    box.replaceChildren(h("p", { class: "small", style: "margin:8px 0 4px" }, `${rows.length} shot${rows.length === 1 ? "" : "s"}${F.zone ? ` from the ${zl[F.zone].toLowerCase()}` : ""} · ${seasonLabel(F.season)}`),
      h("div", { class: "tw", style: "max-height:420px;overflow:auto" }, h("table", { class: "small stable", "data-shot-table": "list" }, [
        h("thead", {}, h("tr", {}, COLS.map(([k, lab]) => h("th", { scope: "col", class: k === "xg" || k === "min" ? "num" : "", "aria-sort": st.k === k ? (st.dir === "asc" ? "ascending" : "descending") : "none" },
          h("button", { type: "button", class: "ghost small", "data-sort": k, onclick: () => { if (st.k === k) st.dir = st.dir === "asc" ? "desc" : "asc"; else { st.k = k; st.dir = k === "xg" ? "desc" : "asc"; } draw(); } },
            [lab, st.k === k ? (st.dir === "asc" ? " ▲" : " ▼") : ""]))))),
        h("tbody", {}, sorted.map((sh) => h("tr", { "data-shot": sh.id }, COLS.map(([k]) => h("td", { class: k === "xg" || k === "min" ? "num" : "", "data-k": k }, txt(sh, k))))))])));
  };
  draw();
  return box;
}

// ---------------------------------------------------------------------------------------------- the panel
function filters(F, seasons, onChange, labels, extra) {
  const sel = (key, lab, opts) => h("label", { class: "small" }, [`${lab} `, h("select", { "data-shot-filter": key, "aria-label": lab, onchange: (e) => onChange(key, e.target.value) },
    opts.map(([v, t]) => h("option", { value: v, selected: String(F[key]) === String(v) }, t)))]);
  return h("div", { class: "controls", role: "group", "aria-label": "Filter the shots" }, [
    sel("season", "Season", seasons.map((x) => [x, seasonLabel(x)])),
    sel("sit", "Situation", [["all", "All"], ...labels.situations.map((x) => [x.id, x.label])]),
    sel("body", "Foot / header", [["all", "All"], ["foot", "Foot"], ["header", "Header"], ["other", "Other"]]),
    sel("state", "Game state", [["all", "All"], ["winning", "Winning"], ["drawing", "Drawing"], ["losing", "Losing"]]), extra || null]);
}

function panel(opts) {
  // opts: {unit, side, shots, cubeOf(season), serverOf(season) -> server tables, seasons, season, labels, compareOf(season), matches, lmatches, pens(season), onSeason, who}
  const F = { season: opts.season, sit: "all", body: "all", state: "all", zone: null };
  const box = h("div", { class: "shotpanel", "data-shot-panel": opts.side || opts.unit });
  const paint = () => {
    const labels = opts.labels, k = labels.k;
    const { U, L } = aggregate(opts.shots, opts.cubeOf(F.season), F);
    const mt = opts.matches, lm = opts.lmatches;
    const zr = Object.fromEntries(ZID.map((z) => [z, measures(U.zones[z], U.total, L.zones[z], L.total, k, mt, lm)]));
    const sr = Object.fromEntries(SID.map((t) => [t, measures(U.sits[t], U.total, L.sits[t], L.total, k, mt, lm)]));
    const cells = {};
    for (const z of ZID) for (const t of SID) cells[`${z}|${t}`] = measures(U.cells[`${z}|${t}`] || blank(), U.total, L.cells[`${z}|${t}`] || blank(), L.total, k, mt, lm);
    const unfiltered = F.sit === "all" && F.body === "all" && F.state === "all";
    const server = opts.serverOf(F.season);
    const sub = `${opts.title} · ${seasonLabel(F.season)}`;
    const onZone = (z) => { F.zone = F.zone === z ? null : z; paint(); const L2 = box.querySelector("[data-shot-list]"); if (F.zone && L2) L2.scrollIntoView({ block: "nearest" }); };
    const P = pitch("", zr, opts.shots, F, labels, sub, onZone);
    const pen = opts.pens(F.season);
    const tot = U.total;
    const filtNote = unfiltered ? "" : " (filtered)";
    const leg = legend([[BODYCOL.foot, "Foot", "foot"], [BODYCOL.header, "Header", "header"], [BODYCOL.other, "Other", "other"]]);
    const scale = h("div", { class: "zscale tiny", "aria-label": "Zone colour scale" }, [h("span", {}, "Zone colour: npxG per shot vs the league average for the zone"),
      h("span", { class: "zs" }, [h("i", { style: "background:var(--under);opacity:.68" }), "worse (−50% or more)"]), h("span", { class: "zs" }, [h("i", { style: "background:var(--under);opacity:.3" }), "worse"]),
      h("span", { class: "zs" }, [h("i", { style: "background:var(--pitch);border:1px solid var(--pitch-line)" }), "about average / fewer than 5 shots"]),
      h("span", { class: "zs" }, [h("i", { style: "background:var(--over);opacity:.3" }), "better"]), h("span", { class: "zs" }, [h("i", { style: "background:var(--over);opacity:.68" }), "better (+50% or more)"])]);
    box.replaceChildren(
      filters(F, opts.seasons, (key, v) => { F[key] = v; F.zone = null; if (key === "season" && opts.onSeason) { opts.onSeason(v); return; } paint(); }, labels),
      h("p", { class: "small", "data-shot-totals": "1" }, `${tot.n} non-penalty shots, ${tot.g} goals, ${f(tot.x, 2)} npxG (${tot.n ? f(tot.x / tot.n, 3) : "–"} per shot)${filtNote}. ` +
        `Penalties: ${pen.taken} taken, ${pen.scored} scored (not on the map).`),
      h("div", { class: "grid2", style: "align-items:start" }, [
        h("figure", { class: "chart", "data-fig": `shot-map-${opts.side || opts.unit}` }, [h("h3", {}, opts.side === "against" ? "Shots against" : opts.side === "for" ? "Shots for" : "Shot map"),
          h("div", { class: "unit scope", "data-scope": "1" }, sub),
          h("div", { class: "unit" }, `circle area = xG (xg-v1.2); filled = goal; outline colour = body part; attacking upwards; zone label = npxG per shot (league); shots from more than ${PD} m sit on the bottom edge`),
          leg, P.svg, scale,
          h("figcaption", {}, F.zone ? h("span", {}, ["Showing the ", h("strong", {}, (labels.zones.find((z) => z.id === F.zone) || {}).label), " shots. ",
            h("button", { type: "button", class: "ghost small", "data-zone-clear": "1", onclick: () => { F.zone = null; paint(); } }, "Show all zones")]) :
            "Hover or tap a shot for its exact xG, outcome, zone, situation, body part, match, opponent and minute. Click a zone to list its shots.")]),
        h("div", {}, [zoneTable("", zr, labels, { compare: opts.compareOf(F.season), matches: mt, zone: F.zone, onZone, ranges: unfiltered && server ? server : null }),
          ...(labels.zone_note ? [h("p", { class: "tiny muted", "data-zone-note": "1" }, labels.zone_note)] : []),
          sitTable(sr, labels, { pen: `${pen.taken} taken, ${pen.scored} scored` })])]),
      ...(opts.unit === "team" ? [h("details", { class: "drawer", open: true }, [h("summary", {}, "Zone × situation"), cellTable(cells, labels)])] : []),
      h("details", { class: "drawer", open: !!F.zone, "data-list-drawer": "1" }, [h("summary", {}, F.zone ? "Shot-by-shot list (selected zone)" : `Shot-by-shot list (all ${tot.n} shots)`),
        shotList(opts.shots, labels, F, opts.who)]));
  };
  paint();
  return box;
}

// ---------------------------------------------------------------------------------------------- player
export async function playerShots(el, pid, season) {
  let D;
  try { D = await get(`/v65/player/${pid}`); } catch (e) { return; }
  if (!D.available) return;
  const se = D.seasons.includes(season) ? season : D.seasons[D.seasons.length - 1];
  const box = h("section", { class: "panel", id: "shots", style: "margin-top:16px", "aria-label": "Shots", "data-v65": "player" });
  box.append(h("h2", { style: "margin-top:0" }, "Shots"),
    h("p", { class: "small muted" }, `Every non-penalty shot ${D.name} took, grouped by zone and situation and compared with ${D.by_season[se].compare_label.split(",")[0]} in the same season.` +
      `${D.seasons.includes(season) ? "" : ` No shots in ${seasonLabel(season)}: showing ${seasonLabel(se)}.`}`),
    panel({ unit: "player", shots: D.shots, cubeOf: (x) => D.by_season[x].cube, serverOf: () => null, seasons: D.seasons, season: se, labels: D.labels,
      compareOf: (x) => D.by_season[x].compare_label, pens: (x) => D.by_season[x].penalties, title: D.name }));
  el.append(box);
}

// ---------------------------------------------------------------------------------------------- team (team page and club page)
export async function teamShots(el, tid, season, where = "team") {
  const wrap = h("div", { id: "shots", "data-v65": `team-${where}` });
  el.append(sectionTitle("Shots", "Shots for and against"), wrap);
  const load = async (se, tab) => {
    let T;
    try { T = await get(`/v65/team/${tid}${se ? `?season=${encodeURIComponent(se)}` : ""}`); } catch (e) { wrap.replaceChildren(h("p", { class: "muted" }, "No shot data for this team.")); return; }
    const holder = h("div");
    const tabsEl = h("div", { class: "controls", role: "tablist", "aria-label": "Shots for or against" });
    const show = (side) => {
      tabsEl.querySelectorAll("button").forEach((b) => { b.setAttribute("aria-selected", String(b.dataset.side === side)); b.setAttribute("aria-pressed", String(b.dataset.side === side)); });
      const S = T[side];
      const lines = T.summary.filter((l) => (side === "for" ? l.rule !== "defence_zone" : l.rule === "defence_zone" || l.rule === "set_piece_reliance"));
      const sumBox = h("div", { class: "callout small", "data-shot-summary": side }, [h("strong", {}, `${T.team}, ${seasonLabel(T.season)}: `),
        T.summary.length ? h("ul", {}, T.summary.map((l) => h("li", { "data-rule": l.rule, class: lines.includes(l) ? "" : "muted" }, l.text))) : h("span", { "data-rule": "none" }, T.summary_none),
        ...(T.summary_rules ? [h("p", { class: "tiny muted", "data-summary-rules": "1", style: "margin:6px 0 0" }, T.summary_rules)] : [])]);
      holder.replaceChildren(sumBox, panel({ unit: "team", side, shots: S.shots, cubeOf: () => T.cube, serverOf: () => S.tables, seasons: T.seasons, season: T.season, labels: T.labels,
        compareOf: () => `all teams, ${seasonLabel(T.season)}`, matches: T.matches, lmatches: T.league_team_matches, pens: () => S.penalties, who: true,
        title: `${T.team} ${side === "for" ? "shots" : "shots against"}`, onSeason: (x) => load(x, side) }));
    };
    for (const [k, lab] of [["for", "Shots for"], ["against", "Shots against"]]) tabsEl.append(h("button", { type: "button", role: "tab", "data-side": k, onclick: () => show(k) }, lab));
    wrap.replaceChildren(h("p", { class: "small muted" }, `Every non-penalty shot ${T.team} took (Shots for) and faced (Shots against) in ${seasonLabel(T.season)}, ${T.matches} league matches. ` +
      "Summary lines appear only when a difference from the league average is clear (its 90% match-bootstrap range excludes zero)."), tabsEl, holder);
    show(tab || "for");
  };
  await load(season, "for");
  if (location.hash === "#shots") setTimeout(() => wrap.scrollIntoView({ block: "start" }), 60);
}

// ---------------------------------------------------------------------------------------------- league view (Teams & styles)
export async function leagueShots(el, season) {
  const wrap = h("div", { id: "shot-zones", "data-v65": "league" });
  el.append(sectionTitle("Shot zones", "Every team's shot zones, for and against"), wrap);
  const st = { side: "for", measure: "share", sort: "team", dir: "asc", stack: "zone" };
  const load = async (se) => {
    const D = await get(`/v65/league${se ? `?season=${encodeURIComponent(se)}` : ""}`);
    const zl = Object.fromEntries(D.labels.zones.map((z) => [z.id, z.label]));
    const tableBox = h("div"), chartBox = h("div");
    const val = (r, k) => (k === "team" ? r.team : k === "sp" ? r[st.side].sp_goals_share : k === "box" ? r[st.side].box_shot_share
      : st.measure === "share" ? r[st.side].share_of_shots[k] : r[st.side].npxg_per_shot[k]);
    const drawTable = () => {
      const rows = D.teams.slice().sort((a, b) => { const x = val(a, st.sort), y = val(b, st.sort); if (!ok(x) && typeof x !== "string") return 1; if (!ok(y) && typeof y !== "string") return -1;
        const c = typeof x === "string" ? x.localeCompare(y) : x - y; return st.dir === "asc" ? c : -c; });
      const lgv = (k) => (k === "sp" ? D.league.sp_goals_share : k === "box" ? D.league.box_shot_share : st.measure === "share" ? D.league.share_of_shots[k] : D.league.npxg_per_shot[k]);
      const fm = (k, v) => (k === "sp" || k === "box" || st.measure === "share" ? pc(v) : f(v, 3));
      const th = (k, lab) => h("th", { scope: "col", class: k === "team" ? "" : "num", "aria-sort": st.sort === k ? (st.dir === "asc" ? "ascending" : "descending") : "none" },
        h("button", { type: "button", class: "ghost small", "data-sort": k, onclick: () => { if (st.sort === k) st.dir = st.dir === "asc" ? "desc" : "asc"; else { st.sort = k; st.dir = k === "team" ? "asc" : "desc"; } drawTable(); } },
          [lab, st.sort === k ? (st.dir === "asc" ? " ▲" : " ▼") : ""]));
      const keys = ["box", ...ZID, "sp"];
      const lab = (k) => (k === "box" ? "Box share" : k === "sp" ? "Goals from set pieces" : zl[k]);
      tableBox.replaceChildren(h("div", { class: "tw" }, h("table", { class: "small stable", "data-shot-table": "league" }, [
        h("caption", { class: "tiny muted", style: "text-align:left" }, `${st.side === "for" ? "Shots for" : "Shots against"} · ${st.measure === "share" ? "share of non-penalty shots by zone" : "npxG per shot by zone"} · ${seasonLabel(D.season)}. Click a team for its Shots section.`),
        h("thead", {}, h("tr", {}, [th("team", "Team"), ...keys.map((k) => th(k, lab(k)))])),
        h("tbody", {}, [h("tr", { class: "lgrow" }, [h("th", { scope: "row" }, "League average"), ...keys.map((k) => h("td", { class: "num" }, fm(k, lgv(k))))]),
          ...rows.flatMap((r) => [h("tr", { "data-team": String(r.team_id) }, [h("th", { scope: "row" }, h("a", { href: r.href }, r.team)), ...keys.map((k) => h("td", { class: "num", "data-k": k }, fm(k, val(r, k))))]),
            h("tr", { class: "sumrow", "data-summary-for": String(r.team_id) }, h("td", { colspan: String(keys.length + 1), class: "tiny muted" }, r.summary.join(" · ")))])])])));
    };
    const drawChart = () => {
      const keys = st.stack === "zone" ? ZID : SID;
      const lab = (k) => (st.stack === "zone" ? zl[k] : sitLab(D.labels, k));
      const goalsOf = (cells, k) => Object.entries(cells).reduce((t, [cl, g]) => t + ((st.stack === "zone" ? cl.split("|")[0] : cl.split("|")[1]) === k ? g : 0), 0);
      const rows = D.teams.slice().sort((a, b) => b.for.total.goals - a.for.total.goals);
      const max = Math.max(...rows.map((r) => r.for.total.goals), 1);
      const W0 = 640, left = 120, bh = 14, gap = 6, H0 = rows.length * (bh + gap) + 24;
      const svg = s("svg", { viewBox: `0 0 ${W0} ${H0}`, "data-chart": "goals-source", style: "width:100%" });
      const lgTot = Object.values(D.league.goals_by_cell).reduce((a, b) => a + b, 0);
      rows.forEach((r, i) => {
        const y = 4 + i * (bh + gap);
        svg.append(s("text", { x: left - 6, y: y + bh - 3, "text-anchor": "end", class: "tiny", fill: "currentColor" }, r.team));
        let x = left;
        keys.forEach((k, j) => {
          const g = goalsOf(r.goals_by_cell, k);
          if (!g) return;
          const w = ((W0 - left - 40) * g) / max;
          svg.append(s("rect", { x, y, width: Math.max(0.5, w - 1), height: bh, fill: CAT[j % CAT.length], "data-series": k,
            "data-ci": ci({ t: r.team, s: `${seasonLabel(D.season)} · goals from the ${lab(k).toLowerCase()}`, r: [["Goals", String(g)], ["Share of its non-penalty goals", pc((100 * g) / (r.for.total.goals || 1))],
              ["League share", pc((100 * goalsOf(D.league.goals_by_cell, k)) / (lgTot || 1))]], href: r.href }) }));
          x += w;
        });
        svg.append(s("text", { x: x + 4, y: y + bh - 3, class: "tiny", fill: "currentColor" }, String(r.for.total.goals)));
      });
      chartBox.replaceChildren(h("figure", { class: "chart", "data-fig": "goals-source" }, [h("h3", {}, "Where each team's goals come from"),
        h("div", { class: "unit scope", "data-scope": "1" }, `${seasonLabel(D.season)} · non-penalty goals, all league matches`),
        h("div", { class: "controls" }, [h("label", { class: "small" }, ["Stack by ", h("select", { "data-shot-filter": "stack", "aria-label": "Stack by", onchange: (e) => { st.stack = e.target.value; drawChart(); } },
          [["zone", "Zone"], ["situation", "Situation"]].map(([v, t]) => h("option", { value: v, selected: st.stack === v }, t)))])]),
        legend(keys.map((k, j) => [CAT[j % CAT.length], lab(k), k])), svg,
        h("figcaption", {}, "Bar length = non-penalty goals. Hover or tap a segment for the goals and the league share; click to open the team's Shots section.")]));
    };
    const ctl = h("div", { class: "controls", role: "group", "aria-label": "League shot zones" }, [
      h("label", { class: "small" }, ["Season ", h("select", { "data-shot-filter": "season", "aria-label": "Season", onchange: (e) => load(e.target.value) }, D.seasons.map((x) => h("option", { value: x, selected: x === D.season }, seasonLabel(x))))]),
      h("label", { class: "small" }, ["Shots ", h("select", { "data-shot-filter": "side", "aria-label": "Shots for or against", onchange: (e) => { st.side = e.target.value; drawTable(); } },
        [["for", "For"], ["against", "Against"]].map(([v, t]) => h("option", { value: v, selected: st.side === v }, t)))]),
      h("label", { class: "small" }, ["Measure ", h("select", { "data-shot-filter": "measure", "aria-label": "Measure", onchange: (e) => { st.measure = e.target.value; drawTable(); } },
        [["share", "Share of shots"], ["nps", "npxG per shot"]].map(([v, t]) => h("option", { value: v, selected: st.measure === v }, t)))])]);
    wrap.replaceChildren(h("p", { class: "small muted" }, "Each team's non-penalty shots by zone (share of its shots, or average chance quality), the share of its goals from set pieces, and its rule-based summary lines." +
      (D.summary_rules ? ` ${D.summary_rules}` : "")),
      ctl, tableBox, chartBox);
    drawTable(); drawChart();
  };
  await load(season);
  if (location.hash === "#shot-zones") setTimeout(() => wrap.scrollIntoView({ block: "start" }), 60);
}
