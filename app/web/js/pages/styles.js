import { get } from "../api.js";
import { h, s, figure, lines, legend, pitchSvg, L, W, CAT } from "../svg.js";
import { ci } from "../chart_interact.js";
import { analyst, meta, kitStyle, chip, sectionTitle, verdictChip } from "../ui.js";
import { teamV6 } from "./v6.js";
import { leagueShots, teamShots } from "./shots.js";

// TEAMS & STYLES (v4): /styles (style map, clusters, manager changes) and /styles/team/<id>?season= (team page).
// Every number comes from app/data/v4 (src/teams_v4.py and the game-state modules). Scout view uses plain labels only.
const STATE_WORD = { leading: "Winning", drawing: "Drawing", trailing: "Losing" };
const PANEL = [
  ["shots_p90", "Shots per 90", 1], ["npxg_for_p90", "Expected goals (npxG) per 90", 2], ["npxg_per_shot", "Chance quality (npxG per shot)", 3],
  ["npxg_against_p90", "npxG conceded per 90", 2], ["possession_share", "Possession", "pct"], ["block_height_m", "Block height (m from own goal)", 1],
  ["directness", "Directness", 3]];
const MGR = [["axis1", null], ["axis2", null], ["axis3", null], ["axis4", null], ["axis5", null], ["possession_share", "Possession share"], ["directness", "Directness"],
  ["long_ball_share", "Long-ball share"], ["log_ppda", "Pressing intensity (lower = more intense)"], ["press_height_m", "Pressing height (m)"],
  ["block_height_mix_m", "Block height (m)"], ["field_tilt", "Field tilt"]];
const ok = (v) => v !== null && v !== undefined && Number.isFinite(+v);
const f = (v, d = 2) => (ok(v) ? (d === "pct" ? `${Math.round(100 * v)}%` : Number(v).toFixed(d)) : "–");
const sg = (v, d = 2) => (ok(v) ? `${v >= 0 ? "+" : "−"}${Math.abs(v).toFixed(d)}` : "–");
const seasonLabel = (x) => (x === "2026-27" ? "2026-27 (rounds 1-10)" : x);
let MODE = null;                                                   // "raw" | "adjusted" (remembered for the session)
const getMode = (A) => { if (!MODE) { try { MODE = sessionStorage.getItem("matchday.styles.mode"); } catch (e) { /* storage blocked */ } } return MODE || A.default; };
const setMode = (m) => { MODE = m; try { sessionStorage.setItem("matchday.styles.mode", m); } catch (e) { /* storage blocked */ } };

function toggle(A, onPick) {
  const cur = getMode(A);
  const b = (m, lab) => h("button", { type: "button", "aria-pressed": String(cur === m), onclick: () => { setMode(m); onPick(); } }, lab);
  return h("div", { class: "viewswitch", role: "group", "aria-label": "Raw or score-adjusted", style: "display:inline-flex;margin:6px 0" }, [b("raw", "Raw"), b("adjusted", A.label)]);
}

// ---------------------------------------------------------------------------------------------- style map
function styleMap(S, mode, focus) {
  const pts = S.points, ax = S.axis_names;
  const X = (p) => (mode === "adjusted" ? p.x_adj : p.x), Y = (p) => (mode === "adjusted" ? p.y_adj : p.y);
  const xs = pts.map(X), ys = pts.map(Y);
  const pad = 0.3, x0 = Math.min(...xs) - pad, x1 = Math.max(...xs) + pad, y0 = Math.min(...ys) - pad, y1 = Math.max(...ys) + pad;
  const Wd = 640, Ht = 440, m = 40;
  const sx = (v) => m + ((v - x0) / (x1 - x0)) * (Wd - 2 * m), sy = (v) => Ht - m - ((v - y0) / (y1 - y0)) * (Ht - 2 * m);
  const g = [s("rect", { x: m, y: m, width: Wd - 2 * m, height: Ht - 2 * m, fill: "none", stroke: "var(--line, #2a3558)" }),
    s("line", { x1: sx(0), x2: sx(0), y1: m, y2: Ht - m, stroke: "var(--faint)", "stroke-dasharray": "3 3" }),
    s("line", { x1: m, x2: Wd - m, y1: sy(0), y2: sy(0), stroke: "var(--faint)", "stroke-dasharray": "3 3" }),
    s("text", { x: Wd - m, y: Ht - 10, "text-anchor": "end", class: "small", fill: "currentColor" }, `${ax.axis1.name.split(" ↔ ")[0]} →`),
    s("text", { x: m, y: Ht - 10, class: "small", fill: "currentColor" }, `← ${ax.axis1.name.split(" ↔ ")[1] || ""}`),
    s("text", { x: m + 6, y: m + 16, class: "small", fill: "currentColor" }, `↑ ${ax.axis2.name.split(" ↔ ")[0]}`),
    s("text", { x: m + 6, y: Ht - m - 8, class: "small", fill: "currentColor" }, `↓ ${ax.axis2.name.split(" ↔ ")[1] || ""}`)];
  const byTeam = {};
  pts.forEach((p) => (byTeam[p.team_id] = byTeam[p.team_id] || []).push(p));
  for (const [tid, arr] of Object.entries(byTeam)) {
    const a = arr.slice().sort((p, q) => p.season.localeCompare(q.season));
    if (a.length > 1) g.push(s("polyline", { points: a.map((p) => `${sx(X(p))},${sy(Y(p))}`).join(" "), fill: "none",
      stroke: focus && +tid === focus ? "var(--gold, #F5B83D)" : "var(--faint)", "stroke-width": focus && +tid === focus ? 2.5 : 0.8, opacity: focus && +tid !== focus ? 0.35 : 0.8 }));
  }
  for (const p of pts) {
    const on = !focus || p.team_id === focus;
    g.push(s("circle", { cx: sx(X(p)), cy: sy(Y(p)), r: p.partial ? 4 : 6, fill: CAT[p.cluster % CAT.length], stroke: p.partial ? "currentColor" : "none",
      opacity: on ? 0.95 : 0.25, "data-series": p.cluster_name, "data-team-id": String(p.team_id), "data-season": p.season,
      "data-ci": ci({ t: p.team, s: `${seasonLabel(p.season)} · ${p.cluster_name}`, r: [[ax.axis1.name, f(X(p), 2)], [ax.axis2.name, f(Y(p), 2)], ["Fits its cluster (0-1)", f(p.fit, 2)]],
        note: mode === "adjusted" ? "Score-adjusted ratings" : "Raw ratings", href: `/styles/team/${p.team_id}?season=${p.season}` }) }));
    if (focus && p.team_id === focus) g.push(s("text", { x: sx(X(p)) + 8, y: sy(Y(p)) - 6, class: "tiny", fill: "currentColor" }, p.season.slice(2)));
  }
  return s("svg", { viewBox: `0 0 ${Wd} ${Ht}`, role: "group", "data-chart": "style-map", "aria-label": `Style map of every team-season: ${pts.length} points; use the arrow keys to move between teams`, style: "width:100%;max-width:760px;height:auto" }, g);
}

function clusterCards(S) {
  const tn = { shots_p90: ["Shots per 90", 1], npxg_for_p90: ["npxG per 90", 2], npxg_against_p90: ["npxG conceded per 90", 2], possession_share: ["Possession", "pct"],
    block_height_m: ["Block height (m)", 1], directness: ["Directness", 3] };
  return h("div", { class: "grid3" }, S.clusters.map((c) => h("section", { class: "panel" }, [
    h("div", { class: "row" }, [h("span", { class: "kit", style: `display:inline-block;width:12px;height:12px;border-radius:50%;background:${CAT[c.id % CAT.length]}`, "aria-hidden": "true" }),
      h("h3", { style: "margin:0" }, c.name)]),
    h("p", {}, c.description),
    h("table", { class: "small", style: "width:100%" }, [h("thead", {}, h("tr", {}, [h("th", { style: "text-align:left" }, ""), h("th", {}, "Cluster"), h("th", {}, "League")])),
      h("tbody", {}, Object.entries(tn).map(([k, [lab, d]]) => h("tr", {}, [h("td", {}, lab), h("td", { style: "text-align:right" }, f(c.typical[k].cluster, d)),
        h("td", { style: "text-align:right" }, f(c.typical[k].league, d))])))]),
    h("p", { class: "small" }, `Points per game ${f(c.ppg, 2)} · npxG difference per 90 ${sg(c.npxg_diff_p90, 2)} (descriptive, not a cause).`),
    ...["2024-25", "2025-26", "2026-27"].map((se) => h("p", { class: "tiny" }, [h("strong", {}, `${seasonLabel(se)}: `), (c.members[se] || []).join(", ") || "–"])),
    analyst() ? h("p", { class: "tiny muted" }, `Centre (standardised): ${Object.entries(c.centre).map(([a, v]) => `${S.axis_names[a].name} ${sg(v, 2)}`).join("; ")} · mean fit ${f(c.mean_fit, 2)} · development team-seasons ${c.n_development}`) : null])));
}

function loadingsTable(S) {
  const ax = ["axis1", "axis2", "axis3", "axis4", "axis5"];
  return h("details", { class: "drawer" }, [h("summary", {}, "Axis loadings and cluster fit statistics (Analyst)"),
    h("table", { class: "small", style: "width:100%" }, [h("thead", {}, h("tr", {}, [h("th", { style: "text-align:left" }, "Descriptor"), ...ax.map((a) => h("th", {}, S.axis_names[a].name))])),
      h("tbody", {}, S.loadings.map((r) => h("tr", {}, [h("td", {}, r.descriptor.replace(/_/g, " ")), ...ax.map((a) => h("td", { style: `text-align:right;${Math.abs(r[a]) >= 0.5 ? "font-weight:700" : ""}` }, f(r[a], 2)))])))]),
    h("p", { class: "tiny muted" }, `Names come from the loadings: each pole is named from the descriptors with |loading| ≥ 0.5 (bold), through a fixed theme list. ${ax.filter((a) => S.axis_names[a].rule !== "registered rule").length ? "Axes 3 and 5 use a post-hoc labelling fallback (one theme on both poles, or an empty pole)." : ""}`),
    h("p", { class: "small" }, `Clusters: Gaussian mixture (${S.fit_stats.gmm.covariance} covariance, floor ${S.fit_stats.gmm.reg_covar}, at least ${S.fit_stats.gmm.min_component} development team-seasons each), ${S.fit_stats.n_clusters} clusters chosen by BIC: `
      + Object.entries(S.fit_stats.bic).map(([k, v]) => `${k} → ${f(v[0], 1)} (smallest ${v[1]})`).join("; ") + `. Variance explained: ${Object.entries(S.fit_stats.variance_explained).map(([a, v]) => `${S.axis_names[a].name} ${Math.round(100 * v)}%`).join(", ")}.`),
    h("p", { class: "small" }, "Mean fit (0-1): " + Object.entries(S.fit_stats.mean_fit).map(([k, v]) => `${k} ${f(v, 2)}`).join(" · "))]);
}

// ---------------------------------------------------------------------------------------------- manager changes
function mgrLabel(k, axn) { return (MGR.find((x) => x[0] === k) || [k, k])[1] || axn[k] || k; }
function managerCard(c, axn, A) {
  const st = c.style;
  const shiftLine = c.style_line || (c.shifts.length ? c.shifts.slice(0, 4).map((x) => x.words).join(", ") : "no shift of a quarter of a standard deviation or more");
  const row = (lab, b, a, d = 2, p = false) => h("tr", {}, [h("td", {}, lab), h("td", { style: "text-align:right" }, p ? f(b, "pct") : f(b, d)), h("td", { style: "text-align:right" }, p ? f(a, "pct") : f(a, d))]);
  const rng = (r, k) => (r && ok(r[`${k}_lo90`]) ? ` (${f(r[`${k}_lo90`])} to ${f(r[`${k}_hi90`])})` : "");
  return h("details", { class: "find" }, [h("summary", { style: "display:block" }, [h("div", {}, [h("strong", {}, `${c.team} ${c.season}: ${c.before_manager} → ${c.after_manager}`),
    h("div", { class: "small" }, c.summary)])]),
    h("div", { class: "small" }, [
      h("p", {}, `Style (${c.n_before} matches before, ${c.n_after} after): ${shiftLine}.`),
      h("table", { class: "small", style: "width:100%;max-width:560px" }, [h("thead", {}, h("tr", {}, [h("th", { style: "text-align:left" }, ""), h("th", {}, "Before"), h("th", {}, "After")])),
        h("tbody", {}, [h("tr", {}, [h("td", {}, "Points per game"), h("td", { style: "text-align:right" }, `${f(c.before.ppg)} (${c.n_before} matches)`),
            h("td", { style: "text-align:right" }, `${f(c.after.ppg)} (${c.n_after} matches)`)]), row("Shots per 90", c.before.shots_p90, c.after.shots_p90, 1),
          row("npxG per 90", c.before.npxg_for_p90, c.after.npxg_for_p90), row("Shots conceded per 90", c.before.shots_against_p90, c.after.shots_against_p90, 1),
          row("npxG conceded per 90", c.before.npxg_against_p90, c.after.npxg_against_p90),
          row("Time winning", c.before.share_leading, c.after.share_leading, 0, true), row("Time drawing", c.before.share_drawing, c.after.share_drawing, 0, true),
          row("Time losing", c.before.share_trailing, c.after.share_trailing, 0, true)])]),
      h("p", { class: "small" }, c.ppg_note || "Small samples: points per game swings a lot over a few matches."),
      h("p", { class: "tiny muted" }, "Time spent winning, drawing and losing is shown so that a change of style is not confused with a change of game state."),
      analyst() ? (c.enough === false ? h("p", { class: "tiny" }, `Style ratings: ${f(st.axis1.before)} → ${f(st.axis1.after)} on ${mgrLabel("axis1", axn)}; ${c.too_few_text} (fewer than 8 matches on one side), so no range is shown.`)
        : h("table", { class: "tiny", style: "width:100%" }, [h("thead", {}, h("tr", {}, ["Style rating", "Before (90% range)", "After (90% range)", "Change (90% range)", "Change, match blocks only", `${A.label}: before → after`].map((x) => h("th", { style: "text-align:left" }, x)))),
        h("tbody", {}, MGR.map(([k]) => { const r = st[k], ad = (c.style_adjusted || {})[k]; return r ? h("tr", {}, [h("td", {}, mgrLabel(k, axn)),
          h("td", {}, `${f(r.before)}${rng(r, "before")}`), h("td", {}, `${f(r.after)}${rng(r, "after")}`), h("td", {}, `${sg(r.change)}${rng(r, "change")}`),
          h("td", {}, ok(r.change_lo90_blocks_only) ? `${f(r.change_lo90_blocks_only)} to ${f(r.change_hi90_blocks_only)}` : "–"),
          h("td", {}, ad ? `${f(ad.before)} → ${f(ad.after)}` : "–")]) : null; }))])) : null,
      !analyst() && c.style_adjusted ? h("p", { class: "tiny muted" }, `${A.label}: ${axn.axis1} ${f(c.style_adjusted.axis1.before)} → ${f(c.style_adjusted.axis1.after)}; ${axn.axis2} ${f(c.style_adjusted.axis2.before)} → ${f(c.style_adjusted.axis2.after)}.`) : null])]);
}
function managersSection(Mg, axn, A, list = null) {
  const L = list || Mg.changes;
  return h("section", { id: "managers", tabindex: "-1", style: "margin-top:22px" }, [sectionTitle("Manager changes", list ? "Manager changes at this club" : `All ${L.length} manager changes`),
    h("p", { class: "callout" }, Mg.headline),
    h("p", { class: "small muted" }, "Small samples: points per game swings a lot over a few matches."),
    h("p", { class: "small" }, [h("a", { href: "/findings" }, "See the findings chart: manager changes vs placebo dates →")]),
    analyst() ? h("p", { class: "tiny muted" }, `Style ratings: pre-match Kalman ratings averaged over up to ${Mg.window} matches either side. 90% ranges (v4.1, post-hoc): block bootstrap by match (blocks of ${Mg.block_length || 3} consecutive matches, ${Mg.bootstrap || 2000} resamples) plus the ratings' own uncertainty (treated as shared across the window); fewer than 8 matches on either side: too few matches to judge. ${ok(Mg.n_clear) ? `${Mg.n_clear} of ${Mg.n_style_ranges} style changes have a range that excludes zero; with match blocks only (ignoring the ratings' uncertainty) ${Mg.n_clear_blocks_only} would.` : ""} Shifts are described in words when they reach a quarter of the metric's development standard deviation.`) : null,
    h("div", { style: "display:grid;gap:8px" }, L.map((c) => managerCard(c, axn, A)))]);
}

// ---------------------------------------------------------------------------------------------- what changes with the score (v4.1)
const LABEL_TAG = { robust: "Robust", "depends on method": "Depends on method", "no clear effect": "No clear effect" };
function gameStateSection(G) {
  const r3 = (x) => (ok(x) ? Number(x).toFixed(Math.abs(x) >= 10 ? 1 : Math.abs(x) >= 0.01 ? 3 : 4) : "–");
  return h("section", { id: "game-state", style: "margin-top:22px" }, [sectionTitle("Game state", "What changes with the score"),
    h("p", { class: "small" }, "Only effects that two methods agree on are listed: a within-team regression and a simple same-team, same-minute comparison."),
    h("ul", { class: "small" }, G.findings.map((x) => h("li", {}, x.text))),
    h("p", { class: "small muted" }, `Teams' extra shots and expected goals when losing are labelled "depends on method" (one method finds them, the other does not), so they are not listed. ${G.players_headline}`),
    analyst() ? h("details", { class: "drawer" }, [h("summary", {}, `All ${G.rows.length} effects with both methods (${G.counts.robust || 0} robust, ${G.counts["depends on method"] || 0} depend on method, ${G.counts["no clear effect"] || 0} no clear effect)`),
      h("table", { class: "tiny", style: "width:100%" }, [h("thead", {}, h("tr", {}, ["Measure", "State", "Regression (90% range)", "Simple check (90% range)", "Label"].map((x) => h("th", { style: "text-align:left" }, x)))),
        h("tbody", {}, G.rows.map((r) => h("tr", {}, [h("td", {}, r.label_metric), h("td", {}, STATE_WORD[r.state]),
          h("td", {}, `${r3(r.regression)} (${r3(r.regression_lo90)} to ${r3(r.regression_hi90)})`), h("td", {}, `${r3(r.check)} (${r3(r.check_lo90)} to ${r3(r.check_hi90)})`),
          h("td", {}, LABEL_TAG[r.label] || r.label)])))]),
      h("p", { class: "tiny muted" }, "Change per 90 (or in the measure's unit) relative to drawing. Robust = both ranges exclude zero with the same sign; depends on method = only one does, or they disagree; no clear effect = neither does. Rule added after the v4 results (post-hoc).")]) : null]);
}

// ---------------------------------------------------------------------------------------------- team page
function stateMultiples(T) {
  const grid = h("div", { class: "grid3" });
  const wrap = h("section", { "data-chart-wrap": "game-state", "data-fig": "game-state" }, [h("p", { class: "small muted", "data-scope": "1" },
    `${seasonLabel(T.season)} · ${T.team}, minutes in each game state (winning ${f(T.minutes.share_leading, "pct")}, drawing ${f(T.minutes.share_drawing, "pct")}, losing ${f(T.minutes.share_trailing, "pct")})`),
    legend([["var(--c1)", T.team, "team"], ["var(--faint)", "League average in the same state", "league"]]), grid]);
  for (const [k, lab, d] of PANEL) {
    const vals = ["leading", "drawing", "trailing"].map((st) => [T.states[st][k], T.league[st][k]]);
    const all = vals.flat().filter(ok), mx = Math.max(...all, 1e-9) * 1.15;
    const g = [], bw = 26, gap = 20, x0 = 8, hh = 110;
    ["leading", "drawing", "trailing"].forEach((st, i) => {
      const [tv, lv] = vals[i], x = x0 + i * (2 * bw + gap);
      const cc = (T.contrasts[k] || {})[st === "trailing" ? "trailing_minus_drawing" : st === "leading" ? "leading_minus_drawing" : ""];
      if (ok(tv)) g.push(s("rect", { x, y: hh - (tv / mx) * hh + 14, width: bw, height: Math.max(1, (tv / mx) * hh), fill: "var(--c1)", "data-series": "team",
        "data-ci": ci({ t: `${T.team}: ${STATE_WORD[st].toLowerCase()}`, s: `${seasonLabel(T.season)} · ${lab}`, r: [[lab, f(tv, d)], ["League average in this state", f(lv, d)]],
          rng: cc ? `${sg(cc.lo90, 3)} to ${sg(cc.hi90, 3)} (change vs drawing)` : null, n: cc ? `within-team change vs drawing ${sg(cc.diff, 3)}` : null }) }));
      if (ok(lv)) g.push(s("rect", { x: x + bw, y: hh - (lv / mx) * hh + 14, width: bw, height: Math.max(1, (lv / mx) * hh), fill: "var(--faint)", "data-series": "league",
        "data-ci": ci({ t: `League average: ${STATE_WORD[st].toLowerCase()}`, s: `${seasonLabel(T.season)} · ${lab}`, r: [[lab, f(lv, d)]] }) }));
      g.push(s("text", { x: x + bw, y: 140, "text-anchor": "middle", class: "tiny", fill: "currentColor" }, STATE_WORD[st]));
      g.push(s("text", { x: x + bw / 2, y: hh - (ok(tv) ? (tv / mx) * hh : 0) + 10, "text-anchor": "middle", class: "tiny", fill: "currentColor" }, f(tv, d)));
    });
    const cmt = T.contrasts[k] || {};
    const tr = cmt.trailing_minus_drawing, ld = cmt.leading_minus_drawing;
    grid.append(h("section", { class: "panel" }, [h("div", { class: "small", style: "font-weight:700" }, lab),
      s("svg", { viewBox: "0 0 240 148", "data-chart": "game-state", "aria-label": `${lab}: ${["leading", "drawing", "trailing"].map((st, i) => `${STATE_WORD[st]} ${f(vals[i][0], d)} (league ${f(vals[i][1], d)})`).join(", ")}`, style: "width:100%;max-width:280px" }, g),
      analyst() && (tr || ld) ? h("p", { class: "tiny muted" }, `Within-team change vs drawing (adjusted for minute, home, red cards, opponent): losing ${tr ? `${sg(tr.diff, 3)} (${sg(tr.lo90, 3)} to ${sg(tr.hi90, 3)})` : "–"}; winning ${ld ? `${sg(ld.diff, 3)} (${sg(ld.lo90, 3)} to ${sg(ld.hi90, 3)})` : "–"}`) : null]));
  }
  return wrap;
}

function styleChart(T, metric, mode) {
  const ser = T.series[metric] || [];
  if (!ser.length) return h("p", { class: "muted" }, "No matches.");
  const key = mode === "adjusted" ? "adj" : "raw";
  const day0 = Date.parse(ser[0].date), dx = (d) => (Date.parse(d) - day0) / 864e5;
  const dfmt = (v) => new Date(day0 + v * 864e5).toISOString().slice(5, 10);
  const line = ser.filter((p) => ok(p[key][0])).map((p) => ({ x: dx(p.date), y: p[key][0], lo: p[key][0] - 1.645 * p[key][1], hi: p[key][0] + 1.645 * p[key][1], label: `${p.date} v ${p.opponent}` }));
  const raw = ser.filter((p) => ok(p[key][2])).map((p) => ({ x: dx(p.date), y: p[key][2], label: `${p.date} v ${p.opponent}` }));
  const mk = T.spells.slice(1).map((m) => ({ x: dx(m.start), label: m.manager, note: `New manager from ${m.start}` }));
  const span = dx(ser[ser.length - 1].date) || 1;
  return h("div", { "data-chart-wrap": "style-line" }, [legend([[CAT[0], "rating (line) with 90% band", "Rating"], ["var(--faint)", "single-match value (dots)", "Single-match value"], ["var(--c7)", "manager change (new manager named)"]]),
    lines([{ name: "Rating", color: CAT[0], pts: line }, { name: "Single-match value", color: "var(--faint)", pts: raw, width: 0, dots: true }],
      { marks: mk, xfmt: dfmt, markColor: "var(--c7)", xticks: [0, 0.25, 0.5, 0.75, 1].map((q) => Math.round(q * span)), sub: `${T.team} · ${seasonLabel(T.season)} · ${mode === "adjusted" ? "score-adjusted" : "raw"}`, xname: "Match" })]);
}

function blockPitch(T) {
  const bh = T.block_height, svg = pitchSvg(), g = s("g");
  if (ok(bh.team)) {
    const cx = (v) => Math.max(0, Math.min(L, v));
    g.append(s("rect", { x: 0, y: 0, width: cx(bh.team), height: W, fill: "var(--c1)", opacity: 0.12 }));
    for (const [v, c, d, who] of [[bh.league_min, "var(--muted)", true, "League lowest block"], [bh.league_max, "var(--muted)", true, "League highest block"], [bh.team, "var(--c1)", false, T.team]])
      g.append(s("line", { x1: cx(v), x2: cx(v), y1: 0, y2: W, stroke: c, "stroke-width": 1.4, "stroke-dasharray": d ? "1.5 1.5" : null,
        "data-ci": ci({ t: who, s: `${seasonLabel(T.season)} · average defensive block`, r: [["Metres from own goal", f(v, 1)]] }) }));
  }
  svg.append(g);
  return figure("Block height on the pitch", "metres from own goal; the team defends the left goal",
    "Shaded: how far from its own goal the defensive block sits on average this season.", svg,
    legend([["var(--c1)", `${T.team}: ${f(bh.team, 1)} m`], ["var(--muted)", `league lowest ${f(bh.league_min, 1)} m and highest ${f(bh.league_max, 1)} m (dashed)`]]),
    { id: "block-height", scope: `${seasonLabel(T.season)} · ${T.team}, all league matches` });
}

async function teamPage(el, tid, params) {
  const M = await meta();
  const T = await get(`/v4/team/${tid}${params.get("season") ? `?season=${encodeURIComponent(params.get("season"))}` : ""}`);
  const A = T.adjusted, col = M.clubs[String(T.team_id)];
  const metric = ["axis1", "axis2", "axis3", "axis4", "axis5"].includes(params.get("metric")) ? params.get("metric") : "axis1";
  const go = (season, m) => { location.hash = `#/styles/team/${tid}?season=${season}&metric=${m}`; };
  el.append(h("section", { class: "cband", style: kitStyle(col) }, [h("div", { class: "stripe", "aria-hidden": "true" }), h("div", { class: "in" }, [
    h("div", { class: "row", style: "justify-content:space-between" }, [h("div", { class: "kicker" }, `Teams & styles · ${seasonLabel(T.season)}`),
      h("label", { class: "small muted" }, ["Season ", h("select", { "aria-label": "Season", onchange: (e) => go(e.target.value, metric) },
        T.seasons.map((x) => h("option", { value: x, selected: x === T.season }, seasonLabel(x))))])]),
    h("h1", {}, T.team),
    h("p", {}, [T.cluster ? h("span", { class: "tag" }, `${T.cluster.name}${analyst() ? ` · fits ${f(T.cluster.fit, 2)}` : ""}`) : null, " ",
      h("a", { href: `#/club/${T.team_id}?season=${T.season}` }, "Club page →"), " ", h("a", { href: "/styles" }, "All teams and styles →")]),
    h("p", { class: "small muted" }, ["Style cluster by season: ", T.clusters_by_season.map((c) => `${seasonLabel(c.season)} ${c.cluster}`).join(" · ")]),
    h("p", { class: "small muted" }, T.spells.length ? `Manager${T.spells.length > 1 ? "s" : ""}: ${T.spells.map((m) => `${m.manager} (${m.matches} matches)`).join(", ")}` : "")])]));
  // style chart
  const axn = T.axis_names;
  const msel = h("select", { "aria-label": "Style axis", onchange: (e) => go(T.season, e.target.value) }, ["axis1", "axis2", "axis3", "axis4", "axis5"].map((a) => h("option", { value: a, selected: a === metric }, axn[a])));
  const chartBox = h("div");
  const paint = () => { const md = getMode(A); chartBox.replaceChildren(...[toggle(A, paint), A.verdict !== "Passed" && md === "adjusted" ? h("p", { class: "tiny" }, [verdictChip("EXPLORATORY", "Exploratory"), " ", A.note]) : null, styleChart(T, metric, md)].filter(Boolean)); };
  paint();
  el.append(sectionTitle("Style", "Season style chart"), h("section", { class: "panel" }, [figure(`${axn[metric]}: rating through the season`,
    "standardised style score by match date (MM-DD)", "The line is the opponent-adjusted rating from the matches so far; dots are single-match values; dashed purple lines mark manager changes. Move along the chart (or use the arrow keys) to read each match.",
    h("div", {}, [h("div", { class: "controls" }, [h("label", {}, "Style axis "), msel]), chartBox]), null,
    { id: "style-line", scope: `${seasonLabel(T.season)} · ${T.team}, ${(T.series[metric] || []).length} league matches` })]));
  el.append(h("div", { class: "grid2", style: "margin-top:16px;align-items:start" }, [h("section", { class: "panel" }, blockPitch(T)),
    h("section", { class: "panel" }, [h("h3", { style: "margin-top:0" }, "Time in each game state"),
      h("p", {}, `Winning ${f(T.minutes.share_leading, "pct")} · drawing ${f(T.minutes.share_drawing, "pct")} · losing ${f(T.minutes.share_trailing, "pct")} of minutes.`),
      h("h3", {}, "Game management"),
      h("p", { class: "small" }, ok(T.game_management.npxg_conceded_p90_leading_by_1) ? `When a goal up: ${f(T.game_management.npxg_conceded_p90_leading_by_1)} npxG conceded per 90, against ${f(T.game_management.expected_p90)} expected for those opponents and minutes (${sg(T.game_management.vs_expected_p90)}; lower is better).` : "Never led by one goal for long enough to measure."),
      h("p", { class: "small" }, `Points won after falling behind: ${T.game_management.points_from_losing_positions ?? 0} from ${T.game_management.matches_trailed ?? 0} matches. Points dropped from winning positions: ${T.game_management.points_dropped_from_winning_positions ?? 0} from ${T.game_management.matches_led ?? 0} matches.`),
      analyst() ? h("p", { class: "tiny muted" }, `Minutes a goal up: ${f(T.game_management.minutes_leading_by_1, 0)}. Expected = league npxG conceded per 90 by teams leading by one, by minute bucket, times each opponent's attacking strength (its npxG per 90 / league).`) : null])]));
  try { const box = h("div", { id: "setpieces" }); await teamV6(box, T.team_id, T.season, ["finishing", "setpieces"]); if (box.childNodes.length) el.append(sectionTitle("Finishing and set pieces", "Finishing and goalkeeping vs expected · set pieces"), box); } catch (e) { /* no v6 data */ }   // v6
  try { await teamShots(el, T.team_id, T.season, "team"); } catch (e) { /* no v6.5 data */ }   // v6.5: Shots for / against
  el.append(sectionTitle("Game state", "When they're winning / drawing / losing"),
    h("p", { class: "small muted" }, `Blue: ${T.team}; grey: league average in the same state. Better teams lead more often, so compare each bar with the league bar for the same state.${T.partial ? " 2026-27 has only 10 matches: thin samples." : ""}`),
    stateMultiples(T));
  if (T.manager_changes.length) {
    const Mg = await get("/v4/managers");
    el.append(managersSection(Mg, axn, A, T.manager_changes));
  }
}

// ---------------------------------------------------------------------------------------------- overview
export async function render(el, rest, params) {
  if (rest[0] === "team" && rest[1]) return teamPage(el, rest[1], params);
  const S = await get("/v4/styles");
  const A = S.adjusted, axn = Object.fromEntries(Object.entries(S.axis_names).map(([k, v]) => [k, v.name]));
  const focus = params.get("team") ? +params.get("team") : null;
  el.append(h("div", { class: "kicker" }, "Teams & styles"), h("h1", {}, "How every team plays"),
    h("p", { class: "lede" }, `Each dot is a team-season on the two main style axes: ${axn.axis1} (left to right) and ${axn.axis2} (top to bottom). Colour = style cluster; lines join a team's seasons (2024-25 → 2025-26 → 2026-27 rounds 1-10, smaller dots).`));
  const sel = h("select", { "aria-label": "Highlight a team", onchange: (e) => { location.hash = e.target.value ? `#/styles?team=${e.target.value}` : "#/styles"; } },
    [h("option", { value: "" }, "Highlight a team…"), ...S.teams.map((t) => h("option", { value: t.team_id, selected: t.team_id === focus }, t.team))]);
  const mapBox = h("div");
  const paint = () => { const md = getMode(A); mapBox.replaceChildren(...[toggle(A, paint), md === "adjusted" && A.verdict !== "Passed" ? h("p", { class: "tiny" }, [verdictChip("EXPLORATORY", "Exploratory"), " ", A.note]) : null, styleMap(S, md, focus)].filter(Boolean)); };
  paint();
  const per = ["2024-25", "2025-26", "2026-27"].map((se) => `${seasonLabel(se)} ${S.points.filter((p) => p.season === se).length}`).join(", ");
  el.append(h("section", { class: "panel", "data-fig": "style-map" }, [h("p", { class: "small muted", "data-scope": "1" }, `All three seasons: ${S.points.length} team-seasons (${per}), all league matches`),
    h("div", { class: "controls" }, [sel, focus ? h("a", { href: `#/styles/team/${focus}` }, "Open team page →") : null]), mapBox,
    legend(S.clusters.map((c) => [CAT[c.id % CAT.length], c.name])),
    h("p", { class: "tiny muted" }, "Hover, tap or focus a dot for the team, season, cluster and how clearly it fits (0 to 1); click to open the team page. Click a cluster in the legend to hide or show it.")]));
  if (analyst()) el.append(loadingsTable(S));
  el.append(sectionTitle("Style clusters", `${S.clusters.length} kinds of team`), clusterCards(S));
  el.append(sectionTitle("Teams", "Open a team page"), h("div", { class: "row", style: "flex-wrap:wrap;gap:6px" },
    S.teams.map((t) => h("a", { class: "chip", href: `#/styles/team/${t.team_id}` }, t.team))));
  if (S.game_state) el.append(gameStateSection(S.game_state));
  try { await leagueShots(el, params.get("shots_season") || undefined); } catch (e) { /* no v6.5 data */ }   // v6.5: league shot zones
  const Mg = await get("/v4/managers");
  el.append(managersSection(Mg, axn, A));
  if (location.hash === "#managers" || params.get("section") === "managers") setTimeout(() => document.getElementById("managers")?.scrollIntoView(), 50);
}
