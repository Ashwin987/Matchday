import { get, badge } from "../api.js";
import { h, s, figure, intervals, pctBars, pitchSvg, legend, py, metaRow, scale, CAT, fmt, sgn, L, W } from "../svg.js";
import { renderHighlights } from "./highlights.js";
import { ci } from "../chart_interact.js";

export function searchBox(onPick, placeholder = "Search players (e.g. Saka, Ødegaard)") {
  const box = h("input", { type: "search", placeholder, "aria-label": "Search players", autocomplete: "off" });
  const list = h("ul", { class: "list", role: "listbox", "aria-label": "Search results" });
  let timer;
  const run = async () => {
    const q = box.value.trim();
    const R = await get(`/players?search=${encodeURIComponent(q)}&limit=12`);
    list.replaceChildren(...R.results.map((r) => h("li", {}, h("button", { type: "button", onclick: () => onPick(r) },
      [h("span", {}, r.name), h("span", { class: "muted small" }, `${r.team || ""} · ${r.season || ""} · ${Math.round(r.minutes)} min${r.has_scouting ? " · card" : ""}`)]))));
  };
  box.addEventListener("input", () => { clearTimeout(timer); timer = setTimeout(run, 180); });
  return { box, list, run };
}

const COL = { good: "var(--good)", bad: "var(--bad)", neutral: "var(--neutral)" };
const RISK_ROWS = [["gains_p90", "Gains per 90", "good"], ["losses_p90", "Losses per 90 (size)", "bad"], ["turnovers_p90", "Turnovers per 90", "bad"],
  ["counters_conceded_p90", "Counters conceded per 90", "bad"], ["usage", "Usage (share of team on-ball actions)", "neutral"],
  ["value_per100_actions", "Value per 100 actions", "good"], ["onoff_xgd_p90", "On/off: team xG difference per 90", "good"]];
const valTxt = (v) => (v === null || v === undefined ? "–" : Math.abs(v) >= 100 ? v.toFixed(0) : Math.abs(v) >= 10 ? v.toFixed(1) : v.toFixed(2));

// one metric row: label (wrapped), bar coloured by meaning, reliability marker, hover with definition / value / peers / reliability
export function metricRow(m, { showRel = true } = {}) {
  const W0 = 420, H0 = 22, x = scale(0, 100, 0, W0 - 40);
  const svg = s("svg", { viewBox: `0 0 ${W0} ${H0}`, class: "mbar" });
  svg.append(s("rect", { x: 0, y: 4, width: x(100), height: 14, rx: 3, fill: "var(--mid)" }));
  if (m.percentile !== null && m.percentile !== undefined)
    svg.append(s("rect", { x: 0, y: 4, width: x(m.percentile), height: 14, rx: 3, fill: COL[m.direction] || COL.neutral }));
  if (showRel && m.reliability) svg.append(s("path", { d: `M${x(100 * m.reliability)} 5 l4 6 -4 6 -4 -6z`, fill: "var(--ink)", opacity: 0.28 }));
  svg.append(s("text", { x: x(100) + 6, y: 16, class: "ink" }, m.percentile === null || m.percentile === undefined ? "–" : `${Math.round(m.percentile)}`));
  const tipTxt = `${m.definition || m.label}\nvalue ${valTxt(m.value)}${m.interval90 ? ` (90% ${sgn(m.interval90[0], 2)} to ${sgn(m.interval90[1], 2)})` : ""}` +
    `\npercentile among ${m.peers} peers: ${m.percentile === null || m.percentile === undefined ? "–" : Math.round(m.percentile)}` +
    `\nreliability: ${m.reliability ? m.reliability.toFixed(2) : "n/a"} (${m.reliability_label})${m.flag ? `\n${m.flag}` : ""}`;
  const row = h("div", { class: "mrow", tabindex: 0, title: tipTxt, "aria-label": tipTxt.replace(/\n/g, "; ") }, [
    h("div", { class: "mlab" }, [h("div", {}, [m.label, m.noisy ? h("span", { class: "badge-noisy", title: "Too unreliable over one season to judge him on" }, "noisy") : null]), h("div", { class: "muted small" },
      `${valTxt(m.value)}${m.interval90 ? `  [${sgn(m.interval90[0], 2)}, ${sgn(m.interval90[1], 2)}]` : ""} · rel. ${m.reliability ? m.reliability.toFixed(2) : "n/a"} (${m.reliability_label})` +
      (m.note ? ` · ${m.note}` : "") + (m.flag ? ` · ${m.flag}` : ""))]),
    svg]);
  return row;
}

export function blocksView(P) {
  const wrap = h("div", { class: "blocks" });
  for (const b of P.blocks) {
    wrap.append(h("h3", { class: "blockh" }, `${b.block} (${b.items.length} of ${b.quota})`));
    if (b.unfilled || b.note) wrap.append(h("p", { class: "muted small" }, b.note || b.unfilled));
    for (const m of b.items) wrap.append(metricRow(m));
  }
  if (P.shown_separately && P.shown_separately.length) {
    wrap.append(h("h3", { class: "blockh" }, "Shown separately"));
    for (const m of P.shown_separately) wrap.append(metricRow(m));
  }
  return wrap;
}

// ---------------------------------------------------------------------------------------------- maps (SVG)
// v6.3: every mark carries a tooltip (player, club and season, what it is, where; minute when known); series via data-series
let WHO = {};
const zoneOf = (x, y) => `${x < 35 ? "own third" : x < 70 ? "middle third" : "final third"}, ${y < 22.7 ? "right" : y > 45.3 ? "left" : "centre"}`;
const where = (p) => [["Where", zoneOf(p.x, p.y)], p.minute != null ? ["Minute", `${p.minute}'`] : null].filter(Boolean);
const tipFor = (what, rows = []) => ci({ t: WHO.name ? `${WHO.name}: ${what}` : what, s: WHO.s, r: rows });
function dots(svg, pts, { r = 0.9, fill, stroke, op = 0.7, tipf, series } = {}) {
  const g = s("g");
  for (const p of pts) {
    const tp = tipf ? tipf(p) : "Action";
    const t = typeof tp === "string" ? { what: tp, rows: where(p) } : tp;
    g.append(s("circle", { cx: p.x, cy: py(p.y), r: typeof r === "function" ? r(p) : r, fill: typeof fill === "function" ? fill(p) : fill,
      stroke: stroke ? (typeof stroke === "function" ? stroke(p) : stroke) : null, "stroke-width": 0.3, opacity: op, "data-series": series ? series(p) : null, "data-ci": tipFor(t.what, t.rows) }));
  }
  svg.append(g);
}
function arrows(svg, pts, colf, tipf = () => "Pass", series = null) {
  const g = s("g");
  for (const p of pts) {
    if (p.end_x === null) continue;
    const ser = series ? series(p) : null;
    g.append(s("line", { x1: p.x, y1: py(p.y), x2: p.end_x, y2: py(p.end_y), stroke: colf(p), "stroke-width": 0.35, opacity: 0.65, "pointer-events": "none", "data-series": ser }));
    g.append(s("circle", { cx: p.end_x, cy: py(p.end_y), r: 0.9, fill: colf(p), "data-series": ser,
      "data-ci": tipFor(tipf(p), [["From", zoneOf(p.x, p.y)], ["To", zoneOf(p.end_x, p.end_y)], p.minute != null ? ["Minute", `${p.minute}'`] : null].filter(Boolean)) }));
  }
  svg.append(g);
}
const TYPECOL = { Tackle: CAT[0], Interception: CAT[1], BallRecovery: CAT[2], Clearance: CAT[3], Block: CAT[6] };

export function mapsView(P) {
  const M = P.maps, g = P.group, out = [];
  WHO = { name: P.name, s: [P.team, P.season].filter(Boolean).join(", ") };
  const scope = `${P.team ? `${P.team}, ` : ""}${P.season}: ${Math.round(P.minutes || 0).toLocaleString("en-GB")} minutes`;
  const fig = (id, ...a) => { const f = figure(...a); f.setAttribute("data-fig", id);
    f.querySelector("h3").after(h("div", { class: "unit scope", "data-scope": "1" }, scope)); return f; };
  if (["CB", "FB", "DM/CM"].includes(g)) {
    const a = pitchSvg(); dots(a, M.defensive, { fill: (p) => TYPECOL[p.type], tipf: (p) => p.type, series: (p) => p.type });
    out.push(fig("map-defensive", "Defensive actions by type", `${M.defensive.length} actions; metres, attacking left to right`, "Where he wins or clears the ball; his own goal is on the left.",
      a, legend(Object.entries(TYPECOL).map(([k, c]) => [c, `${k} (${M.defensive.filter((p) => p.type === k).length})`, k]))));
    const b = pitchSvg();
    dots(b, M.aerials, { fill: (p) => (p.won ? "var(--good)" : "var(--bad)"), r: 0.9, tipf: (p) => `Aerial duel ${p.won ? "won" : "lost"}`, series: (p) => (p.won ? "won" : "lost") });
    const gg = s("g");
    for (const p of M.ground) {
      if (p.type === "Challenge") gg.append(s("path", { d: `M${p.x - 1} ${py(p.y) - 1} l2 2 M${p.x + 1} ${py(p.y) - 1} l-2 2`, stroke: "var(--ink)", "stroke-width": 0.35, "data-series": "dribbled", "data-ci": tipFor("Dribbled past", where(p)) }));
      else gg.append(s("rect", { x: p.x - 0.7, y: py(p.y) - 0.7, width: 1.4, height: 1.4, fill: "var(--good)", opacity: 0.7, "data-series": "won", "data-ci": tipFor("Tackle against a take-on: won", where(p)) }));
    }
    b.append(gg);
    out.push(fig("map-duels", "Duels", `${M.aerials.length} aerials (circles: won green, lost red); ground duels (squares = won, × = dribbled past)`,
      "Duels won and lost, and where he was dribbled past.", b, legend([["var(--good)", "won"], ["var(--bad)", "lost"], ["var(--ink)", "× dribbled past", "dribbled"]])));
  }
  if (g === "DM/CM") {
    const a = pitchSvg(); dots(a, M.recoveries, { fill: "var(--c3)", tipf: () => "Ball recovery" });
    out.push(fig("map-recoveries", "Ball recoveries", `${M.recoveries.length} recoveries`, "Where he picks up loose balls.", a));
    const b = pitchSvg(); arrows(b, M.prog_passes, () => "var(--c1)", () => "Progressive pass (end point)");
    out.push(fig("map-prog-passes", "Progressive passes", `${M.prog_passes.length} passes`, "Completed passes that move the ball at least 25% closer to goal or into the box.", b));
    const c = pitchSvg(); dots(c, M.turnovers, { fill: "var(--bad)", tipf: (p) => `Turnover: ${p.kind || "lost ball"}` });
    out.push(fig("map-turnovers", "Turnovers", `${M.turnovers.length} turnovers`, "Failed passes, failed take-ons, dispossessions and miscontrols.", c));
  }
  if (["AM", "W", "ST"].includes(g)) {
    const a = pitchSvg();
    dots(a, M.shots, { r: (p) => 0.6 + 3.2 * Math.sqrt(p.xg || 0), fill: (p) => (p.goal ? "var(--good)" : "none"), stroke: (p) => (p.goal ? "var(--good)" : "var(--c1)"), op: 0.85,
      tipf: (p) => ({ what: p.goal ? "Goal" : "Shot", rows: [["xG", fmt(p.xg, 2)], ["Outcome", p.goal ? "goal" : "no goal"], ...where(p)] }), series: (p) => (p.goal ? "goal" : "no goal") });
    const np = M.shots.length, xg = M.shots.reduce((t, p) => t + (p.xg || 0), 0), gl = M.shots.filter((p) => p.goal).length;
    out.push(fig("map-shots", "Shot map (non-penalty)", `circle area = xG; ${np} shots, ${fmt(xg, 1)} xG, ${gl} goals`, "Bigger circles are better chances; filled = goal.", a, legend([["var(--good)", "goal"], ["var(--c1)", "no goal"]])));
    const holder = h("div");
    const tabs = h("div", { class: "controls", role: "tablist" });
    const show = (kind) => {
      tabs.querySelectorAll("button").forEach((x) => x.setAttribute("aria-pressed", String(x.dataset.k === kind)));
      const pts = kind === "open" ? M.chances_open : M.chances_set_piece, b = pitchSvg();
      arrows(b, pts, (p) => (p.assist ? "var(--c2)" : "var(--c1)"), (p) => (p.assist ? "Key pass: assist" : "Key pass (end point)"), (p) => (p.assist ? "assist" : "key pass"));
      holder.replaceChildren(fig(`map-chances-${kind}`, kind === "open" ? "Chances created: open play" : "Chances created: set pieces",
        `${pts.length} key passes (orange = assist)`, kind === "open" ? "Key passes from open play (the panel uses these)." : "Key passes from corners and free kicks, shown separately.", b, legend([["var(--c1)", "key pass"], ["var(--c2)", "assist"]])));
    };
    for (const [k, lab] of [["open", "Open play"], ["sp", "Set pieces"]]) tabs.append(h("button", { type: "button", "data-k": k, onclick: () => show(k) }, lab));
    show("open");
    out.push(h("div", {}, [tabs, holder]));
  }
  if (g === "GK") {
    const fy = M.goal_frame.y, fz = M.goal_frame.z, sx = scale(fy[0] - 0.6, fy[1] + 0.6, 0, 380), sz = scale(0, fz + 4, 160, 0);
    const svg = s("svg", { viewBox: "0 0 380 170", "data-chart": "goal-mouth" });
    svg.append(s("rect", { x: sx(fy[0]), y: sz(fz), width: sx(fy[1]) - sx(fy[0]), height: sz(0) - sz(fz), fill: "none", stroke: "var(--ink)", "stroke-width": 2.5 }));
    for (const p of M.goal_mouth) svg.append(s("circle", { cx: sx(p.goal_mouth_y), cy: sz(p.goal_mouth_z), r: 2 + 14 * Math.sqrt(p.psxg_baseline),
      fill: p.goal ? "var(--bad)" : "none", stroke: p.goal ? "var(--bad)" : "var(--c1)", "stroke-width": 1, opacity: 0.8, "data-series": p.goal ? "goal" : "saved",
      "data-ci": tipFor(p.goal ? "Goal conceded" : "Save", [["PSxG", fmt(p.psxg_baseline, 2)], ["Outcome", p.goal ? "goal" : "saved"], p.minute != null ? ["Minute", `${p.minute}'`] : null].filter(Boolean)) }));
    const ps = M.goal_mouth.reduce((t, p) => t + p.psxg_baseline, 0), gl = M.goal_mouth.filter((p) => p.goal).length;
    out.push(fig("map-goal-mouth", "Shots on target faced (keeper's view)", `size = PSxG (baseline: xG recalibrated on shots on target); ${M.goal_mouth.length} shots, PSxG ${fmt(ps, 1)}, ${gl} goals`,
      "Red = goal conceded; hollow = saved. Bigger = harder shot.", svg, legend([["var(--bad)", "goal"], ["var(--c1)", "saved"]])));
    if (M.goals_prevented) {
      const gp = M.goals_prevented;
      out.push(fig("goals-prevented", "Goals prevented per 90", "PSxG minus goals conceded per 90, 90% match-bootstrap interval",
        "Noisy over one season: the interval usually spans zero, so treat the point value with care.",
        intervals([{ label: "goals prevented per 90", value: gp.goals_prevented_p90, ci: [gp.gp_p90_lo90, gp.gp_p90_hi90], color: CAT[0], sub: `${P.name}, ${WHO.s}`, what: "Goals prevented per 90" }], { left: 170 })));
    }
    const b = pitchSvg(); const cmap = { Punch: "var(--c2)", KeeperSweeper: "var(--c1)", Smother: "var(--c7)" };
    dots(b, M.claims, { fill: (p) => (p.type === "Claim" ? (p.won ? "var(--good)" : "var(--bad)") : cmap[p.type]), tipf: (p) => (p.type === "Claim" ? `Claim ${p.won ? "held" : "dropped"}` : p.type === "KeeperSweeper" ? "Sweeper action" : p.type), series: (p) => p.type });
    out.push(fig("map-claims", "Claims, punches and sweeping", `${M.claims.length} actions`, "Green = claim, red = dropped claim, orange = punch, blue = sweeper action, purple = smother.", b));
  }
  return h("div", { class: "grid2" }, out.map((x) => h("section", { class: "card" }, x)));
}

// ---------------------------------------------------------------------------------------------- page
export async function render(el, [pid, tab], params) {
  el.append(h("h1", {}, "Players"));
  const { box, list, run } = searchBox((r) => (location.hash = `#/players/${r.player_id}`));
  el.append(h("div", { class: "card" }, [box, list]));
  if (!pid) { run(); return; }
  const season = params.get("season") || undefined, vs = params.get("vs") || undefined;
  const base = await get(`/players/${pid}`);
  let P = null;
  try { P = await get(`/players/${pid}/position${season || vs ? "?" : ""}${season ? `season=${season}` : ""}${season && vs ? "&" : ""}${vs ? `vs=${encodeURIComponent(vs)}` : ""}`); } catch (e) { P = null; }
  const go = (o) => { const q = new URLSearchParams({ ...(P ? { season: P.season } : {}), ...o }); location.hash = `#/players/${pid}${tab ? "/" + tab : ""}?${q}`; };
  // header
  const head = h("section", { class: "card", style: "margin-top:16px" }, [h("h2", { style: "margin:0" }, base.name)]);
  if (P) {
    head.append(metaRow([`${P.team} · ${P.season}`, `group ${P.group} (listed positions, minutes-weighted; ${Math.round(P.share * 100)}% of minutes)`,
      P.hybrid ? h("span", { class: "badge flag" }, `hybrid: ${P.group} ${Math.round(P.share * 100)}% / ${P.second_group} ${Math.round((P.second_share || 0) * 100)}%`) : null,
      base.age !== null ? `age ${base.age}` : null, `${Math.round(P.minutes)} min`,
      `roles-v1 role ${P.roles_v1_role ?? "–"} (not used for peers)`,
      base.has_scouting ? h("a", { href: `#/scouting/${pid}` }, "At another club →") : null]));
    const ssel = h("select", { "aria-label": "Season", onchange: (e) => go({ season: e.target.value }) }, P.seasons.map((x) => h("option", { value: x, selected: x === P.season }, x)));
    const ctr = [h("label", {}, ["Season ", ssel])];
    if (P.hybrid) ctr.push(h("button", { type: "button", "aria-pressed": String(P.compared_with !== P.group),
      onclick: () => go({ vs: P.compared_with === P.group ? P.second_group : P.group }) }, P.compared_with === P.group ? `Compare against ${P.second_group} peers` : `Back to ${P.group} peers`));
    head.append(h("div", { class: "controls" }, ctr));
  } else head.append(h("p", { class: "muted" }, "No position unit for this player (needs minutes in a listed position)."));
  el.append(head);
  // tabs
  const tabs = h("div", { class: "controls", role: "tablist" }, [
    h("a", { href: `#/players/${pid}${P ? `?season=${P.season}` : ""}`, role: "tab", "aria-selected": String(tab !== "highlights"), class: "tab" }, "Profile"),
    h("a", { href: `#/players/${pid}/highlights${P ? `?season=${P.season}` : ""}`, role: "tab", "aria-selected": String(tab === "highlights"), class: "tab" }, "Highlights")]);
  el.append(tabs);
  if (tab === "highlights") return renderHighlights(el, pid, P ? P.season : "2025-26", params.get("option"), params.get("pen") === "1");
  if (P) {
    const note = [P.template_note, `${P.peers} ${P.compared_with} peers with 900+ minutes in ${P.season}${P.peer ? "" : " (he is below 900 minutes: percentiles place him among them)"}`,
      P.models_note].filter(Boolean).join(" · ");
    el.append(h("section", { class: "card", style: "margin-top:12px" }, [
      h("h2", { style: "margin-top:0" }, `${P.compared_with} panel`), h("p", { class: "muted small" }, note),
      legend([["var(--good)", "higher is good"], ["var(--bad)", "higher is bad"], ["var(--neutral)", "neutral"], ["var(--faint)", "◆ reliability (x 100)"]]),
      blocksView(P),
      h("details", { class: "drawer" }, [h("summary", {}, `More metrics (${P.more.length}; low-reliability ones flagged)`), h("div", { class: "blocks" }, P.more.map((m) => metricRow(m)))])]));
    el.append(mapsView(P));
  }
  // risk profile + possession value (kept from v1)
  const seasons = base.seasons;
  if (!seasons.length) return;
  const cur = seasons.find((x) => P && x.season === P.season && x.team_id === P.team_id) || seasons[seasons.length - 1];
  const vrows = seasons.map((x) => ({ label: `${x.season} ${x.team} (${Math.round(x.minutes)} min)`, value: x.value_p90, ci: [x.value_lo, x.value_hi], color: CAT[0] }));
  const fams = Object.entries(cur.families_p90).filter(([k]) => k !== "keeper").map(([k, v]) => ({ label: k.replace("_", " "), value: v, color: v >= 0 ? CAT[0] : "var(--under)" }));
  el.append(h("div", { class: "grid2", style: "margin-top:16px" }, [
    h("section", { class: "card" }, figure("Value per 90 by season", "rating value per 90 (pv-v1.2; v1.1 in the 'more' drawer), 90% interval from 50 refits",
      "Possession value added per 90 minutes; the bar is the model's uncertainty, not match-to-match variation.", intervals(vrows, { left: 250 }))),
    h("section", { class: "card" }, figure(`Where the value comes from (${cur.season})`, "rating value per 90 by action family",
      "Positive = actions that raised his team's scoring chances net of conceding chances.", intervals(fams, { left: 120, zero: true })))]));
  const rk = cur.risk;
  if (rk) {
    const rows = RISK_ROWS.filter(([k]) => rk[`${k}_pct`] !== undefined && rk[`${k}_pct`] !== null)
      .map(([k, lab, kind]) => ({ label: lab, pct: k === "losses_p90" ? 100 - rk[`${k}_pct`] : rk[`${k}_pct`], value: rk[k], color: COL[kind] }));
    el.append(h("section", { class: "card", style: "margin-top:16px" }, [figure(`Risk profile (${cur.season})`, `percentile among ${rk.peer_label || "same-role players"} (${rk.n_peers} peers)`,
      "Green = higher is good, red = higher is risky, grey = neutral.", pctBars(rows)),
      h("p", { class: "small muted" }, `PCOE per 100 passes: ${cur.pcoe ? sgn(cur.pcoe.pcoe_per100, 2) : "–"}${cur.pcoe && cur.pcoe.label ? ` (${cur.pcoe.label})` : ""} · npxG + xA per 90: ${cur.xg ? fmt(cur.xg.npxg_xa_p90, 2) : "–"}`),
      turnoverDanger(cur.turnover_danger)]));
  }
}

// turnover danger: actual vs expected opponent chances after his turnovers (data/turnover_danger)
function turnoverDanger(td) {
  if (!td) return h("p", { class: "small muted" }, "Turnover danger: not available (under 900 minutes in the season, or goalkeeper).");
  const pct = (v) => (v === null || v === undefined ? "–" : `${Math.round(v)}th pct`);
  const col = (v) => (v > 0 ? "var(--bad)" : CAT[0]);
  const rows = [
    { label: "npxG, rest of opp. possession", value: td.above_xg_a_p90, ci: [td.above_xg_a_p90_lo, td.above_xg_a_p90_hi], color: col(td.above_xg_a_p90) },
    { label: "npxG, next 15 seconds", value: td.above_xg_b_p90, ci: [td.above_xg_b_p90_lo, td.above_xg_b_p90_hi], color: col(td.above_xg_b_p90) }];
  const line = (k, lab, d) => `${lab}: actual ${fmt(td[`${k}_p90`], d)} vs expected ${fmt(td[`exp_${k}_p90`], d)} per 90 (above expected ${sgn(td[`above_${k}_p90`], d)}, 90% [${sgn(td[`above_${k}_p90_lo`], d)}, ${sgn(td[`above_${k}_p90_hi`], d)}], ${pct(td[`above_${k}_p90_pct`])})`;
  return h("div", { class: "td-block", style: "margin-top:14px;border-top:1px solid var(--grid);padding-top:10px" }, [
    figure("Turnover danger", `opponent chances after his turnovers, actual minus expected per 90 (90% match-bootstrap interval); ${td.group} group`,
      `${fmt(td.turnovers_p90, 1)} turnovers per 90 (${pct(td.turnovers_p90_pct)}), ${td.n} in the season. Red = more danger than expected. ${td.label}.`,
      intervals(rows, { left: 220, zero: true })),
    h("p", { class: "small" }, line("xg_a", "npxG conceded, rest of possession", 3)),
    h("p", { class: "small" }, line("shot_a", "Opponent shots, rest of possession", 2)),
    h("p", { class: "small" }, line("xg_b", "npxG conceded, next 15 s", 3)),
    h("p", { class: "small muted" }, `Possession value check (failed passes and take-ons): actual npxG within 10 actions minus pv-v1.2 P(concede) = ${td.gap_npxg_per100 === null || td.gap_npxg_per100 === undefined ? "–" : sgn(td.gap_npxg_per100, 2)} per 100 turnovers. ` +
      `Split-half reliability of "above expected" (npxG per 90): r = ${fmt(td.reliability_xg_a_p90, 2)}; treat one season with caution.`)]);
}
