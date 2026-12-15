import { get, badge } from "../api.js";
import { h, s, figure, pctBars, zoneMap, legend, scale, metaRow, CAT, fmt, sgn } from "../svg.js";
import { searchBox } from "./players.js";
import { riskColor } from "./findings.js";
import { ci } from "../chart_interact.js";

const FLAG_NOTE = "His roles-v1 role groups him with players who play differently (e.g. deeper midfielders), so the predicted shift toward the role norm may be overstated.";

function strip(card) {
  const W0 = 640, H0 = 80, f = card.forecast, xs = card.strip.map((p) => p.forecast), ss = `${card.profile_unit.season} profile; roles-v1 role ${card.role}`;
  const lo = Math.min(...xs, f.lo90), hi = Math.max(...xs, f.hi90), pad = (hi - lo) * 0.05;
  const x = scale(lo - pad, hi + pad, 12, W0 - 12), svg = s("svg", { viewBox: `0 0 ${W0} ${H0}`, "data-chart": "forecast-strip" });
  const rank = (v) => `${1 + xs.filter((q) => q > v).length} of ${xs.length}`;
  card.strip.forEach((p, i) => svg.append(s("circle", { cx: x(p.forecast), cy: 30 + ((i * 37) % 19) - 9, r: 3.2, fill: "var(--faint)", opacity: 0.55, "data-series": "role",
    "data-ci": ci({ t: p.player_name, s: ss, r: [["Forecast rating value per 90", fmt(p.forecast)]], rank: rank(p.forecast) }) })));
  svg.append(s("line", { x1: x(f.lo90), x2: x(f.hi90), y1: 30, y2: 30, stroke: "var(--c2)", "stroke-width": 4, "stroke-linecap": "round", "pointer-events": "none" }));
  svg.append(s("circle", { cx: x(f.value), cy: 30, r: 7, fill: "var(--c2)", stroke: "var(--card)", "stroke-width": 2,
    "data-ci": ci({ t: card.name, s: `${card.team}; ${ss}`, r: [["Forecast rating value per 90", fmt(f.value)]], rng: `${fmt(f.lo90)} to ${fmt(f.hi90)}` }) }));
  const step = (hi - lo) / 4;
  for (let i = 0; i <= 4; i++) { const v = lo + i * step; svg.append(s("text", { x: x(v), y: H0 - 6, "text-anchor": "middle" }, v.toFixed(2))); }
  return svg;
}

export async function render(el, [pid]) {
  el.append(h("h1", {}, "At another club"));
  el.append(h("p", { class: "muted" }, "An interactive scouting card for any player with a 900-minute unit in 2025-26 or 2026-27 (rounds 1-10). Descriptive and exploratory: which club a player joins changed outcomes little in our tests."));
  const { box, list, run } = searchBox((r) => (location.hash = `#/scouting/${r.player_id}`), "Find a player (cards exist for 900+ minute units)");
  el.append(h("div", { class: "card" }, [box, list]));
  let id = pid;
  if (!id) { const r = await get("/players?search=Bruno%20Fernandes&limit=1"); id = r.results[0]?.player_id; run(); }
  let C;
  try { C = await get(`/players/${id}/scouting`); } catch (e) { el.append(h("p", { class: "err" }, e.message)); return; }
  renderCard(el, C);
}

// the scouting card itself (also used by the v3 player page, 'At another club' tab)
export function renderCard(el, C) {
  const head = h("section", { class: "card", style: "margin-top:16px" }, [
    h("div", { class: "row" }, [h("h2", { style: "margin:0" }, C.name), badge("DESCRIPTIVE", h), badge("EXPLORATORY", h)]),
    metaRow([`${C.team}`, `roles-v1 role ${C.role}: ${C.role_name} (listed ${C.listed_position || "?"})`,
      C.role_position_flag ? h("span", { class: "badge flag" }, "role differs from listed position") : null,
      C.age !== null ? `age ${C.age}` : null, `${Math.round(C.minutes_current_data)} min in current data`,
      `profile: ${C.profile_unit.season} ${C.profile_unit.team}`, h("a", { href: `#/players/${C.player_id}` }, "Player page →")])]);
  el.append(head);
  const f = C.forecast;
  const scope = (x) => ({ id: x, scope: `${C.profile_unit.team}, ${C.profile_unit.season}: ${Math.round(C.profile_unit.minutes).toLocaleString("en-GB")} minutes` });
  el.append(h("section", { class: "card", style: "margin-top:16px" }, figure("How good", `M0 forecast of rating value per 90 (90% interval); grey = the ${C.strip.length} players in his role`,
    "The M0 forecast has no club terms, so it is about the same at every club: it describes the player, not the fit.", strip(C),
    h("p", { class: "kpi", style: "margin:4px 0" }, `${fmt(f.value)} `), scope("forecast-strip"))));
  // how his game would change + club template
  const z = C.zones, diff = z.predicted.map((v, i) => v - z.now[i]);
  const tmplHolder = h("div", {}, h("p", { class: "muted small" }, "Select a club in the table below to show its role template here."));
  const maps = h("div", { class: "maps" }, [
    figure("Now", "share of on-ball actions per zone", "His current profile; attacking left to right, his team's left at the top.", zoneMap(z.now, { vmax: 0.25, sub: `${C.name}, now` }), null, scope("zones-now")),
    figure("After a move", `league-role blend, w = ${z.w_league.toFixed(2)}`, "Predicted profile at a new club: part his own, part his role's league norm.", zoneMap(z.predicted, { vmax: 0.25, sub: `${C.name}, after a move` }), null, scope("zones-after")),
    figure("Difference", "percentage points (blue more, red less)", "Where the prediction moves his actions.", zoneMap(diff, { diverging: true, vmax: 0.03, sub: `${C.name}, after a move minus now` }), null, scope("zones-diff")),
    tmplHolder]);
  const sec = h("section", { class: "card", style: "margin-top:16px" }, [h("h2", { style: "margin-top:0" }, "How his game would change"), maps]);
  if (C.role_position_flag) sec.append(h("p", { class: "note" }, FLAG_NOTE));
  el.append(sec);
  // risk
  el.append(h("section", { class: "card", style: "margin-top:16px" }, figure("Risk", `percentile among ${C.risk[1].n_peers} players in his role (current data)`,
    "Green = higher is good (efficiency, gains); red = higher is risky (turnovers, losses, counters); grey = neutral (usage, unusualness — exploratory).",
    pctBars(C.risk.map((r) => ({ label: r.label.split(":")[0] + (r.exploratory && !r.label.includes("exploratory") ? " (exploratory)" : ""), pct: r.percentile, value: r.value, color: riskColor(r.metric) })),
      { sub: `${C.name}, ${C.team}; percentile among ${C.risk[1].n_peers} in his role` }),
    legend([["var(--good)", "higher is good"], ["var(--bad)", "higher is risky"], ["var(--neutral)", "neutral"]]), scope("risk-profile"))));
  // clubs
  const rows = C.clubs.map((c) => {
    const tr = h("tr", { class: "clickable", tabindex: 0, role: "button", "aria-label": `Show ${c.team}'s role template` }, [
      h("td", {}, [c.team, c.is_current ? h("strong", {}, " (current)") : null]),
      h("td", c.template_source !== "team"
        ? { class: "num lm", title: `League mean: ${c.team} has fewer than 2 players in his role, so its template is the league role mean (the same value for every such club).` }
        : { class: "num" }, [fmt(c.mismatch, 2), c.template_source !== "team" ? h("span", { class: "badge", style: "margin-left:6px" }, "league mean") : null]),
      h("td", { class: "num" }, c.top_user ? `${sgn(c.displacement * 100, 1)} pts` : "–"),
      h("td", {}, c.top_user || "–"), h("td", { class: "small" }, c.note)]);
    const pick = () => {
      tbody.querySelectorAll("tr").forEach((r) => r.classList.remove("sel")); tr.classList.add("sel");
      tmplHolder.replaceChildren(figure(`${c.team}: role template`, `share of on-ball actions per zone${c.template_source !== "team" ? " (league role mean)" : ""}`,
        `How ${c.team}'s players in his role (${c.template_players} with 900+ min) spread their actions; compare with "Now". Mismatch ${fmt(c.mismatch, 2)}.`, zoneMap(c.template_zones, { vmax: 0.25, sub: `${c.team} role template` }), null, { id: "zones-template", scope: `${c.team}: ${c.template_players} players with 900+ minutes` }));
      tmplHolder.scrollIntoView({ block: "nearest", behavior: "smooth" });
    };
    tr.addEventListener("click", pick); tr.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); pick(); } });
    return tr;
  });
  const tbody = h("tbody", {}, rows);
  el.append(h("section", { class: "card", style: "margin-top:16px" }, [h("h2", { style: "margin-top:0" }, "The clubs"),
    h("p", { class: "small muted" }, "Sorted by displacement (his usage minus the club's top ball-user in his role; + = he would be the main ball-user). Lower mismatch = the club uses the role more like he plays it. Click or press Enter on a row to see that club's template."),
    h("div", { class: "tw" }, h("table", {}, [h("thead", {}, h("tr", {}, ["Club", "Mismatch", "Displacement", "Top ball-user in role", "Note"].map((t, i) => h("th", { class: i === 1 || i === 2 ? "num" : null }, t)))), tbody])),
    h("p", { class: "small muted" }, `Descriptive context, not a forecast of results. Competition for the ball is a registered hypothesis (H-D) awaiting fresh data. ${C.rule}.`)]));
}
