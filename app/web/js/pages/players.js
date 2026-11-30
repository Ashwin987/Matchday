import { get, badge } from "../api.js";
import { h, s, figure, intervals, pctBars, pitchSvg, legend, py, metaRow, CAT, fmt, sgn } from "../svg.js";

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

const RISK_ROWS = [["gains_p90", "Gains per 90", "good"], ["losses_p90", "Losses per 90 (size)", "bad"], ["turnovers_p90", "Turnovers per 90", "bad"],
  ["counters_conceded_p90", "Counters conceded per 90", "bad"], ["usage", "Usage (share of team on-ball actions)", "neutral"],
  ["value_per100_actions", "Value per 100 actions", "good"], ["onoff_xgd_p90", "On/off: team xG difference per 90", "good"]];
const COL = { good: "var(--good)", bad: "var(--bad)", neutral: "var(--neutral)" };

export async function render(el, [pid]) {
  el.append(h("h1", {}, "Players"));
  const { box, list, run } = searchBox((r) => (location.hash = `#/players/${r.player_id}`));
  el.append(h("div", { class: "card" }, [box, list]));
  if (!pid) { run(); return; }
  const P = await get(`/players/${pid}`);
  const seasons = P.seasons;
  if (!seasons.length) { el.append(h("p", {}, "No possession-value seasons for this player.")); return; }
  // the latest season with a roles-v1 unit (>= 900 min); otherwise the latest season
  const bySeason = seasons.slice().sort((a, b) => (a.season < b.season ? 1 : a.season > b.season ? -1 : b.minutes - a.minutes));
  const cur = bySeason.find((x) => x.role) || bySeason[0];
  const role = cur.role;
  const head = h("section", { class: "card", style: "margin-top:16px" }, [
    h("h2", { style: "margin:0" }, P.name),
    metaRow([`${cur.team} · ${cur.season}`, P.age !== null ? `age ${P.age}` : null,
      role ? `roles-v1 role ${role.role}: ${P.role_names[role.role]} (membership ${fmt(role.membership, 2)}; listed ${role.listed_position}; depth ${sgn(role.depth, 2)})` : "no roles-v1 unit this season",
      role && role.role_position_flag ? h("span", { class: "badge flag" }, "role differs from listed position") : null,
      P.has_scouting ? h("a", { href: `#/scouting/${pid}` }, "At another club →") : null])]);
  el.append(head);
  // value per 90 by season and family
  const vrows = seasons.map((x, i) => ({ label: `${x.season} ${x.team} (${Math.round(x.minutes)} min)`, value: x.value_p90, ci: [x.value_lo, x.value_hi], color: CAT[0] }));
  const fams = Object.entries(cur.families_p90).filter(([k]) => !["keeper"].includes(k)).map(([k, v]) => ({ label: k.replace("_", " "), value: v, color: v >= 0 ? CAT[0] : "var(--under)" }));
  el.append(h("div", { class: "grid2", style: "margin-top:16px" }, [
    h("section", { class: "card" }, figure("Value per 90 by season", "rating value per 90 (pv-v1.1), 90% interval from 50 refits",
      "Possession value added per 90 minutes; the bar is the model's uncertainty, not match-to-match variation.", intervals(vrows, { left: 250 }))),
    h("section", { class: "card" }, figure(`Where the value comes from (${cur.season})`, "rating value per 90 by action family",
      "Positive = actions that raised his team's scoring chances net of conceding chances.", intervals(fams, { left: 120, zero: true })))]));
  // risk profile
  const rk = cur.risk;
  if (rk) {
    const rows = RISK_ROWS.filter(([k]) => rk[`${k}_pct`] !== undefined && rk[`${k}_pct`] !== null)
      .map(([k, lab, kind]) => ({ label: lab, pct: k === "losses_p90" ? 100 - rk[`${k}_pct`] : rk[`${k}_pct`], value: rk[k], color: COL[kind] }));
    const peers = rk.n_peers ? `${rk.n_peers} peers` : "peers";
    el.append(h("div", { class: "grid2", style: "margin-top:16px" }, [
      h("section", { class: "card" }, [figure(`Risk profile (${cur.season})`, `percentile among same-role players (${peers}; ${rk.label})`,
        "Green = higher is good, red = higher is risky, grey = neutral. Gains vs losses show volume of positive and negative action value.",
        pctBars(rows), legend([["var(--good)", "higher is good"], ["var(--bad)", "higher is risky"], ["var(--neutral)", "neutral"]])),
        h("p", { class: "small muted" }, `Gains ${fmt(rk.gains_p90, 3)} vs losses ${fmt(rk.losses_p90, 3)} per 90 · net ${sgn(rk.net_p90, 3)} · on/off xG difference ${sgn(rk.onoff_xgd_p90, 2)} per 90${rk.off_minutes_lt_270 ? " (off sample under 270 min)" : ""}`)]),
      h("section", { class: "card" }, turnoverMap(P.turnovers.filter((t) => t.season === cur.season), cur.season))]));
  }
  // extra numbers
  el.append(h("div", { class: "grid", style: "margin-top:16px" }, [
    h("div", { class: "card" }, [h("div", { class: "muted small" }, `PCOE per 100 passes (${cur.season})`), h("div", { class: "kpi" }, cur.pcoe ? sgn(cur.pcoe.pcoe_per100, 2) : "–"),
      h("div", { class: "small muted" }, cur.pcoe ? `passes completed over expected (xPass v1); ${Math.round(cur.pcoe.passes)} passes` : "xPass v1 player tables cover 2024-25 and 2025-26 only")]),
    h("div", { class: "card" }, [h("div", { class: "muted small" }, `npxG + xA per 90 (${cur.season})`), h("div", { class: "kpi" }, cur.xg ? fmt(cur.xg.npxg_xa_p90, 2) : "–"),
      h("div", { class: "small muted" }, cur.xg ? `${fmt(cur.xg.npxg, 1)} npxG, ${fmt(cur.xg.xa, 1)} xA, ${cur.xg.np_goals} non-penalty goals` : "")])]));
  el.append(h("section", { class: "card", style: "margin-top:16px" }, shotMap(P.shots)));
}

function turnoverMap(tu, season) {
  const svg = pitchSvg(), g = s("g");
  const col = { "failed pass": CAT[0], "failed take-on": CAT[1], dispossessed: CAT[7], miscontrol: CAT[3] };
  for (const t of tu) g.append(s("circle", { cx: t.x, cy: py(t.y), r: 0.9, fill: col[t.kind] || "var(--faint)", opacity: 0.65 }, s("title", {}, `${t.kind}; value lost ${fmt(t.value_lost, 3)}`)));
  svg.append(g);
  return figure(`Where he loses the ball (${season})`, `${tu.length} turnovers; pitch in metres, attacking left to right`,
    "Each dot is a turnover; dots in his own half (left) are the costly ones.", svg, legend(Object.entries(col).map(([k, c]) => [c, k])));
}

function shotMap(shots) {
  const svg = pitchSvg(), g = s("g");
  for (const x of shots.filter((x) => !x.is_penalty)) {
    g.append(s("circle", { cx: x.x, cy: py(x.y), r: 0.6 + 3.2 * Math.sqrt(x.xg || 0), fill: x.goal ? "var(--c3)" : "none", stroke: x.goal ? "var(--c3)" : "var(--c1)",
      "stroke-width": 0.35, opacity: 0.85 }, s("title", {}, `${x.season}, ${x.minute}': xG ${fmt(x.xg, 2)}${x.goal ? " — goal" : ""} (${x.body_part})`)));
  }
  svg.append(g);
  const np = shots.filter((x) => !x.is_penalty), xg = np.reduce((a, x) => a + (x.xg || 0), 0), goals = np.filter((x) => x.goal).length;
  return figure("Shot map (all seasons, non-penalty)", `circle area = xG (xg-v1.2); ${np.length} shots, ${fmt(xg, 1)} xG, ${goals} goals`,
    "Bigger circles are better chances; filled circles are goals. Attacking left to right.", svg, legend([["var(--c3)", "goal"], ["var(--c1)", "no goal"]]));
}
