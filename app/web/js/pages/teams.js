import { get } from "../api.js";
import { h, s, figure, lines, legend, pitchSvg, L, W, CAT, fmt, sgn } from "../svg.js";

const LABEL = { block_height_mix_m: "Block height (m, mix-adjusted)", press_height_m: "Pressing height (m)", possession_share: "Possession share",
  field_tilt: "Field tilt", log_ppda: "log PPDA", directness: "Directness" };

export async function render(el, [tid], params) {
  const T = await get("/teams");
  const teams = T.teams.slice().sort((a, b) => a.team.localeCompare(b.team));
  const id = tid ? +tid : teams.find((t) => t.team === "Arsenal")?.team_id || teams[0].team_id;
  const sel = h("select", { "aria-label": "Team", onchange: (e) => (location.hash = `#/teams/${e.target.value}`) },
    teams.map((t) => h("option", { value: t.team_id, selected: t.team_id === id }, t.team)));
  const team0 = teams.find((t) => t.team_id === id);
  const season = params.get("season") || team0.seasons[team0.seasons.length - 1];
  const ssel = h("select", { "aria-label": "Season", onchange: (e) => (location.hash = `#/teams/${id}?season=${e.target.value}`) },
    team0.seasons.map((x) => h("option", { value: x, selected: x === season }, x)));
  el.append(h("h1", {}, "Teams"), h("div", { class: "controls" }, [sel, ssel]));
  const D = await get(`/teams/${id}?season=${season}`);
  const arc = D.archetype;
  el.append(h("div", { class: "grid" }, [
    h("div", { class: "card" }, [h("div", { class: "muted small" }, "Archetype"), h("div", { class: "kpi" }, arc ? arc.name : "–"),
      h("div", { class: "small muted" }, arc ? `membership probability ${fmt(arc.prob, 2)} · ${D.season}` : "")]),
    h("div", { class: "card" }, [h("div", { class: "muted small" }, "Managers this season"),
      h("ul", { class: "list small" }, D.manager_spells.map((m) => h("li", { style: "padding:2px 0" }, `${m.manager}: ${m.start} to ${m.end} (${m.matches} matches)`)))])]));
  // x-axis by match date (days since the first match); manager changes as dashed lines labelled with the new manager's name
  const metric = params.get("metric") || "axis1";
  const opts = D.metrics.map((m) => h("option", { value: m, selected: m === metric }, D.axis_names[m] || LABEL[m] || m));
  const msel = h("select", { "aria-label": "Style metric", onchange: (e) => (location.hash = `#/teams/${id}?season=${season}&metric=${e.target.value}`) }, opts);
  const ser = D.series[metric] || [];
  const day0 = ser.length ? Date.parse(ser[0].date) : 0, dx = (d) => (Date.parse(d) - day0) / 864e5;
  const dfmt = (v) => new Date(day0 + v * 864e5).toISOString().slice(5, 10);
  const adj = ser.map((p) => ({ x: dx(p.date), y: p.a_mean, lo: p.a_mean - 1.645 * p.a_sd, hi: p.a_mean + 1.645 * p.a_sd, label: `${p.date} v ${p.opponent}: rating ${fmt(p.a_mean, 2)}` }));
  const raw = ser.map((p) => ({ x: dx(p.date), y: p.observed, label: `${p.date} v ${p.opponent}: raw ${fmt(p.observed, 2)}` }));
  const name = D.axis_names[metric] || LABEL[metric] || metric;
  const mk = D.manager_spells.slice(1).map((m) => ({ x: dx(m.start), label: m.manager }));
  const span = ser.length ? dx(ser[ser.length - 1].date) : 1;
  const xt = [0, 0.25, 0.5, 0.75, 1].map((f) => Math.round(f * span));
  el.append(h("section", { class: "card", style: "margin-top:16px" }, [h("div", { class: "controls" }, [h("label", {}, "Metric "), msel]),
    figure(`${name}: rating over the season`, `${metric.startsWith("axis") ? "standardised axis score" : name} by match date (MM-DD); band = 90% interval`,
      "The line is the opponent-adjusted rating; grey dots are the raw in-match values before adjusting for the opponent; purple dashed lines mark manager changes.",
      lines([{ name: "rating", color: CAT[0], pts: adj }, { name: "raw", color: "var(--faint)", pts: raw, width: 0, dots: true }],
        { marks: mk, xfmt: dfmt, markColor: "var(--c7)", xticks: xt }),
      legend([[CAT[0], "opponent-adjusted rating (90% band)"], ["var(--faint)", "raw in-match value"], ["var(--c7)", "manager change (new manager named)"]]))]));
  // block-height pitch view
  const bh = D.block_height, svg = pitchSvg();
  const yb = s("g");
  const lineAt = (v, c, dash) => yb.append(s("line", { x1: v, x2: v, y1: 0, y2: W, stroke: c, "stroke-width": 0.7, "stroke-dasharray": dash ? "1.5 1.5" : null }));
  const toX = (v) => Math.max(0, Math.min(L, v));
  if (bh.team !== null) {
    yb.append(s("rect", { x: 0, y: 0, width: toX(bh.team), height: W, fill: "var(--c1)", opacity: 0.12 }));
    lineAt(toX(bh.league_min), "var(--muted)", true); lineAt(toX(bh.league_max), "var(--muted)", true); lineAt(toX(bh.team), "var(--c1)", false);
  }
  svg.append(yb);
  el.append(h("section", { class: "card", style: "margin-top:16px" }, [figure("Block height on the pitch", `${bh.unit}; team defends the left goal`,
    `Shaded area = how far from its own goal the team's defensive block sits on average (raw). Opponent-adjusted, the team sits ${sgn(bh.team_adjusted_vs_league, 1)} m relative to the league.`, svg,
      legend([["var(--c1)", `${D.team}: ${fmt(bh.team, 1)} m`], ["var(--muted)", `league lowest ${fmt(bh.league_min, 1)} m and highest ${fmt(bh.league_max, 1)} m (dashed)`]]))]));
}
