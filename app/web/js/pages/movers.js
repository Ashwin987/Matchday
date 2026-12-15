import { get, badge } from "../api.js";
import { h, s, figure, intervals, histogram, legend, scale, ticks, CAT, fmt, sgn } from "../svg.js";
import { ci } from "../chart_interact.js";

function dumbbell(rows) {
  const tip = (r, what, v, extra = []) => ci({ t: r.player_name, s: `${r.old_team} to ${r.new_team}, ${r.window.replace("->", "to")}`, r: [[what, fmt(v)], ...extra],
    href: `/player/${r.player_id}`, n: `pre-move ${fmt(r.pre_move)}; forecast ${fmt(r.forecast)}; actual ${fmt(r.actual)}` });
  const W0 = 760, rh = 17, left = 210, H = rows.length * rh + 28;
  const vals = rows.flatMap((r) => [r.pre_move, r.forecast, r.actual]).filter((v) => v !== null);
  const lo = Math.min(...vals), hi = Math.max(...vals), x = scale(lo - 0.02, hi + 0.02, left, W0 - 16);
  const svg = s("svg", { viewBox: `0 0 ${W0} ${H}`, "data-chart": "movers-dumbbell" });
  for (const t of ticks(lo, hi, 6)) { svg.append(s("line", { x1: x(t), x2: x(t), y1: 0, y2: H - 22, class: "gridline" })); svg.append(s("text", { x: x(t), y: H - 6, "text-anchor": "middle" }, t.toFixed(2))); }
  rows.forEach((r, i) => {
    const y = i * rh + 10;
    svg.append(s("text", { x: left - 8, y: y + 4, "text-anchor": "end", class: "ink", style: "font-size:10.5px" }, `${r.player_name} (${r.old_team} → ${r.new_team})`));
    svg.append(s("line", { x1: x(Math.min(r.pre_move, r.actual)), x2: x(Math.max(r.pre_move, r.actual)), y1: y, y2: y, stroke: "var(--axis)", "stroke-width": 2, "pointer-events": "none" }));
    svg.append(s("circle", { cx: x(r.pre_move), cy: y, r: 3.6, fill: "var(--faint)", "data-series": "pre", "data-ci": tip(r, "Rating value per 90 before the move", r.pre_move) }));
    svg.append(s("rect", { x: x(r.forecast) - 3.2, y: y - 3.2, width: 6.4, height: 6.4, fill: "var(--c2)", "data-series": "forecast", "data-ci": tip(r, "M0 forecast per 90", r.forecast) }));
    svg.append(s("circle", { cx: x(r.actual), cy: y, r: 3.8, fill: "var(--c1)", "data-series": "actual", "data-ci": tip(r, "Actual per 90 after the move", r.actual, [["Minutes after the move", String(Math.round(r.post_minutes))]]) }));
  });
  return svg;
}

export async function render(el) {
  const D = await get("/movers");
  const P = D.primary;
  const win = {}; D.dumbbell.forEach((r) => { win[r.window] = (win[r.window] || 0) + 1; });
  const SC = `${D.dumbbell.length} movers: ` + Object.entries(win).map(([w, n]) => `${n} ${w.replace("->", "to")}${w.endsWith("2026-27") ? " (rounds 1-10)" : ""}`).join(", ");
  const o = (id, sc = SC) => ({ id, scope: sc });
  el.append(h("h1", {}, "Movers"), h("p", { class: "muted" }, D.label));
  el.append(h("section", { class: "card" }, [h("div", { class: "row" }, [h("h2", { style: "margin:0" }, "Mover test"), badge(P.verdict, h)]),
    h("p", {}, `For ${P.n} players who changed club, the no-system model's forecast (M0) had the lowest error, but its gain over the best simple baseline (${P.best_baseline}) was ${sgn(P.diff_vs_best, 4)} with a 95% interval of [${sgn(P.diff_ci95[0], 4)}, ${sgn(P.diff_ci95[1], 4)}], which includes 0.`),
    figure("Forecast error by method", "RMSE of rating value per 90 after the move, 95% bootstrap interval",
      "B1 = his own pre-move rate; B2 = the new team's role average; B3 = a regression of both; M0 = the shrunk no-system model.",
      intervals(Object.entries(P.rmse).map(([k, v], i) => ({ label: k, value: v, ci: P.rmse_ci95[k], color: k.startsWith("M0") ? CAT[1] : CAT[0] })), { zero: false, left: 120, d: 4, sub: SC, what: "RMSE" }), null, o("movers-rmse"))]));
  el.append(h("section", { class: "card", style: "margin-top:16px" }, figure("Before, forecast and after for each mover", "rating value per 90",
    "Grey = before the move, orange square = M0 forecast, blue = what happened. Forecasts sit between the two because they shrink toward the role.",
    dumbbell(D.dumbbell), legend([["var(--faint)", "pre-move", "pre"], ["var(--c2)", "M0 forecast", "forecast"], ["var(--c1)", "actual after the move", "actual"]]), o("movers-dumbbell"))));
  // v3 + robustness
  const ha = D.v3.h_a, hb = D.v3.h_b, ra = D.robust.h_a, rb = D.robust.h_b;
  const g = ["full", "zones", "action_mix", "pass_profile"];
  el.append(h("div", { class: "grid2", style: "margin-top:16px" }, [
    h("section", { class: "card" }, [h("div", { class: "row" }, [h("h2", { style: "margin:0" }, "Does the profile follow the new team? (v3 H-A)"), badge(ha.verdict, h), badge("EXPLORATORY", h)]),
      figure("Profile prediction: new-team blend vs alternatives", "difference in mean distance to the actual post-move profile (below 0 = first is closer)",
        "Registered: the new-team blend beats 'no change'. Exploratory: the league-role blend does at least as well as the new team's.",
        intervals(g.flatMap((k) => [{ label: `${k.replace("_", " ")}: blend − unchanged`, value: ha[k].P3_minus_P1, ci: ha[k].P3_minus_P1_ci95, color: CAT[0] },
          { label: `${k.replace("_", " ")}: new-team − league blend`, value: ra.control[k].P3_minus_P3_league, ci: ra.control[k].P3_minus_P3_league_ci95, color: CAT[2] }]), { left: 270, sub: SC, what: "Difference in mean distance" }), null, o("movers-profile")),
      figure("Random-team placebo", "mean distance with a random other team's template (500 draws)", "The real new team (blue) beats random single teams, but the league blend (green) is closer still.",
        histogram(D.robust.h_a_placebo_draws, [{ x: ra.placebo["full|P3"].real_mean_d, label: "real new team", color: "var(--c1)" },
          { x: ra.control.full.mean_d_P3_league, label: "league blend", color: "var(--c3)", row: 1 }], { sub: "500 random-team draws", what: "draws" }), null, o("movers-placebo-a", `${SC}; 500 random-team draws`))]),
    h("section", { class: "card" }, [h("div", { class: "row" }, [h("h2", { style: "margin:0" }, "Does mismatch cost value? (v3 H-B)"), badge(hb.verdict, h), badge("EXPLORATORY", h)]),
      figure("Mismatch slope with and without controls", "slope on the value residual (rating value per 90 per unit)",
        "Once unusualness is controlled, the mismatch slope's interval includes 0; unusualness carries the effect.",
        intervals(Object.entries(rb.fits).flatMap(([name, f]) => Object.entries(f.coef).map(([c, v]) => ({ label: `${name.split(":")[0]}: ${c.replace("_", " ")}`, value: v.slope, ci: v.ci95, color: c.includes("mismatch") ? CAT[1] : c === "unusualness" ? CAT[0] : CAT[2] }))), { left: 260, sub: SC, what: "Slope" }), null, o("movers-slopes")),
      figure("Random-team placebo slopes", "slope using a random other team's template (500 draws)", `The real slope sits at the ${Math.round(rb["c: placebo"].percentile_of_real)}th percentile: random teams give similar slopes.`,
        histogram(D.robust.h_b_placebo_slopes, [{ x: rb["c: placebo"].real_slope, label: "real slope", color: "var(--c2)" }], { sub: "500 random-team draws", what: "draws" }), null, o("movers-placebo-b", `${SC}; 500 random-team draws`))])]));
}
