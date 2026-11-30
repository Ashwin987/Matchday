import { get, badge } from "../api.js";
import { h, figure, bars, intervals, pctBars, legend, CAT, fmt } from "../svg.js";

const GOOD = new Set(["value_per100_actions", "gains_p90"]), BAD = new Set(["turnovers_p90", "losses_p90", "counters_conceded_p90"]);
export const riskColor = (m) => (GOOD.has(m) ? "var(--good)" : BAD.has(m) ? "var(--bad)" : "var(--neutral)");

function chartFor(c) {
  const ch = c.chart;
  if (ch.type === "bars") {
    const names = { filter: "style filter", season_mean: "season mean", last5_mean: "last-5 mean", league_mean: "league mean",
      opponent_share_of_a_plus_b: "opponent share" };
    const series = ch.series.map((k, i) => ({ key: k, label: names[k] || k, color: CAT[i] }));
    return figure(c.title, ch.unit, c.id === "style" ? "The filter (first bar) has the lowest error on every axis." :
      "Bars near 0.5 or above mean the opponent drives at least half of what the team shows on that axis.",
      bars(ch.rows, series, { d: 3 }), series.length > 1 ? legend(series.map((sr) => [sr.color, sr.label])) : null);
  }
  if (ch.type === "pairs") {
    const series = [{ key: "without", label: "without context", color: CAT[0] }, { key: "with", label: "with team context", color: CAT[1] }];
    const lo = Math.min(...ch.rows.flatMap((r) => [r.with, r.without]));
    return figure(c.title, ch.unit, "The two bars are indistinguishable: context did not improve the action models.",
      bars(ch.rows, series, { d: 4, max: lo * 1.25 }), legend(series.map((sr) => [sr.color, sr.label])));
  }
  if (ch.type === "placebo") {
    const rows = ch.rows.map((r) => ({ label: r.label, value: r.estimate, ci: [r.placebo_p2_5, r.placebo_p97_5], color: r.evidence ? "var(--good)" : "var(--faint)" }));
    return figure("Manager changes: estimate vs placebo", ch.unit, "Dots are the real estimates; bars are the 95% range of placebo estimates. Inside the bar = no evidence.",
      intervals(rows, { left: 170 }));
  }
  if (ch.type === "intervals" || ch.type === "intervals_abs") {
    return figure(c.title, ch.unit, ch.type === "intervals" ? "Intervals that cross the vertical line at 0 are not distinguishable from no effect." :
      "Overlapping intervals: the lowest error (M0) is not reliably lower than the best baseline.",
      intervals(ch.rows.map((r, i) => ({ ...r, color: CAT[i % 3] })), { zero: ch.type === "intervals", left: 300 }));
  }
  if (ch.type === "risk_pair") {
    const wrap = h("div", { class: "grid2" });
    for (const p of ch.players) {
      wrap.append(figure(p.name, ch.unit, "Green = higher is good, red = higher is risky, grey = neutral.",
        pctBars(p.risk.map((r) => ({ label: r.label.split(":")[0].replace(" (exploratory)", ""), pct: r.percentile, value: r.value, color: riskColor(r.metric) })), { left: 230 }),
        h("a", { href: `#/scouting/${p.player_id}` }, "Open the scouting card")));
    }
    return wrap;
  }
  return null;
}

export async function render(el) {
  const F = await get("/findings");
  el.append(h("p", { class: "muted small" }, F.question));
  el.append(h("h1", {}, "What we found"));
  el.append(h("p", { class: "lede" }, F.answer));
  el.append(h("p", { class: "small muted" }, `Data: ${F.data_limit}. Verdicts are shown exactly as recorded: SUCCESS / FAILURE / NOT TESTABLE / EXPLORATORY / DESCRIPTIVE.`));
  const grid = h("div", { class: "grid2" });
  for (const c of F.cards) {
    const card = h("section", { class: "card", "aria-labelledby": `f-${c.id}` }, [
      h("div", { class: "row" }, [h("h2", { id: `f-${c.id}`, style: "margin:0;font-size:17px" }, c.title), badge(c.verdict, h), c.verdict_extra ? badge(c.verdict_extra, h) : null]),
      h("p", {}, c.text)]);
    if (c.verdicts) card.append(h("ul", { class: "list small" }, c.verdicts.map((v) => h("li", { style: "padding:3px 0" }, [badge(v.verdict, h), " ", h("strong", {}, v.name), h("div", { class: "muted" }, v.note)]))));
    const ch = chartFor(c); if (ch) card.append(ch);
    grid.append(card);
  }
  el.append(grid);
  const pend = h("section", { class: "card", style: "margin-top:18px", "aria-labelledby": "pend" }, [
    h("div", { class: "row" }, [h("h2", { id: "pend", style: "margin:0" }, "Pending on fresh data"), badge("PENDING", h)]),
    h("p", { class: "muted small" }, `Pre-registered tests that run once, only on matches from 2026-27 round 11 onwards. Confirmatory tests scored so far: ${F.confirmatory_scored.length ? F.confirmatory_scored.join(", ") : "none"}.`),
    h("div", { class: "tw" }, h("table", {}, [h("thead", {}, h("tr", {}, ["Test", "Registered in", "Gate", "sha256"].map((t) => h("th", {}, t)))),
      h("tbody", {}, F.pending.map((p) => h("tr", {}, [h("td", {}, p.test), h("td", {}, p.registered_in), h("td", { class: "small" }, p.gate), h("td", { class: "hash" }, p.hash)])))]))]);
  el.append(pend);
}
