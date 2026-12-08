import { h } from "./svg.js";

// One formatter for every view (app v3.1). Values read as words: "Best guess X, likely between A and B" (lo90/hi90 = the 90% likely range),
// minutes with thousands separators, points to 1 decimal, percentages without decimals, money with currency and date.
// Raw field names (lo90, hi90, k_note, *_id, None) are never rendered: keys go through label(); unknown keys are turned into words.

const isNum = (v) => typeof v === "number" && Number.isFinite(v);
export const ok = (v) => v !== null && v !== undefined && !(typeof v === "number" && !Number.isFinite(v)) && v !== "None" && v !== "nan";

export function points(v) { return isNum(v) ? (Math.round(v * 10) / 10 === 0 ? "0.0" : (Math.round(v * 10) / 10).toFixed(1)) : "–"; }
export function signedPoints(v) { return isNum(v) ? `${v > 0 ? "+" : v < 0 ? "−" : ""}${points(Math.abs(v))}` : "–"; }
export function minutes(v) { return isNum(v) ? Math.round(v).toLocaleString("en-GB") : "–"; }
export function pct(v) { return isNum(v) ? `${Math.round(v)}%` : "–"; }
export function num(v, d = 2) { return isNum(v) ? (Math.abs(v) >= 1000 ? Math.round(v).toLocaleString("en-GB") : v.toFixed(d)) : "–"; }
export function money(v, currency = "£", date = null) {
  if (!isNum(v)) return "–";
  const s = Math.abs(v) >= 1e6 ? `${currency}${(v / 1e6).toFixed(v >= 1e8 ? 0 : 1)}m` : Math.abs(v) >= 1e3 ? `${currency}${Math.round(v / 1e3)}k` : `${currency}${Math.round(v)}`;
  return date ? `${s} (as of ${date})` : s;
}
// Scout: "likely between A and B"; with a point: "best guess X, likely between A and B"
export function likely(lo, hi, f = points) { return ok(lo) && ok(hi) ? `likely between ${f(lo)} and ${f(hi)}` : ""; }
export function bestGuess(x, lo, hi, f = points) {
  const r = likely(lo, hi, f);
  return ok(x) ? (r ? `Best guess ${f(x)}, ${r}` : `Best guess ${f(x)}`) : r;
}
// Analyst: "8.9 (90% interval 6.3-12.4)"
export function interval(x, lo, hi, f = points) {
  return `${ok(x) ? f(x) : "–"}${ok(lo) && ok(hi) ? ` (90% interval ${f(lo)}–${f(hi)})` : ""}`;
}

const LABELS = {
  par: "Points above replacement", PAR: "Points above replacement", PAA: "Points above average", points: "Points", minutes: "Minutes",
  vs_replacement: "Versus replacement", vs_average: "Versus average", vs_next: "Versus next in the squad", dependency: "Share of the squad's positive value",
  forecast_p90: "Forecast value per 90", replacement_v2_p90: "Replacement level per 90", k_x_b: "Points per unit of value (k × b)", par38: "Points a season",
  basis: "Basis", group: "Position group", minutes_2025_26: "Minutes in 2025-26", why_same_everywhere: "Why it is the same at every club", model: "Model",
  mismatch: "Job change (distance)", mismatch_word: "Job change", template_source: "Role template from", template_players: "Players in the template",
  top_user: "Main ball-user now", top_user_usage: "His share of the ball", displacement: "Change in ball share", relation: "Relation", is_current: "Current club",
  role: "Role", note: "Note", label: "Measure", value: "Value", percentile: "Percentile", n_peers: "Players compared", flag_from_pct: "Flag from percentile",
  flagged: "Flagged", exploratory: "Exploratory", metric: "Measure", style: "Style", mvp: "Most valuable player", need: "Biggest need", archetype: "Style type",
  gains_p90: "Value gained per 90", losses_p90: "Value lost per 90", ratio: "Gained per 1 lost", word: "Word", turnovers_p90: "Turnovers per 90 (count)",
  ovr: "Overall", s1: "Best area", s1_rating: "Best area rating", s2: "Second area", s2_rating: "Second area rating", top_risk_flag: "Top risk",
  top_risk_pct: "Top risk percentile", risk_clause: "Watch clause", blocks: "Position measures", rules: "Rules", turnover_cost_pct: "Turnover cost percentile",
  turnover_cost_metrics: "Turnover cost measures", gains_p90_pct: "Value gained percentile", turnovers_p90_pct: "Turnovers percentile",
  score_par38: "Hidden gem score (points a season)", age: "Age", rule: "Rule", flag_pct: "Flag percentile", flag: "Flag", retro: "Last season's check",
  banner_verdict: "Verdict", designs: "Designs", counts: "Counts", shrinkage: "Shrinkage", top3: "Top three", departure: "If he left",
  par_positive_sum: "Squad's positive value (points)", mvp_par: "Most valuable player's points", rest_defence_score: "Rest defence score",
  rest_defence_rank: "Rest defence rank", slots: "Places in the line-up", available_minutes: "Minutes available", label_word: "Label",
  model_share: "Model share of the group's minutes", upgrade_goals: "Goals added", club_points: "Points added", ppg: "Points per goal",
};
export function label(k) {
  if (LABELS[k]) return LABELS[k];
  const s = String(k).replace(/_(lo|hi)(90|95)?$/i, "").replace(/_p90$/, " per 90").replace(/_per100$/, " per 100").replace(/_pct$/, " percentile")
    .replace(/_id$/, "").replace(/_/g, " ").replace(/\bpar\b/gi, "points above replacement").replace(/\bpaa\b/gi, "points above average").trim();
  return s.charAt(0).toUpperCase() + s.slice(1);
}
function value(v) {
  if (!ok(v)) return null;
  if (typeof v === "boolean") return v ? "yes" : "no";
  if (isNum(v)) return Math.abs(v) >= 100 ? minutes(v) : Number.isInteger(v) ? String(v) : num(v, Math.abs(v) < 1 ? 3 : 2);
  if (Array.isArray(v)) {
    const xs = v.filter(ok);
    if (xs.length === 3 && xs.every(isNum)) return interval(xs[0], xs[1], xs[2], (x) => num(x, Math.abs(x) < 1 ? 3 : 1));
    return xs.map((x) => value(x)).filter(Boolean).join(", ");
  }
  if (typeof v === "object") {
    const parts = pairs(v).map(([k, x]) => `${label(k)} ${x}`);
    return parts.join("; ");
  }
  return String(v).replace(/\bNone\b/g, "–");
}
// merge X / X_lo / X_hi (also lo90 / hi90) into one readable value; drop ids and empty values
function pairs(o) {
  const out = [];
  const keys = Object.keys(o);
  const used = new Set();
  for (const k of keys) {
    if (used.has(k) || /(^|_)id$/.test(k) || /^(lo|hi)(90|95)?$/.test(k) || /_(lo|hi)(90|95)?$/.test(k)) continue;
    const lo = [`${k}_lo90`, `${k}_lo`, `${k}_lo95`].find((x) => x in o), hi = [`${k}_hi90`, `${k}_hi`, `${k}_hi95`].find((x) => x in o);
    let v = o[k];
    if (lo && hi && isNum(v)) { used.add(lo); used.add(hi); v = interval(v, o[lo], o[hi], (x) => num(x, Math.abs(x) < 1 ? 3 : 1)); out.push([k, v]); continue; }
    const s = value(v);
    if (s !== null && s !== "") out.push([k, s]);
  }
  if ("lo90" in o && "hi90" in o) out.push(["range", `90% interval ${num(o.lo90, 1)}–${num(o.hi90, 1)}`]);
  return out;
}
// readable key/value list (replaces raw dumps): labels in words, intervals merged, ids and empty values dropped
export function kvList(o) {
  return h("dl", { class: "nums" }, pairs(o || {}).flatMap(([k, v]) => [h("dt", {}, label(k)), h("dd", {}, v)]));
}
// (i) tooltip for a method note (keyboard focusable)
export function infoTip(text, name = "Method note") {
  return ok(text) && text ? h("button", { type: "button", class: "info", "aria-label": `${name}: ${text}` }, ["i", h("span", { class: "tip", role: "tooltip" }, text)]) : "";
}
