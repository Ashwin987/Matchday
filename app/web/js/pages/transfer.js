import { get } from "../api.js";
import { h, sgn, pct } from "../svg.js";

// Transfer Room: diamonds as game-style cards (initials badges, no photos). Rules: config/par_diamonds.json step6.
const initials = (n) => { const p = n.replace(/-/g, " ").split(/\s+/).filter((w) => /\p{L}/u.test(w[0] || "")); return ((p.length > 1 ? p[0][0] + p[p.length - 1][0] : n.slice(0, 2))).toUpperCase(); };

function card(r) {
  const range = r.score_lo90 == null ? "" : ` [${sgn(r.score_lo90, 1)}, ${sgn(r.score_hi90, 1)}]`;
  return h("article", { class: "card dcard", "aria-label": `${r.player_name}, ${r.team}` }, [
    h("div", { class: "row", style: "justify-content:space-between" }, [h("strong", { style: "font-size:22px" }, r.ovr == null ? "–" : Math.round(r.ovr)),
      h("span", { class: "badge" }, `${r.group} · #${r.rank_overall}`)]),
    h("div", { class: "initials", "aria-hidden": "true" }, initials(r.player_name)),
    h("h3", { style: "margin:4px 0;text-align:center" }, r.player_name),
    h("p", { class: "small muted", style: "text-align:center" }, `${r.team} · age ${r.age} · ${Math.round(r.minutes)} min`),
    h("p", { class: "small" }, `Forecast PAR per 38: ${sgn(r.score_par38, 1)}${range}`),
    h("p", { class: "small" }, `Plays like: ${r.plays_like || "–"}`),
    h("p", { class: "small" }, `Risk: unusual ${pct(r.unusualness_pct)}th · turnovers ${pct(r.turnovers_pct)}th percentile`),
    h("p", { class: "small muted" }, (r.reliability_flags || []).length ? `⚑ ${r.reliability_flags.join("; ")}` : "no reliability flags"),
    ...(r.played_900_next != null ? [h("p", { class: "small" }, r.played_900_next ? `Next season: ${r.top20_next ? "top 20% of his position" : "not top 20%"}` : "Next season: under 900 minutes")] : []),
    h("label", { class: "small muted" }, ["Estimated value (FootballTransfers) ", h("input", { type: "text", placeholder: "enter manually", "aria-label": `Estimated value (FootballTransfers) for ${r.player_name}` })])]);
}

export async function render(el, rest, params) {
  const season = params.get("season") || "2025-26";
  const D = await get(`/transfer-room?season=${encodeURIComponent(season)}`);
  const rc = D.retro_check;
  el.append(h("h1", {}, "Transfer Room: diamonds"),
    h("p", { class: "muted" }, `${D.rule} Score: ${D.score}. ${D.k_note}.`),
    h("label", {}, ["List ", h("select", { "aria-label": "List", onchange: (e) => { location.hash = `#/transfer?season=${encodeURIComponent(e.target.value)}`; } },
      D.seasons.map((x) => h("option", { value: x, selected: x === season }, x)))]),
    h("section", { class: "card", style: "margin:12px 0" }, [h("h2", { style: "margin:0" }, "Retro check (pre-set): did the 2024-25 list work?"),
      h("p", {}, `Of the 2024-25 diamonds with 900+ minutes in 2025-26, ${rc.diamonds.top20} of ${rc.diamonds.n_900_next} (${Math.round(100 * rc.diamonds.share)}%, 95% ${Math.round(100 * rc.diamonds.ci95[0])}-${Math.round(100 * rc.diamonds.ci95[1])}%) were in their position's top 20%, against ${rc.non_diamonds.top20} of ${rc.non_diamonds.n_900_next} other eligible players. Difference ${sgn(rc.difference.value, 2)}, 95% [${sgn(rc.difference.ci95_newcombe[0], 2)}, ${sgn(rc.difference.ci95_newcombe[1], 2)}]: an early sign, not proven.`)]));
  el.append(h("div", { class: "dgrid" }, D.rows.map(card)));
}
