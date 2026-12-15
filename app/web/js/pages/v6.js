import { get } from "../api.js";
import { h, s, pitchSvg, py } from "../svg.js";
import { ci } from "../chart_interact.js";
import { analyst, sg } from "../ui.js";
const nn = (...xs) => xs.flat().filter((x) => x !== null && x !== undefined && x !== false && x !== "");

// App v6: finishing, clutch and pressure, set pieces, low-block profiles and tactic fit. Every number comes from /api/v6/* (app/v6.py),
// built from saved files by app/build_data_v6.py. Finishing labels and the pressure list appear only when the
// pre-registered rules passed (config/v6_prereg.json); tactic fit and profiles are descriptive.

const cache = new Map();
export async function v6player(pid, season) {
  const k = `${pid}|${season || ""}`;
  if (!cache.has(k)) cache.set(k, get(`/v6/player/${pid}?season=${encodeURIComponent(season || "")}`));
  return cache.get(k);
}
const fx = (v, d) => (v === null || v === undefined ? "–" : Number(v).toFixed(d).replace(/^-(0\.0*)$/, "$1"));
const sgd = (v, d) => (v === null || v === undefined ? "–" : sg(v, d));
const rng = (lo, hi, d) => (lo === null || lo === undefined ? "" : `90% range ${sgd(lo, d)} to ${sgd(hi, d)}`);
const noisy = (st) => (st === "used" ? null : h("span", { class: "badge-noisy" }, "noisy"));

// ---------------------------------------------------------------------------------------------- Overview: Finishing
export function finishingPanel(V) {
  const F = V.finishing;
  if (!F) return null;
  const row = (label, it, d, unit, extra) => h("tr", {}, [h("th", { scope: "row", style: "text-align:left" }, [label, " ", noisy(it.status)]),
    h("td", { class: "num", "data-ci": ci({ t: label, s: "2024-25 and 2025-26 pooled", r: [["Shrunk estimate", unit === "abs" ? fx(it.value, d) : sgd(it.value, d)], ["Status", it.status === "used" ? "real, repeatable skill" : "noisy"]],
      rng: it.lo !== null && it.lo !== undefined ? `${sgd(it.lo, d)} to ${sgd(it.hi, d)}` : null }) }, `${unit === "abs" ? fx(it.value, d) : sgd(it.value, d)}`), h("td", { class: "small muted" }, nn(rng(it.lo, it.hi, d), extra ? ` · ${extra}` : ""))]);
  return h("section", { class: "panel", style: "margin-top:16px", "aria-labelledby": "fin-h", "data-v6": "finishing" }, nn(
    h("div", { class: "row" }, nn(h("h2", { id: "fin-h", style: "margin:0" }, "Finishing"), ...F.labels.map((l) => h("span", { class: "tag ok", "data-label": "finishing" }, l)))),
    h("p", { class: "small" }, `2024-25 and 2025-26 together: ${F.shots} non-penalty shots, ${F.goals} goals (${fx(F.conversion_pct, 1)}% converted), ${fx(F.npxg, 1)} npxG, goals minus npxG ${sgd(F.goals_minus_npxg, 1)}. Conversion and goals minus npxG are context only.`),
    F.current ? h("p", { class: "tiny muted" }, `2026-27 (rounds 1-10): ${F.current.shots} shots, ${F.current.goals} goals, ${fx(F.current.npxg, 1)} npxG.`) : null,
    F.few_shots ? h("p", { class: "tiny muted" }, "Under 30 shots: every range below is wide.") : null,
    h("div", { class: "tw" }, h("table", { class: "small", style: "width:100%", "data-chart": "finishing" }, h("tbody", {}, [
      row("Shot selection: npxG per shot", F.shot_selection, 3, "abs"),
      row("Finishing: goals above expected per 100 shots", F.finishing, 1, "sg"),
      row("Shot execution: post-shot xG above xG per 100 shots on target", F.execution, 3, "sg", F.execution.note),
      row("On-target skill: shots on target above expected per 100 shots", F.on_target, 1, "sg", `on target ${fx(F.sot_pct, 1)}% (${sgd(F.sot_pct_vs_exp, 1)} vs expected)`)]))),
    h("p", { class: "tiny muted" }, "Shrunk estimates from multilevel models fitted on both seasons' shots. \"Noisy\" means the pre-registered test did not show a real, repeatable skill: do not judge him on it."),
    h("p", { class: "tiny" }, h("a", { href: "/models#m-v6-finishing" }, "How finishing is tested →"))));
}

// ---------------------------------------------------------------------------------------------- Overview: Under pressure
export function pressurePanel(V) {
  if (!V.situations && !V.clutch) return null;
  const C = V.clutch;
  const box = h("section", { class: "panel", style: "margin-top:16px", "aria-labelledby": "pres-h", "data-v6": "pressure" }, [h("h2", { id: "pres-h", style: "margin-top:0" }, "Under pressure")]);
  if (C) box.append(...nn(h("p", { class: "small" }, [h("strong", {}, "Clutch value: "), h("span", { "data-chart": "clutch", "data-ci": ci({ t: "Clutch value", s: "2024-25 and 2025-26 pooled",
      r: [["npxG + xA per 90 in high-stakes moments vs his usual rate", sgd(C.value, 3)]], rng: C.lo == null ? null : `${sgd(C.lo, 3)} to ${sgd(C.hi, 3)}`, n: `${Math.round(C.minutes)} minutes` }) }, sgd(C.value, 3)),
      ` npxG + xA per 90 in high-stakes moments vs his usual rate (${rng(C.lo, C.hi, 3)}).`]),
    analyst() ? h("p", { class: "tiny muted" }, `Leverage-weighted ${fx(C.weighted_p90, 3)} vs unweighted ${fx(C.unweighted_p90, 3)} per 90 over ${Math.round(C.minutes).toLocaleString("en-GB")} minutes; raw difference ${sgd(C.raw, 3)}, shrunk toward the average. Split-half reliability ${fx(V.clutch_meta.reliability, 2)}.`) : null,
    h("p", { class: "tiny muted" }, V.clutch_meta.statement)));
  const P = V.pressure;
  if (!P.any_pass) box.append(h("p", { class: "callout small", "data-pressure": "none" }, [P.statement, " ", h("a", { href: "/models#m-v6-pressure" }, "The test →")]));
  else if (P.rows.length) box.append(h("p", { class: "small", "data-label": "pressure" }, [h("span", { class: "tag ok" }, "Performs under pressure"), ` on ${P.rows.map((r) => r.label + (r.volume ? " (mostly reflects how much he does overall)" : "")).join(", ")}.`]),
    ...P.rows.filter((r) => r.borderline).map((r) => h("p", { class: "tiny muted", "data-borderline": "1" }, `${r.label}: ${r.borderline}`)));
  for (const k of ["late", "six_pointer", "vs_top6"]) {
    const S = (V.situations || {})[k];
    if (!S) continue;
    box.append(h("details", { class: "drawer", "data-situation": k }, [h("summary", {}, `${S.label}: ${Math.round(S.minutes).toLocaleString("en-GB")} minutes`),
      S.shown ? h("div", { class: "tw" }, h("table", { class: "small", style: "width:100%", "data-chart": `pressure-${k}` }, [h("thead", {}, h("tr", {}, ["Per 90", "In this situation", "Elsewhere", "Shrunk difference"].map((x) => h("th", { style: "text-align:left" }, x)))),
        h("tbody", {}, S.rows.map((r) => h("tr", {}, [h("td", {}, r.label), h("td", { class: "num" }, fx(r.p90_in, 2)), h("td", { class: "num" }, fx(r.p90_out, 2)),
          h("td", r.diff === null ? {} : { "data-ci": ci({ t: `${r.label}: ${S.label}`, s: "2024-25 and 2025-26 pooled", r: [["In this situation", fx(r.p90_in, 2)], ["Elsewhere", fx(r.p90_out, 2)], ["Shrunk difference", sgd(r.diff, 2)]],
            rng: r.lo === null ? null : `${sgd(r.lo, 2)} to ${sgd(r.hi, 2)}` }) }, r.diff === null ? "–" : `${sgd(r.diff, 2)} (${rng(r.lo, r.hi, 2)})`)])))])) : h("p", { class: "small muted" }, "Fewer than 270 minutes in this situation: no value shown.")]));
  }
  box.append(h("p", { class: "tiny muted" }, "Descriptive: how his output changed in these moments. Situations use both seasons (2024-25 and 2025-26); the table positions are each season's final table."));
  return box;
}

// ---------------------------------------------------------------------------------------------- Overview: Low-block profile (DM/CM, AM)
export function lowblockPanel(V) {
  const L = V.lowblock;
  if (!L) return null;
  return h("section", { class: "panel", style: "margin-top:16px", "aria-labelledby": "lb-h", "data-v6": "lowblock" }, [
    h("h2", { id: "lb-h", style: "margin-top:0" }, "Low-block profile"),
    L.club ? h("p", { class: "small muted", "data-club": String(L.club.team_id) }, [`${V.season} · at ${L.club.team}`, L.club.also_note ? ` · ${L.club.also_note}` : ""]) : null,
    h("div", { class: "grid3", "data-chart": "lowblock-scores" }, L.scores.map((x) => h("div", {}, [h("div", { class: "display", style: "font-size:30px",
      "data-ci": ci({ t: x.label, s: `${V.season}${L.club ? ` · ${L.club.team}` : ""}`, r: [["Score (75 = average regular)", x.score === null ? "–" : String(x.score)]], note: x.line }) }, x.score === null ? "–" : String(x.score)),
      h("strong", {}, x.label), h("p", { class: "tiny muted", style: "margin:2px 0 0" }, x.line)]))),
    h("p", { class: "tiny muted" }, "75 = the average regular in his position. A style description for teams that defend deep and break, not a prediction of performance."),
    h("p", { class: "tiny" }, h("a", { href: "/models#m-v6-lowblock" }, "Which measures →"))]);
}

// ---------------------------------------------------------------------------------------------- Set pieces tab
const SECTION = { taking: "Taking", attacking: "Attacking", defending: "Defending" };
export async function setPiecesTab(el, P) {
  const V = await v6player(P.player_id, P.season);
  const S = V.setpieces;
  const cur = S.season, dev = S.development;
  if (!cur && !dev) { el.append(h("p", { class: "muted" }, "No set-piece data for him.")); return; }
  const base = cur || dev;
  const devMap = new Map(((dev || {}).measures || []).map((m) => [m.key, m]));
  const box = h("section", { class: "panel", "data-v6": "setpieces" }, [h("h2", { style: "margin-top:0" }, "Set pieces"),
    V.club ? h("p", { class: "small muted", "data-club": String(V.club.team_id) }, [`${P.season}: ${V.club.team}`, V.club.also_note ? ` · ${V.club.also_note} Set-piece figures cover all his clubs.` : ""]) : null,
    h("p", { class: "small" }, cur ? `${P.season}: ${Math.round(cur.minutes).toLocaleString("en-GB")} minutes, ${cur.deliveries} set pieces taken (${cur.corners} corners, ${cur.free_kicks} free kicks), ${cur.sp_shots} set-piece shots, ${cur.sp_goals} set-piece goals.` : "No minutes this season; two-season values below."),
  ]);
  for (const sec of base.sections) {
    const ms = base.measures.filter((m) => m.section === sec && S.relevant.includes(m.key));
    if (!ms.length) continue;
    box.append(h("h3", {}, SECTION[sec]), h("div", { class: "tw" }, h("table", { class: "small", style: "width:100%", "data-section": sec }, [
      h("thead", {}, h("tr", {}, ["Measure", cur ? P.season : "", "2024-25 and 2025-26", analyst() ? "Reliability" : ""].map((x) => h("th", { style: "text-align:left" }, x)))),
      h("tbody", {}, ms.map((m) => { const d = devMap.get(m.key);
        return h("tr", { "data-measure": m.key }, [h("th", { scope: "row", style: "text-align:left" }, [m.label, " ", noisy(m.status)]),
          h("td", { class: "num" }, cur ? fx(m.value, 3) + (m.lo !== null && m.lo !== undefined ? ` (${fx(m.lo, 3)} to ${fx(m.hi, 3)})` : "") : ""),
          h("td", { class: "num" }, d ? fx(d.value, 3) : "–"), h("td", { class: "tiny muted" }, analyst() ? fx(m.reliability, 2) : "")]); }))])));
  }
  box.append(h("p", { class: "tiny muted" }, "Set pieces: corners, free kicks and throw-ins into the box; penalties excluded. \"Noisy\" measures repeat poorly from one half of the matches to the other: do not judge him on them."),
    h("p", { class: "tiny" }, [h("a", { href: spBoardHref(V.group, P.season), "data-link": "all-setpieces" }, "See all set pieces →"), " · ", h("a", { href: "/models#m-v6-setpieces" }, "How set pieces are measured →")]));
  el.append(box);
}

// v6.2: the Set Pieces page board that matches a player's position (takers for wide and creative players, targets for strikers and centre-backs, defenders for keepers)
export function spBoardHref(group, season) {
  const board = group === "GK" ? "defenders" : (group === "ST" || group === "CB") ? "targets" : "takers";
  return `/set-pieces?tab=players&board=${board}${season ? `&season=${season}` : ""}`;
}

// ---------------------------------------------------------------------------------------------- At another club: Tactic fit
export async function tacticFitSection(el, pid, season) {
  const V = await v6player(pid, season);
  const box = h("section", { class: "panel", style: "margin-top:16px", "data-v6": "tactic-fit" }, [h("h2", { style: "margin-top:0" }, "Tactic fit")]);
  if (V.tactic_fit_hidden) { box.append(h("p", { class: "small muted", "data-gk-fit": "hidden" }, V.tactic_fit_hidden)); el.append(box); return; }
  if (!V.tactic_fit.length) { box.append(h("p", { class: "small", "data-label": "fit" }, V.fit_label), h("p", { class: "small muted" }, "No tactic fit for him this season (under 450 minutes, or too few template players for his position).")); el.append(box); return; }
  box.append(h("p", { class: "small", "data-label": "fit" }, `${V.fit_label} 100 = the same pattern, 50 = unrelated, 0 = the opposite style.`),
    V.club ? h("p", { class: "small muted", "data-club": String(V.club.team_id) }, [`${V.season} · as a ${V.club.team} player`, V.club.also_note ? ` · ${V.club.also_note}` : ""]) : null,
    h("div", { class: "grid3", "data-chart": "tactic-fit" }, V.tactic_fit.map((t) => h("div", { "data-tactic": t.tactic }, nn([h("h3", { style: "margin:0" }, t.tactic_label),
      t.note ? h("p", { class: "tiny muted", style: "margin:2px 0" }, t.note) : null,
      ...(t.too_few ? [h("p", { class: "small muted", "data-too-few": "1" }, `${t.message} (${t.slot_label}).`)] : [
        h("div", { class: "display", style: "font-size:30px", "data-ci": ci({ t: `${t.tactic_label}: ${t.slot_label}`, s: `${V.season}${V.club ? ` · ${V.club.team}` : ""}`,
          r: [["Style fit (0-100)", String(t.fit)]], rng: t.lo !== null ? `${t.lo} to ${t.hi}` : null, note: "Describes style, not quality.", n: `template of ${t.template_players} players` }) }, String(t.fit)),
        h("div", { class: "tiny muted" }, `as a ${t.slot_label}` + (t.lo !== null ? ` · 90% range ${t.lo} to ${t.hi}` : "")),
        t.helps.length ? h("p", { class: "tiny", style: "margin:6px 0 0" }, [h("strong", {}, "Like the role: "), t.helps.map((x) => x.label).join(", ")]) : null,
        t.hurts.length ? h("p", { class: "tiny", style: "margin:2px 0 0" }, [h("strong", {}, "Unlike the role: "), t.hurts.map((x) => `${x.label} (${x.direction} than typical)`).join(", ")]) : null,
        analyst() ? h("p", { class: "tiny muted" }, `Template: ${t.template_players} players`) : null])])))),
    h("p", { class: "tiny muted" }, `Earlier tests: ${V.earlier_result}.`),
    h("p", { class: "tiny" }, h("a", { href: "/models#m-v6-fit" }, "How tactic fit works →")));
  el.append(box);
}

// ---------------------------------------------------------------------------------------------- club / team pages
function spPitch(shots, T) {
  const svg = pitchSvg();
  svg.setAttribute("data-chart", "sp-shots");
  svg.setAttribute("aria-label", `${T.setpieces.team} set-piece shots, ${T.season}: ${shots.length} shots`);
  for (const x of shots.slice().sort((a, b) => b.xg - a.xg)) {                       // big chances underneath, so small ones stay reachable
    const cx = (x.x / 100) * 105, cy = py((x.y / 100) * 68);
    svg.append(s("circle", { cx, cy, r: Math.max(0.9, Math.sqrt(x.xg) * 3), fill: x.goal ? "var(--gold)" : "var(--panel, #111a33)", "fill-opacity": x.goal ? 1 : 0.35, stroke: "var(--blue)", "stroke-width": 0.3,
      "data-ci": ci({ t: x.player || "Unknown player", s: `${T.setpieces.team} vs ${x.opponent || "–"} · ${T.season}${x.minute != null ? ` · minute ${x.minute}` : ""}`,
        r: [["Situation", x.situation], ["xG", fx(x.xg, 2)], ["Outcome", x.goal ? "Goal" : "No goal"]], href: x.player_id ? `/player/${x.player_id}/setpieces?season=${T.season}` : null }) }));
  }
  return h("figure", { class: "fig", style: "margin:0", "data-fig": "club-sp-shots" }, [svg, h("figcaption", { class: "tiny muted" }, `${T.season}${T.season === "2026-27" ? " (rounds 1-10)" : ""} · ${shots.length} set-piece shots, all league matches. Circle size = xG; filled = goal; attacking to the right. Hover, tap or focus a shot for the player, minute and xG.`)]);
}

export async function teamV6(el, team_id, season, parts = ["finishing", "setpieces", "tactics"]) {
  let T;
  try { T = await get(`/v6/team/${team_id}?season=${encodeURIComponent(season || "")}`); } catch (e) { return; }
  const F = parts.includes("finishing") ? T.finishing : null;
  if (F) el.append(h("section", { class: "panel", style: "margin-top:16px", "data-v6": "team-finishing" }, [h("h2", { style: "margin-top:0" }, "Finishing and goalkeeping vs expected"),
    h("div", { class: "tw" }, h("table", { class: "small", style: "width:100%" }, h("tbody", {}, [
      h("tr", {}, [h("th", { scope: "row", style: "text-align:left" }, "Non-penalty goals vs npxG"), h("td", { class: "num" }, `${F.goals} vs ${fx(F.npxg, 1)} (${sgd(F.goals_minus_npxg, 1)})`)]),
      h("tr", {}, [h("th", { scope: "row", style: "text-align:left" }, "Points from finishing above expectation"), h("td", { class: "num" }, sgd(F.points_from_finishing, 1))]),
      h("tr", {}, [h("th", { scope: "row", style: "text-align:left" }, "Shot selection: npxG per shot"), h("td", { class: "num" }, fx(F.npxg_per_shot, 3))]),
      h("tr", {}, [h("th", { scope: "row", style: "text-align:left" }, "Finishing (shrunk): goals above expected per 100 shots"), h("td", { class: "num" }, `${sgd(F.finishing.value, 1)} (${rng(F.finishing.lo, F.finishing.hi, 1)})`)]),
      h("tr", {}, [h("th", { scope: "row", style: "text-align:left" }, "Goalkeeping: post-shot xG faced minus goals conceded"), h("td", { class: "num" }, `${sgd(F.goals_prevented, 1)} (${fx(F.psxg_faced, 1)} PSxG, ${F.goals_conceded_sot ?? "–"} goals)`)]),
      h("tr", {}, [h("th", { scope: "row", style: "text-align:left" }, "Points from goalkeeping above expectation"), h("td", { class: "num" }, sgd(F.points_from_goalkeeping, 1))])]))),
    h("p", { class: "small callout" }, T.finishing_label),
    h("p", { class: "tiny muted" }, "Points = goals × 0.70 (about how many league points a goal is worth). Non-penalty shots; goalkeeping uses shots on target (PSxG v2, model test pending).")]));
  const S = parts.includes("setpieces") ? T.setpieces : null;
  if (S) el.append(h("section", { class: "panel", style: "margin-top:16px", "data-v6": "team-setpieces" }, [h("h2", { style: "margin-top:0" }, "Set pieces"),
    h("div", { class: "grid2", style: "align-items:start" }, [h("div", {}, [h("div", { class: "tw" }, h("table", { class: "small", style: "width:100%" }, [
      h("thead", {}, h("tr", {}, ["", "Per match", `League rank (of ${T.n_teams})`, "League average"].map((x) => h("th", { style: "text-align:left" }, x)))),
      h("tbody", {}, [
        h("tr", {}, [h("th", { scope: "row", style: "text-align:left" }, "Set-piece xG for"), h("td", { class: "num" }, fx(S.sp_xg_p90, 2)), h("td", { class: "num" }, String(S.ranks.sp_xg_p90)), h("td", { class: "num" }, fx(T.league.sp_xg_p90, 2))]),
        h("tr", {}, [h("th", { scope: "row", style: "text-align:left" }, "Set-piece goals for"), h("td", { class: "num" }, fx(S.sp_goals_p90, 2)), h("td", { class: "num" }, String(S.ranks.sp_goals_p90)), h("td", { class: "num" }, fx(T.league.sp_goals_p90, 2))]),
        h("tr", {}, [h("th", { scope: "row", style: "text-align:left" }, "Set-piece xG against"), h("td", { class: "num" }, fx(S.sp_xg_against_p90, 2)), h("td", { class: "num" }, String(S.ranks.sp_xg_against_p90)), h("td", { class: "num" }, fx(T.league.sp_xg_against_p90, 2))]),
        h("tr", {}, [h("th", { scope: "row", style: "text-align:left" }, "Share of npxG from set pieces"), h("td", { class: "num" }, `${fx(100 * S.share_xg_sp, 0)}%`), h("td", { class: "num" }, String(S.ranks.share_xg_sp)), h("td", { class: "num" }, `${fx(100 * T.league.share_xg_sp, 0)}%`)])])])),
      h("p", { class: "small" }, `${S.sp_goals} set-piece goals for, ${S.sp_goals_against} against; xG per corner ${fx(S.xg_per_corner, 3)}, per free kick ${fx(S.xg_per_free_kick, 3)}; share of non-penalty goals from set pieces ${S.share_goals_sp === null ? "–" : fx(100 * S.share_goals_sp, 0) + "%"}.`),
      h("h3", {}, "Best takers"), S.takers.length ? h("ol", { class: "small" }, S.takers.map((x) => h("li", { "data-player-id": String(x.player_id) }, [h("a", { href: `/player/${x.player_id}/setpieces?season=${T.season}` }, x.name), ` · set-piece xA ${fx(x.sp_xa_p90, 3)} per 90 (${x.deliveries} taken)`,
        x.note ? h("div", { class: "tiny muted", "data-also": "1" }, x.note) : null]))) : h("p", { class: "small muted" }, "No regular taker (10+ set pieces, 450+ minutes)."),
      h("h3", {}, "Main targets"), h("ol", { class: "small" }, S.targets.map((x) => h("li", { "data-player-id": String(x.player_id) }, [h("a", { href: `/player/${x.player_id}/setpieces?season=${T.season}` }, x.name), ` · set-piece xG ${fx(x.sp_npxg_p90, 3)} per 90 (${x.sp_shots} shots)`,
        x.note ? h("div", { class: "tiny muted", "data-also": "1" }, x.note) : null])))]),
    spPitch(S.shots, T)]),
    h("p", { class: "tiny muted" }, `League test (2024-25 and 2025-26): bottom-half sides took ${fx(100 * T.hypothesis.xg.bottom_half_share, 1)}% of their npxG from set pieces vs ${fx(100 * T.hypothesis.xg.top_half_share, 1)}% for top-half sides: ${T.hypothesis.xg.verdict}. For goals: ${T.hypothesis.goals.verdict}.`),
    h("p", { class: "tiny" }, h("a", { href: `/set-pieces?tab=teams&season=${T.season}`, "data-link": "all-setpieces" }, "See all set pieces →"))]));
  const X = parts.includes("tactics") ? T.tactics : null;
  if (X) el.append(h("section", { class: "panel", style: "margin-top:16px", "data-v6": "team-tactics" }, [h("h2", { style: "margin-top:0" }, "Tactics"),
    h("p", { class: "small" }, X.most_played ? `Most-played of the three named tactics: ${X.most_played_label} (${X.counts[X.most_played]} of ${X.matches} matches).` : `None of the three named tactics in ${X.matches} matches.`),
    h("div", { class: "grid3" }, Object.entries(X.best).map(([k, L]) => h("div", { "data-tactic": k }, [h("h3", { style: "margin:0" }, { HIGH_PRESS_433: "High press 4-3-3", LOW_BLOCK_541: "Low block 5-4-1", COUNTER_442: "Counter-attacking (style only)" }[k]),
      k === "COUNTER_442" ? h("p", { class: "tiny muted", style: "margin:2px 0" }, "Few teams played a 4-4-2 counter, so this is defined by style alone.") : null,
      h("p", { class: "tiny muted" }, `${X.counts[k]} matches`), L.length ? h("ol", { class: "small" }, L.map((x) => h("li", {}, [h("a", { href: `/player/${x.player_id}/another?season=${T.season}` }, x.name), ` · ${x.slot_label} · fit ${x.fit}`]))) : h("p", { class: "small muted" }, "No one scored.")]))),
    h("p", { class: "tiny muted" }, T.fit_label)]));
}
