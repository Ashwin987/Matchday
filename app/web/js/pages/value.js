import { get } from "../api.js";
import { h, figure, intervals, CAT, fmt, sgn } from "../svg.js";

// Value to the club: PAR leaderboard, club data and the departure tool (data: src/par.py, rules config/par_diamonds.json)
const GROUPS = ["", "GK", "CB", "FB", "DM/CM", "AM", "W", "ST"];

function ptsRow(label, o) {
  return h("tr", {}, [h("td", {}, label), h("td", { class: "num" }, sgn(o.points, 1)), h("td", { class: "num muted" }, `[${sgn(o.lo90, 1)}, ${sgn(o.hi90, 1)}]`)]);
}

async function departure(el, season, rows) {
  const box = h("section", { class: "card", style: "margin-top:16px" });
  const opts = rows.map((r) => h("option", { value: `${r.player_id}|${r.team_id}` }, `${r.player_name} (${r.team})`));
  const who = h("select", { "aria-label": "Player who leaves" }, opts);
  const repl = h("select", { "aria-label": "Named replacement" }, [h("option", { value: "" }, "— no named replacement —"),
    ...rows.map((r) => h("option", { value: r.player_id }, `${r.player_name} (${r.team})`))]);
  const out = h("div");
  async function run() {
    const [pid, tid] = who.value.split("|");
    const q = `/value/departure?player=${pid}&season=${encodeURIComponent(season)}&team_id=${tid}` + (repl.value ? `&replacement=${repl.value}` : "");
    try {
      const d = await get(q);
      const t = h("table", {}, [h("thead", {}, h("tr", {}, [h("th", {}, "If he is replaced by…"), h("th", { class: "num" }, "points lost"), h("th", { class: "num" }, "90% range")])),
        h("tbody", {}, [ptsRow("a fringe (replacement-level) player", d.vs_replacement), ptsRow("an average regular", d.vs_average),
          ...(d.vs_named ? [ptsRow(`${d.vs_named.named} (${d.vs_named.named_team}), in the same ${Math.round(d.minutes)} minutes`, d.vs_named)] : [])])]);
      out.replaceChildren(h("p", { class: "small muted" }, `${d.player}, ${d.team}, ${d.season}: ${Math.round(d.minutes)} minutes. Positive = the club loses points.`), t);
    } catch (e) { out.replaceChildren(h("p", { class: "err" }, e.message)); }
  }
  who.onchange = run; repl.onchange = run;
  box.append(h("h2", {}, "Departure tool"), h("div", { class: "row" }, [h("label", {}, ["Player leaving ", who]), h("label", {}, ["Replaced by ", repl])]), out);
  el.append(box);
  run();
}

export async function render(el, rest, params) {
  const season = params.get("season") || "2025-26";
  const group = params.get("group") || "";
  const [V, C] = await Promise.all([get(`/value?season=${encodeURIComponent(season)}&limit=400${group ? `&group=${encodeURIComponent(group)}` : ""}`),
    get(`/clubs?season=${encodeURIComponent(season)}`)]);
  const go = (p) => { const q = new URLSearchParams({ season, group, ...p }); location.hash = `#/value?${q}`; };
  el.append(h("h1", {}, "Value to the club"),
    h("p", { class: "muted" }, "Points above replacement (PAR): the league points a player's possession value is worth to his club compared with a fringe player of his position in the same minutes. " + V.k_note + "."),
    h("div", { class: "row" }, [
      h("label", {}, ["Season ", h("select", { "aria-label": "Season", onchange: (e) => go({ season: e.target.value }) },
        V.seasons.map((x) => h("option", { value: x, selected: x === season }, x === "2026-27" ? "2026-27 (rounds 1-10)" : x)))]),
      h("label", {}, ["Position ", h("select", { "aria-label": "Position", onchange: (e) => go({ group: e.target.value }) },
        GROUPS.map((g) => h("option", { value: g, selected: g === group }, g || "all")))])]));
  const top = V.rows.slice(0, 20);
  el.append(h("section", { class: "card" }, figure(`Top 20 PAR, ${season}${group ? `, ${group}` : ""}`, "league points above replacement, 90% interval",
    "Interval: match bootstrap of his season plus the uncertainty in points per goal (b) and goals per unit of value (k).",
    intervals(top.map((r, i) => ({ label: `${r.player_name} (${r.team}, ${r.group})`, value: r.PAR, ci: [r.PAR_lo, r.PAR_hi], color: CAT[0], sub: `${r.team}, ${season}`,
      href: `/player/${r.player_id}?season=${season}`, rank: `${i + 1} of ${V.rows.length}`, n: r.minutes != null ? `${Math.round(r.minutes)} minutes` : null })), { left: 280, d: 1, what: "PAR (league points)" }),
    null, { id: "value-top20", scope: `${season === "2026-27" ? "2026-27 (rounds 1-10)" : season}${group ? `, ${group}` : ", all positions"}: top 20 of ${V.rows.length} players` })));
  // clubs
  const tb = h("tbody", {}, C.rows.map((c) => h("tr", {}, [h("td", {}, `${c.rank}. ${c.team}`), h("td", { class: "num" }, c.points), h("td", { class: "num" }, sgn(c.gd, 0)),
    h("td", { class: "num" }, sgn(c.npxgd, 1)), h("td", { class: "num" }, sgn(c.par_sum, 1)), h("td", { class: "num" }, c.dependency == null ? "–" : `${Math.round(100 * c.dependency)}%`),
    h("td", {}, `${c.mvp} (${sgn(c.mvp_par, 1)})`), h("td", {}, (c.where_to_strengthen || []).join(", ")), h("td", { class: "small" }, [c.style_plain || "–", h("div", { class: "muted" }, c.archetype || "")])])));
  el.append(h("section", { class: "card", style: "margin-top:16px;overflow-x:auto" }, [h("h2", {}, `Clubs, ${season}`),
    h("table", {}, [h("thead", {}, h("tr", {}, ["Club", "Pts", "GD", "xGD (np)", "Squad PAR", "Top player's share", "Most valuable", "Where to strengthen", "Style (analyst label)"]
      .map((x) => h("th", {}, x)))), tb]),
    h("p", { class: "small muted" }, "Where to strengthen: the three position groups (900+ team minutes) furthest below a league-average group, in points per 38 matches.")]));
  await departure(el, season, V.rows);
}
