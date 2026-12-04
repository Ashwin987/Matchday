import { get } from "../api.js";
import { h } from "../svg.js";
import { analyst, kitStyle, meta, sg } from "../ui.js";

// CLUBS: every club of the season as a tile (plain style phrase + most valuable player).
export async function render(el, _r, params) {
  const season = params.get("season") || "2025-26";
  const [C, M, H] = await Promise.all([get(`/clubs?season=${encodeURIComponent(season)}`), meta(), get("/v3/hub")]);
  const mvp = Object.fromEntries(H.clubs.map((c) => [c.team_id, c]));
  el.append(h("div", { class: "kicker" }, "Clubs"), h("h1", {}, `The ${C.rows.length} clubs, ${season}`),
    h("label", { class: "small muted" }, ["Season ", h("select", { "aria-label": "Season", onchange: (e) => (location.hash = `#/clubs?season=${e.target.value}`) },
      C.seasons.map((s) => h("option", { value: s, selected: s === season }, s === "2026-27" ? "2026-27 (rounds 1-10)" : s)))]),
    h("div", { class: "tiles", style: "margin-top:14px" }, C.rows.map((c) => h("a", { class: "tile", href: `#/club/${c.team_id}?season=${season}`, style: kitStyle(M.clubs[String(c.team_id)]) }, [
      h("div", { class: "band", "aria-hidden": "true" }), h("div", { class: "in" }, [
        h("div", { class: "row", style: "justify-content:space-between" }, [h("strong", {}, c.team), h("span", { class: "tiny muted" }, `${c.rank}. · ${c.points} pts`)]),
        h("div", { class: "small muted" }, (c.style_plain || "").split(";").slice(0, 2).join(" and")),
        h("div", { class: "small", style: "margin-top:4px" }, ["Most valuable: ", h("span", { class: "gold" }, season === H.season && mvp[c.team_id] ? mvp[c.team_id].mvp : c.mvp),
          analyst() ? ` (${season === H.season && mvp[c.team_id] ? `PAR v2 ${sg(mvp[c.team_id].mvp_par)}` : `PAR v1 ${sg(c.mvp_par)}`})` : ""])])]))));
}
