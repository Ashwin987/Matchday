import { get } from "../api.js";
import { h } from "../svg.js";
import { analyst, chip, kitStyle, meta, photoSlot } from "../ui.js";

// CARDS: a game card for every player with a 900-minute unit (latest such season), filtered by club. No photos are fetched:
// a licensed file app/web/img/players/<player_id>.(jpg|png|webp) is shown if present, otherwise initials on the club's kit colours.
export function bigCard(c, M) {
  const col = M.clubs[String(c.team_id)] || c.colours;
  const range = `OVR ${Math.round(c.ovr)}, 90% range ${Math.round(c.ovr_lo90)} to ${Math.round(c.ovr_hi90)}`;
  const mk = c.market_info;
  return h("article", { class: "gamecard", style: kitStyle(col), "aria-label": `${c.name} game card` }, [
    h("div", { class: "top" }, [h("div", { class: "ovr", title: range, tabindex: "0", "aria-label": range },
      [String(Math.round(c.ovr)), h("small", {}, analyst() ? `${Math.round(c.ovr_lo90)}–${Math.round(c.ovr_hi90)}` : "OVR")]),
    h("div", { class: "pos" }, [c.group, h("div", { class: "tiny muted", style: "font-weight:400;letter-spacing:0" }, c.season)])]),
    h("div", { class: "ph" }, photoSlot({ name: c.name, initials: c.initials, photo: c.photo, col, size: 92 })),
    h("div", { class: "name" }, h("a", { href: `#/player/${c.player_id}?season=${c.season}` }, c.name)),
    h("div", { class: "row", style: "justify-content:center;margin-top:6px" }, [chip(c.team, c.team_id, col), c.age != null ? h("span", { class: "tag" }, `age ${c.age}`) : null]),
    h("div", { class: "attrs", role: "list", "aria-label": "Position measures (percentile among regulars of his position)" }, c.blocks.map((b) =>
      h("div", { class: "attr", role: "listitem" }, [h("b", {}, String(Math.round(b.rating))), b.block, h("div", { class: "bar", "aria-hidden": "true" }, h("i", { style: `width:${Math.max(2, b.rating)}%` }))]))),
    c.summary ? h("p", { class: "small", style: "margin:10px 0 0" }, c.summary) : null,
    h("p", { class: "tiny muted", style: "margin:6px 0 0" }, mk && mk.value_text ? mk.value_text + (mk.flag && mk.flag.excluded ? ` · No 2026-27 minutes — source lists him at ${mk.flag.club_per_notes || "another club"}` : "") : "Value not available"),
    analyst() ? h("p", { class: "tiny muted" }, `${c.ovr_scout} ${Math.round(c.minutes)} minutes.`) : null]);
}

export async function render(el, _r, params) {
  const M = await meta();
  const tid = params.get("team") ? +params.get("team") : null;
  const first = await get("/v3/cards?team_id=-1");
  const team = tid || (first.teams.find((t) => t.team === "Arsenal") || first.teams[0]).team_id;
  const D = await get(`/v3/cards?team_id=${team}`);
  el.append(h("div", { class: "kicker" }, "Game cards"), h("h1", {}, "Every player with a 900-minute season"),
    h("p", { class: "small muted" }, `${D.n} players. Each card uses his latest full season with at least 900 minutes (2026-27 rounds 1-10 only if he has none). Photos: none are fetched; initials on the club's colours unless a licensed photo has been added.`),
    h("label", {}, ["Club ", h("select", { "aria-label": "Club", onchange: (e) => { location.hash = `#/cards?team=${e.target.value}`; } },
      D.teams.map((t) => h("option", { value: t.team_id, selected: t.team_id === team }, `${t.team} (${t.n})`)))]),
    h("div", { class: "cardgrid" }, D.cards.map((c) => bigCard(c, M))));
}
