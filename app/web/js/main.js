import { h } from "./svg.js";
import { get } from "./api.js";
import { view, setView, initials, chip, colours } from "./ui.js";

// App v3 "Matchday" pages + every v1/v2 page (reachable from RESULTS > For analysts).
const PAGES = {
  home: () => import("./pages/home.js"), hub: () => import("./pages/hub.js"), player: () => import("./pages/player.js"), clubs: () => import("./pages/clubs.js"),
  club: () => import("./pages/club.js"), cards: () => import("./pages/cards.js"), transfer: () => import("./pages/transfer_room.js"), results: () => import("./pages/results.js"),
  // v1 / v2 pages (unchanged)
  findings: () => import("./pages/findings.js"), teams: () => import("./pages/teams.js"), players: () => import("./pages/players.js"),
  scouting: () => import("./pages/scouting.js"), compare: () => import("./pages/compare.js"), matches: () => import("./pages/matches.js"),
  movers: () => import("./pages/movers.js"), "models-v1": () => import("./pages/models.js"), value: () => import("./pages/value.js"),
  models: () => import("./pages/model_results.js"), about: () => import("./pages/about.js"),
  "transfer-v2": () => import("./pages/transfer.js"),
};
const TITLES = { home: "Know what a player is really worth", hub: "Hub", player: "Players", clubs: "Clubs", club: "Club", cards: "Game cards", transfer: "Transfer Room", results: "Results", findings: "Findings",
  teams: "Teams", players: "Player panels", scouting: "At another club", compare: "Compare", matches: "Matches", movers: "Movers", "models-v1": "Model tests (v1)",
  models: "Model results", about: "About",
  value: "Value to the club", "transfer-v2": "Transfer Room (v2)" };
const MODE = { home: "home", hub: "hub", player: "players", players: "players", scouting: "players", compare: "players", clubs: "clubs", club: "clubs", cards: "players", teams: "results",
  transfer: "transfer", "transfer-v2": "transfer", results: "results", findings: "results", matches: "results", movers: "results", "models-v1": "results", value: "results",
  models: "models", about: "about" };

// ---------------------------------------------------------------------------------------------- view switch
const sw = document.querySelectorAll(".viewswitch button");
function paintSwitch() { sw.forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.view === view()))); document.documentElement.dataset.view = view(); }
sw.forEach((b) => b.addEventListener("click", () => { if (b.dataset.view !== view()) { setView(b.dataset.view); paintSwitch(); route(true); } }));
paintSwitch();

// ---------------------------------------------------------------------------------------------- global search (players and clubs, accent-insensitive on the server)
const gi = document.getElementById("gsearch-input"), gl = document.getElementById("gsearch-list");
let gt = null, gk = -1;
const gItems = () => [...gl.querySelectorAll("a")];
function gClose() { gl.replaceChildren(); gi.setAttribute("aria-expanded", "false"); gk = -1; }
async function gRun() {
  const q = gi.value.trim();
  if (!q) { gClose(); return; }
  const R = await get(`/v3/search?q=${encodeURIComponent(q)}`);
  const out = [];
  if (R.players.length) out.push(h("li", { class: "grp", role: "presentation" }, "Players"));
  for (const p of R.players) out.push(h("li", { role: "presentation" }, h("a", { href: `#/player/${p.player_id}`, role: "option", "aria-selected": "false" },
    [h("span", { class: "photo", style: "width:28px;height:28px;font-size:11px", "aria-hidden": "true" }, p.initials), h("span", {}, p.name),
      h("span", { class: "muted tiny", style: "margin-left:auto" }, p.team || "")])));
  if (R.clubs.length) out.push(h("li", { class: "grp", role: "presentation" }, "Clubs"));
  for (const c of R.clubs) out.push(h("li", { role: "presentation" }, h("a", { href: `#/club/${c.team_id}`, role: "option", "aria-selected": "false" },
    [chip(c.team, null, c.colours, false)])));
  if (!out.length) out.push(h("li", { class: "grp", role: "presentation" }, "No match"));
  gl.replaceChildren(...out); gi.setAttribute("aria-expanded", "true"); gk = -1;
}
gi.addEventListener("input", () => { clearTimeout(gt); gt = setTimeout(gRun, 160); });
gi.addEventListener("keydown", (e) => {
  const it = gItems();
  if (e.key === "ArrowDown" || e.key === "ArrowUp") {
    e.preventDefault(); if (!it.length) return;
    gk = e.key === "ArrowDown" ? Math.min(it.length - 1, gk + 1) : Math.max(0, gk - 1);
    it.forEach((a, i) => a.setAttribute("aria-selected", String(i === gk)));
  } else if (e.key === "Enter" && it.length) { e.preventDefault(); location.hash = (it[Math.max(0, gk)]).getAttribute("href"); gi.value = ""; gClose(); }
  else if (e.key === "Escape") gClose();
});
gl.addEventListener("click", () => { gi.value = ""; setTimeout(gClose, 0); });
gi.addEventListener("blur", () => setTimeout(gClose, 200));

// ---------------------------------------------------------------------------------------------- menu (collapsed at narrow widths)
const mb = document.getElementById("menu-btn"), mn = document.getElementById("modes-nav");
if (mb && mn) {
  mb.addEventListener("click", () => { const o = !mn.classList.contains("open"); mn.classList.toggle("open", o); mb.setAttribute("aria-expanded", String(o)); });
  mn.addEventListener("click", (e) => { if (e.target.closest("a")) { mn.classList.remove("open"); mb.setAttribute("aria-expanded", "false"); } });
  mn.addEventListener("keydown", (e) => { if (e.key === "Escape") { mn.classList.remove("open"); mb.setAttribute("aria-expanded", "false"); mb.focus(); } });
}

// ---------------------------------------------------------------------------------------------- router
let stop = null;
async function route(keepScroll = false) {
  // no hash route: "/" is the homepage, "/hub" the Hub; hash routes (#/player/...) work on either path
  const PATHS = { "/hub": "#/hub", "/models": "#/models", "/about": "#/about" };
  const fallback = PATHS[location.pathname.replace(/\/+$/, "")] || "#/home";
  const [path, query = ""] = (location.hash && location.hash !== "#" ? location.hash : fallback).split("?");
  const [, page = "home", ...rest] = path.split("/");
  const name = PAGES[page] ? page : "home";
  const params = new URLSearchParams(query);
  document.querySelectorAll(".modes a").forEach((a) => (a.dataset.mode === MODE[name] ? a.setAttribute("aria-current", "page") : a.removeAttribute("aria-current")));
  document.title = `${TITLES[name]} · Matchday`;
  document.body.dataset.page = name;
  if (stop) { try { stop(); } catch (e) { /* ignore */ } stop = null; }
  const main = document.getElementById("main");
  const y = scrollY;
  main.replaceChildren(h("p", { class: "muted" }, "Loading…"));
  try {
    const mod = await PAGES[name]();
    const node = h("div");
    stop = (await mod.render(node, rest.filter(Boolean), params)) || null;
    main.replaceChildren(node);
    if (keepScroll) scrollTo(0, y); else main.focus({ preventScroll: true });
  } catch (e) {
    main.replaceChildren(h("p", { class: "err" }, `Could not load this page: ${e.message}`));
  }
}
addEventListener("hashchange", () => route(false));
route();
export { route };
