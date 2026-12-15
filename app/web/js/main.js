import { h } from "./svg.js";
import { get } from "./api.js";
import { view, setView, enterPage, initials, chip, colours } from "./ui.js";
import { install as installCharts, enhance as enhanceCharts, hide as hideTip } from "./chart_interact.js";

// App v3 "Matchday" pages + every v1/v2 page (reachable from RESULTS > For analysts).
const PAGES = {
  home: () => import("./pages/home.js"), hub: () => import("./pages/hub.js"), player: () => import("./pages/player.js"), clubs: () => import("./pages/clubs.js"),
  club: () => import("./pages/club.js"), styles: () => import("./pages/styles.js"), cards: () => import("./pages/cards.js"), transfer: () => import("./pages/transfer_room.js"), bargains: () => import("./pages/transfer_room.js"), results: () => import("./pages/results.js"),
  // v1 / v2 pages (unchanged)
  findings: () => import("./pages/findings.js"), teams: () => import("./pages/teams.js"), 
  scouting: () => import("./pages/scouting.js"), matches: () => import("./pages/matches.js"),
  movers: () => import("./pages/movers.js"), "models-v1": () => import("./pages/models.js"), value: () => import("./pages/value.js"),
  models: () => import("./pages/model_results.js"), about: () => import("./pages/about.js"),
  "transfer-v2": () => import("./pages/transfer.js"),
  "set-pieces": () => import("./pages/set_pieces.js"),
};
const TITLES = { notfound: "Page not found", home: "Know what a player is really worth", hub: "Hub", player: "Players", clubs: "Clubs", club: "Club", styles: "Teams & styles", cards: "Game cards", transfer: "Transfer Room", bargains: "Bargains", results: "Results", findings: "Findings",
  teams: "Teams", players: "Player panels", scouting: "At another club", compare: "Compare", matches: "Matches", movers: "Movers", "models-v1": "Model tests (v1)",
  models: "Model results", about: "About",
  value: "Value to the club", "transfer-v2": "Transfer Room (v2)", "set-pieces": "Set pieces" };
const MODE = { home: "home", hub: "hub", player: "players", players: "players", scouting: "players", compare: "players", clubs: "clubs", club: "clubs", styles: "styles", cards: "players", teams: "styles",
  transfer: "transfer", bargains: "transfer", "transfer-v2": "transfer", results: "results", findings: "results", matches: "results", movers: "results", "models-v1": "results", value: "results",
  models: "models", about: "about", "set-pieces": "setpieces" };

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

// ---------------------------------------------------------------------------------------------- router (v3.2: clean paths)
// The page is chosen from location.pathname (/hub, /models, /player/123/overview?season=...). A hash route (#/models) is
// rewritten to its clean path first, so old links and bookmarks keep working. Server: every non-/api path returns this app.
const SERVER_PAGES = /^\/(api|web|media|report|technical_report\.pdf)(\/|$)/;      // real server documents: never routed here
const ALIAS = { bargains: ["transfer", "tab=bargains"], "transfer-room": ["transfer", ""] };
// v3.4 (L1): the old v2 player pages are retired. /players[/id] -> /player[/id]; the v2 compare -> the new Compare tab.
function retired(path, params) {
  // v4: the old /teams page is replaced by Teams & styles (/styles); /teams/<id> opens the new team page
  const tm = path.match(/^\/teams(?:\/(\d+))?$/);
  if (tm) return tm[1] ? `/styles/team/${tm[1]}${params.get("season") ? `?season=${params.get("season")}` : ""}` : "/styles";
  const m = path.match(/^\/players(?:\/(\d+))?(?:\/(highlights))?$/);
  if (m) return m[1] ? `/player/${m[1]}/${m[2] || "overview"}${params.get("season") ? `?season=${params.get("season")}` : ""}` : "/player";
  if (path === "/compare") {
    const a = params.get("a"), b = params.get("b"), s = params.get("season");
    return a ? `/player/${a}/compare?${new URLSearchParams({ ...(s ? { season: s } : {}), ...(b ? { with: b } : {}) })}` : "/player";
  }
  return null;
}
function cleanFromHash() {
  if (location.hash.startsWith("#/")) {
    history.replaceState(null, "", location.hash.slice(1) || "/");
    return true;
  }
  return false;
}
let stop = null;
async function route(keepScroll = false) {
  cleanFromHash();
  const path = location.pathname.replace(/\/+$/, "") || "/";
  const moved = retired(path, new URLSearchParams(location.search));
  if (moved) { history.replaceState(null, "", moved); return route(keepScroll); }
  let [, page = "home", ...rest] = path.split("/");
  let query = location.search.slice(1);
  if (ALIAS[page]) { query = [ALIAS[page][1], query].filter(Boolean).join("&"); page = ALIAS[page][0]; }
  const name = PAGES[page] ? page : (path === "/" ? "home" : "notfound");
  const params = new URLSearchParams(query);
  document.querySelectorAll(".modes a").forEach((a) => (a.dataset.mode === MODE[name] ? a.setAttribute("aria-current", "page") : a.removeAttribute("aria-current")));
  document.title = `${TITLES[name] || "Page not found"} · Matchday`;
  document.body.dataset.page = name;
  enterPage(name); paintSwitch();
  if (stop) { try { stop(); } catch (e) { /* ignore */ } stop = null; }
  hideTip();
  const main = document.getElementById("main");
  const y = scrollY;
  main.replaceChildren(h("p", { class: "muted" }, "Loading…"));
  if (name === "notfound") {
    main.replaceChildren(h("div", {}, [h("h1", {}, "Page not found"), h("p", {}, ["There is no page at ", h("code", {}, path), ". "], h("a", { href: "/" }, "Go to the homepage"))]));
    return;
  }
  try {
    const mod = await PAGES[name]();
    const node = h("div");
    stop = (await mod.render(node, rest.filter(Boolean), params)) || null;
    main.replaceChildren(node);
    enhanceCharts(main);                                   // v6.3: every chart gets tooltips, keyboard and click-through (chart_interact.js)
    if (keepScroll) scrollTo(0, y); else main.focus({ preventScroll: true });
  } catch (e) {
    main.replaceChildren(h("p", { class: "err" }, `Could not load this page: ${e.message}`));
  }
}
// in-app links: same-origin page paths and #/ routes navigate without a reload
document.addEventListener("click", (e) => {
  if (e.defaultPrevented || e.button !== 0 || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return;
  const a = e.target.closest("a[href]");
  if (!a || a.target || a.hasAttribute("download")) return;
  const href = a.getAttribute("href");
  if (href.startsWith("#/")) { e.preventDefault(); if (href !== location.hash) { history.pushState(null, "", href.slice(1) || "/"); route(false); } return; }
  if (!href.startsWith("/") || href.startsWith("//") || SERVER_PAGES.test(href.split(/[?#]/)[0])) return;
  e.preventDefault();
  if (href !== location.pathname + location.search) { history.pushState(null, "", href); route(false); }
});
addEventListener("hashchange", () => { if (location.hash.startsWith("#/")) route(false); });
addEventListener("popstate", () => route(false));
installCharts();
route();
export { route };
