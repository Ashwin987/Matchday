import { h } from "./svg.js";

const PAGES = {
  findings: () => import("./pages/findings.js"), teams: () => import("./pages/teams.js"), players: () => import("./pages/players.js"),
  scouting: () => import("./pages/scouting.js"), compare: () => import("./pages/compare.js"), matches: () => import("./pages/matches.js"),
  movers: () => import("./pages/movers.js"), models: () => import("./pages/models.js"),
  value: () => import("./pages/value.js"), transfer: () => import("./pages/transfer.js"),
};
const TITLES = { findings: "Findings", teams: "Teams", players: "Players", scouting: "At another club", compare: "Compare",
  matches: "Matches", movers: "Movers", models: "Models", value: "Value to the club", transfer: "Transfer Room" };

// ---------------------------------------------------------------------------------------------- theme
const root = document.documentElement;
function setTheme(t) { if (t) root.dataset.theme = t; else delete root.dataset.theme; try { localStorage.setItem("theme", t || ""); } catch (e) { /* storage blocked */ } }
try { const t = localStorage.getItem("theme"); if (t) root.dataset.theme = t; } catch (e) { /* storage blocked */ }
document.getElementById("theme").addEventListener("click", () => {
  const dark = root.dataset.theme ? root.dataset.theme === "dark" : matchMedia("(prefers-color-scheme: dark)").matches;
  setTheme(dark ? "light" : "dark");
});

// ---------------------------------------------------------------------------------------------- router
let stop = null;
async function route() {
  const [path, query = ""] = (location.hash || "#/findings").split("?");
  const [, page = "findings", ...rest] = path.split("/");
  const name = PAGES[page] ? page : "findings";
  const params = new URLSearchParams(query);
  document.querySelectorAll("nav a").forEach((a) => a.toggleAttribute("aria-current", a.getAttribute("href") === `#/${name}`));
  if (document.querySelector(`nav a[href="#/${name}"]`)) document.querySelector(`nav a[href="#/${name}"]`).setAttribute("aria-current", "page");
  document.title = `${TITLES[name]} · Tactical platform`;
  if (stop) { try { stop(); } catch (e) { /* ignore */ } stop = null; }
  const main = document.getElementById("main");
  main.replaceChildren(h("p", { class: "muted" }, "Loading…"));
  try {
    const mod = await PAGES[name]();
    const node = h("div");
    stop = (await mod.render(node, rest.filter(Boolean), params)) || null;
    main.replaceChildren(node);
    main.focus({ preventScroll: true });
  } catch (e) {
    main.replaceChildren(h("p", { class: "err" }, `Could not load this page: ${e.message}`));
  }
}
addEventListener("hashchange", route);
route();
