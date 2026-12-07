import { get } from "../api.js";
import { h } from "../svg.js";
import { analyst, meta, numList, tabs, verdictChip, view } from "../ui.js";
import { gameCard } from "./player.js";

// HOMEPAGE (at "/"): hero + search, four ways in, three data-generated stories, how it works, call to action, footer.
function heroSearch() {
  const id = "home-q";
  const input = h("input", { id, type: "search", class: "big", placeholder: "Search a player or a club", autocomplete: "off", role: "combobox",
    "aria-expanded": "false", "aria-controls": `${id}-l`, "aria-autocomplete": "list" });
  const ul = h("ul", { id: `${id}-l`, role: "listbox", "aria-label": "Suggestions", class: "suggest" });
  let t = null, k = -1;
  const items = () => [...ul.querySelectorAll("a[role=option]")];
  const close = () => { ul.replaceChildren(); input.setAttribute("aria-expanded", "false"); input.removeAttribute("aria-activedescendant"); k = -1; };
  const run = async () => {
    const q = input.value.trim();
    if (!q) { close(); return; }
    const R = await get(`/v3/search?q=${encodeURIComponent(q)}`);
    const opts = [...R.players.slice(0, 6).map((p) => ({ href: `#/player/${p.player_id}`, text: p.name, sub: p.team || "" })),
      ...R.clubs.slice(0, 4).map((c) => ({ href: `#/club/${c.team_id}`, text: c.team, sub: "club" }))];
    ul.replaceChildren(...opts.map((o, i) => h("li", { role: "presentation" }, h("a", { href: o.href, role: "option", id: `${id}-o${i}`, "aria-selected": "false" },
      [h("span", {}, o.text), h("span", { class: "muted tiny" }, o.sub)]))));
    if (!opts.length) ul.replaceChildren(h("li", { class: "muted small", role: "presentation", style: "padding:8px 10px" }, "No match"));
    input.setAttribute("aria-expanded", String(opts.length > 0)); k = -1;
  };
  input.addEventListener("input", () => { clearTimeout(t); t = setTimeout(run, 150); });
  input.addEventListener("keydown", (e) => {
    const it = items();
    if (e.key === "ArrowDown" || e.key === "ArrowUp") {
      e.preventDefault(); if (!it.length) return;
      k = e.key === "ArrowDown" ? Math.min(it.length - 1, k + 1) : Math.max(0, k - 1);
      it.forEach((a, i) => a.setAttribute("aria-selected", String(i === k)));
      input.setAttribute("aria-activedescendant", it[k].id);
    } else if (e.key === "Enter" && it.length) { e.preventDefault(); location.hash = it[Math.max(0, k)].getAttribute("href"); }
    else if (e.key === "Escape") close();
  });
  input.addEventListener("blur", () => setTimeout(close, 200));
  return h("div", { class: "home-search" }, [h("label", { class: "sr", for: id }, "Search a player or a club"), input, ul]);
}

const WAYS = [
  ["/hub", "Transfer simulator", "Pick a player and a club: what travels with him, how his job would change, and what to watch."],
  ["#/player", "Players", "Every regular's value to his club in points, with the risks and the range."],
  ["#/clubs", "Clubs", "Each club in one sentence, its most-used XI and where it needs to strengthen."],
  ["#/transfer", "Transfer Room", "Young players outside the big six whose numbers say they are worth a look."],
];
const STEPS = [
  ["Every action valued", "Each pass, carry, tackle and shot is valued by how much it changed the chance of scoring and conceding."],
  ["Turned into points", "Value is converted into league points and compared with what a fringe player of the same position would add."],
  ["Tested before it is trusted", "Claims are tested on matches the models never saw, with the rules written down first; each result gets a verdict."],
];

export async function render(el) {
  const [H, M] = await Promise.all([get("/v3/home"), meta()]);
  const [A, B] = await Promise.all([get(`/v3/player/${H.hero.top_player}?season=${H.hero.season}&view=${view()}`),
    get(`/v3/player/${H.hero.top_diamond}?season=${H.hero.season}&view=${view()}`)]);
  // 1 hero
  el.append(h("section", { class: "home-hero", "aria-labelledby": "home-h" }, [
    h("div", { class: "home-copy" }, [
      h("h1", { id: "home-h", class: "home-title" }, ["KNOW WHAT A PLAYER IS ", h("span", { class: "gold" }, "REALLY WORTH.")]),
      h("p", { class: "home-sub" }, "Premier League players valued in league points, from every on-ball action, with the uncertainty shown and every claim tested."),
      heroSearch(),
      h("div", { class: "row", style: "margin-top:14px" }, [h("a", { class: "btn-gold", href: "/hub" }, "Start scouting"),
        h("span", { class: "muted small" }, "Try:"), ...H.try.map((t) => h("a", { class: "chip", href: t.href }, t.label))])]),
    h("div", { class: "home-cards", "aria-label": "Example game cards" }, [
      h("div", { class: "tilt tilt-l" }, [h("div", { class: "kicker" }, `Most valuable, ${H.hero.season}`), gameCard(A, M)]),
      h("div", { class: "tilt tilt-r" }, [h("div", { class: "kicker" }, "Top hidden gem"), gameCard(B, M)])])]));
  // 2 four ways in
  el.append(h("section", { class: "home-sec", "aria-labelledby": "ways-h" }, [h("h2", { id: "ways-h" }, "Four ways in"),
    h("div", { class: "ways" }, WAYS.map(([href, t, s]) => h("a", { class: "way", href }, [h("h3", {}, t), h("p", { class: "muted" }, s), h("span", { class: "go" }, "Open →")])))]));
  // 3 what we found (story tabs)
  const panel = h("div", { id: "tabpanel", role: "tabpanel", class: "story-panel", tabindex: "0" });
  const show = (id) => {
    const s = H.stories.find((x) => x.id === id);
    tl.querySelectorAll("[role=tab]").forEach((b) => { const on = b.id === `tab-${id}`; b.setAttribute("aria-selected", String(on)); b.tabIndex = on ? 0 : -1; });
    panel.setAttribute("aria-labelledby", `tab-${id}`);
    panel.replaceChildren(h("h3", {}, s.title), h("p", { class: "summary" }, s.scout),
      analyst() ? numList(Object.fromEntries(Object.entries(s.analyst).map(([k, v]) => [k, typeof v === "object" ? JSON.stringify(v) : v]))) : "",
      h("a", { href: s.href }, "See the detail →"));
  };
  const tl = tabs(H.stories.map((s) => [s.id, s.tab]), H.stories[0].id, (id) => show(id), "What we found");
  el.append(h("section", { class: "home-sec", "aria-labelledby": "found-h" }, [h("h2", { id: "found-h" }, "What we found"), tl, panel]));
  show(H.stories[0].id);
  // 4 how it works + verdict labels
  el.append(h("section", { class: "home-sec", "aria-labelledby": "how-h" }, [h("h2", { id: "how-h" }, "How it works"),
    h("ol", { class: "steps" }, STEPS.map(([t, s], i) => h("li", {}, [h("span", { class: "stepn", "aria-hidden": "true" }, String(i + 1)), h("div", {}, [h("h3", {}, t), h("p", { class: "muted" }, s)])]))),
    h("div", { class: "row", style: "margin-top:12px" }, [h("span", { class: "small muted" }, "Every result carries one of four verdicts:"),
      ...H.verdict_keys.map((k, i) => verdictChip(k, H.verdicts[i]))]),
    h("p", { style: "margin-top:14px" }, h("a", { class: "btn-outline", href: "/report" }, "View technical report"))]));
  // 5 call to action + footer
  el.append(h("section", { class: "cta", "aria-labelledby": "cta-h" }, [h("h2", { id: "cta-h" }, "Ready to scout?"),
    h("p", {}, "Start with any player or club, or let the simulator move someone for you."), h("a", { class: "btn-dark", href: "/hub" }, "Start scouting")]));
  el.append(h("footer", { class: "home-foot" }, [h("p", {}, "Data: [DATA SOURCE & LICENCE]"),
    h("nav", { "aria-label": "Footer" }, [h("a", { href: "/report#ch-4" }, "Methods"), h("a", { href: "#/results" }, "Results"), h("a", { href: "/models" }, "Models"),
      h("a", { href: "/about" }, "About"), h("a", { href: "/report" }, "Technical report")])]));
}
