import { get } from "../api.js";
import { h } from "../svg.js";
import { sectionTitle } from "../ui.js";

// ABOUT (/about): the project, the pipeline, data sources, principles, limitations, author, tools, citation, version.
const STEPS = [
  ["Data", "Every on-ball event of each Premier League match, from saved match pages."],
  ["Action values", "How much each pass, carry, shot or tackle changed the chance of scoring and conceding."],
  ["Team style", "Five ratings that describe how each team plays, updated match by match."],
  ["Players", "Value per game, position, role and what matters for his position."],
  ["System fit", "Tests of whether a team's system changes a player's value (it did not prove to)."],
  ["Value to the club", "Points a player would add at each club, from minutes and whom he would replace."],
];
const LINKS = [["Hub", "/hub"], ["Players", "#/player"], ["Clubs", "#/clubs"], ["Transfer Room", "#/transfer"], ["Results", "#/results"], ["Models", "/models"]];

export async function render(el) {
  const A = await get("/v3/about");
  const seasons = Object.entries(A.by_season).map(([s, n]) => `${s} (${n})`).join(", ");
  el.append(h("div", { class: "kicker" }, "About"), h("h1", {}, "About this project"));
  el.append(h("section", { class: "panel" }, [
    h("p", {}, "This project measures what Premier League players are worth to a team in league points, and what a player would be worth "
      + "at a different club. It values every on-ball action, rates each team's style, judges each player only on what matters for his position, "
      + "and turns his level per game, expected minutes and the players he would replace into points for each club."),
    h("p", {}, [h("strong", {}, "Why it matters. "), "Transfers are judged on reputation, goals and highlight clips. A player's value depends on how much "
      + "he would play and whom he would replace. Every claim here comes with a likely range, and every test was written down before its result was seen."])]));

  el.append(sectionTitle("How it works", "From match events to value at a club"),
    h("ol", { class: "pipeline", "aria-label": "Pipeline" }, STEPS.map(([t, d]) => h("li", {}, [h("strong", {}, t), h("span", { class: "small" }, d)]))));

  el.append(sectionTitle("Explore", "Pages"), h("ul", { class: "list" }, LINKS.map(([t, href]) => h("li", {}, h("a", { href }, [h("span", {}, t), h("span", { class: "muted" }, "→")])))));

  el.append(sectionTitle("Data", "Data sources"), h("section", { class: "panel" }, h("ul", {}, [
    h("li", {}, `WhoScored match pages saved for personal, local analysis: ${seasons} — ${A.n_matches.toLocaleString("en-GB")} matches (${A.data_limit}). `
      + "Every match was checked against the verification rules. Nothing was scraped and no access control was bypassed."),
    h("li", {}, "Market values: Transfermarkt, entered by hand with the date of each value."),
    h("li", {}, "Wages: public estimates (for example Capology), entered by hand and labelled as estimates."),
    h("li", {}, "No player photos are shown unless they are licensed; initials are used instead."),
    h("li", {}, "Data licence: [DATA SOURCE & LICENCE]"),
  ])));

  el.append(sectionTitle("Principles", "How the work was done"), h("section", { class: "panel" }, h("ul", {}, [
    h("li", {}, "Tests written down (pre-registered, with a hash) before the result was seen; failed tests are reported as failed."),
    h("li", {}, "A more complex model is kept only if it beats the simpler one every time."),
    h("li", {}, "Every number comes with a likely range; numbers that do not repeat reliably are hidden from the Scout view."),
    h("li", {}, "Changes made after seeing a result are labelled “post-hoc amendment”."),
    h("li", {}, "Players are matched by ID, never by name. The app runs locally and makes no external requests."),
  ])));

  el.append(sectionTitle("Limits", "Limitations"), h("section", { class: "panel" }, h("ul", {}, [
    h("li", {}, "Event data record on-ball actions only: positioning, off-ball runs and pressing distances are invisible."),
    h("li", {}, "One league and three seasons; the newest season has only its first rounds."),
    h("li", {}, "The tests found no proof that a team's system changes a player's value, so a player's level per game is treated as the same at every club."),
    h("li", {}, "Club values assume a player keeps his usual position and are not validated as forecasts of points."),
  ])));

  el.append(sectionTitle("Credits", "Author, tools and citation"), h("section", { class: "panel" }, [
    h("p", {}, [h("strong", {}, "Author: "), "Ashwin Ramaseshan · [CONTACT]"]),
    h("p", {}, [h("strong", {}, "Tools: "), "[Describe the tools and assistance used, including AI coding assistants]"]),
    h("p", {}, [h("strong", {}, "Cite as: "), "Ramaseshan, A. (2026). ", h("a", { href: "/report" }, "Technical Report: [project title]"), "."]),
    h("p", { class: "small muted" }, `Version ${A.commit || "–"} · data ${A.data_version} · last updated ${A.updated || "–"}`),
  ]));
}
