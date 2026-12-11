import { get } from "../api.js";
import { h } from "../svg.js";
import { SOURCE_FOOTER, sectionTitle } from "../ui.js";

// ABOUT (/about): what the project is, the question, the data, what the models can and cannot tell you, author, version, credits.
// v3.2: every value comes from /api/v3/about; a missing value is shown as a bracketed placeholder, never as None / null / undefined.
const STEPS = [
  ["Data", "Every on-ball event of each Premier League match, from saved match pages."],
  ["Action values", "How much each pass, carry, shot or tackle changed the chance of scoring and conceding."],
  ["Team style", "Five ratings that describe how each team plays, updated match by match."],
  ["Players", "Value per game, position, role and what matters for his position."],
  ["System fit", "Tests of whether a team's system changes a player's value (it did not prove to)."],
  ["Value to the club", "Points a player would add at each club, from minutes and whom he would replace."],
];
const LINKS = [["Hub", "/hub"], ["Players", "/player"], ["Clubs", "/clubs"], ["Transfer Room", "/transfer"], ["Bargains", "/bargains"], ["Results", "/results"],
  ["Models", "/models"], ["Technical report", "/report"]];
const show = (v, ph) => (v === null || v === undefined || v === "" || v === "None" || v === "null" ? ph : String(v));

export async function render(el) {
  const A = await get("/v3/about");
  const seasons = Object.entries(A.by_season || {}).map(([s, n]) => `${n} (${s})`).join(" + ");
  const vd = show(A.value_date, "[VALUE DATE]");
  el.append(h("div", { class: "kicker" }, "About"), h("h1", {}, "About this project"));
  el.append(h("section", { class: "panel" }, [
    h("p", {}, "This project measures what Premier League players are worth to a team in league points, and what a player would be worth "
      + "at a different club. It values every on-ball action, rates each team's style, judges each player only on what matters for his position, "
      + "and turns his level per game, expected minutes and the players he would replace into points for each club."),
    h("p", {}, [h("strong", {}, "The question. "), "If a club signed this player, how many league points would he add, and how sure can we be? "
      + "A second question sits underneath: does a team's system change how good a player is? We tested that before answering the first."])]));

  el.append(sectionTitle("How it works", "From match events to value at a club"),
    h("ol", { class: "pipeline", "aria-label": "Pipeline" }, STEPS.map(([t, d]) => h("li", {}, [h("strong", {}, t), h("span", { class: "small" }, d)]))));

  el.append(sectionTitle("Data", "Where the numbers come from"), h("section", { class: "panel" }, h("ul", {}, [
    h("li", {}, `Match events: WhoScored match pages, collected by hand and saved for personal, local analysis — ${show(A.n_matches, "[MATCHES]")} matches: `
      + `${seasons || "[SEASONS]"}; ${show(A.data_limit, "[DATA LIMIT]")}. Nothing was scraped and no access control was bypassed. Every match was checked `
      + "against the verification rules."),
    h("li", {}, `Estimated values: FootballTransfers (ETV), entered by hand; value date ${vd}.`),
    h("li", {}, `Estimated wages: Salary Sport (gross, estimates), entered by hand; value date ${vd}.`),
    A.rate && A.rate !== "None" ? h("li", {}, `Euro values are converted to pounds at ${A.rate.eur_to_gbp} (user setting, rate of ${A.rate.rate_date}).`) : null,
    h("li", {}, "No player photos are shown unless they are licensed; initials are used instead."),
    h("li", {}, SOURCE_FOOTER),
  ])));

  el.append(sectionTitle("Read this first", "What the models can and cannot tell you"), h("div", { class: "grid2", style: "align-items:start" }, [
    h("section", { class: "panel" }, [h("h3", { style: "margin-top:0" }, "They can tell you"), h("ul", {}, [
      h("li", {}, "How much value a player's on-ball actions added per game, compared with regulars in his position, with a likely range."),
      h("li", {}, "Which measures matter for his position and repeat reliably, and where he stands on them."),
      h("li", {}, "Roughly how many minutes he would play at another club and whom he would replace."),
      h("li", {}, "Which tests passed and which failed: every test was written down before its result was seen.")])]),
    h("section", { class: "panel" }, [h("h3", { style: "margin-top:0" }, "They cannot tell you"), h("ul", {}, [
      h("li", {}, "Anything about off-ball work: positioning, runs and pressing distances are not in event data."),
      h("li", {}, "That a team's system changes a player's level: four pre-registered tests did not prove it, so his level per game is treated as the same at every club."),
      h("li", {}, "Exact minutes after a move: the minutes rule is about as good as assuming his minutes stay the same, not a validated prediction."),
      h("li", {}, "A player's true market price: values and wages are third-party estimates.")])])]));

  el.append(sectionTitle("Explore", "Pages"), h("ul", { class: "list" }, LINKS.map(([t, href]) => h("li", {}, h("a", { href }, [h("span", {}, t), h("span", { class: "muted" }, "→")])))));

  el.append(sectionTitle("Credits", "Author, version and citation"), h("section", { class: "panel" }, [
    h("p", {}, [h("strong", {}, "Author: "), "Ashwin Ramaseshan · ",
      h("a", { href: "https://www.linkedin.com/in/ashwin-ramaseshan-a63188201/", target: "_blank", rel: "noopener noreferrer" }, "LinkedIn"), " · ",
      h("a", { href: "https://sports-analytics-site-wine.vercel.app/", target: "_blank", rel: "noopener noreferrer" }, "Sports analytics site"), " · Contact: ",
      h("a", { href: "mailto:ashwin.ramases@gmail.com", "data-link": "contact" }, "ashwin.ramases@gmail.com")]),
    h("p", {}, [h("strong", {}, "Live site: "), h("a", { href: "https://matchday-two-inky.vercel.app/", "data-link": "live" }, "matchday-two-inky.vercel.app")]),
    h("p", {}, [h("strong", {}, "Cite as: "), "Ramaseshan, A. (2026). ", h("a", { href: "/report" }, "Technical Report: Matchday: Player Value and System Fit in the Premier League"), "."]),
    h("p", { class: "small muted" }, `Version ${show(A.commit, "[VERSION]")} · data ${show(A.data_version, "[DATA VERSION]")} · last updated ${show(A.updated, "[LAST UPDATED]")}`),
  ]));
}
