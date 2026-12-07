import { get } from "../api.js";
import { h } from "../svg.js";
import { analyst, sectionTitle, verdictChip } from "../ui.js";

// RESULTS: every finding as a plain sentence + verdict word + why it matters, expandable to the Analyst details.
export async function render(el) {
  const R = await get("/v3/results");
  const A = analyst();
  el.append(h("div", { class: "kicker" }, "Results"), h("h1", {}, "What we found"),
    h("p", { class: "muted" }, `${R.findings.length} findings. Verdict words: Proven / Not proven / Couldn't test / Early sign / Description. Data: ${R.data_limit}.`),
    h("p", {}, h("a", { class: "btn-outline", href: "/report" }, "Technical report")));
  el.append(h("div", { style: "display:grid;gap:8px" }, R.findings.map((f) => h("details", { class: "find", open: A ? true : null }, [
    h("summary", {}, [verdictChip(f.verdict, f.verdict_plain), h("div", {}, [h("strong", {}, f.title), h("div", {}, f.scout),
      f.why ? h("div", { class: "small muted", style: "margin-top:3px" }, ["Why it matters: ", f.why]) : null])]),
    h("div", { class: "small", style: "padding-left:4px" }, [h("div", { class: "kicker" }, "Analyst details"), h("p", {}, f.analyst),
      h("p", { class: "tiny muted" }, `Source: ${f.source}`),
      f.registration ? h("p", { class: "hash" }, `${f.registration.label}${f.registration.model ? ` · ${f.registration.model}` : ""}: ${f.registration.hash}`) : null,
      f.correction ? h("p", { class: "note" }, `Corrected in v3: ${f.correction}`) : null])]))));
  el.append(sectionTitle("Pre-registered", "Waiting on fresh data"),
    h("p", { class: "small muted" }, `Tests that run once, only on matches from 2026-27 round 11 onwards. Confirmatory tests scored so far: ${R.confirmatory_scored.length ? R.confirmatory_scored.join(", ") : "none"}.`),
    h("ul", { class: "findings" }, R.pending.map((p) => h("li", {}, [verdictChip("PENDING", "Waiting"), h("div", {}, [h("strong", {}, p.test),
      h("div", { class: "small muted" }, `Runs when: ${p.gate}`), A ? h("div", { class: "hash" }, `${p.registered_in}: ${p.hash}`) : null])]))));
  el.append(sectionTitle("For analysts", "Detailed pages"), h("ul", { class: "list" }, R.links.map((l) => h("li", {}, h("a", { href: l.href }, [h("span", {}, l.label), h("span", { class: "muted" }, "→")])))));
}
