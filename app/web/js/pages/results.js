import { get } from "../api.js";
import { h } from "../svg.js";
import { analyst, sectionTitle, verdictChip } from "../ui.js";

// RESULTS: every finding as a plain sentence + verdict word + why it matters, expandable to the Analyst details.
export async function render(el) {
  const R0 = await get("/v3/results");
  let V6 = null;
  try { V6 = await get("/v6/models"); } catch (e) { V6 = null; }   // v6: only findings that passed their pre-registered test
  const R = V6 ? { ...R0, findings: [...R0.findings, ...V6.findings] } : R0;
  const A = analyst();
  el.append(h("div", { class: "kicker" }, "Results"), h("h1", {}, "What we found"),
    h("p", { class: "muted" }, `${R.findings.length} findings that passed their test or that two methods agree on. Data: ${R.data_limit}.`),
    h("p", {}, [h("a", { class: "btn-outline", href: "/report" }, "Technical report"), " ", h("a", { class: "btn-outline", href: "/styles" }, "Teams & styles")]));
  el.append(h("div", { style: "display:grid;gap:8px" }, R.findings.map((f) => h("details", { class: "find", open: A ? true : null }, [
    h("summary", {}, [verdictChip(f.verdict, f.verdict_plain), h("div", {}, [h("strong", {}, f.title), h("div", {}, f.scout),
      f.why ? h("div", { class: "small muted", style: "margin-top:3px" }, ["Why it matters: ", f.why]) : null])]),
    h("div", { class: "small", style: "padding-left:4px" }, [h("div", { class: "kicker" }, "Analyst details"), h("p", {}, f.analyst),
      h("p", { class: "tiny muted" }, `Source: ${f.source}`),
      f.registration && f.registration.hash ? h("p", { class: "hash" }, `${f.registration.label || "Registration"}${f.registration.model ? ` · ${f.registration.model}` : ""}: ${f.registration.hash}`) : null,
      f.correction ? h("p", { class: "note" }, `Corrected in v3: ${f.correction}`) : null])]))));
  el.append(sectionTitle("For analysts", "Detailed pages"), h("ul", { class: "list" }, R.links.map((l) => h("li", {}, h("a", { href: l.href }, [h("span", {}, l.label), h("span", { class: "muted" }, "→")])))));
  el.append(h("p", { class: "note", id: "report-line" }, [h("a", { href: R.report_href }, R.report_line)]));
}
