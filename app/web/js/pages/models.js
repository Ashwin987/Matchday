import { get, badge } from "../api.js";
import { h, fmt } from "../svg.js";

function summary(sm) {
  const rows = [];
  for (const [k, v] of Object.entries(sm || {})) {
    if (v && typeof v === "object" && !Array.isArray(v)) {
      for (const [k2, v2] of Object.entries(v)) rows.push([`${k} · ${k2}`, typeof v2 === "object" ? Object.entries(v2).map(([a, b]) => `${a} ${fmt(b, 3)}`).join(", ") : fmt(v2, 4)]);
    } else rows.push([k.replace(/_/g, " "), Array.isArray(v) ? `[${v.map((x) => fmt(x, 4)).join(", ")}]` : fmt(v, 4)]);
  }
  return rows.length ? h("table", { class: "small" }, h("tbody", {}, rows.map(([a, b]) => h("tr", {}, [h("td", {}, a), h("td", { class: "num" }, b)])))) : null;
}

export async function render(el, [card]) {
  el.append(h("h1", {}, "Models"));
  if (card) {
    const r = await fetch(`/model-cards/${encodeURIComponent(card)}`);
    el.append(h("p", {}, h("a", { href: "#/models" }, "← all models")), h("h2", {}, card), h("pre", { class: "md" }, r.ok ? await r.text() : "Model card not found."));
    return;
  }
  const D = await get("/models");
  el.append(h("p", { class: "muted" }, `Data version ${D.data_version}; ${D.data_limit}. Each test is scored once; the verdict is shown as recorded.`));
  const grid = h("div", { class: "grid" });
  for (const m of D.models) {
    grid.append(h("section", { class: "card" }, [
      h("div", { class: "row" }, [h("h2", { style: "margin:0;font-size:16px" }, m.name), badge(m.verdict, h)]),
      h("p", { class: "small" }, m.verdict_note), summary(m.summary),
      m.hash ? h("p", { class: "hash" }, `${m.hash_label}: ${m.hash}`) : null,
      m.card ? h("a", { href: `#/models/${m.card}` }, "Model card →") : null]));
  }
  el.append(grid);
  el.append(h("section", { class: "card", style: "margin-top:16px" }, [h("div", { class: "row" }, [h("h2", { style: "margin:0" }, "Awaiting fresh data"), badge("PENDING", h)]),
    h("div", { class: "tw" }, h("table", {}, [h("thead", {}, h("tr", {}, ["Test", "Registered in", "Gate", "sha256"].map((t) => h("th", {}, t)))),
      h("tbody", {}, D.pending.map((p) => h("tr", {}, [h("td", {}, p.test), h("td", {}, p.registered_in), h("td", { class: "small" }, p.gate), h("td", { class: "hash" }, p.hash)])))]))]));
  el.append(h("details", { style: "margin-top:16px" }, [h("summary", {}, `Input files and their sha256 (${Object.keys(D.inputs_sha256).length})`),
    h("table", { class: "small" }, h("tbody", {}, Object.entries(D.inputs_sha256).map(([f, x]) => h("tr", {}, [h("td", {}, f), h("td", { class: "hash" }, x)]))))]));
}
