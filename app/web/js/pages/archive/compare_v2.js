// ARCHIVED in v3.4 (L1): the v2 compare page (area ratings and v2 position panels). Not loaded by the app; /compare redirects to the player Compare tab.
import { get } from "../api.js";
import { h, figure, intervals, pctBars, legend, CAT, fmt, sgn } from "../svg.js";
import { searchBox, metricRow } from "./players.js";
import { riskColor } from "./findings.js";

async function idByName(name) { const r = await get(`/players?search=${encodeURIComponent(name)}&limit=1`); return r.results[0]?.player_id; }

export async function render(el, _r, params) {
  const a = params.get("a") || await idByName("Bruno Fernandes"), b = params.get("b") || await idByName("Florian Wirtz");
  const season = params.get("season") || "2025-26";
  el.append(h("h1", {}, "Compare"));
  const go = (x, y, s) => (location.hash = `#/compare?a=${x}&b=${y}&season=${s}`);
  const sA = searchBox((r) => go(r.player_id, b, season), "Replace player A"), sB = searchBox((r) => go(a, r.player_id, season), "Replace player B");
  const ssel = h("select", { "aria-label": "Season", onchange: (e) => go(a, b, e.target.value) }, ["2024-25", "2025-26", "2026-27"].map((x) => h("option", { value: x, selected: x === season }, x)));
  el.append(h("div", { class: "grid2" }, [h("div", { class: "card" }, [sA.box, sA.list]), h("div", { class: "card" }, [sB.box, sB.list])]), h("div", { class: "controls" }, [h("label", {}, "Season "), ssel]));
  const D = await get(`/compare?a=${a}&b=${b}&season=${season}`);
  const [A, B] = D.players;
  const unitRow = (p, c) => p.unit ? { label: p.name, value: p.unit.value_p90, ci: [p.unit.value_lo, p.unit.value_hi], color: c } : null;
  const vr = [unitRow(A, CAT[0]), unitRow(B, CAT[1])].filter(Boolean);
  el.append(h("section", { class: "card" }, vr.length ? figure(`Value per 90, ${season}`, "rating value per 90 (pv-v1.2), 90% interval",
    vr.length === 2 && (vr[0].ci[1] < vr[1].ci[0] || vr[1].ci[1] < vr[0].ci[0]) ? "The intervals do not overlap: the model separates the two players on overall value."
      : "Overlapping intervals mean the model cannot separate the two players on overall value.", intervals(vr, { left: 170, zero: false })) : h("p", {}, "Neither player has a unit this season.")));
  const fams = A.unit && B.unit ? Object.keys(A.unit.families_p90).filter((k) => k !== "keeper") : [];
  if (fams.length) {
    const rows = fams.flatMap((k) => [{ label: `${k.replace("_", " ")} · ${A.name.split(" ").pop()}`, value: A.unit.families_p90[k], color: CAT[0] },
      { label: `${k.replace("_", " ")} · ${B.name.split(" ").pop()}`, value: B.unit.families_p90[k], color: CAT[1] }]);
    el.append(h("section", { class: "card", style: "margin-top:16px" }, figure("Value by action family", "rating value per 90",
      "Where each player's value comes from; the families add up to the total.", intervals(rows, { left: 200 }), legend([[CAT[0], A.name], [CAT[1], B.name]]))));
  }
  const cols = [A, B].map((p, i) => {
    const kids = [h("h2", { style: "margin-top:0" }, [h("a", { href: `#/players/${p.player_id}` }, p.name)])];
    if (p.unit) {
      const r = p.unit.role;
      kids.push(h("p", { class: "small muted" }, `${p.unit.team} · ${Math.round(p.unit.minutes)} min · ${r ? `role ${r.role} (membership ${fmt(r.membership, 2)})` : "no role unit"}${r && r.role_position_flag ? " · role differs from listed position" : ""}`));
      kids.push(h("p", { class: "small" }, `PCOE per 100: ${p.unit.pcoe ? sgn(p.unit.pcoe.pcoe_per100, 2) : "–"} · npxG+xA per 90: ${p.unit.xg ? fmt(p.unit.xg.npxg_xa_p90, 2) : "–"}`));
    }
    if (p.scouting_risk) kids.push(figure("Risk (current data)", "percentile among same-role players", "Green = good-high, red = risky-high, grey = neutral.",
      pctBars(p.scouting_risk.map((r) => ({ label: r.label.split(":")[0], pct: r.percentile, value: r.value, color: riskColor(r.metric) })), { left: 210 })));
    if (p.forecast) kids.push(h("p", { class: "small" }, `M0 forecast: ${fmt(p.forecast.value)} [${fmt(p.forecast.lo90)}, ${fmt(p.forecast.hi90)}] rating value per 90`));
    return h("section", { class: "card" }, kids);
  });
  el.append(h("div", { class: "grid2", style: "margin-top:16px" }, cols));
  // position panels (templates v2.1): same group -> the group panel side by side; cross group -> shared metrics only
  const pc = D.position_compare;
  if (pc && A.position && B.position) {
    const sec = h("section", { class: "card", style: "margin-top:16px" }, [h("h2", { style: "margin-top:0" }, `Position panels (${season})`),
      h("p", { class: "muted small" }, pc.note)]);
    const panel = (P, only) => {
      const box = h("div", {}, [h("h3", {}, `${P.name} · ${P.group}${P.hybrid ? ` (hybrid with ${P.second_group})` : ""}`)]);
      for (const b of P.blocks) {
        const items = only ? b.items.filter((i) => only.includes(i.metric)) : b.items;
        if (!items.length) continue;
        box.append(h("h3", { class: "blockh" }, b.block));
        items.forEach((m) => box.append(metricRow(m)));
      }
      return box;
    };
    const only = pc.mode === "cross group" ? pc.shared : null;
    if (only && !only.length) sec.append(h("p", {}, "The two templates share no metric."));
    else sec.append(h("div", { class: "grid2" }, [panel(A.position, only), panel(B.position, only)]));
    el.append(sec);
  }
}
