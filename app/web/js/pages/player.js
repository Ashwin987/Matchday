import { get } from "../api.js";
import * as F from "../format.js";
import { h, legend } from "../svg.js";
import { analyst, chip, combobox, countUp, fold, kitStyle, meta, metricLine, n1, numList, photoSlot, sectionTitle, tabs, view } from "../ui.js";
import { blocksView, mapsView, metricRow } from "./players.js";
import { renderHighlights } from "./highlights.js";
import { renderCard } from "./scouting.js";
import { marketLine } from "./transfer_room.js";

// PLAYER: tabs Overview / Highlights / At another club / Compare / Details.
const TABS = [["overview", "Overview"], ["highlights", "Highlights"], ["another", "At another club"], ["compare", "Compare"], ["details", "Details"]];

export function gameCard(P, M) {
  const col = M.clubs[String(P.team_id)];
  const c = P.card || {};
  const ovr = c.ovr == null ? "–" : String(Math.round(c.ovr));
  const range = c.ovr == null ? "" : `OVR ${ovr}, 90% range ${Math.round(c.ovr_lo90)} to ${Math.round(c.ovr_hi90)}`;
  return h("article", { class: "gamecard", style: kitStyle(col), "aria-label": `${P.name} game card` }, [
    h("div", { class: "top" }, [h("div", { class: "ovr", title: range, tabindex: c.ovr == null ? null : "0", "aria-label": range || "no rating" },
      [ovr, h("small", {}, analyst() && c.ovr != null ? `${Math.round(c.ovr_lo90)}–${Math.round(c.ovr_hi90)}` : "OVR")]),
    h("div", { class: "pos" }, [P.group || "", h("div", { class: "tiny muted", style: "font-weight:400;letter-spacing:0" }, P.season || "")])]),
    h("div", { class: "ph" }, photoSlot({ name: P.name, initials: P.initials, photo: P.photo, col, size: 92 })),
    h("div", { class: "name" }, P.name),
    h("div", { class: "row", style: "justify-content:center;margin-top:6px" }, [P.team ? chip(P.team, P.team_id, col) : null, P.age != null ? h("span", { class: "tag" }, `age ${P.age}`) : null]),
    c.blocks && c.blocks.length ? h("div", { class: "attrs", role: "list", "aria-label": "Area ratings (0-99 among regulars of his position)" }, c.blocks.map((b) =>
      h("div", { class: "attr", role: "listitem" }, [h("b", {}, String(Math.round(b.rating))), b.block, h("div", { class: "bar", "aria-hidden": "true" }, h("i", { style: `width:${Math.max(2, b.rating)}%` }))]))) : null,
    c.low_minutes ? h("p", { class: "tiny muted", style: "text-align:center" }, "under 900 minutes: rating is provisional") : null,
    P.market && P.market.status === "entered" ? h("div", { class: "mkt", style: "text-align:center" }, marketLine(P.market)) : null]);
}

// ---------------------------------------------------------------------------------------------- departure tool
async function departureTool(P) {
  const box = h("section", { class: "panel", "aria-labelledby": "dep-h" });
  const out = h("div", { "aria-live": "polite" });
  const V = await get(`/value?season=${encodeURIComponent(P.season)}&limit=1000`);
  const others = V.rows.filter((r) => r.player_id !== P.player_id).map((r) => ({ ...r, name: r.player_name, key: fold(r.player_name) }));
  let mode = "replacement", named = null;
  const run = async () => {
    const q = `/v3/departure?player=${P.player_id}&season=${encodeURIComponent(P.season)}&team_id=${P.team_id}` + (named ? `&replacement=${named.player_id}` : "");
    try {
      const D = await get(q);
      const s = D.sentences.find((x) => x.mode === (mode === "player" ? "named" : mode));
      if (!s) { out.replaceChildren(h("p", { class: "muted" }, "Pick a player above.")); return; }
      out.replaceChildren(h("p", { class: `callout${s.sign === "lose" ? "" : " risk"}`, style: "font-size:16px" }, s.scout),
        D.market ? h("p", { class: "tiny muted" }, D.market.scout) : "",
        analyst() && s.analyst.points !== undefined ? h("p", { class: "small" }, [`Points: ${F.interval(s.analyst.points, s.analyst.lo90, s.analyst.hi90)} · Minutes: ${F.minutes(s.analyst.minutes)} · Replacement: ${s.analyst.who_short}`, F.infoTip(D.k_note)]) : "",
        mode === "next" && analyst() && D.depth_chart ? h("p", { class: "tiny muted" }, `Depth chart, ${D.depth_chart.group} (value per 90 pulled toward the group average, 900 pseudo-minutes): ` + D.depth_chart.chart.map((t) => `${t.name} ${F.num(t.value_p90_shrunk, 3)}`).join(" > ")) : "");
    } catch (e) { out.replaceChildren(h("p", { class: "err" }, e.message)); }
  };
  const pickWrap = h("div", { hidden: true, style: "max-width:420px" }, combobox({ label: "Replacement player", items: others, placeholder: "Type a player",
    describe: (x) => `${x.team} · ${x.group}`, onPick: (x) => { named = x; run(); } }));
  const radios = h("fieldset", { class: "radios" }, [h("legend", {}, "Who plays his minutes instead?"),
    ...[["replacement", "A fringe player"], ["average", "An average regular"], ["next", "Next in the squad"], ["player", "Pick a player"]].map(([v, t]) =>
      h("label", {}, [h("input", { type: "radio", name: "dep", value: v, checked: v === mode, onchange: () => { mode = v; pickWrap.hidden = v !== "player"; run(); } }), t]))]);
  box.append(h("h2", { id: "dep-h", style: "margin-top:0" }, `What he's worth to ${P.team}`), radios, pickWrap, out);
  run();
  return box;
}

function riskReward(sec) {
  const it = sec.items[0];
  const g = it.gains, l = it.losses, mx = Math.max(g, l) || 1;
  const bars = h("div", { role: "img", "aria-label": `Value gained ${n1(g * 100)} vs value lost ${n1(l * 100)} per 90 (x100)` }, [
    h("div", { class: "duo" }, [h("span", {}, "Gains"), h("div", { class: "track" }, h("i", { style: `width:${(100 * g) / mx}%;background:var(--blue)` })), h("span", { class: "small" }, analyst() ? g.toFixed(3) : "")]),
    h("div", { class: "duo" }, [h("span", {}, "Losses"), h("div", { class: "track" }, h("i", { style: `width:${(100 * l) / mx}%;background:var(--orange)` })), h("span", { class: "small" }, analyst() ? l.toFixed(3) : "")])]);
  return h("section", { class: "panel" }, [h("h2", { style: "margin-top:0" }, sec.title), h("p", { class: "display", style: "font-size:24px;margin:4px 0;color:var(--gold)" }, it.word),
    bars, metricLine(it), legend([["var(--blue)", "value his actions added"], ["var(--orange)", "value his failed actions cost"]])]);
}

function sectionCard(sec) {
  return h("section", { class: "panel" }, [h("h2", { style: "margin-top:0" }, sec.title), sec.note ? h("p", { class: "small muted" }, sec.note) : null,
    ...sec.items.map(metricLine), analyst() && sec.analyst_note ? h("p", { class: "tiny muted" }, sec.analyst_note) : null,
    sec.turnovers ? h("p", { class: "tiny muted" }, `${sec.turnovers} turnovers in the season. Only "opponent reached final third" is reliable enough to read (split-half r 0.41).`) : null]);
}

async function overview(el, P, M) {
  if (!P.team) { el.append(h("p", { class: "muted" }, P.note || "No unit this season.")); return; }
  el.append(h("div", { class: "grid2", style: "align-items:start" }, [await departureTool(P),
    h("section", { class: "panel" }, [h("h2", { style: "margin-top:0" }, "Points above a fringe player"), h("p", { class: "display", style: "font-size:40px;margin:0" },
      countUp(h("span", { class: "pts" }), P.par.value, 1)), metricLine(P.par), marketLine(P.market),
    P.in_simulator ? h("p", { class: "small" }, h("a", { href: `#/hub` }, "Try him at another club in the simulator →")) : null])]));
  const secs = P.sections.map((s) => (s.id === "risk_reward" ? riskReward(s) : sectionCard(s)));
  if (secs.length) el.append(h("div", { class: "grid2", style: "margin-top:16px;align-items:start" }, secs));
  if (!analyst()) el.append(h("p", { class: "tiny muted", style: "margin-top:12px" }, "Scout view hides measures that repeat poorly from one half of a season to the other (reliability below 0.4). Switch to Analyst view to see them, with exact values and ranges."));
}

async function details(el, P) {
  let D;
  try { D = await get(`/v3/player/${P.player_id}/details?season=${encodeURIComponent(P.season)}&view=${view()}`); } catch (e) { el.append(h("p", { class: "muted" }, e.message)); return; }
  const A = analyst();
  const relab = (m) => ({ ...m, label: A ? m.label : m.plain || m.label });
  const blocks = { ...D, blocks: D.blocks.map((b) => ({ ...b, items: b.items.map(relab) })), shown_separately: D.shown_separately.map(relab) };
  el.append(h("section", { class: "panel" }, [h("h2", { style: "margin-top:0" }, `${D.compared_with} panel · ${D.season}`),
    h("p", { class: "small muted" }, A ? `${D.peers} peers (900+ minutes) · positions v2.1 templates · ${D.models_note}` : `Percentile among ${D.peers} regulars of his position (higher bar = more). Measures that repeat poorly are hidden in Scout view.`),
    D.relevance_note ? h("p", { class: "small" }, D.relevance_note) : null,
    legend([["var(--good)", "higher is good"], ["var(--bad)", "higher is a risk"], ["var(--neutral)", "neutral"]].concat(A ? [["var(--faint)", "◆ reliability (x 100)"]] : [])),
    blocksView(blocks),
    h("details", { class: "drawer" }, [h("summary", {}, `More measures (${D.more.length})`), h("div", { class: "blocks" }, D.more.map((m) => metricRow(relab(m), { showRel: A })))])]));
  el.append(h("div", { style: "margin-top:16px" }, mapsView(D)));
  if (A) el.append(h("p", { class: "small" }, h("a", { href: `#/players/${P.player_id}?season=${D.season}` }, "Full v2 player page (risk profile, turnover danger, value by family) →")));
}

async function compareTab(el, P, M, params) {
  const all = (await get(`/value?season=${encodeURIComponent(P.season)}&limit=1000`)).rows.filter((r) => r.player_id !== P.player_id)
    .map((r) => ({ ...r, name: r.player_name, key: fold(r.player_name) }));
  const other = +params.get("b") || (all.find((r) => r.group === P.group) || all[0]).player_id;
  const holder = h("div");
  const show = async (bid) => {
    const B = await get(`/v3/player/${bid}?season=${encodeURIComponent(P.season)}&view=${view()}`);
    const row = (lab, a, b) => h("tr", {}, [h("th", { scope: "row" }, lab), h("td", { class: "num" }, a), h("td", { class: "num" }, b)]);
    const it = (X, sid, key) => { const s = (X.sections || []).find((z) => z.id === sid); const i = s && s.items.find((z) => z.key === key); return i ? i.value : null; };
    holder.replaceChildren(h("div", { class: "grid2", style: "align-items:start" }, [gameCard(P, M), gameCard(B, M)]),
      h("section", { class: "panel", style: "margin-top:16px" }, h("div", { class: "tw" }, h("table", {}, [h("thead", {}, h("tr", {}, [h("th", {}, ""), h("th", { class: "num" }, P.name), h("th", { class: "num" }, B.name)])),
        h("tbody", {}, [row("Points above a fringe player", n1(P.par.value), B.par ? n1(B.par.value) : "–"),
          row("…per 38 matches", n1(P.par.analyst.PAR_per38), B.par ? n1(B.par.analyst.PAR_per38) : "–"),
          row("Reward per unit of risk", n1(it(P, "risk_reward", "risk_ratio")), n1(it(B, "risk_reward", "risk_ratio"))),
          row("Promising attacks ended per 90", n1(it(P, "promising", "ended_p90")), n1(it(B, "promising", "ended_p90"))),
          row("Chance quality (npxG per 90)", n1(it(P, "npxg", "npxg_p90")), n1(it(B, "npxg", "npxg_p90")))])]))),
      h("p", { class: "small" }, h("a", { href: `#/compare?a=${P.player_id}&b=${bid}&season=${P.season}` }, "Full comparison with position panels →")));
  };
  el.append(h("div", { style: "max-width:420px" }, combobox({ label: "Compare with", items: all, placeholder: "Type a player", describe: (x) => `${x.team} · ${x.group}`,
    onPick: (x) => { history.replaceState(null, "", `/player/${P.player_id}/compare?season=${P.season}&b=${x.player_id}`); show(x.player_id); } })), holder);
  await show(other);
}

async function landing(el) {
  const M = await meta();
  const V = await get("/value?season=2025-26&limit=24");
  el.append(h("div", { class: "kicker" }, "Players"), h("h1", {}, "Find a player"),
    h("p", { class: "muted" }, "Use the search at the top (accent-insensitive: try 'odegaard'), or start from the most valuable players of 2025-26."),
    h("p", {}, h("a", { href: "#/cards", class: "btn-gold", style: "display:inline-block;padding:8px 14px;border-radius:10px" }, "Browse game cards for every player →")),
    sectionTitle("2025-26", "Most valuable to their club"),
    h("div", { class: "tiles" }, V.rows.map((r) => h("a", { class: "tile", href: `#/player/${r.player_id}`, style: kitStyle(M.clubs[String(r.team_id)]) }, [
      h("div", { class: "band", "aria-hidden": "true" }), h("div", { class: "in row" }, [photoSlot({ name: r.player_name, initials: null, photo: null, col: M.clubs[String(r.team_id)], size: 38 }),
        h("div", {}, [h("strong", {}, r.player_name), h("div", { class: "tiny muted" }, `${r.team} · ${M.group_noun[r.group]}`)]),
        h("span", { class: "pts", style: "margin-left:auto;font-size:20px" }, n1(r.PAR))])]))));
}

export async function render(el, [pid, tab = "overview"], params) {
  if (!pid) return landing(el);
  const M = await meta();
  const season = params.get("season") || undefined;
  const P = await get(`/v3/player/${pid}?view=${view()}${season ? `&season=${encodeURIComponent(season)}` : ""}`);
  const col = M.clubs[String(P.team_id)];
  // header: game card + summary
  const ssel = P.seasons.length > 1 ? h("label", { class: "small muted" }, ["Season ", h("select", { "aria-label": "Season", onchange: (e) => (location.hash = `#/player/${pid}/${tab}?season=${e.target.value}`) },
    P.seasons.map((s) => h("option", { value: s, selected: s === P.season }, s === "2026-27" ? "2026-27 (rounds 1-10)" : s)))]) : null;
  const c = P.card || {};
  el.append(h("div", { class: "phead" }, [gameCard(P, M), h("div", {}, [
    h("div", { class: "kicker" }, P.noun ? `${P.noun} · ${P.team}` : "Player"), h("h1", {}, P.name),
    P.status_flag ? h("p", { class: "small" }, [h("span", { class: `tag${P.status_flag.excluded ? " risk" : ""}` }, P.status_flag.text), " ", h("span", { class: "muted" }, P.status_flag.detail)]) : null,
    c.summary ? h("p", { class: "summary" }, c.summary) : null,
    c.ovr_scout ? h("p", { class: "muted" }, c.ovr_scout) : null,
    analyst() && c.summary_analyst ? h("details", { class: "small muted" }, [h("summary", {}, `Summary rule: ${c.summary_template}`), numList(c.summary_analyst)]) : null,
    h("div", { class: "controls" }, [ssel, P.team ? chip(P.team, P.team_id, col) : null])])]));
  const panel = h("div", { id: "tabpanel", role: "tabpanel", tabindex: "0" });
  let stopFn = null;
  const show = async (t, keyboard = false) => {
    if (stopFn) { try { stopFn(); } catch (e) { /* ignore */ } stopFn = null; }
    tl.querySelectorAll("[role=tab]").forEach((b) => { const on = b.id === `tab-${t}`; b.setAttribute("aria-selected", String(on)); b.tabIndex = on ? 0 : -1; });
    panel.setAttribute("aria-labelledby", `tab-${t}`);
    history.replaceState(null, "", `/player/${pid}/${t}?season=${P.season || ""}`);
    panel.replaceChildren(h("p", { class: "muted" }, "Loading…"));
    const node = h("div");
    try {
      if (t === "overview") await overview(node, P, M);
      else if (t === "highlights") stopFn = await renderHighlights(node, +pid, P.season || "2025-26", params.get("option"), params.get("pen") === "1", `#/player/${pid}/highlights`);
      else if (t === "another") {
        try { renderCard(node, await get(`/players/${pid}/scouting`)); node.prepend(h("p", { class: "callout" }, "His level (the forecast) is the same at every club; what changes is his job and his share of the ball.")); }
        catch (e) { node.append(h("p", { class: "muted" }, "No scouting card: it needs a 900-minute unit in 2025-26 or 2026-27 rounds 1-10.")); }
      } else if (t === "compare") await compareTab(node, P, M, params);
      else await details(node, P);
      panel.replaceChildren(node);
    } catch (e) { panel.replaceChildren(h("p", { class: "err" }, e.message)); }
    if (!keyboard) { /* keep focus where it was */ }
  };
  const tl = tabs(TABS, tab, (t, kb) => show(t, kb), "Player sections");
  el.append(tl, panel);
  await show(TABS.some(([t]) => t === tab) ? tab : "overview");
  return () => { if (stopFn) stopFn(); };
}
