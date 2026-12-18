import { get } from "../api.js";
import * as F from "../format.js";
import { h, legend } from "../svg.js";
import { ci } from "../chart_interact.js";
import { CARD_LINE, analyst, chip, combobox, countUp, fold, keyAttrs, kitStyle, meta, metricLine, n1, numList, photoSlot, sectionTitle, tabs, verdictChip, view } from "../ui.js";
import { blocksView, mapsView, metricRow } from "./players.js";
import { renderHighlights } from "./highlights.js";
import { allMeasures, comparePicker, onballLine, ovrNote, playersTable, profilePanel } from "./profile.js";
import { whySection } from "./shortlist.js";
import { playerShots } from "./shots.js";
import { clubPanels, forBlocks } from "./another.js";
import { finishingPanel, lowblockPanel, pressurePanel, setPiecesTab, tacticFitSection, v6player } from "./v6.js";
const nn = (...xs) => xs.flat().filter((x) => x !== null && x !== undefined && x !== false && x !== "");   // DOM replaceChildren(null) would print "null"

// PLAYER: tabs Overview / Contract / Highlights / At another club / Compare / All measures / Set pieces (v3.3; Contract v4.2; Set pieces v6).
const TABS = [["overview", "Overview"], ["contract", "Contract"], ["highlights", "Highlights"], ["another", "At another club"], ["compare", "Compare"], ["details", "All measures"], ["setpieces", "Set pieces"]];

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
    keyAttrs(c.blocks, P),
    c.ovr != null ? h("p", { class: "tiny muted", style: "text-align:center;margin:8px 0 0" }, CARD_LINE) : null,
    c.ovr != null && c.coverage ? h("p", { class: "tiny", style: "text-align:center;margin:4px 0 0", "data-ovr": "coverage" }, `OVR ${c.coverage}.`) : null,   // v5 amendment 1
    c.ovr == null && c.no_rating ? h("p", { class: "tiny", style: "text-align:center;margin:8px 0 0", "data-ovr": "no-rating" }, c.no_rating) : null,
    c.low_minutes ? h("p", { class: "tiny muted", style: "text-align:center" }, "under 900 minutes: rating is provisional") : null,
    c.small_pool_text ? h("p", { class: "tiny muted", style: "text-align:center" }, c.small_pool_text) : null]);   // v4.2: value, contract, wage -> Contract tab
}

// ---------------------------------------------------------------------------------------------- departure tool (v3.3: one shared state)
// The radios and the "Pick a player" box drive BOTH panels: the left callout and the right "Points above ..." panel show the same number.
const BASE = { replacement: "a fringe player", average: "an average regular" };
export function baselineLabel(mode, s) {
  if (mode === "replacement") return "vs a fringe player (league standard)";
  if (mode === "average") return "vs an average regular";
  return s && s.analyst && s.analyst.who_short ? `vs ${s.analyst.who_short}` : "vs the player you pick";
}
async function departureTool(P, onState) {
  const box = h("section", { class: "panel", "aria-labelledby": "dep-h" });
  const out = h("div", { "aria-live": "polite" });
  const V = await get(`/value?season=${encodeURIComponent(P.season)}&limit=1000`);
  const others = V.rows.filter((r) => r.player_id !== P.player_id).map((r) => ({ ...r, name: r.player_name, key: fold(r.player_name) }));
  const st = { mode: "replacement", named: null };
  const run = async () => {
    const q = `/v3/departure?player=${P.player_id}&season=${encodeURIComponent(P.season)}&team_id=${P.team_id}` + (st.named && st.mode === "player" ? `&replacement=${st.named.player_id}` : "");
    try {
      const D = await get(q);
      const s = D.sentences.find((x) => x.mode === (st.mode === "player" ? "named" : st.mode));
      if (!s) { out.replaceChildren(...nn(h("p", { class: "muted" }, "Pick a player above."))); onState(null, D, st); return; }
      out.replaceChildren(...nn(h("p", { class: `callout${s.sign === "lose" ? "" : " risk"}`, style: "font-size:16px" }, s.scout),
        analyst() && s.analyst.points !== undefined ? h("p", { class: "small" }, [`Points: ${F.interval(s.analyst.points, s.analyst.lo90, s.analyst.hi90)} · Minutes: ${F.minutes(s.analyst.minutes)} · Replacement: ${s.analyst.who_short}`, F.infoTip(D.k_note)]) : null,
        st.mode === "next" && analyst() && D.depth_chart ? h("p", { class: "tiny muted" }, `Depth chart, ${D.depth_chart.group} (value per 90 pulled toward the group average, 900 pseudo-minutes): ` + D.depth_chart.chart.map((t) => `${t.name} ${F.num(t.value_p90_shrunk, 3)}`).join(" > ")) : null));
      onState(s, D, st);
    } catch (e) { out.replaceChildren(...nn(h("p", { class: "err" }, e.message))); }
  };
  const pickWrap = h("div", { hidden: true, style: "max-width:420px" }, combobox({ label: "Replacement player", items: others, placeholder: "Type a player",
    describe: (x) => `${x.team} · ${x.group}`, onPick: (x) => { st.named = x; run(); } }));
  const radios = h("fieldset", { class: "radios" }, [h("legend", {}, "Who plays his minutes instead?"),
    ...[["replacement", "A fringe player (league standard)"], ["average", "An average regular"], ["next", "Next in the squad"], ["player", "Pick a player"]].map(([v, t]) =>
      h("label", {}, [h("input", { type: "radio", name: "dep", value: v, checked: v === st.mode, onchange: () => { st.mode = v; pickWrap.hidden = v !== "player"; run(); } }), t]))]);
  box.append(...nn(h("h2", { id: "dep-h", style: "margin-top:0" }, `What he's worth to ${P.team}`), radios, pickWrap, out));
  await run();
  return box;
}

function paintPoints(right, P, s, D, st) {
  if (!s || s.analyst.points === undefined) {
    right.replaceChildren(...nn(h("h2", { style: "margin-top:0" }, "Points above the player you pick"), h("p", { class: "muted" }, st && st.mode === "next" && s ? s.scout : "Pick a player on the left.")));
    return;
  }
  const a = s.analyst;
  const who = BASE[st.mode] || a.who_short;
  right.replaceChildren(...nn(h("h2", { style: "margin-top:0" }, `Points above ${who}`),
    h("p", { class: "display", style: "font-size:40px;margin:0" }, [h("span", { class: "pts" }, `${a.points >= 0 ? "" : "−"}${Math.abs(a.points).toFixed(1)}`)]),
    h("p", { class: "small" }, [h("span", { class: "tag" }, baselineLabel(st.mode, s)), ` ${F.likely(a.lo90, a.hi90)} · over his ${F.minutes(a.minutes)} minutes for ${P.team}, ${P.season}`]),
    h("p", { class: "small" }, s.scout),
    P.in_simulator ? h("p", { class: "small" }, h("a", { href: `/player/${P.player_id}/another?season=${P.season}` }, "What he would add at each club →")) : null));
}
function riskReward(sec, P = {}) {
  const it = sec.items[0];
  const g = it.gains, l = it.losses, mx = Math.max(g, l) || 1;
  const tipOf = (what, v, ser) => ci({ t: `${P.name || ""}: ${what}`, s: [P.team, P.season].filter(Boolean).join(", "), r: [[`${what} per 90 (x100)`, n1(v * 100)], ["Balance", it.word]],
    n: `exact ${v.toFixed(4)} per 90` });
  const bars = h("div", { "data-chart": "risk-reward", "aria-label": `Value gained ${n1(g * 100)} vs value lost ${n1(l * 100)} per 90 (x100)` }, [
    h("div", { class: "duo" }, [h("span", {}, "Gains"), h("div", { class: "track", "data-series": "gains", "data-ci": tipOf("Value his actions added", g) }, h("i", { style: `width:${(100 * g) / mx}%;background:var(--blue)` })), h("span", { class: "small" }, analyst() ? g.toFixed(3) : "")]),
    h("div", { class: "duo" }, [h("span", {}, "Losses"), h("div", { class: "track", "data-series": "losses", "data-ci": tipOf("Value his failed actions cost", l) }, h("i", { style: `width:${(100 * l) / mx}%;background:var(--orange)` })), h("span", { class: "small" }, analyst() ? l.toFixed(3) : "")])]);
  return h("section", { class: "panel", "data-fig": "risk-reward" }, [h("h2", { style: "margin-top:0" }, sec.title), h("div", { class: "unit scope", "data-scope": "1" }, `${P.team || ""}, ${P.season || ""}: per 90 minutes`),
    h("p", { class: "display", style: "font-size:24px;margin:4px 0;color:var(--gold)" }, it.word),
    bars, metricLine(it), legend([["var(--blue)", "value his actions added", "gains"], ["var(--orange)", "value his failed actions cost", "losses"]])]);
}

function sectionCard(sec) {
  return h("section", { class: "panel" }, [h("h2", { style: "margin-top:0" }, sec.title), sec.note ? h("p", { class: "small muted" }, sec.note) : null,
    ...sec.items.map(metricLine), analyst() && sec.analyst_note ? h("p", { class: "tiny muted" }, sec.analyst_note) : null,
    sec.turnovers ? h("p", { class: "tiny muted" }, `${sec.turnovers} turnovers in the season. Only "opponent reached final third" is reliable enough to read (split-half r 0.41).`) : null]);
}

async function overview(el, P, M) {
  if (!P.team) { el.append(...nn(h("p", { class: "muted" }, P.note || "No unit this season."))); return; }
  const right = h("section", { class: "panel", "aria-live": "polite", "aria-label": "Points above the chosen replacement" });
  const dep = await departureTool(P, (s, D, st) => paintPoints(right, P, s, D, st));
  el.append(...nn(h("div", { class: "grid2", style: "align-items:start" }, [dep, right])));
  try {
    const Pr = await get(`/v33/profile/${P.player_id}?season=${encodeURIComponent(P.season)}`);
    el.append(...nn(onballLine(Pr), h("div", { style: "margin-top:16px" }, profilePanel(Pr))));
  } catch (e) { /* no position unit: no profile panel */ }
  const secs = P.sections.map((s) => (s.id === "risk_reward" ? riskReward(s, P) : sectionCard(s)));
  if (secs.length) el.append(...nn(h("div", { class: "grid2", style: "margin-top:16px;align-items:start" }, secs)));
  try { const V = await v6player(P.player_id, P.season); el.append(...nn(finishingPanel(V), pressurePanel(V), lowblockPanel(V))); } catch (e) { /* no v6 data */ }   // v6
  try { await playerShots(el, P.player_id, P.season); } catch (e) { /* no v6.5 data */ }   // v6.5: Shots panel (every player with 1+ non-penalty shot)
  if (!analyst()) el.append(...nn(h("p", { class: "tiny muted", style: "margin-top:12px" }, "Scout view hides measures that repeat poorly from one half of a season to the other (reliability below 0.4). Switch to Analyst view to see them, with exact values and ranges.")));
  if (analyst()) { try { el.append(...nn(gameStatePanel(await get(`/v4/player-gs/${P.player_id}?season=${encodeURIComponent(P.season)}`)))); } catch (e) { /* no v4 data */ } }
}

// v4 Part F (exploratory, Analyst view only): his numbers by his team's game state, raw vs game-state-adjusted per 90.
function gameStatePanel(G) {
  const u = (G.units || [])[0];
  const box = h("section", { class: "panel", style: "margin-top:16px", "aria-label": "Game-state view" }, [
    h("div", { class: "row" }, [h("h2", { style: "margin:0" }, "Game-state view"), verdictChip("EXPLORATORY", "Exploratory")])]);
  if (!u) { box.append(h("p", { class: "small muted" }, `Shown for players with ${G.min_minutes}+ minutes for one club in the season.`)); return box; }
  const fx = (v, k) => (v === null || v === undefined ? "–" : Number(v).toFixed(k === "risky_passes_p90" || k === "shots_p90" ? 2 : 3));
  const keys = Object.keys(G.labels);
  box.append(h("p", { class: "small" }, `${u.team}, ${u.season}: ${Math.round(u.minutes).toLocaleString("en-GB")} minutes, of which winning ${Math.round(u.minutes_leading)} (${Math.round(100 * u.share_leading)}%), drawing ${Math.round(u.minutes_drawing)} (${Math.round(100 * u.share_drawing)}%), losing ${Math.round(u.minutes_trailing)} (${Math.round(100 * u.share_trailing)}%). Small minutes in a state mean noisy numbers.`),
    h("div", { class: "tw" }, h("table", { class: "small", style: "width:100%" }, [h("thead", {}, h("tr", {}, ["", "Winning", "Drawing", "Losing", "Raw per 90 (90% range)", "Game-state-adjusted (90% range)"].map((x) => h("th", { style: "text-align:left" }, x)))),
      h("tbody", {}, keys.map((k) => h("tr", {}, [h("td", {}, G.labels[k]), h("td", {}, fx(u[`${k}_leading`], k)), h("td", {}, fx(u[`${k}_drawing`], k)), h("td", {}, fx(u[`${k}_trailing`], k)),
        h("td", {}, `${fx(u[`${k}_raw`], k)} (${fx(u[`${k}_raw_lo90`], k)} to ${fx(u[`${k}_raw_hi90`], k)})`),
        h("td", {}, `${fx(u[`${k}_adj`], k)} (${fx(u[`${k}_adj_lo90`], k)} to ${fx(u[`${k}_adj_hi90`], k)})`)])))])),   // v6.8: scrolls inside .tw on phones
    u.fdr_text ? h("p", { class: "small" }, u.fdr_text) : "",
    G.fdr ? h("p", { class: "tiny muted" }, `${G.fdr.headline} Shifts were checked across all ${G.fdr.units_tested} player-seasons with a false-discovery-rate correction (10%, added after the v4 results).`) : "",
    h("p", { class: "tiny muted" }, "Adjusted = his per-90 numbers in each state and 15-minute window, reweighted to the league-average time spent winning, drawing and losing. Exploratory: no test; PAR, OVR, cards and summaries do not use it."));
  return box;
}

// v4.2: Contract tab (moved off the game card and the Overview): value, contract, wage, total cost, value for money, status.
async function contractTab(el, P) {
  const C = await get(`/v42/contract/${P.player_id}`);
  const row = (label, item, extra = null) => h("tr", {}, [h("th", { scope: "row", style: "text-align:left;width:34%" }, label),
    h("td", {}, [item.available === false ? h("span", { class: "muted" }, item.line) : item.line, extra ? h("div", { class: "tiny muted" }, extra) : ""])]);
  el.append(...nn(h("section", { class: "panel", "aria-label": "Contract" }, [h("h2", { style: "margin-top:0" }, "Contract and cost"),
    C.status ? h("p", {}, [h("span", { class: `tag${C.status.excluded ? " risk" : ""}` }, C.status.text), C.status.detail ? ` ${C.status.detail}` : ""]) : "",
    h("table", { class: "small", style: "width:100%" }, h("tbody", {}, [
      row("Estimated value", C.value),
      row("Contract", C.contract),
      row("Estimated wage", C.wage),
      row("Total one-season cost", C.total_cost),
      row("Value for money", C.value_for_money, C.value_for_money.fee_only_line || null)])),
    h("p", { class: "tiny muted" }, C.sources_note)])));
}

async function details(el, P) {
  try { await allMeasures(el, P.player_id, P.season); } catch (e) { el.append(...nn(h("p", { class: "muted" }, e.message))); return; }
  try {
    const D = await get(`/v3/player/${P.player_id}/details?season=${encodeURIComponent(P.season)}&view=${view()}`);
    el.append(...nn(h("details", { class: "drawer", style: "margin-top:16px" }, [h("summary", {}, "Maps: where he acts"), mapsView(D)])));
  } catch (e) { /* no maps */ }

}

async function compareTab(el, P, M, params) {
  await comparePicker(el, P, params);
}

async function landing(el, params) {
  el.append(...nn(h("div", { class: "kicker" }, "Players"), h("h1", {}, "Players"),
    h("p", { class: "muted" }, "Every player of a position, with the measures that matter for it. Click a column to sort; click a row to open the player. Or use the search at the top (accent-insensitive: try 'odegaard').")));
  await playersTable(el, params);
}

export async function render(el, [pid, tab = "overview"], params) {
  if (!pid) return landing(el, params);
  const M = await meta();
  const season = params.get("season") || undefined;
  const forId = /^\d+$/.test(params.get("for") || "") ? params.get("for") : null;
  const from = params.get("from") === "shortlist" ? "shortlist" : params.get("from") === "club" ? "club" : null;
  const P = await get(`/v3/player/${pid}?view=${view()}${season ? `&season=${encodeURIComponent(season)}` : ""}`);
  const col = M.clubs[String(P.team_id)];
  // header: game card + summary
  const ssel = P.seasons.length > 1 ? h("label", { class: "small muted" }, ["Season ", h("select", { "aria-label": "Season", onchange: (e) => (location.hash = `#/player/${pid}/${tab}?season=${e.target.value}`) },
    P.seasons.map((s) => h("option", { value: s, selected: s === P.season }, s === "2026-27" ? "2026-27 (rounds 1-10)" : s)))]) : null;
  const c = P.card || {};
  let Pr0 = null;
  try { Pr0 = await get(`/v33/profile/${pid}?season=${encodeURIComponent(P.season || "")}`); } catch (e) { Pr0 = null; }
  el.append(...nn(h("div", { class: "phead" }, [gameCard(P, M), h("div", {}, [
    h("div", { class: "kicker" }, P.noun ? `${P.noun} · ${P.team}` : "Player"), h("h1", {}, P.name),
    P.status_flag ? h("p", { class: "small" }, [h("span", { class: `tag${P.status_flag.excluded ? " risk" : ""}` }, P.status_flag.text), " ", h("span", { class: "muted" }, P.status_flag.detail)]) : null,
    c.summary ? h("p", { class: "summary" }, c.summary) : null,
    c.ovr_scout ? h("p", { class: "muted" }, c.ovr_scout) : null,
    Pr0 ? ovrNote(Pr0) : null,
    analyst() && c.summary_analyst ? h("details", { class: "small muted" }, [h("summary", {}, `Summary rule: ${String(c.summary_template || "").replace(/_/g, " ")}`), numList(c.summary_analyst)]) : null,
    h("div", { class: "controls" }, [ssel, P.team ? chip(P.team, P.team_id, col) : null])])])));
  const panel = h("div", { id: "tabpanel", role: "tabpanel", tabindex: "0" });
  let stopFn = null;
  let clubOpen = /^\d+$/.test(params.get("club") || "") ? params.get("club") : null;   // v6.7: the open club row on "At another club"
  let cur = tab;
  const pageUrl = (t) => `/player/${pid}/${t}?season=${P.season || ""}${forId ? `&for=${forId}${from ? `&from=${from}` : ""}` : ""}${t === "another" && clubOpen ? `&club=${clubOpen}` : ""}`;
  const show = async (t, keyboard = false) => {
    if (stopFn) { try { stopFn(); } catch (e) { /* ignore */ } stopFn = null; }
    tl.querySelectorAll("[role=tab]").forEach((b) => { const on = b.id === `tab-${t}`; b.setAttribute("aria-selected", String(on)); b.tabIndex = on ? 0 : -1; });
    panel.setAttribute("aria-labelledby", `tab-${t}`);
    cur = t;
    history.replaceState(null, "", pageUrl(t));   // v6.4: keep ?for=; v6.7: keep ?club= on "At another club"
    panel.replaceChildren(...nn(h("p", { class: "muted" }, "Loading…")));
    const node = h("div");
    try {
      if (t === "overview") {
        if (forId) node.append(await whySection(P, forId, from));      // v6.4: "Why he's recommended for <Club>", only when opened with ?for=
        if (forId) { const fb = await forBlocks(P, forId); if (fb) node.append(fb); }   // v6.7: "How <Club> play" and "Would his style suit it?"
        await overview(node, P, M);
      }
      else if (t === "contract") await contractTab(node, P);
      else if (t === "highlights") stopFn = await renderHighlights(node, +pid, P.season || "2025-26", params.get("option"), params.get("pen") === "1", `#/player/${pid}/highlights`);
      else if (t === "another") {
        await clubPanels(node, P, M, new URLSearchParams(clubOpen ? `club=${clubOpen}` : ""), (tid) => { clubOpen = tid; if (cur === "another") history.replaceState(null, "", pageUrl("another")); });   // v6.7
        node.append(...nn(h("p", { class: "small" }, [h("a", { href: `/hub?player=${pid}` }, "Try him in the simulator →"), " ", h("a", { href: `/scouting/${pid}` }, "Job and share of the ball at each club (v2) →")])));
        try { await tacticFitSection(node, +pid, P.season); } catch (e) { /* no v6 data */ }   // v6
      } else if (t === "compare") await compareTab(node, P, M, params);
      else if (t === "setpieces") await setPiecesTab(node, P);
      else await details(node, P);
      panel.replaceChildren(...nn(node));
    } catch (e) { panel.replaceChildren(...nn(h("p", { class: "err" }, e.message))); }
    if (!keyboard) { /* keep focus where it was */ }
  };
  const tl = tabs(TABS, tab, (t, kb) => show(t, kb), "Player sections");
  el.append(...nn(tl, panel));
  await show(TABS.some(([t]) => t === tab) ? tab : "overview");
  return () => { if (stopFn) stopFn(); };
}
