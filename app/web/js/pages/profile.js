import { get } from "../api.js";
import { h } from "../svg.js";
import { ci } from "../chart_interact.js";
import { analyst, chip, combobox, fold, kitStyle, meta } from "../ui.js";
const nn = (...xs) => xs.flat().filter((x) => x !== null && x !== undefined && x !== false && x !== "");   // DOM replaceChildren(null) would print "null"

// App v3.3: position profiles (Overview panel, "All measures" tab), position-based compare and the players table.
// Every number comes from /api/v33/* (app/v33.py). Labels come from the one label map (app/content/metric_labels.json) via the server.
// Bars: percentile among the same position group, same season, 900+ minutes; "higher is bad" measures are flipped so a long bar is good;
// context measures are grey (no good/bad colour).

const go = (href) => { history.pushState(null, "", href); dispatchEvent(new PopStateEvent("popstate")); };
const relText = (m) => (analyst() ? (m.reliability == null ? "reliability not measured" : `reliability ${m.reliability.toFixed(2)}`) : m.reliability_word);

// v6.3: with a ctx ({name, team, season, href, pool}) the bar is an interactive chart mark (tooltip, click-through)
export function pbar(m, { label = true, ctx = null } = {}) {
  if (m.bar == null) return h("span", { class: "tiny muted" }, "no percentile");
  const cls = m.context ? "ctx" : m.bar >= 66 ? "hi" : m.bar <= 33 ? "lo" : "mid";
  const txt = m.context ? `${Math.round(m.percentile)}th percentile (context)` : `${Math.round(m.bar)}${m.flipped ? " (flipped)" : ""}`;
  const tip = ctx ? { "data-ci": ci({ t: ctx.name ? `${ctx.name}: ${m.label || ""}` : m.label, s: [ctx.team, ctx.season].filter(Boolean).join(", "),
    r: [["Value", m.value_text], ["Percentile", m.percentile == null ? null : String(Math.round(m.percentile))], m.flipped ? ["Bar (flipped: longer = lower)", String(Math.round(m.bar))] : null].filter(Boolean),
    note: m.context ? "Context measure: no good or bad direction." : ctx.pool || null, href: ctx.href || null,
    n: m.value != null ? `exact value ${Number(m.value).toPrecision(4)}${m.reliability != null ? `; reliability ${Number(m.reliability).toFixed(2)}` : ""}` : null }) } : { role: "img", "aria-label": `${m.label || ""}: ${txt}` };
  return h("span", { class: "pbar-wrap" }, [h("span", { class: `pbar ${cls}`, ...tip }, h("i", { style: `width:${Math.max(2, m.bar)}%` })),
    label ? h("span", { class: "tiny pnum" }, String(Math.round(m.bar))) : null]);
}

export function measureRow(m, ctx = null) {
  return h("div", { class: `mrow${m.noisy ? " noisy" : ""}`, role: "listitem" }, [
    h("div", { class: "mlab" }, [h("strong", {}, m.label), m.noisy ? h("span", { class: "badge-noisy" }, "noisy") : null,
      m.flipped ? h("span", { class: "tag tiny" }, "higher is bad · bar flipped") : null, m.context ? h("span", { class: "tag tiny" }, "context") : null]),
    h("div", { class: "mval num" }, m.value_text),
    pbar(m, { ctx }),
    h("div", { class: "mrel tiny muted" }, m.noisy ? m.noisy_text : relText(m)),
    m.meaning ? h("div", { class: "mmean tiny muted" }, m.meaning) : null,
    m.range ? h("div", { class: "mmean tiny" }, `${m.range.text}.`) : null]);
}

export function poolLine(Pr) {
  if (Pr.small_pool_text) return h("p", { class: "small callout" }, `${Pr.small_pool_text}. Values are shown without percentiles or bars.`);
  return h("p", { class: "small muted" }, [Pr.pool_text, ". ", Pr.small_sample ? h("span", { class: "tag risk" }, "small sample") : null,
    Pr.small_sample ? " Under 900 minutes: his values and percentiles are shown, but he is not in the comparison pool." : null]);
}

// G2: Overview panel, 5 best strengths and 2 worst risks among the USED measures
export function profilePanel(Pr) {
  const ctx = { name: Pr.name, team: Pr.team, season: Pr.season, pool: Pr.pool_text };
  const line = (m) => h("li", { class: "pline" }, [h("div", { class: "row", style: "justify-content:space-between;gap:8px" }, [h("strong", {}, m.label), h("span", { class: "num small" }, m.value_text)]),
    pbar(m, { ctx }), h("div", { class: "tiny muted" }, m.meaning)]);
  return h("section", { class: "panel", "aria-labelledby": "prof-h" }, [
    h("h2", { id: "prof-h", style: "margin-top:0" }, Pr.title),
    poolLine(Pr), Pr.hybrid_note ? h("p", { class: "small" }, Pr.hybrid_note) : null,
    Pr.small_pool_text ? null : h("div", { class: "grid2", style: "align-items:start" }, [
      h("div", {}, [h("h3", {}, "Best strengths"), h("ul", { class: "plist", "data-chart": "profile-strengths" }, Pr.strengths.map(line))]),
      h("div", {}, [h("h3", {}, "Biggest risks"), Pr.risks.length ? h("ul", { class: "plist", "data-chart": "profile-risks" }, Pr.risks.map(line)) : h("p", { class: "small muted" }, "No risk measure is used for his position."),
        h("p", { class: "tiny muted" }, "Risk bars are flipped: a long bar means a low risk.")])]),
    h("p", { class: "small" }, h("a", { href: `/player/${Pr.player_id}/details?season=${Pr.season}` }, `All ${Pr.counts.used} measures for a ${Pr.noun} →`))]);
}

// G3: All measures
export async function allMeasures(el, pid, season) {
  const Pr = await get(`/v33/profile/${pid}?season=${encodeURIComponent(season || "")}`);
  el.append(...nn(h("section", { class: "panel" }, [
    h("h2", { style: "margin-top:0" }, `All measures – ${Pr.noun}`), poolLine(Pr), Pr.hybrid_note ? h("p", { class: "small" }, Pr.hybrid_note) : null,
    h("p", { class: "tiny muted" }, analyst() ? `${Pr.counts.used} used measures (position relevance matrix). ${Pr.rule}.`
      : "Bar = percentile among regulars of his position (longer is better). Measures where more is bad are flipped; context measures are grey."),
    ...Pr.categories.map((c) => h("div", { class: "mcat" }, [h("h3", {}, `${c.category} (${c.measures.length})`), h("div", { class: "mlist", role: "list", "data-chart": "all-measures" }, c.measures.map((m) => measureRow(m, { name: Pr.name, team: Pr.team, season: Pr.season, pool: Pr.pool_text })))])),
    Pr.gk_goals_prevented ? h("p", { class: "small callout" }, `Goals prevented per 90: ${Pr.gk_goals_prevented.value.toFixed(2)}, ${Pr.gk_goals_prevented.text}.`) : null,
    h("details", { class: "drawer" }, [h("summary", {}, `Noisy – not used for judgements (${Pr.noisy.length})`),
      h("div", { class: "mlist", role: "list" }, Pr.noisy.map(measureRow))])])));
  return Pr;
}

// G7: OVR explanation (one line on the card; the full rule in Analyst view)
export function onballLine(Pr) {
  const o = Pr && Pr.ovr && Pr.ovr.onball;
  if (!o) return null;
  return h("p", { class: "small" }, [h("strong", {}, `${o.name}: ${o.rating}`), ` (likely between ${Math.round(o.lo90)} and ${Math.round(o.hi90)}): his total value per 90 from on-ball actions, ranked among his position. The earlier OVR.`]);
}
export function ovrNote(Pr) {
  if (!Pr || !Pr.ovr) return null;
  const O = Pr.ovr;
  const kids = [h("p", { class: "tiny muted" }, O.card_line)];
  if (O.ovr != null && O.coverage) kids.push(h("p", { class: "tiny", "data-ovr": "coverage" }, `OVR ${O.coverage}; a missing key measure is left out, not counted as average.`));   // v5 amendment 1
  if (O.gk_note) kids.push(h("p", { class: "tiny", "data-note": "gk" }, O.gk_note));            // v4.3: goalkeeper cards and Analyst view
  if (O.goals && !O.goals.analyst_only && !analyst()) kids.push(h("p", { class: "tiny", "data-ovr": "goals" }, `${O.goals.text}.`));   // v5: strikers
  if (analyst()) {
    if (O.st_note) kids.push(h("p", { class: "tiny", "data-note": "st" }, O.st_note));         // v4.3: striker cards, Analyst view
    if (O.version_line) kids.push(h("p", { class: "tiny", "data-note": "version" }, [h("strong", {}, `${O.version_name}. `), O.version_line]));
    kids.push(h("p", { class: "tiny" }, O.rule));
    if (O.keys && O.keys.length) kids.push(h("div", { class: "tw" }, h("table", { class: "tiny", "aria-label": "OVR key measures", "data-ovr": "keys" }, [   // v5: OVR v3
      h("thead", {}, h("tr", {}, ["Key measure", "His value", "Position average", "z", "Shrinkage", "Contribution (OVR points)"].map((x) => h("th", { style: "text-align:left" }, x)))),
      h("tbody", {}, O.keys.map((k) => h("tr", {}, [h("td", {}, [k.label, k.risk ? h("span", { class: "muted" }, " (risk: lower is better; flipped)") : null,
          k.noisy && k.noisy_text ? h("div", { class: "muted" }, k.noisy_text) : null, k.left_out ? h("div", { class: "muted" }, "no value this season (too few duels or actions): left out of OVR") : null]),
        h("td", {}, k.value_text), h("td", {}, k.average_text),
        h("td", { style: "text-align:right" }, k.z == null ? "–" : (k.z >= 0 ? "+" : "") + k.z.toFixed(2)),
        h("td", { style: "text-align:right" }, k.shrink == null ? "–" : `× ${k.shrink.toFixed(2)}`),
        h("td", { style: "text-align:right" }, k.points == null ? "–" : (k.points >= 0 ? "+" : "") + k.points.toFixed(1))])))])));
    if (O.formula) kids.push(h("p", { class: "tiny", "data-ovr": "formula" }, [h("strong", {}, "Formula. "), O.formula]));
    if (O.goals) kids.push(h("p", { class: "tiny", "data-ovr": "goals" }, `${O.goals.text}. ${O.goals.rule}.`));
    if (O.areas && O.areas.length) kids.push(h("table", { class: "tiny", "aria-label": "OVR areas and weights" }, [
      h("thead", {}, h("tr", {}, ["Area", "Weight", "Score (0-100)", "Measures"].map((x) => h("th", { style: "text-align:left" }, x)))),
      h("tbody", {}, O.areas.map((a) => h("tr", {}, [h("td", {}, a.label), h("td", { style: "text-align:right" }, `${a.weight}%`),
        h("td", { style: "text-align:right" }, a.score == null ? "–" : String(Math.round(a.score))), h("td", {}, a.measures.join(", ") + (a.risk ? " (lower is better; flipped)" : "") + (a.note ? ` (${a.note})` : ""))])))]));
    if (O.onball) kids.push(h("p", { class: "tiny" }, `${O.onball.name}: ${O.onball.rating} (90% range ${Math.round(O.onball.lo90)}-${Math.round(O.onball.hi90)}). ${O.onball.rule}`));
    kids.push(h("p", { class: "tiny muted" }, `OVR: ${O.label}.`));
  }
  return h("div", { class: "ovr-note" }, kids);
}

// G5: compare up to 3 players (measure list from the first player's group)
export async function compareView(el, ids, season, onChange) {
  const C = await get(`/v33/compare?ids=${ids.join(",")}&season=${encodeURIComponent(season || "")}`);
  const A = analyst();
  const head = h("tr", {}, [h("th", { scope: "col" }, "Measure"), ...C.players.map((p) => h("th", { scope: "col", class: "num" }, [p.name, p.small_sample ? h("div", { class: "tag risk tiny" }, "small sample") : null,
    p.missing ? h("div", { class: "tiny muted" }, p.note) : null])), A ? h("th", { scope: "col" }, "Reliability") : null]);
  const row = (r) => h("tr", { class: r.context ? "ctxrow" : "" }, [h("th", { scope: "row" }, [r.label, r.flipped ? h("span", { class: "tiny muted" }, " (higher is bad, bar flipped)") : null,
    r.context ? h("span", { class: "tiny muted" }, " (context)") : null]),
    ...r.cells.map((c, i) => h("td", { class: `num${r.leader != null && C.players[i].player_id === r.leader ? " leader" : ""}` }, c ? [h("div", {}, c.value_text),
      pbar({ ...c, label: r.label, context: r.context, flipped: r.flipped }, { ctx: { name: C.players[i].name, team: C.players[i].team, season, pool: C.pool_text, href: `/player/${C.players[i].player_id}?season=${season}` } })] : "–")),
    A ? h("td", { class: "tiny" }, r.reliability == null ? "not measured" : r.reliability.toFixed(2)) : null]);
  const keyRows = C.rows.filter((r) => r.key_measure), rest = C.rows.filter((r) => !r.key_measure);   // v5: key measures first, the rest collapsed
  const body = (keyRows.length ? keyRows : C.rows).map(row);
  const more = keyRows.length && rest.length ? h("details", { class: "drawer", "data-compare": "rest" }, [h("summary", {}, `Other measures (${rest.length})`),
    h("div", { class: "tw" }, h("table", { class: "cmp", "data-chart": "compare-rest" }, [h("thead", {}, head.cloneNode(true)), h("tbody", {}, rest.map(row))]))]) : null;
  el.replaceChildren(...nn(
    h("p", { class: "callout", style: "font-size:16px" }, C.summary || "No measures to compare."),
    ...C.warnings.map((w) => h("p", { class: "small", style: "color:var(--orange)" }, w)),
    h("p", { class: "small muted" }, C.small_pool_text ? `${C.small_pool_text}. Values only; no leader.` : `${C.note} ${C.pool_text}. Leader per row is highlighted.`),
    h("p", { class: "tiny muted", "data-scope": "1" }, `${season || C.players[0]?.season || ""}: ${C.pool_text || ""}`.replace(/: $/, "")),
    keyRows.length ? h("h3", { class: "small" }, `Key measures (${keyRows.length})`) : null,
    h("div", { class: "tw" }, h("table", { class: "cmp", "data-compare": "key", "data-chart": "compare" }, [h("thead", {}, head), h("tbody", {}, body)])), more));
  return C;
}

export async function comparePicker(el, P, params) {
  const all = (await get(`/value?season=${encodeURIComponent(P.season)}&limit=1000`)).rows.map((r) => ({ ...r, name: r.player_name, key: fold(r.player_name) }));
  const fromUrl = (params.get("with") || "").split(",").map(Number).filter(Boolean);
  let others = fromUrl.length ? fromUrl.slice(0, 2) : [(all.find((r) => r.group === P.group && r.player_id !== P.player_id) || all[0]).player_id];
  const out = h("div", { "aria-live": "polite" });
  const chips = h("div", { class: "row" });
  const draw = async () => {
    history.replaceState(null, "", `/player/${P.player_id}/compare?season=${P.season}&with=${others.join(",")}`);
    chips.replaceChildren(...nn(...others.map((id) => { const r = all.find((x) => x.player_id === id); return h("span", { class: "tag" }, [r ? r.name : String(id), " ",
      h("button", { type: "button", class: "ghost small", "aria-label": `Remove ${r ? r.name : id}`, onclick: () => { others = others.filter((x) => x !== id); draw(); } }, "×")]); })));
    await compareView(out, [P.player_id, ...others], P.season);
  };
  el.append(...nn(h("div", { style: "max-width:420px" }, combobox({ label: "Add a player (up to 3 in total)", items: all.filter((r) => r.player_id !== P.player_id), placeholder: "Type a player",
    describe: (x) => `${x.team} · ${x.group}`, onPick: (x) => { if (!others.includes(x.player_id)) { others = [...others, x.player_id].slice(-2); draw(); } } })), chips, out));
  await draw();
}

// G6: players table (position filter, age min/max, season; sortable; click a row to open the player)
export async function playersTable(el, params) {
  const M = await meta();
  const st = { group: params.get("group") || "DM/CM", season: params.get("season") || "2025-26", age_min: params.get("age_min") || "", age_max: params.get("age_max") || "",
    sort: params.get("sort") || "par", dir: params.get("dir") || "desc", all: params.get("all") === "1", min900: params.get("min900") !== "0",
    view6: params.get("view6") || "", tactic: params.get("tactic") || "", shotz: params.get("shotz") === "1" };   // v6.5: optional shot-zone columns (AM/W/ST)   // v6: "Set-piece specialists" / "Low-block midfielders" views, "Fits tactic" filter
  const holder = h("div");
  const count = h("span", { class: "small muted", "aria-live": "polite" });
  const draw = async () => {
    const q = new URLSearchParams({ group: st.group, season: st.season, min_minutes: st.min900 ? "900" : "0" });
    if (st.age_min) q.set("age_min", st.age_min);
    if (st.age_max) q.set("age_max", st.age_max);
    const T = await get(`/v33/players?${q}`);
    let L6 = null;
    try { L6 = await get(`/v6/lists?season=${encodeURIComponent(st.season)}`); } catch (e) { L6 = null; }
    const x6 = (r) => (L6 && L6.rows[`${r.player_id}:${r.team_id}`]) || {};
    const ex = [];                                                     // v6 extra columns: {key, label, v(r) -> number|null, t(r) -> text, noisy}
    if (L6) {
      const fmt = (v, d) => (v === null || v === undefined ? "–" : Number(v).toFixed(d));
      if (st.view6 === "setpieces" || (st.all && st.view6 !== "lowblock")) {
        if (st.view6 === "setpieces" || st.all) for (const c of L6.meta.sp_columns) {
          if (!T.rows.some((r) => x6(r).sp && c.key in x6(r).sp)) continue;     // only measures relevant to this position (server list)
          if (!st.all && st.view6 === "setpieces" && c.status !== "used") continue;
          ex.push({ key: `sp:${c.key}`, label: c.label, noisy: c.status !== "used", v: (r) => (x6(r).sp || {})[c.key] ?? null, t: (r) => fmt((x6(r).sp || {})[c.key], 3) });
        }
      }
      if (st.view6 === "lowblock" || (st.all && ["DM/CM", "AM"].includes(st.group))) for (const c of L6.meta.lowblock_columns)
        ex.push({ key: `lb:${c.key}`, label: c.label, v: (r) => (x6(r).lowblock || {})[c.key] ?? null, t: (r) => fmt((x6(r).lowblock || {})[c.key], 0) });
      if (st.all && ["W", "AM", "ST"].includes(st.group)) for (const c of L6.meta.fin_columns)
        ex.push({ key: `fin:${c.key}`, label: c.label, noisy: c.status === "noisy", v: (r) => (x6(r).fin || {})[c.key] ?? null, t: (r) => fmt((x6(r).fin || {})[c.key], c.key === "npxg_per_shot" ? 3 : c.key === "execution" ? 3 : 1) });
      if (st.tactic && st.group !== "GK") ex.push({ key: `fit:${st.tactic}`, label: `Fit: ${(L6.meta.tactics.find((t) => t.key === st.tactic) || {}).label}`, v: (r) => ((x6(r).fit || {})[st.tactic] || {}).fit ?? null, t: (r) => fmt(((x6(r).fit || {})[st.tactic] || {}).fit, 0) });
    }
    if (st.shotz && ["AM", "W", "ST"].includes(st.group)) {             // v6.5: Box shot share, npxG per shot in the central box (app/v65.py)
      try {
        const Z = await get(`/v65/players-cols?season=${encodeURIComponent(st.season)}`);
        const zr = (r) => Z.rows[String(r.player_id)] || {};
        ex.push({ key: "sz:box_shot_share", label: "Box shot share", v: (r) => zr(r).box_shot_share ?? null, t: (r) => (zr(r).box_shot_share == null ? "–" : `${Math.round(zr(r).box_shot_share)}%`) });
        ex.push({ key: "sz:npxg_per_shot_central_box", label: "npxG per shot, central box", v: (r) => (zr(r).central_box_shots ? zr(r).npxg_per_shot_central_box : null),
          t: (r) => (zr(r).central_box_shots ? `${zr(r).npxg_per_shot_central_box.toFixed(3)} (${zr(r).central_box_shots})` : "–") });
      } catch (e) { /* no v6.5 data */ }
    }
    const exMap = new Map(ex.map((c) => [c.key, c]));
    if (st.view6 === "setpieces" && !exMap.has(st.sort) && exMap.has("sp:sp_xa_p90")) { st.sort = "sp:sp_xa_p90"; st.dir = "desc"; }
    if (st.view6 === "lowblock" && !exMap.has(st.sort)) { st.sort = "lb:technical_retainer"; st.dir = "desc"; }
    if (st.tactic && st.group !== "GK" && !exMap.has(st.sort)) { st.sort = `fit:${st.tactic}`; st.dir = "desc"; }
    const url = new URLSearchParams({ group: st.group, season: st.season, sort: st.sort, dir: st.dir });
    if (st.age_min) url.set("age_min", st.age_min);
    if (st.age_max) url.set("age_max", st.age_max);
    if (st.all) url.set("all", "1");
    if (!st.min900) url.set("min900", "0");
    if (st.view6) url.set("view6", st.view6);
    if (st.tactic) url.set("tactic", st.tactic);
    if (st.shotz) url.set("shotz", "1");
    history.replaceState(null, "", `/player?${url}`);
    const cols = T.columns.filter((c) => st.all || T.default_columns.includes(c.key) || c.key === st.sort);   // the sorted measure is always shown
    const val = (r, k) => (exMap.has(k) ? exMap.get(k).v(r) : k === "par" ? r.par : k === "ovr" ? r.ovr : k === "age" ? r.age : k === "minutes" ? r.minutes : k === "name" ? r.name : (r.cells[k] || {}).b);
    const fitsMin = L6 ? L6.meta.fits_min : 60;
    const base = st.tactic && st.group !== "GK" ? T.rows.filter((r) => (((x6(r).fit || {})[st.tactic] || {}).fit ?? -1) >= fitsMin) : T.rows;
    const rows = base.slice().sort((a, b) => { const x = val(a, st.sort), y = val(b, st.sort); if (x == null && y == null) return 0; if (x == null) return 1; if (y == null) return -1;
      const c = typeof x === "string" ? x.localeCompare(y) : x - y; return st.dir === "asc" ? c : -c; });
    const th = (k, label, extra = "") => h("th", { scope: "col", class: `num sortable${st.sort === k ? " sorted" : ""}`, "aria-sort": st.sort === k ? (st.dir === "asc" ? "ascending" : "descending") : "none" },
      h("button", { type: "button", class: "ghost small", onclick: () => { if (st.sort === k) st.dir = st.dir === "asc" ? "desc" : "asc"; else { st.sort = k; st.dir = k === "name" || k === "age" ? "asc" : "desc"; } draw(); } },
        [label, extra, st.sort === k ? (st.dir === "asc" ? " ▲" : " ▼") : ""]));
    const table = h("table", { class: "ptable" }, [h("thead", {}, h("tr", {}, [th("name", "Player"), th("age", "Age"), th("minutes", "Minutes"), th("ovr", "OVR"), th("par", "PAR"),
      ...cols.map((c) => th(c.key, c.label, c.flipped ? " (bar flipped)" : "")), ...ex.map((c) => th(c.key, c.label, c.noisy ? " (noisy)" : ""))])),
    h("tbody", {}, rows.map((r) => h("tr", { class: "rowlink", tabindex: "0", onclick: (e) => { if (!e.target.closest("a")) go(`/player/${r.player_id}?season=${st.season}`); },
      onkeydown: (e) => { if (e.key === "Enter" && !e.target.closest("a")) go(`/player/${r.player_id}?season=${st.season}`); } }, [
      h("th", { scope: "row" }, [h("a", { href: `/player/${r.player_id}?season=${st.season}` }, r.name), h("div", { class: "tiny muted" }, r.team), r.small_sample ? h("span", { class: "tag risk tiny" }, "small sample") : null]),
      h("td", { class: "num" }, r.age == null ? "–" : String(Math.round(r.age))), h("td", { class: "num" }, Math.round(r.minutes).toLocaleString("en-GB")),
      h("td", { class: "num" }, r.ovr == null ? "–" : String(Math.round(r.ovr))),
      h("td", { class: "num" }, r.par == null ? "–" : r.par.toFixed(1)),
      ...cols.map((c) => { const x = r.cells[c.key] || {}; return h("td", { class: "num" }, [h("div", {}, x.t || "–"), x.b == null ? null : pbar({ bar: x.b, percentile: x.p, label: c.label, context: c.context, flipped: c.flipped })]); }),
      ...ex.map((c) => h("td", { class: "num", "data-v6": c.key }, c.t(r)))])))]);
    holder.replaceChildren(...nn(h("p", { class: "small muted" }, `${T.small_pool_text ? `${T.small_pool_text}: values only, no percentiles` : T.pool_text}. ${T.par_label}.`),
      st.group === "GK" && L6 ? h("p", { class: "small muted", "data-gk-fit": "hidden" }, L6.meta.gk_fit_message) : st.tactic && L6 ? h("p", { class: "small", "data-filter": "tactic" }, `Fits tactic: ${L6.meta.fits_rule}.`) : null,
      st.view6 === "lowblock" ? h("p", { class: "small muted" }, "Low-block profiles: descriptive style scores (75 = average regular), not performance predictions.") : null,
      st.view6 === "setpieces" ? h("p", { class: "small muted" }, "Set-piece specialists: reliable set-piece measures relevant to this position. Tick \"show all measures\" to add the noisy ones.") : null,
      h("div", { class: "tw" }, table)));
    count.textContent = `${rows.length} ${T.plural}`;
  };
  const sel = (label, k, opts) => h("label", {}, [label, h("select", { onchange: (e) => { st[k] = e.target.value; if (k === "group") st.sort = "par"; draw(); } },
    opts.map(([v, t]) => h("option", { value: v, selected: String(v) === String(st[k]) }, t)))]);
  const num = (label, k) => h("label", {}, [label, h("input", { type: "number", min: "15", max: "45", inputmode: "numeric", value: st[k], style: "width:64px",
    onchange: (e) => { st[k] = e.target.value; draw(); } })]);
  const tog = (label, k) => h("label", {}, [h("input", { type: "checkbox", checked: st[k], onchange: (e) => { st[k] = e.target.checked; draw(); } }), label]);
  el.append(...nn(h("div", { class: "controls", role: "group", "aria-label": "Filter the players table" }, [
    sel("Position ", "group", ["GK", "CB", "FB", "DM/CM", "AM", "W", "ST"].map((g) => [g, M.group_noun[g]])),
    sel("Season ", "season", [["2024-25", "2024-25"], ["2025-26", "2025-26"], ["2026-27", "2026-27 (rounds 1-10)"]]),
    num("Age from ", "age_min"), num("to ", "age_max"), tog(" show all measures", "all"), tog(" 900+ minutes only", "min900"), tog(" shot-zone columns (AM, W, ST)", "shotz"),
    h("label", {}, ["View ", h("select", { "aria-label": "Players table view", "data-filter": "view6", onchange: (e) => { st.view6 = e.target.value; if (st.view6 === "lowblock" && !["DM/CM", "AM"].includes(st.group)) st.group = "DM/CM"; st.sort = "par"; draw(); } },
      [["", "Standard"], ["setpieces", "Set-piece specialists"], ["lowblock", "Low-block midfielders"]].map(([v, t]) => h("option", { value: v, selected: v === st.view6 }, t)))]),
    h("label", {}, ["Fits tactic ", h("select", { "aria-label": "Fits tactic", "data-filter": "tactic", onchange: (e) => { st.tactic = e.target.value; st.sort = "par"; draw(); } },
      [["", "any"], ["HIGH_PRESS_433", "High press 4-3-3"], ["LOW_BLOCK_541", "Low block 5-4-1"], ["COUNTER_442", "Counter-attacking (style only)"]].map(([v, t]) => h("option", { value: v, selected: v === st.tactic }, t)))]),
    count]), holder));
  await draw();
}

// H3: every club, from the club-value file (the simulator and club pages read the same file)
export async function clubValues(el, pid, M) {
  const C = await get(`/v33/club-values/${pid}`);
  if (!C.rows.length) { el.append(...nn(h("p", { class: "muted" }, C.note))); return C; }
  const A = analyst();
  el.append(...nn(h("section", { class: "panel" }, [h("h2", { style: "margin-top:0" }, "What he would add at each club"),
    h("p", { class: "small" }, `Extra league points a season at each club, best first. ${C.copy}`),
    h("div", { class: "tw" }, h("table", { class: "cvt" }, [h("thead", {}, h("tr", {}, [h("th", { scope: "col" }, "Club"), h("th", { scope: "col", class: "num" }, "Points a season"),
      h("th", { scope: "col" }, "Role"), h("th", { scope: "col" }, "Who he displaces"), A ? h("th", { scope: "col", class: "num" }, "Club points per goal") : null,
      A ? h("th", { scope: "col", class: "num" }, "90% range") : null, A ? h("th", { scope: "col", class: "num" }, "Minutes") : null])),
    h("tbody", {}, C.rows.map((r) => h("tr", { class: r.is_current ? "current" : r.formation_gap ? "gap" : "" }, [
      h("th", { scope: "row" }, [chip(r.team, r.team_id, M.clubs[String(r.team_id)]), r.is_current ? h("span", { class: "tag ok tiny" }, "current club") : null]),
      h("td", { class: "num" }, r.points == null ? "–" : `${r.points >= 0 ? "+" : "−"}${Math.abs(r.points).toFixed(1)}`),
      h("td", {}, r.formation_gap ? `No ${C.noun} slot in their formation` : r.role),
      h("td", { class: "small" }, r.formation_gap || r.is_current ? "–" : r.displaces || "nobody (an open slot)"),
      A ? h("td", { class: "num" }, r.ppg == null ? "–" : r.ppg.toFixed(2)) : null,
      A ? h("td", { class: "num" }, r.lo90 == null ? "–" : `${r.lo90.toFixed(1)} to ${r.hi90.toFixed(1)}`) : null,
      A ? h("td", { class: "num" }, r.minutes == null ? "–" : Math.round(r.minutes).toLocaleString("en-GB")) : null])))])),
    h("p", { class: "tiny muted" }, A ? `Source: ${C.source}. Unit: ${C.unit}. Description, not validated.` : "Description: model-derived, not yet validated as a forecast of points.")])));
  return C;
}
