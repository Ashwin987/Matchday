import { get } from "../api.js";
import { h, s } from "../svg.js";
import { ci, legendToggle } from "../chart_interact.js";
import { analyst, tabs } from "../ui.js";

// SET PIECES (/set-pieces), v6.2: league table of teams and three player leaderboards (takers, targets, defenders).
// Every number comes from /api/v6/setpieces (app/v6.py), built from the saved v6 set-piece outputs by app/build_data_v6.py.
// No new models. State (sub-tab, season, board, sort, filters) lives in the URL so a reload or a shared link opens the same view.

const nn = (...xs) => xs.flat().filter((x) => x !== null && x !== undefined && x !== false && x !== "");
const isNum = (v) => typeof v === "number" && Number.isFinite(v);
const fx = (v, d) => (isNum(v) ? Number(v).toFixed(d).replace(/^-(0\.0*)$/, "$1") : "–");
const SEASON_DEFAULT = "2025-26";
const BOARDS = ["takers", "targets", "defenders", "goalkeepers"];
const GROUP_NOUN = { GK: "Goalkeepers", CB: "Centre-backs", FB: "Full-backs", "DM/CM": "Central midfielders", AM: "Attacking midfielders", W: "Wingers", ST: "Strikers" };

function teamCell(c, v) {
  if (c.kind === "share") return isNum(v) ? `${fx(100 * v, 1)}%` : "–";
  if (c.kind === "rate") return fx(v, 3);
  if (c.kind === "p90") return fx(v, 2);
  return c.key.includes("goals") ? (isNum(v) ? String(v) : "–") : fx(v, 1);
}
function playerCell(c, v) {
  if (c.status === "count") return isNum(v) ? String(v) : "–";
  return fx(v, 3);
}
function statusTag(st) {
  if (st === "noisy") return h("span", { class: "badge-noisy", title: "Repeats poorly between halves of the season: do not judge a player on it" }, "noisy");
  if (st === "used") return h("span", { class: "tiny muted", style: "margin-left:4px", title: "Split-half reliability at least 0.4" }, "reliable");
  return h("span", { class: "tiny muted", style: "margin-left:4px" }, "count");
}
function navigate(url) { history.pushState(null, "", url); dispatchEvent(new PopStateEvent("popstate")); }
function sortTh(label, key, st, onSort, extra) {
  return h("th", { scope: "col", class: `num sortable${st.sort === key ? " sorted" : ""}`, "aria-sort": st.sort === key ? (st.dir === "asc" ? "ascending" : "descending") : "none", "data-col": key },
    h("button", { type: "button", class: "ghost small", "data-sort": key, onclick: () => onSort(key) }, nn(label, extra || null, st.sort === key ? (st.dir === "asc" ? " ▲" : " ▼") : "")));
}
function sortRows(rows, val, st) {
  return rows.slice().sort((a, b) => {
    const x = val(a), y = val(b);
    if (x == null && y == null) return 0; if (x == null) return 1; if (y == null) return -1;
    const c = typeof x === "string" ? x.localeCompare(y) : x - y;
    return st.dir === "asc" ? c : -c;
  });
}

export async function render(el, _rest, params) {
  const season = ["2024-25", "2025-26", "2026-27"].includes(params.get("season")) ? params.get("season") : SEASON_DEFAULT;
  const tab = params.get("tab") === "players" ? "players" : "teams";
  const D = await get(`/v6/setpieces?season=${encodeURIComponent(season)}`);
  const pageUrl = (o) => `/set-pieces?${new URLSearchParams({ tab, season: D.season, ...o })}`;
  const H = D.headline;
  const head = h("div", { class: "row", style: "justify-content:space-between;align-items:flex-end;flex-wrap:wrap;gap:10px" }, [
    h("div", {}, [h("div", { class: "kicker" }, "Set pieces"), h("h1", { style: "margin:0" }, "Set pieces: teams and players")]),
    h("label", { class: "small muted" }, ["Season ", h("select", { "aria-label": "Season", "data-filter": "season", onchange: (e) => navigate(`/set-pieces?tab=${tab}&season=${e.target.value}`) },
      D.seasons.map((x) => h("option", { value: x, selected: x === D.season }, x)))])]);
  const intro = h("section", { class: "panel", style: "margin-top:12px", "data-sp": "header" }, nn(
    h("p", { class: "small", "data-sp": "definition" }, [h("strong", {}, "What counts as a set piece: "), D.definition]),
    h("p", { class: "small muted", "data-sp": "dates" }, D.data_line),
    h("p", { class: "callout", "data-sp": "headline" }, [h("strong", { "data-sp": "sample" }, `${H.sample}: `), H.text]),
    h("p", { class: "tiny muted" }, `League test (${H.scope}): ${H.verdict}. For goals rather than npxG: ${H.goals.verdict}.`),
    analyst() ? h("p", { class: "tiny muted" }, `Difference in share ${fx(100 * H.difference, 1)} points; 90% range from a match bootstrap ${fx(100 * H.lo90, 1)} to ${fx(100 * H.hi90, 1)}. Descriptive: it does not say set pieces cause league position.`) : null,
    h("p", { class: "tiny" }, h("a", { href: "/models#m-v6-setpieces" }, "How set pieces are measured →"))));
  const panel = h("div", { id: "tabpanel", role: "tabpanel", "aria-labelledby": `tab-${tab}`, "data-sp-tab": tab });
  const tl = tabs([["teams", "Teams"], ["players", "Players"]], tab, (t, kb) => {
    if (t === tab) return;
    navigate(`/set-pieces?tab=${t}&season=${D.season}`);
    if (kb) setTimeout(() => { const b = document.getElementById(`tab-${t}`); if (b) b.focus(); }, 300);
  }, "Set pieces sections");
  el.append(head, intro, h("div", { style: "margin-top:14px" }, tl), panel);
  if (tab === "teams") teamsTab(panel, D, params, pageUrl); else playersTab(panel, D, params, pageUrl);
}

// ---------------------------------------------------------------------------------------------- TEAMS
function teamsTab(el, D, params, pageUrl) {
  const cols = D.team_columns;
  const keys = new Set(cols.map((c) => c.key));
  const st = { sort: keys.has(params.get("sort")) || params.get("sort") === "team" || params.get("sort") === "position" ? params.get("sort") : "position",
    dir: params.get("dir") === "desc" ? "desc" : params.get("dir") === "asc" ? "asc" : "" };
  if (!st.dir) st.dir = st.sort === "position" || st.sort === "team" ? "asc" : ((cols.find((c) => c.key === st.sort) || {}).side === "against" ? "asc" : "desc");
  const byId = new Map(D.teams.map((t) => [t.team_id, t]));
  const club = (t) => `/club/${t.team_id}?season=${D.season}#setpieces`;
  const holder = h("div", { class: "tw", "data-sp": "team-table" });
  const onSort = (k) => {
    if (st.sort === k) st.dir = st.dir === "asc" ? "desc" : "asc";
    else { st.sort = k; st.dir = k === "position" || k === "team" ? "asc" : ((cols.find((c) => c.key === k) || {}).side === "against" ? "asc" : "desc"); }
    draw();
  };
  const groups = [["for", "Attacking set pieces"], ["against", "Defending set pieces"], ["share", "Reliance"]];
  const draw = () => {
    history.replaceState(null, "", pageUrl({ sort: st.sort, dir: st.dir }));
    const val = (t) => (st.sort === "team" ? t.team : st.sort === "position" ? t.position : t[st.sort]);
    const rows = sortRows(D.teams, val, st);
    holder.replaceChildren(h("table", { class: "ptable small", style: "width:100%" }, [
      h("thead", {}, [
        h("tr", {}, [h("th", { colspan: "2" }, ""), ...groups.map(([g, lab]) => h("th", { colspan: String(cols.filter((c) => c.side === g).length), style: "text-align:center" }, lab))]),
        h("tr", {}, [sortTh("Pos", "position", st, onSort), sortTh("Team", "team", st, onSort), ...groups.flatMap(([g]) => cols.filter((c) => c.side === g).map((c) => sortTh(c.label, c.key, st, onSort)))])]),
      h("tbody", {}, rows.map((t) => h("tr", { "data-team-id": String(t.team_id), "data-half": t.half || "", class: t.half === "bottom" ? "half-bottom" : "half-top",
        style: t.position === 11 && st.sort === "position" && st.dir === "asc" ? "border-top:2px solid var(--gold)" : "" }, [
        h("td", { class: "num" }, t.position == null ? "–" : String(t.position)),
        h("th", { scope: "row", style: "text-align:left;white-space:nowrap" }, [h("a", { href: club(t), "data-link": "club" }, t.team), " ",
          h("span", { class: `tag tiny${t.half === "bottom" ? " risk" : ""}`, title: t.half === "bottom" ? "Final-table bottom half (11th-20th)" : "Final-table top half (1st-10th)" }, t.half === "bottom" ? "Bottom half" : "Top half"),
          analyst() ? h("div", { class: "tiny muted" }, `${t.matches} matches · ${t.corners} corners, ${t.free_kicks} free kicks won; ${t.corners_against} and ${t.free_kicks_against} conceded`) : null]),
        ...groups.flatMap(([g]) => cols.filter((c) => c.side === g).map((c) => h("td", { class: "num", "data-col": c.key, "data-value": isNum(t[c.key]) ? String(t[c.key]) : "" },
          [h("div", {}, teamCell(c, t[c.key])), h("div", { class: "tiny muted", "data-rank": c.key }, t.ranks[c.key] == null ? "" : `#${t.ranks[c.key]}`)])))])))]));
  };
  draw();
  const top = (ids, key, d, lab) => h("ol", { class: "small" }, ids.map((id) => byId.get(id)).filter(Boolean).map((t) =>
    h("li", { "data-team-id": String(t.team_id) }, [h("a", { href: club(t) }, t.team), ` · ${fx(t[key], d)} ${lab}`])));
  el.append(
    h("div", { class: "grid2", style: "margin-top:4px;align-items:start" }, [
      h("section", { class: "panel", "data-sp": "best-attack" }, [h("h2", { style: "margin-top:0" }, "Best set-piece attack"), h("p", { class: "tiny muted" }, "Most set-piece npxG per 90"),
        top(D.best_attack, "sp_xg_p90", 2, "npxG per 90")]),
      h("section", { class: "panel", "data-sp": "best-defence" }, [h("h2", { style: "margin-top:0" }, "Best set-piece defence"), h("p", { class: "tiny muted" }, "Least set-piece npxG conceded per 90"),
        top(D.best_defence, "sp_xg_against_p90", 2, "npxG conceded per 90")])]),
    shareChart(D),
    h("section", { class: "panel", style: "margin-top:16px" }, [h("h2", { style: "margin-top:0" }, "League table"),
      h("p", { class: "tiny muted" }, "Click a column to sort. Small #n under each value = league rank (1 = best: most for, least against, highest reliance). Per 90 = per match. Team names open that club's set pieces."),
      holder]));
}

function shareChart(D) {
  const pts = D.teams.filter((t) => t.position != null && isNum(t.share_xg_sp));
  const W = 640, Hh = 260, L = 46, R = 14, T = 14, B = 36;
  const ymax = Math.max(0.1, Math.ceil(Math.max(...pts.map((t) => t.share_xg_sp)) * 20) / 20);
  const x = (p) => L + ((p - 1) / 19) * (W - L - R), y = (v) => T + (1 - v / ymax) * (Hh - T - B);
  const svg = s("svg", { viewBox: `0 0 ${W} ${Hh}`, "data-chart": "sp-reliance", "aria-label": `Share of npxG from set pieces by league position, ${D.season}: ${pts.length} teams`, style: "width:100%;max-width:720px;height:auto" });
  for (let v = 0; v <= ymax + 1e-9; v += 0.1) {
    svg.append(s("line", { x1: L, x2: W - R, y1: y(v), y2: y(v), stroke: "var(--line)", "stroke-width": 1 }),
      s("text", { x: L - 6, y: y(v) + 4, "text-anchor": "end", class: "tiny", fill: "var(--muted)", "font-size": 11 }, `${Math.round(100 * v)}%`));
  }
  for (const p of [1, 5, 10, 11, 15, 20]) svg.append(s("text", { x: x(p), y: Hh - B + 16, "text-anchor": "middle", fill: "var(--muted)", "font-size": 11 }, String(p)));
  const part = D.season === "2026-27";
  svg.append(s("text", { x: (L + W - R) / 2, y: Hh - 4, "text-anchor": "middle", fill: "var(--muted)", "font-size": 11 }, part ? "League position (table after round 10)" : "League position (final table)"),
    s("line", { x1: x(10.5), x2: x(10.5), y1: T, y2: Hh - B, stroke: "var(--muted)", "stroke-dasharray": "2 3", "stroke-width": 1 }));
  const col = { top: "var(--c1)", bottom: "var(--c2)" }, word = { top: "Top half", bottom: "Bottom half" };
  for (const [hv, a, b] of [["top", 1, 10], ["bottom", 11, 20]]) {
    const v = D.half_share[hv];
    if (!isNum(v)) continue;
    svg.append(s("line", { x1: x(a) - 8, x2: x(b) + 8, y1: y(v), y2: y(v), stroke: col[hv], "stroke-width": 2, "stroke-dasharray": "6 4", "data-avg": hv, "data-series": word[hv],
      "data-ci": ci({ t: `${word[hv]} average, ${D.season}`, r: [["Share of npxG from set pieces", `${fx(100 * v, 1)}%`]], note: "Sum of set-piece npxG over sum of npxG for the ten teams" }) }));
  }
  for (const t of pts) {
    svg.append(s("circle", { cx: x(t.position), cy: y(t.share_xg_sp), r: 5.5, fill: col[t.half] || "var(--muted)", stroke: "var(--card, #fff)", "stroke-width": 2,
      "data-team-id": String(t.team_id), "data-series": word[t.half] || "",
      "data-ci": ci({ t: t.team, s: `${D.season} · ${part ? "position after round 10" : "final position"} ${t.position} · ${word[t.half] || ""}`,
        r: [["Share of npxG from set pieces", `${fx(100 * t.share_xg_sp, 1)}%`], ["Set-piece npxG", fx(t.sp_xg, 1)], ["Set-piece npxG per 90", fx(t.sp_xg_p90, 2)]],
        rank: t.ranks.share_xg_sp == null ? null : `${t.ranks.share_xg_sp} of ${D.teams.length} for reliance`, n: `${t.matches} matches; share ${fx(t.share_xg_sp, 4)}`,
        href: `/club/${t.team_id}?season=${D.season}#setpieces` }) }));
  }
  const n = (D.matches_per_team || []).join(" or ");
  return h("section", { class: "panel", style: "margin-top:16px", "data-sp": "chart" }, [h("h2", { style: "margin-top:0" }, "How much each team relies on set pieces"),
    h("p", { class: "small muted", "data-sp": "chart-sub" }, `${D.season}${part ? " (rounds 1-10)" : ""} · ${pts.length} teams, ${n} matches each · share of non-penalty xG from set pieces`),
    legendToggle([[col.top, `Top half: average ${fx(100 * D.half_share.top, 1)}%`, word.top], [col.bottom, `Bottom half: average ${fx(100 * D.half_share.bottom, 1)}%`, word.bottom]]),
    h("p", { class: "tiny muted", "data-sp": "pooled-note" }, `Dashed lines = this season's group averages (sum of set-piece npxG over sum of npxG). The headline figure pools both seasons (2024-25 and 2025-26): bottom half ${fx(100 * D.headline.bottom, 1)}%, top half ${fx(100 * D.headline.top, 1)}%.`),
    h("figure", { class: "fig", style: "margin:6px 0 0" }, [svg, h("figcaption", { class: "tiny muted" }, "Each dot is a team; height = share of its non-penalty xG from set pieces. Hover, tap or focus a dot for its values; click to open its set pieces. The league table below holds the same values.")])]);
}

// ---------------------------------------------------------------------------------------------- PLAYERS
function playersTab(el, D, params, pageUrl) {
  const board = BOARDS.includes(params.get("board")) ? params.get("board") : "takers";
  const B = D.boards[board];
  const ckeys = new Set(B.columns.map((c) => c.key));
  const int = (k, d) => { const v = params.get(k); return v === null || v === "" || !/^\d+$/.test(v) ? d : Number(v); };
  const st = { group: B.groups.includes(params.get("group")) ? params.get("group") : "", club: params.get("club") || "",
    age_min: int("age_min", null), age_max: int("age_max", null), min: int("min", 900),
    all: params.get("all") === "1",
    sort: ckeys.has(params.get("sort")) || ["name", "age", "minutes"].includes(params.get("sort")) ? params.get("sort") : B.default_sort, dir: params.get("dir") === "asc" ? "asc" : "desc" };
  const body = h("div", { "aria-live": "polite" });
  const count = h("span", { class: "small muted", "data-sp": "count" });
  const boardBtns = h("div", { class: "row", role: "group", "aria-label": "Leaderboard", style: "gap:6px;flex-wrap:wrap" }, BOARDS.map((b) =>
    h("button", { type: "button", class: "ghost small", "aria-pressed": String(b === board), "data-board": b,
      onclick: () => { if (b !== board) navigate(`/set-pieces?tab=players&season=${D.season}&board=${b}`); } }, D.boards[b].label)));
  const numIn = (label, k, ph) => h("label", { class: "small" }, [label, " ", h("input", { type: "number", min: "0", step: "1", inputmode: "numeric", value: st[k] == null ? "" : String(st[k]), placeholder: ph,
    "aria-label": label, "data-filter": k, style: "width:5.5em", onchange: (e) => { const v = e.target.value.trim(); st[k] = v === "" ? (k === "min" ? 0 : null) : Math.max(0, Math.round(Number(v))); draw(); } })]);
  const sel = (label, k, opts) => h("label", { class: "small" }, [label, " ", h("select", { "aria-label": label, "data-filter": k, onchange: (e) => { st[k] = e.target.value; draw(); } },
    opts.map(([v, t]) => h("option", { value: v, selected: String(v) === String(st[k]) }, t)))]);
  const controls = h("div", { class: "controls", role: "group", "aria-label": "Filters", style: "flex-wrap:wrap" }, [
    sel("Position", "group", [["", "all"], ...B.groups.map((g) => [g, GROUP_NOUN[g] || g])]),
    sel("Club", "club", [["", "all"], ...D.clubs.map(([id, name]) => [String(id), name])]),
    numIn("Age from", "age_min", "any"), numIn("to", "age_max", "any"), numIn("Minutes at least", "min", "0"), count]);
  const onSort = (k) => { if (st.sort === k) st.dir = st.dir === "asc" ? "desc" : "asc"; else { st.sort = k; st.dir = k === "name" || k === "age" ? "asc" : "desc"; } draw(); };
  const draw = () => {
    const q = { board, sort: st.sort, dir: st.dir };
    if (st.group) q.group = st.group;
    if (st.club) q.club = st.club;
    if (st.age_min != null) q.age_min = st.age_min;
    if (st.age_max != null) q.age_max = st.age_max;
    if (st.min !== 900) q.min = st.min;
    if (st.all) q.all = "1";
    history.replaceState(null, "", pageUrl(q));
    const rows0 = D.players.filter((p) => B.groups.includes(p.group) && (!st.group || p.group === st.group) && (!st.club || String(p.team_id) === st.club)
      && p.minutes >= (st.min || 0) && (st.age_min == null || (p.age != null && p.age >= st.age_min)) && (st.age_max == null || (p.age != null && p.age <= st.age_max))
      && B.columns.some((c) => c.key in p.values));
    const val = (p) => (st.sort === "name" ? p.name : st.sort === "age" ? p.age : st.sort === "minutes" ? p.minutes : (p.values[st.sort] ?? null));
    const sorted = sortRows(rows0, val, st);
    const rows = st.all ? sorted : sorted.slice(0, 50);
    count.textContent = rows.length < sorted.length ? `Top ${rows.length} of ${sorted.length} players` : `${sorted.length} players`;
    const A = analyst();
    const table = h("table", { class: "ptable small", style: "width:100%", "data-board": board }, [
      h("thead", {}, h("tr", {}, [h("th", { scope: "col" }, "#"), sortTh("Player", "name", st, onSort), sortTh("Age", "age", st, onSort), sortTh("Minutes", "minutes", st, onSort),
        ...B.columns.map((c) => sortTh(c.label, c.key, st, onSort, statusTag(c.status)))])),
      h("tbody", {}, rows.map((p, i) => h("tr", { "data-player-id": String(p.player_id), "data-group": p.group, "data-team-id": String(p.team_id) }, [
        h("td", { class: "num muted" }, String(i + 1)),
        h("th", { scope: "row", style: "text-align:left" }, [h("a", { href: p.tab, "data-link": "player" }, p.name),
          h("div", { class: "tiny muted" }, [h("a", { href: `/club/${p.team_id}?season=${D.season}#setpieces`, "data-link": "club" }, p.team), ` · ${p.group}`]),
          p.also_note ? h("div", { class: "tiny muted", "data-also": "1" }, p.also_note) : null]),
        h("td", { class: "num" }, p.age == null ? "–" : String(p.age)), h("td", { class: "num" }, p.minutes.toLocaleString("en-GB")),
        ...B.columns.map((c) => (c.key in p.values
          ? h("td", { class: "num", "data-col": c.key, "data-value": isNum(p.values[c.key]) ? String(p.values[c.key]) : "" }, nn(h("div", {}, playerCell(c, p.values[c.key])),
            c.key === "sp_goals_p90_shrunk" && A && p.goals_range ? h("div", { class: "tiny muted" }, `90% ${fx(p.goals_range[0], 3)} to ${fx(p.goals_range[1], 3)}`) : null))
          : h("td", { class: "num tiny muted", "data-col": c.key, "data-irrelevant": "1", title: "Not a measure for his position" }, "n/a")))])))]);
    body.replaceChildren(...nn(
      rows.length ? h("div", { class: "tw" }, table) : h("p", { class: "muted" }, "No players match these filters."),
      sorted.length > 50 ? h("p", {}, h("button", { type: "button", class: "ghost small", "data-show-all": st.all ? "1" : "0", onclick: () => { st.all = !st.all; draw(); } },
        st.all ? "Show the top 50" : `Show all ${sorted.length} players`)) : null,
      h("p", { class: "tiny muted" }, `Only measures relevant to a player's position are shown ("n/a" otherwise), as on the player page. "Reliable" = split-half reliability at least 0.4 (judge players on these); "noisy" = repeats poorly, do not judge a player on it. Per-delivery values need 20+ deliveries.${board === "targets" ? " Set-piece goals per 90 are shrunk toward the average because goals are rare." : ""}`),
      A ? h("p", { class: "tiny muted" }, `Reliability: ${B.columns.filter((c) => c.reliability != null).map((c) => `${c.label} ${fx(c.reliability, 2)}`).join("; ")}.`) : null));
  };
  el.append(h("section", { class: "panel", "data-sp": "players" }, [h("h2", { style: "margin-top:0" }, "Player leaderboards"),
    h("p", { class: "small muted" }, { takers: "Who delivers set pieces and how dangerous the deliveries are.", targets: "Who gets on the end of set pieces.", defenders: "Who defends set pieces in his own box (centre-backs and central midfielders).",
      goalkeepers: "Goalkeepers at set pieces: claims and punches (counted together in the saved data), aerials won and clearances in his own box." }[board]),
    boardBtns, controls, body]));
  draw();
}
