"""Build a self-contained Chalkboard-style event viewer: data/checks/event_viewer.html.

Reads every PASSING match in data/clean/manifest.csv from its output_dir (matches/<season>/<id>/)
(events, lineups, match, verification) and embeds it as JSON. No CDN, no external
libraries, no network. Run: python src/event_viewer.py [--open]
"""
import argparse
import json
import math
import sys
import webbrowser
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CLEAN = ROOT / "data" / "clean"
OUT = ROOT / "data" / "checks" / "event_viewer.html"


def _num(v):
    if v is None or (isinstance(v, float) and math.isnan(v)) or v is pd.NA:
        return None
    return round(float(v), 2)


def _int(v):
    return None if v is None or v is pd.NA or (isinstance(v, float) and math.isnan(v)) else int(v)


class Dict:
    """String -> small int, so repeated names are stored once."""
    def __init__(self):
        self.items, self.index = [], {}

    def __call__(self, s):
        if s not in self.index:
            self.index[s] = len(self.items)
            self.items.append(s)
        return self.index[s]


def build_match(d: Path, types: Dict, quals: Dict, flags: Dict) -> dict:
    """d: the match's output folder (manifest output_dir, data/clean/matches/<season>/<id>/)."""
    ev = pd.read_parquet(d / "events.parquet")
    lu = pd.read_parquet(d / "lineups.parquet")
    mt = pd.read_parquet(d / "match.parquet").iloc[0]
    ver = pd.read_csv(d / "verification.csv")
    home_id = int(mt.home_team_id)

    players = []
    for r in lu.itertuples():
        players.append({"id": int(r.player_id), "name": r.player_name,
                        "side": 0 if r.side == "home" else 1, "pos": r.position,
                        "shirt": _int(r.shirt_no), "starter": bool(r.is_starter),
                        "on": _int(r.sub_on_minute), "off": _int(r.sub_off_minute)})

    events = []
    for r in ev.itertuples():
        if r.x_m is None or pd.isna(r.x_m):
            continue  # no location (bookkeeping events, cards, (0, 0) placeholders): not drawn
        outcome = 1 if r.outcome == "Successful" else 0 if r.outcome == "Unsuccessful" else -1
        q = [quals(x["type"]) for x in json.loads(r.qualifiers)]
        events.append([
            _int(r.minute), _int(r.second), r.period,
            0 if int(r.team_id) == home_id else 1, _int(r.player_id),
            types(r.type), outcome, 1 if r.is_touch else 0,
            _num(r.x_m), _num(r.y_m), _num(r.end_x_m), _num(r.end_y_m),
            _num(r.blocked_x), _num(r.blocked_y), _num(r.goal_mouth_y),
            sorted(set(q), key=q.index), [flags(f) for f in r.dq_flags],
        ])

    v_team, v_player = {0: {}, 1: {}}, {}
    for r in ver.itertuples():
        pair = [int(r.parsed), int(r.page)]
        if r.level == "team":
            v_team[0 if r.team == mt.home_team else 1][r.metric] = pair
        else:
            v_player.setdefault(str(int(r.player_id)), {})[r.metric] = pair

    return {
        "id": int(mid), "home": mt.home_team, "away": mt.away_team,
        "score": f"{int(mt.home_score)}-{int(mt.away_score)}",
        "competition": mt.competition, "season": mt.season,
        "date": str(mt.start_time)[:10], "venue": mt.venue,
        "players": players, "events": events,
        "verify": {"team": v_team, "player": v_player},
    }


def build_data() -> dict:
    manifest = pd.read_csv(CLEAN / "manifest.csv")
    dirs = manifest.loc[(manifest.status == "pass") & manifest.output_dir.notna(), "output_dir"].tolist()
    types, quals, flags = Dict(), Dict(), Dict()
    matches = [build_match(ROOT / d, types, quals, flags) for d in dirs]
    matches.sort(key=lambda m: m["date"], reverse=True)
    return {"types": types.items, "quals": quals.items, "flags": flags.items, "matches": matches}


HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Event Viewer</title>
<style>
:root {
  --bg: #f7f6f2; --surface: #ffffff; --ink: #1f1f1e; --ink-2: #4d4c47; --muted: #6b6a63;
  --line: #e2e0d8; --pitch: #f1f5ee; --pitch-line: #b9b8b0;
  --home: #2a78d6; --away: #eb6834; --accent: #2a78d6; --bad: #b3261e; --good: #1f7a3a;
  --heat: 42, 120, 214;
}
@media (prefers-color-scheme: dark) {
  :root:not([data-theme="light"]) {
    --bg: #141413; --surface: #1a1a19; --ink: #f0efec; --ink-2: #c3c2b7; --muted: #9a998f;
    --line: #2e2e2b; --pitch: #1d221c; --pitch-line: #4a4a45;
    --home: #3987e5; --away: #d95926; --accent: #3987e5; --bad: #f2867e; --good: #6cc68a;
    --heat: 85, 152, 231;
  }
}
:root[data-theme="dark"] {
  --bg: #141413; --surface: #1a1a19; --ink: #f0efec; --ink-2: #c3c2b7; --muted: #9a998f;
  --line: #2e2e2b; --pitch: #1d221c; --pitch-line: #4a4a45;
  --home: #3987e5; --away: #d95926; --accent: #3987e5; --bad: #f2867e; --good: #6cc68a;
  --heat: 85, 152, 231;
}
* { box-sizing: border-box; }
body { margin: 0; background: var(--bg); color: var(--ink);
  font: 14px/1.4 system-ui, -apple-system, "Segoe UI", Roboto, sans-serif; }
header { padding: 14px 16px 8px; display: flex; flex-wrap: wrap; gap: 10px 18px; align-items: center; }
h1 { font-size: 18px; margin: 0 8px 0 0; font-weight: 650; }
select, button { font: inherit; color: var(--ink); background: var(--surface);
  border: 1px solid var(--line); border-radius: 6px; padding: 5px 8px; }
button { cursor: pointer; }
button[aria-pressed="true"] { background: var(--accent); color: #fff; border-color: var(--accent); }
.seg { display: inline-flex; }
.seg button { border-radius: 0; }
.seg button:first-child { border-radius: 6px 0 0 6px; }
.seg button:last-child { border-radius: 0 6px 6px 0; }
.meta { color: var(--muted); }
main { display: grid; grid-template-columns: 200px minmax(0, 1fr) 260px; gap: 14px; padding: 0 16px 24px; }
@media (max-width: 1000px) { main { grid-template-columns: 1fr; } }
.card { background: var(--surface); border: 1px solid var(--line); border-radius: 10px; padding: 10px 12px; }
.card h2 { font-size: 12px; text-transform: uppercase; letter-spacing: .06em; color: var(--muted);
  margin: 4px 0 8px; font-weight: 600; }
#cats button { display: flex; justify-content: space-between; width: 100%; text-align: left;
  border: 0; background: none; padding: 4px 6px; border-radius: 6px; }
#cats button[aria-pressed="true"] { background: var(--accent); color: #fff; }
#cats .n { color: inherit; opacity: .75; font-variant-numeric: tabular-nums; }
label { cursor: pointer; }
.outcomes label { display: block; margin: 3px 0; }
#pitch-wrap { position: relative; }
svg#pitch { width: 100%; height: auto; display: block; background: var(--pitch); border-radius: 10px; }
.legend { display: flex; flex-wrap: wrap; gap: 6px 16px; color: var(--ink-2); font-size: 12px; margin: 8px 2px 0; align-items: center; }
.sw { display: inline-block; width: 10px; height: 10px; border-radius: 50%; margin-right: 5px; vertical-align: -1px; }
.team { margin-bottom: 12px; }
.team-head { display: flex; justify-content: space-between; align-items: center; font-weight: 600; margin-bottom: 4px; }
.team-head .sw { width: 10px; height: 10px; }
.pl { display: grid; grid-template-columns: 18px 22px 1fr auto auto; gap: 4px; align-items: center;
  padding: 2px 4px; border-radius: 5px; font-size: 13px; }
.pl:hover { background: var(--bg); }
.pl .shirt { color: var(--muted); font-variant-numeric: tabular-nums; text-align: right; }
.pl .name { cursor: pointer; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.pl .pos { color: var(--muted); font-size: 11px; }
.pl .cnt { font-variant-numeric: tabular-nums; min-width: 22px; text-align: right; font-weight: 600; }
.pl.off .name, .pl.off .cnt { color: var(--muted); font-weight: 400; }
.small { font-size: 12px; color: var(--muted); }
#panel table { border-collapse: collapse; width: 100%; font-variant-numeric: tabular-nums; }
#panel th, #panel td { padding: 4px 8px; border-bottom: 1px solid var(--line); text-align: right; }
#panel th:first-child, #panel td:first-child { text-align: left; }
#panel th { color: var(--muted); font-weight: 600; font-size: 12px; }
.ok { color: var(--good); } .bad { color: var(--bad); font-weight: 600; }
.panel-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 14px; }
#tip { position: fixed; pointer-events: none; z-index: 10; max-width: 300px; display: none;
  background: var(--surface); color: var(--ink); border: 1px solid var(--line); border-radius: 8px;
  box-shadow: 0 6px 20px rgba(0,0,0,.18); padding: 8px 10px; font-size: 12px; }
#tip .t { font-weight: 650; font-size: 13px; }
#tip .q { color: var(--ink-2); margin-top: 4px; }
#tip .dq { color: var(--bad); margin-top: 4px; }
.heat-note { font-size: 12px; color: var(--ink-2); margin-top: 6px; }
</style>
</head>
<body>
<header>
  <h1>Event Viewer</h1>
  <select id="match" aria-label="Match"></select>
  <span class="seg" role="group" aria-label="Frame">
    <button id="f-own" aria-pressed="true" title="Each team attacking left to right">Own frame</button>
    <button id="f-abs" aria-pressed="false" title="Home attacks left to right; away mirrored">Absolute</button>
  </span>
  <button id="heat" aria-pressed="false">Heatmap</button>
  <span class="meta" id="match-meta"></span>
</header>
<main>
  <section class="card">
    <h2>Event type</h2>
    <div id="cats"></div>
    <h2 style="margin-top:14px">Outcome</h2>
    <div class="outcomes">
      <label><input type="checkbox" id="o-s" checked> Successful</label>
      <label><input type="checkbox" id="o-u" checked> Unsuccessful</label>
    </div>
    <p class="small" id="cat-note"></p>
  </section>
  <section>
    <div id="pitch-wrap">
      <svg id="pitch" viewBox="-3 -3 111 74" role="img" aria-label="Pitch with events"></svg>
    </div>
    <div class="legend" id="legend"></div>
    <div class="card" id="panel" style="margin-top:14px"></div>
  </section>
  <section class="card" id="players"></section>
</main>
<div id="tip"></div>
<script id="data" type="application/json">__DATA__</script>
<script>
"use strict";
const DATA = JSON.parse(document.getElementById("data").textContent);
const T = DATA.types, Q = DATA.quals, F = DATA.flags;
const L = 105, W = 68;
const SHOTS = new Set(["SavedShot", "MissedShots", "Goal", "ShotOnPost"]);
const KEEPER = new Set(["KeeperPickup", "Claim", "Punch", "Smother", "KeeperSweeper", "Save"]);
const METRICS = ["passes", "shots", "tackles attempted", "touches", "interceptions", "clearances", "fouls", "offsides"];

// Event tuple accessors
const E = { min: 0, sec: 1, per: 2, side: 3, pid: 4, type: 5, out: 6, touch: 7,
  x: 8, y: 9, ex: 10, ey: 11, bx: 12, by: 13, gmy: 14, q: 15, dq: 16 };
const typ = e => T[e[E.type]];
const hasQ = (e, name) => e[E.q].some(i => Q[i] === name);

const CATS = [
  { key: "shots", label: "Shots", f: e => SHOTS.has(typ(e)) && !hasQ(e, "OwnGoal"), line: true,
    note: "Own goals are not shots (they are listed under Own goals)." },
  { key: "goals", label: "Goals", f: e => typ(e) === "Goal" && !hasQ(e, "OwnGoal"), line: true },
  { key: "owngoals", label: "Own goals", f: e => typ(e) === "Goal" && hasQ(e, "OwnGoal"),
    note: "Drawn in the own-goal scorer's frame, so they sit at that team's own goal." },
  { key: "passes", label: "Passes", f: e => typ(e) === "Pass", line: true },
  { key: "keypasses", label: "Key passes", f: e => typ(e) === "Pass" && hasQ(e, "KeyPass"), line: true },
  { key: "crosses", label: "Crosses", f: e => typ(e) === "Pass" && hasQ(e, "Cross"), line: true },
  { key: "tackles", label: "Tackles", f: e => typ(e) === "Tackle" },
  { key: "challenge", label: "Dribbled past", f: e => typ(e) === "Challenge" },
  { key: "interceptions", label: "Interceptions", f: e => typ(e) === "Interception" },
  { key: "clearances", label: "Clearances", f: e => (typ(e) === "Clearance" && !hasQ(e, "BlockedCross")) || typ(e) === "Punch",
    note: "Matches the page: blocked crosses excluded, keeper punches included." },
  { key: "blockedcross", label: "Blocked crosses", f: e => typ(e) === "Clearance" && hasQ(e, "BlockedCross") },
  { key: "dribbles", label: "Dribbles", f: e => typ(e) === "TakeOn" },
  { key: "aerials", label: "Aerials", f: e => typ(e) === "Aerial" },
  { key: "fouls", label: "Fouls", f: e => typ(e) === "Foul",
    note: "Successful = foul won, Unsuccessful = foul committed." },
  { key: "recoveries", label: "Ball recoveries", f: e => typ(e) === "BallRecovery" },
  { key: "blocks", label: "Blocked passes", f: e => typ(e) === "BlockedPass" },
  { key: "dispossessed", label: "Dispossessed", f: e => typ(e) === "Dispossessed" },
  { key: "keeper", label: "Keeper actions", f: e => KEEPER.has(typ(e)) },
  { key: "offsides", label: "Offsides", f: e => typ(e) === "OffsideGiven" },
  { key: "errors", label: "Errors", f: e => typ(e) === "Error" },
  { key: "touches", label: "Touches", f: e => e[E.touch] === 1 },
  { key: "all", label: "All events", f: e => true },
];

const state = { m: 0, frame: "own", heat: false, cat: "shots", ok: true, ko: true, sel: new Set() };
const $ = id => document.getElementById(id);
const esc = s => String(s ?? "").replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const match = () => DATA.matches[state.m];
const cat = () => CATS.find(c => c.key === state.cat);
const outcomeOk = e => (e[E.out] === 1 && state.ok) || (e[E.out] === 0 && state.ko) || e[E.out] === -1;

// Own frame: the acting team attacks left to right, y up = its left.
// Absolute: home as in own frame, away mirrored (x -> 105 - x, y -> 68 - y).
function pt(e, x, y) {
  if (x == null || y == null) return null;
  if (state.frame === "abs" && e[E.side] === 1) { x = L - x; y = W - y; }
  return [x, W - y]; // SVG y grows downward
}
function endPoint(e) {
  if (SHOTS.has(typ(e))) {
    if (e[E.bx] != null) return pt(e, e[E.bx], e[E.by]);
    if (e[E.gmy] != null) return pt(e, L, e[E.gmy]);
    return null;
  }
  return pt(e, e[E.ex], e[E.ey]);
}

function pitchSVG() {
  const s = 'fill="none" stroke="var(--pitch-line)" stroke-width="0.25"';
  let g = `<rect x="0" y="0" width="${L}" height="${W}" ${s}/>`;
  g += `<line x1="${L / 2}" y1="0" x2="${L / 2}" y2="${W}" ${s}/>`;
  g += `<circle cx="${L / 2}" cy="${W / 2}" r="9.15" ${s}/><circle cx="${L / 2}" cy="${W / 2}" r="0.3" fill="var(--pitch-line)"/>`;
  for (const [x0, k] of [[0, 1], [L, -1]]) {
    const px = k === 1 ? x0 : x0 - 16.5, sx = k === 1 ? x0 : x0 - 5.5, gx = k === 1 ? x0 - 1.5 : x0;
    g += `<rect x="${px}" y="${W / 2 - 20.16}" width="16.5" height="40.32" ${s}/>`;
    g += `<rect x="${sx}" y="${W / 2 - 9.16}" width="5.5" height="18.32" ${s}/>`;
    g += `<rect x="${gx}" y="${W / 2 - 3.66}" width="1.5" height="7.32" ${s}/>`;
    g += `<circle cx="${x0 + k * 11}" cy="${W / 2}" r="0.3" fill="var(--pitch-line)"/>`;
    const ax = x0 + k * 16.5, dy = Math.sqrt(9.15 ** 2 - 5.5 ** 2);
    g += `<path d="M ${ax} ${W / 2 - dy} A 9.15 9.15 0 0 ${k === 1 ? 1 : 0} ${ax} ${W / 2 + dy}" ${s}/>`;
  }
  return g;
}

function filtered() {
  const c = cat();
  return match().events.map((e, i) => [e, i]).filter(([e]) => c.f(e) && outcomeOk(e));
}

function heatSVG(evs) {
  const cell = 3, nx = Math.ceil(L / cell), ny = Math.ceil(W / cell);
  const grid = Array.from({ length: ny }, () => new Float64Array(nx));
  for (const [e] of evs) {
    const p = pt(e, e[E.x], e[E.y]); if (!p) continue;
    const i = Math.min(nx - 1, Math.floor(p[0] / cell)), j = Math.min(ny - 1, Math.floor(p[1] / cell));
    grid[j][i] += 1;
  }
  // Gaussian smoothing, sigma = 1 cell (3 m), kernel radius 3 cells.
  const R = 3, sig = 1, k = [];
  for (let d = -R; d <= R; d++) k.push(Math.exp(-(d * d) / (2 * sig * sig)));
  const tmp = grid.map(row => row.map((_, i) => k.reduce((a, w, t) => { const ii = i + t - R; return a + (ii >= 0 && ii < nx ? row[ii] * w : 0); }, 0)));
  const out = tmp.map((row, j) => row.map((_, i) => k.reduce((a, w, t) => { const jj = j + t - R; return a + (jj >= 0 && jj < ny ? tmp[jj][i] * w : 0); }, 0)));
  const max = Math.max(...out.map(r => Math.max(...r)));
  if (!(max > 0)) return "";
  let g = "";
  for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
    const v = out[j][i] / max; if (v < 0.03) continue;
    const h = Math.min(cell, W - j * cell);
    g += `<rect x="${i * cell}" y="${j * cell}" width="${cell}" height="${h}" fill="rgba(var(--heat), ${(0.08 + 0.82 * v).toFixed(3)})"/>`;
  }
  return g;
}

function drawPitch() {
  const m = match(), c = cat();
  const evs = filtered().filter(([e]) => state.sel.has(e[E.pid]));
  let g = pitchSVG();
  if (state.heat) {
    g += heatSVG(evs);
  } else {
    let lines = "", dots = "";
    for (const [e, i] of evs) {
      const p = pt(e, e[E.x], e[E.y]); if (!p) continue;
      const col = e[E.side] === 0 ? "var(--home)" : "var(--away)";
      const okk = e[E.out] !== 0, goal = typ(e) === "Goal";
      if (c.line || SHOTS.has(typ(e)) || typ(e) === "Pass") {
        const q = endPoint(e);
        if (q) lines += `<line x1="${p[0]}" y1="${p[1]}" x2="${q[0]}" y2="${q[1]}" stroke="${col}" stroke-width="${goal ? 0.35 : 0.22}" stroke-opacity="${okk ? 0.85 : 0.45}" ${okk ? "" : 'stroke-dasharray="0.8 0.6"'}/>`;
      }
      const r = goal ? 1.25 : 0.8;
      dots += `<circle data-i="${i}" cx="${p[0]}" cy="${p[1]}" r="${r}" fill="${okk ? col : "var(--pitch)"}" stroke="${okk ? "var(--pitch)" : col}" stroke-width="${okk ? 0.25 : 0.35}"/>`;
      if (e[E.dq].length) dots += `<circle cx="${p[0]}" cy="${p[1]}" r="${r + 0.7}" fill="none" stroke="var(--bad)" stroke-width="0.2" stroke-dasharray="0.5 0.4" pointer-events="none"/>`;
    }
    g += lines + dots;
  }
  const dir = state.frame === "own" ? "Each team attacks →" : `${m.home} attacks → · ${m.away} attacks ←`;
  g += `<text x="${L / 2}" y="${W + 2.4}" text-anchor="middle" font-size="1.8" fill="var(--muted)">${esc(dir)}</text>`;
  $("pitch").innerHTML = g;

  const lg = state.heat
    ? `<span><b>${evs.length}</b> ${esc(c.label.toLowerCase())} · density of the selected players' actions</span>`
    : `<span><span class="sw" style="background:var(--home)"></span>${esc(m.home)}</span>
       <span><span class="sw" style="background:var(--away)"></span>${esc(m.away)}</span>
       <span><span class="sw" style="background:var(--muted)"></span>filled = successful</span>
       <span><span class="sw" style="border:1.5px solid var(--muted)"></span>hollow / dashed = unsuccessful</span>
       ${state.cat === "shots" || state.cat === "goals" ? "<span>large = goal · line ends at block / save point or goal-line crossing</span>" : ""}
       <span>dashed red ring = data-quality flag</span><span><b>${evs.length}</b> shown</span>`;
  $("legend").innerHTML = lg + (state.heat ? `<div class="heat-note" style="flex-basis:100%">Heatmap: where actions happened, not where the player stood. 3 m cells, Gaussian smoothing (σ = 3 m).</div>` : "");
}

function drawCats() {
  const evs = match().events.filter(e => state.sel.has(e[E.pid]) && outcomeOk(e));
  $("cats").innerHTML = CATS.map(c => {
    const n = evs.filter(c.f).length;
    return `<button data-cat="${c.key}" aria-pressed="${c.key === state.cat}"><span>${esc(c.label)}</span><span class="n">${n}</span></button>`;
  }).join("");
  $("cat-note").textContent = cat().note || "";
}

function drawPlayers() {
  const m = match(), counts = {};
  for (const [e] of filtered()) counts[e[E.pid]] = (counts[e[E.pid]] || 0) + 1;
  let html = "<h2>Players</h2>";
  for (const side of [0, 1]) {
    const ps = m.players.filter(p => p.side === side)
      .sort((a, b) => (b.starter - a.starter) || ((a.on ?? 0) - (b.on ?? 0)));
    const all = ps.every(p => state.sel.has(p.id));
    html += `<div class="team"><div class="team-head"><span><span class="sw" style="background:var(${side ? "--away" : "--home"})"></span>${esc(side ? m.away : m.home)}</span>
      <label class="small"><input type="checkbox" data-all="${side}" ${all ? "checked" : ""}> Select all</label></div>`;
    for (const p of ps) {
      const pos = p.starter ? p.pos : (p.on != null ? `Sub ${p.on}'` : "Unused");
      const n = counts[p.id] || 0, on = state.sel.has(p.id);
      html += `<div class="pl ${on ? "" : "off"}"><input type="checkbox" data-pid="${p.id}" ${on ? "checked" : ""} aria-label="${esc(p.name)}">
        <span class="shirt">${p.shirt ?? ""}</span><span class="name" data-solo="${p.id}" title="Show only ${esc(p.name)}">${esc(p.name)}</span>
        <span class="pos">${esc(pos)}${p.off != null ? ` ↓${p.off}'` : ""}</span><span class="cnt">${n}</span></div>`;
    }
    html += "</div>";
  }
  html += `<p class="small">Click a name to show only that player. Count = selected event type and outcome.</p>`;
  $("players").innerHTML = html;
}

function verifyTable(rows, title) {
  let h = `<div><h2>${esc(title)}</h2><table><tr><th>Metric</th><th>Ours</th><th>Page</th><th></th></tr>`;
  for (const k of METRICS) {
    const v = rows[k]; if (!v) continue;
    const ok = v[0] === v[1];
    h += `<tr><td>${k}</td><td>${v[0]}</td><td>${v[1]}</td><td class="${ok ? "ok" : "bad"}">${ok ? "✓ match" : (v[0] - v[1] > 0 ? "+" : "") + (v[0] - v[1])}</td></tr>`;
  }
  return h + "</table></div>";
}

function drawPanel() {
  const m = match(), sel = m.players.filter(p => state.sel.has(p.id));
  let h;
  if (sel.length === 1) {
    const p = sel[0], evs = m.events.filter(e => e[E.pid] === p.id);
    const per = CATS.filter(c => c.key !== "all").map(c => {
      const a = evs.filter(c.f), s = a.filter(e => e[E.out] === 1).length, u = a.filter(e => e[E.out] === 0).length;
      return a.length ? `<tr><td>${esc(c.label)}</td><td>${a.length}</td><td>${s}</td><td>${u}</td></tr>` : "";
    }).join("");
    h = `<div class="panel-grid">${verifyTable(m.verify.player[p.id] || {}, `${p.name}: ours vs page`)}
      <div><h2>${esc(p.name)}: all event types</h2><table><tr><th>Type</th><th>Total</th><th>Succ.</th><th>Unsucc.</th></tr>${per}</table></div></div>`;
  } else {
    h = `<div class="panel-grid">${verifyTable(m.verify.team[0], `${m.home}: ours vs page`)}${verifyTable(m.verify.team[1], `${m.away}: ours vs page`)}</div>
      <p class="small">${sel.length} players selected. Select one player to see their own totals against the page.</p>`;
  }
  $("panel").innerHTML = h;
}

function render() {
  const m = match();
  $("match-meta").textContent = `${m.competition} ${m.season} · ${m.date} · ${m.venue} · ${m.home} ${m.score} ${m.away}`;
  $("f-own").setAttribute("aria-pressed", state.frame === "own");
  $("f-abs").setAttribute("aria-pressed", state.frame === "abs");
  $("heat").setAttribute("aria-pressed", state.heat);
  drawCats(); drawPitch(); drawPlayers(); drawPanel();
}

function selectMatch(i) {
  state.m = i;
  state.sel = new Set(match().players.map(p => p.id));
  render();
}

// Wiring
$("match").innerHTML = DATA.matches.map((m, i) =>
  `<option value="${i}">${esc(m.date)} · ${esc(m.home)} ${esc(m.score)} ${esc(m.away)}</option>`).join("");
$("match").onchange = e => selectMatch(+e.target.value);
$("f-own").onclick = () => { state.frame = "own"; render(); };
$("f-abs").onclick = () => { state.frame = "abs"; render(); };
$("heat").onclick = () => { state.heat = !state.heat; render(); };
$("o-s").onchange = e => { state.ok = e.target.checked; render(); };
$("o-u").onchange = e => { state.ko = e.target.checked; render(); };
$("cats").onclick = e => { const b = e.target.closest("button[data-cat]"); if (b) { state.cat = b.dataset.cat; render(); } };
$("players").onclick = e => {
  const t = e.target;
  if (t.dataset.solo) { state.sel = new Set([+t.dataset.solo]); render(); }
};
$("players").onchange = e => {
  const t = e.target;
  if (t.dataset.pid) { const id = +t.dataset.pid; t.checked ? state.sel.add(id) : state.sel.delete(id); }
  if (t.dataset.all !== undefined) {
    for (const p of match().players.filter(p => p.side === +t.dataset.all)) t.checked ? state.sel.add(p.id) : state.sel.delete(p.id);
  }
  render();
};

const tip = $("tip");
$("pitch").addEventListener("mousemove", ev => {
  const c = ev.target.closest("circle[data-i]");
  if (!c) { tip.style.display = "none"; return; }
  const m = match(), e = m.events[+c.dataset.i];
  const p = m.players.find(p => p.id === e[E.pid]);
  const team = e[E.side] ? m.away : m.home;
  const out = e[E.out] === 1 ? "Successful" : e[E.out] === 0 ? "Unsuccessful" : "";
  const qn = e[E.q].map(i => Q[i]);
  tip.innerHTML = `<div class="t">${e[E.min]}:${String(e[E.sec] ?? 0).padStart(2, "0")} · ${esc(p ? p.name : "(no player)")}</div>
    <div>${esc(team)} · ${esc(typ(e))}${out ? " · " + out : ""}</div>
    ${qn.length ? `<div class="q">${qn.map(esc).join(", ")}</div>` : ""}
    ${e[E.dq].length ? `<div class="dq">⚑ ${e[E.dq].map(i => esc(F[i])).join(", ")}</div>` : ""}`;
  tip.style.display = "block";
  const x = Math.min(ev.clientX + 14, window.innerWidth - tip.offsetWidth - 8);
  const y = Math.min(ev.clientY + 14, window.innerHeight - tip.offsetHeight - 8);
  tip.style.left = x + "px"; tip.style.top = y + "px";
});
$("pitch").addEventListener("mouseleave", () => { tip.style.display = "none"; });

selectMatch(0);
</script>
</body>
</html>
"""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--open", action="store_true", help="open the page in the default browser")
    args = ap.parse_args()
    data = build_data()
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(HTML.replace("__DATA__", payload), encoding="utf-8")
    n = sum(len(m["events"]) for m in data["matches"])
    print(f"wrote {OUT} ({OUT.stat().st_size / 1e6:.2f} MB): {len(data['matches'])} matches, {n} located events")
    if args.open:
        webbrowser.open(OUT.as_uri())
    return 0


if __name__ == "__main__":
    sys.exit(main())
