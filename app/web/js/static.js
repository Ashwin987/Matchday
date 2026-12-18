// Static mode (public site, src/export_static.py): every /api URL is read from a file in /api/ instead of the server.
// Loaded only when index.html carries <meta name="matchday-static">; the local app (server mode) never imports this file.
// URL -> key = path + query pairs sorted by name then value (encodeURIComponent); key -> file = bundleOf() (same rules as
// bundle_of() in src/export_static.py). Filters, search, Compare and a named departure replacement are applied here to the full
// lists in /api/x/, with the server's rules (app/v3.py, app/v33.py, app/server.py); tests/test_static_export.py and the browser
// pass compare the answers with the server's.

const enc = encodeURIComponent;
const NOT_HERE = "This view is not part of the public site. Run the app locally to see it.";
const NO_MATCH = "Match replays use the raw match event data, which is not published on the public site. Run the app locally to replay a match.";
const GROUPS = ["GK", "CB", "FB", "DM/CM", "AM", "W", "ST"];
const GROUP_NOUN = { GK: "goalkeeper", CB: "centre-back", FB: "full-back", "DM/CM": "central midfielder", AM: "attacking midfielder", W: "winger", ST: "striker" };

function splitUrl(path) {
  const i = path.indexOf("?");
  let p = i < 0 ? path : path.slice(0, i);
  if (p.startsWith("/api/")) p = p.slice(4);
  return [p, new URLSearchParams(i < 0 ? "" : path.slice(i + 1))];
}
const cmp = (a, b) => (a < b ? -1 : a > b ? 1 : 0);
export function canonical(path) {
  const [p, q] = splitUrl(path);
  const pairs = [...q].sort((a, b) => cmp(a[0], b[0]) || cmp(a[1], b[1]));
  return p + (pairs.length ? "?" + pairs.map(([k, v]) => `${enc(k)}=${enc(v)}`).join("&") : "");
}
export function safe(key) {
  let o = "";
  for (const b of new TextEncoder().encode(key.replace(/^\/+/, ""))) {
    const c = String.fromCharCode(b);
    o += b < 128 && /[A-Za-z0-9.\-]/.test(c) ? c : `_${b.toString(16).toUpperCase().padStart(2, "0")}`;
  }
  return o;
}
const PATH_RULES = [[/^\/v3\/player\/(\d+)\/details$/, "pd"], [/^\/v3\/player\/(\d+)$/, "p"], [/^\/v33\/profile\/(\d+)$/, "p"], [/^\/v4\/player-gs\/(\d+)$/, "p"],
  [/^\/v42\/contract\/(\d+)$/, "p"], [/^\/v33\/club-values\/(\d+)$/, "p"], [/^\/players\/(\d+)\/scouting$/, "p"], [/^\/highlights\/(\d+)$/, "h"],
  [/^\/v3\/club\/(\d+)$/, "c"], [/^\/v4\/team\/(\d+)$/, "c"], [/^\/v6\/player\/(\d+)$/, "p"], [/^\/v6\/team\/(\d+)$/, "c"],
  [/^\/v64\/shortlist\/(\d+)$/, "c"], [/^\/v64\/why\/(\d+)$/, "p"],                                       // v6.4
  [/^\/v65\/player\/(\d+)$/, "p"], [/^\/v65\/team\/(\d+)$/, "c"],                                           // v6.5
  [/^\/v67\/player\/(\d+)$/, "p"]];                                                                          // v6.7
const QUERY_RULES = { "/v3/departure": ["player", "p"], "/v3/simulate": ["player", "s"], "/v3/cards": ["team_id", "c"], "/matches": ["team", "c"] };
export function bundleOf(key) {
  const [p, q] = splitUrl(key);
  for (const [rx, b] of PATH_RULES) { const m = p.match(rx); if (m) return `${b}/${m[1]}.json.gz`; }
  if (QUERY_RULES[p]) {
    const [name, b] = QUERY_RULES[p];
    const v = q.get(name);
    if (v !== null && /^-?\d+$/.test(v)) return `${b}/${v}.json.gz`;
  }
  return `g/${safe(key)}.json`;
}

// ---------------------------------------------------------------------------------------------- files
const files = new Map();
async function readFile(rel) {
  const r = await fetch(`/api/${rel}`);
  if (!r.ok) throw new Error(NOT_HERE);
  const buf = new Uint8Array(await r.arrayBuffer());
  let text;
  if (buf[0] === 0x1f && buf[1] === 0x8b) text = await new Response(new Blob([buf]).stream().pipeThrough(new DecompressionStream("gzip"))).text();
  else text = new TextDecoder().decode(buf);       // a host that already unpacked the gzip
  return JSON.parse(text);
}
function load(rel) {
  if (!files.has(rel)) { const p = readFile(rel); files.set(rel, p); p.catch(() => files.delete(rel)); }
  return files.get(rel);
}
function answer(o) {
  if (o && typeof o === "object" && "$error" in o) throw new Error(o.detail || NOT_HERE);
  return o;
}
async function lookup(key) {
  const rel = bundleOf(key);
  const F = await load(rel);
  if (rel.startsWith("g/")) return answer(F);
  let o = F[key];
  if (o && typeof o === "object" && "$same" in o && Object.keys(o).length === 1) o = F[o.$same];
  if (o === undefined) throw new Error(NOT_HERE);
  return answer(o);
}
const clone = (o) => JSON.parse(JSON.stringify(o));

// ---------------------------------------------------------------------------------------------- the server's small rules
const INT = /^\s*[+-]?\d+\s*$/;
function optInt(q, name) {
  const v = q.get(name);
  if (v === null) return null;
  if (!INT.test(v)) throw new Error(`${name} must be a whole number`);
  return parseInt(v, 10);
}
function ageOk(a, lo, hi) {                         // app/v3.py age_ok
  if (lo === null && hi === null) return true;
  if (a === null || a === undefined) return false;
  return (lo === null || a >= lo) && (hi === null || a <= hi);
}
function contractOk(c, f) {                         // app/v3.py contract_ok
  if (f === null || f === "" || f === "all") return true;
  if (!c.contract_known) return false;
  if (f === "12m") return c.contract_months !== null && c.contract_months !== undefined && c.contract_months <= 12;
  if (f === "2030+") return c.contract_year >= 2030;
  return String(c.contract_year) === f;
}
// app/server.py fold: letters with no decomposition first, then NFKD, ASCII only, lower case
const NODECOMP = { "ø": "o", "Ø": "O", "æ": "ae", "Æ": "AE", "ß": "ss", "ł": "l", "Ł": "L", "đ": "d", "Đ": "D", "ı": "i", "œ": "oe", "Œ": "OE", "þ": "th" };
export const pyFold = (s) => [...String(s)].map((c) => NODECOMP[c] ?? c).join("").normalize("NFKD").replace(/[^\x00-\x7f]/g, "").toLowerCase();
const pyTrim = (s) => String(s).trim();
function n1(x) { const s = Number(x).toFixed(1); return s === "-0.0" ? "0.0" : s; }   // app/v3.py n1
function sg1(x) { const s = n1(x); return s === "0.0" ? s : x > 0 ? `+${s}` : `−${s.slice(1)}`; }
function roundHalfEven(x) { const f = Math.floor(x), d = x - f; return d > 0.5 ? f + 1 : d < 0.5 ? f : (f % 2 === 0 ? f : f + 1); }
const thousands = (m) => String(m).replace(/\B(?=(\d{3})+(?!\d))/g, ",");
function percentile(arr, q) {                        // numpy.percentile, method "linear"
  const a = Float64Array.from(arr).sort();
  const n = a.length, vi = (n - 1) * (q / 100);
  const lo = Math.floor(vi), hi = Math.min(lo + 1, n - 1), t = vi - lo;
  const A = a[lo], B = a[hi], d = B - A;
  return t >= 0.5 ? B - d * (1 - t) : A + d * t;
}

// ---------------------------------------------------------------------------------------------- search (/players, /v3/search)
async function searchPlayers(search, limit) {
  const X = await load("x/search.json.gz");
  const key = pyFold(pyTrim(search));
  const hit = key ? X.players.filter((r) => r[0].includes(key)) : X.players;
  return hit.slice(0, limit).map((r) => ({ player_id: r[1], name: r[2], team: r[3], season: r[4], minutes: r[5], has_scouting: r[6], _initials: r[7] }));
}
async function hPlayers(q) {
  const search = q.get("search") ?? "";
  const limit = optInt(q, "limit") ?? 25;
  const res = await searchPlayers(search, limit);
  return { query: search, results: res.map(({ _initials, ...r }) => r) };
}
async function hSearch(q) {
  const s = q.get("q") ?? "";
  const key = pyFold(pyTrim(s));
  const X = await load("x/search.json.gz");
  const pl = key ? await searchPlayers(s, 8) : [];
  return { query: s, players: pl.map(({ _initials, ...r }) => ({ ...r, initials: _initials })),
    clubs: key ? X.clubs.filter((c) => c.key.includes(key)).map((c) => ({ team_id: c.team_id, team: c.team, colours: c.colours })) : [] };
}

// ---------------------------------------------------------------------------------------------- lists filtered here
async function hBargains(q) {
  const amin = optInt(q, "age_min"), amax = optInt(q, "age_max"), wages = optInt(q, "wages"), c0 = q.get("contract");
  if (amin === null && amax === null && c0 === null) return undefined;
  const B = await lookup(wages === null ? "/v3/bargains" : `/v3/bargains?wages=${wages}`);
  if (B.status !== "ready") return B;
  const contract = (B.contract_filters || []).some((f) => f.value === c0) ? c0 : "all";
  const rows = B.rows.filter((r) => ageOk(r.age, amin, amax) && contractOk(r, contract));
  return { ...clone(B), rows: clone(rows), n_shown: rows.length, age_min: amin, age_max: amax, contract, showing: `Showing ${rows.length} of ${B.n_ranked} ranked players` };
}
async function hTransfer(q) {
  const amin = optInt(q, "age_min"), amax = optInt(q, "age_max");
  if (amin === null && amax === null) return undefined;
  const season = q.get("season") ?? "2025-26";
  const T = await lookup(`/v3/transfer?season=${enc(season)}`);
  const rows = T.rows.filter((r) => ageOk(r.age, amin, amax));
  return { ...clone(T), rows: clone(rows), age_min: amin, age_max: amax, showing: `Showing ${rows.length} of ${T.n_all} hidden gems`,
    list_note: rows.some((r) => r.price_note) ? T.list_note : null };
}
async function hPlayersTable(q) {
  const group = q.get("group") ?? "DM/CM", season = q.get("season") ?? "2025-26";
  const amin = optInt(q, "age_min"), amax = optInt(q, "age_max"), mm = optInt(q, "min_minutes") ?? 0;
  if (!GROUPS.includes(group)) throw new Error("unknown position group");
  let T;
  try { T = await load(`x/players/${safe(group)}_${season}.json.gz`); } catch (e) { throw new Error("unknown season"); }
  const seen = new Set(), rows = [];
  for (const r of T.rows) {                          // most minutes first; the server's filters, then its drop_duplicates("player_id")
    if (!(r.minutes >= mm)) continue;
    if (amin !== null && !(r.age !== null && r.age >= amin)) continue;
    if (amax !== null && !(r.age !== null && r.age <= amax)) continue;
    if (seen.has(r.player_id)) continue;
    seen.add(r.player_id); rows.push(r);
  }
  return { ...clone(T), rows: clone(rows), n: rows.length };
}

// ---------------------------------------------------------------------------------------------- Compare (app/v33.py compare)
async function hCompare(q) {
  const raw = q.get("ids");
  if (raw === null) throw new Error("ids must be player ids");
  const toks = raw.split(",").filter((t) => t.trim());
  if (toks.some((t) => !INT.test(t))) throw new Error("ids must be player ids");
  const ids = toks.map((t) => parseInt(t, 10)).filter((i) => i).slice(0, 3);
  if (!ids.length) throw new Error("no players");
  const I = await load("x/cmp/index.json.gz");
  const u0 = I.seasons[String(ids[0])];
  if (!u0) throw new Error("no position unit for the first player");
  const ss = Object.keys(u0).sort();
  let season = q.get("season");
  if (season === null || !ss.includes(season)) season = ss.includes("2025-26") ? "2025-26" : ss[ss.length - 1];
  const g = u0[season];
  const F = await load(`x/cmp/${season}_${safe(g)}.json.gz`);
  const noun = F.group_noun;
  const cols = [], warns = [], vals = [];
  for (const pid of ids) {
    const u = F.cols[String(pid)];
    if (!u) {
      const nm = I.names[String(pid)] ?? String(pid);
      cols.push({ player_id: pid, name: nm, short: nm.trim().split(/\s+/).pop(), missing: true, note: `No ${season} unit` });
      vals.push(null);
      continue;
    }
    const c = { ...u.c };
    if (c.group !== g) {
      c.warning = `${c.name.trim().split(/\s+/).pop()} is compared using ${noun[g]} measures (his position: ${noun[c.group]}).`;
      warns.push(c.warning);
    }
    cols.push(c); vals.push(u.m);
  }
  const leads = new Map(cols.map((c) => [c.player_id, 0]));
  const rows = F.rows.map((R, i) => {
    const cells = vals.map((m) => (m ? { value_text: m[i][0], value: m[i][1], percentile: m[i][2], bar: m[i][3] } : null));
    let lead = null;
    if (!R.context) {
      const bars = cells.map((m, j) => [m, cols[j].player_id]).filter(([m]) => m && m.bar !== null && m.bar !== undefined).map(([m, p]) => [m.bar, p]);
      if (bars.length >= 2) {
        const best = Math.max(...bars.map(([b]) => b));
        const top = bars.filter(([b]) => b === best).map(([, p]) => p);
        if (top.length === 1) { lead = top[0]; if (R.key_measure || F.kl_empty) leads.set(lead, leads.get(lead) + 1); }
      }
    }
    return { ...R, leader: lead, cells };
  });
  const judged = rows.filter((r) => !r.context).length;
  const nkey = rows.filter((r) => r.key_measure).length || judged;
  let summary = cols.filter((c) => !c.missing).map((c) => `${c.short} leads on ${leads.get(c.player_id)} of ${nkey} key measures`).join("; ");
  if (F.small_pool) summary = `${F.small_pool_text}: values only, no leader.`;
  return { season, group: g, noun: noun[g], players: cols, rows, leads: Object.fromEntries([...leads].map(([k, v]) => [String(k), v])), judged, n_key: nkey,
    n_context: rows.length - judged, summary, warnings: warns, pool_text: F.pool_text, small_pool_text: F.small_pool_text,
    note: `Measures for a ${noun[g]} (the first player's position). Context measures have no leader.` };
}

// ---------------------------------------------------------------------------------------------- departures (app/server.py value_departure)
const unitOf = (D, pid, tid) => {                    // his largest unit that season (at that club if given)
  let best = null;
  for (const r of D.rows) if (r[0] === pid && (tid === null || r[1] === tid) && (best === null || r[5] >= best[5])) best = r;
  return best;
};
async function valueDeparture(q) {
  const player = optInt(q, "player"), tid = optInt(q, "team_id"), rep = optInt(q, "replacement");
  const season = q.get("season") ?? "";
  let D;
  try { D = await load(`x/dep/${season}.json.gz`); } catch (e) { throw new Error("no such player-season"); }
  const x = unitOf(D, player, tid);
  if (!x) throw new Error("no such player-season");
  const out = { player: x[2], season, team: x[3], minutes: x[5], k_note: D.k_note, vs_replacement: { points: x[7], lo90: x[8], hi90: x[9] },
    vs_average: { points: x[10], lo90: x[11], hi90: x[12] } };
  if (rep !== null) {
    const ys = q.get("replacement_season") || season;
    let E;
    try { E = ys === season ? D : await load(`x/dep/${ys}.json.gz`); } catch (e) { throw new Error("no such replacement player-season"); }
    const y = unitOf(E, rep, null);
    if (!y) throw new Error("no such replacement player-season");
    const { b, k, B } = D.bk;
    const pts = (x[6] - y[6]) * x[5] / 90 * B.k * B.b;
    const di = D.draws[x[13]], dj = E.draws[y[13]];
    const X = di.map((v, t) => (v - dj[t]) * x[5] / 90 * k[t] * b[t]);
    out.vs_named = { named: y[2], named_season: ys, named_team: y[3], points: pts, lo90: percentile(X, 5), hi90: percentile(X, 95) };
  }
  return out;
}
function departureSentence(d, mode, noun) {           // app/v3.py departure_sentence
  const m = roundHalfEven(d.minutes);
  const o = d[`vs_${mode}`];
  const who = { replacement: `a fringe ${noun}`, average: `an average regular ${noun}` }[mode] || `${o.named} (${o.named_team}, ${o.named_season})`;
  const { lo90: lo, hi90: hi, points: pts } = o;
  let sign, out;
  if (lo > 0) { sign = "lose"; out = `would likely lose between ${n1(lo)} and ${n1(hi)} points (best guess ${n1(pts)})`; }
  else if (hi < 0) { sign = "gain"; out = `would likely gain between ${n1(-hi)} and ${n1(-lo)} points (best guess ${n1(-pts)})`; }
  else { sign = "unclear"; out = `would change by ${sg1(-pts)} points, likely between ${sg1(-hi)} and ${sg1(-lo)}`; }
  const short = o.named ?? who;
  return { mode, scout: `If ${who} played his ${thousands(m)} minutes, ${d.team} ${out}.`, sign,
    analyst: { points: pts, lo90: lo, hi90: hi, minutes: d.minutes, who, who_short: short } };
}
async function hDeparture(q, key) {
  if (q.get("replacement") === null) return undefined;
  const base = new URLSearchParams(q);
  base.delete("replacement"); base.delete("replacement_season");
  const D0 = await lookup(canonical(`/v3/departure?${base}`));
  const d = await valueDeparture(q);
  const out = clone(D0);
  out.vs_named = d.vs_named;
  out.sentences.push(departureSentence({ ...d, vs_named: d.vs_named }, "named", GROUP_NOUN[D0.group]));
  return out;
}

const HANDLERS = { "/players": hPlayers, "/v3/search": hSearch, "/v3/bargains": hBargains, "/v3/transfer": hTransfer, "/v33/players": hPlayersTable,
  "/v33/compare": hCompare, "/v3/departure": hDeparture, "/value/departure": valueDeparture };

export async function staticGet(path) {
  const key = canonical(path);
  const [p, q] = splitUrl(key);
  if (/^\/matches\/\d+$/.test(p)) throw new Error(NO_MATCH);
  if (HANDLERS[p]) { const r = await HANDLERS[p](q, key); if (r !== undefined) return r; }
  return lookup(key);
}
