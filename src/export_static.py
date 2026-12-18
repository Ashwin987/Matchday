"""Static export for the public site (publish task, Part 7): builds a fully static copy of the app in dist/ (git-ignored).

    python src/export_static.py [--out dist] [--only-small]

No network. The app is called in-process (FastAPI TestClient); nothing is recomputed and no frozen file is written.

dist/ layout
    index.html                    the app shell, with <meta name="matchday-static"> so app/web/js/api.js reads files instead of /api
    web/...                       the front end (app/web, unchanged)
    report.html, technical_report.pdf    the technical report (served at /report and /technical_report.pdf)
    api/g/<key>.json              one file per global /api response (the exact server bytes)
    api/<b>/<id>.json.gz          per-player / per-club bundles {canonical URL: response} (gzip; app/web/js/static.js unpacks them)
    api/x/...                     the full lists the browser filters itself (search, players table, compare, departures)
    api/model-cards/<name>        the model cards (plain text, fetched directly by the v1 Models page)
    vercel.json                   SPA fallback and content types

Every /api URL maps to (file, key): key = canonical(URL) = path without /api + "?" + query pairs sorted by name then value (blank values
kept), each part encoded like JavaScript's encodeURIComponent. The file is chosen by bundle_of() here and bundleOf() in static.js (the
two must agree; tests/test_static_export.py checks them on every exported key). Filters that the server applies to a full list
(age, contract, wages-off is a separate file, minimum minutes), free-text search, Compare and a named departure replacement are
applied in the browser from the full lists in api/x/, with the server's rules (static.js); the browser pass checks them against
the FastAPI answers.

Not exported (stated on the page that needs it): /api/matches/<id> (one match's raw event stream) and /api/highlights/<id> with the
highlight reels (event-level clips): the WhoScored/Opta events are not published; in static mode the Highlights tab says
"Event-level highlights are available in the local version." The PNG card gallery (reports/cards/v5) is not part of the app: the in-app Game cards page is exported.
"""
import argparse
import gzip
import hashlib
import json
import re
import shutil
import sys
import time
from pathlib import Path
from urllib.parse import parse_qsl, quote

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "app"
sys.path.insert(0, str(APP))
sys.path.insert(0, str(ROOT / "src"))

SEASONS = ["2024-25", "2025-26", "2026-27"]
VIEWS = ["scout", "analyst"]
VALUE_GROUPS = ["GK", "CB", "FB", "DM/CM", "AM", "W", "ST"]
HL_OPTIONS = ["value", "shots", "ball_wins", "saves"]
KEYS = ROOT / "reports" / "static_export" / "keys.json"
STATIC_META = '<meta name="matchday-static" content="1">'
NO_MATCH_DETAIL = ("Match replays use the raw match event data, which is not published on the public site. "
                   "Run the app locally to replay a match.")


# ---------------------------------------------------------------------------------------------- URL -> (file, key)
def enc(s: str) -> str:
    """JavaScript encodeURIComponent"""
    return quote(s, safe="-_.!~*'()")


def split(url: str) -> tuple[str, list]:
    p, _, q = url.partition("?")
    if p.startswith("/api/"):
        p = p[4:]
    return p, parse_qsl(q, keep_blank_values=True)


def canonical(url: str) -> str:
    p, pairs = split(url)
    pairs = sorted(pairs)
    return p + ("?" + "&".join(f"{enc(k)}={enc(v)}" for k, v in pairs) if pairs else "")


def safe(key: str) -> str:
    """file-name-safe and one-to-one: [A-Za-z0-9.-] kept, every other UTF-8 byte -> _XX"""
    out = []
    for ch in key.lstrip("/"):
        if re.fullmatch(r"[A-Za-z0-9.\-]", ch):
            out.append(ch)
        else:
            out.extend(f"_{b:02X}" for b in ch.encode("utf-8"))
    return "".join(out)


PATH_RULES = [(re.compile(r"^/v3/player/(\d+)/details$"), "pd"), (re.compile(r"^/v3/player/(\d+)$"), "p"),
              (re.compile(r"^/v33/profile/(\d+)$"), "p"), (re.compile(r"^/v4/player-gs/(\d+)$"), "p"),
              (re.compile(r"^/v42/contract/(\d+)$"), "p"), (re.compile(r"^/v33/club-values/(\d+)$"), "p"),
              (re.compile(r"^/players/(\d+)/scouting$"), "p"), (re.compile(r"^/highlights/(\d+)$"), "h"),
              (re.compile(r"^/v3/club/(\d+)$"), "c"), (re.compile(r"^/v4/team/(\d+)$"), "c"),
              (re.compile(r"^/v6/player/(\d+)$"), "p"), (re.compile(r"^/v6/team/(\d+)$"), "c"),                  # v6
              (re.compile(r"^/v64/shortlist/(\d+)$"), "c"), (re.compile(r"^/v64/why/(\d+)$"), "p"),          # v6.4
              (re.compile(r"^/v65/player/(\d+)$"), "p"), (re.compile(r"^/v65/team/(\d+)$"), "c"),            # v6.5
              (re.compile(r"^/v67/player/(\d+)$"), "p")]                                                 # v6.7
QUERY_RULES = {"/v3/departure": ("player", "p"), "/v3/simulate": ("player", "s"), "/v3/cards": ("team_id", "c"), "/matches": ("team", "c")}


def bundle_of(key: str) -> str:
    """the file (relative to dist/api/) that holds this canonical key"""
    p, pairs = split(key)
    for rx, b in PATH_RULES:
        m = rx.match(p)
        if m:
            return f"{b}/{m.group(1)}.json.gz"
    if p in QUERY_RULES:
        name, b = QUERY_RULES[p]
        v = dict(pairs).get(name)
        if v is not None and re.fullmatch(r"-?\d+", v):
            return f"{b}/{v}.json.gz"
    return f"g/{safe(key)}.json"


# ---------------------------------------------------------------------------------------------- writer
def gz(b: bytes) -> bytes:
    return gzip.compress(b, compresslevel=9, mtime=0)


class Out:
    def __init__(self, dist: Path):
        self.dist, self.api = dist, dist / "api"
        self.files = 0
        self.keys = {}                                                   # canonical key -> file (for the test and the manifest)

    def write(self, rel: str, data: bytes):
        f = self.api / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(data)
        self.files += 1

    def bundle(self, rel: str, items: dict):
        """items: key -> response bytes; identical bytes stored once ({"$same": first key})"""
        seen, parts = {}, []
        for k, b in items.items():
            h = hashlib.sha256(b).hexdigest()
            parts.append(json.dumps(k, ensure_ascii=False) + ":" + (json.dumps({"$same": seen[h]}, ensure_ascii=False) if h in seen else b.decode("utf-8")))
            seen.setdefault(h, k)
            self.keys[k] = rel
        self.write(rel, gz(("{" + ",".join(parts) + "}").encode("utf-8")))


class Api:
    def __init__(self):
        from fastapi.testclient import TestClient
        import server
        self.server = server
        self.c = TestClient(server.app, raise_server_exceptions=False)
        self.n = 0

    def get(self, url: str) -> bytes:
        """the exact response body; an error becomes {"$error": status, "detail": ...} (the browser raises it like the server's)"""
        self.n += 1
        r = self.c.get("/api" + url if not url.startswith("/api/") else url)
        if r.status_code == 200 and "json" in r.headers.get("content-type", ""):
            return r.content
        try:
            detail = r.json().get("detail")
        except Exception:
            detail = None
        if not isinstance(detail, str):
            detail = f"{r.status_code} {r.reason_phrase}"
        return json.dumps({"$error": r.status_code, "detail": detail}, ensure_ascii=False).encode("utf-8")

    def obj(self, url: str):
        return json.loads(self.get(url))


def collect(api: Api, out: Out, urls: list[str]) -> dict:
    """fetch every URL, group by file, write; returns {key: bytes} for the globals"""
    files: dict[str, dict] = {}
    for u in urls:
        k = canonical(u)
        rel = bundle_of(k)
        files.setdefault(rel, {})
        if k not in files[rel]:
            files[rel][k] = api.get(k)
    for rel, items in files.items():
        if rel.startswith("g/"):
            (k, b), = items.items()
            out.write(rel, b)
            out.keys[k] = rel
        else:
            out.bundle(rel, items)
    return files


# ---------------------------------------------------------------------------------------------- the browser's full lists (api/x/)
def jdump(o) -> bytes:
    return json.dumps(o, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")


def x_search(api: Api, out: Out):
    """players: the server's search index in its no-filter order (minutes over all seasons, most first); clubs: /teams order"""
    srv = api.server
    S = srv.store()
    import v3 as V3
    idx = S.search_index
    last = S.seasons.sort_values(["season", "minutes"]).groupby("player_id").last()
    hit = idx.assign(minutes=idx.player_id.map(S.seasons.groupby("player_id").minutes.sum())).sort_values("minutes", ascending=False)
    players = [[r.key, int(r.player_id), r.name, srv.js(last.team.get(r.player_id)), srv.js(last.season.get(r.player_id)), float(r.minutes),
                str(int(r.player_id)) in S.scout["cards"], V3.initials(r.name)] for r in hit.itertuples()]
    V = V3.v3()
    clubs = [{"team_id": c["team_id"], "team": c["team"], "colours": V.clubs.get(c["team_id"]), "key": srv.fold(c["team"])} for c in S.teams_j["teams"]]
    out.write("x/search.json.gz", gz(jdump(srv.js({"players": players, "clubs": clubs}))))


def x_players(api: Api, out: Out):
    """/v33/players: every unit of the group-season (min_minutes 0, no age filter, NOT de-duplicated), most minutes first;
    the browser applies min_minutes and age, then keeps each player's first row (the server's drop_duplicates)."""
    import pandas as pd
    import v33
    srv = api.server
    R = v33.d33().rel
    U = v33.d33().U
    for group in R["groups"]:
        G = R["groups"][group]
        for season in sorted(U.season.unique()):
            head = api.obj(f"/v33/players?group={enc(group)}&season={season}&min_minutes=0")
            peers = v33.pool(season, group)
            d = U[(U.season == season) & (U.group == group)]
            keys = list(G["used"])
            rows = []
            P = v33.d33().par
            Rt = v33.d33().ratings
            for x in d.sort_values("minutes", ascending=False).itertuples(index=False):
                xs = pd.Series(x._asdict())
                k3 = (season, int(x.player_id), int(x.team_id))
                par = v33._f(P.PAR.get(k3)) if k3 in P.index else None
                cells = {}
                for k in keys:
                    m = v33.measure(xs, k, G["used"][k], peers)
                    cells[k] = {"v": m["value"], "t": m["value_text"], "p": m["percentile"], "b": m["bar"]}
                ovr = v33._f(Rt.ovr.get(k3)) if k3 in Rt.index else None
                rows.append({"player_id": int(x.player_id), "name": x.player_name, "team": x.team, "team_id": int(x.team_id), "age": v33._f(x.age),
                             "minutes": float(x.minutes), "small_sample": float(x.minutes) < v33.PEER_MIN, "par": par, "ovr": ovr, "cells": cells})
            head["rows"] = srv.js(rows)
            out.write(f"x/players/{safe(group)}_{season}.json.gz", gz(jdump(head)))


def x_compare(api: Api, out: Out):
    """/v33/compare: for each season and measure group, every unit's cells (the server's measure(), its largest unit that season)."""
    import v33
    import v3 as V3
    srv = api.server
    U = v33.d33().U
    R = v33.d33().rel
    units = {}                                                        # player -> {season: group of his largest unit that season}
    for pid, d in U.groupby("player_id"):
        units[str(int(pid))] = {s: d[d.season == s].sort_values("minutes").iloc[-1].group for s in sorted(d.season.unique())}
    names = {str(int(k)): v for k, v in srv.store().player_name.items()}
    out.write("x/cmp/index.json.gz", gz(jdump({"seasons": units, "names": names})))
    for season in sorted(U.season.unique()):
        D = U[U.season == season]
        X = {int(pid): d.sort_values("minutes").iloc[-1] for pid, d in D.groupby("player_id")}
        for g in R["groups"]:
            G = R["groups"][g]
            peers = v33.pool(season, g)
            kl = v33.key_list(g)
            order = [k for k in kl if k in G["used"]] + [k for k in G["used"] if k not in kl]
            x_any = next(iter(X.values()))
            rows = []
            for k in order:
                s = G["used"][k]
                m = v33.measure(x_any, k, s, peers)
                rows.append({"key": k, "label": v33.label(k), "category": m["category"], "context": s.get("role") == "context", "key_measure": k in kl,
                             "flipped": s.get("direction") == "higher is bad", "reliability": m["reliability"], "reliability_word": m["reliability_word"]})
            cols = {}
            for pid, x in X.items():
                cells = []
                for k in order:
                    m = v33.measure(x, k, G["used"][k], peers)
                    cells.append([m["value_text"], m["value"], m["percentile"], m["bar"]])
                cols[str(pid)] = {"c": {"player_id": int(pid), "name": x.player_name, "short": x.player_name.split()[-1], "team": x.team,
                                        "team_id": int(x.team_id), "group": x.group, "minutes": float(x.minutes),
                                        "small_sample": float(x.minutes) < v33.PEER_MIN}, "m": cells}
            sp = v33.small_pool(len(peers))
            o = {"season": season, "group": g, "noun": V3.GROUP_NOUN[g], "rows": rows, "cols": cols, "small_pool": sp, "kl_empty": not kl,
                 "pool_text": v33.pool_text(season, g, len(peers)), "small_pool_text": v33.small_pool_text(g, len(peers)) if sp else None,
                 "group_noun": V3.GROUP_NOUN}
            out.write(f"x/cmp/{season}_{safe(g)}.json.gz", gz(jdump(srv.js(o))))


def x_departure(api: Api, out: Out):
    """/v3/departure and /value/departure with a named replacement: PAR rows at full precision + the 200 bootstrap draws."""
    srv = api.server
    P = srv.store_par()
    par = P.par
    for season in sorted(par.season.unique()):
        d = par[par.season == season]
        rows = [[int(r.player_id), int(r.team_id), r.player_name, r.team, r.group, float(r.minutes), float(r.value_p90), float(r.PAR), float(r.PAR_lo),
                 float(r.PAR_hi), float(r.PAA), float(r.PAA_lo), float(r.PAA_hi), P.idx[(season, int(r.player_id), int(r.team_id))]]
                for r in d.itertuples()]
        need = sorted({r[-1] for r in rows})
        pos = {i: n for n, i in enumerate(need)}
        for r in rows:
            r[-1] = pos[r[-1]]
        o = {"season": season, "rows": rows, "draws": [[float(v) for v in P.draws[i]] for i in need],
             "bk": {"b": [float(v) for v in P.bk["b"]], "k": [float(v) for v in P.bk["k"]], "B": P.bk["B"]}, "k_note": srv.K_NOTE}
        out.write(f"x/dep/{season}.json.gz", gz(jdump(o)))


# ---------------------------------------------------------------------------------------------- enumeration
V64_CLUBS: dict = {}                                                   # v6.4: player id -> the clubs whose shortlist he is on (filled in main)
V64_TEAMS: set = set()


def v64_index():
    try:
        import v64
    except Exception:                                                  # noqa: BLE001
        return
    D = v64.data()
    if D is None:
        return
    for tid, c in D["clubs"].items():
        V64_TEAMS.add(int(tid))
        for s in c["sections"]:
            for x in s["candidates"]:
                V64_CLUBS.setdefault(int(x["player_id"]), []).append(int(tid))


V65_PLAYERS: set = set()                                               # v6.5: players with 1+ non-penalty shot
V65_TEAMS: dict = {}                                                   # v6.5: team id -> seasons with shot data


def v65_index():
    try:
        import v65
    except Exception:                                                  # noqa: BLE001
        return
    D = v65.data()
    if D is None:
        return
    V65_PLAYERS.update(int(k) for k in D["P"])
    for k in D["T"]:
        se, tid = k.split("|")
        V65_TEAMS.setdefault(int(tid), []).append(se)


V67_PLAYERS: set = set()
V67_CLUBS: list = []


def v67_index():
    """v6.7: players with panels and the clubs they cover (app/data/v67)"""
    d = APP / "data" / "v67"
    if not (d / "clubs.json").exists():
        return
    V67_PLAYERS.update(int(f.stem) for f in (d / "players").glob("*.json"))
    V67_CLUBS.extend(sorted(int(k) for k in json.loads((d / "clubs.json").read_text(encoding="utf-8"))["clubs"]))


def player_ids(api: Api) -> list[int]:
    srv = api.server
    import v33
    import v3 as V3
    ids = set(srv.store().search_index.player_id.astype(int)) | set(srv.store_par().par.player_id.astype(int)) | set(v33.d33().U.player_id.astype(int))
    ids |= {int(p["player_id"]) for p in api.obj("/v3/sim-options")["players"]}
    ids |= {int(k) for k in srv.store().scout["cards"]}
    return sorted(ids)


def player_urls(api: Api, pid: int, par_units: list) -> tuple[list, list, list]:
    """(p bundle, pd bundle, h bundle) URLs for one player, as the front end builds them"""
    p, pd_, h = [], [], []
    base = api.obj(f"/v3/player/{pid}?view=scout")
    seasons = base.get("seasons") or []
    variants = []                                                     # every /v3/player response the pages can get
    for v in VIEWS:
        p.append(f"/v3/player/{pid}?view={v}")
        for s in seasons:
            p.append(f"/v3/player/{pid}?view={v}&season={enc(s)}")
    for s in [None] + list(seasons):
        P = base if s is None else api.obj(f"/v3/player/{pid}?view=scout&season={enc(s)}")
        variants.append(P)
    for P in variants:
        ps = P.get("season") or ""
        p.append(f"/v33/profile/{pid}?season={enc(ps)}")
        p.append(f"/v6/player/{pid}?season={enc(ps)}")                # v6: Overview panels, Set pieces tab, Tactic fit
        if P.get("team"):
            p.append(f"/v3/departure?player={pid}&season={enc(ps)}&team_id={P.get('team_id')}")
            p.append(f"/v4/player-gs/{pid}?season={enc(ps)}")
        for v in VIEWS:
            pd_.append(f"/v3/player/{pid}/details?season={enc(ps)}&view={v}")
        hs = P.get("season") or "2025-26"
        for o in [None] + HL_OPTIONS:
            for pen in (False, True):
                h.append(f"/highlights/{pid}?season={hs}" + (f"&option={o}" if o else "") + ("&include_penalties=true" if pen else ""))
    for s, tid in par_units:                                          # club pages: the MVP's departure
        p.append(f"/v3/departure?player={pid}&season={enc(s)}&team_id={tid}")
    p += [f"/v42/contract/{pid}", f"/v33/club-values/{pid}", f"/players/{pid}/scouting"]
    p += [f"/v64/why/{pid}?for={tid}&view={v}" for tid in V64_CLUBS.get(pid, []) for v in VIEWS]   # v6.4: every recommended player x club
    if pid in V65_PLAYERS:
        p.append(f"/v65/player/{pid}")                                # v6.5: Shots panel (every shot, all seasons)
    if pid in V67_PLAYERS:                                            # v6.7: the "At another club" panels (one response, all clubs) and
        p.append(f"/v67/player/{pid}")                                # the full section (?for=) for every club, not only recommended ones
        p += [f"/v64/why/{pid}?for={tid}&view={v}" for tid in V67_CLUBS if tid not in V64_CLUBS.get(pid, []) for v in VIEWS]
    return p, pd_, h


def global_urls(api: Api) -> list[str]:
    u = ["/v3/meta", "/v3/about", "/v3/home", "/v3/hub", "/v3/sim-options", "/v3/results", "/v3/models", "/findings", "/teams", "/movers",
         "/models", "/v4/styles", "/v4/managers", "/v3/bargains", "/v3/bargains?wages=0", "/v6/models"]
    if V65_TEAMS:
        u += ["/v65/models", "/v65/league"] + [f"/v65/league?season={s}" for s in SEASONS] + [f"/v65/players-cols?season={s}" for s in SEASONS]   # v6.5
    for s in SEASONS:
        u += [f"/v6/setpieces?season={s}", f"/clubs?season={s}", f"/value?season={s}&limit=1000", f"/value?season={s}&limit=400", f"/transfer-room?season={s}",
              f"/v3/transfer?season={s}", f"/v6/lists?season={s}"]
        u += [f"/value?season={s}&limit=400&group={enc(g)}" for g in VALUE_GROUPS]
    return u


def team_ids(api: Api) -> list[int]:
    ids = {int(t["team_id"]) for t in api.obj("/teams")["teams"]}
    for s in SEASONS:
        C = api.obj(f"/clubs?season={s}")
        ids |= {int(r["team_id"]) for r in C.get("rows", [])}
    ids |= {int(t["team_id"]) for t in api.obj("/v3/cards?team_id=-1").get("teams", [])}
    return sorted(ids)


def club_urls(tid: int) -> list[str]:
    u = [f"/v3/cards?team_id={tid}"]
    for v in VIEWS:
        u.append(f"/v3/club/{tid}?view={v}")
        u += [f"/v3/club/{tid}?view={v}&season={s}" for s in SEASONS]
    u.append(f"/v4/team/{tid}")
    u += [f"/v4/team/{tid}?season={s}" for s in SEASONS]
    u += [f"/v6/team/{tid}?season={s}" for s in SEASONS]                # v6: finishing, set pieces, tactics
    u += [f"/matches?team={tid}&season={s}" for s in SEASONS]
    if tid in V64_TEAMS:
        u += [f"/v64/shortlist/{tid}?view={v}" for v in VIEWS]          # v6.4: the club's Full shortlist
    u += [f"/v65/team/{tid}?season={s}" for s in V65_TEAMS.get(tid, [])]  # v6.5: Shots for / against per season
    return u


# ---------------------------------------------------------------------------------------------- static files
VERCEL = {
    "cleanUrls": False,
    "trailingSlash": False,
    "rewrites": [
        {"source": "/report", "destination": "/report.html"},
        {"source": "/((?!api/|web/|media/).*)", "destination": "/index.html"},
    ],
    "headers": [
        {"source": "/api/(.*)\\.gz", "headers": [{"key": "Content-Type", "value": "application/gzip"}]},
        {"source": "/api/(.*)\\.json", "headers": [{"key": "Content-Type", "value": "application/json; charset=utf-8"}]},
        {"source": "/api/model-cards/(.*)", "headers": [{"key": "Content-Type", "value": "text/plain; charset=utf-8"}]},
        {"source": "/technical_report.pdf", "headers": [{"key": "Content-Type", "value": "application/pdf"}]},
        {"source": "/(.*)", "headers": [{"key": "X-Content-Type-Options", "value": "nosniff"},
                                        {"key": "Referrer-Policy", "value": "no-referrer"}]},
    ],
}


VERCELIGNORE = ".env*\n.vercel\n.gitignore\n.vercelignore\n"


def copy_static(dist: Path, out: Out, api: Api):
    web = APP / "web"
    shutil.copytree(web, dist / "web", ignore=shutil.ignore_patterns("index.html", "__pycache__"))
    html = (web / "index.html").read_text(encoding="utf-8")
    assert STATIC_META not in html and "<meta charset=\"utf-8\">" in html
    (dist / "index.html").write_text(html.replace("<meta charset=\"utf-8\">", "<meta charset=\"utf-8\">\n" + STATIC_META, 1), encoding="utf-8")
    rep = ROOT / "reports" / "technical_report"
    shutil.copy2(rep / "technical_report.html", dist / "report.html")
    shutil.copy2(rep / "technical_report.pdf", dist / "technical_report.pdf")
    mc = APP / "data" / "model_cards"
    for f in sorted(mc.glob("*")):
        if f.is_file():
            out.write(f"model-cards/{f.name}", f.read_bytes())
    (dist / "vercel.json").write_text(json.dumps(VERCEL, indent=2) + "\n", encoding="utf-8")
    (dist / ".vercelignore").write_text(VERCELIGNORE, encoding="utf-8")   # never upload env files or the link folder


def tree_stats(dist: Path) -> tuple[int, int]:
    fs = [f for f in dist.rglob("*") if f.is_file()]
    return len(fs), sum(f.stat().st_size for f in fs)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "dist"))
    ap.add_argument("--players", type=int, default=0, help="only the first N players (quick check)")
    a = ap.parse_args(argv)
    dist = Path(a.out)
    link = None
    if (dist / ".vercel").is_dir():                                   # the host's project link (vercel link) survives a rebuild
        link = Path(str(dist) + "_vercel_link")
        shutil.move(str(dist / ".vercel"), str(link))
    if dist.exists():
        shutil.rmtree(dist)                                           # dist/ is a build output (git-ignored), rebuilt in full
    dist.mkdir(parents=True)
    if link:
        shutil.move(str(link), str(dist / ".vercel"))
    t0 = time.time()
    api, out = Api(), Out(dist)
    v64_index()                                                        # v6.4: shortlists and why-recommended sections to export
    v65_index()                                                        # v6.5: shot maps for players and teams
    v67_index()                                                        # v6.7: "At another club" panels
    copy_static(dist, out, api)
    collect(api, out, global_urls(api))
    for tid in [-1] + team_ids(api):
        collect(api, out, club_urls(tid) if tid != -1 else ["/v3/cards?team_id=-1"])
    print(f"globals and clubs: {api.n} responses, {time.time() - t0:.0f} s", flush=True)
    x_search(api, out)
    x_players(api, out)
    x_compare(api, out)
    x_departure(api, out)
    print(f"lists: {time.time() - t0:.0f} s", flush=True)
    par = api.server.store_par().par
    units = {}
    for r in par.itertuples():
        units.setdefault(int(r.player_id), []).append((r.season, int(r.team_id)))
    sim = api.obj("/v3/sim-options")
    sim_ids, clubs = {int(p["player_id"]) for p in sim["players"]}, [int(c["team_id"]) for c in sim["clubs"]]
    pids = player_ids(api)
    pids = sorted(set(pids) | set(V64_CLUBS))                          # v6.4: every recommended player has a page with his ?for= sections
    if a.players:
        pids = pids[:a.players] + [p for p in (361822, 123761) if p in pids and p not in pids[:a.players]]
    for i, pid in enumerate(pids, 1):
        p, pd_, h = player_urls(api, pid, units.get(pid, []))
        if pid in sim_ids:
            p_s = [f"/v3/simulate?player={pid}&club={c}" for c in clubs]
            collect(api, out, p_s)
        collect(api, out, p + pd_)                                    # no highlights: event-level clips stay in the local app
        if i % 50 == 0:
            print(f"players {i}/{len(pids)}: {api.n} responses, {time.time() - t0:.0f} s", flush=True)
    KEYS.parent.mkdir(parents=True, exist_ok=True)                    # every exported key -> its file (for the tests; not deployed)
    KEYS.write_text(json.dumps(out.keys, ensure_ascii=False, sort_keys=True), encoding="utf-8")
    n, size = tree_stats(dist)
    summary = {"files": n, "bytes": size, "responses": api.n, "players": len(pids), "seconds": round(time.time() - t0)}
    print(json.dumps(summary), flush=True)
    return summary


if __name__ == "__main__":
    main()
