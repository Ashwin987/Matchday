"""Browser pass for the static site (publish task 7.3), in headless Chromium (already installed; nothing is downloaded).

    python app/screens_static.py [--dist dist] [--base http://127.0.0.1:8790] [--quick] [--out reports/app_screens/static]

Serves dist/ on 127.0.0.1 with the dist/vercel.json rules (src/serve_static.py) and runs the FastAPI app on 127.0.0.1 for comparison.
--base checks a site that is already served (the live check after a deploy: then only that host is allowed; nothing else).
At 1440 and 390 px, in Scout and Analyst view, each page is opened by direct URL and then reloaded: the homepage; the Hub simulator
(Bruno Fernandes, then Leeds picked); six player pages with every tab; the Players table for every position; Clubs and one club;
Teams & styles (style map and the managers section); the Transfer Room; bargains with the age, wages and contract filters; Results;
/models and its OVR card anchor; /about (contact mailto and the two links); /report and the PDF. Per load: a heading, the source
footer, no 'Could not load' / 'not part of the public site' text, no console or page errors, and no request to any other host
(blocked and counted). Also: the visible text of 20 pages equals the FastAPI app's; the answers static.js computes in the browser
(search, filters, Compare, named departures) equal the server's; static.js and src/export_static.py send every exported URL to the
same file. Results: <out>/checks.json; screenshots of the direct loads at 1440 px.
"""
import json
import math
import random
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path
from urllib.parse import quote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import export_static as ex  # noqa: E402
import serve_static  # noqa: E402

ARGS = sys.argv[1:]
arg = lambda k, d=None: ARGS[ARGS.index(k) + 1] if k in ARGS else d  # noqa: E731
DIST = Path(arg("--dist", str(ROOT / "dist")))
LIVE = arg("--base")
QUICK = "--quick" in ARGS
TEXT_ONLY = "--text-only" in ARGS          # redo only the same-text comparison, into the existing checks.json
OUT = Path(arg("--out", str(ROOT / "reports" / "app_screens" / ("live" if LIVE else "static"))))
SPORT, APORT = 8790, 8777
BASE = LIVE.rstrip("/") if LIVE else f"http://127.0.0.1:{SPORT}"
ABASE = f"http://127.0.0.1:{APORT}"
FOOTER = ("Data: match event data from WhoScored (Opta). Estimated values: FootballTransfers. Estimated wages: Salary Sport (value date "
          "2026-12-07). Independent analysis, not affiliated with or endorsed by any club, league or data provider.")
PLAYERS = {"saliba": 361822, "haaland": 315227, "brobbey": 404568, "raya": 276366, "wharton": 430774, "bruno": 123761}
TABS = ["overview", "contract", "highlights", "another", "compare", "details", "setpieces"]
GROUPS = ["GK", "CB", "FB", "DM/CM", "AM", "W", "ST"]
TEXT_JS = "() => (document.getElementById('main') || document.body).innerText"
BAD_TEXT = ["Could not load this page", "Page not found", "not part of the public site"]


def pages() -> dict:
    P = {"home": "/", "hub": f"/hub?player={PLAYERS['bruno']}"}
    for n, pid in PLAYERS.items():
        for t in TABS:
            P[f"{n}_{t}"] = f"/player/{pid}/{t}?season=2025-26"
    for g in GROUPS:
        P[f"players_{g.replace('/', '')}"] = f"/player?group={quote(g, safe='')}&season=2025-26"
    P |= {"clubs": "/clubs", "club_arsenal": "/club/13?season=2025-26", "styles": "/styles", "styles_managers": "/styles?section=managers",
          "styles_team": "/styles/team/13", "transfer": "/transfer?season=2025-26", "bargains": "/bargains", "bargains_age": "/bargains?age_max=25",
          "bargains_wages": "/bargains?wages=0", "bargains_contract": "/bargains?contract=2028",
          "bargains_all_filters": "/bargains?age_min=21&age_max=28&wages=0&contract=2027", "results": "/results",
          "models_ovr": "/models#m-positions", "models": "/models",      # the OVR card (the positions card), opened from another page
          "about": "/about", "report": "/report",
          # v6: a bottom-half club, the Players-table views and the tactic filters
          "club_wolves": "/club/161?season=2025-26", "styles_team_wolves": "/styles/team/161?season=2025-26",
          "players_view_setpieces": "/player?group=CB&season=2025-26&view6=setpieces", "players_view_lowblock": "/player?group=DM%2FCM&season=2025-26&view6=lowblock",
          "players_tactic": "/player?group=ST&season=2025-26&tactic=HIGH_PRESS_433", "transfer_tactic": "/transfer?season=2025-26&tactic=LOW_BLOCK_541",
          "bargains_tactic": "/bargains?tactic=HIGH_PRESS_433", "models_v6": "/models#m-v6-pressure",
          # v6.2: the Set Pieces page (both sub-tabs, every board, another season, a filtered view), a goalkeeper, a club's set pieces
          "set_pieces": "/set-pieces", "set_pieces_players": "/set-pieces?tab=players", "set_pieces_targets": "/set-pieces?tab=players&board=targets",
          "set_pieces_defenders": "/set-pieces?tab=players&board=defenders&season=2026-27", "set_pieces_2024": "/set-pieces?tab=teams&season=2024-25",
          "set_pieces_filtered": "/set-pieces?tab=players&board=takers&group=W&age_max=23&min=1200", "gk_another": "/player/110189/another?season=2025-26",
          "club_setpieces": "/club/13?season=2025-26#setpieces", "models_setpieces": "/models#m-v6-setpieces"}
    return P


SAME_TEXT = ["home", "hub", "saliba_overview", "saliba_compare", "saliba_details", "haaland_overview", "brobbey_contract",
             "wharton_another", "bruno_overview", "raya_contract", "players_CB", "players_ST", "clubs", "club_arsenal", "styles", "transfer", "bargains_all_filters",
             "results", "models", "about", "set_pieces", "set_pieces_players", "gk_another"]


# ---------------------------------------------------------------------------------------------- servers
def wait(url):
    for _ in range(240):
        try:
            urllib.request.urlopen(url, timeout=2)
            return
        except Exception:
            time.sleep(0.5)
    raise SystemExit(f"no answer from {url}")


def api_json(url: str):
    """the FastAPI app's answer (errors -> {"$error": status, "detail": ...}, as exported)"""
    try:
        with urllib.request.urlopen(ABASE + "/api" + url, timeout=60) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        try:
            d = json.loads(e.read()).get("detail")
        except Exception:
            d = None
        return {"$error": e.code, "detail": d if isinstance(d, str) else f"{e.code} {e.reason}"}


def same(a, b, path="") -> list:
    """differences between two JSON values (floats to 1e-9 relative)"""
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                out.append(f"{path}/{k}: only in {'static' if k in a else 'server'}")
            else:
                out += same(a[k], b[k], f"{path}/{k}")
        return out
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return [f"{path}: length {len(a)} vs {len(b)}"]
        return [d for i, (x, y) in enumerate(zip(a, b)) for d in same(x, y, f"{path}[{i}]")]
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool) and not isinstance(b, bool):
        return [] if math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-9) else [f"{path}: {a} vs {b}"]
    return [] if a == b else [f"{path}: {str(a)[:80]!r} vs {str(b)[:80]!r}"]


def computed_urls() -> list[str]:
    """URLs answered by static.js from the full lists, with the server's rules"""
    rnd = random.Random(7)
    u = []
    for q in ["sal", "odegaard", "ødegaard", "bruno", "a", "man", "ars", "son", "é", "zz", "  Haaland ", "o'", "de", "van de", "ben", "j"]:
        u += [f"/v3/search?q={quote(q)}", f"/players?search={quote(q)}&limit=12"]
    u += ["/players?search=Bruno%20Fernandes&limit=1", "/players?search=&limit=25"]
    for a in ["", "&age_max=25", "&age_min=21&age_max=28", "&age_min=30"]:
        for w in ["", "&wages=0"]:
            for c in ["", "&contract=2027", "&contract=2028", "&contract=2030%2B", "&contract=12m", "&contract=all", "&contract=bogus"]:
                q = (a + w + c).lstrip("&")
                if "age" in q or "contract" in q:
                    u.append(f"/v3/bargains?{q}")
    for s in ex.SEASONS:
        for a in ["&age_max=21", "&age_min=19&age_max=22", "&age_min=23"]:
            u.append(f"/v3/transfer?season={s}{a}")
    for g in GROUPS:
        for s in ex.SEASONS:
            for mm in ["0", "900"]:
                u.append(f"/v33/players?group={quote(g, safe='')}&season={s}&min_minutes={mm}")
            u.append(f"/v33/players?group={quote(g, safe='')}&season={s}&min_minutes=900&age_min=20&age_max=25")
    u += ["/v33/players?group=XX&season=2025-26", "/v33/players?group=CB&season=1999-00"]
    V = {s: api_json(f"/value?season={s}&limit=1000")["rows"] for s in ex.SEASONS}
    for s in ex.SEASONS:
        R = V[s]
        for _ in range(12 if QUICK else 40):
            a = rnd.choice(R)
            same_g = [r for r in R if r["group"] == a["group"] and r["player_id"] != a["player_id"]]
            b = rnd.choice(same_g or R)
            c = rnd.choice(R)
            u.append(f"/v33/compare?ids={a['player_id']},{b['player_id']}&season={s}")
            u.append(f"/v33/compare?ids={a['player_id']},{b['player_id']},{c['player_id']}&season={s}")
            u.append(f"/v3/departure?player={a['player_id']}&season={s}&team_id={a['team_id']}&replacement={b['player_id']}")
            u.append(f"/value/departure?player={a['player_id']}&season={s}&team_id={a['team_id']}&replacement={c['player_id']}")
            u.append(f"/value/departure?player={a['player_id']}&season={s}&team_id={a['team_id']}")
    u += ["/v33/compare?ids=361822,315227&season=", "/v33/compare?ids=361822,1&season=2025-26", "/v33/compare?ids=1,361822", "/v33/compare?ids=x",
          "/v3/departure?player=361822&season=2025-26&team_id=13&replacement=315227&replacement_season=2024-25"]
    return u


# ---------------------------------------------------------------------------------------------- main
def main():
    from playwright.sync_api import sync_playwright
    OUT.mkdir(parents=True, exist_ok=True)
    allowed = urlsplit(BASE).hostname
    res = {"base": BASE, "pages": {}, "external_requests": [], "screenshots": [], "same_text": {}, "computed": {}, "bundles": {}, "files": {}}
    httpd = api = None
    if not LIVE:
        httpd = serve_static.serve(DIST, SPORT)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
    api = subprocess.Popen([sys.executable, str(ROOT / "app" / "server.py"), "--port", str(APORT)], cwd=ROOT)
    P = pages()
    try:
        wait(BASE + "/")
        wait(ABASE + "/api/v3/meta")
        for u in ["/v3/home", "/v3/hub", "/v3/sim-options", "/v3/player/123761?view=scout"]:   # warm the app (its first requests build caches;
            api_json(u)                                                                         # two at once on a cold start can fail)
        if TEXT_ONLY:
            old = json.loads((OUT / "checks.json").read_text(encoding="utf-8"))
        with sync_playwright() as p:
            br = p.chromium.launch()

            def ctx(width, view, allow_api=False, still=False):
                c = br.new_context(viewport={"width": width, "height": 900 if width > 600 else 844}, device_scale_factor=1,
                                   reduced_motion="reduce" if still else "no-preference")
                c.add_init_script(f"try {{ localStorage.setItem('matchday.view', '{view}'); sessionStorage.setItem('matchday.models.view', '{view}'); }} catch (e) {{}}")

                def guard(route):
                    h = urlsplit(route.request.url).hostname or ""
                    ok = h == allowed or (allow_api and h == "127.0.0.1")
                    if not ok:
                        res["external_requests"].append(route.request.url)
                        return route.abort()
                    return route.continue_()
                c.route("**/*", guard)
                return c

            def settle(pg, name):
                pg.wait_for_load_state("networkidle")
                if name != "report":
                    pg.wait_for_function("() => { const m = document.querySelector('#main'); return m && !/Loading…/.test(m.innerText) && m.innerText.length > 150; }",
                                         timeout=60000)
                    pg.wait_for_load_state("networkidle")

            # 1. every page, both widths and views, direct and reload
            texts = {}
            widths = () if TEXT_ONLY else (1440, 390)
            for width in widths:
                for view in ("scout", "analyst"):
                    names = list(P) if not (LIVE and QUICK and width == 390) else ["home", "saliba_overview"]
                    c = ctx(width, view)
                    pg = c.new_page()
                    errs = []
                    pg.on("console", lambda m: errs.append(f"console: {m.text}") if m.type == "error" else None)
                    pg.on("pageerror", lambda e: errs.append(f"pageerror: {e}"))
                    for name in names:
                        for how in ("direct", "reload"):
                            errs.clear()
                            try:
                                if how == "direct":
                                    pg.goto(BASE + P[name])
                                else:
                                    pg.reload()
                                settle(pg, name)
                                loaded = True
                            except Exception as e:                    # noqa: BLE001 - recorded
                                errs.append(f"load: {str(e)[:200]}")
                                loaded = False
                            body = pg.evaluate("() => document.body.innerText")
                            txt = pg.evaluate(TEXT_JS)
                            h1 = pg.locator("h1").first
                            r = {"loaded": loaded, "errors": list(errs), "heading": bool(h1.count()) and h1.is_visible(),
                                 "footer": name == "report" or FOOTER in body, "bad_text": [b for b in BAD_TEXT if b in txt],
                                 "url": pg.url.replace(BASE, "")}
                            if name == "hub" and how == "direct" and loaded:
                                O = api_json("/v3/sim-options")
                                leeds = next(x["team_id"] for x in O["clubs"] if x["team"] == "Leeds")
                                pg.select_option("#sim-club", str(leeds))
                                pg.wait_for_function("() => /Leeds/.test(document.querySelector('#main').innerText)", timeout=30000)
                                r["hub_leeds"] = "Bruno" in pg.evaluate(TEXT_JS) and "Leeds" in pg.evaluate(TEXT_JS)
                            if name.endswith("_highlights") and loaded:     # event-level clips stay in the local app
                                r["highlights_local_only"] = "Event-level highlights are available in the local version." in txt and                                     pg.locator("#tabpanel svg").count() == 0
                            if name == "models_ovr" and loaded:
                                pg.wait_for_timeout(600)                         # the page jumps to the card 50 ms after drawing
                                r["anchor"] = pg.evaluate("() => { const e = document.getElementById('m-positions'); if (!e) return false; "
                                                          "const r = e.getBoundingClientRect(); return r.top < innerHeight && r.bottom > 0 && scrollY > 0; }")
                            if name == "about" and loaded:
                                r["links"] = pg.evaluate("() => [...document.querySelectorAll('#main a')].map((a) => a.getAttribute('href'))"
                                                         ".filter((h) => /^mailto:|linkedin\\.com|sports-analytics-site|matchday-two-inky/.test(h))")
                            if name.startswith("bargains") and loaded:
                                r["showing"] = next((ln for ln in txt.splitlines() if ln.startswith("Showing ")), None)
                            res["pages"][f"{name}|{width}|{view}|{how}"] = r
                            if how == "direct":
                                texts[(name, width, view)] = txt
                                if width == 1440 and not LIVE:
                                    f = OUT / f"{name}_{width}_{view}.png"
                                    try:
                                        pg.screenshot(path=str(f), full_page=True, timeout=60000)
                                        res["screenshots"].append(f.relative_to(ROOT).as_posix())
                                    except Exception as e:            # noqa: BLE001
                                        r["errors"].append(f"screenshot: {str(e)[:120]}")
                    c.close()

            # 2. the report PDF and the content types
            c = ctx(1440, "scout")
            if TEXT_ONLY:
                res["files"] = old["files"]
            pg = c.new_page()
            for path in [] if TEXT_ONLY else ["/technical_report.pdf", "/report", "/api/g/" + ex.safe("/v3/meta") + ".json", "/api/x/search.json.gz", "/web/js/main.js",
                         "/api/model-cards/model_card_xg.md", "/player/361822/overview", "/api/missing.json"]:
                r = pg.request.get(BASE + path)
                res["files"][path] = {"status": r.status, "type": r.headers.get("content-type", ""), "bytes": len(r.body())}
            c.close()

            # 3. the same visible text as the FastAPI app (20 pages, 1440 px, both views). Both sites are read with reduced motion, so the
            #    count-up numbers are final (a count-up read mid-animation differs by chance, not by data).
            for view in ("scout", "analyst"):
                cs, ca = ctx(1440, view, still=True), ctx(1440, view, allow_api=True, still=True)
                ps, pa = cs.new_page(), ca.new_page()
                for name in SAME_TEXT:
                    got = []
                    for pg, base in ((ps, BASE), (pa, ABASE)):
                        try:
                            pg.goto(base + P[name])
                            settle(pg, name)
                            got.append(pg.evaluate(TEXT_JS))
                        except Exception as e:                        # noqa: BLE001
                            got.append(f"load failed: {e}")
                    s_, t = got
                    res["same_text"][f"{name}|{view}"] = {"same": s_ == t, "static_chars": len(s_), "app_chars": len(t)}
                    if s_ != t:
                        diff = [f"static: {a!r} | app: {b!r}" for a, b in zip(s_.splitlines(), t.splitlines()) if a != b][:5]
                        res["same_text"][f"{name}|{view}"]["first_differences"] = diff or ["different line counts"]
                cs.close()
                ca.close()

            # 4. answers computed in the browser = the server's; 5. the same file for every exported URL
            if TEXT_ONLY:
                for k in ("pages", "external_requests", "screenshots", "computed", "bundles"):
                    res[k] = old[k]
                br.close()
                raise StopIteration
            c = ctx(1440, "scout")
            pg = c.new_page()
            pg.goto(BASE + "/about")
            settle(pg, "about")
            urls = computed_urls()
            got = pg.evaluate("""async (urls) => { const m = await import('/web/js/static.js'); const out = [];
                for (const u of urls) { try { out.push(await m.staticGet('/api' + u)); } catch (e) { out.push({ $error: 1, detail: e.message }); } }
                return out; }""", urls)
            bad = {}
            for u, g in zip(urls, got):
                s = api_json(u)
                if "$error" in s or "$error" in g:
                    d = [] if ("$error" in s and "$error" in g and (s["detail"] == g["detail"] or u.endswith("ids=x"))) else [f"error: static {g.get('detail')!r} vs server {s.get('detail')!r}"]
                else:
                    if u.startswith("/v33/players?"):                 # the server's order of equal-minute rows is arbitrary (pandas'
                        key = lambda r: (-r["minutes"], r["player_id"], r["team_id"])   # unstable sort); the page sorts the rows itself
                        g, s = {**g, "rows": sorted(g["rows"], key=key)}, {**s, "rows": sorted(s["rows"], key=key)}
                    d = same(g, s)
                if d:
                    bad[u] = d[:5]
            res["computed"] = {"n": len(urls), "mismatches": bad}
            if not LIVE:
                keys = json.loads(ex.KEYS.read_text(encoding="utf-8"))
                ks = sorted(keys)
                js_files = pg.evaluate("async (ks) => { const m = await import('/web/js/static.js'); return ks.map((k) => m.bundleOf(k)); }", ks)
                wrong = [k for k, f in zip(ks, js_files) if f != keys[k]]
                canon = pg.evaluate("async (ks) => { const m = await import('/web/js/static.js'); return ks.map((k) => m.canonical('/api' + k)); }", ks)
                res["bundles"] = {"n": len(ks), "file_mismatches": wrong[:20], "n_file_mismatches": len(wrong),
                                  "canonical_mismatches": [k for k, c2 in zip(ks, canon) if c2 != k][:20]}
            c.close()
            br.close()
    except StopIteration:
        pass
    finally:
        if api:
            api.terminate()
        if httpd:
            httpd.shutdown()
    L = res["pages"]
    res["summary"] = {"loads": len(L), "problems": sorted(k for k, r in L.items() if not r["loaded"] or r["errors"] or not r["heading"] or not r["footer"] or r["bad_text"]),
                      "console_errors": sum(len([e for e in r["errors"] if e.startswith(("console", "pageerror"))]) for r in L.values()),
                      "external_requests": len(res["external_requests"]),
                      "same_text": f"{sum(v['same'] for v in res['same_text'].values())}/{len(res['same_text'])}",
                      "computed_mismatches": len(res["computed"].get("mismatches", {})),
                      "bundle_mismatches": res["bundles"].get("n_file_mismatches")}
    if not LIVE:
        n, b = ex.tree_stats(DIST)
        res["summary"] |= {"dist_files": n, "dist_bytes": b}
    (OUT / "checks.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(res["summary"], indent=1)[:3000])


if __name__ == "__main__":
    main()
