"""v6.2 browser pass in headless Chromium (already installed; nothing is downloaded).

    python app/screens_v62.py [--port 8778]

Starts the app on 127.0.0.1 and opens, at 1440 px and 390 px in Scout and Analyst view: /set-pieces (Teams sub-tab with the league table,
chart and top-5 cards; Players sub-tab with each leaderboard and a filtered view), a goalkeeper (Pickford: Overview and At another club),
Saka (Overview, Set pieces tab, At another club), Arsenal's club page at its set pieces, the Players table with a goalkeeper tactic filter,
the Transfer Room (hidden gems and bargains with the tactic filter) and /models (set-piece and pressure cards). Every /set-pieces load is
also reloaded and checked again. Per-load checks as app/screens_v6.py (heading, no None / null / NaN, no raw keys, no console or page errors,
every request to a host other than 127.0.0.1 blocked and counted) plus the v6.2 rules. At 1440 px Scout it also clicks a sort header and
changes a filter. Screenshots to reports/app_screens/v6_2/; results to checks.json.
"""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))
sys.path.insert(0, str(ROOT / "src"))
import screens_final as sf  # noqa: E402
import screens_v4 as s4  # noqa: E402

OUT = ROOT / (sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else "reports/app_screens/v6_2")   # v6.3 reruns it into its own folder
PORT = int(sys.argv[sys.argv.index("--port") + 1]) if "--port" in sys.argv else 8778
BASE = f"http://127.0.0.1:{PORT}"
sf.BASE = BASE
V6 = ROOT / "app" / "data" / "v6"
SP = json.loads((V6 / "setpieces.json").read_text(encoding="utf-8"))
M6 = json.loads((V6 / "models.json").read_text(encoding="utf-8"))
REL = json.loads((V6 / "relevance.json").read_text(encoding="utf-8"))
GK_MSG = "Tactic fit isn't available for goalkeepers: too few distinct style measures to build a reliable profile."
BORDER = "Borderline: reliability 0.43, just above the 0.4 threshold; a confirmatory test is pending."
GK, SAKA, ARSENAL = 110189, 367185, 13


def pages() -> dict:
    return {
        "sp_teams": "/set-pieces",
        "sp_teams_2024": "/set-pieces?tab=teams&season=2024-25",
        "sp_takers": "/set-pieces?tab=players",
        "sp_targets": "/set-pieces?tab=players&board=targets",
        "sp_defenders": "/set-pieces?tab=players&board=defenders",
        "sp_goalkeepers": "/set-pieces?tab=players&board=goalkeepers",          # v6.3
        "emi_overview": "/player/102248/overview?season=2025-26",                  # v6.3: Aston Villa in 2025-26
        "emi_setpieces": "/player/102248/setpieces?season=2025-26",
        "villa_club": "/club/24?season=2025-26#setpieces",
        "chelsea_club": "/club/15?season=2025-26#setpieces",
        "hub": "/hub",
        "sp_takers_all": "/set-pieces?tab=players&board=takers&all=1&season=2024-25",
        "sp_filtered": "/set-pieces?tab=players&board=targets&group=CB&age_max=25&min=1500",
        "gk_overview": f"/player/{GK}/overview?season=2025-26",
        "gk_another": f"/player/{GK}/another?season=2025-26",
        "saka_overview": f"/player/{SAKA}/overview?season=2025-26",
        "saka_setpieces": f"/player/{SAKA}/setpieces?season=2025-26",
        "saka_another": f"/player/{SAKA}/another?season=2025-26",
        "club_setpieces": f"/club/{ARSENAL}?season=2025-26#setpieces",
        "players_gk_tactic": "/player?group=GK&season=2025-26&tactic=HIGH_PRESS_433",
        "transfer": "/transfer?season=2025-26&tactic=LOW_BLOCK_541",
        "bargains": "/bargains?tactic=HIGH_PRESS_433",
        "models_setpieces": "/models#m-v6-setpieces",
        "models_pressure": "/models#m-v6-pressure",
    }


def q(path: str) -> dict:
    from urllib.parse import parse_qs, urlparse
    return {k: v[0] for k, v in parse_qs(urlparse(path).query).items()}


def sp_checks(pg, name, path, txt) -> list:
    P = []
    has = lambda sel: pg.locator(sel).count() > 0  # noqa: E731
    Q = q(path)
    season = Q.get("season", "2025-26")
    S = SP["seasons_data"][season]
    if SP["headline"]["text"] not in txt:
        P.append("headline missing")
    if "penalties are excluded" not in txt:
        P.append("set-piece definition missing")
    nav = [x.strip().upper() for x in pg.locator("nav.modes a").all_inner_texts()]
    if "SET PIECES" not in nav or nav.index("SET PIECES") != nav.index("TRANSFER ROOM") + 1 or nav[nav.index("SET PIECES") + 1] != "RESULTS":
        P.append(f"nav order: {nav}")
    if pg.locator("nav.modes a[aria-current=page]").get_attribute("data-mode") != "setpieces":
        P.append("SET PIECES not marked current")
    if Q.get("tab", "teams") == "teams":
        rows = pg.locator("[data-sp='team-table'] tbody tr").evaluate_all("(rs) => rs.map((r) => [Number(r.dataset.teamId), r.dataset.half, [...r.querySelectorAll('td[data-col]')].map((c) => [c.dataset.col, c.dataset.value])])")
        if len(rows) != len(S["teams"]):
            P.append(f"team rows {len(rows)} != {len(S['teams'])}")
        byid = {t["team_id"]: t for t in S["teams"]}
        for tid, half, cells in rows:
            t = byid.get(tid)
            if t is None or half != (t["half"] or ""):
                P.append(f"team {tid}: unknown or half mismatch")
                continue
            for k, v in cells:
                if (t[k] is None) != (v == "") or (t[k] is not None and abs(float(v) - t[k]) > 1e-9):
                    P.append(f"team {tid} {k}: page {v} vs file {t[k]}")
        if pg.locator("[data-sp='chart'] circle[data-team-id]").count() != sum(1 for t in S["teams"] if t["position"] is not None):
            P.append("chart dots != teams")
        if pg.locator("[data-sp='chart'] [data-avg]").count() != 2:
            P.append("chart group averages missing")
        for k, ids in (("best-attack", S["best_attack"]), ("best-defence", S["best_defence"])):
            got = [int(x) for x in pg.locator(f"[data-sp='{k}'] li").evaluate_all("(ls) => ls.map((l) => l.dataset.teamId)")]
            if got != ids:
                P.append(f"{k}: {got} vs {ids}")
        hrefs = pg.locator("[data-sp='team-table'] a[data-link=club]").evaluate_all("(as) => as.map((a) => a.getAttribute('href'))")
        if not hrefs or not all(h.startswith("/club/") and h.endswith("#setpieces") for h in hrefs):
            P.append("team rows do not link to club set pieces")
    else:
        board = Q.get("board", "takers")
        B = SP["boards"][board]
        if pg.locator(f"button[data-board='{board}'][aria-pressed=true]").count() != 1:
            P.append("board button not pressed")
        hdr = " ".join(pg.locator("table.ptable thead th").all_inner_texts())
        for c in B["columns"]:
            if c["label"] not in hdr:
                P.append(f"column {c['label']} missing")
        if any(c["status"] == "noisy" for c in B["columns"]) and "noisy" not in hdr:
            P.append("noisy badge missing")
        mn = int(Q.get("min", 900))
        pl = {p["player_id"]: p for p in S["players"]}
        rows = pg.locator("table.ptable tbody tr").evaluate_all("(rs) => rs.map((r) => [Number(r.dataset.playerId), [...r.querySelectorAll('td[data-col]')].map((c) => [c.dataset.col, c.dataset.irrelevant ? null : c.dataset.value])])")
        expect = [p for p in S["players"] if p["group"] in B["groups"] and p["minutes"] >= mn and (not Q.get("group") or p["group"] == Q["group"])
                  and (not Q.get("age_max") or (p["age"] is not None and p["age"] <= int(Q["age_max"]))) and any(c["key"] in p["values"] for c in B["columns"])]
        want = len(expect) if Q.get("all") == "1" else min(50, len(expect))
        if len(rows) != want:
            P.append(f"{len(rows)} rows vs {want} expected from the file")
        sk = B["default_sort"]                                          # the rows shown are the top of the full filtered list
        top = sorted((p[ "values"].get(sk) for p in expect if p["values"].get(sk) is not None), reverse=True)[:want]
        shown = [pl[pid]["values"].get(sk) for pid, _ in rows if pid in pl and pl[pid]["values"].get(sk) is not None]
        if Q.get("sort") is None and sorted(shown, reverse=True) != top[:len(shown)]:
            P.append("rows are not the top of the filtered list")
        for pid, cells in rows:
            p = pl.get(pid)
            if p is None or pid not in {x["player_id"] for x in expect}:
                P.append(f"player {pid} should not be listed")
                continue
            rel = set(REL["set_pieces"].get(p["group"], []))
            for k, v in cells:
                base = {"deliveries": "set_pieces_taken_p90", "corners": "corners_taken_p90", "dfk_shots": "dfk_shots_p90", "sp_goals": "sp_goals_p90_shrunk",
                        "sp_gk_claims": "sp_gk_claims_p90"}.get(k, k)
                if v is not None and base not in rel:
                    P.append(f"{p['name']} ({p['group']}): {k} shown but not relevant")
                if v is not None and k in p["values"] and ((p["values"][k] is None) != (v == "") or (p["values"][k] is not None and abs(float(v) - p["values"][k]) > 1e-9)):
                    P.append(f"{p['name']} {k}: page {v} vs file {p['values'][k]}")
                if v is None and k in p["values"]:
                    P.append(f"{p['name']} {k}: relevant value hidden")
        hrefs = pg.locator("table.ptable a[data-link=player]").evaluate_all("(as) => as.map((a) => a.getAttribute('href'))")
        if rows and not all(h.startswith("/player/") and "/setpieces" in h for h in hrefs):
            P.append("player rows do not link to the Set pieces tab")
        if not has("select[data-filter=group]") or not has("input[data-filter=min]") or not has("input[data-filter=age_min]") or not has("select[data-filter=club]"):
            P.append("filters missing")
    return P


def checks(pg, name, path, txt, view) -> list:
    P = []
    has = lambda sel: pg.locator(sel).count() > 0  # noqa: E731
    if name.startswith("sp_"):
        P += sp_checks(pg, name, path, txt)
    if name.startswith("emi_") and "Aston Villa" not in txt:                      # v6.3: his 2025-26 club everywhere
        P.append("Martinez 2025-26 page does not show Aston Villa")
    if name == "chelsea_club" and "Emiliano Mart" in txt:
        P.append("Martinez listed at Chelsea in 2025-26")
    if name == "villa_club" and "Emiliano Mart" not in txt:
        P.append("Martinez missing from Aston Villa 2025-26")
    if name == "gk_another":
        if not has("[data-gk-fit=hidden]") or GK_MSG not in txt:
            P.append("GK tactic-fit message missing")
        if has("[data-v6='tactic-fit'] [data-tactic]"):
            P.append("GK tactic fit scores shown")
    if name == "players_gk_tactic":
        if GK_MSG not in txt:
            P.append("GK message missing in the Players table")
        if any(x.strip().startswith("Fit:") for x in pg.locator("table.ptable thead th").all_inner_texts()):
            P.append("Fit column shown for goalkeepers")
    if name in ("transfer", "bargains"):
        if GK_MSG not in txt:
            P.append("GK message missing on the tactic filter")
        if M6["pressure"]["any_list"] and BORDER not in txt:
            P.append("borderline label missing in the pressure list")
    if name == "models_pressure" and BORDER not in txt:
        P.append("borderline label missing on the pressure card")
    if name == "models_setpieces" and not has("#m-v6-setpieces a[href='/set-pieces']"):
        P.append("/models set-piece card does not link to /set-pieces")
    if name == "saka_setpieces":
        if not has("[data-v6='setpieces'] a[data-link='all-setpieces'][href^='/set-pieces?tab=players']"):
            P.append("player tab: See all set pieces link missing")
    if name == "club_setpieces":
        if not has("[data-v6='team-setpieces'] a[data-link='all-setpieces'][href^='/set-pieces?tab=teams']"):
            P.append("club: See all set pieces link missing")
    return P


def interact(pg) -> list:
    """1440 px Scout: sort the team table by share of npxG, then switch to Players and narrow the filters."""
    P = []
    pg.goto(BASE + "/set-pieces?tab=teams&season=2025-26")
    pg.wait_for_selector("[data-sp='team-table'] tbody tr")
    pg.click("button[data-sort='share_xg_sp']")
    vals = pg.locator("[data-sp='team-table'] td[data-col='share_xg_sp']").evaluate_all("(cs) => cs.map((c) => Number(c.dataset.value))")
    if vals != sorted(vals, reverse=True):
        P.append("team sort by share failed")
    if "sort=share_xg_sp" not in pg.url:
        P.append("sort not kept in the URL")
    pg.click("#tab-players")
    pg.wait_for_selector("table.ptable tbody tr")
    pg.select_option("select[data-filter=group]", "ST")
    pg.fill("input[data-filter=min]", "1800")
    pg.dispatch_event("input[data-filter=min]", "change")
    rows = pg.locator("table.ptable tbody tr").evaluate_all("(rs) => rs.map((r) => r.dataset.group)")
    if not rows or set(rows) != {"ST"}:
        P.append(f"position filter: {set(rows)}")
    if pg.locator("button[data-show-all]").count():
        pg.click("button[data-show-all]")
    pids = [int(x) for x in pg.locator("table.ptable tbody tr").evaluate_all("(rs) => rs.map((r) => r.dataset.playerId)")]
    mins = {p["player_id"]: p["minutes"] for p in SP["seasons_data"]["2025-26"]["players"]}
    if any(mins[p] < 1800 for p in pids):
        P.append("minutes filter let through a player under 1800")
    pg.reload()
    pg.wait_for_selector("table.ptable tbody tr")
    if pg.locator("table.ptable tbody tr").count() != len(pids):
        P.append("filters not restored after reload")
    first = pg.locator("table.ptable a[data-link=player]").first
    href = first.get_attribute("href")
    first.click()
    pg.wait_for_selector("[data-v6='setpieces']", timeout=60000)
    if "/setpieces" not in pg.url:
        P.append(f"player link went to {pg.url}")
    pg.goto(BASE + "/set-pieces?tab=teams")
    pg.wait_for_selector("[data-sp='team-table'] a[data-link=club]")
    pg.locator("[data-sp='team-table'] a[data-link=club]").first.click()
    pg.wait_for_selector("[data-v6='team-setpieces']", timeout=60000)
    if "#setpieces" not in pg.url:
        P.append("club link lost its anchor")
    return P + ([] if href else ["no player link"])


def main() -> int:
    from playwright.sync_api import sync_playwright
    OUT.mkdir(parents=True, exist_ok=True)
    srv = subprocess.Popen([sys.executable, str(ROOT / "app" / "server.py"), "--port", str(PORT)], cwd=ROOT)
    res = {"pages": {}, "external_requests": [], "screenshots": []}
    try:
        sf.wait_server()
        import urllib.request
        for u in ("/api/v3/meta", "/api/v3/player/315227?view=scout", "/api/v6/models", "/api/v6/setpieces?season=2025-26"):   # warm up
            urllib.request.urlopen(BASE + u, timeout=120).read()
        with sync_playwright() as p:
            br = p.chromium.launch()
            for width in (1440, 390):
                for view in ("scout", "analyst"):
                    for name, path in pages().items():
                        for reload in ((False, True) if name.startswith("sp_") else (False,)):
                            c = br.new_context(viewport={"width": width, "height": 900 if width > 600 else 844}, device_scale_factor=1, reduced_motion="reduce")
                            c.add_init_script(sf.init_view(view))

                            def guard(route):
                                host = route.request.url.split("/")[2] if "://" in route.request.url else ""
                                if host.split(":")[0] != "127.0.0.1":
                                    res["external_requests"].append(route.request.url)
                                    return route.abort()
                                return route.continue_()
                            c.route("**/*", guard)
                            pg = c.new_page()
                            errs = []
                            pg.on("console", lambda m: errs.append(f"console: {m.text}") if m.type == "error" else None)
                            pg.on("pageerror", lambda e: errs.append(f"pageerror: {e}"))
                            ready = "() => { const m = document.querySelector('#main'); return m && !/Loading…/.test(m.innerText) && m.innerText.length > 150; }"
                            try:
                                pg.goto(BASE + path)
                                pg.wait_for_load_state("networkidle")
                                pg.wait_for_function(ready, timeout=60000)
                                if reload:
                                    pg.reload()
                                    pg.wait_for_load_state("networkidle")
                                    pg.wait_for_function(ready, timeout=60000)
                                pg.wait_for_load_state("networkidle")
                                if name.startswith("players_") or name.startswith("sp_"):
                                    pg.wait_for_selector("table.ptable tbody tr, [data-sp=players] p.muted", timeout=30000)
                                loaded = True
                            except Exception as e:                       # noqa: BLE001
                                errs.append(f"load: {str(e)[:200]}")
                                loaded = False
                            pg.evaluate("() => document.querySelectorAll('details').forEach((d) => { d.open = true; })")
                            txt = pg.evaluate(sf.TEXT_JS)
                            h1 = pg.locator("h1").first
                            r = {"heading_visible": bool(h1.count()) and h1.is_visible(), "empty_values": sorted(set(sf.EMPTY.findall(txt))),
                                 "raw_keys": sorted(set(sf.RAW.findall(txt)))[:10], "scout_raw": sorted(set(s4.SCOUT_RAW.findall(txt)))[:10] if view == "scout" else [],
                                 "errors": list(errs), "error_text": "Could not load this page" in txt or "Page not found" in txt, "loaded": loaded}
                            r["problems"] = checks(pg, name, path, txt, view) if loaded else []
                            key = f"{name}{'_reload' if reload else ''}"
                            res["pages"][f"{key}|{width}|{view}"] = r
                            if not reload:
                                f = OUT / f"{name}_{width}_{view}.png"
                                try:
                                    pg.screenshot(path=str(f), full_page=True, timeout=90000)
                                    res["screenshots"].append(f.relative_to(ROOT).as_posix())
                                except Exception as e:                   # noqa: BLE001
                                    r["errors"].append(f"screenshot: {str(e)[:120]}")
                            c.close()
            c = br.new_context(viewport={"width": 1440, "height": 900}, reduced_motion="reduce")
            c.add_init_script(sf.init_view("scout"))
            c.route("**/*", lambda route: (res["external_requests"].append(route.request.url), route.abort()) if route.request.url.split("/")[2].split(":")[0] != "127.0.0.1" else route.continue_())
            pg = c.new_page()
            errs = []
            pg.on("console", lambda m: errs.append(f"console: {m.text}") if m.type == "error" else None)
            pg.on("pageerror", lambda e: errs.append(f"pageerror: {e}"))
            try:
                ip = interact(pg)
            except Exception as e:                                       # noqa: BLE001
                ip = [f"interaction failed: {str(e)[:200]}"]
            res["pages"]["interaction|1440|scout"] = {"heading_visible": True, "empty_values": [], "raw_keys": [], "scout_raw": [], "errors": errs, "error_text": False, "loaded": True, "problems": ip}
            c.close()
            br.close()
    finally:
        srv.terminate()
        srv.wait(timeout=20)
    bad = {k: v for k, v in res["pages"].items()
           if not v["heading_visible"] or v["empty_values"] or v["raw_keys"] or v["scout_raw"] or v["errors"] or v["error_text"] or not v["loaded"] or v["problems"]}
    res["console_errors"] = sum(len(v["errors"]) for v in res["pages"].values())
    res["failures"] = sorted(bad)
    res["summary"] = {"loads_checked": len(res["pages"]), "pages_with_problems": len(bad), "problems": bad,
                      "console_errors": res["console_errors"], "external_requests": len(res["external_requests"]), "screenshots": len(res["screenshots"])}
    res["external_request_urls"] = res["external_requests"][:20]
    res["external_requests"] = len(res["external_requests"])
    (OUT / "checks.json").write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(res["summary"], indent=1, ensure_ascii=False)[:6000])
    return 0 if not bad else 1


if __name__ == "__main__":
    raise SystemExit(main())
