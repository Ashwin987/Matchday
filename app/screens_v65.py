"""v6.5 browser pass (Part 5.1): player Shots panels, team Shots for / against on the team page and the club page, the league view.

    python app/screens_v65.py [--port 8786]                 the local app (starts it) -> reports/app_screens/v6_5/
    python app/screens_v65.py --base http://127.0.0.1:8791 --out v6_5_static      an already-running copy (static export or live site)
    add --quick for 1440 px Scout only

At 1440 and 390 px, Scout and Analyst: Haaland and Senesi (Overview Shots panel); Arsenal and West Ham (bottom half, 18th in 2025-26) on
the team page and the club page (Shots for and Shots against); the league view on Teams & styles. Each page: direct load and reload, the
zone table equals the saved table (app/data/v65), two filters give the subset counted from the saved shot list, a zone click lists exactly
that zone's shots, and a shot's tooltip shows its exact xg-v1.2 value. Records console errors and any request to another host.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import pandas as pd

APP = Path(__file__).resolve().parent
ROOT = APP.parent
ARG = lambda k, d=None: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else d  # noqa: E731
PORT = int(ARG("--port", 8786))
BASE = ARG("--base") or f"http://127.0.0.1:{PORT}"
OUT = ROOT / "reports" / "app_screens" / ARG("--out", "v6_5")
QUICK = "--quick" in sys.argv
D65 = APP / "data" / "v65"
SEASON = "2025-26"
PLAYERS = {"haaland": 315227, "senesi": 328330}
TEAMS = {"arsenal": 13, "bottom": 29}                     # West Ham, 18th in 2025-26
EMPTY = re.compile(r"\bNone\b|\bnull\b|\bundefined\b|\bNaN\b")
RAW = re.compile(r"\b(?:npxg_per_shot|share_of_shots|share_of_goals|conversion_raw|conversion_shrunk|shots_per_match|six_yard|central_box|left_box|right_box|"
                 r"edge_central|outside_central|outside_wide|open_play|set_piece|direct_fk|range90|player_id|team_id)\b")
SETTLE = "() => { const m = document.querySelector('#main'); return m && !/Loading…/.test(m.innerText) && m.innerText.length > 150; }"


def wait_server():
    for _ in range(240):
        try:
            urllib.request.urlopen(BASE + ("/" if ARG("--base") else "/api/v3/meta"), timeout=5)
            return
        except Exception:                                                  # noqa: BLE001
            time.sleep(0.5)
    raise SystemExit("server did not start")


def main():
    from playwright.sync_api import sync_playwright
    OUT.mkdir(parents=True, exist_ok=True)
    SH = pd.read_parquet(D65 / "shots.parquet")
    PT = json.loads((D65 / "players.json").read_text(encoding="utf-8"))["players"]
    TT = json.loads((D65 / "teams.json").read_text(encoding="utf-8"))["teams"]
    SL_PATH = APP / "data" / "v66" / "summary_lines.json"                 # v6.6: the served lines are the amended ones when present
    SL = json.loads(SL_PATH.read_text(encoding="utf-8"))["teams"] if SL_PATH.exists() else None
    XG = dict(zip(SH.event_uid, SH.xg))
    srv = None
    if not ARG("--base"):
        srv = subprocess.Popen([sys.executable, str(APP / "server.py"), "--port", str(PORT)], cwd=ROOT)
    R = {"base": BASE, "pages": {}, "external_requests": [], "screenshots": 0}
    try:
        wait_server()
        host = BASE.split("/")[2]
        with sync_playwright() as p:
            br = p.chromium.launch()
            for width in ((1440,) if QUICK else (1440, 390)):
                for view in (("scout",) if QUICK else ("scout", "analyst")):
                    c = br.new_context(viewport={"width": width, "height": 900 if width > 600 else 844})
                    c.add_init_script(f"try {{ localStorage.setItem('matchday.view', '{view}'); }} catch (e) {{}}")

                    def guard(route):
                        h_ = route.request.url.split("/")[2] if "://" in route.request.url else host
                        if h_ != host:
                            R["external_requests"].append(route.request.url)
                            return route.abort()
                        return route.continue_()
                    c.route("**/*", guard)
                    pg = c.new_page()
                    errs = []
                    pg.on("console", lambda m: errs.append(f"console: {m.text}") if m.type == "error" else None)
                    pg.on("pageerror", lambda e: errs.append(f"pageerror: {e}"))
                    tag = f"{width}|{view}"

                    def settle(sel=None):
                        pg.wait_for_load_state("networkidle")
                        pg.wait_for_function(SETTLE, timeout=90000)
                        if sel:
                            pg.wait_for_selector(sel, timeout=90000)
                        pg.wait_for_load_state("networkidle")
                        pg.wait_for_timeout(300)

                    def text():
                        return pg.evaluate("() => (document.getElementById('main') || document.body).innerText")

                    def hover_tip(loc):
                        tip = pg.locator("#ci-tip")
                        for _ in range(3):                                 # the v6.3 tooltip closes on scroll: let scrolling finish first
                            loc.scroll_into_view_if_needed()
                            pg.wait_for_timeout(800)
                            pg.mouse.move(2, 2)
                            loc.hover(force=True)
                            try:
                                tip.wait_for(state="visible", timeout=1500)
                            except Exception:                              # noqa: BLE001 - recorded below
                                pass
                            if tip.count() and tip.is_visible():
                                return tip.inner_text()
                        return None

                    def check_panel(root, tables, df):
                        """root: CSS selector of the panel; tables: saved tables (unfiltered); df: the unit's shots this season"""
                        out = {"panel": pg.locator(root).count() == 1}
                        if not out["panel"]:
                            return out
                        rows = pg.locator(f"{root} [data-shot-table=zones] tbody tr[data-zone]")
                        got = {rows.nth(i).get_attribute("data-zone"): (rows.nth(i).locator("[data-k=shots]").inner_text(), rows.nth(i).locator("[data-k=goals]").inner_text())
                               for i in range(rows.count())}
                        out["table_matches_api"] = got == {z: (str(r["shots"]), str(r["goals"])) for z, r in tables["zones"].items()}
                        tot = pg.locator(f"{root} [data-shot-totals]").inner_text()
                        out["totals_ok"] = tot.startswith(f"{tables['total']['shots']} non-penalty shots, {tables['total']['goals']} goals")
                        # filters: situation, then foot / header (on top), then back to all
                        fok = []
                        for key, val, col in (("sit", "set_piece", "situation"), ("body", "header", "body")):
                            pg.locator(f"{root} select[data-shot-filter={key}]").select_option(val)
                            pg.wait_for_timeout(250)
                            df = df[df[col] == val]
                            t = pg.locator(f"{root} [data-shot-totals]").inner_text()
                            fok.append(t.startswith(f"{len(df)} non-penalty shots, {int(df.goal.sum())} goals"))
                        for key in ("sit", "body"):
                            pg.locator(f"{root} select[data-shot-filter={key}]").select_option("all")
                            pg.wait_for_timeout(200)
                        out["filters_ok"] = all(fok) and pg.locator(f"{root} [data-shot-totals]").inner_text() == tot
                        # zone click -> shot-by-shot list of that zone
                        z = max(tables["zones"], key=lambda k: tables["zones"][k]["shots"])
                        pg.locator(f"{root} [data-layer=zones] rect[data-zone={z}]").first.dispatch_event("click")
                        pg.wait_for_timeout(300)
                        n_list = pg.locator(f"{root} [data-shot-list={z}] tbody tr").count()
                        dim = pg.locator(f"{root} [data-layer=shots] circle.dim").count()
                        out["zone_click_ok"] = n_list == tables["zones"][z]["shots"] and dim == tables["total"]["shots"] - tables["zones"][z]["shots"]
                        # sort the list by xG (descending) and check the order
                        pg.locator(f"{root} [data-shot-list={z}] button[data-sort=xg]").click()
                        pg.wait_for_timeout(200)
                        xs = [float(v) for v in pg.locator(f"{root} [data-shot-list={z}] tbody td[data-k=xg]").all_inner_texts()]
                        out["list_sort_ok"] = xs == sorted(xs, reverse=True)
                        pg.locator(f"{root} [data-zone-clear]").click()
                        pg.wait_for_timeout(200)
                        # tooltip on the top-most (smallest) shot: its exact xg-v1.2 value
                        last = pg.locator(f"{root} [data-layer=shots] circle").last
                        sid = last.get_attribute("data-shot")
                        tip = hover_tip(last)
                        out["tip"] = tip
                        out["tip_xg_exact"] = bool(tip) and f"{XG[sid]:.3f}" in tip
                        pg.mouse.move(2, 2)
                        return out

                    def record(name, extra, shot_sel=None):
                        t = text()
                        r = {"url": pg.url.replace(BASE, ""), "errors": list(errs), "empty_values": sorted(set(EMPTY.findall(t))),
                             "raw_keys": sorted(set(RAW.findall(t)))[:10], "error_text": "Could not load this page" in t or "Page not found" in t, **extra}
                        R["pages"][f"{name}|{tag}"] = r
                        if shot_sel and pg.locator(shot_sel).count():
                            try:
                                pg.locator(shot_sel).first.screenshot(path=str(OUT / f"{name}_{width}_{view}.png"))
                                R["screenshots"] += 1
                            except Exception:                              # noqa: BLE001
                                pass
                        errs.clear()

                    # players: Overview Shots panel
                    for name, pid in PLAYERS.items():
                        pg.goto(f"{BASE}/player/{pid}/overview?season={SEASON}")
                        settle("[data-v65=player]")
                        df = SH[(SH.player_id == pid) & (SH.season == SEASON)]
                        res = check_panel("[data-v65=player]", PT[str(pid)]["seasons"][SEASON], df)
                        pg.reload()
                        settle("[data-v65=player]")
                        res["reload_ok"] = pg.locator("[data-v65=player] [data-shot-table=zones]").count() == 1
                        res["drawer_has_no_shot_map"] = pg.locator("[data-fig=map-shots]").count() == 0
                        record(f"player_{name}", res, "[data-v65=player]")
                    # teams: team page and club page, Shots for and Shots against
                    for where, url in (("team", "/styles/team/{tid}?season=" + SEASON), ("club", "/club/{tid}?season=" + SEASON)):
                        for name, tid in TEAMS.items():
                            root = f"[data-v65=team-{where}]"
                            pg.goto(BASE + url.format(tid=tid))
                            settle(f"{root} [data-shot-table=zones]")
                            X = TT[f"{SEASON}|{tid}"]
                            res = check_panel(f"{root} .shotpanel", X["for"], SH[(SH.team_id == tid) & (SH.season == SEASON)])
                            lines = pg.locator(f"{root} [data-shot-summary=for] li").all_inner_texts()
                            want = SL[f"{SEASON}|{tid}"]["summary"] if SL else X["summary"]
                            res["summary_ok"] = lines == [ln["text"] for ln in want] or (not want and pg.locator(f"{root} [data-rule=none]").count() == 1)
                            record(f"{where}_{name}_for", {**res}, root)
                            pg.locator(f"{root} button[data-side=against]").click()
                            pg.wait_for_timeout(400)
                            ra = check_panel(f"{root} .shotpanel", X["against"], SH[(SH.opp_id == tid) & (SH.season == SEASON)])
                            ra["is_against"] = pg.locator(f"{root} [data-shot-panel=against]").count() == 1
                            record(f"{where}_{name}_against", ra, root)
                            pg.reload()
                            settle(f"{root} [data-shot-table=zones]")
                            ok = pg.locator(f"{root} [data-shot-panel=for]").count() == 1
                            R["pages"][f"{where}_{name}|{tag}"] = {**{k: v for k, v in res.items() if k not in ("tip", "tip_xg_exact")}, "errors": list(errs), "empty_values": [], "raw_keys": [], "error_text": False,
                                                                    "panel": res["panel"] and ra["panel"] and ra["is_against"], "reload_ok": ok,
                                                                    "table_matches_api": res.get("table_matches_api") and ra.get("table_matches_api"),
                                                                    "filters_ok": res.get("filters_ok") and ra.get("filters_ok"),
                                                                    "zone_click_ok": res.get("zone_click_ok") and ra.get("zone_click_ok")}
                            errs.clear()
                    # league view
                    pg.goto(f"{BASE}/styles#shot-zones")
                    settle("[data-v65=league] [data-shot-table=league]")
                    root = "[data-v65=league]"
                    res = {"table_rows": pg.locator(f"{root} tr[data-team]").count()}
                    pg.locator(f"{root} button[data-sort=central_box]").click()
                    pg.wait_for_timeout(200)
                    vals = [float(v.rstrip("%")) for v in pg.locator(f"{root} tr[data-team] td[data-k=central_box]").all_inner_texts()]
                    res["sort_ok"] = vals == sorted(vals, reverse=True)
                    pg.locator(f"{root} select[data-shot-filter=side]").select_option("against")
                    pg.wait_for_timeout(200)
                    res["against_ok"] = "Shots against" in pg.locator(f"{root} caption").first.inner_text()
                    res["tip"] = hover_tip(pg.locator(f"{root} [data-chart=goals-source] rect").first)
                    href = json.loads(pg.locator(f"{root} [data-chart=goals-source] rect").first.get_attribute("data-ci")).get("href")
                    res["click_href"] = href
                    record("league", res, root)
                    pg.reload()
                    settle("[data-v65=league] [data-shot-table=league]")
                    R["pages"][f"league_reload|{tag}"] = {"url": pg.url.replace(BASE, ""), "errors": list(errs), "empty_values": [], "raw_keys": [], "error_text": False,
                                                         "table_rows": pg.locator(f"{root} tr[data-team]").count()}
                    errs.clear()
                    if href:                                               # click a team -> its Shots section
                        pg.goto(BASE + href)
                        settle("[data-v65=team-team] [data-shot-table=zones]")
                        R["pages"][f"league_click|{tag}"] = {"url": pg.url.replace(BASE, ""), "errors": list(errs), "empty_values": [], "raw_keys": [], "error_text": False,
                                                            "shots_section": pg.locator("#shots").count() == 1}
                        errs.clear()
                    # /models card
                    pg.goto(f"{BASE}/models#m-v65-shots")
                    settle("#m-v65-shots")
                    record("models", {"card": pg.locator("#m-v65-shots").count(), "glossary": all(x in text() for x in ("Shot zone", "npxG per shot", "Conversion (noisy)", "Shots against"))}, "#m-v65-shots")
                    c.close()
            br.close()
    finally:
        if srv:
            srv.terminate()
    P = R["pages"]
    probs = [f"{k}: {v.get('errors') or v.get('empty_values') or v.get('raw_keys') or 'error text'}" for k, v in P.items()
             if v.get("errors") or v.get("empty_values") or v.get("raw_keys") or v.get("error_text")]
    for k, v in P.items():
        if "tip_xg_exact" in v and not v["tip_xg_exact"]:
            probs.append(f"{k}: tooltip xG {v.get('tip')}")
        for f in ("panel", "table_matches_api", "totals_ok", "filters_ok", "zone_click_ok", "list_sort_ok", "reload_ok", "summary_ok", "is_against", "drawer_has_no_shot_map",
                  "sort_ok", "against_ok", "shots_section", "card", "glossary"):
            if f in v and not v[f]:
                probs.append(f"{k}: {f}")
        if k.startswith("league") and "table_rows" in v and v["table_rows"] != 20:
            probs.append(f"{k}: {v['table_rows']} rows")
    tips = [v["tip"] for v in P.values() if "tip" in v]
    probs += [f"tooltip missing or raw: {t}" for t in tips if not t or EMPTY.search(t)]
    R["summary"] = {"loads": len(P), "problems": probs, "external_requests": len(R["external_requests"]),
                    "console_errors": sum(len(v.get("errors", [])) for v in P.values()), "tooltips_checked": len(tips),
                    "shot_tooltips": sum(1 for v in P.values() if "tip_xg_exact" in v), "tooltip_xg_exact": sum(1 for v in P.values() if v.get("tip_xg_exact")),
                    "screenshots": R["screenshots"]}
    (OUT / "checks.json").write_text(json.dumps(R, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(R["summary"], indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
