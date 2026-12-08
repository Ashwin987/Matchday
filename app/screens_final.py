"""Final browser pass (v3.4, M8) in a headless browser (Playwright Chromium, already installed; nothing is downloaded).

    python app/screens_final.py [--port 8770]

Starts the app on 127.0.0.1 and opens every page below at 1440 px and 390 px in Scout and Analyst view, by DIRECT URL and again by RELOAD.
Checks per load: heading visible; no JSON text on a page path; no None / null / undefined / NaN; no raw metric keys; no v2 area-rating labels;
no console or page errors; every request to a host other than 127.0.0.1 is blocked and counted. Full-page screenshots (direct load) go to
reports/app_screens/final/; results to checks.json; the visible text of every page and view to texts.json (used by the wording audit).
"""
import json
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "app_screens" / "final"
PORT = int(sys.argv[sys.argv.index("--port") + 1]) if "--port" in sys.argv else 8770
BASE = f"http://127.0.0.1:{PORT}"
PLAYERS = {"bruno": 123761, "wharton": 430774, "raya": 276366, "senesi": 328330, "salah_no_2026_27_minutes": 108226}
TABS = ["overview", "highlights", "another", "compare", "details"]
PAGES = {"home": "/", "hub": "/hub", "players_table": "/player", "clubs": "/clubs", "club_crystal_palace": "/club/162", "transfer_room": "/transfer-room",
         "bargains_all_on": "/bargains", "bargains_u25_on": "/bargains?age_max=24", "bargains_31_on": "/bargains?age_min=31",
         "bargains_all_off": "/bargains?wages=0", "bargains_u25_off": "/bargains?age_max=24&wages=0", "bargains_31_off": "/bargains?age_min=31&wages=0",
         "results": "/results", "models": "/models", "about": "/about", "report": "/report",
         "retired_players_redirect": "/players/430774", "retired_compare_redirect": "/compare?a=430774&b=332325&season=2025-26"}
for k, v in PLAYERS.items():
    for t in TABS:
        PAGES[f"player_{k}_{t}"] = f"/player/{v}/{t}"
LABELS = json.loads((ROOT / "app" / "content" / "metric_labels.json").read_text(encoding="utf-8"))["metrics"]
RAW = re.compile(r"\b(?:" + "|".join(sorted(map(re.escape, [k for k in LABELS if "_" in k]), key=len, reverse=True)) + r")\b|lo90|hi90|\bplayer_id\b|\bteam_id\b")
EMPTY = re.compile(r"\bNone\b|\bnull\b|\bundefined\b|\bNaN\b")
AREA = re.compile(r"Area rating|Progression and retention|Box control|Attacking set pieces|\b(?:Defending|Creation|Progression|Attacking|Aerial|Pressing)\s+\d{1,2}\b(?!\s*(?:per|%|minutes|matches))")
TEXT_JS = "() => (document.getElementById('main') || document.body).innerText"


def wait_server():
    for _ in range(240):
        try:
            urllib.request.urlopen(BASE + "/api/v3/meta", timeout=2)
            return
        except Exception:
            time.sleep(0.5)
    raise SystemExit("server did not start")


def init_view(v):
    return f"try {{ localStorage.setItem('matchday.view', '{v}'); sessionStorage.setItem('matchday.models.view', '{v}'); }} catch (e) {{}}"


def main():
    from playwright.sync_api import sync_playwright
    OUT.mkdir(parents=True, exist_ok=True)
    srv = subprocess.Popen([sys.executable, str(ROOT / "app" / "server.py"), "--port", str(PORT)], cwd=ROOT)
    res = {"pages": {}, "external_requests": [], "screenshots": [], "redirects": {}}
    texts = {}
    try:
        wait_server()
        with sync_playwright() as p:
            br = p.chromium.launch()

            def ctx(width, view):
                c = br.new_context(viewport={"width": width, "height": 900 if width > 600 else 844}, device_scale_factor=1)
                c.add_init_script(init_view(view))

                def guard(route):
                    host = route.request.url.split("/")[2] if "://" in route.request.url else ""
                    if host.split(":")[0] != "127.0.0.1":
                        res["external_requests"].append(route.request.url)
                        return route.abort()
                    return route.continue_()
                c.route("**/*", guard)
                return c

            def settle(pg, name):
                pg.wait_for_load_state("networkidle")
                if name != "report":
                    pg.wait_for_function("() => { const m = document.querySelector('#main'); return m && !/Loading…/.test(m.innerText) && m.innerText.length > 150; }",
                                         timeout=45000)
                    pg.wait_for_load_state("networkidle")

            for width in (1440, 390):
                for view in ("scout", "analyst"):
                    c = ctx(width, view)
                    pg = c.new_page()
                    errs = []
                    pg.on("console", lambda m: errs.append(f"console: {m.text}") if m.type == "error" else None)
                    pg.on("pageerror", lambda e: errs.append(f"pageerror: {e}"))
                    for name, path in PAGES.items():
                        for how in ("direct", "reload"):
                            errs.clear()
                            try:
                                if how == "direct":
                                    pg.goto(BASE + path)
                                else:
                                    pg.reload()
                                settle(pg, name)
                                ok_load = True
                            except Exception as e:                     # noqa: BLE001 - recorded as a problem
                                errs.append(f"load: {str(e)[:200]}")
                                ok_load = False
                            txt = pg.evaluate(TEXT_JS) if name != "report" else ""
                            body = pg.evaluate("() => document.body.innerText")
                            h1 = pg.locator("h1").first
                            r = {"heading_visible": bool(h1.count()) and h1.is_visible(), "json_text": body.lstrip().startswith("{") or '"detail"' in body,
                                 "empty_values": sorted(set(EMPTY.findall(txt))), "raw_keys": sorted(set(RAW.findall(txt)))[:10],
                                 "area_ratings": sorted(set(AREA.findall(txt)))[:10] if not name.startswith(("models", "about", "results")) else [],
                                 "errors": list(errs), "error_text": "Could not load this page" in txt or "Page not found" in txt, "loaded": ok_load,
                                 "url": pg.url.replace(BASE, "")}
                            res["pages"][f"{name}|{width}|{view}|{how}"] = r
                            if how == "direct":
                                texts[f"{name}|{width}|{view}"] = txt
                                if name.startswith("retired"):
                                    res["redirects"][f"{name}|{width}|{view}"] = pg.url.replace(BASE, "")
                                if name != "report" or width == 1440:
                                    f = OUT / f"{name}_{width}_{view}.png"
                                    try:
                                        pg.screenshot(path=str(f), full_page=True, timeout=60000)
                                        res["screenshots"].append(f.relative_to(ROOT).as_posix())
                                    except Exception as e:             # noqa: BLE001
                                        r["errors"].append(f"screenshot: {str(e)[:120]}")
                    c.close()
            br.close()
    finally:
        srv.terminate()
        srv.wait(timeout=20)
    bad = {k: v for k, v in res["pages"].items() if not v["heading_visible"] or v["json_text"] or v["empty_values"] or v["raw_keys"] or v["area_ratings"]
           or v["errors"] or v["error_text"] or not v["loaded"]}
    res["summary"] = {"loads_checked": len(res["pages"]), "pages_with_problems": len(bad), "problems": bad, "external_requests": len(res["external_requests"]),
                      "area_rating_hits": sum(1 for v in res["pages"].values() if v["area_ratings"]), "screenshots": len(res["screenshots"])}
    (OUT / "checks.json").write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    (OUT / "texts.json").write_text(json.dumps(texts, indent=0, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({k: v for k, v in res["summary"].items() if k != "problems"}, indent=1))
    for k, v in list(bad.items())[:40]:
        print(k, {a: b for a, b in v.items() if b and a not in ("heading_visible", "loaded", "url")})
    print(json.dumps(res["redirects"], indent=1))
    return 1 if bad or res["external_requests"] else 0


if __name__ == "__main__":
    sys.exit(main())
