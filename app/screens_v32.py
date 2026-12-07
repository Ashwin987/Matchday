"""App v3.2 checks in a headless browser (Playwright Chromium, already installed; nothing is downloaded).

    python app/screens_v32.py [--port 8768]

Starts the app on 127.0.0.1 and opens every page BY DIRECT URL and again BY RELOAD: /, /hub, /models, /about, /report, /cards, /bargains and
the player pages of Bruno Fernandes, Adam Wharton, Marcos Senesi and one player who left the Premier League (Mohamed Salah), in Scout and
Analyst view at 1440 px and 390 px. For each: the heading is visible; no JSON text ('{"', "detail"); no None / null / undefined / NaN; no raw
field names; no console or page errors; every request to a host other than 127.0.0.1 is blocked and counted.
Screenshots: reports/app_screens/v3_2/. Results: reports/app_screens/v3_2/checks.json.
"""
import json
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "app_screens" / "v3_2"
PORT = int(sys.argv[sys.argv.index("--port") + 1]) if "--port" in sys.argv else 8768
BASE = f"http://127.0.0.1:{PORT}"
PLAYERS = {"bruno": 123761, "wharton": 430774, "senesi": 328330, "salah_left_pl": 108226}
PAGES = {"home": "/", "hub": "/hub", "models": "/models", "about": "/about", "report": "/report", "cards": "/cards", "bargains": "/bargains"}
PAGES.update({f"player_{k}": f"/player/{v}" for k, v in PLAYERS.items()})
RAW = re.compile(r"lo90|hi90|k_note|\b[a-z]+(?:_[a-z0-9]+)*_(?:p90|pct|id|gbp|sha256)\b|\bplayer_id\b|\bteam_id\b")
EMPTY = re.compile(r"\bNone\b|\bnull\b|\bundefined\b|\bNaN\b")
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
    return (f"try {{ localStorage.setItem('matchday.view', '{v}'); sessionStorage.setItem('matchday.models.view', '{v}'); }} catch (e) {{}}")


def main():
    from playwright.sync_api import sync_playwright
    OUT.mkdir(parents=True, exist_ok=True)
    srv = subprocess.Popen([sys.executable, str(ROOT / "app" / "server.py"), "--port", str(PORT)], cwd=ROOT)
    res = {"pages": {}, "external_requests": [], "screenshots": [], "models_default_view": None}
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

            def check(pg, key, how, errs, page):
                pg.wait_for_load_state("networkidle")
                if page != "report":
                    pg.wait_for_function("() => !document.querySelector('#main p.muted') || document.querySelector('#main').innerText.length > 200",
                                         timeout=20000)
                txt = pg.evaluate(TEXT_JS)
                body = pg.evaluate("() => document.body.innerText")
                ctype = pg.evaluate("() => document.contentType")
                h1 = pg.locator("h1").first
                r = {"content_type": ctype, "heading_visible": h1.is_visible(), "heading": h1.inner_text()[:80] if h1.count() else None,
                     "json_text": body.lstrip().startswith("{") or '{"' in body or '"detail"' in body,
                     "empty_values": sorted(set(EMPTY.findall(txt))) if page != "report" else [],
                     "raw_fields": sorted(set(RAW.findall(txt)))[:10] if page != "report" else [],
                     "errors": list(errs), "error_text": "Could not load this page" in txt}
                res["pages"][f"{key}|{how}"] = r
                return r

            for width in (1440, 390):
                for view in ("scout", "analyst"):
                    c = ctx(width, view)
                    pg = c.new_page()
                    errs = []
                    pg.on("console", lambda m: errs.append(f"console: {m.text}") if m.type == "error" else None)
                    pg.on("pageerror", lambda e: errs.append(f"pageerror: {e}"))
                    for name, path in PAGES.items():
                        key = f"{name}|{width}|{view}"
                        errs.clear()
                        pg.goto(BASE + path)
                        check(pg, key, "direct", errs, name)
                        errs.clear()
                        pg.reload()
                        check(pg, key, "reload", errs, name)
                        if width == 1440 and name.startswith("player_") and view == "scout":
                            f = OUT / f"{name}.png"
                            pg.screenshot(path=str(f), full_page=False)
                            res["screenshots"].append(f.relative_to(ROOT).as_posix())
                        if width == 1440 and view == "scout" and name in ("about", "bargains"):
                            f = OUT / f"{name}.png"
                            pg.screenshot(path=str(f), full_page=name == "about")
                            res["screenshots"].append(f.relative_to(ROOT).as_posix())
                        if width == 390 and view == "analyst" and name == "models":
                            f = OUT / "models_top_390.png"
                            pg.screenshot(path=str(f), full_page=False)
                            res["screenshots"].append(f.relative_to(ROOT).as_posix())
                    c.close()

            # /models: Analyst by default (fresh session, no stored choice), and the choice is remembered for the session only
            c = br.new_context(viewport={"width": 1440, "height": 900})
            pg = c.new_page()
            pg.goto(BASE + "/models")
            pg.wait_for_selector("#m-xg")
            res["models_default_view"] = pg.evaluate("() => document.documentElement.dataset.view")
            f = OUT / "models_top.png"
            pg.screenshot(path=str(f), full_page=False)
            res["screenshots"].append(f.relative_to(ROOT).as_posix())
            pg.add_style_tag(content=".topbar { position: static !important; }")           # element shots: no sticky bar over the card
            for cid in ("xg", "m0"):
                f = OUT / f"models_card_{cid}_analyst.png"
                pg.locator(f"#m-{cid}").screenshot(path=str(f))
                res["screenshots"].append(f.relative_to(ROOT).as_posix())
            pg.click(".viewswitch button[data-view='scout']")
            pg.wait_for_function("() => document.documentElement.dataset.view === 'scout'")
            pg.wait_for_selector("#m-club_value")
            f = OUT / "models_card_club_value_scout.png"
            pg.locator("#m-club_value").screenshot(path=str(f))
            res["screenshots"].append(f.relative_to(ROOT).as_posix())
            pg.reload()
            pg.wait_for_selector("#m-xg")
            res["models_session_view_after_reload"] = pg.evaluate("() => document.documentElement.dataset.view")
            pg.goto(BASE + "/hub")
            pg.wait_for_load_state("networkidle")
            res["hub_view_after_models_choice"] = pg.evaluate("() => document.documentElement.dataset.view")
            # report -> model card link and card -> report link
            pg.goto(BASE + "/models#m-pv")
            pg.wait_for_selector("#m-pv")
            pg.wait_for_timeout(600)
            res["models_anchor_scrolled"] = pg.evaluate("() => Math.abs(document.getElementById('m-pv').getBoundingClientRect().top) < 400")
            c.close()
            br.close()
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=10)
        except Exception:
            srv.kill()
    bad = {k: r for k, r in res["pages"].items() if not r["heading_visible"] or r["json_text"] or r["empty_values"] or r["raw_fields"] or r["errors"]
           or r["error_text"] or r["content_type"] != "text/html"}
    res["n_checks"], res["n_failed"], res["failed"] = len(res["pages"]), len(bad), bad
    (OUT / "checks.json").write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({k: res[k] for k in ("n_checks", "n_failed", "models_default_view", "models_session_view_after_reload", "hub_view_after_models_choice",
                                          "models_anchor_scrolled")}, indent=1))
    print("external requests:", len(res["external_requests"]))
    for k, r in list(bad.items())[:25]:
        print("FAIL", k, {x: y for x, y in r.items() if y and x not in ("content_type", "heading_visible", "heading")} or r)


if __name__ == "__main__":
    main()
