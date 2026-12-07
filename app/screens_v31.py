"""App v3.1 checks in a headless browser (Playwright Chromium, already installed; nothing is downloaded).

    python app/screens_v31.py [--port 8767]

Starts the app on 127.0.0.1 and opens /, /hub, /models, /about, /report (paper and dark), a player page per position group, a club page,
the simulator (Bruno -> Hull, Bruno -> Leeds, Rice -> Man City) and the Transfer Room, in Scout and Analyst view at 1440 px and 390 px.
Records console errors, page errors, failed requests, ANY request to a host other than 127.0.0.1 (blocked and counted), raw field names in the
rendered text (lo90, hi90, k_note, _id, None) and keyboard checks on the new tabs and the collapsed menu.
Screenshots: reports/app_screens/v3_1/ (incl. positions_<player>.png). Results: reports/app_screens/v3_1/checks.json.
"""
import json
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "app_screens" / "v3_1"
PORT = int(sys.argv[sys.argv.index("--port") + 1]) if "--port" in sys.argv else 8767
BASE = f"http://127.0.0.1:{PORT}"
POS = {"raya": 276366, "gabriel": 334087, "robertson": 115726, "rice": 332325, "bruno": 123761, "saka": 367185, "haaland": 315227}
PAGES = {"home": "/", "hub": "/hub", "models": "/models", "about": "/about", "results": "/#/results", "club": "/#/club/32?season=2025-26",
         "transfer": "/#/transfer", "clubs": "/#/clubs", "players": "/#/player"}
PAGES.update({f"player_{k}": f"/#/player/{v}/overview?season=2025-26" for k, v in POS.items()})
PAGES.update({f"details_{k}": f"/#/player/{v}/details?season=2025-26" for k, v in POS.items()})
FORBIDDEN = re.compile(r"lo90|hi90|k_note|\w_id\b|\bNone\b")
SIM = [("bruno_hull", None, "Hull"), ("bruno_leeds", None, "Leeds"), ("rice_mancity", "Declan Rice", "Man City")]


def wait_server():
    for _ in range(240):
        try:
            urllib.request.urlopen(BASE + "/api/v3/meta", timeout=2)
            return
        except Exception:
            time.sleep(0.5)
    raise SystemExit("server did not start")


# text of #main without the glossary's technical lines (the glossary defines lo90 / hi90 by name, in Analyst view only)
TEXT_JS = """() => { const m = document.getElementById('main').cloneNode(true);
  m.querySelectorAll('#glossary dd .small').forEach((e) => e.remove()); return m.innerText; }"""


def main():
    from playwright.sync_api import sync_playwright
    OUT.mkdir(parents=True, exist_ok=True)
    srv = subprocess.Popen([sys.executable, str(ROOT / "app" / "server.py"), "--port", str(PORT)], cwd=ROOT)
    res = {"pages": {}, "external_requests": [], "keyboard": {}, "simulator": {}, "report": {}, "screenshots": []}

    def shot(pg, name):
        f = OUT / f"{name}.png"
        pg.screenshot(path=str(f), full_page=True)
        res["screenshots"].append(f.relative_to(ROOT).as_posix())

    try:
        wait_server()
        with sync_playwright() as p:
            b = p.chromium.launch(headless=True, args=["--no-proxy-server"])

            def ctx(width, v):
                c = b.new_context(viewport={"width": width, "height": 900}, device_scale_factor=1, reduced_motion="reduce")
                c.add_init_script(f"try {{ localStorage.setItem('matchday.view', '{v}'); }} catch (e) {{}}")

                def guard(route):
                    u = route.request.url
                    if u.startswith(BASE) or u.startswith("data:") or u.startswith("blob:"):
                        return route.continue_()
                    res["external_requests"].append(u)
                    return route.abort()
                c.route("**/*", guard)
                return c

            def open_page(c, url):
                pg = c.new_page()
                errs, fails = [], []
                pg.on("console", lambda m: errs.append(m.text) if m.type == "error" else None)
                pg.on("pageerror", lambda e: errs.append(str(e)))
                pg.on("requestfailed", lambda r: fails.append(r.url))
                pg.goto(BASE + url)
                pg.wait_for_load_state("networkidle")
                try:
                    pg.wait_for_function("() => !document.querySelector('#main > p.muted') && !document.querySelector('#tabpanel > p.muted')", timeout=30000)
                except Exception:
                    errs.append("page did not finish loading")
                pg.wait_for_timeout(700)
                return pg, errs, fails

            def record(pg, key, errs, fails):
                txt = pg.evaluate(TEXT_JS)
                raw = sorted(set(m.group(0) for m in FORBIDDEN.finditer(txt)))
                junk = pg.evaluate("() => { const w = document.createTreeWalker(document.getElementById('main'), NodeFilter.SHOW_TEXT); const out = []; "
                                   "while (w.nextNode()) { const t = w.currentNode.textContent; if (/\\b(undefined|NaN|null)\\b/.test(t)) out.push(t.trim().slice(0, 80)); } return out; }")
                res["pages"][key] = {"console_errors": errs, "failed_requests": fails, "load_error": "Could not load this page" in txt,
                                     "horizontal_overflow": pg.evaluate("() => document.documentElement.scrollWidth > window.innerWidth + 1"),
                                     "raw_fields": raw, "raw_context": [txt[max(0, m.start() - 50):m.end() + 30] for m in FORBIDDEN.finditer(txt)][:5],
                                     "stray": junk[:5], "chars": len(txt)}

            for v in ("scout", "analyst"):
                for width in (1440, 390):
                    c = ctx(width, v)
                    for name, url in PAGES.items():
                        pg, errs, fails = open_page(c, url)
                        record(pg, f"{name}|{v}|{width}", errs, fails)
                        if name in ("home", "hub", "models", "about", "results", "club", "transfer") and (width == 1440 or v == "scout"):
                            shot(pg, f"{name}_{v}_{width}")
                        if name.startswith("details_") and v == "scout" and width == 1440:
                            shot(pg, f"positions_{name[8:]}")
                        if name.startswith("player_") and width == 1440:
                            shot(pg, f"{name}_{v}_{width}")
                        pg.close()
                    # simulator
                    for key, who, club in SIM:
                        pg, errs, fails = open_page(c, "/hub")
                        pg.wait_for_selector(".beat")
                        if who:
                            inp = pg.locator(".hero input[role=combobox]")
                            inp.fill("")
                            inp.type(who)
                            pg.keyboard.press("ArrowDown")
                            pg.keyboard.press("Enter")
                            pg.wait_for_function("(n) => [...document.querySelectorAll('.hero strong')].some(e => e.textContent.includes(n))", arg=who, timeout=15000)
                        pg.select_option("#sim-club", label=club)
                        pg.wait_for_function("(c) => document.querySelector('.beats') && [...document.querySelectorAll('.hero .chip, .hero a, .hero span')].some(e => e.textContent.trim() === c)", arg=club, timeout=15000)
                        pg.wait_for_timeout(900)
                        record(pg, f"sim_{key}|{v}|{width}", errs, fails)
                        beats = pg.inner_text(".beats")
                        res["simulator"][f"{key}|{v}|{width}"] = {"beats": beats[:1200], "formation_gap": "Formation gap" in beats}
                        if width == 1440 or v == "scout":
                            shot(pg, f"sim_{key}_{v}_{width}")
                        pg.close()
                    c.close()

            # ---------------------------------------------------------------- report: paper by default, dark after the toggle
            c = ctx(1440, "scout")
            pg, errs, fails = open_page(c, "/report")
            theme0 = pg.evaluate("() => document.documentElement.dataset.theme || document.body.dataset.theme || ''")
            shot(pg, "report_paper_1440")
            pg.click("#theme")
            pg.wait_for_timeout(300)
            theme1 = pg.evaluate("() => document.documentElement.dataset.theme || document.body.dataset.theme || ''")
            pg.screenshot(path=str(OUT / "report_dark_1440.png"))
            res["screenshots"].append((OUT / "report_dark_1440.png").relative_to(ROOT).as_posix())
            title = pg.evaluate("() => { const t = document.querySelector('.titlepage'); return t ? t.innerText.slice(0, 300) : ''; }")
            res["report"] = {"default_theme": theme0, "after_toggle": theme1, "console_errors": errs, "failed_requests": fails, "title_block": title}
            pg.close()
            c.close()

            # ---------------------------------------------------------------- keyboard: new tabs, model jump links, collapsed menu
            (OUT / "checks.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
            c = ctx(1440, "scout")
            pg = c.new_page()
            pg.goto(BASE + "/hub")
            pg.wait_for_selector(".beat")
            pg.locator("a.skip").focus()                                  # start from the top of the page (routing focuses #main)
            reached = None
            for _ in range(40):
                pg.keyboard.press("Tab")
                if pg.evaluate("() => document.activeElement.getAttribute('href')") == "/models":
                    reached = True
                    break
            pg.keyboard.press("Enter")
            pg.wait_for_selector(".mcard")
            at_models = pg.evaluate("() => location.pathname") == "/models"
            current = pg.evaluate("() => document.querySelector('.modes a[aria-current=page]')?.textContent")
            pg.locator(".toc-models a").nth(8).focus()
            pg.keyboard.press("Enter")
            pg.wait_for_timeout(600)
            jumped = pg.evaluate("() => document.activeElement.id")
            pg.goto(BASE + "/about")
            pg.wait_for_selector(".pipeline")
            reached_about = None
            pg.locator("#main").focus()
            for _ in range(40):
                pg.keyboard.press("Tab")
                if pg.evaluate("() => document.activeElement.getAttribute('href')") == "/report":
                    reached_about = True
                    break
            logo = pg.evaluate("() => document.querySelector('a.logo').getAttribute('href')")
            res["keyboard"]["tabs"] = {"tab_reaches_models": bool(reached), "enter_opens_models": at_models, "models_tab_current": current,
                                       "toc_enter_focuses_card": jumped, "about_reachable_by_tab": bool(reached_about), "logo_href": logo}
            pg.close()
            c.close()
            c = ctx(390, "scout")
            pg = c.new_page()
            pg.goto(BASE + "/")
            pg.wait_for_selector("#menu-btn")
            vis0 = pg.is_visible("#modes-nav a[href='/models']")
            pg.locator("#menu-btn").focus()
            pg.keyboard.press("Enter")
            pg.wait_for_timeout(200)
            vis1 = pg.is_visible("#modes-nav a[href='/models']")
            shot(pg, "menu_open_390")
            pg.locator("#modes-nav a[href='/about']").focus()
            pg.keyboard.press("Escape")
            pg.wait_for_timeout(200)
            vis2 = pg.is_visible("#modes-nav a[href='/models']")
            foc = pg.evaluate("() => document.activeElement.id")
            res["keyboard"]["menu_390"] = {"hidden_before": not vis0, "enter_opens": vis1, "escape_closes": not vis2, "focus_back_on_button": foc == "menu-btn"}
            pg.close()
            c.close()
            b.close()
    finally:
        srv.terminate()
        (OUT / "checks.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    bad = {k: v for k, v in res["pages"].items() if v["console_errors"] or v["failed_requests"] or v["load_error"] or v["raw_fields"] or v["stray"]}
    print(f"{len(res['pages'])} page visits, {len(bad)} with problems, {len(res['external_requests'])} external requests, {len(res['screenshots'])} screenshots")
    for k, v in list(bad.items())[:20]:
        print(" ", k, {x: y for x, y in v.items() if y and x not in ("chars", "horizontal_overflow")})
    print("keyboard", json.dumps(res["keyboard"]))
    print("report", json.dumps(res["report"])[:400])


if __name__ == "__main__":
    main()
