"""Headless checks for club value, market values and game cards (Parts 1-3). Playwright Chromium (already installed).

    python app/screens_parts.py [--port 8768]

Opens /, /hub (simulator), a player page, a club page, the Transfer Room (both tabs), the game cards page and /report at 1440 and 390 px,
in Scout and Analyst view; records console errors, failed requests, horizontal overflow and any non-local request (blocked). Screenshots:
reports/app_screens/v3/simulator_*.png, transfer_room_*.png, card_*.png, parts_*.png. Results: reports/app_screens/v3/checks_parts.json.
"""
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "app_screens" / "v3"
PORT = int(sys.argv[sys.argv.index("--port") + 1]) if "--port" in sys.argv else 8768
BASE = f"http://127.0.0.1:{PORT}"
PAGES = [  # key, url, screenshot prefix (None = no screenshot), selector to wait for
    ("home", "/", "parts_home", ".home-hero .gamecard"),
    ("simulator", "/hub", "simulator", "#beat-adds"),
    ("player", "/#/player/430774?season=2025-26", "parts_player", ".gamecard"),
    ("club", "/#/club/31", "parts_club", ".grid3 .panel"),
    ("transfer_gems", "/#/transfer", "transfer_room_gems", ".dgrid .dcard"),
    ("transfer_bargains", "/#/transfer?tab=bargains", "transfer_room_bargains", "[role=status]"),
    ("cards", "/#/cards?team=13", "card_gallery", ".cardgrid .gamecard"),
    ("report", "/report", "parts_report", "#clubvalue"),
]


def main():
    from playwright.sync_api import sync_playwright
    OUT.mkdir(parents=True, exist_ok=True)
    srv = subprocess.Popen([sys.executable, str(ROOT / "app" / "server.py"), "--port", str(PORT)], cwd=ROOT)
    res = {"pages": {}, "external_requests": [], "screenshots": [], "checks": {}}
    t0 = time.time()
    try:
        for _ in range(240):
            try:
                urllib.request.urlopen(BASE + "/api/v3/meta", timeout=2)
                break
            except Exception:
                time.sleep(0.5)
        with sync_playwright() as p:
            b = p.chromium.launch(headless=True, args=["--no-proxy-server"])

            def ctx(width, view):
                c = b.new_context(viewport={"width": width, "height": 900}, reduced_motion="reduce")
                c.add_init_script(f"try {{ localStorage.setItem('matchday.view', '{view}'); }} catch (e) {{}}")

                def guard(route):
                    u = route.request.url
                    if u.startswith(BASE) or u.startswith("data:"):
                        return route.continue_()
                    res["external_requests"].append(u)
                    return route.abort()
                c.route("**/*", guard)
                return c

            for width in (1440, 390):
                for view in ("scout", "analyst"):
                    c = ctx(width, view)
                    for key, url, shot, wait in PAGES:
                        pg = c.new_page()
                        errs, fails = [], []
                        pg.on("console", lambda m, e=errs: e.append(m.text) if m.type == "error" else None)
                        pg.on("pageerror", lambda x, e=errs: e.append(str(x)))
                        pg.on("requestfailed", lambda r, f=fails: f.append(r.url))
                        pg.goto(BASE + url)
                        pg.wait_for_load_state("networkidle")
                        try:
                            pg.wait_for_selector(wait, timeout=45000)
                        except Exception:
                            errs.append(f"missing {wait}")
                        pg.wait_for_timeout(800)
                        over = pg.evaluate("() => document.documentElement.scrollWidth > window.innerWidth + 1")
                        k = f"{key}|{view}|{width}"
                        res["pages"][k] = {"console_errors": errs, "failed_requests": fails, "horizontal_overflow": over}
                        if key == "simulator":
                            res["checks"][k] = pg.evaluate("""() => ({beats: [...document.querySelectorAll('.beat h3')].map((x) => x.textContent),
                                assumes: document.body.innerText.includes('Assumes he plays his usual position'),
                                slotted: document.body.innerText.includes('Slotted as:'), copy: document.body.innerText.includes('Quality per game travels with a player')})""")
                        if key == "transfer_bargains":
                            res["checks"][k] = pg.evaluate("""() => ({tabs: [...document.querySelectorAll('[role=tab]')].map((x) => x.textContent),
                                waiting: /waiting for market values/i.test(document.body.innerText)})""")
                        if key == "transfer_gems":
                            res["checks"][k] = pg.evaluate("""() => ({note: document.body.innerText.includes('Chosen on performance only. Price and contract are not considered yet.'),
                                banner: document.body.innerText.includes('Early sign'), no_diamond: !/\\bdiamonds?\\b/i.test(document.querySelector('main').innerText)})""")
                        if key == "club":
                            res["checks"][k] = pg.evaluate("""() => ({bargains: /bargains \(value for money\)/i.test(document.body.innerText),
                                gems: /hidden gems \(by performance\)/i.test(document.body.innerText), most: /most points added to/i.test(document.body.innerText)})""")
                        if key == "player":
                            pg.evaluate("() => { const r = [...document.querySelectorAll('input[name=dep]')].find((x) => x.value === 'next'); if (r) r.click(); }")
                            pg.wait_for_timeout(1500)
                            res["checks"][k] = pg.evaluate("() => ({next: /next in .* squad|no next player in line/.test(document.body.innerText)})")
                        if shot and (view == "scout" or key in ("simulator", "transfer_gems", "transfer_bargains", "cards", "club")):
                            f = OUT / f"{shot}_{view}_{width}.png"
                            if key == "simulator":
                                el = pg.query_selector("section.hero")
                                el.screenshot(path=str(f)) if el else pg.screenshot(path=str(f))
                            elif key == "report":
                                pg.evaluate("() => document.getElementById('clubvalue').scrollIntoView()")
                                pg.wait_for_timeout(1200)
                                pg.screenshot(path=str(f))
                            else:
                                pg.screenshot(path=str(f), full_page=key not in ("cards", "transfer_gems"))
                            res["screenshots"].append(f.relative_to(ROOT).as_posix())
                        pg.close()
                    c.close()
            # single game cards (app) for three players
            c = ctx(1440, "scout")
            for pid in (123761, 332325, 430774):
                pg = c.new_page()
                pg.goto(BASE + f"/#/player/{pid}?season=2025-26")
                pg.wait_for_selector(".gamecard", timeout=45000)
                pg.wait_for_timeout(600)
                f = OUT / f"card_app_{pid}.png"
                pg.query_selector(".gamecard").screenshot(path=str(f))
                res["screenshots"].append(f.relative_to(ROOT).as_posix())
                pg.close()
            c.close()
            b.close()
    finally:
        srv.terminate()
    bad = {k: v for k, v in res["pages"].items() if v["console_errors"] or v["failed_requests"] or v["horizontal_overflow"]}
    res["summary"] = {"page_views": len(res["pages"]), "pages_with_problems": bad, "external_requests": len(res["external_requests"]),
                      "runtime_s": round(time.time() - t0)}
    (OUT / "checks_parts.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res["summary"], indent=1)[:3000])
    print(json.dumps(res["checks"], indent=1)[:3000])


if __name__ == "__main__":
    main()
