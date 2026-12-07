"""App v3 checks in a headless browser (Playwright Chromium, already installed; nothing is downloaded).

    python app/screens_v3.py [--port 8766]

Starts the app on 127.0.0.1, opens every v3 page (and every v1/v2 page) in Scout and Analyst view at 1440 px and 390 px, and records:
console errors, page errors, failed requests and ANY request to a host other than 127.0.0.1 (those are blocked and counted).
Keyboard checks: the simulator combobox, the player tabs and the departure tool. Screenshots: reports/app_screens/v3/ (each page in
both views at 1440 px, plus Hub, Player and Club at 390 px). Results: reports/app_screens/v3/checks.json.
"""
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "app_screens" / "v3"
PORT = int(sys.argv[sys.argv.index("--port") + 1]) if "--port" in sys.argv else 8766
BASE = f"http://127.0.0.1:{PORT}"
PAGES = {"hub": "#/hub", "players": "#/player", "player": "#/player/123761/overview?season=2025-26",
         "player_highlights": "#/player/123761/highlights?season=2025-26", "player_another": "#/player/123761/another?season=2025-26",
         "player_compare": "#/player/123761/compare?season=2025-26", "player_details": "#/player/123761/details?season=2025-26",
         "player_gk": "#/player/276366/overview?season=2025-26", "clubs": "#/clubs", "club": "#/club/32?season=2025-26",
         "transfer": "#/transfer", "results": "#/results"}
LEGACY = {"findings": "#/findings", "teams": "#/teams/13", "players_v2": "#/players/367185", "scouting": "#/scouting/394786", "compare": "#/compare",
          "matches": "#/matches/1983850?team=32&season=2026-27", "movers": "#/movers", "models": "#/models", "value": "#/value", "transfer_v2": "#/transfer-v2"}
SHOTS_1440 = ["hub", "players", "player", "player_highlights", "player_another", "player_compare", "player_details", "clubs", "club", "transfer", "results"]
SHOTS_390 = ["hub", "player", "club"]


def wait_server():
    for _ in range(240):
        try:
            urllib.request.urlopen(BASE + "/api/v3/meta", timeout=2)
            return
        except Exception:
            time.sleep(0.5)
    raise SystemExit("server did not start")


def main():
    from playwright.sync_api import sync_playwright
    OUT.mkdir(parents=True, exist_ok=True)
    srv = subprocess.Popen([sys.executable, str(ROOT / "app" / "server.py"), "--port", str(PORT)], cwd=ROOT)
    res = {"pages": {}, "external_requests": [], "keyboard": {}, "screenshots": []}
    try:
        wait_server()
        with sync_playwright() as p:
            b = p.chromium.launch(headless=True, args=["--no-proxy-server"])

            def ctx(width, v):
                c = b.new_context(viewport={"width": width, "height": 900}, device_scale_factor=1, reduced_motion="reduce" if width == 390 else "no-preference")
                c.add_init_script(f"try {{ localStorage.setItem('matchday.view', '{v}'); }} catch (e) {{}}")

                def guard(route):
                    u = route.request.url
                    if u.startswith(BASE) or u.startswith("data:"):
                        return route.continue_()
                    res["external_requests"].append(u)
                    return route.abort()
                c.route("**/*", guard)
                return c

            def visit(c, name, frag, width, v, shot):
                pg = c.new_page()
                errs, fails = [], []
                pg.on("console", lambda m: errs.append(m.text) if m.type == "error" else None)
                pg.on("pageerror", lambda e: errs.append(str(e)))
                pg.on("requestfailed", lambda r: fails.append(r.url))
                pg.goto(BASE + "/" + frag)
                pg.wait_for_load_state("networkidle")
                try:
                    pg.wait_for_function("() => !document.querySelector('#main > p.muted') && !document.querySelector('#tabpanel > p.muted')", timeout=30000)
                except Exception:
                    errs.append("page did not finish loading")
                pg.wait_for_timeout(900)
                txt = pg.inner_text("#main")
                bad = "Could not load this page" in txt
                over = pg.evaluate("() => document.documentElement.scrollWidth > window.innerWidth + 1")
                junk = pg.evaluate("() => { const w = document.createTreeWalker(document.getElementById('main'), NodeFilter.SHOW_TEXT); const out = []; "
                                   "while (w.nextNode()) { const t = w.currentNode.textContent.trim(); if (/^(null|undefined|NaN)$/.test(t) || /\b(undefined|NaN)\b/.test(t)) out.push(t.slice(0, 80)); } return out; }")
                if junk:
                    errs.append(f"stray text: {junk[:5]}")
                key = f"{name}|{v}|{width}"
                res["pages"][key] = {"console_errors": errs, "failed_requests": fails, "load_error": bad, "horizontal_overflow": over, "chars": len(txt)}
                if shot:
                    f = OUT / f"{name}_{v}_{width}.png"
                    pg.screenshot(path=str(f), full_page=True)
                    res["screenshots"].append(f.relative_to(ROOT).as_posix())
                pg.close()

            for v in ("scout", "analyst"):
                for width in (1440, 390):
                    c = ctx(width, v)
                    for name, frag in PAGES.items():
                        visit(c, name, frag, width, v, (width == 1440 and name in SHOTS_1440) or (width == 390 and name in SHOTS_390))
                    if width == 1440:
                        for name, frag in LEGACY.items():
                            visit(c, name, frag, width, v, False)
                    c.close()

            # ---------------------------------------------------------------- keyboard
            (OUT / "checks.json").write_text(json.dumps(res, indent=1), encoding="utf-8")       # pages saved even if a keyboard step fails
            c = ctx(1440, "scout")
            pg = c.new_page()
            pg.goto(BASE + "/#/hub")
            pg.wait_for_selector(".beat")
            inp = pg.locator(".hero input[role=combobox]")
            inp.focus()
            pg.keyboard.type("Bukayo Saka")
            pg.keyboard.press("ArrowDown")
            pg.keyboard.press("Enter")
            pg.wait_for_function("() => [...document.querySelectorAll('.hero strong')].some(e => e.textContent.includes('Saka'))", timeout=15000)
            pg.keyboard.press("Tab")
            focused = pg.evaluate("() => document.activeElement.id")
            pg.keyboard.press("ArrowDown")
            pg.wait_for_timeout(1200)
            club_now = pg.evaluate("() => document.querySelector('#sim-club').selectedOptions[0].textContent")
            beat_has = pg.evaluate("(c) => document.querySelector('.beats').innerText.includes(c)", club_now)
            res["keyboard"]["simulator"] = {"picked_saka": True, "tab_to_club_select": focused == "sim-club", "arrow_changed_club": club_now, "beats_updated": beat_has}
            # tabs
            pg.goto(BASE + "/#/player/123761/overview?season=2025-26")
            pg.wait_for_selector("[role=tab][aria-selected=true]")
            pg.wait_for_function("() => !document.querySelector('#tabpanel > p.muted')", timeout=30000)
            pg.locator("[role=tab][aria-selected=true]").focus()
            pg.keyboard.press("ArrowRight")
            pg.wait_for_timeout(800)
            sel = pg.evaluate("() => document.querySelector('[role=tab][aria-selected=true]').id")
            foc = pg.evaluate("() => document.activeElement.id")
            pg.keyboard.press("End")
            pg.wait_for_timeout(1500)
            sel_end = pg.evaluate("() => document.querySelector('[role=tab][aria-selected=true]').id")
            res["keyboard"]["tabs"] = {"arrow_right_selects": sel == "tab-highlights", "focus_follows": foc == "tab-highlights", "end_selects_last": sel_end == "tab-details"}
            # departure tool
            pg.keyboard.press("Home")
            pg.wait_for_function("() => document.querySelector('input[name=dep]') && document.querySelector('.callout')", timeout=30000)
            before = pg.inner_text("#dep-h + fieldset ~ div[aria-live]")
            pg.locator("input[name=dep][value=replacement]").focus()
            pg.keyboard.press("ArrowRight")
            pg.wait_for_timeout(1200)
            after = pg.inner_text("#dep-h + fieldset ~ div[aria-live]")
            checked = pg.evaluate("() => document.querySelector('input[name=dep]:checked').value")
            res["keyboard"]["departure"] = {"arrow_selects_average": checked == "average", "sentence_changed": before != after, "sentence": after[:200]}
            # PhotoSlot fallback: no player images shipped -> initials shown, no <img>
            ph = pg.evaluate("() => { const e = document.querySelector('.gamecard .photo'); return {text: e.textContent, img: !!e.querySelector('img'), label: e.getAttribute('aria-label')}; }")
            res["keyboard"]["photo_slot"] = ph
            c.close()
            b.close()
    finally:
        srv.terminate()
        srv.wait(timeout=30)
    bad = {k: v for k, v in res["pages"].items() if v["console_errors"] or v["failed_requests"] or v["load_error"] or v["horizontal_overflow"]}
    res["summary"] = {"pages_opened": len(res["pages"]), "pages_with_problems": bad, "external_requests": len(res["external_requests"]),
                      "screenshots": len(res["screenshots"])}
    (OUT / "checks.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res["summary"], indent=1)[:4000])
    print(json.dumps(res["keyboard"], indent=1))


if __name__ == "__main__":
    main()
