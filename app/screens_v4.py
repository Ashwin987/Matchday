"""v4 browser pass (G4) in headless Chromium (already installed; nothing is downloaded).

    python app/screens_v4.py [--port 8772]

Starts the app on 127.0.0.1 and opens the v4 pages at 1440 px and 390 px in Scout and Analyst view: Teams & styles (style map raw and
score-adjusted), Arsenal, Man Utd, a team with a manager change (Chelsea 2025-26), the manager-changes section, Bruno Fernandes' player
page (Game-state view in Analyst), /models, and the /teams and #/teams redirects. Checks per load (same rules as app/screens_final.py): heading
visible, no None / null / undefined / NaN, no raw metric keys, no console or page errors, every request to a host other than 127.0.0.1 is
blocked and counted; Scout view also must not show raw labels (axis1..5, log PPDA, membership probability). Screenshots to
reports/app_screens/v4/; results to checks.json.
"""
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))
import screens_final as sf  # noqa: E402  (shared patterns: RAW keys, EMPTY values, view init, server wait)

OUT = ROOT / "reports" / "app_screens" / "v4"
PORT = int(sys.argv[sys.argv.index("--port") + 1]) if "--port" in sys.argv else 8772
BASE = f"http://127.0.0.1:{PORT}"
sf.BASE = BASE
PAGES = {
    "styles_raw": ("/styles", "raw"), "styles_adjusted": ("/styles", "adjusted"), "styles_managers": ("/styles?section=managers", "raw"),
    "team_arsenal": ("/styles/team/13?season=2025-26", "raw"), "team_arsenal_adjusted": ("/styles/team/13?season=2025-26", "adjusted"),
    "team_man_utd": ("/styles/team/32?season=2025-26", "raw"), "team_chelsea_manager_change": ("/styles/team/15?season=2025-26", "raw"),
    "bruno_game_state": ("/player/123761/overview?season=2025-26", "raw"), "models": ("/models", "raw"),
    "redirect_teams": ("/teams", "raw"), "redirect_hash_teams": ("/#/teams/13", "raw"), "club_arsenal": ("/club/13?season=2025-26", "raw"),
}
SCOUT_RAW = re.compile(r"\baxis[1-5]\b|log PPDA|membership probability|\bnpxg_|_p90\b")


def main() -> int:
    from playwright.sync_api import sync_playwright
    OUT.mkdir(parents=True, exist_ok=True)
    srv = subprocess.Popen([sys.executable, str(ROOT / "app" / "server.py"), "--port", str(PORT)], cwd=ROOT)
    res = {"pages": {}, "external_requests": [], "screenshots": [], "redirects": {}}
    try:
        sf.wait_server()
        with sync_playwright() as p:
            br = p.chromium.launch()
            for width in (1440, 390):
                for view in ("scout", "analyst"):
                    for name, (path, mode) in PAGES.items():
                        c = br.new_context(viewport={"width": width, "height": 900 if width > 600 else 844}, device_scale_factor=1)
                        c.add_init_script(sf.init_view(view) + f" try {{ sessionStorage.setItem('matchday.styles.mode', '{mode}'); }} catch (e) {{}}")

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
                        try:
                            pg.goto(BASE + path)
                            pg.wait_for_load_state("networkidle")
                            pg.wait_for_function("() => { const m = document.querySelector('#main'); return m && !/Loading…/.test(m.innerText) && m.innerText.length > 150; }", timeout=45000)
                            pg.wait_for_load_state("networkidle")
                            if name == "bruno_game_state" and view == "analyst":
                                pg.wait_for_selector("[aria-label='Game-state view']", timeout=30000)
                            loaded = True
                        except Exception as e:                       # noqa: BLE001
                            errs.append(f"load: {str(e)[:200]}")
                            loaded = False
                        txt = pg.evaluate(sf.TEXT_JS)
                        h1 = pg.locator("h1").first
                        r = {"heading_visible": bool(h1.count()) and h1.is_visible(), "empty_values": sorted(set(sf.EMPTY.findall(txt))),
                             "raw_keys": sorted(set(sf.RAW.findall(txt)))[:10], "scout_raw": sorted(set(SCOUT_RAW.findall(txt)))[:10] if view == "scout" else [],
                             "errors": list(errs), "error_text": "Could not load this page" in txt or "Page not found" in txt, "loaded": loaded,
                             "url": pg.url.replace(BASE, "")}
                        if name == "bruno_game_state":
                            r["game_state_panel"] = "Game-state view" in txt
                            r["panel_expected"] = view == "analyst"
                        if name == "styles_adjusted":
                            r["exploratory_label"] = "exploratory" in txt.lower()
                        if name.startswith("redirect"):
                            res["redirects"][f"{name}|{width}|{view}"] = r["url"]
                        res["pages"][f"{name}|{width}|{view}"] = r
                        f = OUT / f"{name}_{width}_{view}.png"
                        try:
                            pg.screenshot(path=str(f), full_page=True, timeout=60000)
                            res["screenshots"].append(f.relative_to(ROOT).as_posix())
                        except Exception as e:                       # noqa: BLE001
                            r["errors"].append(f"screenshot: {str(e)[:120]}")
                        c.close()
            br.close()
    finally:
        srv.terminate()
        srv.wait(timeout=20)
    bad = {}
    for k, v in res["pages"].items():
        prob = (not v["heading_visible"] or v["empty_values"] or v["raw_keys"] or v["scout_raw"] or v["errors"] or v["error_text"] or not v["loaded"]
                or ("game_state_panel" in v and v["game_state_panel"] != v["panel_expected"]) or v.get("exploratory_label") is False)
        if prob:
            bad[k] = v
    redirect_ok = all(u.startswith("/styles") for u in res["redirects"].values())
    res["summary"] = {"loads_checked": len(res["pages"]), "pages_with_problems": len(bad), "problems": bad, "external_requests": len(res["external_requests"]),
                      "screenshots": len(res["screenshots"]), "redirects_ok": redirect_ok}
    (OUT / "checks.json").write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({k: v for k, v in res["summary"].items() if k != "problems"}, indent=1))
    for k, v in list(bad.items())[:40]:
        print(k, {a: b for a, b in v.items() if b and a not in ("heading_visible", "loaded", "url")})
    return 1 if bad or res["external_requests"] or not redirect_ok else 0


if __name__ == "__main__":
    sys.exit(main())
