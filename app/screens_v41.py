"""v4.1 browser pass (short final audit) in headless Chromium (already installed; nothing is downloaded).

    python app/screens_v41.py [--port 8773]

Starts the app on 127.0.0.1 and opens, at 1440 px and 390 px in Scout and Analyst view: Teams & styles, Arsenal, Man Utd, the
manager-changes section, Bruno Fernandes' player page (Game-state view in Analyst), /models and /report. Same per-load checks as
app/screens_v4.py (heading visible, no None / null / undefined / NaN, no raw keys, no console or page errors, every request to a host other
than 127.0.0.1 blocked and counted), plus the v4.1 wording: robust-only findings, "too few matches to judge", the small-samples line,
the FDR headline and Bruno's framing. Screenshots to reports/app_screens/v41/; results to checks.json.
"""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))
import screens_final as sf  # noqa: E402
import screens_v4 as s4  # noqa: E402  (Scout raw-label pattern)

OUT = ROOT / "reports" / "app_screens" / "v41"
PORT = int(sys.argv[sys.argv.index("--port") + 1]) if "--port" in sys.argv else 8773
BASE = f"http://127.0.0.1:{PORT}"
sf.BASE = BASE
NO_MOVER = "No player's numbers change clearly once game state is accounted for"
# name -> (path, {view or "both": [texts that must appear]}, [texts that must not appear in Scout])
PAGES = {
    "styles": ("/styles", {"both": ["What changes with the score", "both methods agree"], "analyst": ["depends on method"]}, []),
    "managers": ("/styles?section=managers", {"both": ["too few matches to judge", "Small samples: points per game swings a lot over a few matches."]}, []),
    "team_arsenal": ("/styles/team/13?season=2025-26", {}, []),
    "team_man_utd": ("/styles/team/32?season=2025-26", {"both": ["Small samples: points per game swings a lot over a few matches."]}, []),
    "bruno_game_state": ("/player/123761/overview?season=2025-26",
                         {"analyst": ["Game-state view", "Adjusting for Man Utd's game state barely changes his numbers, so his risk-and-reward profile is his own."]},
                         []),
    "models": ("/models", {"both": [NO_MOVER]}, []),
    "report": ("/report", {}, []),
}


def main() -> int:
    from playwright.sync_api import sync_playwright
    OUT.mkdir(parents=True, exist_ok=True)
    srv = subprocess.Popen([sys.executable, str(ROOT / "app" / "server.py"), "--port", str(PORT)], cwd=ROOT)
    res = {"pages": {}, "external_requests": [], "screenshots": []}
    try:
        sf.wait_server()
        with sync_playwright() as p:
            br = p.chromium.launch()
            for width in (1440, 390):
                for view in ("scout", "analyst"):
                    for name, (path, want, _) in PAGES.items():
                        c = br.new_context(viewport={"width": width, "height": 900 if width > 600 else 844}, device_scale_factor=1)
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
                        pg.evaluate("() => document.querySelectorAll('details').forEach((d) => { d.open = true; })")   # check drawer contents too
                        txt = pg.evaluate(sf.TEXT_JS)
                        h1 = pg.locator("h1").first
                        need = want.get("both", []) + want.get(view, [])
                        missing = [t for t in need if t not in txt]
                        r = {"heading_visible": bool(h1.count()) and h1.is_visible(), "empty_values": sorted(set(sf.EMPTY.findall(txt))),
                             "raw_keys": sorted(set(sf.RAW.findall(txt)))[:10] if name != "report" else [],
                             "scout_raw": sorted(set(s4.SCOUT_RAW.findall(txt)))[:10] if view == "scout" and name != "report" else [],
                             "errors": list(errs), "error_text": "Could not load this page" in txt or "Page not found" in txt, "loaded": loaded,
                             "missing_text": missing, "citation_needed": txt.count("[CITATION NEEDED]")}
                        if name == "bruno_game_state" and view == "scout":
                            r["uncorrected_list_in_scout"] = "likely noise" in txt.lower()
                        res["pages"][f"{name}|{width}|{view}"] = r
                        f = OUT / f"{name}_{width}_{view}.png"
                        try:
                            pg.screenshot(path=str(f), full_page=True, timeout=90000)
                            res["screenshots"].append(f.relative_to(ROOT).as_posix())
                        except Exception as e:                       # noqa: BLE001
                            r["errors"].append(f"screenshot: {str(e)[:120]}")
                        c.close()
            br.close()
    finally:
        srv.terminate()
        srv.wait(timeout=20)
    bad = {k: v for k, v in res["pages"].items()
           if not v["heading_visible"] or v["empty_values"] or v["raw_keys"] or v["scout_raw"] or v["errors"] or v["error_text"] or not v["loaded"]
           or v["missing_text"] or v["citation_needed"] or v.get("uncorrected_list_in_scout")}
    res["summary"] = {"loads_checked": len(res["pages"]), "pages_with_problems": len(bad), "problems": bad,
                      "console_errors": sum(len(v["errors"]) for v in res["pages"].values()),
                      "external_requests": len(res["external_requests"]), "screenshots": len(res["screenshots"])}
    (OUT / "checks.json").write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({k: v for k, v in res["summary"].items() if k != "problems"}, indent=1))
    for k, v in list(bad.items())[:40]:
        print(k, {a: b for a, b in v.items() if b and a not in ("heading_visible", "loaded")})
    return 1 if bad or res["external_requests"] else 0


if __name__ == "__main__":
    sys.exit(main())
