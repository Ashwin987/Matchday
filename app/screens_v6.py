"""v6 browser pass in headless Chromium (already installed; nothing is downloaded).

    python app/screens_v6.py [--port 8777]

Starts the app on 127.0.0.1 and opens, at 1440 px and 390 px in Scout and Analyst view: Haaland, Bruno Fernandes, Saka, Wharton, Xhaka,
Andersen and Saliba (Overview panels, Set pieces tab, At another club with Tactic fit), a bottom-half club (Wolves) and Arsenal (club page
and Teams & styles page), the Players table views and filters (Set-piece specialists, Low-block midfielders, Fits tactic, finishing columns
in "show all measures"), the Transfer Room and bargains with the tactic filter, /models (v6 cards) and /results. Same per-load checks as
app/screens_v5.py (heading, no None / null / NaN, no raw keys, no console or page errors, every request to a host other than 127.0.0.1
blocked and counted) plus the v6 panels and label rules. Screenshots to reports/app_screens/v6/; results to checks.json.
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

OUT = ROOT / "reports" / "app_screens" / "v6"
PORT = int(sys.argv[sys.argv.index("--port") + 1]) if "--port" in sys.argv else 8777
BASE = f"http://127.0.0.1:{PORT}"
sf.BASE = BASE
PLAYERS = {"haaland": (315227, "ST"), "bruno": (123761, "AM"), "saka": (367185, "ST"), "wharton": (430774, "DM/CM"), "xhaka": (89401, "DM/CM"),
           "andersen": (231135, "CB"), "saliba": (361822, "CB"), "rice": (332325, "DM/CM")}
CLUBS = {"wolves": 161, "arsenal": 13}
M6 = json.loads((ROOT / "app" / "data" / "v6" / "models.json").read_text(encoding="utf-8"))


def pages() -> dict:
    out = {}
    for n, (p, _) in PLAYERS.items():
        out[f"{n}_overview"] = f"/player/{p}/overview?season=2025-26"
        out[f"{n}_setpieces"] = f"/player/{p}/setpieces?season=2025-26"
        out[f"{n}_another"] = f"/player/{p}/another?season=2025-26"
    for n, t in CLUBS.items():
        out[f"club_{n}"] = f"/club/{t}?season=2025-26"
        out[f"team_{n}"] = f"/styles/team/{t}?season=2025-26"
    out["players_setpieces"] = "/player?group=CB&season=2025-26&view6=setpieces"
    out["players_lowblock"] = "/player?group=DM%2FCM&season=2025-26&view6=lowblock"
    out["players_tactic"] = "/player?group=ST&season=2025-26&tactic=HIGH_PRESS_433"
    out["players_w_all"] = "/player?group=W&season=2025-26&all=1"
    out["transfer_tactic"] = "/transfer?season=2025-26&tactic=LOW_BLOCK_541"
    out["bargains_tactic"] = "/bargains?tactic=HIGH_PRESS_433"
    out["models"] = "/models#m-v6-finishing"
    out["models_pressure"] = "/models#m-v6-pressure"                # v6.1: registered + amendment 2
    out["models_fit"] = "/models#m-v6-fit"
    out["results"] = "/results"
    return out


def v6_checks(pg, name, txt, view) -> list:
    P = []
    has = lambda sel: pg.locator(sel).count() > 0  # noqa: E731
    pl = next((k for k in PLAYERS if name.startswith(k + "_")), None)
    if "Clinical finisher" in txt and not any(r["model"].startswith("Finishing") and r["verdict"] == "real skill" for r in M6["finishing"]["rows"]):
        P.append("'Clinical finisher' shown although the finishing test did not pass")
    if "Performs under pressure" in txt and not M6["pressure"]["any_list"]:
        P.append("'Performs under pressure' shown although no measure survives amendment 2")
    if "Counter 4-4-2" in txt or "Counter-attacking 4-4-2" in txt:
        P.append("old counter label shown")
    if pl:
        g = PLAYERS[pl][1]
        if name.endswith("_overview"):
            if g in ("W", "AM", "ST") and not has("[data-v6='finishing']"):
                P.append("Finishing panel missing")
            if g in ("W", "AM", "ST", "DM/CM") and not has("[data-v6='pressure']"):
                P.append("Under pressure panel missing")
            if g in ("DM/CM", "AM") and not has("[data-v6='lowblock']"):
                P.append("Low-block profile missing")
            if g not in ("DM/CM", "AM") and has("[data-v6='lowblock']"):
                P.append("Low-block profile shown outside DM/CM and AM")
        if name.endswith("_setpieces"):
            if not has("[data-v6='setpieces']"):
                P.append("Set pieces tab content missing")
            secs = pg.locator("[data-v6='setpieces'] table[data-section]").evaluate_all("(ts) => ts.map((t) => t.dataset.section)")
            if g not in ("CB", "DM/CM", "GK") and "defending" in secs:
                P.append(f"defending set-piece section shown for {g}")
            tabs = [x.strip().lower() for x in pg.locator("[role=tab]").all_inner_texts()]           # CSS upper-cases the labels
            if "set pieces" not in tabs or "all measures" not in tabs or tabs.index("set pieces") != tabs.index("all measures") + 1:
                P.append(f"Set pieces tab not after All measures: {tabs}")
        if name.endswith("_another"):
            if not has("[data-v6='tactic-fit']"):
                P.append("Tactic fit missing")
            elif M6["tactic_fit"]["label"] not in txt:
                P.append("tactic-fit wording missing")
    if name.startswith("club_"):
        for k in ("team-setpieces", "team-tactics"):
            if not has(f"[data-v6='{k}']"):
                P.append(f"{k} missing on club page")
    if name.startswith("team_"):
        for k in ("team-finishing", "team-setpieces"):
            if not has(f"[data-v6='{k}']"):
                P.append(f"{k} missing on team page")
    if name.startswith("players_"):
        hdr = [x.strip() for x in pg.locator("table.ptable thead th").all_inner_texts()]
        if name == "players_setpieces" and not any("Set-piece" in x or "set pieces" in x.lower() for x in hdr):
            P.append(f"no set-piece columns: {hdr}")
        if name == "players_lowblock" and not any("Technical retainer" in x for x in hdr):
            P.append(f"no low-block columns: {hdr}")
        if name == "players_tactic":
            if not any(x.startswith("Fit:") for x in hdr) or not has("[data-filter='tactic']"):
                P.append("tactic filter column or rule line missing")
        if name == "players_w_all" and not any("Shot selection" in x or "npxG per shot" in x for x in hdr):
            P.append("finishing columns missing for wingers in show all measures")
    if name in ("transfer_tactic", "bargains_tactic"):
        if not has("select[data-filter='tactic']"):
            P.append("tactic filter missing")
        if not has("[data-v6='pressure-performers']"):
            P.append("pressure performers section missing")
        if M6["pressure"]["no_list_statement"] not in txt and len(M6["pressure"]["lists_shown"]) < 3:
            P.append("no-list statement missing for a measure without a list")
    if name == "models_pressure" and not ("Amendment 2" in txt and "Registered" in txt):
        P.append("pressure card does not show both results")
    if name == "models_fit" and "correlation" not in txt:
        P.append("fit card does not describe the amended score")
    if name == "models":
        for k in ("v6-finishing", "v6-wp", "v6-pressure", "v6-setpieces", "v6-lowblock", "v6-fit"):
            if not has(f"#m-{k}"):
                P.append(f"/models card {k} missing")
    if name == "results":
        for f in M6["findings"]:
            if f["title"] not in txt:
                P.append(f"result missing: {f['title']}")
    return P


def main() -> int:
    from playwright.sync_api import sync_playwright
    OUT.mkdir(parents=True, exist_ok=True)
    srv = subprocess.Popen([sys.executable, str(ROOT / "app" / "server.py"), "--port", str(PORT)], cwd=ROOT)
    res = {"pages": {}, "external_requests": [], "screenshots": []}
    try:
        sf.wait_server()
        import urllib.request
        for u in ("/api/v3/meta", "/api/v3/player/315227?view=scout", "/api/v6/models"):          # warm up (cold-start race in the FastAPI app)
            urllib.request.urlopen(BASE + u, timeout=120).read()
        with sync_playwright() as p:
            br = p.chromium.launch()
            for width in (1440, 390):
                for view in ("scout", "analyst"):
                    for name, path in pages().items():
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
                        try:
                            pg.goto(BASE + path)
                            pg.wait_for_load_state("networkidle")
                            pg.wait_for_function("() => { const m = document.querySelector('#main'); return m && !/Loading…/.test(m.innerText) && m.innerText.length > 150; }", timeout=60000)
                            pg.wait_for_load_state("networkidle")
                            if name.startswith("players_"):
                                pg.wait_for_selector("table.ptable thead th", timeout=30000)
                            if name == "bargains_tactic":
                                pg.wait_for_selector("select[data-filter='tactic']", timeout=30000)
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
                        r["problems"] = v6_checks(pg, name, txt, view) if loaded else []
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
           if not v["heading_visible"] or v["empty_values"] or v["raw_keys"] or v["scout_raw"] or v["errors"] or v["error_text"] or not v["loaded"] or v["problems"]}
    res["console_errors"] = sum(len(v["errors"]) for v in res["pages"].values())
    res["failures"] = sorted(bad)
    res["summary"] = {"loads_checked": len(res["pages"]), "pages_with_problems": len(bad), "problems": bad,
                      "console_errors": res["console_errors"], "external_requests": len(res["external_requests"]), "screenshots": len(res["screenshots"])}
    res["external_request_urls"] = res["external_requests"][:20]
    res["external_requests"] = len(res["external_requests"])
    (OUT / "checks.json").write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({k: v for k, v in res["summary"].items() if k != "problems"}, indent=1))
    for k, v in list(bad.items())[:60]:
        print(k, {a: b for a, b in v.items() if b and a not in ("heading_visible", "loaded")})
    return 1 if bad or res["external_requests"] else 0


if __name__ == "__main__":
    sys.exit(main())
