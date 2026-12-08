"""App v3.3 checks in a headless browser (Playwright Chromium, already installed; nothing is downloaded).

    python app/screens_v33.py [--port 8769]

Starts the app on 127.0.0.1 and opens, at 1440 px and 390 px in Scout and Analyst view: Wharton Overview / All measures / Compare
(Wharton vs Rice vs Anderson) / At another club, Bruno At another club, Raya All measures, the Players table (centre-backs sorted by
headers won) and /bargains at All ages, Under 25 and 31+ with wages on and off. For each page: heading visible, no None / null / undefined /
NaN, no raw metric keys, no console or page errors; every request to a host other than 127.0.0.1 is blocked and counted.
Interactive checks (1440, Scout): the departure selector moves BOTH panels to the same number; two named picks give different numbers.
Screenshots: reports/app_screens/v3_3/. Results: reports/app_screens/v3_3/checks.json.
"""
import json
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "app_screens" / "v3_3"
PORT = int(sys.argv[sys.argv.index("--port") + 1]) if "--port" in sys.argv else 8769
BASE = f"http://127.0.0.1:{PORT}"
W, BRUNO, RICE, ANDERSON, RAYA = 430774, 123761, 332325, 402596, 276366
PAGES = {
    "wharton_overview": f"/player/{W}/overview",
    "wharton_all_measures": f"/player/{W}/details",
    "wharton_compare": f"/player/{W}/compare?season=2025-26&with={RICE},{ANDERSON}",
    "wharton_another_club": f"/player/{W}/another",
    "bruno_another_club": f"/player/{BRUNO}/another",
    "raya_all_measures": f"/player/{RAYA}/details",
    "players_cb_aerials": "/player?group=CB&season=2025-26&sort=aerials_won_p90&dir=desc",
    "bargains_all_wages_on": "/bargains",
    "bargains_under25_wages_on": "/bargains?age_max=24",
    "bargains_31plus_wages_on": "/bargains?age_min=31",
    "bargains_all_wages_off": "/bargains?wages=0",
    "bargains_under25_wages_off": "/bargains?age_max=24&wages=0",
    "bargains_31plus_wages_off": "/bargains?age_min=31&wages=0",
    "gems_under25": "/transfer?season=2025-26&age_max=24",
    "hub_simulator": f"/hub?player={W}",
}
LABELS = json.loads((ROOT / "app" / "content" / "metric_labels.json").read_text(encoding="utf-8"))["metrics"]
RAW = re.compile(r"\b(?:" + "|".join(sorted(map(re.escape, LABELS), key=len, reverse=True)) + r")\b|lo90|hi90|\bplayer_id\b|\bteam_id\b")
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
    return f"try {{ localStorage.setItem('matchday.view', '{v}'); sessionStorage.setItem('matchday.models.view', '{v}'); }} catch (e) {{}}"


def num(t):
    m = re.search(r"[−-]?\d+\.\d", t)
    return float(m.group(0).replace("−", "-")) if m else None


def main():
    from playwright.sync_api import sync_playwright
    OUT.mkdir(parents=True, exist_ok=True)
    srv = subprocess.Popen([sys.executable, str(ROOT / "app" / "server.py"), "--port", str(PORT)], cwd=ROOT)
    res = {"pages": {}, "external_requests": [], "screenshots": [], "interactive": {}}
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

            def settle(pg):
                pg.wait_for_load_state("networkidle")
                pg.wait_for_function("() => { const m = document.querySelector('#main'); return m && !/Loading…/.test(m.innerText) && m.innerText.length > 200; }",
                                     timeout=30000)
                pg.wait_for_load_state("networkidle")

            for width in (1440, 390):
                for view in ("scout", "analyst"):
                    c = ctx(width, view)
                    pg = c.new_page()
                    errs = []
                    pg.on("console", lambda m: errs.append(f"console: {m.text}") if m.type == "error" else None)
                    pg.on("pageerror", lambda e: errs.append(f"pageerror: {e}"))
                    for name, path in PAGES.items():
                        errs.clear()
                        pg.goto(BASE + path)
                        settle(pg)
                        if name == "wharton_all_measures":
                            pg.locator("details.drawer summary").first.click()          # open the noisy list so it is checked too
                        txt = pg.evaluate(TEXT_JS)
                        h1 = pg.locator("h1").first
                        res["pages"][f"{name}|{width}|{view}"] = {
                            "heading_visible": h1.is_visible(), "empty_values": sorted(set(EMPTY.findall(txt))),
                            "raw_keys": sorted(set(RAW.findall(txt)))[:10], "errors": list(errs), "error_text": "Could not load this page" in txt}
                        f = OUT / f"{name}_{width}_{view}.png"
                        pg.screenshot(path=str(f), full_page=width > 600)
                        res["screenshots"].append(f.relative_to(ROOT).as_posix())
                    c.close()

            # H1 / H2: the selector drives both panels
            c = ctx(1440, "scout")
            pg = c.new_page()
            pg.goto(BASE + f"/player/{W}/overview")
            settle(pg)
            out = {}

            def panels():
                pg.wait_for_load_state("networkidle")
                pg.wait_for_timeout(300)
                left = pg.locator("#dep-h ~ div[aria-live] .callout").first.inner_text()
                right = pg.locator("section[aria-label='Points above the chosen replacement']").first
                return {"title": right.locator("h2").inner_text(), "headline": num(right.locator(".pts").inner_text()), "left": left,
                        "baseline": right.locator(".tag").first.inner_text()}
            out["replacement"] = panels()
            for v in ("average", "next"):
                pg.locator(f"input[name=dep][value={v}]").check()
                out[v] = panels()
            pg.locator("input[name=dep][value=player]").check()
            for who in ("Declan Rice", "Daichi Kamada"):
                box = pg.get_by_role("combobox", name="Replacement player")
                box.fill(who.split()[1])
                pg.locator("[role=listbox] li", has_text=who).first.click()
                out[f"named:{who}"] = panels()
            res["interactive"] = out
            c.close()
            br.close()
    finally:
        srv.terminate()
        srv.wait(timeout=20)
    bad = {k: v for k, v in res["pages"].items() if not v["heading_visible"] or v["empty_values"] or v["raw_keys"] or v["errors"] or v["error_text"]}
    res["summary"] = {"pages_checked": len(res["pages"]), "pages_with_problems": len(bad), "problems": bad, "external_requests": len(res["external_requests"])}
    (OUT / "checks.json").write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(res["summary"], indent=1, ensure_ascii=False)[:4000])
    print(json.dumps(res["interactive"], indent=1, ensure_ascii=False))
    return 1 if bad or res["external_requests"] else 0


if __name__ == "__main__":
    sys.exit(main())
