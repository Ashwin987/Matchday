"""v4.2 browser pass in headless Chromium (already installed; nothing is downloaded).

    python app/screens_v42.py [--port 8774]

Starts the app on 127.0.0.1 and opens, at 1440 px and 390 px in Scout and Analyst view: Saliba, Senesi, Humphreys, Wharton, Raya and Haaland
(Overview, Contract, All measures), the Players table for centre-backs sorted by OVR, /results, /about and the homepage. Same per-load checks as
app/screens_v41.py (heading, no None / null / NaN, no raw keys, no console or page errors, every request to a host other than 127.0.0.1
blocked and counted), plus v4.2: the card's big number is OVR v2; the On-ball value rating is shown on the Overview; no value, contract or
wage on the game card or the Overview; the Contract tab shows the player's data or 'Value not available'; /results shows no unproven label;
'too close to call' appears nowhere; /about has the two author links (plain text links, opened in a new tab, nothing loaded from them).
Screenshots to reports/app_screens/v4_2/; results to checks.json.
"""
import json
import re
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))
import screens_final as sf  # noqa: E402
import screens_v4 as s4  # noqa: E402

OUT = ROOT / "reports" / "app_screens" / "v4_2"
PORT = int(sys.argv[sys.argv.index("--port") + 1]) if "--port" in sys.argv else 8774
BASE = f"http://127.0.0.1:{PORT}"
sf.BASE = BASE
PLAYERS = {"saliba": 361822, "senesi": 328330, "humphreys": 467968, "wharton": 430774, "raya": 276366, "haaland": 315227}
MONEY = re.compile(r"Estimated value|FootballTransfers|Salary Sport|Estimated wage|Contract to \d|£\d+(?:\.\d)?m|a week\b", re.I)
UNPROVEN = re.compile(r"not proven|failed|couldn.t test|not testable|exploratory|early sign|pending|depends on method|too close to call", re.I)
LINKS = {"LinkedIn": "https://www.linkedin.com/in/ashwin-ramaseshan-a63188201/", "Sports analytics site": "https://sports-analytics-site-wine.vercel.app/"}


def pages() -> dict:
    out = {}
    for n, pid in PLAYERS.items():
        for tab in ("overview", "contract", "details"):
            out[f"{n}_{tab}"] = f"/player/{pid}/{tab}?season=2025-26"
    out["players_cb_by_ovr"] = "/player?group=CB&season=2025-26&sort=ovr&dir=desc"
    out["results"] = "/results"
    out["about"] = "/about"
    out["home"] = "/"
    return out


def expected_ovr() -> dict:
    O = pd.read_parquet(ROOT / "app" / "data" / "ovr_v2" / "ovr_v2.parquet")
    O = O[O.season == "2025-26"].sort_values("minutes").drop_duplicates("player_id", keep="last").set_index("player_id")
    return {pid: (None if pd.isna(O.at[pid, "ovr_v2"]) else int(O.at[pid, "ovr_v2"]), None if pd.isna(O.at[pid, "onball_ovr"]) else int(O.at[pid, "onball_ovr"]))
            for pid in PLAYERS.values()}


def main() -> int:
    from playwright.sync_api import sync_playwright
    OUT.mkdir(parents=True, exist_ok=True)
    exp = expected_ovr()
    srv = subprocess.Popen([sys.executable, str(ROOT / "app" / "server.py"), "--port", str(PORT)], cwd=ROOT)
    res = {"pages": {}, "external_requests": [], "screenshots": [], "expected_ovr": {str(k): v for k, v in exp.items()}}
    try:
        sf.wait_server()
        with sync_playwright() as p:
            br = p.chromium.launch()
            for width in (1440, 390):
                for view in ("scout", "analyst"):
                    for name, path in pages().items():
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
                            if name.endswith("_contract"):
                                pg.wait_for_selector("[aria-label='Contract']", timeout=30000)
                            if name == "players_cb_by_ovr":
                                pg.wait_for_selector("table.ptable tbody tr", timeout=30000)
                            loaded = True
                        except Exception as e:                       # noqa: BLE001
                            errs.append(f"load: {str(e)[:200]}")
                            loaded = False
                        pg.evaluate("() => document.querySelectorAll('details').forEach((d) => { d.open = true; })")
                        txt = pg.evaluate(sf.TEXT_JS)
                        h1 = pg.locator("h1").first
                        r = {"heading_visible": bool(h1.count()) and h1.is_visible(), "empty_values": sorted(set(sf.EMPTY.findall(txt))),
                             "raw_keys": sorted(set(sf.RAW.findall(txt)))[:10], "scout_raw": sorted(set(s4.SCOUT_RAW.findall(txt)))[:10] if view == "scout" else [],
                             "errors": list(errs), "error_text": "Could not load this page" in txt or "Page not found" in txt, "loaded": loaded,
                             "too_close": "close to call" in txt.lower(), "problems": []}
                        pl = next((k for k in PLAYERS if name.startswith(k + "_")), None)
                        if pl:
                            pid = PLAYERS[pl]
                            card = pg.locator("article.gamecard").first
                            ctext = card.inner_text() if card.count() else ""
                            big = pg.locator("article.gamecard .ovr").first
                            bigtxt = big.inner_text().split("\n")[0].strip() if big.count() else ""
                            want = exp[pid][0]
                            r["card_ovr"] = bigtxt
                            if str(want if want is not None else "–") != bigtxt:
                                r["problems"].append(f"card OVR {bigtxt!r}, expected OVR v2 {want}")
                            if MONEY.search(ctext):
                                r["problems"].append(f"money on the card: {MONEY.search(ctext).group(0)}")
                            if name.endswith("_overview"):
                                panel = pg.locator("#tabpanel").inner_text()
                                if MONEY.search(panel):
                                    r["problems"].append(f"money on the Overview: {MONEY.search(panel).group(0)}")
                                if exp[pid][1] is not None and f"On-ball value rating: {exp[pid][1]}" not in panel:
                                    r["problems"].append("On-ball value rating missing on the Overview")
                                if view == "analyst" and "OVR areas and weights" not in pg.content():
                                    r["problems"].append("area scores and weights missing in Analyst view")
                            if name.endswith("_contract"):
                                panel = pg.locator("#tabpanel").inner_text()
                                if pl == "humphreys" and not ("£10.8m" in panel and "Contract to 2029-06-30" in panel and "a week" in panel):
                                    r["problems"].append("Humphreys' contract data missing")
                                if pl == "saliba" and not ("Value not available" in panel and "Wage not available" in panel):
                                    r["problems"].append("Saliba: 'not available' texts missing")
                                if re.search(r"£0\.0m|£0\b", panel):
                                    r["problems"].append("a zero shown for a missing value")
                        if name == "players_cb_by_ovr":
                            hdr = [x.strip() for x in pg.locator("table.ptable thead th").all_inner_texts()]
                            i = next((j for j, x in enumerate(hdr) if x.startswith("OVR")), None)
                            vals = []
                            if i is not None:
                                for row in pg.locator("table.ptable tbody tr").all()[:15]:
                                    cells = row.locator("th, td").all_inner_texts()
                                    vals.append(cells[i].strip())
                            nums = [int(v) for v in vals if v.isdigit()]
                            r["ovr_column"] = vals[:5]
                            if i is None or not nums or nums != sorted(nums, reverse=True):
                                r["problems"].append(f"Players table not sorted by OVR: {vals[:6]}")
                        if name == "results":
                            m = UNPROVEN.search(txt.replace("Tests that failed or are still pending are described in the Technical Report.", ""))
                            if m:
                                r["problems"].append(f"unproven label on /results: {m.group(0)}")
                            if "Tests that failed or are still pending are described in the Technical Report." not in txt:
                                r["problems"].append("report line missing")
                        if name == "about":
                            for lab, url in LINKS.items():
                                a = pg.locator(f"a[href='{url}']")
                                if not a.count() or a.first.inner_text().strip() != lab or a.first.get_attribute("target") != "_blank" \
                                        or a.first.get_attribute("rel") != "noopener noreferrer":
                                    r["problems"].append(f"about link {lab} missing or wrong")
                        if r["too_close"]:
                            r["problems"].append("'too close to call' shown")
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
           or v["problems"]}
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
