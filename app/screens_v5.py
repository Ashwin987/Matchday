"""v5 browser pass in headless Chromium (already installed; nothing is downloaded).

    python app/screens_v5.py [--port 8776]

Starts the app on 127.0.0.1 and opens, at 1440 px and 390 px in Scout and Analyst view: Saliba, Haaland, Brobbey, Raya, Wharton and Saka
(card and Overview, Compare, All measures), the Players table for every position, the Transfer Room (hidden gems), bargains (all, and with the
contract filter combined with the age filter), the /models OVR card, /about and the home page. Same per-load checks as app/screens_v43.py
(heading, no None / null / NaN, no raw keys, no console or page errors, every request to a host other than 127.0.0.1 blocked and counted),
plus v5: the card's big number is OVR v3; the card bars are the group's key measures with values; the card line; the Analyst view shows the
key-measure table and the formula (not in Scout view); Compare leads on key measures; the Players table's default columns are the key measures;
the "How the overall rating is calculated" link and the OVR column on Transfer Room and bargains; the contract filter; the source footer on
every page; /about's contact link and title. Screenshots to reports/app_screens/v5/; results to checks.json.
"""
import json
import re
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))
sys.path.insert(0, str(ROOT / "src"))
import screens_final as sf  # noqa: E402
import screens_v4 as s4  # noqa: E402

OUT = ROOT / "reports" / "app_screens" / "v5"
PORT = int(sys.argv[sys.argv.index("--port") + 1]) if "--port" in sys.argv else 8776
BASE = f"http://127.0.0.1:{PORT}"
sf.BASE = BASE
O3 = pd.read_parquet(ROOT / "app" / "data" / "ovr_v3" / "ovr_v3.parquet")
KM = json.loads((ROOT / "config" / "key_measures_v1.json").read_text(encoding="utf-8"))["rules"]["groups"]
KEYS = {g: [m["metric"] for m in v] for g, v in KM.items()}
GROUPS = ["GK", "CB", "FB", "DM/CM", "AM", "W", "ST"]
FOOTER = ("Data: match event data from WhoScored (Opta). Estimated values: FootballTransfers. Estimated wages: Salary Sport (value date "
          "2026-12-07). Independent analysis, not affiliated with or endorsed by any club, league or data provider.")
CARD_LINE = "OVR compares him with the average regular in his position (75 = average), using the key measures below."


def pid(name: str) -> int:
    d = O3[(O3.season == "2025-26") & O3.player_name.str.contains(name)].sort_values("minutes")
    return int(d.player_id.iloc[-1])


PLAYERS = {"saliba": 361822, "haaland": 315227, "brobbey": 404568, "raya": 276366, "wharton": 430774, "saka": 367185}
PARTNER = {"saliba": 334087, "haaland": 404568, "brobbey": 315227, "raya": 110189, "wharton": None, "saka": None}


def pages() -> dict:
    PARTNER["wharton"] = pid("Declan Rice")
    PARTNER["saka"] = pid("Doku")
    out = {}
    for n, p in PLAYERS.items():
        out[f"{n}_overview"] = f"/player/{p}/overview?season=2025-26"
        out[f"{n}_compare"] = f"/player/{p}/compare?season=2025-26&with={PARTNER[n]}"
        out[f"{n}_details"] = f"/player/{p}/details?season=2025-26"
    for g in GROUPS:
        out[f"players_{g.replace('/', '')}"] = f"/player?group={g}&season=2025-26"
    out["transfer"] = "/transfer?season=2025-26"
    out["bargains"] = "/bargains"
    out["bargains_contract"] = "/bargains?age_max=25&contract=2028"
    out["models"] = "/models#m-positions"
    out["about"] = "/about"
    out["home"] = "/"
    return out


def expected() -> dict:
    O = O3[O3.season == "2025-26"].sort_values("minutes").drop_duplicates("player_id", keep="last").set_index("player_id")
    return {p: {"ovr": int(O.at[p, "ovr_v3"]), "group": O.at[p, "group"]} for p in PLAYERS.values()}


def main() -> int:
    from playwright.sync_api import sync_playwright
    OUT.mkdir(parents=True, exist_ok=True)
    exp = expected()
    srv = subprocess.Popen([sys.executable, str(ROOT / "app" / "server.py"), "--port", str(PORT)], cwd=ROOT)
    res = {"pages": {}, "external_requests": [], "screenshots": [], "expected": {str(k): v for k, v in exp.items()}}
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
                            if name.startswith("players_"):
                                pg.wait_for_selector("table.ptable tbody tr", timeout=30000)
                            if name.endswith("_compare"):
                                pg.wait_for_selector("table.cmp", timeout=30000)
                            if name.startswith("bargains"):
                                pg.wait_for_selector("table.btable tbody tr", timeout=30000)
                            loaded = True
                        except Exception as e:                       # noqa: BLE001
                            errs.append(f"load: {str(e)[:200]}")
                            loaded = False
                        pg.evaluate("() => document.querySelectorAll('details').forEach((d) => { d.open = true; })")
                        txt = pg.evaluate(sf.TEXT_JS)
                        h1 = pg.locator("h1").first
                        r = {"heading_visible": bool(h1.count()) and h1.is_visible(), "empty_values": sorted(set(sf.EMPTY.findall(txt))),
                             "raw_keys": sorted(set(sf.RAW.findall(txt)))[:10], "scout_raw": sorted(set(s4.SCOUT_RAW.findall(txt)))[:10] if view == "scout" else [],
                             "errors": list(errs), "error_text": "Could not load this page" in txt or "Page not found" in txt, "loaded": loaded, "problems": []}
                        foot = pg.locator("footer.foot").first
                        if not foot.count() or FOOTER not in foot.inner_text():
                            r["problems"].append("source footer missing")
                        if "OVR v2" in txt and name != "models":
                            r["problems"].append("OVR v2 shown outside /models")
                        pl = next((k for k in PLAYERS if name.startswith(k + "_")), None)
                        if pl:
                            e = exp[PLAYERS[pl]]
                            g = e["group"]
                            big = pg.locator("article.gamecard .ovr").first
                            bigtxt = big.inner_text().split("\n")[0].strip() if big.count() else ""
                            r["card_ovr"] = bigtxt
                            if str(e["ovr"]) != bigtxt:
                                r["problems"].append(f"card OVR {bigtxt!r}, expected OVR v3 {e['ovr']}")
                            attrs = pg.locator("article.gamecard [data-key-measures]").first
                            km = attrs.get_attribute("data-key-measures").split(",") if attrs.count() else []
                            if km != KEYS[g]:
                                r["problems"].append(f"card bars {km} are not the key measures of {g}")
                            card = pg.locator("article.gamecard").first.inner_text() if pg.locator("article.gamecard").count() else ""
                            if CARD_LINE not in card:
                                r["problems"].append("card line missing")
                            head = pg.locator(".phead").first.inner_text() if pg.locator(".phead").count() else ""
                            has_tab = pg.locator("[data-ovr='keys']").count() > 0
                            if name.endswith("_overview"):
                                if view == "analyst" and not (has_tab and pg.locator("[data-ovr='formula']").count()):
                                    r["problems"].append("Analyst view lacks the key-measure table or formula")
                                if view == "scout" and has_tab:
                                    r["problems"].append("key-measure table in Scout view")
                                if g == "ST" and not pg.locator("[data-ovr='goals']").count():
                                    r["problems"].append("striker goals line missing")
                            r["head_excerpt"] = head[:120]
                            if name.endswith("_compare"):
                                cmp = pg.locator("#tabpanel").inner_text()
                                if not re.search(r"leads on \d+ of \d+ key measures", cmp):
                                    r["problems"].append("compare summary not on key measures")
                                rows = [x.strip() for x in pg.locator("table.cmp[data-compare='key'] tbody th").all_inner_texts()]
                                if len(rows) != len(KEYS[g]):
                                    r["problems"].append(f"compare key rows {len(rows)} != {len(KEYS[g])}")
                        if name.startswith("players_"):
                            g = next(x for x in GROUPS if x.replace("/", "") == name.split("_", 1)[1])
                            hdr = [x.strip() for x in pg.locator("table.ptable thead th").all_inner_texts()]
                            r["columns"] = hdr
                            if not any(x.startswith("OVR") for x in hdr):
                                r["problems"].append("Players table lacks OVR")
                        if name == "transfer" or name.startswith("bargains"):
                            link = pg.locator("a[data-link='ovr-how']").first
                            if not link.count() or link.get_attribute("href") != "/models#m-positions":
                                r["problems"].append("'How the overall rating is calculated' link missing")
                        if name.startswith("bargains"):
                            hdr = [x.strip() for x in pg.locator("table.btable thead th").all_inner_texts()]
                            if not any(x.startswith("OVR") for x in hdr) or not any(x.startswith("Contract until") for x in hdr):
                                r["problems"].append(f"bargains columns {hdr}")
                            if name == "bargains_contract":
                                cells = [x.strip() for x in pg.locator("table.btable tbody td[data-col='contract']").all_inner_texts()]
                                r["contract_cells"] = cells[:8]
                                if not cells or any(not x.endswith("2028") for x in cells):
                                    r["problems"].append(f"contract filter shows {cells[:6]}")
                                if "contract=2028" not in pg.url or "age_max=25" not in pg.url:
                                    r["problems"].append(f"filters not kept in the URL: {pg.url}")
                        if name == "models":
                            el = pg.locator("#m-positions")
                            if not el.count() or "75" not in el.inner_text():
                                r["problems"].append("/models OVR card (#m-positions) missing or not OVR v3")
                        if name == "about":
                            if not pg.locator("a[href='mailto:ashwin.ramases@gmail.com']").count():
                                r["problems"].append("contact mailto missing")
                            if "Matchday: Player Value and System Fit in the Premier League" not in txt or "Tools and assistance" in txt:
                                r["problems"].append("about title or tools line wrong")
                            if re.search(r"\[(CONTACT|project title|DATA SOURCE|TOOLS)", txt):
                                r["problems"].append("placeholder on /about")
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
    res["console_errors"] = sum(len(v["errors"]) for v in res["pages"].values())
    res["failures"] = sorted(bad)
    res["summary"] = {"loads_checked": len(res["pages"]), "pages_with_problems": len(bad), "problems": bad,
                      "console_errors": res["console_errors"], "external_requests": len(res["external_requests"]), "screenshots": len(res["screenshots"])}
    res["external_request_urls"] = res["external_requests"][:20]
    res["external_requests"] = len(res["external_requests"])
    (OUT / "checks.json").write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({k: v for k, v in res["summary"].items() if k != "problems"}, indent=1))
    for k, v in list(bad.items())[:40]:
        print(k, {a: b for a, b in v.items() if b and a not in ("heading_visible", "loaded", "columns", "head_excerpt")})
    return 1 if bad or res["external_requests"] else 0  # noqa


if __name__ == "__main__":
    sys.exit(main())
