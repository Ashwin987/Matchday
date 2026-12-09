"""v4.3 browser pass in headless Chromium (already installed; nothing is downloaded).

    python app/screens_v43.py [--port 8775]

Starts the app on 127.0.0.1 and opens, at 1440 px and 390 px in Scout and Analyst view: Saliba, Senesi, Gabriel, Raya, Haaland and Raúl
Jiménez (Overview and All measures), the Players table for centre-backs and for strikers sorted by OVR, and /models. Same per-load checks as
app/screens_v42.py (heading, no None / null / NaN, no raw keys, no console or page errors, every request to a host other than 127.0.0.1
blocked and counted), plus v4.3: the card's big number is the adopted OVR for the player's group; the Analyst view says which version his
group uses and why; goalkeepers show the shot-stopping line (both views) and goals prevented with its 90% range and 'noisy over one season';
strikers show the loose-tracking line in Analyst view only (if it applies); /models describes amendment 1 as post-hoc with both labels.
Screenshots to reports/app_screens/v4_3/; results to checks.json.
"""
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))
sys.path.insert(0, str(ROOT / "src"))
import ovr_v2_read  # noqa: E402
import screens_final as sf  # noqa: E402
import screens_v4 as s4  # noqa: E402
import screens_v42 as s42  # noqa: E402

OUT = ROOT / "reports" / "app_screens" / "v4_3"
PORT = int(sys.argv[sys.argv.index("--port") + 1]) if "--port" in sys.argv else 8775
BASE = f"http://127.0.0.1:{PORT}"
sf.BASE = BASE
PLAYERS = {"saliba": 361822, "senesi": 328330, "gabriel": 334087, "raya": 276366, "haaland": 315227, "rjimenez": 108186}
CK = json.loads((ROOT / "app" / "data" / "ovr_v43" / "checks.json").read_text(encoding="utf-8"))
DEC = {d["group"]: d for d in CK["decision"]}
ST_APPLIES = DEC["ST"]["par_corr_final"] < 0.5


def pages() -> dict:
    out = {}
    for n, pid in PLAYERS.items():
        for tab in ("overview", "details"):
            out[f"{n}_{tab}"] = f"/player/{pid}/{tab}?season=2025-26"
    out["players_cb_by_ovr"] = "/player?group=CB&season=2025-26&sort=ovr&dir=desc"
    out["players_st_by_ovr"] = "/player?group=ST&season=2025-26&sort=ovr&dir=desc"
    out["models"] = "/models"
    return out


def expected() -> dict:
    O = pd.read_parquet(ROOT / "app" / "data" / "ovr_v43" / "ovr_amend1.parquet")
    O = O[O.season == "2025-26"].sort_values("minutes").drop_duplicates("player_id", keep="last").set_index("player_id")
    return {pid: {"ovr": None if pd.isna(O.at[pid, "ovr_final"]) else int(O.at[pid, "ovr_final"]), "group": O.at[pid, "group"],
                  "onball": None if pd.isna(O.at[pid, "onball_ovr"]) else int(O.at[pid, "onball_ovr"])} for pid in PLAYERS.values()}


def main() -> int:
    from playwright.sync_api import sync_playwright
    OUT.mkdir(parents=True, exist_ok=True)
    exp = expected()
    srv = subprocess.Popen([sys.executable, str(ROOT / "app" / "server.py"), "--port", str(PORT)], cwd=ROOT)
    res = {"pages": {}, "external_requests": [], "screenshots": [], "expected": {str(k): v for k, v in exp.items()},
           "decision": {g: d["version"] for g, d in DEC.items()}, "st_note_applies": ST_APPLIES}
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
                        pl = next((k for k in PLAYERS if name.startswith(k + "_")), None)
                        if pl:
                            e = exp[PLAYERS[pl]]
                            g = e["group"]
                            big = pg.locator("article.gamecard .ovr").first
                            bigtxt = big.inner_text().split("\n")[0].strip() if big.count() else ""
                            r["card_ovr"] = bigtxt
                            if str(e["ovr"] if e["ovr"] is not None else "–") != bigtxt:
                                r["problems"].append(f"card OVR {bigtxt!r}, expected the adopted OVR {e['ovr']}")
                            head = pg.locator(".phead").first.inner_text() if pg.locator(".phead").count() else ""
                            if (ovr_v2_read.GK_NOTE in head) != (g == "GK"):
                                r["problems"].append("goalkeeper line shown wrongly" if g != "GK" else "goalkeeper line missing")
                            st_shown = ovr_v2_read.ST_NOTE in head
                            if st_shown != (g == "ST" and view == "analyst" and ST_APPLIES):
                                r["problems"].append(f"striker line shown={st_shown} (group {g}, {view})")
                            if view == "analyst":
                                want = DEC[g]["version"]
                                if f"{'OVR v2 amendment 1' if want == 'amendment 1' else 'OVR v2'}. " not in head or DEC[g]["reason"] not in head:
                                    r["problems"].append("version line (which version and why) missing in Analyst view")
                                if "OVR areas and weights" not in pg.content():
                                    r["problems"].append("area scores and weights missing in Analyst view")
                                if g == "GK" and "every keeper scores 50" not in head:
                                    r["problems"].append("shot-stopping row note missing")
                            elif "amendment 1" in head:
                                r["problems"].append("version line in Scout view")
                            if name.endswith("_overview"):
                                panel = pg.locator("#tabpanel").inner_text()
                                if s42.MONEY.search(panel) or s42.MONEY.search(head):
                                    r["problems"].append("money on the card or Overview")
                                if e["onball"] is not None and f"On-ball value rating: {e['onball']}" not in panel:
                                    r["problems"].append("On-ball value rating missing on the Overview")
                            if name.endswith("_details") and g == "GK":
                                panel = pg.locator("#tabpanel").inner_text()
                                if not ("Goals prevented per 90" in panel and "noisy over one season" in panel and "90%" in panel):
                                    r["problems"].append("goals prevented with its 90% range and 'noisy over one season' missing")
                        if name.startswith("players_"):
                            hdr = [x.strip() for x in pg.locator("table.ptable thead th").all_inner_texts()]
                            i = next((j for j, x in enumerate(hdr) if x.startswith("OVR")), None)
                            vals = []
                            if i is not None:
                                for row in pg.locator("table.ptable tbody tr").all()[:15]:
                                    vals.append(row.locator("th, td").all_inner_texts()[i].strip())
                            nums = [int(v) for v in vals if v.isdigit()]
                            r["ovr_column"] = vals[:5]
                            if i is None or not nums or nums != sorted(nums, reverse=True):
                                r["problems"].append(f"Players table not sorted by OVR: {vals[:6]}")
                        if name == "models":
                            for need in ("post-hoc", "amendment 1", "shot-stopping isn't included", "tracks overall value only loosely"):
                                if need not in txt:
                                    r["problems"].append(f"/models OVR card lacks {need!r}")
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
