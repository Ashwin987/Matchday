"""v6.8 browser pass: no horizontal scroll on player pages at 360 and 390 px, and the panel clarity lines.

    python app/screens_v68.py [--port 8787]                                   the local app (starts it) -> reports/app_screens/v6_8/
    python app/screens_v68.py --base https://... --out v6_8_static            an already-running copy (static export)
    python app/screens_v68.py --base https://... --out v6_8_live --live       live check: Saka with ?club=<Tottenham> and ?club=<Chelsea>
                                                                               at 1440 and 390 px, direct URL and reload; "Club page ->" once

Full pass: Saka, Rice, Haaland, Raya (goalkeeper) and Murphy, every player-page tab, at 360 and 390 px, Scout and Analyst: the page must not
scroll sideways (document width <= viewport). Then Saka -> Tottenham and Chelsea panels and Rice -> Sunderland at 390 and 1440 px: the
divergence line equals /api/v67 (shown only when the gap is 20+), and the Signing Score context is a tooltip in Scout and visible in Analyst.
Records console errors, requests to another host and any None / null / NaN on screen.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

APP = Path(__file__).resolve().parent
ROOT = APP.parent
ARG = lambda k, d=None: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else d  # noqa: E731
PORT = int(ARG("--port", 8787))
BASE = (ARG("--base") or f"http://127.0.0.1:{PORT}").rstrip("/")
OUT = ROOT / "reports" / "app_screens" / ARG("--out", "v6_8")
LIVE = "--live" in sys.argv
PLAYERS = {"saka": 367185, "rice": 332325, "haaland": 315227, "raya": 276366, "murphy": 141486}
TABS = ["overview", "contract", "highlights", "another", "compare", "details", "setpieces"]
PANELS = [("saka", 367185, "30"), ("saka", 367185, "15"), ("rice", 332325, "16")]
EMPTY = re.compile(r"\bNone\b|\bnull\b|\bundefined\b|\bNaN\b")
SETTLE = "() => { const m = document.querySelector('#main'); return m && !/Loading…/.test(m.innerText) && m.innerText.length > 150; }"
WIDTH_JS = "() => [document.documentElement.scrollWidth, innerWidth, document.body.scrollWidth]"


def wait_server():
    for _ in range(240):
        try:
            urllib.request.urlopen(BASE + ("/" if ARG("--base") else "/api/v3/meta"), timeout=5)
            return
        except Exception:                                                  # noqa: BLE001
            time.sleep(0.5)
    raise SystemExit("server did not start")


def main():
    from playwright.sync_api import sync_playwright
    OUT.mkdir(parents=True, exist_ok=True)
    srv = None
    if not ARG("--base"):
        srv = subprocess.Popen([sys.executable, str(APP / "server.py"), "--port", str(PORT)], cwd=ROOT)
    R = {"base": BASE, "pages": {}, "external_requests": [], "screenshots": 0, "live": LIVE}
    try:
        wait_server()
        host = BASE.split("/")[2]
        with sync_playwright() as p:
            br = p.chromium.launch()
            widths = (1440, 390) if LIVE else (360, 390, 1440)
            for width in widths:
                for view in ("scout", "analyst"):
                    c = br.new_context(viewport={"width": width, "height": 900 if width > 600 else 844})
                    c.add_init_script(f"try {{ localStorage.setItem('matchday.view', '{view}'); }} catch (e) {{}}")

                    def guard(route):
                        h_ = route.request.url.split("/")[2] if "://" in route.request.url else host
                        if h_ != host:
                            R["external_requests"].append(route.request.url)
                            return route.abort()
                        return route.continue_()
                    c.route("**/*", guard)
                    pg = c.new_page()
                    errs = []
                    pg.on("console", lambda m: errs.append(f"console: {m.text}") if m.type == "error" else None)
                    pg.on("pageerror", lambda e: errs.append(f"pageerror: {e}"))
                    tag = f"{width}|{view}"

                    def idle():
                        try:                                              # the Highlights tab can keep media requests open
                            pg.wait_for_load_state("networkidle", timeout=20000)
                        except Exception:                                  # noqa: BLE001
                            pass

                    def settle(sel=None):
                        idle()
                        pg.wait_for_function(SETTLE, timeout=120000)
                        if sel:
                            pg.wait_for_selector(sel, timeout=120000)
                        idle()
                        pg.wait_for_timeout(700)

                    def record(name, extra, shot=None):
                        t = pg.evaluate("() => (document.getElementById('main') || document.body).innerText")
                        R["pages"][f"{name}|{tag}"] = {"url": pg.url.replace(BASE, ""), "errors": list(errs), "empty_values": sorted(set(EMPTY.findall(t))),
                                                      "error_text": "Could not load this page" in t or "Page not found" in t, **extra}
                        if shot and not LIVE:
                            try:
                                pg.locator(shot).first.screenshot(path=str(OUT / f"{name}_{width}_{view}.png"))
                                R["screenshots"] += 1
                            except Exception:                              # noqa: BLE001
                                pass
                        errs.clear()

                    def no_hscroll():
                        sw, iw, bw = pg.evaluate(WIDTH_JS)
                        return {"no_horizontal_scroll": sw <= iw and bw <= iw, "doc_width": sw, "viewport": iw}

                    def panel(pid, tid):
                        D = pg.evaluate(f"async () => (await import('/web/js/api.js')).get('/v67/player/{pid}')")
                        X = D["panels"][tid]
                        box = f"tr.cvpanel[data-panel='{tid}']"
                        dv = pg.locator(f"{box} [data-v68=divergence]")
                        want = (X["suit"].get("divergence") or {}).get("text")
                        out = {"divergence_ok": (dv.count() == 1 and dv.inner_text().strip() == want) if want else dv.count() == 0}
                        if want:
                            g = X["suit"]["divergence"]
                            out["divergence_gap_20"] = g["gap"] >= 20 and abs(g["tactic_fit"] - g["role_fit"]) == g["gap"]
                        if X.get("score"):
                            ctx = X["score"]["context"]
                            if view == "analyst":
                                out["score_context_visible"] = pg.locator(f"{box} p[data-score-context=visible]").inner_text().strip() == ctx
                            else:
                                b = pg.locator(f"{box} [data-score-context=tooltip] button.info")
                                out["score_context_tooltip"] = b.count() == 1 and b.get_attribute("aria-label").endswith(ctx) and \
                                    pg.locator(f"{box} p[data-score-context=visible]").count() == 0
                        else:
                            out["shortlist_line"] = pg.locator(f"{box} [data-v67=not-shortlisted]").inner_text().strip() == X["not_shortlisted"]["text"]
                        out["expanded"] = pg.locator(f"button[data-club-btn='{tid}']").get_attribute("aria-expanded") == "true"
                        return out

                    if not LIVE and width != 1440:
                        for name, pid in PLAYERS.items():
                            for tab in TABS:
                                pg.goto(f"{BASE}/player/{pid}/{tab}?season=2025-26")
                                settle()
                                record(f"{name}_{tab}", no_hscroll(), ".phead" if tab == "overview" and name == "saka" else None)
                    for name, pid, tid in PANELS:
                        if LIVE and name != "saka":
                            continue
                        url = f"{BASE}/player/{pid}/another?season=2025-26&club={tid}"
                        pg.goto(url)
                        settle(f"tr.cvpanel[data-panel='{tid}'] [data-v67=summary]")
                        record(f"{name}_{tid}_direct", {**panel(pid, tid), **no_hscroll()}, f"tr.cvpanel[data-panel='{tid}'] [data-v67=suit]")
                        pg.reload()
                        settle(f"tr.cvpanel[data-panel='{tid}'] [data-v67=summary]")
                        record(f"{name}_{tid}_reload", {**panel(pid, tid), **no_hscroll(), "url_kept": f"club={tid}" in pg.url})
                    if LIVE and width == 1440 and view == "scout":
                        # "Club page ->" once on the live site
                        a = pg.locator("tr.cvrow[data-club='15'] a[data-club-link=row]")
                        href = a.get_attribute("href")
                        a.click()
                        pg.wait_for_function("() => location.pathname === '/club/15'", timeout=60000)
                        settle("h1")
                        record("club_page_link", {"club_link_href": href == "/club/15", "club_page_opens": pg.url.split("?")[0].endswith("/club/15"),
                                                  "club_page_title": "Chelsea" in pg.locator("h1").first.inner_text()})
                    c.close()
            br.close()
    finally:
        if srv:
            srv.terminate()
    P = R["pages"]
    probs = [f"{k}: {v.get('errors') or v.get('empty_values') or 'error text'}" for k, v in P.items() if v.get("errors") or v.get("empty_values") or v.get("error_text")]
    for k, v in P.items():
        for f, val in v.items():
            if isinstance(val, bool) and f != "error_text" and not val:
                probs.append(f"{k}: {f}")
    R["summary"] = {"loads": len(P), "problems": probs, "external_requests": len(R["external_requests"]),
                    "console_errors": sum(len(v.get("errors", [])) for v in P.values()), "screenshots": R["screenshots"],
                    "checks_true": sum(1 for v in P.values() for f, val in v.items() if isinstance(val, bool) and f != "error_text" and val),
                    "checks_total": sum(1 for v in P.values() for f, val in v.items() if isinstance(val, bool) and f != "error_text")}
    (OUT / "checks.json").write_text(json.dumps(R, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(R["summary"], indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
