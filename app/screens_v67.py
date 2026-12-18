"""v6.7 browser pass: the "At another club" tab's expandable club rows.

    python app/screens_v67.py [--port 8787]                                   the local app (starts it) -> reports/app_screens/v6_7/
    python app/screens_v67.py --base https://... --out v6_7_static            an already-running copy (static export or live site)
    python app/screens_v67.py --base https://... --out v6_7_live --live       live check: Saka with Tottenham and Chelsea, Rice with
                                                                               Sunderland and Man City, by direct URL and reload

Full pass, at 1440 and 390 px, Scout and Analyst: Saka, Rice, Haaland, Raya (goalkeeper) and Murphy. For each player three rows are opened
by clicking (the page must not navigate; one row open at a time; the URL gains ?club=), each panel is checked against /api/v67 (title,
summary, Signing Score or "Not on shortlist" line, club role fit verdict) and the club value file (points); then the page is reloaded with
?club= and the same panel must be open and scrolled into view; the row's button is toggled with Enter and Space; "Club page ->" points at
the club; a tooltip opens on a bar inside the panel. Records console errors, requests to another host and any None / null / NaN on screen.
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
OUT = ROOT / "reports" / "app_screens" / ARG("--out", "v6_7")
LIVE = "--live" in sys.argv
SEASON = "2025-26"
PLAYERS = {"saka": (367185, ["30", "15", "13"]), "rice": (332325, ["16", "167", "13"]), "haaland": (315227, ["189", "167", "30"]),
           "raya": (276366, [None, None, "13"]), "murphy": (141486, [None, None, "23"])}
LIVE_CASES = {"saka": (367185, ["30", "15"]), "rice": (332325, ["16", "167"])}
EMPTY = re.compile(r"\bNone\b|\bnull\b|\bundefined\b|\bNaN\b")
SETTLE = "() => { const m = document.querySelector('#main'); return m && !/Loading…/.test(m.innerText) && m.innerText.length > 150; }"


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
            for width in (1440, 390):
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

                    def settle(sel):
                        pg.wait_for_load_state("networkidle")
                        pg.wait_for_function(SETTLE, timeout=120000)
                        pg.wait_for_selector(sel, timeout=120000)
                        pg.wait_for_load_state("networkidle")
                        pg.wait_for_timeout(400)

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

                    def panel_checks(pid, tid, D, CV):
                        X = D["panels"][tid]
                        box = f"tr.cvpanel[data-panel='{tid}']"
                        out = {"open": pg.locator(box).is_visible(),
                               "expanded": pg.locator(f"button[data-club-btn='{tid}']").get_attribute("aria-expanded") == "true",
                               "one_open": pg.locator("tr.cvpanel:not([hidden])").count() == 1,
                               "title": pg.locator(f"{box} .v67title").inner_text().strip() == X["title"],
                               "summary": pg.locator(f"{box} [data-v67=summary]").inner_text().strip() == X["summary"]}
                        if X.get("score"):
                            out["score_line"] = X["score"]["text"] in pg.locator(f"{box} [data-v67=score]").inner_text()
                        else:
                            out["not_shortlisted"] = pg.locator(f"{box} [data-v67=not-shortlisted]").inner_text().strip() == X["not_shortlisted"]["text"]
                        row = next(r for r in CV["rows"] if str(r["team_id"]) == tid)
                        if row["points"] is not None:
                            want = f"{'+' if row['points'] >= 0.05 else '−' if row['points'] <= -0.05 else ''}{abs(row['points']):.1f}"
                            out["points_match_club_value"] = (pg.locator(f"{box} [data-v67=headline]").inner_text().split("\n")[1].strip() == want
                                                              and abs(X["adds"]["points"] - row["points"]) < 1e-9)
                        S = X["suit"]
                        if S.get("available"):
                            out["fit_verdict"] = f"{S['verdict']} · fit {S['fit']}" in pg.locator(f"{box} [data-v67=suit]").inner_text()
                            out["suits_line"] = S["suits"] in pg.locator(f"{box} [data-v67=suit]").inner_text()
                        elif S.get("gk"):
                            out["gk_message"] = S["text"] in pg.locator(f"{box} [data-v67=suit]").inner_text()
                        out["club_link"] = pg.locator(f"{box} a[data-club-link=panel]").get_attribute("href") == f"/club/{tid}"
                        out["full_link"] = pg.locator(f"{box} a[data-full]").get_attribute("href") == f"/player/{pid}?for={tid}"
                        out["label"] = pg.locator(f"{box} [data-v67-label]").count() == 1
                        return out

                    def tooltip(tid):
                        m = pg.locator(f"tr.cvpanel[data-panel='{tid}'] [data-ci]").first
                        if not m.count():
                            return None
                        m.scroll_into_view_if_needed()
                        pg.mouse.move(1, 1)                                  # leave first: a pointer already over the mark fires no pointerover
                        pg.wait_for_timeout(100)
                        m.hover()
                        pg.wait_for_timeout(250)
                        t = pg.evaluate("() => { const t = document.getElementById('ci-tip'); return t && !t.hidden ? t.innerText : null; }")
                        pg.mouse.move(2, 2)
                        return bool(t) and not EMPTY.search(t)

                    cases = LIVE_CASES if LIVE else PLAYERS
                    for name, (pid, clubs0) in cases.items():
                        pg.goto(f"{BASE}/player/{pid}/another?season={SEASON}")
                        settle("[data-v67=table] button[data-club-btn]")
                        D = pg.evaluate(f"async () => (await import('/web/js/api.js')).get('/v67/player/{pid}')")   # the data the page reads
                        CV = pg.evaluate(f"async () => (await import('/web/js/api.js')).get('/v33/club-values/{pid}')")
                        enabled = [b.get_attribute("data-club-btn") for b in pg.locator("button[data-club-btn]:not([disabled])").all()]
                        clubs = []
                        for t in clubs0:
                            if t is None:
                                t = next(x for x in enabled if x not in clubs and x not in clubs0)
                            clubs.append(t)
                        path0 = pg.url.split("?")[0]
                        for i, tid in enumerate(clubs):
                            if LIVE:
                                pg.goto(f"{BASE}/player/{pid}/another?season={SEASON}&club={tid}")
                                settle(f"tr.cvpanel[data-panel='{tid}'] [data-v67=summary]")
                                res = panel_checks(pid, tid, D, CV)
                                res["url_has_club"] = f"club={tid}" in pg.url
                                record(f"{name}_{tid}_direct", res)
                            else:
                                pg.locator(f"tr.cvrow[data-club='{tid}'] td").nth(1).click()          # a click on the row, not on the badge
                                pg.wait_for_selector(f"tr.cvpanel[data-panel='{tid}'] [data-v67=summary]", timeout=60000)
                                pg.wait_for_timeout(300)
                                res = panel_checks(pid, tid, D, CV)
                                res["no_navigation"] = pg.url.split("?")[0] == path0
                                res["url_has_club"] = pg.url.endswith(f"club={tid}") or f"club={tid}&" in pg.url
                                tt = tooltip(tid)
                                if tt is not None:
                                    res["tooltip"] = tt
                                record(f"{name}_{tid}_click", res, f"tr.cvpanel[data-panel='{tid}']" if i == 0 else None)
                            pg.reload()
                            settle(f"tr.cvpanel[data-panel='{tid}'] [data-v67=summary]")
                            res = panel_checks(pid, tid, D, CV)
                            res["url_kept"] = f"club={tid}" in pg.url
                            res["row_in_view"] = pg.evaluate(f"() => {{ const r = document.querySelector(\"tr.cvrow[data-club='{tid}']\").getBoundingClientRect(); "
                                                             "return r.top >= 0 && r.top < innerHeight; }")
                            record(f"{name}_{tid}_reload", res)
                        if not LIVE:
                            # keyboard: Enter closes the open row, Space opens it again; the URL follows
                            tid = clubs[-1]
                            b = pg.locator(f"button[data-club-btn='{tid}']")
                            b.focus()
                            pg.keyboard.press("Enter")
                            pg.wait_for_timeout(200)
                            closed = b.get_attribute("aria-expanded") == "false" and pg.locator("tr.cvpanel:not([hidden])").count() == 0 and "club=" not in pg.url
                            pg.keyboard.press("Space")
                            pg.wait_for_timeout(300)
                            reopened = b.get_attribute("aria-expanded") == "true" and f"club={tid}" in pg.url
                            # "Club page ->" in the row goes to the club page
                            href = pg.locator(f"tr.cvrow[data-club='{tid}'] a[data-club-link=row]").get_attribute("href")
                            pg.locator(f"tr.cvrow[data-club='{tid}'] a[data-club-link=row]").click()
                            pg.wait_for_function(f"() => location.pathname === '/club/{tid}'", timeout=60000)
                            settle("h1")
                            record(f"{name}_keyboard", {"enter_closes": closed, "space_opens": reopened, "club_link_href": href == f"/club/{tid}",
                                                        "club_page_opens": pg.url.split("?")[0].endswith(f"/club/{tid}")})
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
