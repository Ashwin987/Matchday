"""v6.6 browser pass: amended summary lines and the outside-wide note in the Shots sections.

    python app/screens_v66.py [--port 8787]                                   the local app (starts it) -> reports/app_screens/v6_6/
    python app/screens_v66.py --base https://... --out v6_6_live              an already-running copy (static export or live site)

At 1440 and 390 px, Scout and Analyst: Arsenal, Man City and West Ham (2025-26), on the team page and the club page, each opened by
direct URL (with #shots) and then reloaded. Checks on each load: the summary lines equal app/data/v66/summary_lines.json (amended rules)
and none of the removed v6.5 lines is shown; the rules line is shown; the zone table equals the saved table and the outside-wide note sits
under it, on Shots for and on Shots against. Also Haaland's player panel shows the note. Records console errors and any request to
another host.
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
OUT = ROOT / "reports" / "app_screens" / ARG("--out", "v6_6")
SEASON = "2025-26"
TEAMS = {"arsenal": 13, "man_city": 167, "west_ham": 29}
HAALAND = 315227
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
    TT = json.loads((APP / "data" / "v65" / "teams.json").read_text(encoding="utf-8"))["teams"]
    SL = json.loads((APP / "data" / "v66" / "summary_lines.json").read_text(encoding="utf-8"))["teams"]
    NOTE = json.loads((ROOT / "config" / "shot_zones_amendment_1.json").read_text(encoding="utf-8"))["amendment"]["outside_wide_check"]["note_under_zone_table"]
    srv = None
    if not ARG("--base"):
        srv = subprocess.Popen([sys.executable, str(APP / "server.py"), "--port", str(PORT)], cwd=ROOT)
    R = {"base": BASE, "pages": {}, "external_requests": [], "screenshots": 0}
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
                        pg.wait_for_function(SETTLE, timeout=90000)
                        pg.wait_for_selector(sel, timeout=90000)
                        pg.wait_for_load_state("networkidle")
                        pg.wait_for_timeout(300)

                    def zone_rows(root):
                        rows = pg.locator(f"{root} [data-shot-table=zones] tbody tr[data-zone]")
                        return {rows.nth(i).get_attribute("data-zone"): (rows.nth(i).locator("[data-k=shots]").inner_text(), rows.nth(i).locator("[data-k=goals]").inner_text())
                                for i in range(rows.count())}

                    def check_team(root, key):
                        X, Y = TT[key], SL[key]
                        want = [ln["text"] for ln in Y["summary"]]
                        removed = [ln["text"] for ln in X["summary"] if ln["text"] not in want]
                        out = {}
                        for side in ("for", "against"):
                            if side == "against":
                                pg.locator(f"{root} button[data-side=against]").click()
                                pg.wait_for_timeout(400)
                            box = f"{root} [data-shot-summary={side}]"
                            lines = pg.locator(f"{box} li").all_inner_texts()
                            out[f"summary_{side}_ok"] = (lines == want) if want else (lines == [] and pg.locator(f"{box} [data-rule=none]").inner_text() == Y["summary_none"])
                            btxt = pg.locator(box).inner_text()
                            out[f"no_removed_line_{side}"] = not any(t in btxt for t in removed)
                            out[f"rules_line_{side}"] = pg.locator(f"{box} [data-summary-rules]").count() == 1 and "amendment 1" in pg.locator(f"{box} [data-summary-rules]").inner_text()
                            out[f"table_{side}_ok"] = zone_rows(f"{root} .shotpanel") == {z: (str(int(r["shots"])), str(int(r["goals"]))) for z, r in X[side]["zones"].items()}
                            note = pg.locator(f"{root} .shotpanel [data-zone-note]")
                            out[f"note_{side}"] = note.count() == 1 and note.inner_text().strip() == NOTE and note.is_visible()
                            # the note sits directly under the zone table
                            out[f"note_under_table_{side}"] = pg.evaluate(
                                "(r) => { const n = document.querySelector(r + ' .shotpanel [data-zone-note]'); const t = n && n.previousElementSibling; "
                                "return !!(t && t.querySelector('[data-shot-table=zones]')); }", root)
                        out["lines_shown"] = want or [Y["summary_none"]]
                        out["removed_v65_lines"] = removed
                        pg.locator(f"{root} button[data-side=for]").click()
                        pg.wait_for_timeout(300)
                        return out

                    def record(name, extra, sel=None):
                        t = pg.evaluate("() => (document.getElementById('main') || document.body).innerText")
                        R["pages"][f"{name}|{tag}"] = {"url": pg.url.replace(BASE, ""), "errors": list(errs), "empty_values": sorted(set(EMPTY.findall(t))),
                                                      "error_text": "Could not load this page" in t or "Page not found" in t, **extra}
                        if sel and width == 1440:
                            try:
                                pg.locator(sel).first.screenshot(path=str(OUT / f"{name}_{width}_{view}.png"))
                                R["screenshots"] += 1
                            except Exception:                              # noqa: BLE001
                                pass
                        errs.clear()

                    for where, url in (("team", "/styles/team/{tid}?season=" + SEASON + "#shots"), ("club", "/club/{tid}?season=" + SEASON + "#shots")):
                        for name, tid in TEAMS.items():
                            root = f"[data-v65=team-{where}]"
                            pg.goto(BASE + url.format(tid=tid))
                            settle(f"{root} [data-shot-table=zones]")
                            res = check_team(root, f"{SEASON}|{tid}")
                            record(f"{where}_{name}_direct", res, f"{root} [data-shot-summary=for]")
                            pg.reload()
                            settle(f"{root} [data-shot-table=zones]")
                            res = check_team(root, f"{SEASON}|{tid}")
                            res["url_kept"] = pg.url.endswith(url.format(tid=tid).split("#")[0] + "#shots") or pg.url.endswith(url.format(tid=tid))
                            record(f"{where}_{name}_reload", res)
                    pg.goto(f"{BASE}/player/{HAALAND}/overview?season={SEASON}")
                    settle("[data-v65=player] [data-shot-table=zones]")
                    note = pg.locator("[data-v65=player] [data-zone-note]")
                    record("player_haaland", {"note_player": note.count() == 1 and note.inner_text().strip() == NOTE})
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
