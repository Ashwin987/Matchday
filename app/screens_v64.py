"""v6.4 browser pass (Part 6.2): budget-aware club lists, the Full shortlist and the "Why he's recommended" section.

    python app/screens_v64.py [--port 8785]            the local app (starts it) -> reports/app_screens/v6_4/
    python app/screens_v64.py --base http://127.0.0.1:8791 --out v6_4_static     an already-running copy (static export or live site)

At 1440 and 390 px, Scout and Analyst: Brentford and Man City club pages (each dashboard list -> click a player -> the section -> back), both
clubs' Full shortlist (7 sections, top 3 cards, full list, filters, sorting, Show all, reload keeps the URL state, click -> section -> back to
shortlist), a normal player page (no section) and the /models club value card. Hover on the Signing Score bars opens the v6.3 tooltip.
Records console errors and any request to another host; screenshots and checks.json to reports/app_screens/<out>/.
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
PORT = int(ARG("--port", 8785))
BASE = ARG("--base") or f"http://127.0.0.1:{PORT}"
OUT = ROOT / "reports" / "app_screens" / ARG("--out", "v6_4")
QUICK = "--quick" in sys.argv
CLUBS = {"brentford": 189, "mancity": 167}
NORMAL = 332325                      # Declan Rice: a normal player page (no ?for=)
EMPTY = re.compile(r"\bNone\b|\bnull\b|\bundefined\b|\bNaN\b")
RAW = re.compile(r"\b(?:club_points|fee_gbp|weekly_wage_gbp|total_cost_gbp|style_fit|value_for_money|no_2026_27_minutes|player_id|team_id)\b|lo90|hi90")
SETTLE = "() => { const m = document.querySelector('#main'); return m && !/Loading…/.test(m.innerText) && m.innerText.length > 150; }"


def wait_server():
    for _ in range(240):
        try:
            urllib.request.urlopen(BASE + ("/" if ARG("--base") else "/api/v3/meta"), timeout=5)   # a static or live site has no /api/v3/meta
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
    R = {"base": BASE, "pages": {}, "flows": {}, "external_requests": [], "screenshots": 0}
    try:
        wait_server()
        host = BASE.split("/")[2]
        with sync_playwright() as p:
            br = p.chromium.launch()
            for width in ((1440,) if QUICK else (1440, 390)):
                for view in ("scout", "analyst"):
                    c = br.new_context(viewport={"width": width, "height": 900 if width > 600 else 844})
                    c.add_init_script(f"try {{ localStorage.setItem('matchday.view', '{view}'); sessionStorage.setItem('matchday.models.view', '{view}'); }} catch (e) {{}}")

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

                    def settle():
                        pg.wait_for_load_state("networkidle")
                        pg.wait_for_function(SETTLE, timeout=60000)
                        pg.wait_for_load_state("networkidle")
                        pg.wait_for_timeout(250)

                    def text():
                        return pg.evaluate("() => (document.getElementById('main') || document.body).innerText")

                    def record(name, extra=None, shot=True):
                        t = text()
                        r = {"url": pg.url.replace(BASE, ""), "errors": list(errs), "empty_values": sorted(set(EMPTY.findall(t))),
                             "raw_keys": sorted(set(RAW.findall(t)))[:10], "error_text": "Could not load this page" in t or "Page not found" in t,
                             "why": pg.locator("#why-recommended").count(), **(extra or {})}
                        R["pages"][f"{name}|{tag}"] = r
                        if shot:
                            pg.screenshot(path=str(OUT / f"{name.replace('|', '_')}_{width}_{view}.png"), full_page=width > 600 and "shortlist" not in name)
                            R["screenshots"] += 1
                        errs.clear()
                        return r

                    def hover_tip(sel):
                        m = pg.locator(sel).first
                        if not m.count():
                            return {"tip": None}
                        tip = pg.locator("#ci-tip")
                        vis = False
                        for _ in range(3):                                 # the v6.3 tooltip closes on scroll: let scrolling (and scroll restoration) finish
                            m.scroll_into_view_if_needed()
                            pg.wait_for_timeout(800)
                            pg.mouse.move(2, 2)
                            m.hover()
                            try:
                                tip.wait_for(state="visible", timeout=1500)
                            except Exception:                              # noqa: BLE001 - recorded as a problem below
                                pass
                            vis = tip.count() and tip.is_visible()
                            if vis:
                                break
                        return {"tip": tip.inner_text() if vis else None}

                    for cname, tid in CLUBS.items():
                        # club page: each dashboard list -> click a player -> section -> back
                        errs.clear()
                        pg.goto(f"{BASE}/club/{tid}")
                        settle()
                        t = text()
                        r = record(f"club_{cname}", {"sentence": "could realistically afford" in t, "button": pg.locator("[data-shortlist]").count(),
                                                    "headings": all(x in t for x in ("Where to strengthen", "Three weakest positions", "Bargains (value for money)",
                                                                                     "Hidden gems (by performance)", "Most points added to"))})
                        chips = pg.locator(".grid3 a.chip")
                        hrefs = [chips.nth(i).get_attribute("href") for i in range(chips.count())]
                        kinds = {}
                        cards = pg.locator(".grid3 > section.panel")
                        for k in range(min(cards.count(), 1 if QUICK else 3)):
                            sec = cards.nth(k)
                            for li, kick in enumerate(("Bargains", "Hidden gems", "Most points")):
                                a = sec.locator(f"xpath=.//div[contains(@class,'kicker')][starts-with(normalize-space(.), '{kick}')]/following-sibling::a[contains(@class,'chip')][1]")
                                if not a.count():
                                    kinds[f"{k}:{kick}"] = "empty"
                                    continue
                                href = a.get_attribute("href")
                                if QUICK and li:
                                    kinds[f"{k}:{kick}"] = href
                                    continue
                                a.click()
                                settle()
                                pg.wait_for_selector("#why-recommended", timeout=30000)
                                ok = pg.locator("#why-recommended [data-why-summary]").count() == 1 and "for=" in pg.url
                                first = (k == 0 and li == 0)
                                rr = record(f"why_from_club_{cname}_{k}_{li}", {"href": href, "section_ok": ok}, shot=first)
                                if first:
                                    pg.reload()
                                    settle()
                                    record(f"why_from_club_{cname}_reload", {"section_ok": pg.locator("#why-recommended [data-why-summary]").count() == 1}, shot=False)
                                    rr["tip_why"] = hover_tip('[data-chart="why-score"] .ci-mark')
                                back = pg.locator('#why-recommended a[data-back]').first
                                kinds[f"{k}:{kick}"] = {"href": href, "ok": ok, "back": back.get_attribute("href")}
                                back.click()
                                settle()
                                kinds[f"{k}:{kick}"]["back_ok"] = pg.url.replace(BASE, "").split("?")[0] == f"/club/{tid}"
                        R["flows"][f"club_{cname}|{tag}"] = {"chips": len(hrefs), "all_for": all(h and f"for={tid}" in h for h in hrefs), "clicks": kinds}
                        # shortlist: direct load, 7 sections, cards, filters, sorting, show all, reload, click -> section -> back
                        pg.goto(f"{BASE}/club/{tid}/shortlist")
                        settle()
                        secs = pg.locator("section.slsec")
                        weak = [secs.nth(i).get_attribute("data-group") for i in range(secs.count()) if secs.nth(i).locator("[data-weakest]").count()]
                        tipr = hover_tip("[data-chart^='shortlist-card'] .ci-mark")
                        r = record(f"shortlist_{cname}", {"sections": secs.count(), "groups": [secs.nth(i).get_attribute("data-group") for i in range(secs.count())],
                                                          "weakest": weak, "cards": pg.locator("article.scard").count(), **tipr})
                        pg.reload()
                        settle()
                        record(f"shortlist_{cname}_reload", {"sections": pg.locator("section.slsec").count()}, shot=False)
                        flow = {}
                        pg.select_option("[data-filter=aff]", "within")
                        pg.wait_for_timeout(200)
                        pg.locator("[data-filter=starter]").check()
                        pg.wait_for_timeout(200)
                        pg.fill("[data-filter=age_max]", "29")
                        pg.locator("[data-filter=age_max]").dispatch_event("change")
                        pg.wait_for_timeout(200)
                        pg.locator("button[data-sort=score]").first.click()
                        pg.wait_for_timeout(200)
                        pg.locator("button[data-sort=score]").first.click()
                        pg.wait_for_timeout(200)
                        url = pg.url.replace(BASE, "")
                        rows = pg.locator("table.sltable").first.locator("tbody tr")
                        ages_ok = all(int(rows.nth(i).locator("td").nth(3).inner_text()) <= 29 for i in range(rows.count()))
                        aff_ok = all(rows.nth(i).locator("td").nth(15).inner_text().strip() == "within budget" for i in range(rows.count()))
                        role_ok = all(rows.nth(i).locator("td").nth(10).inner_text().strip() == "starter" for i in range(rows.count()))
                        sc = [float(rows.nth(i).locator("td").nth(4).inner_text()) for i in range(rows.count())]
                        flow.update({"url_after_filters": url, "filters_in_url": all(x in url for x in ("aff=within", "starter=1", "age_max=29", "sort=score", "dir=desc")),
                                     "ages_ok": ages_ok, "aff_ok": aff_ok, "role_ok": role_ok, "sorted_desc": sc == sorted(sc, reverse=True), "rows": rows.count()})
                        pg.reload()
                        settle()
                        flow["reload_keeps"] = (pg.locator("[data-filter=aff]").input_value() == "within" and pg.locator("[data-filter=starter]").is_checked()
                                                and "age_max=29" in pg.url)
                        # show all: clear filters, find a section with > 50 rows (or record none)
                        pg.goto(f"{BASE}/club/{tid}/shortlist")
                        settle()
                        btn = pg.locator("button[data-show-all]")
                        flow["show_all_buttons"] = btn.count()
                        if btn.count():
                            btn.first.click()
                            pg.wait_for_timeout(200)
                            flow["show_all_in_url"] = "all=1" in pg.url
                            pg.reload()
                            settle()
                            flow["show_all_after_reload"] = pg.locator("button[data-show-all]").count() == 0
                        # click a top card and a table row -> section -> back to shortlist
                        for kind, sel in (("card", "article.scard a[href*='for=']"), ("row", "table.sltable tbody tr a")):
                            a = pg.locator(sel).first
                            a.scroll_into_view_if_needed()
                            href = a.get_attribute("href")
                            a.click()
                            settle()
                            pg.wait_for_selector("#why-recommended", timeout=30000)
                            ok = pg.locator("#why-recommended [data-why-summary]").count() == 1
                            bk = pg.locator('#why-recommended a[data-back="shortlist"]')
                            rr = record(f"why_from_shortlist_{cname}_{kind}", {"href": href, "section_ok": ok, "back_to_shortlist": bk.count() == 1}, shot=kind == "card")
                            bk.first.click()
                            settle()
                            flow[f"{kind}_back_ok"] = pg.url.replace(BASE, "").startswith(f"/club/{tid}/shortlist")
                            flow[f"{kind}_ok"] = ok
                        R["flows"][f"shortlist_{cname}|{tag}"] = flow
                    # a normal player page: no section; the /models club value card
                    pg.goto(f"{BASE}/player/{NORMAL}")
                    settle()
                    record("player_normal", {})
                    if not QUICK:
                        pg.goto(f"{BASE}/models#m-club_value")
                        settle()
                        pg.wait_for_timeout(400)
                        t = text()
                        record("models", {"budget_block": pg.locator("[data-v64=budget]").count(),
                                          "glossary": all(x in t for x in ("Spending band", "Within budget", "Stretch", "Signing Score"))}, shot=False)
                    c.close()
            br.close()
    finally:
        if srv:
            srv.terminate()
    P = R["pages"]
    probs = [f"{k}: {v}" for k, v in P.items() if v["errors"] or v["empty_values"] or v["raw_keys"] or v["error_text"]]
    probs += [f"{k}: section {v['why']}" for k, v in P.items() if k.startswith("player_normal") and v["why"]]
    probs += [f"{k}: {v}" for k, v in P.items() if k.startswith("why_") and not v.get("section_ok", True)]
    for k, f in R["flows"].items():
        if k.startswith("shortlist"):
            bad = [x for x in ("filters_in_url", "ages_ok", "aff_ok", "role_ok", "sorted_desc", "reload_keeps", "card_ok", "row_ok", "card_back_ok", "row_back_ok") if not f.get(x)]
            if f.get("show_all_buttons") and not (f.get("show_all_in_url") and f.get("show_all_after_reload")):
                bad.append("show_all")
            if bad:
                probs.append(f"{k}: {bad}")
        else:
            bad = [kk for kk, v in f["clicks"].items() if isinstance(v, dict) and not (v["ok"] and v["back_ok"])]
            if bad or not f["all_for"]:
                probs.append(f"{k}: {bad} all_for={f['all_for']}")
    tips = [v.get("tip") for v in P.values() if "tip" in v] + [v.get("tip_why", {}).get("tip") for v in P.values() if "tip_why" in v]
    probs += [f"tooltip missing or raw: {t}" for t in tips if not t or EMPTY.search(t)]
    R["summary"] = {"loads": len(P), "problems": probs, "external_requests": len(R["external_requests"]),
                    "console_errors": sum(len(v["errors"]) for v in P.values()), "tooltips_checked": len(tips)}
    (OUT / "checks.json").write_text(json.dumps(R, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(R["summary"], indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
