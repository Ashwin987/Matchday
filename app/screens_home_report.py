"""Headless checks for the homepage (/), the Hub (/hub) and the technical report (/report). Playwright Chromium (already installed).

    python app/screens_home_report.py [--port 8767]

Opens / and /hub in Scout and Analyst view and /report in the paper and dark themes, at 1440 and 390 px; records console errors, failed
requests and any non-local request (blocked); checks keyboard use of the homepage story tabs and search; renders the report's print
preview (print media) and counts its pages (Chromium PDF, written to a temporary folder). Screenshots: reports/app_screens/v3/home_*.png,
report_*.png. Results: reports/app_screens/v3/checks_home_report.json.
"""
import json
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "app_screens" / "v3"
PORT = int(sys.argv[sys.argv.index("--port") + 1]) if "--port" in sys.argv else 8767
BASE = f"http://127.0.0.1:{PORT}"


def main():
    from playwright.sync_api import sync_playwright
    OUT.mkdir(parents=True, exist_ok=True)
    srv = subprocess.Popen([sys.executable, str(ROOT / "app" / "server.py"), "--port", str(PORT)], cwd=ROOT)
    res = {"pages": {}, "external_requests": [], "keyboard": {}, "print": {}, "screenshots": []}
    try:
        for _ in range(240):
            try:
                urllib.request.urlopen(BASE + "/api/v3/meta", timeout=2)
                break
            except Exception:
                time.sleep(0.5)
        with sync_playwright() as p:
            b = p.chromium.launch(headless=True, args=["--no-proxy-server"])

            def ctx(width, view=None, theme=None, reduced=False):
                c = b.new_context(viewport={"width": width, "height": 900}, reduced_motion="reduce" if reduced else "no-preference")
                if view:
                    c.add_init_script(f"try {{ localStorage.setItem('matchday.view', '{view}'); }} catch (e) {{}}")
                if theme:
                    c.add_init_script(f"try {{ localStorage.setItem('report.theme', '{theme}'); }} catch (e) {{}}")

                def guard(route):
                    u = route.request.url
                    if u.startswith(BASE) or u.startswith("data:"):
                        return route.continue_()
                    res["external_requests"].append(u)
                    return route.abort()
                c.route("**/*", guard)
                return c

            def visit(c, key, url, shot, full=True, wait=None):
                pg = c.new_page()
                errs, fails = [], []
                pg.on("console", lambda m: errs.append(m.text) if m.type == "error" else None)
                pg.on("pageerror", lambda e: errs.append(str(e)))
                pg.on("requestfailed", lambda r: fails.append(r.url))
                pg.goto(BASE + url)
                pg.wait_for_load_state("networkidle")
                if wait:
                    try:
                        pg.wait_for_selector(wait, timeout=30000)
                    except Exception:
                        errs.append(f"missing {wait}")
                pg.wait_for_timeout(1000)
                over = pg.evaluate("() => document.documentElement.scrollWidth > window.innerWidth + 1")
                res["pages"][key] = {"console_errors": errs, "failed_requests": fails, "horizontal_overflow": over}
                if shot:
                    f = OUT / shot
                    pg.screenshot(path=str(f), full_page=full)
                    res["screenshots"].append(f.relative_to(ROOT).as_posix())
                return pg

            for width in (1440, 390):
                for view in ("scout", "analyst"):
                    c = ctx(width, view=view, reduced=(width == 390))
                    visit(c, f"home|{view}|{width}", "/", f"home_{view}_{width}.png", wait=".home-hero .gamecard").close()
                    visit(c, f"hub|{view}|{width}", "/hub", f"home_hub_{view}_{width}.png" if view == "scout" else None, wait=".beat").close()
                    c.close()
                for theme in ("paper", "dark"):
                    c = ctx(width, theme=theme)
                    pg = visit(c, f"report|{theme}|{width}", "/report", f"report_{theme}_{width}.png", full=False, wait="#ch-1")
                    res["pages"][f"report|{theme}|{width}"]["theme"] = pg.evaluate("() => document.documentElement.dataset.theme")
                    res["pages"][f"report|{theme}|{width}"]["bg"] = pg.evaluate("() => getComputedStyle(document.body).backgroundColor")
                    if width == 1440 and theme == "paper":
                        pg.evaluate("() => window.scrollTo(0, document.getElementById('ch-8').getBoundingClientRect().top + window.scrollY - 50)")
                        pg.wait_for_timeout(2500)
                        f = OUT / "report_paper_1440_chapter8.png"
                        pg.screenshot(path=str(f))
                        res["screenshots"].append(f.relative_to(ROOT).as_posix())
                        # dark toggle by keyboard
                        pg.focus("#theme")
                        pg.keyboard.press("Enter")
                        res["keyboard"]["report_theme_toggle"] = pg.evaluate("() => document.documentElement.dataset.theme")
                    pg.close()
                    c.close()
            # print preview (dark theme stored: the print view must still be light)
            c = ctx(1440, theme="dark")
            pg = c.new_page()
            pg.goto(BASE + "/report")
            pg.wait_for_selector("#ch-1")
            pg.emulate_media(media="print")
            pg.wait_for_timeout(500)
            res["print"]["body_bg"] = pg.evaluate("() => getComputedStyle(document.body).backgroundColor")
            res["print"]["main_bg"] = pg.evaluate("() => getComputedStyle(document.querySelector('main')).backgroundColor")
            res["print"]["toc_display"] = pg.evaluate("() => getComputedStyle(document.querySelector('nav.toc')).display")
            res["print"]["dark_elements"] = pg.evaluate("""() => { let n = 0; for (const e of document.querySelectorAll('main, main *')) {
                const c = getComputedStyle(e).backgroundColor.match(/\\d+/g); if (c && c.length >= 3 && (c.length < 4 || +c[3] > 0) && (+c[0] + +c[1] + +c[2]) < 300) n++; } return n; }""")
            res["print"]["chapter_break"] = pg.evaluate("() => getComputedStyle(document.querySelector('h1.chapter')).breakBefore")
            f = OUT / "report_print_preview.png"
            pg.screenshot(path=str(f))
            res["screenshots"].append(f.relative_to(ROOT).as_posix())
            with tempfile.TemporaryDirectory() as td:
                pdf = Path(td) / "print_preview.pdf"
                pg.pdf(path=str(pdf), format="A4", print_background=True)
                data = pdf.read_bytes()
                res["print"]["pages"] = data.count(b"/Type /Page") - data.count(b"/Type /Pages")
            pg.close()
            c.close()
            # keyboard: homepage story tabs and search suggestions
            c = ctx(1440, view="scout")
            pg = c.new_page()
            pg.goto(BASE + "/")
            pg.wait_for_selector(".story-panel h3")
            pg.locator("[role=tab][aria-selected=true]").focus()
            pg.keyboard.press("ArrowRight")
            pg.wait_for_timeout(300)
            res["keyboard"]["home_tabs"] = {"selected": pg.evaluate("() => document.querySelector('[role=tab][aria-selected=true]').id"),
                                            "focus": pg.evaluate("() => document.activeElement.id"),
                                            "panel": pg.inner_text(".story-panel h3")}
            pg.locator("#home-q").focus()
            pg.keyboard.type("odegaard")
            pg.wait_for_selector(".suggest a[role=option]", timeout=10000)
            pg.keyboard.press("ArrowDown")
            pg.keyboard.press("Enter")
            pg.wait_for_timeout(1500)
            res["keyboard"]["home_search"] = {"hash": pg.evaluate("() => location.hash")}
            pg.close()
            c.close()
            b.close()
    finally:
        srv.terminate()
        srv.wait(timeout=30)
    bad = {k: v for k, v in res["pages"].items() if v["console_errors"] or v["failed_requests"] or v["horizontal_overflow"]}
    res["summary"] = {"pages_opened": len(res["pages"]), "pages_with_problems": bad, "external_requests": len(res["external_requests"]),
                      "screenshots": len(res["screenshots"])}
    (OUT / "checks_home_report.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("summary", "keyboard", "print")}, indent=1))


if __name__ == "__main__":
    main()
