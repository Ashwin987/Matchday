"""v6.3 browser pass: every chart in tests/chart_inventory.json is interactive (headless Chromium, already installed; nothing is downloaded).

    python app/screens_v63.py [--port 8779]                  the local app (reports/app_screens/v6_3/)
    python app/screens_v63.py --dist dist                    the static export, served on 127.0.0.1:8791 with the vercel.json rules
    python app/screens_v63.py --base https://... --out ...   a site that is already served (the live check)

Starts the app on 127.0.0.1 (or checks --base, e.g. the static export served locally or the live site) and opens every inventory page
at 1440 px and 390 px in Scout and Analyst view. For every chart on the page:
  - the chart is there, has marks (or a line guide) and states its season or sample in its subtitle;
  - hovering a mark opens the tooltip with the mark's name and values, inside the viewport and not under the pointer; no raw keys or None/null/NaN;
    for charts with a source check the tooltip value is compared with the source file / endpoint;
  - focus + Enter opens the tooltip, Escape closes it; the legend toggles a series (keyboard too; one series always stays on);
  - at 1440 px Scout: clicking a mark with a page goes to that page (then back); the Tab key reaches the chart;
  - at 390 px the keyboard tooltip stays inside the viewport; a touch context checks tap / tap again / tap elsewhere.
Every page: heading, no console or page errors, every request to another host blocked and counted.
Screenshots (with an open tooltip) to reports/app_screens/v6_3/; results to checks.json there.
"""
import json
import re
import subprocess
import sys
import urllib.request
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))
sys.path.insert(0, str(ROOT / "src"))
import screens_final as sf  # noqa: E402

ARG = lambda k, d=None: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else d  # noqa: E731
PORT = int(ARG("--port", 8779))
DIST = ARG("--dist")
EXTERNAL = ARG("--base") or ("http://127.0.0.1:8791" if DIST else None)
STATIC = bool(EXTERNAL)
BASE = (EXTERNAL or f"http://127.0.0.1:{PORT}").rstrip("/")
sf.BASE = BASE
OUT = ROOT / "reports" / "app_screens" / ("v6_3" if not EXTERNAL else "v6_3_static")
if "--out" in sys.argv:
    OUT = ROOT / ARG("--out")
INV = json.loads((ROOT / "tests" / "chart_inventory.json").read_text(encoding="utf-8"))
CHARTS = [c for c in INV["charts"] if not (STATIC and c.get("local_only"))]
BAD = re.compile(r"\b(None|null|NaN|undefined)\b|\b[a-z]+_[a-z0-9_]+\b")       # raw values or raw snake_case keys in a tooltip
SCOPE = re.compile(r"20\d\d-\d\d|pooled|Test set|movers|transfers|team-seasons|Held-out|out-of-fold|Split-half|split-half|Bootstrap|Retro|"
                   r"Team matches|Test matches|Manager changes|Current data|players with 900\+ minutes|minutes")
HOST = urlparse(BASE).hostname


def api(path):
    return json.loads(urllib.request.urlopen(BASE + "/api" + path, timeout=120).read().decode("utf-8"))


def num(s):
    m = re.search(r"[-+−]?\d[\d,]*\.?\d*", str(s))
    return None if not m else float(m.group(0).replace("−", "-").replace(",", ""))


# ---------------------------------------------------------------------------------------------- source checks (tooltip vs the data behind the chart)
_cache = {}


def cached(key, f):
    if key not in _cache:
        _cache[key] = f()
    return _cache[key]


def vals(I):
    return [v for _, v in I.get("r", [])]


def source_check(cid, I, attrs, path):
    q = dict(x.split("=", 1) for x in urlparse(path).query.split("&") if "=" in x)
    season = q.get("season", "2025-26")
    try:
        if cid == "sp-reliance":
            S = json.loads((ROOT / "app" / "data" / "v6" / "setpieces.json").read_text(encoding="utf-8")) if not STATIC else api("/v6/setpieces?season=" + season)
            T = (S["seasons_data"][season] if "seasons_data" in S else S)["teams"]
            if attrs.get("data-team-id"):
                t = next(t for t in T if str(t["team_id"]) == attrs["data-team-id"])
                exp = f"{100 * t['share_xg_sp']:.1f}%"
                return [] if t["team"] == I["t"] and exp in vals(I) else [f"sp-reliance: {I['t']} {vals(I)} vs {t['team']} {exp}"]
            return []
        if cid == "value-top20":
            V = cached(("value", season), lambda: api(f"/value?season={season}&limit=1000"))
            r = next(r for r in V["rows"] if I["t"].startswith(r["player_name"] + " ("))
            return [] if abs(num(vals(I)[0]) - r["PAR"]) < 0.051 else [f"value-top20: {I['t']} {vals(I)} vs PAR {r['PAR']}"]
        if cid in ("key-measures", "cards-key-measures"):
            if cid == "cards-key-measures":
                return [] if I["t"] and num(vals(I)[0]) is not None else ["cards key measure without rating"]
            pid = int(re.search(r"/player/(\d+)", path).group(1))
            P = cached(("player", pid, season), lambda: api(f"/v3/player/{pid}?view=scout&season={season}"))
            b = next(b for b in P["card"]["blocks"] if I["t"].endswith(": " + b["block"]))
            return [] if b["rating"] is not None and str(round(b["rating"])) == vals(I)[0] else [f"key measure {I['t']} {vals(I)} vs {b['rating']}"]
        if cid == "all-measures" or cid.startswith("profile-"):
            pid = int(re.search(r"/player/(\d+)", path).group(1))
            Pr = cached(("profile", pid, season), lambda: api(f"/v33/profile/{pid}?season={season}"))
            ms = [m for c in Pr["categories"] for m in c["measures"]] + Pr["strengths"] + Pr["risks"]
            m = next(m for m in ms if I["t"].endswith(": " + m["label"]))
            got = dict(I["r"])
            ok = got.get("Value") == m["value_text"] and (m["percentile"] is None or got.get("Percentile") == str(round(m["percentile"])))
            return [] if ok else [f"{cid}: {I['t']} {got} vs {m['value_text']} {m['percentile']}"]
        if cid.startswith("model-"):
            D = cached("models", lambda: json.loads((ROOT / "app" / "content" / "model_results_v32.json").read_text(encoding="utf-8")))
            ch = next(c for c in D["cards"] if c["id"] == cid[6:])["results"]["chart"]
            texts = set()
            for d in ch.get("items", []):
                for k in ("text",):
                    if k in d:
                        texts.add(d[k])
                for k in ("model", "base", "a", "b"):
                    if isinstance(d.get(k), dict):
                        texts.add(d[k]["text"])
            if ch["type"] == "calib":
                p = ch["points"]
                return [] if any(f"{100 * x['pred']:.1f}%" in vals(I) and f"{100 * x['obs']:.1f}%" in vals(I) for x in p) else [f"{cid}: {vals(I)}"]
            return [] if set(vals(I)) & texts else [f"{cid}: {vals(I)} not in {sorted(texts)[:6]}"]
        if cid == "movers-dumbbell":
            D = cached("movers", lambda: api("/movers"))
            r = next(r for r in D["dumbbell"] if r["player_name"] == I["t"])
            v = num(vals(I)[0])
            return [] if min(abs(v - r[k]) for k in ("pre_move", "forecast", "actual")) < 0.0006 else [f"movers: {I['t']} {v}"]
        if cid == "forecast-strip":
            pid = int(re.search(r"/scouting/(\d+)", path).group(1))
            C = cached(("scout", pid), lambda: api(f"/players/{pid}/scouting"))
            fs = [p["forecast"] for p in C["strip"] if p["player_name"] == I["t"]] + ([C["forecast"]["value"]] if I["t"] == C["name"] else [])
            return [] if fs and min(abs(num(vals(I)[0]) - f) for f in fs) < 0.0006 else [f"forecast-strip: {I['t']} {vals(I)}"]
        if cid == "map-shots":
            pid = int(re.search(r"/player/(\d+)", path).group(1))
            D = cached(("details", pid, season), lambda: api(f"/v3/player/{pid}/details?season={season}&view=scout"))
            xg = num(dict(I["r"]).get("xG"))
            return [] if any(abs((s["xg"] or 0) - xg) < 0.006 for s in D["maps"]["shots"]) else [f"map-shots: xG {xg} not in his shots"]
    except StopIteration:
        return [f"{cid}: tooltip item {I.get('t')!r} not found in the source"]
    except Exception as e:                                                       # noqa: BLE001
        return [f"{cid}: source check failed: {str(e)[:120]}"]
    return []


# ---------------------------------------------------------------------------------------------- in-page helpers
PICK_JS = """([sel, idx, wantHref]) => {
  const c = document.querySelector(sel);
  if (!c) return { found: false };
  c.scrollIntoView({ block: 'center' });
  document.querySelectorAll('[data-test-target]').forEach((x) => x.removeAttribute('data-test-target'));
  let wrap = c, scopeEl = null;
  for (let a = c, i = 0; a && i < 6 && !scopeEl; a = a.parentElement, i++) { scopeEl = a.querySelector('[data-scope], [data-sp=chart-sub]'); wrap = a; }
  const marks = (c.matches('.ci-mark') ? [c] : []).concat(Array.from(c.querySelectorAll('.ci-mark'))).filter((m) => !m.closest('.ci-off'));
  const guide = c.querySelector('[data-ci-guide]');
  const vw = document.documentElement.clientWidth, vh = innerHeight;
  let pick = null, px = 0, py = 0;
  let order = marks.slice(idx).concat(marks.slice(0, idx));
  if (wantHref) order = order.filter((m) => (m.getAttribute('data-ci') || '').includes('"href"'));
  for (const m of order) {
    m.scrollIntoView({ block: 'center', inline: 'center' });
    const b = m.getBoundingClientRect();
    if (b.width < 1 && b.height < 1) continue;
    const x = Math.min(vw - 2, Math.max(1, b.left + b.width / 2)), y = Math.min(vh - 2, Math.max(1, b.top + b.height / 2));
    const hit = document.elementFromPoint(x, y);
    if (hit && hit.closest('[data-ci]') === m) { pick = m; px = x; py = y; break; }
  }
  if (!pick && guide) {
    guide.scrollIntoView({ block: 'center' });
    const b = guide.getBoundingClientRect();
    pick = guide; px = b.left + b.width * 0.6; py = b.top + b.height / 2;
  }
  const tabbable = marks.some((m) => m.getAttribute('tabindex') === '0') || (guide && guide.getAttribute('tabindex') === '0');
  const out = { found: true, n: marks.length, guide: !!guide, scope: scopeEl ? scopeEl.innerText.trim() : '', wrapText: wrap.innerText.slice(0, 4000),
    tabbable, aria: marks.every((m) => (m.getAttribute('aria-label') || '').length > 2), roles: marks.every((m) => m.getAttribute('role')) };
  if (pick) {
    pick.setAttribute('data-test-target', '1');
    const a = {}; for (const at of pick.attributes) if (at.name.startsWith('data-') && at.name !== 'data-ci' && at.name !== 'data-ci-guide') a[at.name] = at.value;
    Object.assign(out, { x: px, y: py, ci: pick.hasAttribute('data-ci') ? JSON.parse(pick.getAttribute('data-ci')) : { guide: true }, attrs: a });
  }
  return out;
}"""
HAS_HREF_JS = """(sel) => { const c = document.querySelector(sel);
  return [c, ...c.querySelectorAll('[data-ci]')].some((m) => (m.getAttribute('data-ci') || '').includes('"href"')); }"""
TIP_JS = """() => { const t = document.getElementById('ci-tip'); if (!t || t.hidden) return null; const b = t.getBoundingClientRect();
  return { text: t.innerText, l: b.left, t: b.top, r: b.right, b: b.bottom, vw: document.documentElement.clientWidth, vh: innerHeight }; }"""
LEG_JS = """(sel) => {
  const c = document.querySelector(sel); if (!c) return null;
  let wrap = c, btns = Array.from(c.querySelectorAll('[data-legend-series][aria-pressed]'));
  for (let i = 0; wrap && i < 6 && !btns.length; i++) {                              // up to the chart's own section / card, no further
    wrap = wrap.parentElement; btns = wrap ? Array.from(wrap.querySelectorAll('[data-legend-series][aria-pressed]')) : [];
    if (wrap && wrap.matches('article')) break; }
  if (!btns.length) return { n: 0 };
  wrap = btns[0].closest('figure, section, [data-chart-wrap]') || document;          // the scope the app's toggle uses
  if (!wrap.contains(c) && !c.contains(wrap)) return { n: 0 };                         // a neighbouring chart's legend: this chart has none
  document.querySelectorAll('[data-test-leg]').forEach((x) => x.removeAttribute('data-test-leg'));
  const b = btns.find((x) => wrap.querySelector(`[data-series="${CSS.escape(x.dataset.legendSeries)}"]`));
  if (!b || btns.length < 2) return { n: btns.length };
  b.setAttribute('data-test-leg', '1');
  return { n: btns.length, key: b.dataset.legendSeries };
}"""
LEG_STATE_JS = """([sel, key]) => { const b = document.querySelector('[data-test-leg]'); const wrap = b.closest('figure, section, [data-chart-wrap]') || document;
  const els = Array.from(wrap.querySelectorAll(`[data-series="${CSS.escape(key)}"]`));
  return { pressed: wrap.querySelector('[data-test-leg]').getAttribute('aria-pressed'), hidden: els.filter((e) => e.closest('.ci-off')).length, total: els.length }; }"""


def tip_problems(T, I, x=None, y=None):
    P = []
    if not T:
        return ["tooltip did not open"]
    if I.get("guide"):                                                              # line guide: every series' value at that x
        I = {}
        if ":" not in T["text"] and "\n" not in T["text"]:
            P.append("guide tooltip without values")
    if I.get("t") and I["t"] not in T["text"]:
        P.append(f"tooltip lacks name {I['t']!r}")
    for lab, v in I.get("r", []):
        if str(v) not in T["text"]:
            P.append(f"tooltip lacks value {v!r}")
    if BAD.search(T["text"].replace("‑", "-")):
        P.append(f"raw value in tooltip: {BAD.search(T['text']).group(0)!r}")
    if T["l"] < -0.5 or T["t"] < -0.5 or T["r"] > T["vw"] + 0.5 or T["b"] > T["vh"] + 0.5:
        P.append(f"tooltip outside viewport {[round(T[k]) for k in ('l', 't', 'r', 'b')]} vs {T['vw']}x{T['vh']}")
    if x is not None and T["l"] <= x <= T["r"] and T["t"] <= y <= T["b"]:
        P.append("tooltip covers the pointer")
    return P


def norm(p):
    return re.sub(r"/overview$", "", p.rstrip("/"))                                 # /player/<id> opens its Overview tab


def same_page(url, href):
    u, h = urlparse(url), urlparse(href)
    return norm(u.path) == norm(h.path) and (not h.query or sorted(u.query.split("&")) == sorted(h.query.split("&")))


READY = "() => { const m = document.querySelector('#main'); return m && !/Loading…/.test(m.innerText) && m.innerText.length > 150; }"


def load(pg, path, sels):
    pg.goto(BASE + path)
    pg.wait_for_load_state("networkidle")
    pg.wait_for_function(READY, timeout=60000)
    pg.evaluate("() => document.querySelectorAll('details').forEach((d) => { d.open = true; })")
    for sel in sels:
        try:
            pg.wait_for_selector(sel, state="attached", timeout=20000)
        except Exception:                                                        # noqa: BLE001
            pass
    pg.wait_for_timeout(250)                                                     # the MutationObserver tags marks on the next frame


def check_chart(pg, c, path, width, view, full):
    P, R = [], {"id": c["id"]}
    info = pg.evaluate(PICK_JS, [c["sel"], 0, False])
    if not info.get("found"):
        return ["chart missing"], R
    R.update(n=info["n"], scope=info["scope"][:160])
    if not info["n"] and not info["guide"]:
        return ["chart has no interactive marks"], R
    if not (info["scope"] and SCOPE.search(info["scope"])) and not SCOPE.search(info["wrapText"]):
        P.append("no season or sample in the subtitle")
    if not info["tabbable"]:
        P.append("no mark reachable with Tab (tabindex 0)")
    if not info["aria"] or not info["roles"]:
        P.append("marks without aria-label or role")
    if "ci" not in info:
        return P + ["no hoverable mark found"], R
    I = info["ci"]
    R["mark"] = I.get("t")
    # hover
    pg.mouse.move(2, 2)
    pg.mouse.move(info["x"], info["y"])
    pg.wait_for_timeout(60)
    T = pg.evaluate(TIP_JS)
    P += [f"hover: {x}" for x in tip_problems(T, I, info["x"], info["y"])]
    if full and not STATIC:                                                     # the static export's data = the app's (static pass, same-text check)
        P += source_check(c["id"], I, info.get("attrs", {}), path)
    if T and full:
        R["tip"] = T["text"][:300]
    # keyboard: focus, Enter shows, Escape closes
    pg.mouse.move(1, 1)
    pg.wait_for_timeout(30)
    pg.evaluate("() => { const m = document.querySelector('[data-test-target]'); m.focus(); }")
    pg.keyboard.press("ArrowRight" if I.get("guide") else "Enter")
    pg.wait_for_timeout(40)
    T2 = pg.evaluate(TIP_JS)
    P += [f"keyboard: {x}" for x in tip_problems(T2, I)]
    pg.keyboard.press("Escape")
    pg.wait_for_timeout(30)
    if pg.evaluate(TIP_JS):
        P.append("Escape did not close the tooltip")
    # legend toggle (mouse, then keyboard)
    L = pg.evaluate(LEG_JS, c["sel"])
    if L and L.get("key"):
        pg.locator("[data-test-leg]").click()
        st = pg.evaluate(LEG_STATE_JS, [c["sel"], L["key"]])
        if st["pressed"] != "false" or st["hidden"] != st["total"]:
            P.append(f"legend did not hide {L['key']!r}: {st}")
        pg.locator("[data-test-leg]").focus()
        pg.keyboard.press("Enter")
        st = pg.evaluate(LEG_STATE_JS, [c["sel"], L["key"]])
        if st["pressed"] != "true" or st["hidden"] != 0:
            P.append(f"legend (keyboard) did not show {L['key']!r} again: {st}")
        R["legend"] = L["key"]
    # click-through (last: it navigates away and back)
    if full and pg.evaluate(HAS_HREF_JS, c["sel"]):
        info = pg.evaluate(PICK_JS, [c["sel"], 0, True])
        if info.get("ci") and info["ci"].get("href"):
            href = info["ci"]["href"]
            pg.mouse.move(info["x"], info["y"])
            pg.mouse.click(info["x"], info["y"])
            try:
                pg.wait_for_function("(h) => { const n = (p) => p.replace(/\\/$/, '').replace(/\\/overview$/, ''); return n(location.pathname) === n(new URL(h, location.origin).pathname); }", arg=href, timeout=15000)
                pg.wait_for_function(READY, timeout=60000)
                if not same_page(pg.url, href):
                    P.append(f"click went to {pg.url} not {href}")
                R["clicked"] = href
            except Exception:                                                    # noqa: BLE001
                P.append(f"click did not open {href} (at {pg.url})")
            pg.go_back()
            pg.wait_for_function(READY, timeout=60000)
            pg.evaluate("() => document.querySelectorAll('details').forEach((d) => { d.open = true; })")
            pg.wait_for_timeout(300)
    return P, R


TAB_JS = """(sels) => { const a = document.activeElement; if (!a || a === document.body) return null;
  for (const s of sels) { const c = document.querySelector(s); if (c && c.contains(a) && (a.matches('.ci-mark, [data-ci-guide]'))) return s; } return ''; }"""


def tab_walk(pg, sels, limit=1500):
    pg.evaluate("() => { document.activeElement && document.activeElement.blur(); window.scrollTo(0, 0); }")
    seen = set()
    for _ in range(limit):
        pg.keyboard.press("Tab")
        s = pg.evaluate(TAB_JS, sels)
        if s:
            seen.add(s)
            if len(seen) == len(sels):
                break
    return seen


def run(pg, width, view, groups, res, shots):
    for path, cs in groups.items():
        cs = [c for c in cs if c["view"] in ("any", view)]
        if not cs:
            continue
        key = f"{path}|{width}|{view}"
        errs = res["_errs"]
        errs.clear()
        page = {"charts": {}, "problems": [], "errors": []}
        try:
            load(pg, path, [c["sel"] for c in cs])
        except Exception as e:                                                   # noqa: BLE001
            page["problems"].append(f"load: {str(e)[:200]}")
            res["pages"][key] = page
            continue
        full = width == 1440 and view == "scout" or (width == 1440 and all(c["view"] == "analyst" for c in cs))
        for c in cs:
            try:
                P, R = check_chart(pg, c, path, width, view, full)
            except Exception as e:                                               # noqa: BLE001
                P, R = [f"check failed: {str(e)[:200]}"], {"id": c["id"]}
            R["problems"] = P
            page["charts"][c["id"]] = R
        if width == 1440:
            sels = [c["sel"] for c in cs if page["charts"][c["id"]].get("n")]
            seen = tab_walk(pg, sels)
            for c in cs:
                if c["sel"] in sels and c["sel"] not in seen:
                    page["charts"][c["id"]]["problems"].append("Tab did not reach the chart")
        txt = pg.evaluate(sf.TEXT_JS)
        if sf.EMPTY.findall(txt):
            page["problems"].append(f"empty values on page: {sorted(set(sf.EMPTY.findall(txt)))[:5]}")
        # screenshot with an open tooltip (first chart)
        info = pg.evaluate(PICK_JS, [cs[0]["sel"], 0, False])
        if info.get("ci"):
            pg.evaluate("() => { const m = document.querySelector('[data-test-target]'); m.focus(); }")
            pg.keyboard.press("Enter")
        name = re.sub(r"[^a-z0-9]+", "_", path.lower()).strip("_") or "home"
        f = OUT / f"{name}_{width}_{view}.png"
        try:
            pg.screenshot(path=str(f), full_page=False, timeout=60000)
            shots.append(f.relative_to(ROOT).as_posix())
        except Exception as e:                                                   # noqa: BLE001
            page["errors"].append(f"screenshot: {str(e)[:100]}")
        pg.keyboard.press("Escape")
        page["errors"] += list(errs)
        res["pages"][key] = page
        print(key, sum(len(r["problems"]) for r in page["charts"].values()) + len(page["problems"]) + len(page["errors"]), flush=True)
        for x in page["problems"] + page["errors"] + [f"{cid}: {p}" for cid, r in page["charts"].items() for p in r["problems"]]:
            print("   ", x[:300], flush=True)


def touch_check(br, res):
    """390 px touch: tap a reliance dot -> tooltip with an Open link; tap again closes; tap elsewhere closes."""
    c = br.new_context(viewport={"width": 390, "height": 844}, has_touch=True, is_mobile=True, device_scale_factor=2, reduced_motion="reduce")
    c.add_init_script(sf.init_view("scout"))
    pg = c.new_page()
    P = []
    try:
        load(pg, "/set-pieces", ['[data-chart="sp-reliance"]'])
        info = pg.evaluate(PICK_JS, ['[data-chart="sp-reliance"]', 3, True])
        pg.touchscreen.tap(info["x"], info["y"])
        pg.wait_for_timeout(80)
        T = pg.evaluate(TIP_JS)
        P += [f"tap: {x}" for x in tip_problems(T, info["ci"])]
        if T and "Open" not in T["text"]:
            P.append("tap: no Open link")
        if "/set-pieces" not in pg.url:
            P.append("tap navigated")
        pg.screenshot(path=str(OUT / "set_pieces_tap_390.png"))
        pg.touchscreen.tap(info["x"], info["y"])
        pg.wait_for_timeout(80)
        if pg.evaluate(TIP_JS):
            P.append("second tap did not close")
        pg.touchscreen.tap(info["x"], info["y"])
        pg.wait_for_timeout(80)
        pg.touchscreen.tap(20, 120)
        pg.wait_for_timeout(80)
        if pg.evaluate(TIP_JS):
            P.append("tap elsewhere did not close")
    except Exception as e:                                                       # noqa: BLE001
        P.append(f"touch check failed: {str(e)[:200]}")
    c.close()
    res["pages"]["touch|390|scout"] = {"charts": {}, "problems": P, "errors": []}


def main() -> int:
    from playwright.sync_api import sync_playwright
    OUT.mkdir(parents=True, exist_ok=True)
    httpd = None
    if DIST:
        import threading
        import serve_static
        httpd = serve_static.serve(ROOT / DIST, 8791)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
    srv = None if EXTERNAL else subprocess.Popen([sys.executable, str(ROOT / "app" / "server.py"), "--port", str(PORT)], cwd=ROOT)
    res = {"base": "local app" if not EXTERNAL else ("static export (dist/)" if DIST else BASE), "pages": {}, "external_requests": [], "_errs": []}
    shots = []
    groups = {}
    only = ARG("--only")
    for c in CHARTS:
        if only and not re.search(only, c["id"]):
            continue
        groups.setdefault(c["path"].split("#")[0], []).append(c)
    try:
        if srv:
            sf.wait_server()
        for u in (("/api/v3/meta", "/api/v6/setpieces?season=2025-26") if not STATIC else ("/",)):
            try:
                urllib.request.urlopen(BASE + u, timeout=120).read()
            except Exception:                                                    # noqa: BLE001
                pass
        with sync_playwright() as p:
            br = p.chromium.launch()
            for width in [int(w) for w in ARG("--widths", "1440,390").split(",")]:
                for view in ARG("--views", "scout,analyst").split(","):
                    c = br.new_context(viewport={"width": width, "height": 900 if width > 600 else 844}, device_scale_factor=1, reduced_motion="reduce")
                    c.add_init_script(sf.init_view(view))

                    def guard(route):
                        host = urlparse(route.request.url).hostname
                        if host not in (HOST, "127.0.0.1"):
                            res["external_requests"].append(route.request.url)
                            return route.abort()
                        return route.continue_()
                    c.route("**/*", guard)
                    pg = c.new_page()
                    pg.on("console", lambda m: res["_errs"].append(f"console: {m.text}") if m.type == "error" else None)
                    pg.on("pageerror", lambda e: res["_errs"].append(f"pageerror: {e}"))
                    run(pg, width, view, groups, res, shots)
                    c.close()
            touch_check(br, res)
            br.close()
    finally:
        if srv:
            srv.terminate()
            srv.wait(timeout=20)
        if httpd:
            httpd.shutdown()
    res.pop("_errs")
    bad = {}
    for k, v in res["pages"].items():
        pr = v["problems"] + v["errors"] + [f"{cid}: {x}" for cid, r in v["charts"].items() for x in r["problems"]]
        if pr:
            bad[k] = pr
    tested = sorted({cid for v in res["pages"].values() for cid, r in v["charts"].items() if not r["problems"]})
    missing = sorted({c["id"] for c in CHARTS} - set(tested))
    res["summary"] = {"charts_in_inventory": len(INV["charts"]), "charts_checked": len(CHARTS), "charts_passing": len(tested), "charts_not_passing": missing,
                      "page_loads": len(res["pages"]), "pages_with_problems": len(bad), "problems": bad,
                      "console_errors": sum(1 for v in res["pages"].values() for e in v["errors"] if e.startswith(("console", "pageerror"))),
                      "external_requests": len(res["external_requests"]), "screenshots": len(shots)}
    res["screenshots"] = shots
    res["external_request_urls"] = res["external_requests"][:20]
    res["external_requests"] = len(res["external_requests"])
    (OUT / "checks.json").write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(res["summary"], indent=1, ensure_ascii=False)[:8000])
    return 0 if not bad and not missing else 1


if __name__ == "__main__":
    sys.exit(main())
