"""Static export for the public site (publish task, Part 7): src/export_static.py, app/web/js/static.js, src/serve_static.py.

The rules are checked without a build; the build (dist/) and the browser pass (app/screens_static.py -> reports/app_screens/static/
checks.json) are checked when present."""
import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import export_static as ex  # noqa: E402
import serve_static  # noqa: E402

WEB = ROOT / "app" / "web"
STATIC_JS = (WEB / "js" / "static.js").read_text(encoding="utf-8")
API_JS = (WEB / "js" / "api.js").read_text(encoding="utf-8")
DIST = ROOT / "dist"
built = pytest.mark.skipif(not (DIST / "index.html").exists() or not ex.KEYS.exists(), reason="dist/ not built (python src/export_static.py)")
CHECKS = ROOT / "reports" / "app_screens" / "static" / "checks.json"


def test_canonical_key():
    assert ex.canonical("/api/v3/player/7?view=scout&season=2025-26") == "/v3/player/7?season=2025-26&view=scout"
    assert ex.canonical("/v33/players?season=2025-26&group=DM%2FCM&min_minutes=900") == "/v33/players?group=DM%2FCM&min_minutes=900&season=2025-26"
    assert ex.canonical("/v33/profile/7?season=") == "/v33/profile/7?season="          # blank values are kept (the server sees "")
    assert ex.canonical("/v3/search?q=%C3%B8degaard+x") == "/v3/search?q=%C3%B8degaard%20x"
    assert ex.canonical("/v3/meta") == "/v3/meta"


def test_file_names_are_safe_and_one_to_one():
    assert ex.safe("/v3/meta") == "v3_2Fmeta"
    assert ex.safe("/value?season=2025-26&limit=400&group=DM%2FCM").isascii()
    assert ex.safe("/a_b") != ex.safe("/a/b")
    assert all(re.fullmatch(r"[A-Za-z0-9._\-]+", ex.safe(k)) for k in ["/x?q=é", "/v3/club/13?season=2025-26&view=scout"])


def test_bundles():
    assert ex.bundle_of("/v3/player/361822?season=2025-26&view=scout") == "p/361822.json.gz"
    assert ex.bundle_of("/v3/player/361822/details?season=2025-26&view=scout") == "pd/361822.json.gz"
    assert ex.bundle_of("/highlights/361822?season=2025-26") == "h/361822.json.gz"
    assert ex.bundle_of("/v3/departure?player=361822&season=2025-26&team_id=13") == "p/361822.json.gz"
    assert ex.bundle_of("/v3/simulate?club=13&player=123761") == "s/123761.json.gz"
    assert ex.bundle_of("/v3/cards?team_id=-1") == "c/-1.json.gz"
    assert ex.bundle_of("/v3/meta") == "g/v3_2Fmeta.json"


def test_static_js_uses_the_same_rules():
    """static.js bundleOf() and canonical() follow the exporter: same path rules, query rules and file-name encoding"""
    js_rules = re.findall(r"\[/\^(.+?)\$/, \"(\w+)\"\]", STATIC_JS)
    py_rules = [(rx.pattern[1:-1], b) for rx, b in ex.PATH_RULES]
    assert [(r.replace("\\/", "/"), b) for r, b in js_rules] == py_rules
    q = {k: (a, b) for k, a, b in re.findall(r'"(/[\w/]+)": \["(\w+)", "(\w+)"\]', STATIC_JS)}
    assert q == ex.QUERY_RULES
    assert "/[A-Za-z0-9.\\-]/" in STATIC_JS and "_${b.toString(16).toUpperCase().padStart(2, \"0\")}" in STATIC_JS
    assert "cmp(a[0], b[0]) || cmp(a[1], b[1])" in STATIC_JS and "encodeURIComponent" in STATIC_JS


def test_server_mode_unchanged():
    """the local app has no static tag, so api.js keeps fetching /api from the server; static.js is imported only in static mode"""
    assert "matchday-static" not in (WEB / "index.html").read_text(encoding="utf-8")
    assert 'document.querySelector(\'meta[name="matchday-static"]\') !== null' in API_JS
    assert 'fetch(path, { headers: { Accept: "application/json" } })' in API_JS
    assert 'STATIC ? import("./static.js")' in API_JS
    assert not any("static.js" in f.read_text(encoding="utf-8") for f in (WEB / "js").rglob("*.js") if f.name not in ("api.js", "static.js"))


def test_static_js_reads_only_its_own_files():
    assert not re.search(r"https?://", STATIC_JS)
    assert re.findall(r"fetch\(([^)]*)\)", STATIC_JS) == ["`/api/${rel}`"]


def test_vercel_rules():
    V = ex.VERCEL
    rw = {r["source"]: r["destination"] for r in V["rewrites"]}
    assert rw["/report"] == "/report.html"
    assert rw["/((?!api/|web/|media/).*)"] == "/index.html"
    types = {h["source"]: h["headers"][0]["value"] for h in V["headers"]}
    assert types["/api/(.*)\\.json"].startswith("application/json") and types["/technical_report.pdf"] == "application/pdf"
    assert "analytics" not in json.dumps(V).lower() and "http" not in json.dumps(V)


def test_local_server_follows_the_same_rules(tmp_path):
    (tmp_path / "index.html").write_text("app")
    (tmp_path / "report.html").write_text("report")
    (tmp_path / "api" / "g").mkdir(parents=True)
    (tmp_path / "api" / "g" / "a.json").write_text("{}")
    r = lambda p: serve_static.resolve(tmp_path, p)  # noqa: E731
    assert r("/").name == "index.html" and r("/hub").name == "index.html" and r("/player/1/overview").name == "index.html"
    assert r("/report").name == "report.html" and r("/api/g/a.json").name == "a.json"
    assert r("/api/g/missing.json") is None and r("/web/x.js") is None and r("/../secret") is None


def test_dist_is_ignored():
    assert re.search(r"^dist/$", (ROOT / ".gitignore").read_text(encoding="utf-8"), re.M)


@built
def test_every_exported_key_has_its_file():
    keys = json.loads(ex.KEYS.read_text(encoding="utf-8"))
    assert len(keys) > 10000
    for k, f in keys.items():
        assert ex.bundle_of(k) == f
    for f in set(keys.values()):
        assert (DIST / "api" / f).is_file(), f


@built
def test_dist_contents():
    assert ex.STATIC_META in (DIST / "index.html").read_text(encoding="utf-8")
    assert (DIST / "report.html").is_file() and (DIST / "technical_report.pdf").read_bytes()[:4] == b"%PDF"
    assert json.loads((DIST / "vercel.json").read_text(encoding="utf-8")) == ex.VERCEL
    files = [f for f in DIST.rglob("*") if f.is_file()]
    n, size = ex.tree_stats(DIST)
    assert n == len(files) < 15000 and size < 100 * 1024 * 1024
    assert not [f for f in files if f.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp", ".gif", ".parquet", ".csv", ".env", ".key")]
    assert not [f for f in (DIST / "web" / "img").rglob("*") if f.is_file() and f.name != "README.md"]     # no player photos, crests or logos
    ext = re.compile(r"<script[^>]+src=\"https?://|google-analytics|googletagmanager|gtag\(|plausible\.io|_vercel/insights|@vercel/analytics|"
                     r"cdn\.segment|hotjar|clarity\.ms", re.I)
    for f in [DIST / "index.html", *(DIST / "web").rglob("*.js")]:
        assert not ext.search(f.read_text(encoding="utf-8")), f


def test_highlights_are_local_only_in_static_mode():
    """decision 2 (publish task): the public site does not carry the event-level highlight clips or reels; the Highlights tab says so"""
    hl = (WEB / "js" / "pages" / "highlights.js").read_text(encoding="utf-8")
    assert 'import { get, STATIC } from "../api.js";' in hl
    i = hl.index("export async function renderHighlights")
    body = hl[i:hl.index("\n}", i)]
    assert body.index("if (STATIC)") < body.index("await get(`/highlights/")
    assert '"Event-level highlights are available in the local version."' in body
    src = (ROOT / "src" / "export_static.py").read_text(encoding="utf-8")
    assert "collect(api, out, p + pd_)" in src and "/ \"highlights\"" not in src
    assert ex.bundle_of("/highlights/1?season=2025-26") == "h/1.json.gz"        # the key would still map, but nothing is written there


@built
def test_no_highlights_in_dist():
    keys = json.loads(ex.KEYS.read_text(encoding="utf-8"))
    assert not [k for k in keys if k.startswith("/highlights/")]
    assert not (DIST / "api" / "h").exists() and not (DIST / "media").exists()


@pytest.mark.skipif(not CHECKS.exists(), reason="browser pass not run yet (app/screens_static.py)")
def test_static_browser_pass():
    R = json.loads(CHECKS.read_text(encoding="utf-8"))
    S = R["summary"]
    assert S["loads"] >= 400 and S["problems"] == [] and S["console_errors"] == 0 and S["external_requests"] == 0
    a, b = map(int, S["same_text"].split("/"))                    # v6.3: every compared page equal (v6.2 added pages: 46/46)
    assert a == b >= 40
    assert S["computed_mismatches"] == 0 and R["computed"]["n"] > 300
    assert S["bundle_mismatches"] == 0 and R["bundles"]["canonical_mismatches"] == []
    P = R["pages"]
    assert all(P[f"hub|1440|{v}|direct"]["hub_leeds"] for v in ("scout", "analyst"))
    hl = [r for k, r in P.items() if k.split("|")[0].endswith("_highlights") and k.endswith("|direct")]
    assert len(hl) == 24 and all(r["highlights_local_only"] for r in hl)
    assert all(P[f"models_ovr|{w}|{v}|direct"]["anchor"] for w in (1440, 390) for v in ("scout", "analyst"))
    links = P["about|1440|scout|direct"]["links"]
    assert any(h.startswith("mailto:") for h in links) and any("linkedin" in h for h in links) and any("sports-analytics-site" in h for h in links)
    assert "https://matchday-two-inky.vercel.app/" in links                     # 9.4: the live site on /about
    F = R["files"]
    assert F["/technical_report.pdf"]["type"] == "application/pdf" and F["/report"]["type"].startswith("text/html")
    assert F["/api/x/search.json.gz"]["status"] == 200 and F["/api/missing.json"]["status"] == 404
    assert F["/player/361822/overview"]["type"].startswith("text/html")
