"""App v3.2: page routes never return JSON and the API lives under /api (Part A); the technical Model Results page, every number re-read
from its source (Part B); About (Part C); market data checks, moved-player flags, bargains and labels (Part D); report citations (Part E);
headless-browser results (Part F, read from reports/app_screens/v3_2/checks.json when present)."""
import datetime as dt
import json
import re
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "app"
sys.path.insert(0, str(APP))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src" / "report"))
MR = APP / "content" / "model_results_v32.json"
CSV = ROOT / "data" / "market" / "market_values.csv"
FLAGS = ROOT / "data" / "market" / "market_flags.csv"
BARG = APP / "data" / "market" / "bargains.json"
market = pytest.mark.skipif(not (CSV.exists() and BARG.exists()), reason="market values not entered")
ORDER = ["xg", "xpass", "pv", "psxg_xduel", "style", "roles", "positions", "relevance", "risk", "turnover_danger", "transitions", "promising",
         "m0", "system_fit", "par", "club_value", "gems", "game_state", "score_adjusted",
         "player_game_state"]   # v4: two cards added; v4.1: players-by-game-state card
PAGES = ["/", "/hub", "/models", "/about", "/report", "/cards", "/bargains", "/transfer", "/results", "/clubs", "/player", "/player/123761",
         "/player/123761/details?season=2025-26", "/club/32", "/transfer?tab=bargains", "/no/such/page"]
FIREFOX = "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8"


@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient
    import server
    return TestClient(server.app)


# ---------------------------------------------------------------------------------------------- A: routing
@pytest.mark.parametrize("path", PAGES)
@pytest.mark.parametrize("accept", [FIREFOX, None, "application/json", "*/*"])
def test_page_paths_return_html(client, path, accept):
    r = client.get(path, headers={"Accept": accept} if accept else {})
    assert r.status_code == 200, (path, accept)
    assert r.headers["content-type"].startswith("text/html"), (path, accept)
    assert not r.text.lstrip().startswith("{") and '"detail"' not in r.text[:2000]


def test_api_returns_json(client):
    for p in ("/api/models", "/api/v3/models", "/api/v3/about", "/api/version", "/api/v3/meta"):
        r = client.get(p, headers={"Accept": FIREFOX})
        assert r.status_code == 200 and r.headers["content-type"].startswith("application/json"), p
        r.json()
    r = client.get("/api/no-such-endpoint")
    assert r.status_code == 404 and r.headers["content-type"].startswith("application/json")
    assert client.get("/api/version").json()["commit"]


def test_front_end_fetches_only_api():
    """every fetch goes through api.js (which prefixes /api) or names an /api path directly; no page path is fetched as data"""
    api = (APP / "web" / "js" / "api.js").read_text(encoding="utf-8")
    assert 'path.startsWith("/api/") ? path : `/api' in api
    for f in (APP / "web" / "js").rglob("*.js"):
        for m in re.finditer(r"fetch\(\s*([`'\"])([^`'\"]*)", f.read_text(encoding="utf-8")):
            assert m.group(2).startswith("/api/") or f.name == "api.js", (f.name, m.group(0))


def test_run_script_frees_port_and_prints_commit():
    ps = (APP / "run.ps1").read_text(encoding="utf-8")
    assert "Get-NetTCPConnection" in ps and "Stop-Process" in ps and "Serving commit" in ps and "git" in ps


def test_about_no_empty_values(client):
    A = client.get("/api/v3/about").json()
    for k, v in A.items():
        assert v is not None and v != "", k
    assert A["n_matches"] == sum(A["by_season"].values()) == 860
    assert A["by_season"] == {"2024-25": 380, "2025-26": 380, "2026-27": 100}
    assert isinstance(A["missing"], list)


# ---------------------------------------------------------------------------------------------- B: Model Results
def test_model_results_structure(client):
    D = client.get("/api/v3/models").json()
    assert [c["id"] for c in D["cards"]] == ORDER
    assert D["columns"] == ["Model", "What it predicts or measures", "Method", "Data and sample", "Key metric vs best baseline", "Validation",
                            "Verdict", "Report"]
    for c in D["cards"]:
        S = c["summary"]
        assert all(S[k] for k in ("measures", "method", "data", "metric", "validation", "verdict")), c["id"]
        assert c["verdict"] in ("Passed", "Failed", "Not testable", "Exploratory", "Pending") and S["verdict"] == c["verdict"]
        assert c["verdict_line"] and c["what"]["scout"] and c["what"]["analyst"] and c["how"] and c["why"] and c["results"]["text"]
        assert c["players"]["scout"] and c["players"]["read"] and c["players"]["not_say"] and c["limits"]["text"]
        assert c["report_href"].startswith("/report#") and c["card_href"] == f"/models#m-{c['id']}"
        for x in (c["what"]["scout"], *c["players"]["scout"], c["verdict_line"]):        # Scout view: no formulas, no HTML
            assert "<sub>" not in x and "<sup>" not in x and "σ(" not in x
    assert sum(1 for c in D["cards"] if c["results"].get("chart")) >= 12
    assert D["how_we_test"]["plain"] and D["how_we_test"]["technical"]
    G = [g["term"] for g in D["glossary"]]
    for t in ("Log loss", "Calibration error (ECE)", "AUC", "RMSE", "MAE", "Spearman correlation", "Reliability (split-half, Spearman–Brown)",
              "First-stage F", "90% likely range", "Pre-registration", "Keep rule", "Turnover cost", "Per 90"):
        assert t in G, t
    txt = json.dumps(D, ensure_ascii=False)
    assert "lo90" not in json.dumps(D["glossary"]) and "hi90" not in json.dumps(D["glossary"])
    for s in ("ECE ≤ baseline ECE + 0.002", "0.316", "0.226", "Senesi", "Wharton", "Bruno Fernandes", "50 saved matches", "PSxG v2 test",
              "Crystal Palace, Leeds, Nottingham Forest: no winger; Hull, Ipswich, Newcastle: no attacking midfielder",
              "about as good as assuming his minutes stay the same", "post-hoc"):
        assert s in txt, s


def test_model_results_numbers_reread():
    from core import agg_value, fmt_value, get_field, load_any
    D = json.loads(MR.read_text(encoding="utf-8"))
    assert len(D["provenance"]) >= 250
    cache = {}
    for n in D["provenance"]:
        src = cache.setdefault(n["src"], load_any(ROOT / n["src"]))
        if n["kind"] == "read":
            val = get_field(src, n["field"].split(" (x ")[0])
            if n["fmt"] not in ("s", "sha12") and isinstance(val, str):
                val = float(val.replace(",", ""))
            if n["scale"] != 1.0:
                val = float(val) * n["scale"]
        elif n["kind"] == "agg":
            val = agg_value(src, n["col"], n["func"], n["where"], n["path"])
        elif n["kind"] == "regex":
            m = re.search(n["pattern"], str(get_field(src, n["field0"])))
            val = m.group(n["group"]).replace(",", "")
            val = val if n["fmt"] == "s" else float(val)
        else:
            continue
        assert fmt_value(val, n["fmt"]) == n["text"], n


def test_model_card_examples():
    """the named examples are the ones asked for and read from their files"""
    D = {c["id"]: c for c in json.loads(MR.read_text(encoding="utf-8"))["cards"]}
    R = json.loads((ROOT / "data" / "model" / "pv_v1_2" / "report.json").read_text(encoding="utf-8"))["named"]
    pal = next(x for x in R if x["player_name"] == "Cole Palmer" and x["season"] == "2025-26")
    assert f"from {pal['v11_per90']:.3f} to {pal['v12_per90']:.3f}" in D["pv"]["players"]["scout"][0]
    assert "Bruno Fernandes" in D["risk"]["players"]["scout"][0] and "Wharton" in D["club_value"]["players"]["scout"][0]
    assert "Senesi" in D["par"]["players"]["scout"][0] and "he has since left Bournemouth" in D["par"]["players"]["analyst"][0]
    cv = pd.read_parquet(APP / "data" / "club_value" / "amendment2" / "club_value.parquet")
    w = cv[(cv.player_id == 430774) & (cv.team_id != 162) & ~cv.formation_gap.astype(bool)].sort_values("club_points")
    assert f"most at {w.iloc[-1].team} ({w.iloc[-1].club_points:.1f}" in D["club_value"]["players"]["scout"][0]


def test_report_links_back_to_cards():
    rep = ROOT / "reports" / "technical_report" / "technical_report.html"
    if not rep.exists():
        pytest.skip("report not built")
    h = rep.read_text(encoding="utf-8")
    for c in json.loads(MR.read_text(encoding="utf-8"))["cards"]:
        assert f'id="{c["report_href"].split("#")[1]}"' in h, c["id"]
        assert f'href="{c["card_href"]}"' in h, c["id"]


# ---------------------------------------------------------------------------------------------- C: About
def test_about_page_content():
    js = (APP / "web" / "js" / "pages" / "about.js").read_text(encoding="utf-8")
    for s in ("WhoScored", "collected by hand", "Nothing was scraped", "Ashwin Ramaseshan", "SOURCE_FOOTER", "mailto:ashwin.ramases@gmail.com",
              "Estimated values: FootballTransfers (ETV)", "Estimated wages: Salary Sport", "value date",
              "They cannot tell you", "They can tell you", "show("):                           # v5: footer and contact replace the placeholders
        assert s in js, s
    for s in ("[DATA SOURCE & LICENCE]", "[CONTACT]", "[TOOLS/ASSISTANCE DISCLOSURE]"):
        assert s not in js, s


# ---------------------------------------------------------------------------------------------- D: market data
def test_rate_is_a_user_setting():
    C = json.loads((ROOT / "config" / "bargains.json").read_text(encoding="utf-8"))
    U = C["user_settings"]
    assert U["eur_to_gbp"] == 0.835 and U["rate_date"] == "2026-12-01" and "user" in U["note"]
    import hashlib
    import bargains
    assert hashlib.sha256(bargains.canon(C["rules"])).hexdigest() == C["settings_sha256"]      # the rate is outside the settings hash


@market
def test_market_check_blanks_allowed_and_contract_warning():
    import market_check
    R = market_check.validate(CSV, today=dt.date(2026, 12, 7))
    assert R["errors"] == [], R["errors"][:3]
    W = [w for w in R["warnings"] if "contract date out of date" in str(w)]
    assert len(W) == 1 and "2026-06-30" in str(W[0])


@market
def test_moved_player_flags():
    import market_flags
    F = pd.read_csv(FLAGS)
    S = pd.read_csv(CSV)
    moved = S[S.notes.fillna("").str.contains("lists him at|no current club", regex=True)]
    assert set(moved.player_id) <= set(F.player_id)
    for r in F[F.player_id.isin(moved.player_id)].itertuples():
        if r.minutes_2026_27_r1_10 > 0:
            assert market_flags.KEEP in r.flags and not r.exclude_from_lists
        else:
            assert market_flags.LEFT in r.flags and r.exclude_from_lists
    sen = F[F.player_id == 328330].iloc[0]
    assert market_flags.CONTRACT in sen["flags"]
    assert pd.read_csv(CSV).equals(S)                                       # the user's CSV is never changed


@market
def test_left_pl_excluded_from_lists_but_card_kept(client):
    F = pd.read_csv(FLAGS)
    left = set(F[F.exclude_from_lists.astype(bool)].player_id)
    assert left
    B = client.get("/api/v3/bargains").json()
    assert not {r["player_id"] for r in B["rows"]} & left and B["n_left_pl"] == len(left)
    T = client.get("/api/transfer-room?season=2025-26")
    if T.status_code == 200 and "rows" in T.json():
        import v3
        assert not {r["player_id"] for r in v3.transfer_rows(T.json())} & left
    P = client.get("/api/v3/player/108226").json()                          # Salah: left the Premier League
    assert P.get("status_flag") and "no 2026-27 minutes" in json.dumps(P.get("status_flag")).lower()   # v3.3 (K5) wording


@market
def test_market_labels(client):
    import v3
    s = v3.market(328330)
    assert s["value_text"].startswith("Estimated value (FootballTransfers): £") and "contract date out of date" in s["contract_text"]
    assert "free agent" not in json.dumps(s).lower() or "not as a free agent" in json.dumps(s).lower()
    B = json.loads(BARG.read_text(encoding="utf-8"))
    nov = next(int(p) for p in v3.v3().pool.player_id if "market_value_gbp" not in B["players"].get(str(int(p)), {}))
    m = v3.market(nov)
    assert m["value_text"] == "Value not available" and "£0" not in m["scout"]
    assert re.search(r"£\d+\.\dm", s["value_text"])
    B = client.get("/api/v3/bargains").json()
    assert B["young_note"] == ("FootballTransfers estimates tend to value young players highly, so young players are less likely to show as bargains.")
    assert B["sources"]["value"].startswith("Estimated value (FootballTransfers), ") and B["sources"]["wage"].startswith("Estimated wage (Salary Sport), ")
    for f in ("app/v3.py", "app/web/js/pages/transfer_room.js", "app/web/js/pages/player.js", "app/web/js/pages/hub.js", "app/web/js/pages/cards.js"):
        t = (ROOT / f).read_text(encoding="utf-8")
        t = t.replace("never 'market value' without its source", "")        # the rule itself, in a docstring
        for m_ in re.finditer(r"[\"'`][^\"'`]*\b[Mm]arket value\b[^\"'`]*[\"'`]", t):
            assert "FootballTransfers" in m_.group(0) or "market_value" in m_.group(0) or "Market values, contracts" in m_.group(0), (f, m_.group(0))


@market
def test_stories_v32(client):
    S = {s["id"]: s for s in client.get("/api/v3/hub").json()["stories"]}
    assert S["departure"]["title"].startswith("2025-26: ") and "he has since left Bournemouth" in S["departure"]["scout"]
    assert S["turnovers"]["analyst"]["player_id"] == 430774
    assert S["bargain"]["analyst"]["player_id"] != 430774 and "FootballTransfers" in S["bargain"]["scout"]
    import v3
    ms = v3.minutes_summary()
    assert "about as good as assuming his minutes stay the same" in json.dumps(ms, ensure_ascii=False)
    for s in S.values():
        assert not s["href"].startswith("#")


# ---------------------------------------------------------------------------------------------- E: report citations
def test_report_citations():
    import content1
    src = "".join((ROOT / "src" / "report" / f).read_text(encoding="utf-8") for f in ("content1.py", "content3.py", "content5.py"))
    assert src.count("+ CN +") == 0
    for k in ("decroos2019", "robberechts2020", "dinsdale2022"):
        assert k in content1.REFS
    assert "https://doi.org/10.1145/3292500.3330758" in content1.REFS["decroos2019"]["full"]
    assert "arXiv:2201.11533" in content1.REFS["dinsdale2022"]["full"]
    rep = ROOT / "docs" / "technical_report.md"
    if rep.exists():
        md = rep.read_text(encoding="utf-8")
        for s in ("Action-value frameworks rate players by summing the value of each on-ball action in context (Decroos et al., 2019); whether such "
                  "ratings carry over when a player changes club has been tested far less often (Dinsdale & Gallagher, 2022).",
                  "Modern xG models are probabilistic classifiers of shot outcomes trained on features such as shot location, body part and game "
                  "situation (Robberechts & Davis, 2020; Decroos et al., 2019).",
                  "Published forecasts of how a player will perform after a transfer are few; Dinsdale & Gallagher (2022) is the closest earlier work, "
                  "using a personalised neural network to simulate a player's output at any chosen club.",
                  "The event data are subject to WhoScored's Terms of Use (WhoScored's Terms of Use, available on whoscored.com, checked 10 December 2026); value and wage estimates are subject to the terms of "
                  "FootballTransfers and Salary Sport.", "[CITATION NEEDED]"):
            if s == "[CITATION NEEDED]":
                assert s not in md
            else:
                assert " ".join(s.split()) in " ".join(md.split()), s[:60]
        assert "is not used to rank centre-backs" in md


# ---------------------------------------------------------------------------------------------- F: browser results
def test_browser_checks():
    f = ROOT / "reports" / "app_screens" / "v3_2" / "checks.json"
    if not f.exists():
        pytest.skip("run python app/screens_v32.py")
    R = json.loads(f.read_text(encoding="utf-8"))
    assert R["n_failed"] == 0, list(R["failed"])[:5]
    assert R["external_requests"] == []
    assert R["models_default_view"] == "analyst" and R["models_session_view_after_reload"] == "scout"
    assert R["n_checks"] >= 88
