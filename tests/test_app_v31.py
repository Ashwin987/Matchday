"""App v3.1: homepage routing; Model Results (17 cards, glossary, every number re-read from its source); About; no 'Waiting on fresh data'
panel; every rendered sentence of every 900-minute player uses only his group's used metrics; no turnover story for centre-backs or
goalkeepers; story premises; headless-browser checks (no console errors, no external requests, no raw field names, keyboard)."""
import json
import re
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "app"
sys.path.insert(0, str(APP))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src" / "report"))
built = pytest.mark.skipif(not (APP / "data" / "positions_v31" / "relevance_final.json").exists(), reason="v3.1 data not exported")
MR = APP / "content" / "model_results_v31.json"
ORDER = ["xg", "xpass", "pv", "psxg_xduel", "style", "roles", "positions", "relevance", "risk", "turnover_danger", "transitions", "promising",
         "m0", "system_fit", "par", "club_value", "gems"]
GLOSSARY = ["Log loss", "Calibration error (ECE)", "AUC", "RMSE", "MAE", "R²", "Percentile", "Reliability (split-half)", "90% interval",
            "95% confidence interval", "Bootstrap", "Permutation importance", "First-stage F", "Pre-registration", "Keep rule", "Per 90", "Turnover cost"]


@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient
    import server
    return TestClient(server.app)


# ---------------------------------------------------------------------------------------------- 1 homepage and routing
def test_root_is_homepage_and_logo_links_home(client):
    r = client.get("/", headers={"Accept": "text/html"})
    assert r.status_code == 200 and "text/html" in r.headers["content-type"]
    assert re.search(r'<a class="logo" href="/"', r.text)
    for p in ("/hub", "/about", "/models"):                         # v3.2: page paths always serve the app (tests/test_app_v32.py has the full set)
        assert "text/html" in client.get(p).headers["content-type"]
    assert "models" in client.get("/api/models").json()


def test_nav_order_and_footer():
    html = (APP / "web" / "index.html").read_text(encoding="utf-8")
    nav = re.search(r'id="modes-nav".*?</nav>', html, re.S).group(0)
    assert re.findall(r">([A-Z ]+)</a>", nav) == ["HUB", "PLAYERS", "CLUBS", "TRANSFER ROOM", "SET PIECES", "RESULTS", "MODELS", "ABOUT"]   # v6.2: SET PIECES added
    foot = re.search(r'<footer class="foot">.*?</footer>', html, re.S).group(0)
    assert [t for t in re.findall(r">([^<]+)</a>", foot)] == ["Methods", "Results", "Models", "About", "Technical report"]   # v5: Methods added


def test_waiting_panel_removed():
    for f in list((APP / "web").rglob("*.js")) + [APP / "v3.py", APP / "web" / "index.html"]:
        assert "Waiting on fresh data" not in f.read_text(encoding="utf-8"), f
    res = (APP / "web" / "js" / "pages" / "results.js").read_text(encoding="utf-8")
    assert "report_line" in res                                     # v4.2: replaced by the Technical Report line
    assert "Tests that failed or are still pending are described in the Technical Report." in (APP / "v3.py").read_text(encoding="utf-8")


# ---------------------------------------------------------------------------------------------- 6 Model Results
@built
def test_model_results_cards(client):
    # v3.2: the API now serves the v3.2 cards (tests/test_app_v32.py); the v3.1 card file is still checked here
    D = json.loads(MR.read_text(encoding="utf-8"))
    D["matrix"] = client.get("/api/v3/models").json()["matrix"]
    assert [c["id"] for c in D["cards"]] == ORDER
    for c in D["cards"]:
        assert set(c["sections"]) == {"what", "how", "why", "well", "trust", "limits"}, c["id"]
        for s in c["sections"].values():
            assert s["scout"] and s["analyst"]
        assert c["report_href"].startswith("/report#")
    assert [g["term"] for g in D["glossary"]] == GLOSSARY
    for g in D["glossary"]:
        assert g["plain"] and g["technical"] and g["good"]
    rep = ROOT / "reports" / "technical_report" / "technical_report.html"
    if rep.exists():
        h = rep.read_text(encoding="utf-8")
        for c in D["cards"]:
            assert f'id="{c["report_href"].split("#")[1]}"' in h, c["id"]
    S = json.loads((ROOT / "data" / "positions" / "summary.json").read_text(encoding="utf-8"))
    for g in D["matrix"]["groups"]:
        assert (g["n_used"], g["n_noisy"], g["n_not_relevant"]) == (S["counts"][g["group"]]["used"], S["counts"][g["group"]]["noisy"],
                                                                     S["counts"][g["group"]]["not_relevant"])


@built
def test_model_results_numbers_reread():
    """every number on the Model Results page is re-read from its source file and matches the printed text."""
    from core import agg_value, fmt_value, get_field, load_any
    D = json.loads(MR.read_text(encoding="utf-8"))
    assert len(D["provenance"]) >= 80
    cache = {}
    for n in D["provenance"]:
        src = cache.setdefault(n["src"], load_any(ROOT / n["src"]))
        if n["kind"] == "read":
            val = get_field(src, n["field"])
            if n["fmt"] not in ("s", "sha12") and isinstance(val, str):
                val = float(val.replace(",", ""))
        elif n["kind"] == "agg":
            val = agg_value(src, n["col"], n["func"], n["where"], n["path"])
        elif n["kind"] == "regex":
            m = re.search(n["pattern"], str(get_field(src, n["field0"])))
            val = m.group(n["group"]).replace(",", "")
            val = val if n["fmt"] == "s" else float(val)
        else:
            continue
        assert fmt_value(val, n["fmt"]) == n["text"], n
    text = json.dumps(D["cards"], ensure_ascii=False)
    for n in D["provenance"]:
        assert n["text"] in text


# ---------------------------------------------------------------------------------------------- 7 About
@built
def test_about(client):
    A = client.get("/api/v3/about").json()
    M = pd.read_parquet(APP / "data" / "matches.parquet", columns=["season"])
    assert A["n_matches"] == len(M) and set(A["by_season"]) == {"2024-25", "2025-26", "2026-27"}
    assert A["updated"] == subprocess.run(["git", "log", "-1", "--format=%cs"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    js = (APP / "web" / "js" / "pages" / "about.js").read_text(encoding="utf-8")
    # v3.2 (Part C): credits are FootballTransfers (ETV) and Salary Sport; v5: source footer, mailto contact and project title replace the
    # placeholders, and the tools line is removed
    for s in ("SOURCE_FOOTER", "mailto:ashwin.ramases@gmail.com",
              "Ramaseshan, A. (2026). ", "Technical Report: Matchday: Player Value and System Fit in the Premier League", "Ashwin Ramaseshan",
              "FootballTransfers (ETV)", "Salary Sport"):
        assert s in js, s
    for s in ("[DATA SOURCE & LICENCE]", "[CONTACT]", "[TOOLS/ASSISTANCE DISCLOSURE]", "[project title]", "Tools and assistance"):
        assert s not in js, s
    for href in ('"/hub"', '"/player"', '"/clubs"', '"/transfer"', '"/results"', '"/models"', 'href: "/report"'):
        assert href in js, href


# ---------------------------------------------------------------------------------------------- 9.6 sentence scan
def _phrases():
    import position_relevance as pr
    return pr.RISK_PHRASE, pr.RISK_TAG


OLD = ["loses the ball often", "his mistakes cost a lot of value", "turns the ball over"]


def _texts(o):
    if isinstance(o, str):
        yield o
    elif isinstance(o, dict):
        for k, v in o.items():
            if k not in ("analyst", "technical_name", "key", "metric", "photo"):
                yield from _texts(v)
    elif isinstance(o, list):
        for v in o:
            yield from _texts(v)


@built
def test_sentence_scan_every_900_minute_player(client):
    """every Scout sentence (player page, card, risks, summaries) of every 900-minute player-season mentions only risk measures USED for his
    group; the old raw-turnover wording is gone; centre-backs and goalkeepers never get a turnovers sentence."""
    phrase, _ = _phrases()
    F = json.loads((APP / "data" / "positions_v31" / "relevance_final.json").read_text(encoding="utf-8"))
    U = pd.read_parquet(APP / "data" / "positions_v31" / "unit_metrics_v31.parquet")
    U = U[U.peer & U.season.isin(["2025-26", "2024-25"])]
    checked, bad = 0, []
    for (season, pid), r in U.groupby(["season", "player_id"]).first().iterrows():
        g = r.group
        used = set(F["groups"][g]["used"])
        P = client.get(f"/api/v3/player/{int(pid)}?season={season}&view=scout").json()
        if P.get("group") and P["group"] != g:
            continue                                                       # two clubs in a season: the page shows his main unit
        txt = " ".join(_texts({k: P.get(k) for k in ("sections", "card")})).lower()
        for m, ph in phrase.items():
            if m not in used and ph.lower() in txt:
                bad.append((season, int(pid), g, m))
        for o in OLD:
            if o in txt:
                bad.append((season, int(pid), g, o))
        if g in ("CB", "GK") and re.search(r"loses the ball|turns? the ball over|turnovers", txt):
            bad.append((season, int(pid), g, "raw turnover wording"))
        checked += 1
    assert checked >= 600, checked
    assert not bad, bad[:10]


@built
def test_story_premises():
    """each story's premise holds in the data: risk vs reward (not CB/GK, a turnover-cost or promising risk metric used for his group,
    percentiles over the config's thresholds, highest PAR among qualifiers); club dependency (highest top-player share); Transfer Room (top gem)."""
    S = json.loads((APP / "data" / "positions_v31" / "story_picks.json").read_text(encoding="utf-8"))
    rule = json.loads((ROOT / "config" / "position_relevance.json").read_text(encoding="utf-8"))["rules"]["stories"]["risk_reward"]
    tc_min, g_min = (float(x) for x in re.findall(r"percentile >= (\d+)", rule))
    F = json.loads((APP / "data" / "positions_v31" / "relevance_final.json").read_text(encoding="utf-8"))
    rr = S["risk_reward"]
    assert rr["group"] not in ("CB", "GK")
    risk_used = [m for m, d in F["groups"][rr["group"]]["used"].items() if d["role"] == "risk"]
    assert any(m.startswith("turnover_cost") or m.startswith("promising") for m in risk_used)
    assert rr["turnover_cost_p90_pct"] >= tc_min and rr["gains_p90_pct"] >= g_min
    assert rr["PAR"] == max(c["PAR"] for c in rr["candidates"])
    assert all(c["group"] not in ("CB", "GK") for c in rr["candidates"])
    U = pd.read_parquet(APP / "data" / "positions_v31" / "unit_metrics_v31.parquet")
    u = U[(U.season == "2025-26") & (U.player_id == rr["player_id"]) & (U.team_id == rr["team_id"])].iloc[0]
    assert abs(u.turnover_cost_p90_pct - rr["turnover_cost_p90_pct"]) < 1e-6 and abs(u.gains_p90_pct - rr["gains_p90_pct"]) < 1e-6
    dep = S["club_dependency"]
    assert abs(dep["dependency"] - dep["mvp_par"] / dep["par_positive_sum"]) < 1e-9 and dep["dependency"] > dep["runner_up"]["dependency"]
    tr = S["transfer_room"]
    assert tr["kind"] in ("hidden_gem", "bargain") and (tr["kind"] != "hidden_gem" or tr["rank_overall"] == 1)


@built
def test_turnover_cost_rank_correlation_reported():
    S = json.loads((ROOT / "data" / "positions" / "summary.json").read_text(encoding="utf-8"))
    r = S["rank_correlation_turnover_cost_vs_count"]
    assert -1 <= r["all_peers"] <= 1 and r["n"] > 300


# ---------------------------------------------------------------------------------------------- browser
def test_browser_checks_v31():
    f = ROOT / "reports" / "app_screens" / "v3_1" / "checks.json"
    if not f.exists():
        pytest.skip("run python app/screens_v31.py")
    R = json.loads(f.read_text(encoding="utf-8"))
    assert not R["external_requests"]
    for k, v in R["pages"].items():
        assert not v["console_errors"] and not v["failed_requests"] and not v["load_error"], (k, v)
        assert not v["raw_fields"], (k, v["raw_context"])
        assert not v["stray"], (k, v["stray"])
    for k, v in R["keyboard"]["tabs"].items():
        assert v or k == "models_tab_current", k
    assert R["keyboard"]["tabs"]["models_tab_current"] == "MODELS" and R["keyboard"]["tabs"]["logo_href"] == "/"
    assert all(R["keyboard"]["menu_390"].values())
    assert R["report"]["default_theme"] == "paper" and R["report"]["after_toggle"] == "dark"
    sim = R["simulator"]
    assert sim["bruno_hull|scout|1440"]["formation_gap"] and not sim["bruno_leeds|scout|1440"]["formation_gap"]
    for p in ("raya", "gabriel", "robertson", "rice", "bruno", "saka", "haaland"):
        assert f"reports/app_screens/v3_1/positions_{p}.png" in R["screenshots"]
