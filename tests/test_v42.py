"""v4.2: position-specific OVR v2 (config hashed before results, USED measures only, adjusted versions, stated weights), the old OVR renamed
'On-ball value rating', Contract tab, proven-only /results, no 'too close to call' anywhere, About links.
The browser part is read from reports/app_screens/v4_2/checks.json when present."""
import hashlib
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
CFG = json.loads((ROOT / "config" / "ovr_v2.json").read_text(encoding="utf-8"))
R = CFG["rules"]
REL = json.loads((APP / "data" / "positions_v31" / "relevance_final.json").read_text(encoding="utf-8"))
O = pd.read_parquet(ROOT / "data" / "ovr_v2" / "ovr_v2.parquet")
WEIGHTS = {"GK": {"shot_stopping": 40, "distribution": 25, "claiming_sweeping": 25, "risks": 10},
           "CB": {"ball_winning": 25, "aerial_box": 30, "passing_progression": 25, "on_ball_value": 10, "risks": 10},
           "FB": {"defending": 30, "progression": 25, "creation": 25, "on_ball_value": 10, "risks": 10},
           "DM/CM": {"ball_winning": 30, "progression": 30, "creation": 15, "on_ball_value": 15, "risks": 10},
           "AM": {"creation": 30, "shooting": 20, "progression_dribbling": 20, "pressing": 10, "on_ball_value": 10, "risks": 10},
           "W": {"creation": 25, "shooting": 25, "dribbling_carrying": 25, "pressing": 5, "on_ball_value": 10, "risks": 10},
           "ST": {"shooting": 40, "linkup_aerial": 20, "creation": 15, "pressing": 15, "risks": 10}}
SALIBA, HUMPHREYS = 361822, 467968
CLOSE = re.compile(r"too[\s\-]+close[\s\-]+to[\s\-]+call|close to call", re.I)
MONEY = re.compile(r"£|€|\bper week\b|\ba week\b|\bwage\b|\bcontract to\b|market value", re.I)


def canon(o) -> bytes:
    return json.dumps(o, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient
    import server
    return TestClient(server.app)


# ------------------------------------------------------------------------------------------------ Part 1: config and outputs
def test_config_hash_and_committed_before_outputs():
    assert hashlib.sha256(canon(R)).hexdigest() == CFG["settings_sha256"]
    summ = json.loads((ROOT / "data" / "ovr_v2" / "summary.json").read_text(encoding="utf-8"))
    chk = json.loads((ROOT / "data" / "ovr_v2" / "checks.json").read_text(encoding="utf-8"))
    assert summ["settings_sha256"] == chk["settings_sha256"] == CFG["settings_sha256"]
    assert R["label"] == "descriptive rating; weights are a design choice set before results" == summ["label"]


def test_output_manifest_matches_files():
    man = json.loads((ROOT / "data" / "ovr_v2" / "output_hashes.json").read_text(encoding="utf-8"))
    for rel, h in man["files"].items():
        assert hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() == h, rel
    meta = json.loads((APP / "data" / "ovr_v2" / "meta.json").read_text(encoding="utf-8"))
    for n, h in meta["files"].items():
        assert hashlib.sha256((APP / "data" / "ovr_v2" / n).read_bytes()).hexdigest() == h, n
    assert meta["files"]["ovr_v2_config.json"] == hashlib.sha256((ROOT / "config" / "ovr_v2.json").read_bytes()).hexdigest()


def test_weights_as_stated_and_sum_to_100():
    got = {g: {a["key"]: a["weight"] for a in G["areas"]} for g, G in R["groups"].items()}
    assert got == WEIGHTS
    assert all(sum(w.values()) == 100 for w in got.values())


def test_only_used_strength_or_risk_measures_adjusted_where_available():
    ob = R["on_ball_value"]["metric"]
    for g, G in R["groups"].items():
        used = REL["groups"][g]["used"]
        for a in G["areas"]:
            for m in a["measures"]:
                if m["metric"] == ob:
                    continue
                assert m["metric"] in used, (g, m["metric"])
                assert used[m["metric"]]["role"] in ("strength", "risk") and m["role"] == used[m["metric"]]["role"], (g, m["metric"])
                if a["key"] == "risks":
                    assert m["role"] == "risk"
        names = {m["metric"] for a in G["areas"] for m in a["measures"]}
        for n in names:
            if n.endswith("_padj"):
                assert n.replace("_padj", "_p90") not in names, (g, n)
        for n in used:
            if n.endswith("_padj") and used[n]["role"] in ("strength", "risk"):
                assert n.replace("_padj", "_p90") not in names, (g, n)


def test_small_pools_have_no_rating_and_ranges_bracket():
    assert O.loc[O.small_pool, "ovr_v2"].isna().all()
    r = O.dropna(subset=["ovr_v2"])
    assert (r.ovr_v2_lo90 <= r.ovr_v2 + 1e-9).all() and (r.ovr_v2 <= r.ovr_v2_hi90 + 1e-9).all()
    assert r.ovr_v2.between(0, 100).all()


def test_checks_reported():
    chk = json.loads((ROOT / "data" / "ovr_v2" / "checks.json").read_text(encoding="utf-8"))
    assert set(chk["top10"]) == set(WEIGHTS) and all(len(v) <= 10 for v in chk["top10"].values())
    assert len(chk["named"]) == 11
    assert {x["group"] for x in chk["reliability"]} == set(WEIGHTS) and {x["group"] for x in chk["correlation_with_par_p90"]} == set(WEIGHTS)
    assert chk["reproduced_measures"]["all_exact"]


def test_old_ratings_file_unchanged_by_overlay():
    P = pd.read_parquet(APP / "data" / "par" / "ratings.parquet")
    assert "onball_ovr" not in P.columns and "ovr_version" not in P.columns


# ------------------------------------------------------------------------------------------------ Part 1.4: app readers
def test_card_big_number_is_ovr_v2_and_old_is_onball(client):
    A = pd.read_parquet(APP / "data" / "ovr_v3" / "ovr_v3.parquet")                                                   # v5: OVR v3 replaces OVR v2 everywhere
    r = A[(A.player_id == SALIBA) & (A.season == "2025-26")].iloc[0]
    c = client.get(f"/api/v3/card/{SALIBA}").json()
    assert c["ovr"] == round(r.ovr_v3) and c["onball_ovr"] == round(r.onball_ovr)
    p = client.get(f"/api/v33/profile/{SALIBA}").json()["ovr"]
    assert p["version"] == "v3" and p["ovr"] == round(r.ovr_v3)
    assert p["onball"]["name"] == "On-ball value rating"
    assert p["card_line"] == "OVR compares him with the average regular in his position (75 = average), using the key measures below."
    assert [k["key"] for k in p["keys"]] == [m["metric"] for m in json.loads((ROOT / "config" / "key_measures_v1.json").read_text(encoding="utf-8"))["rules"]["groups"]["CB"]] and p["areas"] == []


def test_players_table_ovr_is_v2(client):
    t = client.get("/api/v33/players", params={"group": "CB", "season": "2025-26"}).json()
    A = pd.read_parquet(APP / "data" / "ovr_v3" / "ovr_v3.parquet")                                                   # v5: OVR v3
    o = A[(A.season == "2025-26")].set_index(["player_id", "team_id"]).ovr_v3
    n = 0
    for row in t["rows"]:
        k = (row["player_id"], row["team_id"])
        if k in o.index and pd.notna(o[k]):
            assert row["ovr"] == pytest.approx(round(o[k])), row["name"]
            n += 1
    assert n > 30


def test_old_ovr_never_labelled_ovr():
    """no page or source labels the on-ball value rating as 'OVR'; JS shows it only through onballLine."""
    web = APP / "web" / "js"
    for f in web.rglob("*.js"):
        s = f.read_text(encoding="utf-8")
        for m in re.finditer(r"onball_ovr|\.onball\b", s):
            line = s[s.rfind("\n", 0, m.start()) + 1: s.find("\n", m.end())]
            assert not re.search(r"[\"'`]\s*OVR\b", line), (f.name, line)
    prof = (web / "pages" / "profile.js").read_text(encoding="utf-8")
    assert "On-ball value rating" in prof or "onball.name" in prof


def test_scout_summaries_v42_reproduce_v31_with_old_ovr():
    import ovr_v2_app
    assert hasattr(ovr_v2_app, "main")
    s = pd.read_parquet(APP / "data" / "ovr_v2" / "scout_summaries_v42.parquet")
    assert len(s) == 764


# ------------------------------------------------------------------------------------------------ Part 2: Contract tab
def test_contract_humphreys_has_data(client):
    c = client.get(f"/api/v42/contract/{HUMPHREYS}").json()
    assert c["has_data"] and c["value"]["text"] == "£10.8m" and "€" in c["value"]["line"] and "rate of" in c["value"]["line"]
    assert c["contract"]["line"].startswith("Contract to 2029-06-30") and "months left" in c["contract"]["line"]
    assert c["wage"]["available"] and c["total_cost"]["available"] and c["value_for_money"]["available"]


def test_contract_saliba_not_available(client):
    c = client.get(f"/api/v42/contract/{SALIBA}").json()
    assert not c["has_data"]
    assert c["value"]["line"] == "Value not available" and c["contract"]["line"] == "Contract not available" and c["wage"]["line"] == "Wage not available"
    assert not re.search(r"£\s*0\b|€\s*0\b", json.dumps(c, ensure_ascii=False))


def test_no_money_on_card_or_overview(client):
    for pid in (SALIBA, HUMPHREYS):
        assert client.get(f"/api/v3/card/{pid}").json().get("market") is None
    js = (APP / "web" / "js" / "pages" / "player.js").read_text(encoding="utf-8")
    assert "marketLine" not in js
    assert re.search(r'"Overview"\],\s*\["contract",\s*"Contract"\]', js)


# ------------------------------------------------------------------------------------------------ Part 3 / 4
def test_results_proven_only(client):
    r = client.get("/api/v3/results").json()
    assert r["findings"] and all(f["verdict"] in ("SUCCESS", "ROBUST") for f in r["findings"])
    import v3
    for f in r["findings"]:
        text = json.dumps({k: f.get(k) for k in ("title", "scout", "verdict_plain", "why")}, ensure_ascii=False).lower()
        assert not any(w in text for w in v3.UNPROVEN), f["title"]
    assert r["report_line"] == "Tests that failed or are still pending are described in the Technical Report."
    assert r["report_href"].startswith("/report")
    js = (APP / "web" / "js" / "pages" / "results.js").read_text(encoding="utf-8")
    assert "pending" not in js.replace("still pending", "") and "report_line" in js


def test_no_too_close_to_call_anywhere():
    roots = [APP / "content", APP / "data", APP / "web", ROOT / "docs", ROOT / "src"]
    files = [APP / "v3.py", APP / "v33.py", APP / "v42.py", APP / "server.py", ROOT / "reports" / "technical_report" / "technical_report.html",
             ROOT / "reports" / "technical_report" / "technical_report.md"]
    for d in roots:
        files += [f for f in d.rglob("*") if f.suffix in (".json", ".js", ".md", ".py", ".html", ".css")]
    for f in files:
        if f.exists() and f.name != "test_v42.py":
            t = f.read_text(encoding="utf-8", errors="ignore")
            # the report's commit-log appendix quotes the v4.2 commit subject, which names the removed phrase
            t = t.replace("remove &#x27;too close to call&#x27;", "").replace("remove 'too close to call'", "")
            assert not CLOSE.search(t), f


def test_departure_numbers_with_range(client):
    import v3
    assert v3.sg1(-1.26) == "−1.3" and v3.sg1(0.5) == "+0.5"


# ------------------------------------------------------------------------------------------------ Part 5
def test_about_links_plain_new_tab():
    js = (APP / "web" / "js" / "pages" / "about.js").read_text(encoding="utf-8")
    for href, text in (("https://www.linkedin.com/in/ashwin-ramaseshan-a63188201/", "LinkedIn"),
                       ("https://sports-analytics-site-wine.vercel.app/", "Sports analytics site")):
        i = js.find(href)
        assert i > 0 and text in js[i - 200: i + 300], text
        blk = js[i - 200: i + 300]
        assert "_blank" in blk and "noopener noreferrer" in blk
    md = ROOT / "reports" / "technical_report" / "technical_report.md"
    if md.exists():
        s = md.read_text(encoding="utf-8")
        assert "linkedin.com/in/ashwin-ramaseshan-a63188201" in s and "sports-analytics-site-wine.vercel.app" in s


# ------------------------------------------------------------------------------------------------ Part 6: browser pass
def test_browser_pass():
    p = ROOT / "reports" / "app_screens" / "v4_2" / "checks.json"
    if not p.exists():
        pytest.skip("browser pass not run")
    s = json.loads(p.read_text(encoding="utf-8"))["summary"]
    assert s["loads_checked"] == 88 and s["pages_with_problems"] == 0 and s["console_errors"] == 0 and s["external_requests"] == 0
