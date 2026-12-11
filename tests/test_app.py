"""App v1: every API endpoint (read-only), local-only binding, no external requests, front-end assets, export hashes."""
import json
import re
import socket
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "app"
sys.path.insert(0, str(APP))
sys.path.insert(0, str(ROOT / "src"))
built = pytest.mark.skipif(not (APP / "data" / "meta.json").exists(), reason="app data not exported")


@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient
    import server
    return TestClient(server.app)


@pytest.fixture(autouse=True)
def no_external_network(monkeypatch):
    """Any socket connection to a non-loopback address fails the test."""
    real = socket.socket.connect

    def guard(self, addr):
        host = addr[0] if isinstance(addr, tuple) else addr
        if host not in ("127.0.0.1", "localhost", "::1", "testserver"):
            raise AssertionError(f"external connection attempted: {addr}")
        return real(self, addr)
    monkeypatch.setattr(socket.socket, "connect", guard)


def ids(client, name):
    r = client.get("/api/players", params={"search": name}).json()["results"]
    return r[0]["player_id"]


@built
def test_findings(client):
    F = client.get("/api/findings").json()
    assert F["answer"] and len(F["cards"]) == 8
    allowed = {"SUCCESS", "FAILURE", "NOT TESTABLE", "EXPLORATORY", "DESCRIPTIVE"}
    assert all(c["verdict"] in allowed for c in F["cards"])
    tests = {p["test"] for p in F["pending"]}
    assert any("H-D" in t for t in tests) and any("H-C" in t for t in tests) and any("H-A2" in t for t in tests)
    assert F["confirmatory_scored"] == []


@built
def test_teams(client):
    T = client.get("/api/teams").json()["teams"]
    assert len([t for t in T if t["current"]]) == 20
    tid = next(t["team_id"] for t in T if t["team"] == "Arsenal")
    D = client.get(f"/api/teams/{tid}", params={"season": "2025-26"}).json()
    assert D["team"] == "Arsenal" and len(D["series"]["axis1"]) == 38 and D["archetype"]["name"]
    assert all({"a_mean", "a_sd", "observed"} <= set(p) for p in D["series"]["axis1"])
    bh = D["block_height"]
    assert 15 < bh["league_min"] <= bh["team"] <= bh["league_max"] < 60          # metres from own goal
    for t in T:                                                                    # every team-season page loads
        for season in t["seasons"]:
            assert client.get(f"/api/teams/{t['team_id']}", params={"season": season}).status_code == 200
    assert client.get("/api/teams/999999").status_code == 404


@built
def test_players_search_and_detail(client):
    R = client.get("/api/players", params={"search": "odegaard"}).json()["results"]      # accent-insensitive
    assert R and R[0]["name"] == "Martin Ødegaard"
    pid = R[0]["player_id"]
    P = client.get(f"/api/players/{pid}").json()
    assert P["player_id"] == pid and P["seasons"] and P["age"] is not None
    s = P["seasons"][-1]
    assert {"value_p90", "value_lo", "value_hi", "families_p90", "risk", "pcoe", "xg"} <= set(s)
    assert client.get("/api/players/1").status_code == 404


@built
def test_scouting_matches_saved_cards(client):
    sys.path.insert(0, str(ROOT / "src"))
    import scouting_data as sd
    for slug in ("bruno_fernandes", "florian_wirtz"):
        saved = json.loads((sd.CARDS / f"{slug}.json").read_text(encoding="utf-8"))
        C = client.get(f"/api/players/{saved['player_id']}/scouting").json()
        assert C["player_id"] == saved["player_id"] and abs(C["forecast"]["value"] - saved["forecast"]["value"]) < 1e-12
        assert [c["team"] for c in C["clubs"]] == [c["team"] for c in saved["clubs"]]
        assert all(len(c["template_zones"]) == 18 for c in C["clubs"]) and len(C["strip"]) == len(saved["forecast"]["strip"])
    no_card = client.get("/api/players", params={"search": "", "limit": 400}).json()["results"]
    pid = next(r["player_id"] for r in no_card if not r["has_scouting"])
    assert client.get(f"/api/players/{pid}/scouting").status_code == 404


@built
def test_compare(client):
    a, b = ids(client, "Bruno Fernandes"), ids(client, "Florian Wirtz")
    D = client.get("/api/compare", params={"a": a, "b": b}).json()
    assert D["season"] == "2025-26" and [p["player_id"] for p in D["players"]] == [a, b]
    assert all(p["unit"] and p["scouting_risk"] for p in D["players"])


@built
def test_matches(client):
    T = client.get("/api/teams").json()["teams"]
    tid = next(t["team_id"] for t in T if t["team"] == "Man Utd")
    M = client.get("/api/matches", params={"team": tid, "season": "2026-27"}).json()["matches"]
    assert len(M) == 10
    mid = 1983850                                          # the round-10 match of 8 Nov 2026
    D = client.get(f"/api/matches/{mid}").json()
    assert D["match"]["match_id"] == mid and len(D["timelines"]) == 2 and D["sequences"]
    n = len(D["actions"]["type"])
    assert n > 500 and all(len(v) == n for v in D["actions"].values())
    assert client.get("/api/matches/1").status_code == 404


@built
def test_movers_and_models(client):
    D = client.get("/api/movers").json()
    assert len(D["dumbbell"]) == 52 and D["primary"]["verdict"] == "FAILURE"
    M = client.get("/api/models").json()
    v = {m["id"]: m["verdict"] for m in M["models"]}
    assert v["movers"] == "FAILURE" and v["sf_v2_iv"] == "NOT TESTABLE" and v["sf_v3_a"] == "SUCCESS" and v["sf_v3_robust"] == "EXPLORATORY"
    cfg = json.loads((ROOT / "config" / "system_fit_v3_preregistration.json").read_text(encoding="utf-8"))
    hashes = {p["hash"] for p in M["pending"]}
    assert {cfg["settings_sha256"], cfg["amendment_2_sha256"], cfg["amendment_3_sha256"]} <= hashes
    assert client.get("/api/model-cards/model_card_xg.md").status_code == 200
    assert client.get("/api/model-cards/..%2F..%2Fserver.py").status_code == 404


@built
def test_front_end_served(client):
    assert client.get("/").status_code == 200
    for p in ["css/app.css", "js/main.js", "js/svg.js", "js/api.js"] + [f"js/pages/{n}.js" for n in
                                                                       ("findings", "teams", "players", "scouting", "archive/compare_v2", "matches", "movers", "models")]:  # v3.4: compare archived
        assert client.get(f"/web/{p}").status_code == 200, p


def test_local_only_and_no_external_assets():
    import server
    assert server.HOST == "127.0.0.1"
    src = (APP / "server.py").read_text(encoding="utf-8")
    assert "0.0.0.0" not in src
    url = re.compile(r"https?://(?!www\.w3\.org/2000/svg|www\.linkedin\.com/in/ashwin-ramaseshan-a63188201/|sports-analytics-site-wine\.vercel\.app/|matchday-two-inky\.vercel\.app/)", re.I)
    for p in (APP / "web").rglob("*"):
        if p.is_file():
            t = p.read_text(encoding="utf-8")
            assert not url.search(t), f"external URL in {p}"
            assert "@import" not in t and "fonts.googleapis" not in t
    for p in (APP / "run.ps1",):
        if p.exists():
            assert "127.0.0.1" in p.read_text(encoding="utf-8") or "server.py" in p.read_text(encoding="utf-8")


@built
def test_export_hashes_and_data_limit():
    import hashlib
    meta = json.loads((APP / "data" / "meta.json").read_text(encoding="utf-8"))
    assert meta["data_limit"].endswith("rounds 1-10") and meta["inputs_sha256"]
    for rel, h in list(meta["inputs_sha256"].items())[:60]:
        assert hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() == h, rel
    import pandas as pd
    import roles as rl
    m = pd.read_parquet(APP / "data" / "matches.parquet")
    assert set(m.match_id) <= set(rl.allowed_matches().match_id) and (m.season == "2026-27").sum() == 100


def test_frozen_unchanged():
    import pv_v11 as pv
    f = ROOT / "data" / "app" / "prior_file_hashes.json"
    if not f.exists():
        pytest.skip("prior hashes not recorded")
    prior = json.loads(f.read_text())
    changed = [k for k, h in prior.items() if pv.sha_file(ROOT / k) != h]
    cfg = "config/system_fit_v3_preregistration.json"            # amendment 3 appended on purpose (commit 8b8bbb9)
    if cfg in changed:
        import system_fit_v3_prereg as reg
        assert reg.verify() == "7f066c47f8b207ea8d8c5092b6f88bb62723688c716116da4f3efd2d4f57313d"
        reg.verify_amendment_2(), reg.verify_amendment_3()
        changed.remove(cfg)
    assert changed == []
