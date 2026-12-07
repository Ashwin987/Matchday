"""pv-v1.2: penalty rating ~0 and only penalty rows change; dead-ball rules unchanged; sensitivity labelled exploratory; app
default pv-v1.2 with v1.1 kept; risk peers = panel peers; highlights exclude penalties by default; archives and frozen files."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "app"))
V12 = ROOT / "data" / "model" / "pv_v1_2"
V11 = ROOT / "data" / "model" / "pv_v1_1"
need = pytest.mark.skipif(not (V12 / "action_values.parquet").exists(), reason="pv-v1.2 not built")


@need
def test_penalty_rating_about_zero_and_only_penalties_change():
    a = pd.read_parquet(V12 / "action_values.parquet", columns=["season", "type", "rating_value", "rating_defensive", "match_value",
                                                                 "xg", "p_scores", "is_penalty"])
    b = pd.read_parquet(V11 / "action_values.parquet", columns=["rating_value", "match_value"])
    pen = a.is_penalty.values
    base = json.loads((V12 / "penalty_baseline.json").read_text(encoding="utf-8"))["penalty_baseline_p_scores"]
    dev = a.season.isin(["2024-25", "2025-26"]).values
    assert np.isclose(base, a.p_scores.values[pen & dev].mean())
    assert abs(a.rating_value.values[pen].mean()) < 0.02 and np.abs(a.rating_value.values[pen]).max() < 0.05
    assert np.allclose(a.rating_value.values[pen], a.xg.values[pen] - base) and (a.rating_defensive.values[pen] == 0).all()
    assert np.allclose(a.rating_value.values[~pen], b.rating_value.values[~pen])          # nothing else changes
    assert np.allclose(a.match_value.values, b.match_value.values)                         # match columns keep the goal
    assert pen.sum() == 196 and (a.type.values[pen] == "shot").all()


@need
def test_dead_ball_rules_unchanged():
    r = json.loads((V12 / "dead_ball_recheck.json").read_text(encoding="utf-8"))
    assert r["v11_restart_rule_unchanged"] is True


@need
def test_player_tables_and_frozen_hashes():
    import pv_v11
    p = pd.read_parquet(V12 / "player_season_pv.parquet")
    assert (p.model_version == "pv-v1.2").all() and p.penalties.sum() == 196
    fz = json.loads((V12 / "frozen_hashes.json").read_text(encoding="utf-8"))
    assert [f for f, h in fz["files"].items() if pv_v11.sha_file(ROOT / f) != h] == []


def test_sensitivity_labelled_and_registered_unchanged():
    S = V12 / "sensitivity"
    for f in ("a_cv_keep.json", "b_movers.json", "c_v3.json"):
        if not (S / f).exists():
            pytest.skip(f"{f} not written")
        assert "exploratory" in json.loads((S / f).read_text(encoding="utf-8"))["label"]
    reg = json.loads((ROOT / "data" / "system_fit" / "movers" / "results.json").read_text(encoding="utf-8"))["primary"]
    assert reg["verdict"] == "FAILURE"


@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient
    import server
    return TestClient(server.app)


@need
def test_app_default_is_v12_with_v11_kept(client):
    p12 = pd.read_parquet(V12 / "player_season_pv.parquet")
    p11 = pd.read_parquet(V11 / "player_season_pv.parquet")
    s = [x for x in client.get("/api/players/395692").json()["seasons"] if x["season"] == "2025-26"][0]       # Cole Palmer
    want12 = p12[(p12.player_id == 395692) & (p12.season == "2025-26")].rating_value_per90.iloc[0]
    want11 = p11[(p11.player_id == 395692) & (p11.season == "2025-26")].rating_value_per90.iloc[0]
    assert np.isclose(s["value_p90"], want12) and np.isclose(s["value_p90_v11"], want11) and s["penalties"] == 6
    more = client.get("/api/players/395692/position", params={"season": "2025-26"}).json()["more"]
    assert any(m["metric"] == "rating_value_per90_v11" for m in more)


@need
def test_risk_peers_equal_panel_peers(client):
    for pid in (319785, 367185, 123761):
        P = client.get(f"/api/players/{pid}/position", params={"season": "2025-26"}).json()
        s = [x for x in client.get(f"/api/players/{pid}").json()["seasons"] if x["season"] == "2025-26" and x["team_id"] == P["team_id"]][0]
        risk_ids = set(s["risk"]["risk_peer_ids"])
        risk = pd.read_parquet(ROOT / "data" / "system_fit" / "risk" / "risk_profile.parquet", columns=["season", "player_id", "team_id"])
        have = set(risk[risk.season == "2025-26"].player_id)
        assert risk_ids == set(P["peer_ids"]) & have and len(risk_ids) >= 0.8 * len(P["peer_ids"])
        assert P["group"] in s["risk"]["peer_label"]


@need
def test_highlights_exclude_penalties_by_default(client):
    a = pd.read_parquet(ROOT / "app" / "data" / "v2" / "actions_v2.parquet", columns=["match_id", "action_seq", "is_penalty"])
    pens = set(map(tuple, a[a.is_penalty][["match_id", "action_seq"]].values.tolist()))
    for pid in (123761, 367185, 395692):
        H = client.get(f"/api/highlights/{pid}", params={"season": "2025-26", "option": "shots"}).json()
        assert H["include_penalties"] is False
        assert not any((c["match_id"], c["target_seq"]) in pens for c in H["clips"])
    Hp = client.get("/api/highlights/395692", params={"season": "2025-26", "option": "shots", "include_penalties": True}).json()
    assert any((c["match_id"], c["target_seq"]) in pens for c in Hp["clips"])


def test_archived_copies_intact():
    import pv_v11
    arch = json.loads((ROOT / "data" / "pv_v1_2_work" / "archived_copies.json").read_text())
    assert arch and [f for f, h in arch.items() if pv_v11.sha_file(ROOT / f) != h] == []


def test_frozen_unchanged():
    import pv_v11
    prior = json.loads((ROOT / "data" / "pv_v1_2_work" / "prior_file_hashes.json").read_text())
    assert [f for f, h in prior.items() if pv_v11.sha_file(ROOT / f) != h] == []
