"""Club-specific transfer value (Part 1): rules hashed and committed first; per-90 forecast identical at every club; minutes shares fit the
group; upgrade 0 when he outranks no one; always slotted in his primary group; points per goal for all 20 clubs; app beats follow the table."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "app"))
import club_value as cv  # noqa: E402

D = ROOT / "data" / "club_value"
built = pytest.mark.skipif(not (D / "club_value.parquet").exists(), reason="club value not computed")


@pytest.fixture(scope="module")
def T():
    t = pd.read_parquet(D / "club_value.parquet")
    t["takes_l"] = t.takes.map(json.loads)
    t["depth_l"] = t.depth.map(json.loads)
    return t


@pytest.fixture(scope="module")
def T2():
    """post-hoc amendment 2 table (src/club_value_a2.py): what the app serves since v3.1"""
    t = pd.read_parquet(D / "amendment2" / "club_value.parquet")
    t["takes_l"] = t.takes.map(lambda x: json.loads(x) if x else [])
    return t


def test_rules_and_amendment_hashes():
    R = cv.rules()
    A = cv.amendment()
    assert "position_rule" in R["step1_1_minutes"]["d_hypothetical"] and "PRIMARY" in R["step1_1_minutes"]["d_hypothetical"]["position_rule"]
    assert A["amends_settings_sha256"] == cv.sha()


def test_take_rule_unit():
    # outranks nobody -> no minutes, no upgrade
    s, up, t = cv.take(0.10, 0.5, np.array([0.2, 0.3]), np.array([0.5, 0.5]))
    assert s[0] == 0 and up[0] == 0 and t.sum() == 0
    # lowest-ranked first, never more than they had
    s, up, t = cv.take(0.25, 0.6, np.array([0.3, 0.1, 0.2]), np.array([0.4, 0.35, 0.25]))
    assert abs(s[0] - 0.6) < 1e-12 and abs(t[0, 1] - 0.35) < 1e-12 and abs(t[0, 2] - 0.25) < 1e-12 and t[0, 0] == 0
    assert abs(up[0] - ((0.25 - 0.1) * 0.35 + (0.25 - 0.2) * 0.25)) < 1e-12
    # capped by the outranked minutes
    s, _, _ = cv.take(0.25, 0.9, np.array([0.3, 0.1]), np.array([0.7, 0.3]))
    assert abs(s[0] - 0.3) < 1e-12
    # empty group
    s, up, _ = cv.take(0.3, 0.5, np.array([]), np.array([]))
    assert s[0] == 0 and up[0] == 0


@built
def test_forecast_identical_across_clubs(T):
    pool = pd.read_parquet(ROOT / "data" / "par" / "diamonds_pool_2025_26.parquet").set_index("player_id").forecast_p90
    g = T.groupby("player_id").forecast_p90
    assert (g.nunique() == 1).all()
    assert np.allclose(g.first().values, pool.loc[g.first().index].values)
    assert T.groupby("player_id").team_id.nunique().eq(20).all() and len(T) == 20 * len(pool)


@built
def test_minutes_fit_the_group(T):
    for r in T.itertuples():
        inc = sum(d["minutes"] for d in r.depth_l)
        taken = sum(t["minutes"] for t in r.takes_l)
        total = r.minutes + inc - taken
        assert total <= r.available_minutes + 1e-6 or r.is_current
        assert r.minutes <= r.one_slot_minutes + 1e-6 and r.minutes_hi90 <= r.one_slot_minutes + 1e-6
        assert r.minutes_lo90 <= r.minutes + 1e-6 <= r.minutes_hi90 + 2e-6
        assert all(t["minutes"] <= next(d["minutes"] for d in r.depth_l if d["player_id"] == t["player_id"]) + 1e-6 for t in r.takes_l)


@built
def test_upgrade_zero_when_outranks_none(T):
    z = T[(T.outranks == 0) & ~T.is_current]
    assert len(z) > 0
    assert (z.club_points == 0).all() and (z.upgrade_goals == 0).all() and z.takes_l.map(len).eq(0).all() and (z.minutes == 0).all()
    # minutes are only taken from players he outranks
    for r in T[T.takes_l.map(len) > 0].itertuples():
        assert all(t["value_p90"] < r.forecast_p90 for t in r.takes_l)
    assert (T[T.is_current].club_points == 0).all()


@built
def test_always_slotted_in_primary_group(T):
    U = cv.units()
    lat = cv.latest_rows(U)
    g = T.groupby("player_id").group.agg(set)
    assert (g.map(len) == 1).all()
    for pid, gs in g.items():
        assert next(iter(gs)) == lat.loc[pid, "group"]


@built
def test_labels_follow_thresholds(T):
    L = cv.rules()["step1_1_minutes"]["d_hypothetical"]["labels"]
    exp = np.where(T.minutes >= L["starter_from_minutes"], "starter", np.where(T.minutes >= L["rotation_from_minutes"], "rotation", "squad player"))
    assert (T.label.values == exp).all()


@built
def test_minutes_model_keep_rule_and_ppg():
    M = json.loads((D / "minutes.json").read_text(encoding="utf-8"))
    cvt = pd.read_csv(D / "minutes_cv.csv")
    assert len(cvt) == 5 and M["folds_hgb_better"] == int(cvt.hgb_better.sum())
    assert M["kept"].startswith("HistGradientBoosting") == bool(cvt.hgb_better.all())
    assert abs(sum(M["league_slots"].values()) - 11) < 1e-9
    P = pd.read_csv(D / "club_ppg.csv")
    assert len(P) == 20 and P.team_id.is_unique
    assert ((P.ppg_lo90 <= P.ppg) & (P.ppg <= P.ppg_hi90)).all()
    pj = json.loads((D / "ppg.json").read_text(encoding="utf-8"))
    assert pj["max_abs_diff_vs_step1b"] < 1e-9
    ok = P.flag.isna()
    assert np.allclose(P[ok].ppg, pj["b"] * (1 + P[ok].w * (P[ok].f - 1)))
    assert np.allclose(P[~ok].ppg, pj["b"])


@built
def test_earlier_outputs_unchanged():
    res = cv.stage_check()
    assert res["changed"] == [] and res["missing"] == []


@built
def test_app_beats_follow_table(T2):
    T = T2
    from fastapi.testclient import TestClient
    import server
    c = TestClient(server.app)
    for pid, tid in [(123761, 13), (430774, 13), (332325, 31), (123761, 32)]:
        S = c.get("/api/v3/simulate", params={"player": pid, "club": tid}).json()
        ids = [b["id"] for b in S["beats"]]
        assert ids == ["level", "minutes", "adds", "risk"]
        r = T[(T.player_id == pid) & (T.team_id == tid)].iloc[0]
        m, a = S["beats"][1], S["beats"][2]
        if r.label == "current club":                                # v3.1 (10.4): his own club shows his actual minutes, no added value
            assert m["label"] == "current club" and abs(m["analyst"]["minutes_full_season"] - r.minutes_full_season) < 1e-6
            assert f"{int(round(r.minutes_full_season / 10) * 10):,} minutes in {r.full_season}" in m["scout"] and "current club" in a["scout"]
            continue
        assert m["label"] == r.label and m["analyst"]["slotted_as"] == r.group
        assert "Assumes he plays his usual position" in m["scout"]
        for t in r.takes_l:
            assert t["name"] in m["scout"]
        if r.club_points > 0:
            assert f"About {r.club_points:.1f} extra league points" in a["scout"]
        assert a["verdict"] == "DESCRIPTIVE" and "cv" in m["analyst"] and "mover_check" in m["analyst"]
    # the level beat is identical at every club
    b0 = [c.get("/api/v3/simulate", params={"player": 123761, "club": t}).json()["beats"][0] for t in (13, 32, 167)]
    assert b0[0] == b0[1] == b0[2]
    # departure: next in the squad from the club's depth chart
    Dp = c.get("/api/v3/departure", params={"player": 123761, "season": "2025-26", "team_id": 32}).json()
    nx = next(s for s in Dp["sentences"] if s["mode"] == "next")
    ch = Dp["depth_chart"]["chart"]
    me = next(i for i, x in enumerate(ch) if x["player_id"] == 123761)
    if me + 1 < len(ch):
        assert ch[me + 1]["name"] in nx["scout"] and Dp["vs_next"]["named"] == ch[me + 1]["name"]
