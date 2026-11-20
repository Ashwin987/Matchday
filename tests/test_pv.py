"""pv-v1: action conversion counts, labels on hand-made sequences (own goals, period ends), no identity or
phase-label features, folds never share a match, nested tuning never sees the outer fold, the test guard,
existing model files unchanged (hashes)."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import pv_actions as pa  # noqa: E402
import pv_features as pf  # noqa: E402

OUT = pa.OUT
have_actions = pytest.mark.skipif(not (OUT / "actions.parquet").exists(), reason="actions not built")


def seq(rows, match_id=1, period=1):
    """rows: (team, type, result); opponent ids 1 <-> 2."""
    a = pd.DataFrame(rows, columns=["team_id", "type", "result"])
    a["match_id"], a["period"], a["body"] = match_id, period, "foot"
    a["opponent_id"] = np.where(a.team_id == 1, 2, 1)
    return a


def test_labels_basic_window_of_10_including_the_action():
    a = seq([(1, "pass", "success")] * 9 + [(1, "shot", "success")] + [(1, "pass", "success")])
    lab = pf.labels(a)
    assert lab.scores.tolist() == [1] * 10 + [0]           # the action itself and the 9 before the goal
    assert lab.concedes.sum() == 0
    a = seq([(1, "pass", "success")] * 10 + [(1, "shot", "success")])
    assert pf.labels(a).scores.tolist()[0] == 0              # 10 actions before: outside the window


def test_labels_concede_and_opponent_goal():
    a = seq([(1, "pass", "fail"), (2, "pass", "success"), (2, "shot", "success")])
    lab = pf.labels(a)
    assert lab.concedes.tolist() == [1, 0, 0] and lab.scores.tolist() == [0, 1, 1]


def test_labels_own_goal_counts_for_the_benefiting_team():
    a = seq([(1, "pass", "success"), (2, "clearance", "fail"), (2, "own_goal", "fail")])
    lab = pf.labels(a)
    assert lab.scores.tolist() == [1, 0, 0]                  # team 1 benefits from team 2's own goal
    assert lab.concedes.tolist() == [0, 1, 1]                # team 2 concedes, including the own-goal action itself


def test_labels_never_cross_a_period_end_or_a_match():
    a = pd.concat([seq([(1, "pass", "success")] * 3), seq([(1, "shot", "success")], period=2)], ignore_index=True)
    assert pf.labels(a).scores.tolist() == [0, 0, 0, 1]
    b = pd.concat([seq([(1, "pass", "success")] * 3, match_id=1), seq([(1, "shot", "success")], match_id=2)],
                  ignore_index=True)
    assert pf.labels(b).scores.tolist() == [0, 0, 0, 1]


def test_labels_missed_shot_is_not_a_goal():
    a = seq([(1, "pass", "success"), (1, "shot", "fail")])
    assert pf.labels(a).scores.sum() == 0


def test_previous_actions_rotated_into_the_acting_team_frame():
    a = seq([(1, "pass", "success"), (2, "interception", "success")])
    a["x"], a["y"], a["end_x"], a["end_y"], a["t"] = [30.0, 80.0], [10.0, 50.0], [40.0, 80.0], [10.0, 50.0], [1.0, 3.0]
    f = pf.base_features(a)
    assert f.loc[1, "x_1"] == 105 - 30 and f.loc[1, "y_1"] == 68 - 10 and f.loc[1, "same_team_1"] == 0
    assert np.isnan(f.loc[0, "x_1"]) and f.loc[0, "type_1"] == "none" and f.loc[1, "dt_1"] == 2.0


@have_actions
def test_action_conversion_counts_match_verified_tables():
    v = pd.read_csv(OUT / "action_verification.csv")
    assert len(v) > 0 and (v["diff"] == 0).all(), v[v["diff"] != 0].head()
    checks = set(v.check)
    for k in pa.VERIFY:
        assert f"verified table: {k}" in checks


@have_actions
def test_carries_follow_the_documented_rule():
    a = pd.read_parquet(OUT / "actions.parquet", columns=["match_id", "period", "team_id", "type", "x", "y", "end_x", "end_y"])
    c = a[a.type == "carry"]
    assert len(c) > 0 and (np.hypot(c.end_x - c.x, c.end_y - c.y) > pa.CARRY_MIN_M).all()
    nxt = a.shift(-1)[a.type == "carry"]
    assert (nxt.team_id == c.team_id).all() and (nxt.period == c.period).all() and not nxt.type.isin(pa.RESTARTS).any()
    prv = a.shift(1)[a.type == "carry"]
    assert not prv.type.isin(pa.DEAD_AFTER).any()


def test_no_identity_or_phase_label_features():
    for g in pf.GROUPS.values():
        for c in (c for v in g.values() for c in v):
            assert c not in pf.IDENTITY and c not in pf.PHASE_LABELS and not c.startswith("phase"), c


import pv_model as pm  # noqa: E402
import pv_outputs as po  # noqa: E402

have_features = pytest.mark.skipif(not (OUT / "features.parquet").exists(), reason="features not built")
selected = pytest.mark.skipif(not (OUT / "oof_dev.parquet").exists(), reason="not selected")
scored = pytest.mark.skipif(not pm.MARKER.exists(), reason="test not scored")


def test_vaep_values_on_a_hand_made_sequence():
    a = seq([(1, "pass", "success"), (1, "pass", "success"), (2, "interception", "success"), (2, "shot", "success"),
             (1, "pass", "success")])
    ps = np.array([0.02, 0.05, 0.01, 1.0, 0.01])
    pc = np.array([0.01, 0.01, 0.03, 0.0, 0.02])
    v = po.vaep(a, ps, pc)
    assert np.isclose(v.offensive[0], 0.02) and np.isclose(v.defensive[0], -0.01)      # period start: previous = 0
    assert np.isclose(v.offensive[1], 0.03) and np.isclose(v.defensive[1], 0.0)
    # team switch: previous state seen from team 2 = (P_c, P_s) of team 1's last action
    assert np.isclose(v.offensive[2], 0.01 - 0.01) and np.isclose(v.defensive[2], -(0.03 - 0.05))
    assert np.isclose(v.offensive[4], 0.01) and np.isclose(v.defensive[4], -0.02)       # after a goal: reset to 0
    assert np.allclose(v.value, v.offensive + v.defensive)


@have_features
def test_no_identity_or_phase_label_in_any_model_feature_list():
    for g in [[], ["START"], ["OPP"], ["OWN"], pm.ORDER]:
        for c in pm.features_of(pm.spec_of(g)):
            assert c not in pf.IDENTITY and c not in pf.PHASE_LABELS and not c.startswith("phase"), c
    if (OUT / "settings.json").exists():
        s, _ = pm.settings_and_hash()
        for c in pm.features_of(s["features"]):
            assert c not in pf.IDENTITY and c not in pf.PHASE_LABELS, c


@selected
def test_folds_never_share_a_match():
    o = pd.read_parquet(OUT / "oof_dev.parquet", columns=["match_id", "fold", "season"])
    assert (o.groupby("match_id").fold.nunique() == 1).all() and set(o.season) == set(pm.DEV)
    import xg_model as v1
    assert (o.fold.values == o.match_id.map(v1.make_folds(o.match_id)).values).all()        # the shared folds


@have_features
def test_nested_tuning_never_sees_the_outer_fold():
    d = pm.load([], pm.DEV)
    d = d[d.match_id.isin(sorted(d.match_id.unique())[:30])].reset_index(drop=True)
    fo = pm.folds(d)
    seen = []

    def rec(X, y, mids, cat, grid=None):
        seen.append(set(mids))
        return pm.tune(X, y, mids, cat, grid)
    g = {"design": [(0.1, 15, 50)], "trees": [20, 40]}
    r = pm.cross_validate(d, fo, pm.spec_of([]), "scores", grid=g, cache=False, tune_fn=rec, log=lambda s: None)
    assert len(seen) == 5
    for f, s in enumerate(seen):
        assert not s & set(d.match_id[fo == f]) and s == set(d.match_id[fo != f])
    assert all(p["max_iter"] in (20, 40) for p in r["params"].values())


def test_rescoring_guard(tmp_path):
    marker = tmp_path / "scored.json"
    ids = sorted(pm.test_match_ids())[:2]
    with pytest.raises(pm.RescoreGuard):
        pm.score_test_once({"x": 1}, [1821049], "h", marker=marker)                         # a development match
    pm.score_test_once({"x": 1}, ids, "h", marker=marker)
    with pytest.raises(pm.RescoreGuard):
        pm.score_test_once({"x": 1}, ids, "h", marker=marker)


@scored
def test_real_test_set_cannot_be_rescored():
    with pytest.raises(pm.RescoreGuard):
        pm.stage_final()
    m = json.loads(pm.MARKER.read_text())
    assert m["settings_sha256"] == pm.settings_and_hash()[1] and m["n_matches"] == 100


def test_existing_model_files_unchanged():
    rec = json.loads((OUT / "prior_file_hashes.json").read_text())
    assert len(rec) > 100
    for path, h in rec.items():
        assert hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == h, path
