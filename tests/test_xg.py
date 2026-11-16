"""xG model: no leakage into features, grouped folds, truly out-of-fold scoring, possession, determinism."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import xg_features as xf  # noqa: E402
import xg_model as xm  # noqa: E402

SHOTS = ROOT / "data" / "model" / "xg_shots.parquet"
OOF = ROOT / "data" / "model" / "oof_dev.parquet"
needs_data = pytest.mark.skipif(not SHOTS.exists(), reason="data/model/xg_shots.parquet not built")


# ------------------------------------------------------------------------------------- leakage
def test_no_post_shot_or_identity_column_in_any_feature_list():
    banned = {c.lower() for c in xf.POST_SHOT | xf.IDENTITY}
    words = ("goal_mouth", "blocked", "deflect", "on_target", "saved", "outcome", "_id", "_name")
    for name, group in xf.GROUPS.items():
        for col in xf.all_feature_names([name]):
            assert col.lower() not in banned, (name, col)
            assert not any(w in col.lower() for w in words), (name, col)


@needs_data
def test_fitted_design_uses_only_listed_features():
    df = pd.read_parquet(SHOTS)
    d = df[df.season.isin(xm.DEV) & ~df.is_penalty].head(3000)
    for groups in (["BASE"], ["BASE", "G1", "G2", "G3"], ["BASE", "BIG_CHANCE"], ["BASE", "CONTEXT"]):
        m = xm.LogitModel(groups).fit(d)
        stems = {n.split("=")[0].split("_ns")[0] for n in m.design.names}
        assert stems == set(xf.all_feature_names(groups))
        assert not stems & (xf.POST_SHOT | xf.IDENTITY)


@needs_data
def test_recorded_choice_has_no_banned_or_context_features():
    res = json.loads((ROOT / "data" / "model" / "dev_results.json").read_text())
    names = set(xf.all_feature_names(res["kept_groups"]))
    assert not names & (xf.POST_SHOT | xf.IDENTITY)
    assert not names & set(xf.all_feature_names(["CONTEXT", "BIG_CHANCE"]))


# --------------------------------------------------------------------------------------- folds
def test_grouped_folds_never_share_a_match():
    matches = np.repeat(np.arange(100, 400), 7)
    folds = xm.make_folds(matches)
    assert set(folds.values()) == set(range(xm.N_FOLDS))
    by_fold = {f: {m for m, g in folds.items() if g == f} for f in range(xm.N_FOLDS)}
    for a in range(xm.N_FOLDS):
        for b in range(a + 1, xm.N_FOLDS):
            assert not by_fold[a] & by_fold[b]
    assert xm.make_folds(matches) == folds                         # same seed, same folds
    assert xm.make_folds(matches, seed=1) != folds


@needs_data
def test_dev_folds_on_real_data_are_grouped_by_match():
    df = pd.read_parquet(SHOTS)
    d, fold_of = xm.dev_frame(df)
    assert (pd.Series(fold_of).groupby(d.match_id.values).nunique() == 1).all()
    assert not set(d.season) & set(xm.TEST)


# --------------------------------------------------------------------------------- out-of-fold
@needs_data
def test_out_of_fold_predictions_never_come_from_a_model_that_saw_the_shot():
    df = pd.read_parquet(SHOTS)
    d = df[df.season.isin(xm.DEV) & ~df.is_penalty]
    d = d[d.match_id.isin(sorted(d.match_id.unique())[:150])].reset_index(drop=True)
    fold_of = d.match_id.map(xm.make_folds(d.match_id)).values
    factory = lambda: xm.LogitModel(["BASE"])  # noqa: E731
    _, oof, trained_on = xm.cross_validate(factory, d, fold_of)
    for f, seen in trained_on.items():
        assert not seen & set(d.match_id[fold_of == f])
    # changing the outcomes of fold 0 cannot change fold 0's predictions, but does change the others
    flipped = d.copy()
    flipped.loc[fold_of == 0, "goal"] = 1 - flipped.loc[fold_of == 0, "goal"]
    _, oof2, _ = xm.cross_validate(factory, flipped, fold_of)
    assert np.array_equal(oof[fold_of == 0], oof2[fold_of == 0])
    assert not np.allclose(oof[fold_of != 0], oof2[fold_of != 0])


@needs_data
def test_saved_development_predictions_are_out_of_fold():
    res = json.loads((ROOT / "data" / "model" / "dev_results.json").read_text())
    df = pd.read_parquet(SHOTS)
    d, fold_of = xm.dev_frame(df)
    oof = pd.read_parquet(OOF)
    assert (oof.event_uid.values == d.event_uid.values).all() and (oof.fold.values == fold_of).all()
    f = 2
    model = xm.main_factory(res)().fit(d[fold_of != f])
    assert np.allclose(model.predict(d[fold_of == f]), oof.xg_oof.values[fold_of == f], atol=1e-10)
    pred = pd.read_parquet(ROOT / "data" / "model" / "xg_shot_predictions.parquet").set_index("event_uid")
    assert np.allclose(pred.loc[d.event_uid, "xg"].values, oof.xg_oof.values)


# ---------------------------------------------------------------------------------- possession
def _seq(rows):
    """rows: (period, team, type, x, qualifiers)"""
    df = pd.DataFrame(rows, columns=["period", "team_id", "type", "x_m", "q"])
    df["q"] = df.q.map(set)
    return df


def test_possession_continues_through_defensive_touches_without_control():
    ev = _seq([("FirstHalf", 1, "Pass", 30, []), ("FirstHalf", 1, "Pass", 50, []),
               ("FirstHalf", 2, "Clearance", 20, []), ("FirstHalf", 2, "Aerial", 40, []),
               ("FirstHalf", 1, "BallRecovery", 70, []), ("FirstHalf", 1, "SavedShot", 90, [])])
    p = xf.possessions(ev)
    assert p.poss_id.tolist() == [0] * 6 and p.poss_team.tolist() == [1] * 6
    assert p.won_by.iloc[-1] == "set piece"            # first possession of the period: the kick-off


def test_possession_changes_on_opponent_control_and_classifies_how_it_was_won():
    ev = _seq([("FirstHalf", 1, "Pass", 30, []),
               ("FirstHalf", 2, "Interception", 60, []), ("FirstHalf", 2, "Pass", 62, []),   # high regain
               ("FirstHalf", 1, "Tackle", 70, []),       # a tackle is not control: still team 2's possession
               ("FirstHalf", 1, "BallRecovery", 71, []),  # control: new possession, high (the tackle before it)
               ("FirstHalf", 2, "BallRecovery", 30, []),                                     # deep regain
               ("FirstHalf", 2, "Card", 0, []),                                              # meta: skipped
               ("FirstHalf", 2, "Pass", 0, ["ThrowIn"]),                                     # restart, same team
               ("FirstHalf", 2, "Pass", 104, ["CornerTaken"]),
               ("FirstHalf", 2, "Goal", 100, []),
               ("FirstHalf", 1, "Pass", 52, []),                                             # kick-off after a goal
               ("SecondHalf", 1, "Pass", 52, [])])                                           # new period
    p = xf.possessions(ev)
    assert 6 not in p.index                                                                  # the card
    assert p.poss_id.tolist() == [0, 1, 1, 1, 2, 3, 4, 5, 5, 6, 7]
    won = p.groupby("poss_id").won_by.first().tolist()
    assert won == ["set piece", "high regain", "high regain", "other regain", "throw-in", "set piece",
                   "set piece", "set piece"]
    assert p.poss_start.tolist() == [0, 1, 1, 1, 4, 5, 7, 8, 8, 10, 11]


def test_direct_free_kick_shot_starts_its_own_possession():
    ev = _seq([("FirstHalf", 1, "Pass", 60, []), ("FirstHalf", 2, "Foul", 25, []),
               ("FirstHalf", 1, "Goal", 80, ["DirectFreekick"])])
    p = xf.possessions(ev)
    assert p.poss_id.tolist() == [0, 0, 1] and p.won_by.iloc[-1] == "set piece"


def _match_events(rows):
    cols = ["team_id", "type", "minute", "second", "x_m", "y_m", "quals", "team_event_id"]
    df = pd.DataFrame(rows, columns=cols)
    df["qualifiers"] = df.quals.map(lambda qs: json.dumps([{"type": q, "value": v} for q, v in qs]))
    n = len(df)
    df = df.drop(columns="quals").assign(
        match_id=1, period="FirstHalf", outcome="Successful", end_x_m=np.nan, end_y_m=np.nan,
        is_own_goal=False, card_type=None, player_id=np.arange(n) + 100)
    df["event_uid"] = "1_" + df.team_id.astype(str) + "_" + df.team_event_id.astype(str)
    return df


def test_shot_sequence_features_on_a_hand_made_move():
    ev = _match_events([
        (1, "Pass", 10, 0, 40, 34, [], 1),
        (1, "Pass", 10, 4, 60, 30, [], 2),
        (2, "Tackle", 10, 6, 20, 36, [], 1),          # rotated to (85, 32): 3.6 m from the shot, 1 s before
        (2, "Save", 10, 7, 1, 34, [("OppositeRelatedEvent", 3)], 2),     # the save of shot 3, listed before it
        (1, "SavedShot", 10, 7, 88, 30, [("OppositeRelatedEvent", 2)], 3),
        (1, "Goal", 10, 9, 94, 34, [], 4),            # rebound 2 s after a saved shot
    ])
    f = xf.match_shot_features(ev, home_team=1).set_index("event_uid")
    first, second = f.loc["1_1_3"], f.loc["1_1_4"]
    assert not first.rebound and second.rebound
    assert first.poss_passes == 2 and first.poss_seconds == 7
    assert first.pressure_3s == 1
    assert first.prev_event == "opp clearance/duel"   # the save linked to shot 3 is not "before" shot 3
    assert second.prev_event == "own shot"
    assert first.score_diff == 0 and first.home and first.players_for == 11


# --------------------------------------------------------------------------------- determinism
@needs_data
def test_same_seed_gives_identical_predictions():
    df = pd.read_parquet(SHOTS)
    d = df[df.season.isin(xm.DEV) & ~df.is_penalty]
    d = d[d.match_id.isin(sorted(d.match_id.unique())[:120])].reset_index(drop=True)
    fold_of = d.match_id.map(xm.make_folds(d.match_id)).values
    for factory in (lambda: xm.LogitModel(["BASE", "G3"]),
                    lambda: xm.GBMModel(["BASE"], learning_rate=0.05, max_iter=50, max_leaf_nodes=8, min_samples_leaf=50)):
        _, a, _ = xm.cross_validate(factory, d, fold_of)
        _, b, _ = xm.cross_validate(factory, d, fold_of)
        assert np.array_equal(a, b)


def test_gbm_is_non_increasing_in_distance():
    rng = np.random.default_rng(0)
    n = 3000
    d = pd.DataFrame({"distance_m": rng.uniform(1, 35, n), "angle_rad": rng.uniform(0.05, 1.2, n),
                      "body_part": rng.choice(["right foot", "head"], n), "situation": "open play",
                      "assist_type": "none"})
    d["goal"] = (rng.random(n) < 1 / (1 + np.exp(0.15 * d.distance_m - 0.5))).astype(int)
    m = xm.GBMModel(["BASE"], learning_rate=0.1, max_iter=100, max_leaf_nodes=16, min_samples_leaf=20).fit(d)
    grid = pd.DataFrame({"distance_m": np.linspace(1, 35, 60), "angle_rad": 0.5, "body_part": "head",
                         "situation": "open play", "assist_type": "none"})
    p = m.predict(grid)
    assert np.all(np.diff(p) <= 1e-12)


def test_ece_and_natural_spline_basics():
    assert xm.ece([0, 1], [0.0, 1.0]) == 0
    assert xm.ece([0, 0, 1, 1], [0.5, 0.5, 0.5, 0.5]) == 0
    assert xm.ece([0, 0], [0.3, 0.3]) == pytest.approx(0.3)
    x = np.linspace(-10, 30, 200)
    b = xm.ns_basis(x, np.array([0, 5, 10, 15, 20]))
    beyond = x > 20                                    # linear beyond the boundary knot
    assert np.allclose(np.diff(b[beyond], n=2, axis=0), 0, atol=1e-9)
