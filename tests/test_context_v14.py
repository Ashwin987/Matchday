"""Phases v1.4 (labels only): rule 1 brief loss = continuation, rule 2 counter progression only while the ball is
kept; earlier outputs, the possession definition and the xG / xPass files unchanged."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import context_layer as cl  # noqa: E402
import context_v14 as v14  # noqa: E402

OUT = ROOT / "data" / "context"
built = pytest.mark.skipif(not (OUT / "possession_phases_v1_4.parquet").exists(), reason="phases v1.4 not built")
nan = float("nan")


# --------------------------------------------------------------------------------- rule 2: kept progression
def R(own, typ, outcome, el, x, end_x=nan):
    return (own, typ, outcome, float(el), float(x), float(end_x))


def test_completed_passes_and_carries_count():
    rows = [R(True, "BallRecovery", "Successful", 0, 30), R(True, "Pass", "Successful", 2, 32, 50),
            R(True, "TakeOn", "Successful", 5, 58), R(True, "Pass", "Successful", 7, 60, 64)]
    assert v14.kept_advance(rows, 0, 30) == (34.0, "kept to 10 s or the end of the possession")


def test_a_failed_pass_stops_the_count_and_its_end_point_does_not_count():
    rows = [R(True, "BallRecovery", "Successful", 0, 30), R(True, "Pass", "Successful", 2, 32, 45),
            R(True, "Pass", "Unsuccessful", 4, 45, 90), R(True, "BallRecovery", "Successful", 6, 85)]
    adv, why = v14.kept_advance(rows, 0, 30)
    assert adv == 15.0 and why == "our Pass (failed)"


@pytest.mark.parametrize("loss", [R(True, "TakeOn", "Unsuccessful", 3, 50), R(True, "Dispossessed", "Successful", 3, 50),
                                  R(True, "BallTouch", "Unsuccessful", 3, 50), R(True, "OffsidePass", "Successful", 3, 50, 95)])
def test_lost_ball_stops_the_count_at_its_own_x(loss):
    rows = [R(True, "BallRecovery", "Successful", 0, 30), loss, R(True, "Pass", "Successful", 5, 70, 95)]
    assert v14.kept_advance(rows, 0, 30)[0] == 20.0


def test_an_opponent_tackle_stops_the_count_and_10_seconds_is_the_limit():
    rows = [R(True, "BallRecovery", "Successful", 0, 30), R(True, "Pass", "Successful", 1, 30, 40),
            R(False, "Tackle", "Successful", 2, 60), R(True, "Pass", "Successful", 3, 45, 90)]
    assert v14.kept_advance(rows, 0, 30) == (10.0, "opponent tackle")
    late = [R(True, "BallRecovery", "Successful", 0, 30), R(True, "Pass", "Successful", 10.5, 30, 90)]
    assert v14.kept_advance(late, 0, 30)[0] == 0.0


def test_counter_uses_the_kept_advance():
    p = pd.DataFrame({"start_type": ["regain", "regain"], "start_x": [30, 30], "won_by": ["other regain"] * 2,
                      "advance_10s_m": [40, 40], "kept_advance_10s_m": [31, 12], "duration_s": [8, 8], "n_passes": [3, 3]})
    assert list(v14.phase_base_v14(p)) == ["counter", "transition other"]


# --------------------------------------------------------------------------------------- rule 1: brief loss
def frame(rows):
    cols = ["match_id", "poss_seq", "team_id", "period", "won_by", "start_type", "start_x", "n_own_events", "duration_s",
            "own_completed_passes", "phase_v1_4_rule2"]
    return pd.DataFrame(rows, columns=cols)


def test_brief_loss_continues_our_previous_possession():
    p = frame([
        (1, 0, 1, "FirstHalf", "other regain", "regain", 40, 6, 9, 3, "counter"),
        (1, 1, 2, "FirstHalf", "other regain", "regain", 70, 1, 0, 0, "transition other"),       # 1 event: brief
        (1, 2, 1, "FirstHalf", "high regain", "regain", 80, 3, 5, 1, "high regain"),               # -> continuation
        (1, 3, 2, "FirstHalf", "other regain", "regain", 20, 3, 1.5, 0, "transition other"),       # < 2 s: brief
        (1, 4, 1, "FirstHalf", "other regain", "regain", 85, 2, 3, 0, "transition other"),         # chain -> counter
        (1, 5, 2, "FirstHalf", "other regain", "regain", 20, 3, 1.0, 1, "transition other"),       # completed pass
        (1, 6, 1, "FirstHalf", "high regain", "regain", 75, 2, 3, 0, "high regain"),               # not brief: new
        (1, 7, 2, "FirstHalf", "other regain", "regain", 20, 2, 5, 0, "transition other"),         # 2 events, 5 s
        (1, 8, 1, "FirstHalf", "other regain", "regain", 50, 2, 3, 0, "settled attack"),           # not brief: new
    ])
    out = v14.apply_brief_loss(p)
    assert list(out.recovered_after_brief_loss) == [False, False, True, False, True, False, False, False, False]
    assert list(out.phase_v1_4) == ["counter", "transition other", "counter", "transition other", "counter",
                                    "transition other", "high regain", "transition other", "settled attack"]
    assert list(out.continues_poss_seq[[2, 4]]) == [0, 2]


def test_restarts_periods_and_other_teams_never_continue():
    p = frame([
        (1, 0, 1, "FirstHalf", "other regain", "regain", 40, 6, 9, 3, "settled attack"),
        (1, 1, 2, "FirstHalf", "other regain", "regain", 70, 1, 0, 0, "transition other"),
        (1, 2, 1, "FirstHalf", "throw-in", "throw-in", 80, 3, 5, 1, "transition other"),            # a restart
        (1, 3, 2, "FirstHalf", "other regain", "regain", 70, 1, 0, 0, "transition other"),
        (1, 4, 1, "SecondHalf", "other regain", "regain", 80, 3, 5, 1, "high regain"),             # other period
        (2, 5, 1, "FirstHalf", "other regain", "regain", 80, 3, 5, 1, "high regain"),              # other match
    ])
    out = v14.apply_brief_loss(p)
    assert not out.recovered_after_brief_loss.any() and list(out.phase_v1_4) == list(p.phase_v1_4_rule2)


# ------------------------------------------------------------------------------------------------- built
@built
def test_built_v14_keeps_v13_columns_and_follows_both_rules():
    p13 = pd.read_parquet(OUT / "possession_phases_v1_3.parquet")
    p = pd.read_parquet(OUT / "possession_phases_v1_4.parquet")
    pd.testing.assert_frame_equal(p[p13.columns], p13)
    idx = p.set_index(["match_id", "poss_seq"])
    f = p[p.recovered_after_brief_loss]
    cont = idx.loc[list(zip(f.match_id, f.continues_poss_seq))]
    assert (f.phase_v1_4.values == cont.phase_v1_4.values).all() and (f.team_id.values == cont.team_id.values).all()
    new_counter = (p.phase_v1_4 == "counter") & ~p.recovered_after_brief_loss
    assert (p[new_counter].kept_advance_10s_m >= cl.COUNTER_M).all()
    assert (p.kept_advance_10s_m <= p.advance_10s_m + 1e-9).all()             # keeping the ball can only cut it
    ex = pd.read_csv(OUT / "phase_v1_4_examples.csv")
    assert ex.groupby("rule").size().to_dict() == {"1 brief loss": 3, "2 counter progression": 3}
    assert not np.isnan(p.kept_advance_10s_m).any()
