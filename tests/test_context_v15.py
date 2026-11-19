"""Phases v1.5 (labels only): counter progression over the first 10 s through the whole possession, failed actions
add 0 and do not stop the count; v1.4's brief-loss rule unchanged; earlier outputs unchanged."""
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import context_layer as cl  # noqa: E402
import context_v15 as v15  # noqa: E402

OUT = ROOT / "data" / "context"
built = pytest.mark.skipif(not (OUT / "possession_phases_v1_5.parquet").exists(), reason="phases v1.5 not built")
nan = float("nan")


def R(own, typ, outcome, el, x, end_x=nan):
    return (own, typ, outcome, float(el), float(x), float(end_x))


def test_completed_passes_and_carries_add_their_forward_distance():
    rows = [R(True, "BallRecovery", "Successful", 0, 30),                 # carry 30 -> 32
            R(True, "Pass", "Successful", 1, 32, 45),                     # +13 (plus the 2 m carry)
            R(True, "TakeOn", "Successful", 3, 50),                       # carry 45 -> 50 (+5)
            R(True, "Pass", "Successful", 5, 55, 70)]                     # carry 50 -> 55 (+5), pass +15
    assert v15.progress(rows, 0) == pytest.approx(2 + 13 + 5 + 5 + 15)


def test_a_backward_pass_counts_negative():
    rows = [R(True, "BallRecovery", "Successful", 0, 40), R(True, "Pass", "Successful", 1, 40, 30),
            R(True, "Pass", "Successful", 2, 30, 75)]
    assert v15.progress(rows, 0) == pytest.approx(-10 + 45)


def test_failed_actions_add_zero_and_do_not_stop_the_count():
    rows = [R(True, "BallRecovery", "Successful", 0, 30),
            R(True, "Pass", "Unsuccessful", 1, 30, 80),                   # adds 0
            R(False, "Aerial", "Unsuccessful", 2, 30),                    # opponent touch: next gap is not a carry
            R(True, "BallRecovery", "Successful", 3, 60),                 # not a carry (no +30)
            R(True, "TakeOn", "Unsuccessful", 4, 62),                     # carry 60 -> 62 (+2), then adds 0
            R(True, "BallRecovery", "Successful", 5, 66),                 # after a failed action: not a carry
            R(True, "Pass", "Successful", 6, 66, 96)]                     # +30, keeps counting
    assert v15.progress(rows, 0) == pytest.approx(2 + 30)


def test_only_the_first_10_seconds_count():
    rows = [R(True, "BallRecovery", "Successful", 0, 30), R(True, "Pass", "Successful", 9, 30, 50),
            R(True, "Pass", "Successful", 10.5, 50, 100)]
    assert v15.progress(rows, 0) == pytest.approx(20)


def test_counter_threshold_stays_30_m():
    p = pd.DataFrame({"start_type": ["regain"] * 3 + ["throw-in"], "start_x": [30] * 4,
                      "won_by": ["other regain"] * 3 + ["throw-in"], "advance_10s_m": [29.9, 30, 50, 50],
                      "duration_s": [8] * 4, "n_passes": [3] * 4})
    assert list(cl.np.asarray(__import__("context_v13").phase_label_v13(p))) == \
        ["transition other", "counter", "counter", "transition other"]


@built
def test_built_v15_keeps_v14_and_rule_1():
    p14 = pd.read_parquet(OUT / "possession_phases_v1_4.parquet")
    p = pd.read_parquet(OUT / "possession_phases_v1_5.parquet")
    pd.testing.assert_frame_equal(p[p14.columns], p14)
    new_counter = (p.phase_v1_5 == "counter") & ~p.recovered_after_brief_loss
    assert (p[new_counter].progress_10s_m >= cl.COUNTER_M).all()
    idx = p.set_index(["match_id", "poss_seq"])
    f = p[p.recovered_after_brief_loss]
    assert (f.phase_v1_5.values == idx.loc[list(zip(f.match_id, f.continues_poss_seq))].phase_v1_5.values).all()
    other = ~p.recovered_after_brief_loss & (p.phase_v1_3 != "counter") & (p.phase_v1_5_base != "counter")
    assert (p[other].phase_v1_5 == p[other].phase_v1_3).all()          # only the counter rule changed outside rule 1
    d = pd.read_csv(OUT / "counter_goals_lost_in_v1_4.csv")
    assert len(d) == d.goals.sum() == 96 and set(d.reason) <= {"rule 1 (brief loss)", "rule 2 (counter progression)",
                                                               "rule 2 (also flagged by rule 1)"}
