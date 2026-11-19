"""Phases v1.3: counter / high regain start from ANY open-play change of possession, never from a restart; speed
and location rules unchanged; restarts follow v1.2; earlier outputs unchanged."""
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))
import context_layer as cl  # noqa: E402
import context_v13 as v13  # noqa: E402
from test_context import A, H, handmade  # noqa: E402

OUT = ROOT / "data" / "context"
built = pytest.mark.skipif(not (OUT / "possession_phases_v1_3.parquet").exists(), reason="phases v1.3 not built")


def test_phase_rule_v13_on_handmade_possessions():
    p = pd.DataFrame([
        # start_type, start_x, won_by, advance_10s_m, duration_s, n_passes -> expected
        ("corner", 105, "set piece", 0, 30, 10, "set piece"),
        ("free kick", 60, "set piece", 0, 3, 1, "set piece"),
        ("penalty", 94, "set piece", 0, 1, 0, "set piece"),
        # any open-play change counts, whatever caused it (no tackle / interception needed)
        ("regain", 30, "other regain", 30, 8, 3, "counter"),
        ("regain", 30, "other regain", 29.9, 8, 3, "transition other"),       # speed rule kept
        ("regain", 30, "other regain", 10, 25, 3, "settled attack"),
        ("regain", 70, "high regain", 5, 4, 1, "high regain"),              # location rule kept (x >= 70)
        ("regain", 69.9, "high regain", 5, 4, 1, "transition other"),
        ("regain", 75, "high regain", 31, 4, 1, "counter"),                 # counter checked before high regain
        # restarts never start one, wherever and however fast (v1.2 handling)
        ("goal kick", 5, "set piece", 60, 9, 2, "transition other"),
        ("goal kick", 5, "set piece", 10, 40, 12, "settled attack"),
        ("throw-in", 80, "throw-in", 40, 6, 1, "transition other"),
        ("throw-in", 30, "throw-in", 5, 21, 2, "settled attack"),
        ("free kick", 40, "set piece", 35, 8, 2, "transition other"),       # own-half free kick
        ("kick-off", 52, "set piece", 35, 9, 3, "transition other"),
        ("kick-off", 52, "set piece", 5, 20, 3, "settled attack"),
    ], columns=["start_type", "start_x", "won_by", "advance_10s_m", "duration_s", "n_passes", "expected"])
    assert list(v13.phase_label_v13(p)) == list(p.expected)


@pytest.mark.parametrize("window, how", [
    ([(2, "Pass", "Successful"), (2, "Pass", "Unsuccessful"), (1, "BallRecovery", "Successful")], "failed or intercepted pass"),
    ([(2, "Pass", "Successful"), (1, "Interception", "Successful")], "failed or intercepted pass"),
    ([(2, "Dispossessed", "Successful"), (1, "Tackle", "Successful"), (1, "Pass", "Successful")], "dispossession"),
    ([(2, "TakeOn", "Unsuccessful"), (1, "Tackle", "Successful"), (1, "Pass", "Successful")], "lost duel or take-on"),
    ([(2, "Aerial", "Unsuccessful"), (1, "Aerial", "Successful"), (1, "Pass", "Successful")], "lost duel or take-on"),
    ([(2, "Pass", "Successful"), (1, "Clearance", "Successful"), (1, "BallRecovery", "Successful")], "our defensive action"),
    ([(2, "Pass", "Successful"), (1, "KeeperPickup", "Successful")], "our defensive action"),
    ([(2, "BallTouch", "Unsuccessful"), (1, "BallRecovery", "Successful")], "loose ball collected"),
])
def test_began_how_labels(window, how):
    assert v13.began_how(window, 1) == how


def test_handmade_match_beginnings_and_phases():
    ev, mt, _ = handmade()
    p = cl.prepare(ev, mt, {"2024-25": set()})
    b = v13.match_beginnings(p).set_index("poss_seq")
    # away interception after the home failed pass; home recovery after the away failed pass
    assert b.began_how[1] == "failed or intercepted pass" and b.began_how[2] == "failed or intercepted pass"
    poss = cl.match_possessions(p, {})
    poss["n_passes"] = poss.n_passes
    assert list(v13.phase_label_v13(poss)) == ["transition other", "transition other", "high regain",
                                               "transition other", "settled attack", "set piece"]
    assert list(v13.open_play_change(poss)) == [False, True, True, False, False, False]
    assert {H, A} == set(poss.team_id)


@built
def test_built_phases_v13_follow_the_rule_and_keep_v12_columns():
    p12 = pd.read_parquet(OUT / "possession_phases_v1_2.parquet")
    p = pd.read_parquet(OUT / "possession_phases_v1_3.parquet")
    pd.testing.assert_frame_equal(p[p12.columns], p12)
    fast = p.phase_v1_3.isin(["counter", "high regain"])
    assert (p[fast].restart_type == "none").all() and p[fast].won_by.isin(cl.REGAIN).all()
    assert not p[fast].began_how.str.startswith("restart").any()
    restart = p.restart_type.isin(["throw-in", "goal kick", "free kick (own half)", "kick-off"])
    assert (p[restart].phase_v1_3 == p[restart].phase_v1_2).all()          # restarts follow v1.2
    assert (p.phase_v1_3 == "set piece").sum() == (p.phase_v1_2 == "set piece").sum()
    assert (pd.read_csv(OUT / "phase_v1_3_examples.csv").groupby("phase_v1_3").size() == 5).all()
