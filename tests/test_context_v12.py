"""context-v1.2: phases need a real open-play turnover for counter / high regain (never a restart); the revised
offside measures; offside_line_m deprecated (kept, unused downstream); earlier outputs unchanged."""
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))
import context_layer as cl  # noqa: E402
import context_v12 as v12  # noqa: E402
from test_context import A, E, H, handmade  # noqa: E402

OUT = ROOT / "data" / "context"
built = pytest.mark.skipif(not (OUT / "team_match_style_v1_2.parquet").exists(), reason="context v1.2 not built")


# ------------------------------------------------------------------------------------------------ phases
def test_phase_rule_v12_on_handmade_possessions():
    p = pd.DataFrame([
        # start_type, start_x, won_by, turnover_event, advance_10s_m, duration_s, n_passes -> expected
        ("corner", 105, "set piece", False, 0, 30, 10, "set piece"),
        ("free kick", 60, "set piece", False, 0, 3, 1, "set piece"),
        ("penalty", 94, "set piece", False, 0, 1, 0, "set piece"),
        ("regain", 30, "other regain", True, 35, 8, 3, "counter"),
        ("regain", 30, "other regain", False, 35, 8, 3, "transition other"),   # no tackle/interception/recovery/duel
        ("regain", 30, "other regain", False, 35, 25, 3, "settled attack"),
        ("regain", 75, "high regain", True, 5, 4, 1, "high regain"),
        ("regain", 75, "high regain", False, 5, 4, 1, "transition other"),
        ("goal kick", 5, "set piece", True, 60, 9, 2, "transition other"),     # a restart never starts a turnover
        ("goal kick", 5, "set piece", False, 10, 40, 12, "settled attack"),
        ("throw-in", 80, "throw-in", True, 5, 6, 1, "transition other"),
        ("throw-in", 30, "throw-in", False, 5, 21, 2, "settled attack"),
        ("free kick", 40, "set piece", True, 35, 8, 2, "transition other"),   # own-half free kick
        ("free kick", 40, "set piece", False, 5, 10, 8, "settled attack"),
        ("kick-off", 52, "set piece", False, 35, 9, 3, "transition other"),
    ], columns=["start_type", "start_x", "won_by", "turnover_event", "advance_10s_m", "duration_s", "n_passes", "expected"])
    assert list(v12.phase_label_v12(p)) == list(p.expected)


def test_turnover_event_detection_on_a_handmade_match():
    ev, mt, _ = handmade()
    p = cl.prepare(ev, mt, {"2024-25": set()})
    t = v12.match_turnovers(p).set_index("poss_seq").turnover_event
    # possessions: 0 home kick-off, 1 away Interception (turnover), 2 home BallRecovery after a home Tackle (turnover),
    # 3 away kick-off after the goal, 4 home second-half kick-off, 5 away corner
    assert list(t) == [False, True, True, False, False, False]


def test_a_won_aerial_counts_and_a_lost_one_does_not():
    assert v12.is_turnover_event(1, "Aerial", "Successful", 1)
    assert not v12.is_turnover_event(1, "Aerial", "Unsuccessful", 1)
    assert not v12.is_turnover_event(2, "Interception", "Successful", 1)        # the other team's event
    assert not v12.is_turnover_event(1, "Challenge", "Unsuccessful", 1)          # a lost tackle
    assert v12.is_turnover_event(1, "Tackle", "Successful", 1)


@built
def test_built_phases_v12_keep_earlier_columns_and_rules():
    p11 = pd.read_parquet(OUT / "possession_phases_v1_1.parquet")
    p = pd.read_parquet(OUT / "possession_phases_v1_2.parquet")
    pd.testing.assert_frame_equal(p[p11.columns], p11)
    restart = p.restart_type.isin(["throw-in", "goal kick", "free kick (own half)"])
    assert set(p[restart].phase_v1_2) <= {"settled attack", "transition other"}
    fast = p.phase_v1_2.isin(["counter", "high regain"])
    assert p[fast].turnover_event.all() and (p[fast].restart_type == "none").all()


# --------------------------------------------------------------------------------------- offside measures
@pytest.fixture(scope="module")
def offsides():
    ev, mt, fm = handmade()
    extra = [E(70, None, A, "OffsideGiven", 80, 34, outcome="Unsuccessful", period="SecondHalf", touch=False),
             E(70, 0, H, "OffsideProvoked", 23, 30, period="SecondHalf", touch=False),
             E(80, None, H, "OffsideGiven", 90, 34, outcome="Unsuccessful", period="SecondHalf", touch=False),
             E(80, 0, A, "OffsideProvoked", 13, 30, period="SecondHalf", touch=False)]
    ex = pd.DataFrame(extra)
    ex["match_id"], ex["event_uid"] = 1, [f"1_x{i}" for i in range(len(ex))]
    ex["player_id"] = ex.player_id.astype("Int64")
    end = ev.index[-1]
    ev = pd.concat([ev.iloc[:end], ex, ev.iloc[end:]], ignore_index=True)
    p = cl.prepare(ev, mt, {"2024-25": set()})
    poss = cl.match_possessions(p, {})
    tm = cl.team_match_style(p, poss, mt, fm, "test")
    import context_v11 as v11
    t11 = v11.build_measures(p, tm, weights={"tackles": .5, "interceptions": .1, "clearances": .3, "blocks": .1})["table"]
    return v12.add_offside_measures(t11, p).set_index("team_id")


def test_provoked_line_is_the_defenders_own_x_and_trap_usage_counts(offsides):
    h, a = offsides.loc[H], offsides.loc[A]
    assert h.provoked_line_height_m == 23 and a.provoked_line_height_m == 13     # own frame: not rotated
    assert h.offside_trap_usage == 1 and a.offside_trap_usage == 1
    assert h.offside_trap_usage_leading == 1 and a.offside_trap_usage_trailing == 1
    assert h.n_provoked_leading == 1 and np.isnan(h.provoked_line_height_m_level)


# ------------------------------------------------------------------------------------------- deprecation
def test_offside_line_is_deprecated_and_unused_downstream():
    assert "offside_line_m" in v12.DEPRECATED
    for f in (ROOT / "src" / "viz").glob("*.py"):
        assert "offside_line_m" not in f.read_text(encoding="utf-8"), f.name


@built
def test_deprecated_column_kept_and_registry_records_the_decision():
    t = pd.read_parquet(OUT / "team_match_style_v1_2.parquet")
    t11 = pd.read_parquet(OUT / "team_match_style_v1_1.parquet")
    pd.testing.assert_frame_equal(t[t11.columns], t11)                     # every earlier column unchanged
    assert "offside_line_m" in t and "offside_trap_usage" in t and (t.offside_trap_usage == t.offsides_against).all()
    reg = json.loads((OUT / "measure_registry_v1_2.json").read_text())
    assert "offside_line_m" in reg["deprecated"]
    kept = reg["provoked_line_height_m"]["kept"]
    rel = pd.read_csv(OUT / "reliability_split_half_v1_2.csv")
    r = rel[(rel.measure == "provoked_line_height_m") & rel.season.isin(cl.DEV)].split_half_r
    assert kept == bool((r >= v12.KEEP_RULE).all()) and ("provoked_line_height_m" in t) == kept


def test_earlier_outputs_and_model_files_unchanged():
    for rec_file in ("prior_v1_file_hashes.json", "prior_model_file_hashes.json", "prior_v1_1_file_hashes.json"):
        rec = json.loads((OUT / rec_file).read_text())
        for path, h in rec.items():
            assert hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == h, path
