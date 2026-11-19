"""context-v1.1: the manager loader with several spells, the page cross-check, the phase fix, the new block and
line measures on hand-made events (offside frame direction included), v1 outputs and xG / xPass files unchanged."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))
import context_layer as cl  # noqa: E402
import context_managers as cm  # noqa: E402
import context_v11 as v11  # noqa: E402
from test_context import A, E, H, handmade  # noqa: E402

OUT = ROOT / "data" / "context"
built = pytest.mark.skipif(not (OUT / "team_match_style_v1_1.parquet").exists(), reason="context v1.1 not built")
crossed = pytest.mark.skipif(not (OUT / "manager_by_match.parquet").exists(), reason="cross-check not run")


# ---------------------------------------------------------------------------------------------- managers
def _matches():
    d = pd.to_datetime(["2024-08-17", "2024-09-01", "2024-11-24", "2024-12-03", "2025-05-25",
                        "2024-08-18", "2025-05-25"])
    return pd.DataFrame({"team": ["Leicester"] * 5 + ["Man Utd"] * 2, "season": ["2024-25"] * 7, "date": d})


def _write(tmp_path, rows):
    p = tmp_path / "m.csv"
    pd.DataFrame(rows, columns=["team", "season", "manager", "role", "start_date", "end_date", "notes"]).to_csv(p, index=False)
    return p


def test_loader_accepts_several_spells_blank_dates_full_names_and_a_handover_day(tmp_path):
    p = _write(tmp_path, [("Leicester City", "2024-25", "M1", "permanent", "", "2024-11-25", ""),
                          ("Leicester City", "2024-25", "M2", "interim", "2024-11-25", "2024-11-30", "no match in spell"),
                          ("Leicester City", "2024-25", "M3", "permanent", "2024-12-01", "", ""),
                          ("Manchester United", "2024-25", "M4", "permanent", "", "", "")])
    df = cm.load_managers(p, _matches())
    assert list(df.team) == ["Leicester"] * 3 + ["Man Utd"]
    assert list(df.team_in_file) == ["Leicester City"] * 3 + ["Manchester United"]
    assert df.start_date.iloc[0] == "2024-08-17" and df.end_date.iloc[2] == "2025-05-25"     # blanks filled
    assert bool(df.start_filled.iloc[0]) and bool(df.end_filled.iloc[2]) and not df.start_filled.iloc[1]
    assert df.handover_day.iloc[0] == "2024-11-25" == df.handover_day.iloc[1]               # same-day handover, no match
    assert list(df.role) == ["permanent", "interim", "permanent", "permanent"]


@pytest.mark.parametrize("rows, message", [
    # a handover on a match day covers that match twice (the Southampton 2024-12-15 case)
    ([("Leicester City", "2024-25", "M1", "", "", "2024-11-24", ""), ("Leicester City", "2024-25", "M2", "", "2024-11-24", "", ""),
      ("Manchester United", "2024-25", "M4", "", "", "", "")], "spells overlap"),
    ([("Leicester City", "2024-25", "M1", "", "", "2024-11-01", ""), ("Leicester City", "2024-25", "M2", "", "2024-12-01", "", ""),
      ("Manchester United", "2024-25", "M4", "", "", "", "")], "covered by 0 spells"),
    ([("Leicester Town", "2024-25", "M1", "", "", "", ""), ("Manchester United", "2024-25", "M4", "", "", "", "")],
     "does not map"),
    ([("Leicester City", "2024-25", "M1", "", "2024-06-01", "", ""), ("Manchester United", "2024-25", "M4", "", "", "", "")],
     "outside the season"),
])
def test_loader_fails_clearly(tmp_path, rows, message):
    with pytest.raises(cm.ManagerTableError, match=message):
        cm.load_managers(_write(tmp_path, rows), _matches())


def test_names_compare_without_accents_and_with_full_page_names():
    assert cm.same_person("Marco Silva", "Marco Alexandre Saraiva da Silva")
    assert cm.same_person("Nuno Espírito Santo", "Nuno Herlander Simões Espírito Santo")
    assert cm.same_person("Vítor Pereira", "Vitor Manuel de Oliveira Lopes Pereira")
    assert not cm.same_person("Ruud van Nistelrooy", "Ruben Amorim") and not cm.same_person("Simon Rusk", None)


def test_cross_check_uses_the_page_where_they_disagree_and_flags_it():
    tm = pd.DataFrame({"match_id": [1, 2, 3, 4], "season": ["2024-25"] * 4, "team": ["X"] * 4, "team_id": [9] * 4,
                       "opponent": ["Y"] * 4, "home": [True] * 4,
                       "date": pd.to_datetime(["2024-08-17", "2024-09-01", "2024-10-01", "2024-11-01"])})
    spells = pd.DataFrame({"team": ["X", "X", "X"], "season": ["2024-25"] * 3, "manager": ["Marco Silva", "Ann Lee", "Bo Diaz"],
                           "start_date": ["2024-08-01", "2024-09-01", "2024-11-01"],
                           "end_date": ["2024-09-01", "2024-10-31", "2025-05-31"]})
    pages = pd.DataFrame({"match_id": [1, 2, 3, 4], "team_id": [9] * 4,
                          "page_manager": ["Marco Alexandre Saraiva da Silva", "Ann Lee", "Cy Ray", None]})
    m = cm.manager_by_match(spells, pages, tm, version="test").set_index("match_id")
    # match 1: two spells cover 2024-09-01? no - match 1 is 08-17 (Silva only), agrees despite the long page name
    assert m.loc[1, "source"] == "both agree" and m.loc[1, "manager"] == "Marco Silva" and not m.loc[1, "disagreement"]
    # match 2 (2024-09-01) is covered by two spells: the table is ambiguous, the page names one of them
    assert m.loc[2, "table_ambiguous"] and m.loc[2, "manager"] == "Ann Lee" and not m.loc[2, "disagreement"]
    assert m.loc[3, "source"] == "page" and m.loc[3, "manager"] == "Cy Ray" and m.loc[3, "disagreement"]
    assert m.loc[3, "manager_table"] == "Ann Lee"                        # both values kept, neither overwritten
    assert m.loc[4, "source"] == "table" and m.loc[4, "manager"] == "Bo Diaz" and not m.loc[4, "disagreement"]


@crossed
def test_built_manager_by_match_covers_every_team_match():
    m = pd.read_parquet(OUT / "manager_by_match.parquet")
    assert len(m) == 1720 and m[["match_id", "team_id"]].drop_duplicates().shape[0] == 1720
    assert set(m.source) <= {"both agree", "page", "table"} and m.page_manager.notna().all()
    assert (m[m.disagreement].source == "page").all() and (m[m.source == "page"].manager == m[m.source == "page"].page_manager).all()
    assert set(m.context_version) == {"context-v1.1"}


# ------------------------------------------------------------------------------------------------ phases
def test_phase_rule_v11_on_handmade_possessions():
    p = pd.DataFrame([
        # start_type, start_x, won_by, advance_10s_m, duration_s, n_passes -> restart_type, phase v1.1
        ("corner", 105, "set piece", 0, 30, 10, "corner", "set piece"),
        ("free kick", 60, "set piece", 0, 30, 10, "free kick (attacking half)", "set piece"),
        ("penalty", 94, "set piece", 0, 1, 0, "penalty", "set piece"),
        ("free kick", 40, "set piece", 35, 8, 2, "free kick (own half)", "counter"),
        ("free kick", 40, "set piece", 5, 25, 4, "free kick (own half)", "settled attack"),
        ("throw-in", 80, "throw-in", 5, 6, 1, "throw-in", "high regain"),
        ("throw-in", 30, "throw-in", 5, 6, 2, "throw-in", "transition other"),
        ("goal kick", 5, "set piece", 50, 9, 2, "goal kick", "counter"),
        ("goal kick", 5, "set piece", 10, 40, 12, "goal kick", "settled attack"),
        ("kick-off", 52, "set piece", 35, 9, 3, "kick-off", "transition other"),   # kick-offs keep v1 rules
        ("regain", 75, "high regain", 10, 3, 1, "none", "high regain"),
    ], columns=["start_type", "start_x", "won_by", "advance_10s_m", "duration_s", "n_passes", "restart", "expected"])
    assert list(v11.restart_type(p)) == list(p.restart)
    assert list(v11.phase_label_v11(p)) == list(p.expected)


@built
def test_built_phases_keep_v1_columns_and_set_piece_definition():
    v1 = pd.read_parquet(OUT / "possession_phases.parquet")
    p = pd.read_parquet(OUT / "possession_phases_v1_1.parquet")
    pd.testing.assert_frame_equal(p[v1.columns], v1)
    sp = p[p.phase_v1_1 == "set piece"]
    assert set(sp.restart_type) == {"corner", "free kick (attacking half)", "penalty"}
    assert not set(p[p.restart_type.isin(["throw-in", "goal kick", "free kick (own half)"])].phase_v1_1) & {"set piece"}


# ---------------------------------------------------------------------------------------------- measures
W = {"tackles": 0.5, "interceptions": 0.1, "clearances": 0.3, "blocks": 0.1}


@pytest.fixture(scope="module")
def measured():
    ev, mt, fm = handmade()
    extra = [  # second half, home leading 1-0: away caught offside at x 80 (away frame); later home caught at x 90
        E(70, 0, A, "OffsidePass", 60, 34, 80, 34, period="SecondHalf", touch=False),
        E(70, None, A, "OffsideGiven", 80, 34, outcome="Unsuccessful", period="SecondHalf", touch=False),
        E(70, 0, H, "OffsideProvoked", 23, 34, period="SecondHalf", touch=False),
        E(80, 0, H, "OffsidePass", 70, 34, 90, 34, period="SecondHalf", touch=False),
        E(80, None, H, "OffsideGiven", 90, 34, outcome="Unsuccessful", period="SecondHalf", touch=False),
        E(80, 0, A, "OffsideProvoked", 13, 34, period="SecondHalf", touch=False),
    ]
    ex = pd.DataFrame(extra)
    ex["match_id"], ex["event_uid"] = 1, [f"1_x{i}" for i in range(len(ex))]
    ex["player_id"] = ex.player_id.astype("Int64")
    end = ev.index[-1]                                         # keep the final whistle last
    ev = pd.concat([ev.iloc[:end], ex, ev.iloc[end:]], ignore_index=True)
    p = cl.prepare(ev, mt, {"2024-25": set()})
    poss = cl.match_possessions(p, {})
    tm = cl.team_match_style(p, poss, mt, fm, "test")
    res = v11.build_measures(p, tm, weights=W)
    return res["table"].set_index("team_id"), res["receptions"], tm


def test_height_by_type_and_mix_adjusted_height(measured):
    t, _, _ = measured
    h, a = t.loc[H], t.loc[A]
    assert h.tackle_height_m == 65 and h.clearance_height_m == 10
    assert np.isnan(h.interception_height_m) and np.isnan(h.block_action_height_m)
    assert h.block_height_mix_m == pytest.approx((0.5 * 65 + 0.3 * 10) / 0.8)      # missing types left out
    assert a.interception_height_m == 20 and a.block_height_mix_m == 20
    assert h.block_height_m == 37.5                                                  # v1 column unchanged


def test_offside_line_is_in_the_defending_teams_frame(measured):
    t, _, _ = measured
    h, a = t.loc[H], t.loc[A]
    assert h.offsides_against == 1 and h.offside_line_m == 25.0                     # away caught at 80 -> 105 - 80
    assert a.offsides_against == 1 and a.offside_line_m == 15.0                     # home caught at 90 -> 105 - 90
    assert h.n_offsides_against_leading == 1 and a.n_offsides_against_trailing == 1  # defending team's game state
    assert np.isnan(h.offside_line_m_level)


def test_opponent_reception_depth(measured):
    t, rec, _ = measured
    h, a = t.loc[H], t.loc[A]
    # home defends away's completed open-play passes: 22->40 and the 52->45 kick-off pass: received at 65 and 60
    assert h.n_recv == 2 and h.recv_mean_x_m == 62.5 and h.recv_share_def_third == 0
    # away defends home's completed passes: ends at 60, 75, 50, 45 -> received at 45, 30, 55, 60
    assert a.n_recv == 4 and a.recv_mean_x_m == 47.5 and a.recv_share_def_third == 0.25
    assert a.recv_share_behind_block == 0                                          # block 20: nothing below 15
    assert h.opp_crosses == 1 and h.opp_completed_op_crosses == 0                   # the away corner is a cross
    r = rec.set_index("team_id")
    assert set(r.loc[A].x) == {45.0, 30.0, 55.0, 60.0}


def test_new_measures_split_by_state_and_sum_to_totals(measured):
    t, _, _ = measured
    for c in v11.NEW_COMPONENTS:
        assert np.allclose(t[[f"{c}_{s}" for s in cl.STATES]].sum(axis=1), t[c]), c


# ----------------------------------------------------------------------------------------------- built
@built
def test_v1_columns_are_unchanged_and_new_counts_verified():
    v1 = pd.read_parquet(OUT / "team_match_style.parquet")
    t = pd.read_parquet(OUT / "team_match_style_v1_1.parquet")
    pd.testing.assert_frame_equal(t[v1.columns], v1)
    assert set(t.context_version_v1_1) == {"context-v1.1"}
    v = pd.read_csv(OUT / "verification_v1_1.csv")
    assert (v.mismatches == 0).all() and len(v) == 9 and (v.team_matches == 1720).all()
    w = json.loads((OUT / "mix_weights_v1_1.json").read_text())
    assert w["fit_seasons"] == cl.DEV and abs(sum(w["weights"].values()) - 1) < 1e-12


def test_v1_outputs_manager_file_and_model_files_unchanged():
    for rec_file in ("prior_v1_file_hashes.json", "prior_model_file_hashes.json"):
        rec = json.loads((OUT / rec_file).read_text())
        for path, h in rec.items():
            assert hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == h, path
