"""Unit tests for the helper logic in src/qa_report.py."""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from qa_report import goals_from_events, infer_rounds  # noqa: E402


def test_infer_rounds_splits_on_three_day_gap():
    dates = pd.Series(["2026-08-21", "2026-08-22", "2026-08-24", "2026-08-28", "2026-08-31", "2026-09-12"])
    assert infer_rounds(dates).tolist() == [1, 1, 1, 2, 2, 3]


def _goal(team_id, own=False):
    q = [{"type": "OwnGoal", "value": None}] if own else []
    return {"type": "Goal", "team_id": team_id, "qualifiers": json.dumps(q)}


def test_own_goal_is_credited_to_the_opponent():
    ev = pd.DataFrame([_goal(1), _goal(1), _goal(2), _goal(2, own=True),
                       {"type": "Pass", "team_id": 1, "qualifiers": "[]"}])
    # home=1 scores 2 + 1 own goal by team 2; away=2 scores 1.
    assert goals_from_events(ev, 1, 2) == (3, 1)


from qa_report import _top, assists, league_table  # noqa: E402


def test_league_table_points_and_order():
    mt = pd.DataFrame({"home_team": ["A", "B", "C"], "away_team": ["B", "C", "A"],
                       "home_score": [2, 1, 0], "away_score": [0, 1, 3]})
    t = league_table(mt).set_index("team")
    assert t.loc["A", ["P", "W", "D", "L", "GF", "GA", "GD", "Pts"]].tolist() == [2, 2, 0, 0, 5, 0, 5, 6]
    assert t.loc["B", ["W", "D", "L", "Pts"]].tolist() == [0, 1, 1, 1]
    assert t.loc["C", ["W", "D", "L", "GF", "GA", "Pts"]].tolist() == [0, 1, 1, 1, 4, 1]
    # B and C level on 1 point; B has the better goal difference (-2 vs -3), so B is second.
    assert league_table(mt).team.tolist() == ["A", "B", "C"]
    assert int(t.W.sum()) == int(t.L.sum()) and int(t.Pts.sum()) == 3 * 2 + 2 * 1


def _ev(uid, team_event_id, player_id, type_, quals=(), team_id=1, own=False):
    return {"match_id": 9, "team_id": team_id, "team_event_id": team_event_id, "event_uid": uid,
            "player_id": player_id, "player_name": f"P{player_id}", "team": "T", "type": type_,
            "is_own_goal": own, "qualifiers": json.dumps(list(quals))}


def test_assist_is_the_event_named_by_related_event_id():
    ev = pd.DataFrame([
        _ev("a", 10, 7, "Pass"),
        _ev("b", 11, 8, "Goal", [{"type": "Assisted", "value": None}, {"type": "RelatedEventId", "value": "10"}]),
        _ev("c", 12, 8, "Goal"),                                                   # unassisted
        _ev("d", 13, 9, "Goal", [{"type": "Assisted", "value": None}, {"type": "RelatedEventId", "value": "99"}]),
        _ev("e", 10, 5, "Pass", team_id=2),                                        # same id, other team
    ])
    a, unresolved = assists(ev)
    assert a.player_id.tolist() == [7] and unresolved == 1


def test_top_keeps_ties_at_the_cut():
    df = pd.DataFrame({"player_id": [1, 1, 1, 2, 2, 3, 3, 4], "player_name": list("aaabbccd"), "team": ["T"] * 8})
    top = _top(df, "goals", n=2)
    assert top.player.tolist() == ["a", "b", "c"] and top["rank"].tolist() == [1, 2, 2]


from qa_report import clock  # noqa: E402


def test_clock_orders_by_period_before_minute():
    # A first-half 48:57 (long added time) comes before a second-half 48:12.
    assert clock("FirstHalf", 48, 57) < clock("SecondHalf", 48, 12)
    s = clock(pd.Series(["SecondHalf", "FirstHalf"]), pd.Series([48, 48]), pd.Series([12, 57]))
    assert s.iloc[1] < s.iloc[0]


from qa_report import rounds_with_rearranged  # noqa: E402


def test_rearranged_fixture_is_set_apart_from_the_rounds():
    rows = []
    teams = list("ABCDEFGHIJKL")
    for i in range(6):   # round 1 (Sat): 6 matches
        rows.append(("2026-08-15", teams[2 * i], teams[2 * i + 1]))
    rows.append(("2026-08-19", "A", "C"))   # midweek catch-up, alone
    for i in range(6):   # round 2 (Sat)
        rows.append(("2026-08-22", teams[(2 * i + 1) % 12], teams[(2 * i + 4) % 12]))
    m = pd.DataFrame(rows, columns=["date", "home", "away"]).assign(match_id=range(len(rows)))
    r = rounds_with_rearranged(m).set_index("match_id")
    assert r.loc[6, "round"] != r.loc[6, "round"]          # NaN: rearranged
    assert set(r.loc[0:5, "round"]) == {1} and set(r.loc[7:, "round"]) == {2}


def test_team_playing_twice_splits_a_block():
    m = pd.DataFrame({"date": ["2026-08-15", "2026-08-16"], "home": ["A", "A"], "away": ["B", "C"],
                      "match_id": [1, 2]})
    assert rounds_with_rearranged(m, min_round=1)["round"].tolist() == [1, 2]
