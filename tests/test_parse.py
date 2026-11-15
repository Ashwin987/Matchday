"""Unit tests for src/parse.py against the saved page for match 1983850."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))
from extract import extract_object, find_page, load  # noqa: E402
from parse import build_events  # noqa: E402

MATCH_FILE = find_page(1983850)


@pytest.fixture(scope="module")
def events():
    d, path = load(MATCH_FILE)
    return build_events(d, 1983850, path.name, "test")


def test_mainoo_7935_tackle_is_unsuccessful(events):
    ev = events[(events.player_name == "Kobbie Mainoo")
                & (events.minute == 79) & (events.second == 35)]
    assert len(ev) == 1
    row = ev.iloc[0]
    assert row.type == "Tackle"
    assert row.outcome == "Unsuccessful"


def test_barkley_8128_shot_is_flagged(events):
    ev = events[(events.player_name == "Ross Barkley")
                & (events.minute == 81) & (events.second == 28) & (events.type == "MissedShots")]
    assert len(ev) == 1
    flags = set(ev.iloc[0].dq_flags)
    # goal_mouth_y 0.54 m: within 1 m of the touchline -> clamped, not implausible
    assert {"shot_blocked_behind_shot", "goal_mouth_y_clamped"} <= flags
    assert "goal_mouth_y_implausible" not in flags


def test_dq_flags_only_on_barkley(events):
    flagged = events[events.dq_flags.map(len) > 0]
    assert flagged.player_name.tolist() == ["Ross Barkley"]


def test_abs_frame_mirrors_away(events):
    shots = events[events.type.isin({"SavedShot", "MissedShots", "Goal", "ShotOnPost"})]
    home = shots[shots.team == "Man Utd"]
    away = shots[shots.team == "Aston Villa"]
    assert (home.x_abs == home.x_m).all() and (home.y_abs == home.y_m).all()
    assert ((away.x_abs - (105 - away.x_m)).abs() < 1e-9).all()
    assert ((away.y_abs - (68 - away.y_m)).abs() < 1e-9).all()
    assert home.x_abs.mean() > 52.5 > away.x_abs.mean()


def test_page_totals_match():
    import check_totals
    import pandas as pd
    d, path = load(MATCH_FILE)
    ev = build_events(d, 1983850, path.name, "test")
    t = check_totals.table(ev)
    defined = t[~t.metric.str.contains(r"\(")]
    assert (defined.parsed == defined.page).all(), defined.to_string()
    assert isinstance(ev, pd.DataFrame)


def test_extract_ignores_braces_inside_strings():
    text = 'var x = { matchCentreData: {"a": "}{", "b": {"c": 1}}, other: 2 };'
    assert extract_object(text) == {"a": "}{", "b": {"c": 1}}
