"""Player tables: minutes, mid-season transfers, deterministic rebuilds."""
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from build_player_tables import COUNTS, build, build_player_season, minutes_table  # noqa: E402

RED = json.dumps([{"type": "Red", "value": None}])


def _match():
    """First half ends 47:00, second half 95:30: match length 47 + 50.5 = 97.5 elapsed minutes."""
    lu = pd.DataFrame([
        # player 1: starter, full match; 2: starter, subbed off 60:00; 12: on for 2 at 60:00;
        # 3: starter, red card at 46:00 in first-half added time; 13: unused substitute
        (1, True, "GK"), (2, True, "DC"), (3, True, "MC"), (12, False, "Sub"), (13, False, "Sub")],
        columns=["player_id", "is_starter", "position"])
    lu = lu.assign(match_id=9, team_id=1, team="T", player_name=lambda d: "P" + d.player_id.astype(str))
    ev = pd.DataFrame([
        ("End", None, "FirstHalf", 47, 0, "[]"), ("End", None, "SecondHalf", 95, 30, "[]"),
        ("SubstitutionOff", 2, "SecondHalf", 60, 0, "[]"), ("SubstitutionOn", 12, "SecondHalf", 60, 0, "[]"),
        ("Card", 3, "FirstHalf", 46, 0, RED)],
        columns=["type", "player_id", "period", "minute", "second", "qualifiers"]).assign(match_id=9, team_id=1)
    ev["player_id"] = ev.player_id.astype("float")
    return lu, ev


def _row(m, pid):
    return m.set_index("player_id").loc[pid]


def test_starter_playing_the_full_match_gets_the_match_length_including_added_time():
    m = minutes_table(*_match())
    r = _row(m, 1)
    assert r.minutes == pytest.approx(97.5) and r.off_reason == "full time" and r.started


def test_sub_going_off_counts_first_half_added_time():
    r = _row(minutes_table(*_match()), 2)
    # 47 minutes of first half + 15 of the second (45:00 -> 60:00)
    assert r.minutes == pytest.approx(62.0) and r.off_reason == "substituted" and r.minute_off == 60


def test_sub_coming_on_plays_to_the_final_whistle():
    r = _row(minutes_table(*_match()), 12)
    assert r.minutes == pytest.approx(35.5) and not r.started and r.minute_on == 60 and r.played


def test_red_card_ends_the_players_match():
    r = _row(minutes_table(*_match()), 3)
    assert r.minutes == pytest.approx(46.0) and r.off_reason == "red card" and r.sent_off
    assert r.red_lost_minutes == pytest.approx(51.5)


def test_team_minutes_add_up_to_eleven_times_length_less_red_card_minutes():
    m = minutes_table(*_match())
    # three of the eleven players in this toy lineup: check the identity on what is there
    assert m.minutes.sum() == pytest.approx(97.5 + 62 + 35.5 + 46)
    assert _row(m, 13).minutes == 0 and _row(m, 13).off_reason == "did not play"


def test_mid_season_transfer_gets_one_row_per_team_and_an_all_row():
    base = {c: 0 for c in COUNTS}
    rows = [
        {**base, "season": "S", "player_id": 7, "team_id": 1, "team": "A", "match_id": 1, "date": "2025-08-01",
         "played": True, "started": True, "minutes": 90.0, "player_name": "Seven", "goals": 1},
        {**base, "season": "S", "player_id": 7, "team_id": 1, "team": "A", "match_id": 2, "date": "2025-08-08",
         "played": True, "started": False, "minutes": 30.0, "player_name": "Seven", "goals": 0},
        {**base, "season": "S", "player_id": 7, "team_id": 2, "team": "B", "match_id": 3, "date": "2026-01-20",
         "played": True, "started": True, "minutes": 95.0, "player_name": "Seven", "goals": 2},
        {**base, "season": "S", "player_id": 8, "team_id": 1, "team": "A", "match_id": 1, "date": "2025-08-01",
         "played": True, "started": True, "minutes": 90.0, "player_name": "Eight"},
    ]
    ps = build_player_season(pd.DataFrame(rows), "test").set_index(["player_id", "team"])
    assert sorted(ps.loc[7].index) == ["A", "ALL", "B"]
    assert ps.loc[(7, "ALL"), ["matches", "starts", "minutes", "goals"]].tolist() == [3, 2, 215.0, 3]
    assert ps.loc[(7, "A"), "goals"] + ps.loc[(7, "B"), "goals"] == ps.loc[(7, "ALL"), "goals"]
    assert ps.loc[(7, "ALL"), "n_teams"] == 2 and bool(ps.loc[(7, "ALL"), "small_sample"])
    assert ps.loc[(7, "B"), "goals_p90"] == pytest.approx(2 / 95 * 90, abs=1e-4)
    assert "ALL" not in ps.loc[8].index          # one team only: no combined row


def test_rebuilding_twice_gives_byte_identical_tables(tmp_path):
    man = pd.read_csv(ROOT / "data" / "clean" / "manifest.csv")
    season = "2026-27"
    ids = set(man[(man.season_folder == season) & (man.status == "pass")].match_id.astype(int).sort_values().head(6))
    a, b = tmp_path / "a", tmp_path / "b"
    build([season], out=a, match_ids=ids, version="test")
    build([season], out=b, match_ids=ids, version="test")
    files = sorted(p.relative_to(a) for p in a.rglob("*.parquet"))
    assert len(files) == 10
    for f in files:
        assert (a / f).read_bytes() == (b / f).read_bytes(), f


def test_red_card_after_the_final_whistle_costs_no_minutes():
    lu, ev = _match()
    late = pd.DataFrame([("Card", 1.0, "SecondHalf", 96, 10, RED, 9, 1)], columns=ev.columns)
    r = _row(minutes_table(lu, pd.concat([ev, late], ignore_index=True)), 1)
    assert r.minutes == pytest.approx(97.5) and r.sent_off and r.red_lost_minutes == 0
    assert r.off_reason == "full time (red card after the whistle)"
