"""Regression tests for: own goals, event keys, placeholder locations, card recipients,
fouls won without a player, season tagging and the QA status order."""
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from extract import find_page, load  # noqa: E402
from parse import build_events, resolve_card_player  # noqa: E402
from verify import compare, metric_masks  # noqa: E402


def events_of(mid):
    d, path = load(find_page(mid))
    return d, build_events(d, mid, path.name, "test")


# 1. Own goals -------------------------------------------------------------------
def test_own_goal_is_not_a_shot_and_match_verifies():
    """1983554 Brighton 4-0 Aston Villa: Lindelof own goal at 7' used to add a shot."""
    d, ev = events_of(1983554)
    og = ev[ev.is_own_goal]
    assert len(og) == 1
    row = og.iloc[0]
    assert row.player_name == "Victor Lindelöf" and row.team == "Aston Villa" and row.minute == 7
    m = metric_masks(ev)
    assert not m["shots"][og.index].any()
    assert int(m["own_goals"][ev.team == "Aston Villa"].sum()) == 1
    assert int(m["own_goals"][ev.team == "Brighton"].sum()) == 0
    assert "shot_from_own_half" not in row.dq_flags
    assert compare(d, ev).ok.all()


# 2. Event keys ------------------------------------------------------------------
def test_event_uid_unique_while_event_id_reused():
    """1821376: an OffsideGiven event reuses a Pass's event_id; both are kept."""
    _, ev = events_of(1821376)
    assert ev.event_uid.is_unique
    reused = ev[ev.duplicated("event_id", keep=False)]
    assert len(reused) == 2
    assert set(reused.type) == {"OffsideGiven", "Pass"}
    assert (ev.event_uid == ev.match_id.astype(str) + "_" + ev.team_id.astype(str) + "_"
            + ev.team_event_id.astype(str)).all()
    # the OffsideGiven event has no second in the source; it stays empty, not 0
    assert reused[reused.type == "OffsideGiven"].second.isna().all()


# 3. Locations -------------------------------------------------------------------
def test_placeholder_locations_are_null():
    d, ev = events_of(1821376)
    assert ev[ev.type == "Card"].x_m.isna().all()
    raw_zero = {(e["teamId"], e["eventId"]) for e in d["events"]
                if e["type"]["displayName"] in ("PenaltyFaced", "CornerAwarded") and e["x"] == 0 and e["y"] == 0}
    keyed = ev.set_index(["team_id", "team_event_id"])
    for k in raw_zero:
        assert pd.isna(keyed.loc[k].x_m)
    ca = ev[ev.type == "CornerAwarded"]
    assert ca.x_m.notna().any()  # real CornerAwarded locations are kept
    assert not ((ev.x_m == 0) & (ev.y_m == 0)).any()


# 4. Cards -----------------------------------------------------------------------
def test_unattributed_card_4557_is_first_half_and_unknown():
    """1983566 Man Utd 0-1 Man City, Man City card at 45:57: no player in the event or
    the incident list, no related event, no foul within 5 s -> unknown."""
    _, ev = events_of(1983566)
    c = ev[(ev.type == "Card") & (ev.minute == 45) & (ev.second == 57)]
    assert len(c) == 1
    row = c.iloc[0]
    assert row.period == "FirstHalf"  # first-half added time, 45+1'
    assert row.team == "Man City"
    assert pd.isna(row.player_id)
    assert row.card_player_source == "unknown" and row.card_recipient == "unknown"
    assert row.card_type == "Yellow"
    assert "card_player_unknown" in row.dq_flags


def _ev(type_, team, minute, second, pid=None, outcome="Successful", eid=1, quals=(), period="FirstHalf", card=None):
    e = {"type": {"displayName": type_}, "teamId": team, "minute": minute, "second": second,
         "period": {"displayName": period}, "outcomeType": {"displayName": outcome}, "eventId": eid,
         "qualifiers": [{"type": {"displayName": n}, "value": v} for n, v in quals]}
    if pid is not None:
        e["playerId"] = pid
    if card:
        e["cardType"] = {"displayName": card}
    return e


def _page(events, incidents=()):
    return {"events": list(events), "home": {"incidentEvents": list(incidents)}, "away": {"incidentEvents": []}}


@pytest.mark.parametrize("case, expected", [
    ("event", (7, "event")),
    ("incident", (8, "incident")),
    ("related", (9, "related")),
    ("foul_5s", (10, "foul_5s")),
    ("two_fouls", (None, "unknown")),
    ("foul_6s", (None, "unknown")),
])
def test_card_resolution_steps(case, expected):
    card = _ev("Card", 1, 30, 10, card="Yellow", eid=50,
               quals=[("Yellow", None)] + ([("RelatedEventId", "40")] if case == "related" else []))
    events = [card]
    incidents = []
    if case == "event":
        card["playerId"] = 7
    elif case == "incident":
        inc = dict(card, playerId=8)
        incidents.append(inc)
    elif case == "related":
        events.append(_ev("Foul", 1, 29, 0, pid=9, outcome="Unsuccessful", eid=40))
    elif case == "foul_5s":
        events.append(_ev("Foul", 1, 30, 6, pid=10, outcome="Unsuccessful", eid=41))
        events.append(_ev("Foul", 2, 30, 6, pid=99, outcome="Successful", eid=42))  # other team: ignored
    elif case == "two_fouls":
        events.append(_ev("Foul", 1, 30, 6, pid=10, outcome="Unsuccessful", eid=41))
        events.append(_ev("Foul", 1, 30, 8, pid=11, outcome="Unsuccessful", eid=43))
    elif case == "foul_6s":
        events.append(_ev("Foul", 1, 30, 4, pid=10, outcome="Unsuccessful", eid=41))
    d = _page(events, incidents)
    by_key = {(e["teamId"], e["eventId"]): e for e in events}
    assert resolve_card_player(card, d, by_key) == expected


# 5. Fouls won without a player ---------------------------------------------------
def test_foul_won_without_player_is_left_empty():
    """1983547 Newcastle v Liverpool, Newcastle foul won at 0:06. Its partner (Liverpool's
    committed foul, linked by OppositeRelatedEvent) mirrors its location but records no
    fouled player, so the source cannot attribute it and the player stays empty."""
    d, ev = events_of(1983547)
    won = ev[(ev.type == "Foul") & (ev.outcome == "Successful") & (ev.minute == 0) & (ev.second == 6)]
    assert len(won) == 1 and pd.isna(won.iloc[0].player_id)
    assert "foul_won_unattributed" in won.iloc[0].dq_flags
    raw_partner = [e for e in d["events"] if e["type"]["displayName"] == "Foul"
                   and e["outcomeType"]["displayName"] == "Unsuccessful" and e["minute"] == 0 and e["second"] == 6]
    assert len(raw_partner) == 1
    p = raw_partner[0]
    assert "relatedPlayerId" not in p
    raw_won = [e for e in d["events"] if e["type"]["displayName"] == "Foul"
               and e["outcomeType"]["displayName"] == "Successful" and e["minute"] == 0 and e["second"] == 6][0]
    assert abs(raw_won["x"] - (100 - p["x"])) < 1 and abs(raw_won["y"] - (100 - p["y"])) < 1


# 6. QA status order -----------------------------------------------------------------
def test_qa_status_order():
    from qa_report import worst
    assert worst("PASS", "INFO") == "INFO"
    assert worst("INFO", "WARN") == "WARN"
    assert worst("WARN", "FAIL", "INFO") == "FAIL"


# Follow-up: fouls won via the partner's relatedPlayerId -----------------------------
from parse import recover_foul_won_player  # noqa: E402


def _foul(team, outcome, x, y, pid=None, rel=None, minute=10, second=0):
    e = _ev("Foul", team, minute, second, pid=pid, outcome=outcome)
    e.update(x=x, y=y)
    if rel is not None:
        e["relatedPlayerId"] = rel
    return e


def _foul_page(events):
    return {"events": events, "home": {"teamId": 1, "players": [{"playerId": 5}]},
            "away": {"teamId": 2, "players": [{"playerId": 9}]}}


def test_recover_fouled_player_accepts_only_a_sound_partner():
    won = _foul(1, "Successful", 30.0, 40.0)
    good = _foul(2, "Unsuccessful", 70.0, 60.0, pid=9, rel=5)            # rel 5 plays for team 1
    assert recover_foul_won_player(won, _foul_page([won, good])) == 5
    self_ref = _foul(2, "Unsuccessful", 70.0, 60.0, pid=9, rel=9)        # rel is the fouler
    assert recover_foul_won_player(won, _foul_page([won, self_ref])) is None
    not_mirrored = _foul(2, "Unsuccessful", 60.0, 60.0, pid=9, rel=5)
    assert recover_foul_won_player(won, _foul_page([won, not_mirrored])) is None
    no_rel = _foul(2, "Unsuccessful", 70.0, 60.0, pid=9)
    assert recover_foul_won_player(won, _foul_page([won, no_rel])) is None
    two = [won, good, _foul(2, "Unsuccessful", 70.0, 60.0, pid=9, rel=5, second=1)]
    assert recover_foul_won_player(won, _foul_page(two)) is None


@pytest.mark.parametrize("mid, minute, second", [(1983548, 95, 25), (1983840, 81, 7)])
def test_partner_related_player_is_the_fouler_so_nothing_is_filled(mid, minute, second):
    """In the source, the partner's relatedPlayerId is the fouling player himself (same as
    its playerId, on the other team), so the fouled player cannot be recovered."""
    d, ev = events_of(mid)
    won = ev[(ev.type == "Foul") & (ev.outcome == "Successful") & (ev.minute == minute) & (ev.second == second)]
    assert len(won) == 1 and pd.isna(won.iloc[0].player_id)
    assert "foul_won_unattributed" in won.iloc[0].dq_flags
    p = [e for e in d["events"] if e["type"]["displayName"] == "Foul" and e["outcomeType"]["displayName"] == "Unsuccessful"
         and e["minute"] == minute and abs(e["second"] - second) <= 1]
    assert len(p) == 1 and p[0]["relatedPlayerId"] == p[0]["playerId"]


# Follow-up: goal-mouth flags ---------------------------------------------------------
def test_goal_mouth_implausible_vs_clamped():
    """1983547: Wissa 43:43 crosses at 55.9 m (implausible, far from the touchline);
    Wissa 66:56 at 0.34 m (clamped to the edge of the scale)."""
    _, ev = events_of(1983547)
    w = ev[(ev.player_name == "Yoane Wissa") & ev.type.isin(["MissedShots", "SavedShot"])]
    a = w[(w.minute == 43) & (w.second == 43)].iloc[0]
    b = w[(w.minute == 66) & (w.second == 56)].iloc[0]
    assert "goal_mouth_y_implausible" in a.dq_flags and "goal_mouth_y_clamped" not in a.dq_flags
    assert "goal_mouth_y_clamped" in b.dq_flags and "goal_mouth_y_implausible" not in b.dq_flags


# Follow-up: QA helpers ---------------------------------------------------------------
def test_international_break_overlap():
    from qa_report import overlapping_break
    assert overlapping_break("2026-09-20", "2026-10-10") == "2026-09-21 to 2026-10-06"
    assert overlapping_break("2026-08-24", "2026-08-28") is None
    assert overlapping_break("2026-11-08", "2026-11-21") == "2026-11-09 to 2026-11-17"


def test_own_goal_credited_to_opponent_in_score():
    """1983554 Brighton 4-0 Aston Villa includes Lindelof's own goal."""
    from qa_report import goals_from_events
    d, ev = events_of(1983554)
    home, away = d["home"]["teamId"], d["away"]["teamId"]
    assert goals_from_events(ev, home, away) == (4, 0)
    g = ev[ev.type == "Goal"]
    assert (int((g.team_id == home).sum()), int((g.team_id == away).sum())) == (3, 1)  # naive crediting is wrong
