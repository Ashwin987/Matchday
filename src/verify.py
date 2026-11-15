"""Compare events-derived counts with the stats block embedded in the same page.

Metric definitions (found on match 1983850, see tests/check_totals.py):
  passes        Pass events not tagged Cross, ThrowIn or KeeperThrow  vs passesTotal
  shots         SavedShot, MissedShots, Goal, ShotOnPost, own goals
                excluded                                              vs shotsTotal
  tackles       Tackle + Challenge                                    vs tacklesTotal
  touches       events with isTouch                                   vs touches
  interceptions Interception events                                   vs interceptions
  clearances    Clearance events without BlockedCross + Punch events  vs clearances
  fouls         Foul events with outcome Unsuccessful (committed)     vs foulsCommited
  offsides      OffsideGiven events                                   vs offsidesCaught
  dribbles attempted  TakeOn events without the OverRun qualifier     vs dribblesAttempted
  aerial duels  Aerial events + Foul events tagged AerialFoul         vs aerialsTotal
  aerial duels won  Successful Aerial + successful AerialFoul fouls   vs aerialsWon
The last three were found by reconciliation against 103 matches (100% at team and
player level): the page leaves out OverRun take-ons (ball knocked too far, no duel)
and counts fouls in aerial duels as aerial duels.

Information only (no page key to verify against, so never quarantines):
  own_goals     Goal events tagged OwnGoal, credited to the player/team who put the
                ball in their own net. The page's team and player stats have no
                own-goal key (checked on 103 pages); only the event-type map has
                goalOwn (satisfiedEventsTypes id 23).
"""
import json

import pandas as pd

PASS_EXCLUDE = {"Cross", "ThrowIn", "KeeperThrow"}
SHOT_TYPES = {"SavedShot", "MissedShots", "Goal", "ShotOnPost"}

# metric -> key in the page's stats block (team and player level).
STAT_KEY = {
    "passes": "passesTotal", "shots": "shotsTotal", "tackles attempted": "tacklesTotal",
    "touches": "touches", "interceptions": "interceptions", "clearances": "clearances",
    "fouls": "foulsCommited", "offsides": "offsidesCaught",
    "dribbles attempted": "dribblesAttempted", "aerial duels": "aerialsTotal",
    "aerial duels won": "aerialsWon",
}


def _qset(s: str) -> set:
    return {q["type"] for q in json.loads(s)}


def metric_masks(ev: pd.DataFrame) -> dict[str, pd.Series]:
    q = ev.qualifiers.map(_qset)
    own_goal = (ev.type == "Goal") & q.map(lambda s: "OwnGoal" in s)
    aerial = (ev.type == "Aerial") | ((ev.type == "Foul") & q.map(lambda s: "AerialFoul" in s))
    return {
        "passes": (ev.type == "Pass") & q.map(lambda s: not s & PASS_EXCLUDE),
        # An own goal is a Goal event by the conceding player; WhoScored does not count
        # it as a shot. Found by reconciliation: 13 matches, each +1 shot exactly on
        # the own-goal scorer until this exclusion.
        "shots": ev.type.isin(SHOT_TYPES) & ~own_goal,
        "tackles attempted": ev.type.isin({"Tackle", "Challenge"}),
        "touches": ev.is_touch.astype(bool),
        "interceptions": ev.type == "Interception",
        # WhoScored leaves blocked crosses (Clearance tagged BlockedCross) out of its
        # clearance count but includes keeper punches whatever their outcome; this
        # matches satisfiedEventsTypes ID 95 (clearanceTotal). Rule found by
        # reconciliation against 5 matches (1821376, 1903356, 1903449, 1983838, 1983850).
        "clearances": ((ev.type == "Clearance") & q.map(lambda s: "BlockedCross" not in s))
                      | (ev.type == "Punch"),
        "fouls": (ev.type == "Foul") & (ev.outcome == "Unsuccessful"),
        "offsides": ev.type == "OffsideGiven",
        "dribbles attempted": (ev.type == "TakeOn") & q.map(lambda s: "OverRun" not in s),
        "aerial duels": aerial,
        "aerial duels won": aerial & (ev.outcome == "Successful"),
        "own_goals": own_goal,  # information only: not in STAT_KEY, not verified
    }


def _stat(stats: dict, key: str) -> int:
    return int(round(sum((stats.get(key) or {}).values())))


def compare(d: dict, ev: pd.DataFrame) -> pd.DataFrame:
    """Every team and player comparison, one row each, with an `ok` column."""
    masks = metric_masks(ev)
    rows = []
    for side in ("home", "away"):
        team = d[side]
        tid = team["teamId"]
        on_team = ev.team_id == tid
        for metric, key in STAT_KEY.items():
            parsed = int((masks[metric] & on_team).sum())
            page = _stat(team["stats"], key)
            rows.append({"level": "team", "team": team["name"], "player_id": None,
                         "player_name": None, "metric": metric, "parsed": parsed, "page": page})
        for pl in team["players"]:
            mine = ev.player_id == pl["playerId"]
            for metric, key in STAT_KEY.items():
                parsed = int((masks[metric] & mine).sum())
                page = _stat(pl.get("stats", {}), key)
                rows.append({"level": "player", "team": team["name"], "player_id": pl["playerId"],
                             "player_name": pl["name"], "metric": metric,
                             "parsed": parsed, "page": page})
    out = pd.DataFrame(rows)
    out["player_id"] = out["player_id"].astype("Int64")
    out["difference"] = out.parsed - out.page
    out["ok"] = out.difference == 0
    return out
