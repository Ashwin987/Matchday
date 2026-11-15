"""Saved WhoScored page -> events / lineups / formations / match tables.

Source coordinates (verified on match 1983850, see README):
  x, y, endX, endY, blockedX, blockedY are 0-100 percentages of pitch length/width.
  WhoScored already normalises every event to the acting team attacking left to
  right (x=100 is the opponent goal) in BOTH halves, so no second-half flip is
  needed. y=100 is the acting team's left touchline (left-backs average y~87),
  i.e. the top of a pitch drawn attacking left to right, so y is not flipped.
Own frame (x_m, y_m, end_x_m, end_y_m): metres on 105 x 68, x * 1.05, y * 0.68.
Absolute frame (x_abs, ...): HOME attacks left to right; away events are
  mirrored (x -> 105 - x, y -> 68 - y). Same in both halves.
goal_mouth_y is the across-goal position on the same 0-100 width scale (posts at
~45.2 and ~54.8) and is converted to metres like y; goal_mouth_z is kept raw
(source units, height in the goal frame).

`python src/parse.py` parses the first saved page into data/clean/ (single-match
mode); src/batch.py is the multi-match pipeline.
"""
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from extract import ROOT, load, page_meta, read_text  # noqa: E402

CLEAN = ROOT / "data" / "clean"
PITCH_X, PITCH_Y = 105.0, 68.0

# Bookkeeping events whose x/y are placeholders (0, 0), not real locations.
NO_LOCATION = {"Start", "End", "FormationSet", "FormationChange",
               "SubstitutionOn", "SubstitutionOff", "Card"}
# Types whose location is real except when the source writes the (0, 0) placeholder.
ZERO_IS_PLACEHOLDER = {"PenaltyFaced", "CornerAwarded"}
CARD_FOUL_WINDOW_S = 5  # step c fallback: same-team foul committed at most this long before the card
# Bookkeeping events that legitimately have no player.
NO_PLAYER = {"Start", "End", "FormationSet", "FormationChange"}
SHOT_TYPES = {"SavedShot", "MissedShots", "Goal", "ShotOnPost"}
POSTS_M = (PITCH_Y / 2 - 3.66, PITCH_Y / 2 + 3.66)
# Plausible goal-line crossing for any shot: within the penalty-area width.
GOAL_MOUTH_Y_PLAUSIBLE_M = (PITCH_Y / 2 - 20.16, PITCH_Y / 2 + 20.16)
GOAL_MOUTH_CLAMP_M = 1.0  # within 1 m of 0 or 68: value pinned to the scale edge


def _mx(v):
    return None if v is None else round(float(v) * PITCH_X / 100, 2)


def _my(v):
    return None if v is None else round(float(v) * PITCH_Y / 100, 2)


def _qualifiers(e: dict) -> str:
    return json.dumps([{"type": q["type"]["displayName"], "value": q.get("value")}
                       for q in e.get("qualifiers", [])])


def _secs(e: dict) -> int | None:
    if e.get("second") is None:
        return None
    return e["minute"] * 60 + e["second"]


def card_type(e: dict) -> str | None:
    ct = (e.get("cardType") or {}).get("displayName")
    if ct:
        return ct
    q = {x["type"]["displayName"] for x in e.get("qualifiers", [])}
    for name in ("SecondYellow", "Red", "Yellow"):
        if name in q:
            return name
    return None


def resolve_card_player(e: dict, d: dict, by_team_event: dict) -> tuple[int | None, str]:
    """Player for a Card event and the step that found it.

    event      the raw Card event has a playerId (normal case)
    incident   b. the page's incident list has the same card with a playerId
    related    c. the card's RelatedEventId qualifier points to a foul with a player
    foul_5s    c. exactly one same-team foul committed in the 5 s before the card
    unknown    d. unresolved; counted for the team, not for any player
    (Step a, a playerId dropped by the parser, was checked: the raw events carry none.)
    """
    if e.get("playerId") is not None:
        return e["playerId"], "event"
    ct, team, period = card_type(e), e["teamId"], e["period"]["displayName"]
    incidents = d["home"].get("incidentEvents", []) + d["away"].get("incidentEvents", [])
    for i in incidents:
        if (i["type"]["displayName"] == "Card" and i.get("playerId") is not None and i["teamId"] == team
                and i["period"]["displayName"] == period and i["minute"] == e["minute"]
                and i.get("second") == e.get("second") and card_type(i) == ct):
            return i["playerId"], "incident"
    for q in e.get("qualifiers", []):
        if q["type"]["displayName"] == "RelatedEventId" and q.get("value") is not None:
            rel = by_team_event.get((team, int(q["value"])))
            if rel is not None and rel.get("playerId") is not None:
                return rel["playerId"], "related"
    t = _secs(e)
    if t is not None:
        cands = [x for x in d["events"]
                 if x["type"]["displayName"] == "Foul" and x["teamId"] == team
                 and x.get("outcomeType", {}).get("displayName") == "Unsuccessful"
                 and x["period"]["displayName"] == period and x.get("playerId") is not None
                 and _secs(x) is not None and 0 <= t - _secs(x) <= CARD_FOUL_WINDOW_S]
        if len(cands) == 1:
            return cands[0]["playerId"], "foul_5s"
    return None, "unknown"


MIRROR_TOL = 2.0  # source units (0-100): partner fouls sit at mirrored points


def recover_foul_won_player(e: dict, d: dict) -> int | None:
    """Fouled player for a Successful Foul (foul won) that has no playerId.

    The partner is the other team's Unsuccessful Foul (foul committed) in the same
    period within 1 s. It is used only if there is exactly one partner, it carries
    relatedPlayerId, its location mirrors this event's (x ~ 100 - x', y ~ 100 - y'),
    and that player is in this team's lineup. Otherwise None.
    """
    t = _secs(e)
    if t is None:
        return None
    partners = [x for x in d["events"]
                if x["type"]["displayName"] == "Foul" and x["teamId"] != e["teamId"]
                and x.get("outcomeType", {}).get("displayName") == "Unsuccessful"
                and x["period"]["displayName"] == e["period"]["displayName"]
                and _secs(x) is not None and abs(_secs(x) - t) <= 1]
    if len(partners) != 1:
        return None
    p = partners[0]
    rel = p.get("relatedPlayerId")
    if rel is None:
        return None
    if abs(e["x"] + p["x"] - 100) > MIRROR_TOL or abs(e["y"] + p["y"] - 100) > MIRROR_TOL:
        return None
    side = "home" if d["home"]["teamId"] == e["teamId"] else "away"
    if rel not in {pl["playerId"] for pl in d[side]["players"]}:
        return None
    return rel


def dq_flags(r: dict) -> list[str]:
    """Known data problems for one event row. Flags only; nothing is dropped."""
    f = []
    if r["type"] == "Card" and r["card_player_source"] == "unknown":
        f.append("card_player_unknown")
    elif r["player_id_source"] == "foul_partner":
        f.append("player_id_recovered")
    elif r["player_id"] is None and r["type"] == "Foul" and r["outcome"] == "Successful":
        f.append("foul_won_unattributed")
    elif r["player_id"] is None and r["type"] not in NO_PLAYER:
        f.append("missing_player_id")
    for cx, cy in (("x_m", "y_m"), ("end_x_m", "end_y_m"), ("blocked_x", "blocked_y")):
        x, y = r[cx], r[cy]
        if x is not None and not (0 <= x <= PITCH_X and 0 <= y <= PITCH_Y):
            f.append(f"{cx.rsplit('_', 1)[0]}_off_pitch")
    # Own goals are Goal events at the scorer's own end; shot rules do not apply.
    if r["type"] in SHOT_TYPES and not r["is_own_goal"]:
        if r["blocked_x"] is not None and r["x_m"] is not None and r["blocked_x"] < r["x_m"]:
            f.append("shot_blocked_behind_shot")
        gy = r["goal_mouth_y"]
        if gy is not None:
            if not GOAL_MOUTH_Y_PLAUSIBLE_M[0] <= gy <= GOAL_MOUTH_Y_PLAUSIBLE_M[1]:
                # Within 1 m of a touchline the source has pinned the value to the edge
                # of its scale (clamped), rather than recording an implausible point.
                clamped = gy <= GOAL_MOUTH_CLAMP_M or gy >= PITCH_Y - GOAL_MOUTH_CLAMP_M
                f.append("goal_mouth_y_clamped" if clamped else "goal_mouth_y_implausible")
            if r["type"] == "Goal" and not POSTS_M[0] <= gy <= POSTS_M[1]:
                f.append("goal_outside_posts")
        if r["goal_mouth_z"] is not None and r["goal_mouth_z"] < 0:
            f.append("goal_mouth_z_negative")
        if r["x_m"] is not None and r["x_m"] < PITCH_X / 2:
            f.append("shot_from_own_half")
    return f


def build_events(d: dict, match_id: int, source_file: str, parsed_at: str) -> pd.DataFrame:
    home_id = d["home"]["teamId"]
    teams = {home_id: d["home"]["name"], d["away"]["teamId"]: d["away"]["name"]}
    names = {int(k): v for k, v in d["playerIdNameDictionary"].items()}
    by_team_event = {(e["teamId"], e.get("eventId")): e for e in d["events"]}
    rows = []
    for e in d["events"]:
        typ = e["type"]["displayName"]
        quals = {q["type"]["displayName"] for q in e.get("qualifiers", [])}
        located = typ not in NO_LOCATION and not (
            typ in ZERO_IS_PLACEHOLDER and e.get("x") == 0 and e.get("y") == 0)
        pid = e.get("playerId")
        pid_source = "event" if pid is not None else None
        ctype, csource = (card_type(e), None) if typ == "Card" else (None, None)
        if typ == "Card":
            pid, csource = resolve_card_player(e, d, by_team_event)
            pid_source = csource if pid is not None else None
        elif pid is None and typ == "Foul" and e.get("outcomeType", {}).get("displayName") == "Successful":
            pid = recover_foul_won_player(e, d)
            pid_source = "foul_partner" if pid is not None else None
        r = {
            "match_id": match_id,
            # Primary key. event_id is NOT unique: OffsideGiven events can reuse another
            # event's id. (team_id, team_event_id) is unique within a match, and it is
            # what RelatedEventId / OppositeRelatedEvent qualifiers point to.
            "event_uid": f"{match_id}_{e['teamId']}_{e.get('eventId')}",
            "event_id": e["id"],
            "team_event_id": e.get("eventId"),
            "period": e["period"]["displayName"],
            "minute": e.get("minute"),
            "second": e.get("second"),
            "expanded_minute": e.get("expandedMinute"),
            "team_id": e["teamId"],
            "team": teams.get(e["teamId"]),
            "player_id": pid,
            # event | incident | related | foul_5s (cards) | foul_partner (fouls won) | None
            "player_id_source": pid_source,
            "player_name": names.get(pid) if pid is not None else None,
            "type": typ,
            "outcome": e.get("outcomeType", {}).get("displayName"),
            "is_touch": bool(e.get("isTouch", False)),
            "x_m": _mx(e.get("x")) if located else None,
            "y_m": _my(e.get("y")) if located else None,
            "end_x_m": _mx(e.get("endX")),
            "end_y_m": _my(e.get("endY")),
            "blocked_x": _mx(e.get("blockedX")),
            "blocked_y": _my(e.get("blockedY")),
            "goal_mouth_y": _my(e.get("goalMouthY")),
            "goal_mouth_z": e.get("goalMouthZ"),
            # Credited to the player/team that put the ball in their own net.
            "is_own_goal": typ == "Goal" and "OwnGoal" in quals,
            "card_type": ctype,
            "card_player_source": csource,
            "card_recipient": (names.get(pid, str(pid)) if pid is not None else "unknown") if typ == "Card" else None,
        }
        away = e["teamId"] != home_id
        for src, dst, size in (("x_m", "x_abs", PITCH_X), ("y_m", "y_abs", PITCH_Y),
                               ("end_x_m", "end_x_abs", PITCH_X), ("end_y_m", "end_y_abs", PITCH_Y)):
            v = r[src]
            r[dst] = None if v is None else (round(size - v, 2) if away else v)
        r["dq_flags"] = dq_flags(r)
        r.update(qualifiers=_qualifiers(e), source_file=source_file, parsed_at=parsed_at)
        rows.append(r)
    df = pd.DataFrame(rows)
    for c in ("event_id", "player_id", "minute", "second", "expanded_minute", "team_event_id"):
        df[c] = df[c].astype("Int64")
    return df


def build_lineups(d: dict, match_id: int, source_file: str, parsed_at: str) -> pd.DataFrame:
    subs_on, subs_off = {}, {}
    for e in d["events"]:
        t = e["type"]["displayName"]
        if t in ("SubstitutionOn", "SubstitutionOff"):
            rec = {"minute": e["minute"], "second": e["second"],
                   "expanded_minute": e.get("expandedMinute"),
                   "other": e.get("relatedPlayerId")}
            (subs_on if t == "SubstitutionOn" else subs_off)[e["playerId"]] = rec
    rows = []
    for side in ("home", "away"):
        team = d[side]
        start_form = team["formations"][0]["formationName"] if team["formations"] else None
        for pl in team["players"]:
            pid = pl["playerId"]
            on, off = subs_on.get(pid), subs_off.get(pid)
            rows.append({
                "match_id": match_id, "side": side, "team_id": team["teamId"],
                "team": team["name"], "starting_formation": start_form,
                "player_id": pid, "player_name": pl["name"], "shirt_no": pl.get("shirtNo"),
                "position": pl.get("position"),
                "is_starter": bool(pl.get("isFirstEleven", False)),
                "sub_on_minute": on["minute"] if on else None,
                "sub_on_second": on["second"] if on else None,
                "replaced_player_id": on["other"] if on else None,
                "sub_off_minute": off["minute"] if off else None,
                "sub_off_second": off["second"] if off else None,
                "replaced_by_player_id": off["other"] if off else None,
                "source_file": source_file, "parsed_at": parsed_at,
            })
    df = pd.DataFrame(rows)
    for c in ("sub_on_minute", "sub_on_second", "replaced_player_id",
              "sub_off_minute", "sub_off_second", "replaced_by_player_id"):
        df[c] = df[c].astype("Int64")
    return df


def build_formations(d: dict, match_id: int) -> pd.DataFrame:
    rows = []
    for side in ("home", "away"):
        team = d[side]
        for i, f in enumerate(team["formations"]):
            rows.append({
                "match_id": match_id, "team_id": team["teamId"], "team": team["name"],
                "seq": i, "formation": f["formationName"],
                "start_minute": f.get("startMinuteExpanded"),
                "end_minute": f.get("endMinuteExpanded"),
                "sub_on_player_id": f.get("subOnPlayerId"),
                "sub_off_player_id": f.get("subOffPlayerId"),
                "player_ids": json.dumps(f.get("playerIds", [])),
                "jersey_numbers": json.dumps(f.get("jerseyNumbers", [])),
            })
    df = pd.DataFrame(rows)
    for c in ("sub_on_player_id", "sub_off_player_id"):
        df[c] = df[c].astype("Int64")
    return df


def build_match(d: dict, match_id: int, meta: dict, source_file: str, parsed_at: str) -> pd.DataFrame:
    hs, as_ = (int(s) for s in d["ftScore"].split(":"))
    reds = [(e["teamId"], e["minute"]) for e in d["events"]
            if e.get("cardType", {}).get("displayName") in ("Red", "SecondYellow")]
    return pd.DataFrame([{
        "match_id": match_id,
        "competition": meta.get("competition"), "season": meta.get("season"),
        "tournament_id": meta.get("tournament_id"), "season_id": meta.get("season_id"),
        "start_date": d.get("startDate"), "start_time": d.get("startTime"),
        "home_team_id": d["home"]["teamId"], "home_team": d["home"]["name"],
        "away_team_id": d["away"]["teamId"], "away_team": d["away"]["name"],
        "home_score": hs, "away_score": as_, "ht_score": d.get("htScore"),
        "et_score": d.get("etScore") or None, "pk_score": d.get("pkScore") or None,
        "max_period": d.get("maxPeriod"), "n_red_cards": len(reds),
        "home_manager": d["home"].get("managerName"), "away_manager": d["away"].get("managerName"),
        "referee": (d.get("referee") or {}).get("name"),
        "venue": d.get("venueName"), "attendance": d.get("attendance"),
        "period_end_minutes": json.dumps(d.get("periodEndMinutes")),
        "canonical_url": meta.get("canonical_url"),
        "source_file": source_file, "parsed_at": parsed_at,
    }])


def parse_match(d: dict, match_id: int, meta: dict, source_file: str,
                parsed_at: str) -> dict[str, pd.DataFrame]:
    return {
        "events": build_events(d, match_id, source_file, parsed_at),
        "lineups": build_lineups(d, match_id, source_file, parsed_at),
        "formations": build_formations(d, match_id),
        "match": build_match(d, match_id, meta, source_file, parsed_at),
    }


def main() -> None:
    from batch import match_id_of  # local import: batch imports this module
    d, path = load()
    text = read_text(path)
    source_file = path.relative_to(ROOT).as_posix()
    parsed_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    CLEAN.mkdir(parents=True, exist_ok=True)
    out = parse_match(d, match_id_of(text, path), page_meta(text), source_file, parsed_at)
    for name, df in out.items():
        df.to_parquet(CLEAN / f"{name}.parquet", index=False)
        print(f"{name}.parquet: {len(df)} rows")


if __name__ == "__main__":
    main()
