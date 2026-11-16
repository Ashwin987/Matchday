"""xG shot dataset: one row per shot (own goals excluded), with pre-shot features only.

    python src/xg_features.py        writes data/model/xg_shots.parquet

Coordinates: every event is in its own team's attacking frame, metres, pitch 105 x 68, attacking
toward x = 105. An opponent event is rotated 180 degrees (x -> 105 - x, y -> 68 - y) into the
shooting team's frame.

POSSESSION (one definition, used for every possession feature; unit-tested in tests/test_xg.py):
  Events are taken in source order within a match; meta events (cards, substitutions, formation,
  period start/end, offside-provoked, corner-awarded and other bookkeeping, see META) are skipped.
  A new possession starts at an event when
    1. it is the first in-play event of a period, or
    2. it is a restart: a pass taken as a corner, free kick, throw-in or goal kick, or a shot
       taken directly from a free kick or a penalty, or
    3. it is the first event after a goal, or
    4. a team other than the team in possession makes a controlling action (CONTROL: pass,
       ball recovery, interception, keeper pickup, claim, take-on, shot).
  Defensive touches without control (clearance, aerial, tackle, challenge, block, foul, save,
  ball touch) do not end a possession: a team that wins the second ball keeps its possession.
  How it was won: "set piece" (rule 1, 2 or 3 other than a throw-in), "throw-in", "high regain"
  (rule 4 where the start event is an interception, or the gaining team's tackle or interception
  just before it, at x >= 52.5 in the gaining team's frame), otherwise "other regain".
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_player_tables import data_version  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CLEAN = ROOT / "data" / "clean"
MODEL_DIR = ROOT / "data" / "model"
L, W = 105.0, 68.0
SHOT_TYPES = {"SavedShot", "MissedShots", "Goal", "ShotOnPost"}
PERIODS = {"FirstHalf": 1, "SecondHalf": 2, "FirstPeriodOfExtraTime": 3, "SecondPeriodOfExtraTime": 4}
META = {"Card", "SubstitutionOff", "SubstitutionOn", "FormationChange", "FormationSet", "Start", "End",
        "OffsideProvoked", "CornerAwarded", "Error", "GoodSkill", "ChanceMissed", "PenaltyFaced",
        "ShieldBallOpp", "CrossNotClaimed"}
CONTROL = {"Pass", "BallRecovery", "Interception", "KeeperPickup", "Claim", "TakeOn"} | SHOT_TYPES
RESTART_PASS = {"CornerTaken", "FreekickTaken", "IndirectFreekickTaken", "ThrowIn", "GoalKick"}
RESTART_SHOT = {"DirectFreekick", "Penalty"}
DEF_ACTIONS = {"Tackle", "Challenge", "Interception", "Aerial", "Foul", "BlockedPass", "Clearance"}
HALFWAY = L / 2

# ---------------------------------------------------------------------------------------- features
# Every column a model may use. POST_SHOT and IDENTITY columns must never appear here (tested).
BASE = {"spline": ["distance_m", "angle_rad"], "cat": ["body_part", "situation", "assist_type"]}
G1 = {"bin": ["first_time", "volley", "individual_play", "rebound"], "cat": ["shot_zone"]}
G2 = {"num": ["assist_x", "assist_lateral", "pass_length"], "bin": ["from_byline", "lofted"],
      "cat": ["corner_type"]}
G3 = {"num": ["poss_seconds_log", "poss_passes", "progress_10s", "pressure_3s"],
      "cat": ["won_by", "prev_event"]}
BIG_CHANCE = {"bin": ["big_chance"]}
CONTEXT = {"num": ["minute", "players_for", "players_against"], "bin": ["home"], "cat": ["score_state"]}
GROUPS = {"BASE": BASE, "G1": G1, "G2": G2, "G3": G3, "BIG_CHANCE": BIG_CHANCE, "CONTEXT": CONTEXT}

POST_SHOT = {"goal_mouth_y", "goal_mouth_z", "blocked", "blocked_x", "blocked_y", "deflection", "on_target",
             "saved", "outcome", "goal", "is_goal", "SavedOffline", "SixYardBlock", "Blocked", "BlockedX",
             "BlockedY", "GoalMouthY", "GoalMouthZ", "OppositeRelatedEvent", "StandingSave", "KeeperSaved",
             "MissHigh", "MissLeft", "MissRight", "LowLeft", "LowCentre", "LowRight", "HighLeft", "HighCentre",
             "HighRight"}
IDENTITY = {"player_id", "player_name", "team_id", "team", "opponent_id", "opponent", "assist_player_id",
            "match_id", "event_uid", "season"}


def feature_columns(groups) -> dict[str, list[str]]:
    """Merge feature groups (names or dicts) into {kind: [columns]}."""
    out: dict[str, list[str]] = {}
    for g in groups:
        for kind, cols in (GROUPS[g] if isinstance(g, str) else g).items():
            out.setdefault(kind, []).extend(c for c in cols if c not in out.get(kind, []))
    return out


def all_feature_names(groups) -> list[str]:
    return [c for cols in feature_columns(groups).values() for c in cols]


# --------------------------------------------------------------------------------------- possession
def _qtypes(s: str) -> set:
    return {q["type"] for q in json.loads(s)} if isinstance(s, str) else set()


def possessions(ev: pd.DataFrame) -> pd.DataFrame:
    """Possession id, team and how it was won for each in-play event of ONE match (source order).

    `ev` needs: period, team_id, type, x_m, qualifier set `q` (set of qualifier names). Returns a
    frame indexed like the in-play rows of `ev` with poss_id, poss_team, poss_start (row label of
    the first event) and won_by."""
    rows = ev[~ev.type.isin(META) & ev.period.isin(PERIODS)]
    pid, team, start, won = -1, None, None, None
    out_id, out_team, out_start, out_won = [], [], [], []
    last_period, after_goal = None, False
    since_change: list = []          # (label, team, type, x) of events since the last controlling action
    for lab, period, tm, typ, x, q in zip(rows.index, rows.period, rows.team_id, rows.type, rows.x_m, rows.q):
        restart = (typ == "Pass" and bool(q & RESTART_PASS)) or (typ in SHOT_TYPES and bool(q & RESTART_SHOT))
        new = period != last_period or restart or after_goal or (tm != team and typ in CONTROL)
        if new:
            pid += 1
            team, start = tm, lab
            if period != last_period or after_goal or (restart and "ThrowIn" not in q):
                won = "set piece"
            elif restart:
                won = "throw-in"
            else:
                high = (typ == "Interception" and x >= HALFWAY) or any(
                    t2 == tm and ty2 in ("Tackle", "Interception") and x2 >= HALFWAY
                    for _, t2, ty2, x2 in since_change[-3:])
                won = "high regain" if high else "other regain"
            since_change = []
        else:
            since_change.append((lab, tm, typ, x))
        last_period = period
        after_goal = typ == "Goal"
        out_id.append(pid)
        out_team.append(team)
        out_start.append(start)
        out_won.append(won)
    return pd.DataFrame({"poss_id": out_id, "poss_team": out_team, "poss_start": out_start, "won_by": out_won},
                        index=rows.index)


# ------------------------------------------------------------------------------------------- shots
def _related_id(s: str, name: str):
    for q in json.loads(s):
        if q["type"] == name:
            try:
                return int(q.get("value"))
            except (TypeError, ValueError):
                return None
    return None


def match_shot_features(ev: pd.DataFrame, home_team: int) -> pd.DataFrame:
    """Sequence features for every shot (own goals excluded) of ONE match. `ev` is in source order."""
    ev = ev.copy()
    ev["q"] = ev.qualifiers.map(_qtypes)
    ev["t"] = ev.period.map(PERIODS).fillna(0) * 10000 + ev.minute.astype(float) * 60 + ev.second.fillna(0).astype(float)
    poss = possessions(ev)
    ev = ev.join(poss)
    play = ev[ev.poss_id.notna()]
    pos = {lab: i for i, lab in enumerate(play.index)}
    P = play.reset_index()
    opp_link = play.qualifiers.map(lambda s: _related_id(s, "OppositeRelatedEvent")).values
    shot_rows = P.index[P.type.isin(SHOT_TYPES) & ~P.is_own_goal.astype(bool)]

    # score and red cards in source order (goals credited to the beneficiary)
    goals = ev[ev.type == "Goal"]
    reds = ev[(ev.type == "Card") & ev.card_type.isin(["Red", "SecondYellow"])]
    order = {lab: i for i, lab in enumerate(ev.index)}
    goal_at = np.array([order[l] for l in goals.index], dtype=int)
    red_at = np.array([order[l] for l in reds.index], dtype=int)
    ox, oy = L - P.x_m.values, W - P.y_m.values     # opponent events in the other team's frame
    idx = np.arange(len(P))

    out = []
    for i in shot_rows:
        s = P.loc[i]
        tm, t, x, y = s.team_id, s.t, s.x_m, s.y_m
        here = order[s["index"]]
        # events linked to this shot (opponent save/block naming it) are not "before" it
        linked = (P.team_id.values != tm) & (opp_link == s.team_event_id)
        same_poss = (P.poss_id.values == s.poss_id) & (idx < i)
        # previous event
        j = i - 1
        while j >= 0 and linked[j]:
            j -= 1
        prev = P.loc[j] if j >= 0 and P.period[j] == s.period else None
        # possession facts
        start = P.loc[pos[s.poss_start]]
        team_poss = same_poss & (P.team_id.values == tm)
        poss_passes = int((team_poss & (P.type.values == "Pass")).sum())
        window = team_poss & (P.t.values >= t - 10)
        first = np.flatnonzero(window)
        progress = float(x - P.x_m.values[first[0]]) if len(first) else 0.0
        # pressure: opponent defensive actions within 10 m in the 3 s before the shot
        near = ((P.team_id.values != tm) & np.isin(P.type.values, list(DEF_ACTIONS)) & ~linked
                & (idx < i) & (P.t.values >= t - 3) & (P.period.values == s.period)
                & (np.hypot(ox - x, oy - y) <= 10))
        # rebound: same team's earlier shot within 5 s that was saved, blocked or hit the post
        prior = ((P.team_id.values == tm) & np.isin(P.type.values, ["SavedShot", "ShotOnPost"])
                 & (idx < i) & (P.t.values >= t - 5) & (P.period.values == s.period))
        g_before = goals[goal_at < here]
        g_for = int(((g_before.team_id == tm) & ~g_before.is_own_goal.astype(bool)).sum()
                    + ((g_before.team_id != tm) & g_before.is_own_goal.astype(bool)).sum())
        g_against = len(g_before) - g_for
        r_before = reds[red_at < here]
        out.append({
            "event_uid": s.event_uid,
            "rebound": bool(prior.any()),
            "poss_seconds": max(0.0, float(t - start.t)),
            "poss_passes": poss_passes,
            "progress_10s": progress,
            "won_by": s.won_by,
            "prev_event": prev_category(prev, tm),
            "pressure_3s": int(near.sum()),
            "score_diff": g_for - g_against,
            "home": bool(tm == home_team),
            "players_for": 11 - int((r_before.team_id == tm).sum()),
            "players_against": 11 - int((r_before.team_id != tm).sum()),
        })
    return pd.DataFrame(out)


def prev_category(prev, team) -> str:
    """Category of the event just before a shot (same period), from the shooting team's view."""
    if prev is None:
        return "none"
    typ, q = prev.type, prev.q
    if prev.team_id == team:
        if typ == "Pass":
            return "cross" if "Cross" in q else ("set piece pass" if q & RESTART_PASS else "pass")
        if typ == "TakeOn":
            return "take-on"
        if typ in ("BallRecovery", "Interception", "Tackle"):
            return "regain"
        if typ in SHOT_TYPES:
            return "own shot"
        if typ == "Foul":
            return "foul won"
        return "own touch/aerial"
    if typ in ("Save", "Punch", "Claim", "KeeperPickup", "Smother", "KeeperSweeper"):
        return "opp keeper"
    if typ == "Foul":
        return "foul won"
    return "opp clearance/duel"


def build_shot_dataset(seasons=None, match_ids=None, version=None) -> pd.DataFrame:
    version = version or data_version()
    shots = pd.read_parquet(CLEAN / "player_tables" / "shots_all.parquet")
    if seasons:
        shots = shots[shots.season.isin(seasons)]
    if match_ids is not None:
        shots = shots[shots.match_id.isin(match_ids)]
    mids = sorted(shots.match_id.unique())
    cols = ["match_id", "event_uid", "team_event_id", "period", "minute", "second", "team_id", "type",
            "outcome", "x_m", "y_m", "end_x_m", "end_y_m", "is_own_goal", "card_type", "player_id", "qualifiers"]
    ev = pd.read_parquet(CLEAN / "events_all.parquet", columns=cols, filters=[("match_id", "in", mids)])
    matches = pd.read_parquet(CLEAN / "matches_all.parquet", columns=["match_id", "home_team_id"])
    home = dict(zip(matches.match_id, matches.home_team_id))
    lu = pd.read_parquet(CLEAN / "lineups_all.parquet", columns=["match_id", "team_id", "player_id"])
    # a card's team is the recipient's lineup team where known (bench cards can carry the other id)
    ev = ev.merge(lu.rename(columns={"team_id": "lu_team"}), on=["match_id", "player_id"], how="left")
    ev["team_id"] = np.where((ev.type == "Card") & ev.lu_team.notna(), ev.lu_team, ev.team_id).astype("int64")
    ev = ev.drop(columns="lu_team")
    seq = pd.concat([match_shot_features(g.reset_index(drop=True), home[m]) for m, g in ev.groupby("match_id", sort=True)],
                    ignore_index=True)

    evi = ev.set_index("event_uid")
    q = evi.qualifiers.map(_qtypes)
    df = shots.merge(seq, on="event_uid", how="left", validate="one_to_one")
    sq = df.event_uid.map(q)
    # assist event (RelatedEventId of an assisted shot), from the shooting team's events
    rel = df.event_uid.map(evi.qualifiers).map(lambda s: _related_id(s, "RelatedEventId"))
    akey = df.match_id.astype(str) + "_" + df.team_id.astype(str) + "_" + rel.astype("Int64").astype(str)
    akey = akey.where(df.assisted)
    a = evi.reindex(akey)
    aq = a.qualifiers.map(_qtypes).where(a.qualifiers.notna(), None)
    aq = pd.Series([s if isinstance(s, set) else set() for s in aq], index=df.index)
    a_x = pd.Series(a.x_m.values, index=df.index)
    a_y = pd.Series(a.y_m.values, index=df.index)
    a_ex = pd.Series(a.end_x_m.values, index=df.index)
    a_ey = pd.Series(a.end_y_m.values, index=df.index)
    is_pass = pd.Series(a.type.values == "Pass", index=df.index)
    byline = (a_x >= 99.0) & ((a_y - W / 2).abs() <= 20.16)
    cutback = is_pass & byline & (a_ex < a_x - 1) & ~aq.map(lambda s: "Chipped" in s)

    df["is_penalty"] = df.situation.eq("penalty")
    df["goal"] = df.outcome.eq("goal").astype(int)
    df["angle_rad"] = np.radians(df.angle_deg)
    df["body_part"] = df.body_part.replace({"unknown": "other"})
    df["situation"] = df.situation.map({"open play": "open play", "counter": "fast break", "corner": "corner",
                                        "free kick": "direct free kick", "set piece": "other set piece",
                                        "penalty": "penalty"})
    df["assist_type"] = np.select(
        [~df.assisted, cutback, is_pass & aq.map(lambda s: "Cross" in s), is_pass & aq.map(lambda s: "Throughball" in s),
         is_pass], ["none", "cutback", "cross", "through ball", "other pass"], "other")
    # G1
    df["first_time"] = sq.map(lambda s: "FirstTouch" in s)
    df["volley"] = sq.map(lambda s: "Volley" in s)
    df["individual_play"] = sq.map(lambda s: "IndividualPlay" in s)
    df["shot_zone"] = [shot_zone(s, x, y) for s, x, y in zip(sq, df.x, df.y)]
    # G2 (unassisted shots: 0, the assist_type "none" level carries the difference)
    df["assist_x"] = a_x.where(df.assisted, 0.0).fillna(0.0)
    df["assist_lateral"] = (a_y - W / 2).abs().where(df.assisted, 0.0).fillna(0.0)
    df["pass_length"] = np.hypot(a_ex - a_x, a_ey - a_y).where(df.assisted & is_pass, 0.0).fillna(0.0)
    df["from_byline"] = (byline & df.assisted).fillna(False).astype(bool)
    df["lofted"] = (aq.map(lambda s: "Chipped" in s) & df.assisted).astype(bool)
    df["corner_type"] = np.where(df.situation != "corner", "not corner",
                                 np.where(aq.map(lambda s: "CornerTaken" in s), "direct corner", "short corner"))
    # G3
    df["poss_seconds_log"] = np.log1p(df.poss_seconds)
    # CONTEXT
    df["score_state"] = pd.cut(df.score_diff, [-99, -2, -1, 0, 1, 99],
                               labels=["behind 2+", "behind 1", "level", "ahead 1", "ahead 2+"]).astype(str)
    df["minute"] = df.minute.astype(float)
    df["data_version"] = version
    keep = ["data_version", "season", "match_id", "event_uid", "player_id", "player_name", "team_id", "team",
            "assist_player_id", "period", "is_penalty", "goal", "big_chance", "x", "y", "angle_deg", "score_diff",
            "poss_seconds"] + all_feature_names(GROUPS)
    keep = list(dict.fromkeys(keep))
    return df[keep].sort_values(["season", "match_id", "event_uid"]).reset_index(drop=True)


def shot_zone(q: set, x: float, y: float) -> str:
    """Source zone qualifier; coordinates if none (six-yard box 5.5 x 18.32 m, box 16.5 x 40.32 m)."""
    if q & {"SmallBoxCentre", "SmallBoxLeft", "SmallBoxRight"}:
        return "six-yard box"
    if "BoxCentre" in q:
        return "box centre"
    if q & {"BoxLeft", "BoxRight", "DeepBoxLeft", "DeepBoxRight"}:
        return "box wide"
    if any(z.startswith(("OutOfBox", "ThirtyFivePlus")) for z in q):
        return "outside box"
    dy = abs(y - W / 2)
    if x >= L - 5.5 and dy <= 9.16:
        return "six-yard box"
    if x >= L - 16.5 and dy <= 20.16:
        return "box centre" if dy <= 9.16 else "box wide"
    return "outside box"


def main() -> int:
    df = build_shot_dataset()
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(MODEL_DIR / "xg_shots.parquet", index=False)
    print(df.groupby("season").agg(shots=("goal", "size"), goals=("goal", "sum"), penalties=("is_penalty", "sum")))
    return 0


if __name__ == "__main__":
    sys.exit(main())
