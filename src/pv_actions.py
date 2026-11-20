"""Possession value (pv-v1) action table: one row per on-ball action, built from data/clean/events_all.parquet.

    python src/pv_actions.py        writes data/model/pv_v1/actions.parquet and data/model/pv_v1/action_verification.csv

ACTION TYPES (source event -> type; result success/fail):
  pass         Pass without a restart, cross or keeper-throw qualifier; OffsidePass (always fail)
  cross        Pass tagged Cross that is not a corner or free kick
  corner / free_kick / throw_in / goal_kick   set-piece restarts: a Pass tagged CornerTaken / FreekickTaken or
               IndirectFreekickTaken / ThrowIn / GoalKick (a crossed corner or free kick stays a corner / free kick)
  keeper_throw Pass tagged KeeperThrow
  take_on      TakeOn (success = outcome Successful); TakeOn tagged OverRun is kept as a failed take-on
  shot         SavedShot, MissedShots, ShotOnPost, Goal (not own goal); success = Goal
  own_goal     Goal flagged as an own goal (acting team = the conceding team; result fail)
  tackle       Tackle (always success, as in the verified tables) and Challenge (fail: a failed tackle)
  interception Interception;  clearance  Clearance;  block  BlockedPass, and Save by an outfield player
  ball_recovery BallRecovery
  keeper_save  Save by a goalkeeper;  keeper_claim Claim;  keeper_punch Punch;  keeper_pickup KeeperPickup;
  keeper_sweeper KeeperSweeper;  keeper_smother Smother
  foul         Foul committed (outcome Unsuccessful; the fouled player's Successful record is not an action)
  carry        INFERRED (see below)
  Not actions: aerial duels, ball touches, dispossessions, errors, offside bookkeeping, cards, substitutions,
  formation and period markers, and the other META events of the xG possession definition.

CARRY RULE (inferred; reported separately from the verified counts): between two consecutive actions A and B of
  the same match, period and team, with no in-play source event between them (META events are ignored), a carry
  is added when the distance from A's end (A's start if it has no end) to B's start is more than 3 m. No carry
  when the ball was dead between them: A is a shot, own goal, foul or offside pass, or B is a set-piece restart.
  The carry runs from A's end to B's start, by B's player, with result success, at A's time.

COORDINATES: metres, 105 x 68, each action in the acting team's attacking frame (as the source gives them).
GOALS (for labels): a successful shot scores for its team; an own goal scores for the other team.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import xg_features as xf  # noqa: E402
from build_player_tables import data_version, event_masks, qsets  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CLEAN = ROOT / "data" / "clean"
OUT = ROOT / "data" / "model" / "pv_v1"
L, W = 105.0, 68.0
CARRY_MIN_M = 3.0
PERIOD_NO = {"FirstHalf": 1, "SecondHalf": 2, "FirstPeriodOfExtraTime": 3, "SecondPeriodOfExtraTime": 4}
RESTARTS = {"corner", "free_kick", "throw_in", "goal_kick"}
DEAD_AFTER = {"shot", "own_goal", "foul"}
KEEPER = {"Claim": "keeper_claim", "Punch": "keeper_punch", "KeeperPickup": "keeper_pickup",
          "KeeperSweeper": "keeper_sweeper", "Smother": "keeper_smother"}
SIMPLE = {"TakeOn": "take_on", "Interception": "interception", "Clearance": "clearance", "BlockedPass": "block",
          "BallRecovery": "ball_recovery", "Tackle": "tackle", "Challenge": "tackle", **KEEPER}
TYPES = ["pass", "cross", "corner", "free_kick", "throw_in", "goal_kick", "keeper_throw", "take_on", "carry", "shot",
         "own_goal", "tackle", "interception", "clearance", "block", "ball_recovery", "keeper_save", "keeper_claim",
         "keeper_punch", "keeper_pickup", "keeper_sweeper", "keeper_smother", "foul"]


def pass_kind(q: set) -> str:
    if "CornerTaken" in q:
        return "corner"
    if q & {"FreekickTaken", "IndirectFreekickTaken"}:
        return "free_kick"
    if "ThrowIn" in q:
        return "throw_in"
    if "GoalKick" in q:
        return "goal_kick"
    if "KeeperThrow" in q:
        return "keeper_throw"
    if "Cross" in q:
        return "cross"
    return "pass"


def body_part(typ: str, q: set) -> str:
    if typ in ("throw_in", "keeper_throw") or (typ.startswith("keeper_") and typ != "keeper_sweeper") or "Hands" in q:
        return "hands"
    if q & {"Head", "HeadPass"}:
        return "head"
    if "OtherBodyPart" in q:
        return "other"
    return "foot"


def classify(ev: pd.DataFrame, q: pd.Series, gk_ids: set) -> pd.DataFrame:
    """Type and result for every source event that is an action (others: type None)."""
    typ = np.full(len(ev), None, dtype=object)
    t = ev.type.values
    own = ev.is_own_goal.astype(bool).values
    for i, (tt, qq) in enumerate(zip(t, q.values)):
        if tt == "Pass":
            typ[i] = pass_kind(qq)
        elif tt == "OffsidePass":
            typ[i] = "pass"
        elif tt in xf.SHOT_TYPES:
            typ[i] = "own_goal" if (tt == "Goal" and own[i]) else "shot"
        elif tt == "Save":
            pid = ev.player_id.values[i]
            typ[i] = "keeper_save" if (pd.notna(pid) and int(pid) in gk_ids) else "block"
        elif tt == "Foul":
            typ[i] = "foul" if ev.outcome.values[i] == "Unsuccessful" else None
        elif tt in SIMPLE:
            typ[i] = SIMPLE[tt]
    succ = ev.outcome.values == "Successful"
    result = np.where(t == "OffsidePass", "fail",
                      np.where(t == "Goal", np.where(own, "fail", "success"),
                               np.where(np.isin(t, list(xf.SHOT_TYPES - {"Goal"})), "fail",
                                        np.where(t == "Challenge", "fail", np.where(t == "Tackle", "success", np.where(t == "Foul", "fail",
                                                                                     np.where(succ, "success", "fail")))))))
    return pd.DataFrame({"type": typ, "result": result}, index=ev.index)


def match_actions(ev: pd.DataFrame, cls: pd.DataFrame, q: pd.Series) -> pd.DataFrame:
    """Actions of ONE match (ev in source order, any index), carries inserted."""
    inplay = ~ev.type.isin(xf.META).values & ev.period.isin(PERIOD_NO).values
    pos = np.cumsum(inplay) - 1                                  # position among in-play events
    is_act = cls.type.notna().values & inplay
    A = ev[is_act]
    a = pd.DataFrame({
        "match_id": A.match_id.values, "event_uid": A.event_uid.values, "src_type": A.type.values,
        "ridx": np.flatnonzero(is_act).astype(float), "inplay_pos": pos[is_act],
        "period": A.period.map(PERIOD_NO).values, "minute": A.minute.values.astype(int),
        "second": A.second.fillna(0).values.astype(float), "team_id": A.team_id.values,
        "player_id": A.player_id.values, "type": cls.type.values[is_act], "result": cls.result.values[is_act],
        "body": [body_part(t, s) for t, s in zip(cls.type.values[is_act], q.values[is_act])],
        "x": A.x_m.values, "y": A.y_m.values, "end_x": A.end_x_m.values, "end_y": A.end_y_m.values,
        "penalty": [("Penalty" in s) for s in q.values[is_act]],
    })
    a["t"] = a.minute * 60.0 + a.second
    # actions without an end point end where they start
    a["end_x"] = a.end_x.where(a.end_x.notna(), a.x)
    a["end_y"] = a.end_y.where(a.end_y.notna(), a.y)
    # carries
    nx = a.shift(-1)
    gap = np.hypot(nx.x.values - a.end_x.values, nx.y.values - a.end_y.values)
    carry = ((nx.team_id.values == a.team_id.values) & (nx.period.values == a.period.values)
             & (nx.inplay_pos.values - a.inplay_pos.values == 1) & (gap > CARRY_MIN_M)
             & ~a.type.isin(DEAD_AFTER).values & ~((a.src_type.values == "OffsidePass"))
             & ~pd.Series(nx.type.values).isin(RESTARTS).values)
    carry &= ~np.isnan(gap)
    c = a[carry].copy()
    n = nx[carry]
    c["event_uid"] = "carry_" + c.event_uid.astype(str)
    c["src_type"], c["type"], c["result"], c["body"], c["penalty"] = "inferred", "carry", "success", "foot", False
    c["x"], c["y"] = c.end_x.values, c.end_y.values
    c["end_x"], c["end_y"] = n.x.values, n.y.values
    c["player_id"] = n.player_id.values
    c["ridx"] = c.ridx + 0.5
    out = pd.concat([a, c], ignore_index=True).sort_values("ridx", kind="stable").reset_index(drop=True)
    return out


def score_and_players(ev: pd.DataFrame, act: pd.DataFrame, home_team: int) -> pd.DataFrame:
    """Score difference (acting team, before the action), players on the pitch, home flag; ONE match."""
    goals = ev[ev.type == "Goal"]
    gpos = np.flatnonzero((ev.type == "Goal").values)
    ben = np.where(goals.is_own_goal.astype(bool), -goals.team_id.values, goals.team_id.values)
    reds = ev.type.eq("Card").values & ev.card_type.isin(["Red", "SecondYellow"]).values
    rpos = np.flatnonzero(reds)
    rteam = ev.team_id.values[reds]
    r = act.ridx.values
    tm = act.team_id.values
    g_all = np.searchsorted(gpos, r)
    g_for = np.zeros(len(act), int)
    r_for = np.zeros(len(act), int)
    for team_id in np.unique(tm):
        mine = (ben == team_id) | ((ben < 0) & (-ben != team_id))
        s = tm == team_id
        g_for[s] = np.searchsorted(gpos[mine], r[s])
        r_for[s] = np.searchsorted(rpos[rteam == team_id], r[s])
    r_all = np.searchsorted(rpos, r)
    return pd.DataFrame({"score_diff": 2 * g_for - g_all, "players_for": 11 - r_for, "players_against": 11 - (r_all - r_for),
                         "home": (tm == home_team).astype(int)}, index=act.index)


def load_events(match_ids=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    cols = ["match_id", "event_uid", "team_event_id", "period", "minute", "second", "team_id", "player_id", "type",
            "outcome", "is_touch", "x_m", "y_m", "end_x_m", "end_y_m", "is_own_goal", "card_type", "qualifiers"]
    filt = [("match_id", "in", sorted(match_ids))] if match_ids is not None else None
    ev = pd.read_parquet(CLEAN / "events_all.parquet", columns=cols, filters=filt)
    lu = pd.read_parquet(CLEAN / "lineups_all.parquet", columns=["match_id", "team_id", "player_id", "position"])
    # a card's team is the recipient's lineup team where known (as in the xG and xPass datasets)
    lt = lu[["match_id", "player_id", "team_id"]].drop_duplicates(["match_id", "player_id"]).rename(columns={"team_id": "lu_team"})
    ev = ev.merge(lt, on=["match_id", "player_id"], how="left")
    ev["team_id"] = np.where((ev.type == "Card") & ev.lu_team.notna(), ev.lu_team, ev.team_id).astype("int64")
    return ev.drop(columns="lu_team"), lu


def build(match_ids=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    ev, lu = load_events(match_ids)
    gk = set(lu[lu.position == "GK"].player_id)
    q = qsets(ev)
    cls = classify(ev, q, gk)
    m = pd.read_parquet(CLEAN / "matches_all.parquet", columns=["match_id", "season", "home_team_id"])
    home = dict(zip(m.match_id, m.home_team_id))
    parts = []
    for i, (mid, idx) in enumerate(ev.groupby("match_id", sort=True).indices.items()):
        e = ev.iloc[idx]
        a = match_actions(e, cls.iloc[idx], q.iloc[idx])
        a = a.join(score_and_players(e.reset_index(drop=True), a, home[mid]))
        parts.append(a)
        if i % 200 == 199:
            print(f"  {i + 1} matches", flush=True)
    act = pd.concat(parts, ignore_index=True)
    act.insert(1, "season", act.match_id.map(dict(zip(m.match_id, m.season.str.replace("/20", "-", regex=False)))))
    act["action_seq"] = act.groupby("match_id").cumcount()
    act["data_version"] = data_version()
    return act, verify(ev, q, gk, act)


# ------------------------------------------------------------------------------------------- verification
VERIFY = {   # verified player_match column -> actions counted the same way
    "passes": lambda a: a.src_type.eq("Pass") & ~a.type.isin(["cross", "throw_in", "keeper_throw"]) & ~a.cross_q,
    "crosses": lambda a: a.src_type.eq("Pass") & a.cross_q,
    "shots": lambda a: a.type.eq("shot"),
    "goals": lambda a: a.type.eq("shot") & a.result.eq("success"),
    "own_goals": lambda a: a.type.eq("own_goal"),
    "tackles_attempted": lambda a: a.type.eq("tackle"),
    "tackles_won": lambda a: a.type.eq("tackle") & a.result.eq("success"),
    "interceptions": lambda a: a.type.eq("interception"),
    "clearances": lambda a: (a.type.eq("clearance") & ~a.blocked_cross_q) | a.type.eq("keeper_punch"),
    "blocks": lambda a: a.type.eq("block"),
    "dribbles_attempted": lambda a: a.type.eq("take_on") & ~a.overrun_q,
    "dribbles_won": lambda a: a.type.eq("take_on") & a.result.eq("success"),
    "fouls_committed": lambda a: a.type.eq("foul"),
    "ball_recoveries": lambda a: a.type.eq("ball_recovery"),
}


def verify(ev: pd.DataFrame, q: pd.Series, gk: set, act: pd.DataFrame) -> pd.DataFrame:
    """Per team-match: action counts vs the verified player tables (summed over players), and every action type vs
    the source events it comes from. Returns one row per (check, match, team) with the difference."""
    flags = pd.DataFrame({"event_uid": ev.event_uid.values, "cross_q": q.map(lambda s: "Cross" in s).values,
                          "blocked_cross_q": q.map(lambda s: "BlockedCross" in s).values,
                          "overrun_q": q.map(lambda s: "OverRun" in s).values})
    a = act[act.type != "carry"].merge(flags, on="event_uid", how="left")
    # (1) verified player tables, summed per team-match (rows with a player, as the tables are built)
    pm = pd.read_parquet(CLEAN / "player_tables" / "player_match.parquet")
    pm = pm[pm.match_id.isin(act.match_id.unique())]
    ver = pm.groupby(["match_id", "team_id"])[list(VERIFY)].sum()
    ap = a[a.player_id.notna()]
    mine = pd.DataFrame({k: f(ap).astype(int).values for k, f in VERIFY.items()},
                        index=pd.MultiIndex.from_arrays([ap.match_id.values, ap.team_id.values], names=["match_id", "team_id"]))
    mine = mine.groupby(level=[0, 1]).sum().reindex(ver.index, fill_value=0)
    rows = []
    for k in VERIFY:
        d = (mine[k] - ver[k])
        rows.append(pd.DataFrame({"check": f"verified table: {k}", "match_id": d.index.get_level_values(0),
                                  "team_id": d.index.get_level_values(1), "actions": mine[k].values,
                                  "reference": ver[k].values, "diff": d.values}))
    # (2) every action type vs its source events (conversion completeness, incl. actions without a player)
    cls = classify(ev, q, gk)
    inplay = ~ev.type.isin(xf.META) & ev.period.isin(PERIOD_NO)
    src = pd.DataFrame({"match_id": ev.match_id, "team_id": ev.team_id, "type": cls.type})[inplay & cls.type.notna()]
    s = src.groupby(["match_id", "team_id", "type"]).size()
    t = a.groupby(["match_id", "team_id", "type"]).size().reindex(s.index, fill_value=0)
    rows.append(pd.DataFrame({"check": "source events: " + s.index.get_level_values(2), "match_id": s.index.get_level_values(0),
                              "team_id": s.index.get_level_values(1), "actions": t.values, "reference": s.values,
                              "diff": t.values - s.values}))
    return pd.concat(rows, ignore_index=True)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    act, ver = build()
    act.to_parquet(OUT / "actions.parquet", index=False)
    ver.to_csv(OUT / "action_verification.csv", index=False)
    bad = ver[ver["diff"] != 0]
    print(act.shape, "actions;", int((act.type == "carry").sum()), "inferred carries")
    print("verification rows:", len(ver), "mismatches:", len(bad))
    print(ver.groupby("check").agg(team_matches=("diff", "size"), mismatches=("diff", lambda s: int((s != 0).sum())),
                                   actions=("actions", "sum"), reference=("reference", "sum")).to_string())
    print(act.type.value_counts().to_string())
    return 0 if bad.empty else 1


if __name__ == "__main__":
    sys.exit(main())
