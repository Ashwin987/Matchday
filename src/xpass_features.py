"""xPass pass dataset: one row per pass (every pass, including set pieces, keeper passes and offside passes).

    python src/xpass_features.py      writes data/model/xpass_passes.parquet

Possessions, the previous-event categories, the defensive-action set and the opponent-frame rotation are
those of the xG model (src/xg_features.py, reused, not copied). Pressure is the same proxy as for shots
(opponent defensive actions within 10 m of the ball in the 3 s before, excluding events linked to the pass),
computed with a vectorised window search; tests/test_xpass.py checks it reproduces the shots' pressure_3s.

Coordinates: the passing team's attacking frame, metres, 105 x 68.
`completed` (the target) = a Pass with outcome Successful; an OffsidePass counts as not completed.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import xg_features as xf  # noqa: E402
from build_player_tables import data_version  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CLEAN = ROOT / "data" / "clean"
OUT = ROOT / "data" / "model" / "xpass_passes.parquet"
L, W = xf.L, xf.W
PASS_TYPES = ("Pass", "OffsidePass")
FLAGS = {"cross": "Cross", "long_ball": "Longball", "through_ball": "Throughball", "chipped": "Chipped",
         "head_pass": "HeadPass", "lay_off": "LayOff"}
# Post-pass: never features (outcome, what the pass led to, links to the opponent's stopping event).
POST_PASS = {"outcome", "completed", "KeyPass", "ShotAssist", "IntentionalAssist", "IntentionalGoalAssist",
             "BigChanceCreated", "OppositeRelatedEvent", "MissHigh", "GoalDisallowed", "PlayerCaughtOffside",
             "next_event", "offside_pass", "StandingSave"}
IDENTITY = {"player_id", "player_name", "team_id", "team", "opponent", "opponent_id", "match_id", "event_uid",
            "season", "position", "position_group"}
END_POINT = {"end_x", "end_y", "length", "end_zone", "progression", "length_log"}


def set_piece_of(q: set) -> str:
    for k, v in (("CornerTaken", "corner"), ("FreekickTaken", "free kick"), ("IndirectFreekickTaken", "free kick"),
                 ("ThrowIn", "throw-in"), ("GoalKick", "goal kick"), ("KeeperThrow", "keeper throw")):
        if k in q:
            return v
    return "none"


def pass_type(q: set, keeper: bool) -> str:
    """One label per pass for filtering and calibration by type (set pieces first, then keeper, then qualifiers)."""
    sp = set_piece_of(q)
    if sp != "none":
        return sp
    if keeper:
        return "keeper pass"
    for k, v in (("Cross", "cross"), ("Throughball", "through ball"), ("Longball", "long ball"), ("Chipped", "chipped"),
                 ("HeadPass", "head pass"), ("LayOff", "lay-off")):
        if k in q:
            return v
    return "open play"


def zone(x, y) -> np.ndarray:
    third = np.select([x < 35, x < 70], ["def", "mid"], "att")
    lane = np.select([y < 13.84, y < 24.84, y < 43.16, y < 54.16], ["wide R", "half R", "centre", "half L"], "wide L")
    return np.char.add(np.char.add(third.astype(str), " "), lane.astype(str))


def direction(angle) -> np.ndarray:
    """From the Angle qualifier (radians, 0 = straight at the opponent's goal): within 45 degrees of forward,
    within 45 degrees of backward, else sideways."""
    c = np.cos(angle)
    return np.select([c >= np.cos(np.pi / 4), c <= -np.cos(np.pi / 4)], ["forward", "backward"], "sideways")


def pressure(P: pd.DataFrame, rows: np.ndarray, window: float = 3.0, radius: float = 10.0) -> np.ndarray:
    """xG's pressure proxy for the given row positions of one match's in-play frame P (source order):
    opponent DEF_ACTIONS earlier in source order, in the same period, within `window` seconds and `radius` m
    of the event location (opponent coordinates rotated), not linked to the event (OppositeRelatedEvent)."""
    team = P.team_id.values
    t = P.t.values
    per = P.period.values
    isdef = np.isin(P.type.values, list(xf.DEF_ACTIONS))
    px, py = P.x_m.values, P.y_m.values
    ox, oy = L - px, W - py
    link = P.opp_link.values
    tev = P.team_event_id.values
    dpos = np.flatnonzero(isdef)
    out = np.zeros(len(rows), dtype=np.int16)
    for k, i in enumerate(rows):
        hi = np.searchsorted(dpos, i)            # defensive actions strictly before i
        n = 0
        j = hi - 1
        while j >= 0:
            d = dpos[j]
            if per[d] != per[i] or t[d] < t[i] - window:
                break
            if team[d] != team[i] and not (link[d] == tev[i]) and \
                    (ox[d] - px[i]) ** 2 + (oy[d] - py[i]) ** 2 <= radius * radius:
                n += 1
            j -= 1
        out[k] = n
    return out


def _qd(s: str) -> dict:
    return {q["type"]: q.get("value") for q in json.loads(s)} if isinstance(s, str) else {}


def match_passes(ev: pd.DataFrame, home_team: int, keepers: set) -> pd.DataFrame:
    """Features for every pass of ONE match (ev in source order, index 0..n-1)."""
    ev = ev.copy()
    qd = ev.qualifiers.map(_qd)
    ev["q"] = qd.map(set)
    ev["t"] = ev.period.map(xf.PERIODS).fillna(0) * 10000 + ev.minute.astype(float) * 60 + ev.second.fillna(0).astype(float)
    ev["opp_link"] = pd.to_numeric(qd.map(lambda d: d.get("OppositeRelatedEvent")), errors="coerce")
    ev = ev.join(xf.possessions(ev))
    play = ev[ev.poss_id.notna()]
    P = play.reset_index()
    is_pass = P.type.isin(PASS_TYPES).values
    rows = np.flatnonzero(is_pass)
    if not len(rows):
        return pd.DataFrame()
    # passes so far in the possession by the same team
    team_pass = is_pass & (P.team_id.values == P.poss_team.values)
    cum = pd.Series(team_pass.astype(int)).groupby(P.poss_id.values).cumsum().values - team_pass
    start_t = P.t.values[P.poss_start.map({lab: i for i, lab in enumerate(P["index"])}).astype(int).values]
    prev = [xf.prev_category(P.loc[i - 1] if i > 0 and P.period[i - 1] == P.period[i] else None, P.team_id[i])
            for i in rows]
    press = pressure(P, rows)
    # score and red cards before each pass (source order over the whole match)
    goals = ev[ev.type == "Goal"]
    reds = ev[(ev.type == "Card") & ev.card_type.isin(["Red", "SecondYellow"])]
    lab = P["index"].values[rows]
    tm = P.team_id.values[rows]
    ben = np.where(goals.is_own_goal.astype(bool), -goals.team_id.values, goals.team_id.values)   # -id: own goal
    g_all = np.searchsorted(goals.index.values, lab)
    g_for = np.zeros(len(rows), int)
    r_for = np.zeros(len(rows), int)
    for team_id in np.unique(tm):
        mine = (ben == team_id) | ((ben < 0) & (-ben != team_id))
        sel = tm == team_id
        g_for[sel] = np.searchsorted(goals.index.values[mine], lab[sel])
        r_for[sel] = np.searchsorted(reds.index.values[reds.team_id.values == team_id], lab[sel])
    r_all = np.searchsorted(reds.index.values, lab)
    x, y = P.x_m.values[rows], P.y_m.values[rows]
    ex, ey = P.end_x_m.values[rows], P.end_y_m.values[rows]
    qr = [P.q[i] for i in rows]
    qv = list(qd.values[P["index"].values[rows]])
    ang = np.array([float(d["Angle"]) if d.get("Angle") not in (None, "") else np.nan for d in qv])
    geo = np.arctan2(ey - y, ex - x) % (2 * np.pi)
    ang = np.where(np.isnan(ang), geo, ang)
    pid = P.player_id.values[rows]
    keeper = np.array([(int(p) in keepers) if pd.notna(p) else False for p in pid])
    length = np.hypot(ex - x, ey - y)
    df = pd.DataFrame({
        "event_uid": P.event_uid.values[rows], "match_id": P.match_id.values[rows], "team_id": tm,
        "player_id": pid, "type_raw": P.type.values[rows],
        "completed": ((P.type.values[rows] == "Pass") & (P.outcome.values[rows] == "Successful")).astype(int),
        "offside_pass": P.type.values[rows] == "OffsidePass",
        "x": x, "y": y, "end_x": ex, "end_y": ey, "length": length,
        "angle": ang, "dir_cos": np.cos(ang), "dir_sin_abs": np.abs(np.sin(ang)), "direction": direction(ang),
        "progression": np.hypot(L - x, W / 2 - y) - np.hypot(L - ex, W / 2 - ey),
        "start_zone": zone(x, y), "end_zone": zone(ex, ey),
        "ptype": [pass_type(q, k) for q, k in zip(qr, keeper)], "set_piece": [set_piece_of(q) for q in qr],
        "keeper": keeper,
        **{k: [v in q for q in qr] for k, v in FLAGS.items()},
        "body": ["head" if "HeadPass" in q else ("hands" if q & {"ThrowIn", "KeeperThrow"} else "foot") for q in qr],
        "poss_seconds": np.maximum(0.0, P.t.values[rows] - start_t[rows]), "poss_passes": cum[rows],
        "won_by": P.won_by.values[rows], "prev_event": prev, "pressure_3s": press,
        "minute": P.minute.values[rows].astype(float), "home": tm == home_team,
        "score_diff": 2 * g_for - g_all, "players_for": 11 - r_for, "players_against": 11 - (r_all - r_for),
    })
    return df


def build(match_ids=None) -> pd.DataFrame:
    cols = ["match_id", "event_uid", "team_event_id", "period", "minute", "second", "team_id", "type", "outcome",
            "x_m", "y_m", "end_x_m", "end_y_m", "is_own_goal", "card_type", "player_id", "qualifiers"]
    filt = [("match_id", "in", sorted(match_ids))] if match_ids is not None else None
    ev = pd.read_parquet(CLEAN / "events_all.parquet", columns=cols, filters=filt)
    m = pd.read_parquet(CLEAN / "matches_all.parquet", columns=["match_id", "season", "home_team_id"])
    lu = pd.read_parquet(CLEAN / "lineups_all.parquet", columns=["match_id", "team_id", "player_id", "player_name", "team",
                                                                 "position", "is_starter"])
    keepers = lu[lu.position == "GK"].groupby("match_id").player_id.apply(lambda s: set(s.astype(int))).to_dict()
    # a card's team is the recipient's lineup team where known (as in the xG dataset)
    ev = ev.merge(lu[["match_id", "player_id", "team_id"]].rename(columns={"team_id": "lu_team"}), on=["match_id", "player_id"],
                  how="left")
    ev["team_id"] = np.where((ev.type == "Card") & ev.lu_team.notna(), ev.lu_team, ev.team_id).astype("int64")
    ev = ev.drop(columns="lu_team")
    home = dict(zip(m.match_id, m.home_team_id))
    parts = []
    for i, (mid, g) in enumerate(ev.groupby("match_id", sort=True)):
        parts.append(match_passes(g.reset_index(drop=True), home[mid], keepers.get(mid, set())))
        if i % 100 == 99:
            print(f"  {i + 1} matches", flush=True)
    df = pd.concat(parts, ignore_index=True)
    season = dict(zip(m.match_id, m.season.str.replace("/20", "-", regex=False)))
    df.insert(1, "season", df.match_id.map(season))
    # identity and position (kept for outputs, never features)
    names = lu.drop_duplicates(["match_id", "player_id"]).set_index(["match_id", "player_id"])
    key = pd.MultiIndex.from_arrays([df.match_id, df.player_id.astype("Int64")])
    df["player_name"] = names.player_name.reindex(key).values
    df["team"] = names.team.reindex(key).values
    df["position"] = names.position.reindex(key).values
    df["poss_seconds_log"] = np.log1p(df.poss_seconds)
    df["score_state"] = pd.cut(df.score_diff, [-99, -2, -1, 0, 1, 99],
                               labels=["behind 2+", "behind 1", "level", "ahead 1", "ahead 2+"]).astype(str)
    df["length_log"] = np.log1p(df.length)
    df["data_version"] = data_version()
    return df


def main() -> int:
    df = build()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT, index=False)
    print(df.groupby("season").agg(passes=("completed", "size"), completed=("completed", "mean")))
    return 0


if __name__ == "__main__":
    sys.exit(main())
