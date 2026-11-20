"""pv-v1 labels and features: one row per action of data/model/pv_v1/actions.parquet.

    python src/pv_features.py      writes data/model/pv_v1/features.parquet

LABELS (per action a_i of team T; window = a_i and the next 9 actions of the same match AND period):
  scores   = 1 if T scores in the window: a successful shot by T, or an own goal by T's opponent
  concedes = 1 if T concedes in the window: a successful shot by the opponent, or an own goal by T
  The window never crosses a period end (a goal early in the second half is not credited to the first half).

FEATURES (VAEP values the state AFTER an action, so the action's own result and end point are legitimate):
  BASE   for a0 (the action) and a1, a2 (the two before it in the same match and period; missing at a period start):
         type, result, body part, start and end x/y, distance and angle to the goal at start and end, movement
         (dx, dy, length); time since a1 and since a2; whether a1 / a2 were by the same team. a1 and a2 are put
         into a0's team frame (an opponent's coordinates are rotated: x -> 105 - x, y -> 68 - y).
  SHOT   xg0: for a shot, the xg-v1.2 value (development: out-of-fold; 2026-27: the frozen model); else missing.
  STATE  score difference (acting team, before the action), minute, home, players for / against.
  START  how the current possession began (shared possession definition of xG / xPass / context): open-play
         change of possession vs restart, restart type, x where it began, seconds since an open-play regain
         (clock seconds since the possession's first action; missing for restarts), and whether the acting team
         is the team in possession.
  OPP    the opponent's pre-match ratings (style-ratings-v1, a_mean and a_sd): log PPDA, pressing height,
         mix-adjusted block height, defensive height axis, space conceded deep axis, reception depth.
  OWN    the acting team's pre-match ratings: possession vs direct axis, passes per possession, verticality axis.
  Never features: player or team identity, match, phase labels, anything after the 10-action window starts.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pv_actions as pa  # noqa: E402
import xg_features as xf  # noqa: E402
import xpass_v2_features as f2  # noqa: E402
from build_player_tables import qsets  # noqa: E402

OUT = pa.OUT
L, W = pa.L, pa.W
WINDOW = 10
K = 3                       # a0, a1, a2
GROUPS = {
    "BASE": {"num": [f"{c}_{k}" for k in range(K) for c in ("x", "y", "end_x", "end_y", "dist_start", "angle_start",
                                                           "dist_end", "angle_end", "dx", "dy", "move")]
            + ["dt_1", "dt_2"], "bin": ["same_team_1", "same_team_2"],
             "cat": [f"{c}_{k}" for k in range(K) for c in ("type", "result", "body")]},
    "SHOT": {"num": ["xg0"]},
    "STATE": {"num": ["score_diff", "minute", "players_for", "players_against"], "bin": ["home"]},
    "START": {"num": ["regain_x", "secs_since_regain"], "bin": ["start_open_play", "in_possession"], "cat": ["restart_type"]},
    "OPP": f2.OPP,
    "OWN": f2.OWN,
}
IDENTITY = {"player_id", "player_name", "team_id", "team", "opponent_id", "opponent", "match_id", "event_uid", "season",
            "position", "position_group", "action_seq"}
PHASE_LABELS = {"phase", "phase_v1_1", "phase_v1_2", "phase_v1_3", "phase_v1_4", "phase_v1_5", "advance_10s_m",
                "high_turnover", "counterpress_regain", "lost_open_play", "goals", "shots", "xg", "duration_s",
                "n_passes", "n_events", "game_state", "start_type"}
LABELS = ["scores", "concedes"]


def goal_side(a: pd.DataFrame) -> np.ndarray:
    """Team credited with a goal at each action (0 = none): successful shot -> own team, own goal -> opponent."""
    opp = a.opponent_id.values
    return np.where((a.type.values == "shot") & (a.result.values == "success"), a.team_id.values,
                    np.where(a.type.values == "own_goal", opp, 0))


def labels(a: pd.DataFrame, window: int = WINDOW) -> pd.DataFrame:
    """scores / concedes within the action and the next window-1 actions of the same match and period."""
    g = goal_side(a)
    key = a.match_id.astype(np.int64).values * 10 + a.period.values
    team = a.team_id.values
    s = np.zeros(len(a), bool)
    c = np.zeros(len(a), bool)
    for k in range(window):
        gk = np.roll(g, -k)
        same = np.roll(key, -k) == key
        if k:
            same[-k:] = False
        s |= same & (gk == team)
        c |= same & (gk != 0) & (gk != team)
    return pd.DataFrame({"scores": s.astype(np.int8), "concedes": c.astype(np.int8)}, index=a.index)


def _geo(x, y):
    dist = np.hypot(L - x, W / 2 - y)
    ang = np.arctan2(np.abs(y - W / 2), L - x)
    return dist, ang


def base_features(a: pd.DataFrame) -> pd.DataFrame:
    key = a.match_id.astype(np.int64).values * 10 + a.period.values
    out = {}
    team0 = a.team_id.values
    for k in range(K):
        sh = (lambda col: a[col].shift(k)) if k else (lambda col: a[col])
        valid = (np.roll(key, k) == key) if k else np.ones(len(a), bool)
        if k:
            valid[:k] = False
        tk = sh("team_id").values
        flip = valid & (tk != team0)
        for c, w in (("x", L), ("end_x", L), ("y", W), ("end_y", W)):
            v = sh(c).values.astype(float)
            v = np.where(flip, w - v, v)
            out[f"{c}_{k}"] = np.where(valid, v, np.nan)
        ds, as_ = _geo(out[f"x_{k}"], out[f"y_{k}"])
        de, ae = _geo(out[f"end_x_{k}"], out[f"end_y_{k}"])
        out[f"dist_start_{k}"], out[f"angle_start_{k}"], out[f"dist_end_{k}"], out[f"angle_end_{k}"] = ds, as_, de, ae
        out[f"dx_{k}"] = out[f"end_x_{k}"] - out[f"x_{k}"]
        out[f"dy_{k}"] = out[f"end_y_{k}"] - out[f"y_{k}"]
        out[f"move_{k}"] = np.hypot(out[f"dx_{k}"], out[f"dy_{k}"])
        for c in ("type", "result", "body"):
            out[f"{c}_{k}"] = np.where(valid, sh(c).astype(object).values, "none")
        if k:
            out[f"dt_{k}"] = np.where(valid, a.t.values - sh("t").values, np.nan)
            out[f"same_team_{k}"] = np.where(valid, (tk == team0).astype(float), np.nan)
    return pd.DataFrame(out, index=a.index)


def start_features(a: pd.DataFrame, ev: pd.DataFrame) -> pd.DataFrame:
    """START: possession of each action (shared definition; carries take the previous action's possession)."""
    ep = f2.event_possessions(ev)
    ph = pd.read_parquet(f2.cl.OUT / "possession_phases_v1_1.parquet",
                         columns=["match_id", "poss_seq", "team_id", "won_by", "start_x", "restart_type"])
    d = a[["match_id", "event_uid", "team_id", "t", "period"]].merge(ep, on=["event_uid", "match_id"], how="left")
    d["poss_seq"] = d.groupby("match_id").poss_seq.ffill()
    d = d.merge(ph.rename(columns={"team_id": "poss_team"}), on=["match_id", "poss_seq"], how="left")
    first_t = d.groupby(["match_id", "poss_seq"]).t.transform("min")
    d["start_open_play"] = (d.won_by.isin(f2.cl.REGAIN) & (d.restart_type == "none")).astype(float)
    d["regain_x"] = d.start_x
    d["secs_since_regain"] = np.where(d.start_open_play == 1, d.t - first_t, np.nan)
    d["in_possession"] = (d.team_id == d.poss_team).astype(float)
    d["restart_type"] = d.restart_type.fillna("unknown")
    return d[["poss_seq", "start_open_play", "regain_x", "secs_since_regain", "in_possession", "restart_type"]].set_index(a.index)


def build(a: pd.DataFrame | None = None) -> pd.DataFrame:
    a = pd.read_parquet(OUT / "actions.parquet") if a is None else a
    m = pd.read_parquet(pa.CLEAN / "matches_all.parquet", columns=["match_id", "home_team_id", "away_team_id"])
    a = a.merge(m, on="match_id", how="left")
    a["opponent_id"] = np.where(a.team_id == a.home_team_id, a.away_team_id, a.home_team_id)
    a = a.drop(columns=["home_team_id", "away_team_id"])
    out = a[["match_id", "season", "event_uid", "action_seq", "period", "minute", "second", "t", "team_id", "opponent_id",
             "player_id", "type", "result", "body", "x", "y", "end_x", "end_y", "penalty",
             "score_diff", "players_for", "players_against", "home"]].copy()
    out = out.join(labels(a)).join(base_features(a))
    xg = pd.read_parquet(xf.MODEL_DIR / "xg_v1.2" / "xg_shot_predictions.parquet", columns=["event_uid", "xg"])
    out = out.merge(xg.rename(columns={"xg": "xg0"}), on="event_uid", how="left")
    out.loc[out.type != "shot", "xg0"] = np.nan
    ev, _ = pa.load_events(sorted(a.match_id.unique()))
    ev["q"] = qsets(ev)
    out = out.join(start_features(out, ev))
    opp = f2.ratings_wide(f2.OPP_METRICS, "opp").rename(columns={"team_id": "opponent_id"})
    own = f2.ratings_wide(f2.OWN_METRICS, "own")
    out = out.merge(opp, on=["match_id", "opponent_id"], how="left").merge(own, on=["match_id", "team_id"], how="left")
    for c in out.columns:
        if out[c].dtype == np.float64:
            out[c] = out[c].astype(np.float32)
        elif out[c].dtype == object and c not in ("event_uid",):
            out[c] = out[c].astype("category")                      # memory: 1.4M rows x 10 string columns
    return out


def main() -> int:
    f = build()
    f.to_parquet(OUT / "features.parquet", index=False)
    print(f.shape)
    print("shots without xg:", int(((f.type == "shot") & f.xg0.isna()).sum()))
    print("missing ratings:", int(f[f2.OPP["num"] + f2.OWN["num"]].isna().any(axis=1).sum()))
    print("missing possession:", int(f.poss_seq.isna().sum()))
    print(f.groupby("season")[LABELS].mean().round(5).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
