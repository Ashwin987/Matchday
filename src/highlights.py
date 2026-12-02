"""Player highlights: the top 10 actions of a player-season and their full possessions (phases v1.5). Shared by the app
(/highlights/{player_id}) and src/viz/highlight_reel.py. Reads app/data/v2/ (app/build_data_v2.py; pv-v1.2 values).
Penalties are excluded by default (include_penalties=True adds them).

Options: "value" (pv-v1.2 rating value), "shots" (xG), "ball_wins" (rating value of tackles, interceptions, recoveries),
"saves" (baseline PSxG of the shot saved). Default by position group: CB/FB = ball_wins, GK = saves, others = value.
Chosen by model value, not by video; event data shows only the ball and on-ball actions, no off-ball runs.
"""
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
V2 = ROOT / "app" / "data" / "v2"
OPTIONS = {"value": "Top 10 actions by rating value (pv-v1.2)", "shots": "Top 10 shots by xG",
           "ball_wins": "Top 10 ball wins by value (tackles, interceptions, recoveries)", "saves": "Top 10 saves by PSxG (baseline)"}
CAPTION = "Chosen by model value, not by video; event data shows only the ball and on-ball actions, no off-ball runs."
BALL_WIN = ["tackle", "interception", "ball_recovery"]


@lru_cache(maxsize=1)
def actions() -> pd.DataFrame:
    return pd.read_parquet(V2 / "actions_v2.parquet")


@lru_cache(maxsize=1)
def gk_shots() -> pd.DataFrame:
    return pd.read_parquet(V2 / "gk_shots.parquet")


@lru_cache(maxsize=1)
def by_possession() -> dict:
    a = actions()
    return {k: v.index.values for k, v in a.groupby("possession_id")}


@lru_cache(maxsize=1)
def names() -> dict:
    ps = pd.read_parquet(ROOT / "data" / "clean" / "player_tables" / "player_season.parquet", columns=["season", "player_id", "player_name"])
    return ps.sort_values("season").groupby("player_id").player_name.last().to_dict()


@lru_cache(maxsize=1)
def matches() -> pd.DataFrame:
    m = pd.read_parquet(ROOT / "data" / "clean" / "matches_all.parquet",
                        columns=["match_id", "start_date", "home_team_id", "home_team", "away_team_id", "away_team", "home_score", "away_score"])
    m["date"] = pd.to_datetime(m.start_date).dt.strftime("%Y-%m-%d")
    return m.set_index("match_id")


def default_option(group: str | None) -> str:
    return "ball_wins" if group in ("CB", "FB") else "saves" if group == "GK" else "value"


def select(player_id: int, season: str, option: str, n: int = 10, include_penalties: bool = False) -> pd.DataFrame:
    a = actions()
    me = a[(a.player_id == player_id) & (a.season == season)]
    if not include_penalties and "is_penalty" in me:
        me = me[~me.is_penalty.fillna(False).astype(bool)]
    if option == "value":
        top = me.sort_values("rating_value", ascending=False)
        score = top.rating_value
    elif option == "shots":
        top = me[me.type == "shot"].sort_values("xg", ascending=False)
        score = top.xg
    elif option == "ball_wins":
        top = me[me.type.isin(BALL_WIN)].sort_values("rating_value", ascending=False)
        score = top.rating_value
    elif option == "saves":
        g = gk_shots()
        sv = g[(g.gk == player_id) & (g.season == season) & g.save_uid.notna() & (g.goal == 0)][["save_uid", "psxg_baseline"]]
        top = me[me.type == "keeper_save"].merge(sv, left_on="event_uid", right_on="save_uid", how="inner")
        top = top.set_index(me[me.type == "keeper_save"].reset_index().set_index("event_uid").loc[top.event_uid, "index"].values)
        top = top.sort_values("psxg_baseline", ascending=False)
        score = top.psxg_baseline
    else:
        raise ValueError(f"unknown option {option}")
    out = top.head(n).copy()
    out["score"] = score.loc[out.index].values if option != "saves" else out.psxg_baseline.values
    return out


def clip(row_index: int) -> dict:
    """The full possession of one action: every action in order, with values, players, and the match context."""
    a = actions()
    r = a.loc[row_index]
    idx = by_possession()[r.possession_id]
    P = a.loc[idx].sort_values("action_seq")
    m = matches().loc[int(r.match_id)]
    home = int(r.team_id) == int(m.home_team_id)
    nm = names()
    ref = int(r.team_id)

    def fx(v, team, size):            # every team's coordinates run in its own attacking direction: mirror the opponent's
        return None if pd.isna(v) else (float(v) if int(team) == ref else size - float(v))

    acts = [{"seq": int(x.action_seq), "minute": int(x.minute), "team_id": int(x.team_id), "player_id": None if pd.isna(x.player_id) else int(x.player_id),
             "player": nm.get(int(x.player_id)) if not pd.isna(x.player_id) else None, "type": x.type, "result": x.result,
             "x": fx(x.x, x.team_id, 105.0), "y": fx(x.y, x.team_id, 68.0), "end_x": fx(x.end_x, x.team_id, 105.0),
             "end_y": fx(x.end_y, x.team_id, 68.0), "value": float(x.rating_value),
             "xg": None if pd.isna(x.xg) else float(x.xg), "is_target": int(x.action_seq) == int(r.action_seq)}
            for x in P.itertuples()]
    return {"match_id": int(r.match_id), "date": m.date, "home": m.home_team, "away": m.away_team,
            "final_score": f"{int(m.home_score)}-{int(m.away_score)}", "minute": int(r.minute),
            "score_before": f"{int(r.score_home)}-{int(r.score_away)}", "player_team_home": bool(home),
            "phase": r.phase_v1_5, "possession_id": r.possession_id, "target_seq": int(r.action_seq),
            "target_type": r.type, "target_value": float(r.rating_value), "actions": acts}


def highlights(player_id: int, season: str, option: str | None = None, group: str | None = None,
               include_penalties: bool = False) -> dict:
    option = option or default_option(group)
    top = select(player_id, season, option, include_penalties=include_penalties)
    clips = []
    for i, r in top.iterrows():
        c = clip(i)
        c["rank"] = len(clips) + 1
        c["score"] = float(r.score)
        clips.append(c)
    return {"player_id": player_id, "player": names().get(player_id), "season": season, "option": option,
            "option_label": OPTIONS[option], "options": OPTIONS, "default_option": default_option(group), "group": group,
            "total_value_of_10": float(sum(c["target_value"] for c in clips)), "clips": clips, "caption": CAPTION,
            "include_penalties": include_penalties, "rating_version": "pv-v1.2 (penalties valued against a penalty baseline)"}
