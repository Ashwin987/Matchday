"""App v4 view models: Teams & styles (style map, clusters, team pages, manager changes) and the exploratory player game-state panel.
Read-only; data from app/data/v4/ (app/build_data_v4.py). Registered under /api/v4/ by app/server.py.
"""
import json
from functools import lru_cache
from pathlib import Path

from fastapi import HTTPException

APP = Path(__file__).resolve().parent
V4 = APP / "data" / "v4"


@lru_cache(maxsize=1)
def data() -> dict:
    rd = lambda n: json.loads((V4 / n).read_text(encoding="utf-8"))  # noqa: E731
    d = {k: rd(f"{k}.json") for k in ("styles", "team_pages", "manager_changes", "players_panel", "v4_numbers", "score_adjust_cv_scored")}
    return d


def adjusted_status() -> dict:
    cv = data()["score_adjust_cv_scored"]
    passed = cv["verdict"] == "Passed"
    return {"verdict": cv["verdict"], "folds_better": cv["folds_adjusted_better_primary"], "label": "Score-adjusted" if passed else "Score-adjusted (exploratory)",
            "default": "adjusted" if passed else "raw",
            "note": ("Score-adjusted ratings passed the pre-registered test." if passed else
                     f"Exploratory: score-adjusted ratings did not beat raw ratings in the pre-registered test ({cv['folds_adjusted_better_primary']} of 5 folds; "
                     "all 5 needed), so raw ratings are the default.")}


def styles() -> dict:
    D = data()
    S = D["styles"]
    teams = sorted({(p["team_id"], p["team"]) for p in S["points"]}, key=lambda x: x[1])
    return {**S, "adjusted": adjusted_status(), "teams": [{"team_id": t, "team": n} for t, n in teams],
            "manager_headline": D["manager_changes"]["headline"]}


def team(team_id: int, season: str | None) -> dict:
    D = data()
    pages = D["team_pages"]["pages"]
    seasons = sorted({k.split("|")[0] for k in pages if int(k.split("|")[1]) == team_id})
    if not seasons:
        raise HTTPException(404, "unknown team")
    season = season if season in seasons else seasons[-2] if "2026-27" in seasons and len(seasons) > 1 else seasons[-1]
    P = pages[f"{season}|{team_id}"]
    S = D["styles"]
    changes = [c for c in D["manager_changes"]["changes"] if c["team_id"] == team_id]
    path = [p for p in S["points"] if p["team_id"] == team_id]
    return {**P, "seasons": seasons, "axis_names": {a: v["name"] for a, v in S["axis_names"].items()},
            "clusters_by_season": D["team_pages"]["clusters_by_team"].get(str(team_id), []), "path": path,
            "manager_changes": changes, "adjusted": adjusted_status()}


def managers() -> dict:
    D = data()
    M = D["manager_changes"]
    return {**M, "axis_names": {a: v["name"] for a, v in D["styles"]["axis_names"].items()}, "adjusted": adjusted_status()}


def player(pid: int, season: str | None) -> dict:
    P = data()["players_panel"]
    rows = [v for k, v in P.items() if int(k.split("|")[1]) == pid]
    if season:
        rows = [r for r in rows if r["season"] == season]
    return {"units": sorted(rows, key=lambda r: -r["minutes"]), "status": "exploratory",
            "labels": {"shots_p90": "Shots per 90 (excl. penalties)", "npxg_p90": "npxG per 90", "npxg_per_shot": "npxG per shot", "xa_p90": "xA per 90",
                       "turnover_cost_p90": "Turnover cost per 90", "risky_passes_p90": "Risky passes per 90", "value_gained_p90": "Value gained per 90"},
            "min_minutes": 900}


def register(api, server_module):
    js = server_module.js

    @api.get("/v4/styles")
    def _styles():
        return js(styles())

    @api.get("/v4/team/{team_id}")
    def _team(team_id: int, season: str | None = None):
        return js(team(team_id, season))

    @api.get("/v4/managers")
    def _managers():
        return js(managers())

    @api.get("/v4/player-gs/{pid}")
    def _player(pid: int, season: str | None = None):
        return js(player(pid, season))
