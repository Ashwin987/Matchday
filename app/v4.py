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
    d["v41"] = rd("v41.json") if (V4 / "v41.json").exists() else None
    return d


# ---------------------------------------------------------------------------------------------- v4.1 (post-hoc) wording and ranges
PLAIN_M = {"axis1": "possession ↔ direct", "axis2": "defensive height", "axis3": "space conceded deep", "axis4": "left ↔ right", "axis5": "vertical ↔ patient",
           "possession_share": "possession", "directness": "directness", "long_ball_share": "long-ball share", "log_ppda": "pressing intensity",
           "press_height_m": "pressing height", "block_height_mix_m": "block height", "field_tilt": "field tilt"}


def _f2(x):
    return f"{x:.2f}"


def change_v41(c: dict, r: dict | None) -> dict:
    """A v4 manager change with the v4.1 ranges (block bootstrap + rating uncertainty; too few matches -> no range) and wording."""
    if not r:
        return c
    ppg = (f"points per game {_f2(r['ppg_before'])} ({r['n_before']} matches) → {_f2(r['ppg_after'])} ({r['n_after']} matches)")
    if not r["enough"]:
        summary = (f"Under {c['after_manager']}, {c['team']}: too few matches to judge the style change ({r['n_before']} before, {r['n_after']} after); {ppg}.")
        style_line = "too few matches to judge"
    else:
        clear = [m for m, x in r["style"].items() if x.get("change_clear")]
        words = [x["words"] for x in c["shifts"]][:3]
        if clear:
            style_line = "clear change in " + ", ".join(PLAIN_M.get(m, m) for m in clear)
        elif words:
            style_line = "pointed towards " + ", ".join(words) + ", but no change is clear once the uncertainty is counted"
        else:
            style_line = "a similar style; no change is clear once the uncertainty is counted"
        summary = f"Under {c['after_manager']}, {c['team']}: {style_line}; {ppg}."
    style = {}
    for key in ("style", "style_adjusted"):
        style[key] = {}
        for m, x in c.get(key, {}).items():
            y = r[key].get(m, {})
            style[key][m] = {**{k: x[k] for k in ("before", "after", "change")}, **{k: y[k] for k in y if k.endswith(("lo90", "hi90", "clear", "_blocks_only"))}}
    return {**c, **style, "summary": summary, "style_line": style_line, "enough": r["enough"], "too_few_text": r["too_few_text"],
            "ppg_note": r["ppg_note"], "ranges": "v4.1 block bootstrap"}


def changes_v41(changes: list) -> list:
    V = data()["v41"]
    R = {(x["season"], x["team_id"], x["after_manager"]): x for x in V["managers"]["changes"]} if V else {}
    return [change_v41(c, R.get((c["season"], c["team_id"], c["after_manager"]))) for c in changes]


def robust_block() -> dict | None:
    V = data()["v41"]
    if not V:
        return None
    return {"findings": V["robust"]["findings"], "rows": V["robust"]["rows"], "counts": V["robust"]["counts"], "label": V["label"],
            "players_headline": V["players"]["headline"]}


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
            "manager_headline": D["manager_changes"]["headline"], "game_state": robust_block()}


def team(team_id: int, season: str | None) -> dict:
    D = data()
    pages = D["team_pages"]["pages"]
    seasons = sorted({k.split("|")[0] for k in pages if int(k.split("|")[1]) == team_id})
    if not seasons:
        raise HTTPException(404, "unknown team")
    season = season if season in seasons else seasons[-2] if "2026-27" in seasons and len(seasons) > 1 else seasons[-1]
    P = pages[f"{season}|{team_id}"]
    S = D["styles"]
    changes = changes_v41([c for c in D["manager_changes"]["changes"] if c["team_id"] == team_id])
    path = [p for p in S["points"] if p["team_id"] == team_id]
    return {**P, "seasons": seasons, "axis_names": {a: v["name"] for a, v in S["axis_names"].items()},
            "clusters_by_season": D["team_pages"]["clusters_by_team"].get(str(team_id), []), "path": path,
            "manager_changes": changes, "adjusted": adjusted_status()}


def managers() -> dict:
    D = data()
    M = D["manager_changes"]
    V = D["v41"]
    head = M["headline"]
    extra = {}
    if V:
        mr = V["managers"]
        if mr["n_clear"] == 0:
            head += (" For any single change, the style shift is not clear once match-to-match noise and the ratings' own uncertainty are counted.")
        extra = {"ranges_rule": mr["rule"], "n_enough": mr["n_enough"], "n_too_few": mr["n_too_few"], "n_style_ranges": mr["n_style_ranges"],
                 "n_clear": mr["n_clear"], "n_clear_blocks_only": mr["n_clear_blocks_only"], "block_length": mr["block_length"], "bootstrap": mr["bootstrap"]}
    return {**M, "headline": head, "changes": changes_v41(M["changes"]), **extra,
            "axis_names": {a: v["name"] for a, v in D["styles"]["axis_names"].items()}, "adjusted": adjusted_status()}


def player(pid: int, season: str | None) -> dict:
    P = data()["players_panel"]
    rows = [v for k, v in P.items() if int(k.split("|")[1]) == pid]
    if season:
        rows = [r for r in rows if r["season"] == season]
    V = data()["v41"]
    units = sorted(rows, key=lambda r: -r["minutes"])
    fdr = None
    if V:
        Pl = V["players"]
        b = Pl["bruno"]
        fdr = {"headline": Pl["headline"], "any_survive": Pl["any_survive"], "q": Pl["q"], "units_tested": Pl["units"],
               "survivors": [x for x in Pl["survivors"] if x["player_id"] == pid]}
        for u in units:
            if u["player_id"] == 123761 and u["season"] == b["season"] and u["team"] == b["team"]:
                u["fdr_text"] = b["text"]
            elif not fdr["survivors"]:
                u["fdr_text"] = f"Adjusting for {u['team']}'s game state does not change his numbers clearly (no shift survives the correction across players)."
    return {"units": units, "status": "exploratory", "fdr": fdr,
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
