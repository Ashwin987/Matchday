"""App v6 view models: finishing, win probability and clutch value, pressure, set pieces, low-block profiles and tactic fit.
Read-only; data from app/data/v6/ (app/build_data_v6.py). Registered under /api/v6/ by app/server.py. Players by player_id.

Wording rules (config/v6_prereg.json): the "clinical finisher" / "strong striker of the ball" labels and the pressure list appear
only when their pre-registered rules passed; tactic fit and low-block profiles are descriptive, never performance predictions.
"""
import json
from functools import lru_cache
from pathlib import Path

from fastapi import HTTPException

APP = Path(__file__).resolve().parent
V6 = APP / "data" / "v6"
SEASONS = ["2024-25", "2025-26", "2026-27"]


@lru_cache(maxsize=1)
def data() -> dict:
    rd = lambda n: json.loads((V6 / n).read_text(encoding="utf-8"))  # noqa: E731
    return {k: rd(f"{k}.json") for k in ("players", "teams", "lists", "models", "relevance", "setpieces")}


def _season(season: str | None) -> str:
    return season if season in SEASONS else "2025-26"


def player(pid: int, season: str | None = None) -> dict:
    D = data()
    s = _season(season)
    P = D["players"].get(str(int(pid))) or {}
    M = D["models"]
    groups = P.get("groups", {})
    group = groups.get(s) or (groups.get(max(groups)) if groups else None)
    sp = P.get("setpieces", {})
    out = {
        "player_id": int(pid), "season": s, "group": group,
        "club": (P.get("club") or {}).get(s),                       # v6.3: his club that season (most minutes) and any other club as a note
        "finishing": P.get("finishing"),
        "clutch": P.get("clutch"),
        "clutch_meta": {"statement": M["clutch"]["statement"], "reliability": M["clutch"]["reliability"]},
        "situations": P.get("situations") if group in D["relevance"]["pressure_groups"] else None,
        "pressure": {"any_pass": M["pressure"]["any_list"], "statement": M["pressure"]["display_statement"], "borderline": M["pressure"].get("borderline", {}),
                     "rows": [r for r in P.get("pressure", []) if r["performs"]] if M["pressure"]["any_list"] else []},
        "setpieces": {"season": sp.get(s), "development": sp.get("development"),
                      "relevant": D["relevance"]["set_pieces"].get(group, []), "sections": (sp.get(s) or sp.get("development") or {}).get("sections", [])},
        "lowblock": (P.get("lowblock") or {}).get(s) if group in D["relevance"]["lowblock_groups"] else None,
        "tactic_fit": (P.get("tactic_fit") or {}).get(s, []),
        "tactic_fit_hidden": (P.get("tactic_fit_hidden") or {}).get(s) or (D["lists"]["meta"]["gk_fit_message"] if group == "GK" else None),
        "fit_label": D["lists"]["meta"]["fit_label"],
        "earlier_result": M["tactic_fit"]["earlier_result"],
        "pending": M["pending"],
        "finishing_meta": {"rows": M["finishing"]["rows"]},
    }
    return out


def team(team_id: int, season: str | None = None) -> dict:
    D = data()
    s = _season(season)
    T = D["teams"].get(f"{s}:{int(team_id)}")
    if T is None:
        raise HTTPException(404, f"No v6 team data for {team_id} in {s}")
    league = [v["setpieces"] for k, v in D["teams"].items() if k.startswith(s + ":") and "setpieces" in v]
    avg = lambda k: (sum(x[k] for x in league if x.get(k) is not None) / max(1, sum(1 for x in league if x.get(k) is not None)))  # noqa: E731
    return {"team_id": int(team_id), "season": s, **T, "n_teams": len(league),
            "league": {k: avg(k) for k in ("sp_xg_p90", "sp_goals_p90", "sp_xg_against_p90", "share_xg_sp", "xg_per_corner")},
            "finishing_label": D["models"]["finishing"]["team_label"], "fit_label": D["lists"]["meta"]["fit_label"],
            "hypothesis": D["models"]["setpieces"]["hypothesis"]}


def lists(season: str | None = None) -> dict:
    D = data()
    s = _season(season)
    return {"season": s, "meta": D["lists"]["meta"], "rows": D["lists"]["seasons"].get(s, {}),
            "pressure": {"any_pass": D["models"]["pressure"]["any_list"], "statement": D["models"]["pressure"]["display_statement"],
                         "performers": D["lists"]["meta"]["pressure_performers"] if D["models"]["pressure"]["any_list"] else [],
                         "borderline": D["models"]["pressure"].get("borderline", {})}}


def setpieces(season: str | None = None) -> dict:
    """The Set Pieces page (/set-pieces): league table of teams and the takers / targets / defenders boards for one season."""
    P = data()["setpieces"]
    s = _season(season)
    return {"season": s, "seasons": P["seasons"], "definition": P["definition"], "data_to": P["data_to"], "data_line": P["data_line"],
            "headline": P["headline"], "team_columns": P["team_columns"], "boards": P["boards"], "pooled_check": P["pooled_check"], **P["seasons_data"][s]}


def models() -> dict:
    M = data()["models"]
    try:                                                                # v6.7: "Club role fit" on the tactic fit card, glossary entry
        import v67
        M = v67.models_patch(M)
    except Exception:                                                  # noqa: BLE001
        pass
    return M


def register(api, server_module):
    js = server_module.js

    @api.get("/v6/player/{pid}")
    def _player(pid: int, season: str | None = None):
        return js(player(pid, season))

    @api.get("/v6/team/{team_id}")
    def _team(team_id: int, season: str | None = None):
        return js(team(team_id, season))

    @api.get("/v6/lists")
    def _lists(season: str | None = None):
        return js(lists(season))

    @api.get("/v6/setpieces")
    def _setpieces(season: str | None = None):
        return js(setpieces(season))

    @api.get("/v6/models")
    def _models():
        return js(models())
