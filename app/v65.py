"""v6.5: shot maps and shot zones. Reads app/data/v65 (app/build_data_v65.py); config/shot_zones_v1.json.

Endpoints
    /v65/player/{player_id}             every non-penalty shot he took (all seasons), zone / situation tables per season, his
                                        position group's league averages and the filter cube for that group
    /v65/team/{team_id}?season=         shots FOR and AGAINST one team-season, tables with 90% match-bootstrap ranges, summary lines
    /v65/league?season=                 every team's zone profile for and against, goals by zone and situation
    /v65/players-cols?season=           Players table optional columns: box shot share, npxG per shot in the central box
    /v65/models                         the /models card "Shot maps and zones" and four glossary terms

v6.6: when app/data/v66/summary_lines.json exists (app/build_data_v66.py), the summary lines served are those of the v6.5 rules plus
config/shot_zones_amendment_1.json (post-hoc thresholds); the v6.5 lines stay in app/data/v65/teams.json and are served as summary_v65.
The zone-table note on outside-wide goals comes from the amendment.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import pandas as pd
from fastapi import HTTPException

APP = Path(__file__).resolve().parent
ROOT = APP.parent
D65 = APP / "data" / "v65"
D66 = APP / "data" / "v66"
GROUP_PLURAL = {"GK": "goalkeepers", "CB": "centre-backs", "FB": "full-backs", "DM/CM": "central midfielders", "AM": "attacking midfielders",
                "W": "wingers", "ST": "strikers", "ALL": "all players"}
BODY_LABEL = {"right foot": "Right foot", "left foot": "Left foot", "head": "Header", "other": "Other"}
OUTCOME_LABEL = {"goal": "Goal", "saved": "Saved", "post": "Hit the post", "blocked": "Blocked", "off target": "Off target"}
STATE_LABEL = {"winning": "Winning", "drawing": "Drawing", "losing": "Losing"}
NOISY = "noisy over a season"
SEASON_LABEL = {"2026-27": "2026-27 (rounds 1-10)"}


@lru_cache(maxsize=1)
def data() -> dict | None:
    if not (D65 / "teams.json").exists():
        return None
    P = json.loads((D65 / "players.json").read_text(encoding="utf-8"))
    T = json.loads((D65 / "teams.json").read_text(encoding="utf-8"))
    L = json.loads((D65 / "league.json").read_text(encoding="utf-8"))
    pen = json.loads((D65 / "penalties.json").read_text(encoding="utf-8"))
    cfg = json.loads((ROOT / "config" / "shot_zones_v1.json").read_text(encoding="utf-8"))
    S = pd.read_parquet(D65 / "shots.parquet")
    am_path = ROOT / "config" / "shot_zones_amendment_1.json"
    am = json.loads(am_path.read_text(encoding="utf-8"))["amendment"] if am_path.exists() else None
    sl = json.loads((D66 / "summary_lines.json").read_text(encoding="utf-8"))["teams"] if (D66 / "summary_lines.json").exists() and am else None
    return {"P": P["players"], "T": T["teams"], "L": L["league"], "meta": T["meta"], "pen": pen, "cfg": cfg, "S": S, "am": am, "SL": sl,
            "by_player": {int(k): g for k, g in S.groupby("player_id")}}


AMENDED_RULES = ("Summary lines: v6.5 rules plus amendment 1 (post-hoc, 2026-12-17): a line needs at least 30 shots behind it "
                 "and a meaningful difference from the league (at least 20%, and 0.02 npxG per shot, 0.3 shots per match or 5 percentage points).")


def summary_of(D: dict, key: str) -> tuple[list, str | None, str]:
    """(lines, none text, rules label): amended lines when v6.6 data exists, else the v6.5 lines."""
    X = D["T"][key]
    if D.get("SL") and key in D["SL"]:
        Y = D["SL"][key]
        return Y["summary"], Y["summary_none"], AMENDED_RULES
    return X["summary"], X["summary_none"], "Summary lines: v6.5 rules (config/shot_zones_v1.json)."


def labels(cfg: dict, am: dict | None = None) -> dict:
    return {"zone_note": am["outside_wide_check"]["note_under_zone_table"] if am else None,
            "zones": [{"id": z["id"], "label": z["label"]} for z in cfg["zones"]],
            "situations": [{"id": s["id"], "label": s["label"]} for s in cfg["situations"]["categories"]],
            "body": BODY_LABEL, "outcomes": OUTCOME_LABEL, "states": STATE_LABEL, "noisy": NOISY, "k": cfg["shrinkage_k_shots"],
            "season_labels": SEASON_LABEL, "penalties_note": "Penalties are left out of the map, the zones and the tables, and counted separately."}


def shot_rows(d: pd.DataFrame, with_player: bool) -> list:
    out = []
    for r in d.itertuples(index=False):
        x = {"id": r.event_uid, "se": r.season, "d": r.date, "m": int(r.match_id), "tid": int(r.team_id), "t": r.team, "oid": int(r.opp_id), "opp": r.opponent,
             "h": bool(r.home), "min": int(r.minute), "x": float(r.x), "y": float(r.y), "z": r.zone, "s": r.situation, "bp": r.body_part, "b": r.body,
             "st": r.state, "xg": float(r.xg), "o": r.outcome, "g": int(r.goal)}
        if with_player:
            x["pid"], x["p"] = int(r.player_id), r.player_name
        out.append(x)
    return out


def tables_view(T: dict) -> dict:
    return {k: T[k] for k in ("total", "zones", "situations", "cells", "set_piece", "box_shot_share") if k in T}


# ---------------------------------------------------------------------------------------------- player
def player(pid: int) -> dict:
    D = data()
    if D is None:
        raise HTTPException(404, "no v6.5 data")
    P = D["P"].get(str(int(pid)))
    if P is None:
        return {"available": False, "player_id": int(pid), "note": "No non-penalty shots in the data (2024-25 to 2026-27 rounds 1-10)."}
    seasons = sorted(P["seasons"])
    by = {}
    for se in seasons:
        X = P["seasons"][se]
        g = X["group"]
        LG = D["L"][se]["groups"][g]
        pen = D["pen"]["players"].get(f"{se}|{int(pid)}", [0, 0])
        by[se] = {"group": g, "compare_label": f"{GROUP_PLURAL.get(g, g)}, {SEASON_LABEL.get(se, se)}", "teams": X["teams"], "tables": tables_view(X),
                  "league": {k: LG[k] for k in ("total", "zones", "situations", "cells", "set_piece", "box_shot_share")}, "cube": D["L"][se]["cube"][g],
                  "penalties": {"taken": pen[0], "scored": pen[1]}}
    return {"available": True, "player_id": int(pid), "name": P["name"], "seasons": seasons, "by_season": by,
            "shots": shot_rows(D["by_player"][int(pid)], False), "labels": labels(D["cfg"], D["am"]), "unit": "player",
            "source": "xg-v1.2 shot predictions (non-penalty); zones and situations per config/shot_zones_v1.json"}


# ---------------------------------------------------------------------------------------------- team
def team_seasons(tid: int) -> list:
    return sorted(se for (se, t) in (k.split("|") for k in data()["T"]) if int(t) == int(tid))


def team(tid: int, season: str | None) -> dict:
    D = data()
    if D is None:
        raise HTTPException(404, "no v6.5 data")
    seasons = team_seasons(tid)
    if not seasons:
        raise HTTPException(404, "no such team")
    se = season if season in seasons else ("2025-26" if "2025-26" in seasons else seasons[-1])
    X = D["T"][f"{se}|{int(tid)}"]
    lines, none, rules = summary_of(D, f"{se}|{int(tid)}")
    S = D["S"][D["S"].season == se]
    LG = D["L"][se]["teams"]
    return {"available": True, "team_id": int(tid), "team": X["team"], "season": se, "seasons": seasons, "matches": X["matches"], "unit": "team",
            "summary": [{"rule": ln["rule"], "text": ln["text"]} for ln in lines], "summary_none": none, "summary_rules": rules,
            "summary_detail": lines, "summary_v65": [ln["text"] for ln in X["summary"]] or [X["summary_none"]],
            "for": {"tables": tables_view(X["for"]), "shots": shot_rows(S[S.team_id == int(tid)], True),
                    "penalties": {"taken": X["penalties_for"][0], "scored": X["penalties_for"][1]}},
            "against": {"tables": tables_view(X["against"]), "shots": shot_rows(S[S.opp_id == int(tid)], True),
                        "penalties": {"taken": X["penalties_against"][0], "scored": X["penalties_against"][1]}},
            "league": {k: LG[k] for k in ("total", "zones", "situations", "cells", "set_piece", "box_shot_share")}, "league_team_matches": D["L"][se]["team_matches"],
            "cube": D["L"][se]["cube"]["ALL"], "labels": labels(D["cfg"], D["am"]),
            "links": {"team": f"/styles/team/{int(tid)}?season={se}#shots", "club": f"/club/{int(tid)}?season={se}#shots"},
            "source": "xg-v1.2 shot predictions (non-penalty); zones, situations and summary rules per config/shot_zones_v1.json"}


# ---------------------------------------------------------------------------------------------- league
def league(season: str | None) -> dict:
    D = data()
    if D is None:
        raise HTTPException(404, "no v6.5 data")
    se = season if season in D["L"] else "2025-26"
    rows = []
    for k, X in D["T"].items():
        if X["season"] != se:
            continue

        def prof(T):
            return {"share_of_shots": {z: v["share_of_shots"] for z, v in T["zones"].items()}, "npxg_per_shot": {z: v["npxg_per_shot"] for z, v in T["zones"].items()},
                    "shots": {z: v["shots"] for z, v in T["zones"].items()}, "goals": {z: v["goals"] for z, v in T["zones"].items()},
                    "sp_goals_share": T["set_piece"]["goals_share"], "sp_npxg_share": T["set_piece"]["npxg_share"], "box_shot_share": T["box_shot_share"],
                    "total": T["total"]}
        cells = {cl: v["goals"] for cl, v in X["for"]["cells"].items() if v["goals"]}
        rows.append({"team_id": X["team_id"], "team": X["team"], "matches": X["matches"], "for": prof(X["for"]), "against": prof(X["against"]),
                     "goals_by_cell": cells, "summary": [ln["text"] for ln in summary_of(D, k)[0]] or [summary_of(D, k)[1]],
                     "href": f"/styles/team/{X['team_id']}?season={se}#shots"})
    rows.sort(key=lambda r: r["team"])
    LG = D["L"][se]["teams"]
    return {"season": se, "seasons": sorted(D["L"]), "teams": rows, "labels": labels(D["cfg"], D["am"]), "summary_rules": AMENDED_RULES if D.get("SL") else "Summary lines: v6.5 rules (config/shot_zones_v1.json).",
            "league": {"share_of_shots": {z: v["share_of_shots"] for z, v in LG["zones"].items()}, "npxg_per_shot": {z: v["npxg_per_shot"] for z, v in LG["zones"].items()},
                       "sp_goals_share": LG["set_piece"]["goals_share"], "sp_npxg_share": LG["set_piece"]["npxg_share"], "box_shot_share": LG["box_shot_share"],
                       "goals_by_cell": {cl: v["goals"] for cl, v in LG["cells"].items() if v["goals"]}, "total": LG["total"]}}


def players_cols(season: str | None) -> dict:
    D = data()
    if D is None:
        raise HTTPException(404, "no v6.5 data")
    se = season or "2025-26"
    rows = {}
    for pid, P in D["P"].items():
        X = P["seasons"].get(se)
        if X is None:
            continue
        cb = X["zones"]["central_box"]
        rows[pid] = {"box_shot_share": X["box_shot_share"], "npxg_per_shot_central_box": cb["npxg_per_shot"], "central_box_shots": cb["shots"]}
    return {"season": se, "rows": rows, "columns": [
        {"key": "box_shot_share", "label": "Box shot share", "unit": "% of his non-penalty shots taken inside the penalty area"},
        {"key": "npxg_per_shot_central_box", "label": "npxG per shot, central box", "unit": "average xG of his non-penalty shots from the central box"}]}


# ---------------------------------------------------------------------------------------------- /models
def models() -> dict:
    D = data()
    if D is None:
        return {"cards": [], "glossary": []}
    cfg = D["cfg"]
    R = cfg["summary_rules"]
    zl = "; ".join(f"{z['label']}: {z['rule']}" for z in cfg["zones"])
    card = {
        "id": "v65-shots", "title": "Shot maps and zones", "verdict": "Descriptive",
        "verdict_line": "Where shots come from and how good they are, for every player and every team (for and against); a description, not a model test.",
        "what": {"scout": "Every non-penalty shot on a pitch (circle size = its xG), grouped into seven zones and four situations, compared with the league average for the same zones.",
                 "analyst": f"Zones on a 105 × 68 m pitch ({cfg['coordinates']['conversion']}) {zl}. Situations: open play, counter (the source's fast-break tag), "
                            "set piece (corners, indirect free kicks and throw-ins into the box: the v6 set-piece identification) and direct free kick. Penalties are counted separately."},
        "how": "xG is the saved xg-v1.2 value for each shot (read, never changed); npxG per shot = npxG / shots. Conversion = goals / shots, also shrunk toward the league "
               f"rate for the zone: (goals + {int(cfg['shrinkage_k_shots'])} × league rate) / (shots + {int(cfg['shrinkage_k_shots'])}). League averages: players against "
               "their position group in the same season; teams against all teams. Team values carry a 90% range from 2,000 resamples of the team's matches (league held fixed).",
        "formula": None,
        "why": "A shot's location and situation explain most of its quality; zones make a team's or player's shot profile readable at a glance and comparable with the league.",
        "results": {"text": "Summary lines are written by fixed rules set before any table was computed (config/shot_zones_v1.json): " +
                            f"most dangerous zone ({R['attack_zone']['eligible']}; {R['attack_zone']['pick']}); goals source ({R['goals_source']['eligible']}; {R['goals_source']['pick']}); "
                            f"defence by zone ({R['defence_zone']['eligible']}; {R['defence_zone']['pick']}); set-piece reliance ({R['set_piece_reliance']['eligible']}). "
                            f"A line appears only when its 90% match-bootstrap range excludes zero; otherwise: \"{R['none']}\"" +
                            (" Amendment 1 (post-hoc, after the v6.5 lines were seen) adds two conditions: at least 30 shots behind the line (for 'few shots "
                             "conceded', the league rate over the team's matches), and a difference of at least 20% and at least 0.02 npxG per shot, 0.3 shots "
                             "per match or 5 percentage points. The v6.5 lines are kept for the record." if D.get("SL") else ""), "metrics": [], "chart": None},
        "players": {"scout": ["Bigger circles are better chances; filled circles are goals.",
                              "Zone colours compare npxG per shot with the league average for that zone: warmer = better chances than usual, cooler = worse."],
                    "analyst": [f"Conversion is {NOISY}: a few goals move it a lot; the shrunk value (k = {int(cfg['shrinkage_k_shots'])} shots) is the steadier read."],
                    "read": "Read the zone table with the league column next to it; small zones (a handful of shots) say little.",
                    "not_say": "It does not say a player is a better finisher: finishing skill is the v6 finishing model's job."},
        "limits": {"text": "Zones come from the shot's recorded location; event data has no defender or keeper positions. 2026-27 covers rounds 1-10 only, so its ranges are wide. "
                           f"Config sha256 {D['meta']['config_sha256'][:12]}…",
                   "pending": [], "amendments": ([f"Amendment 1 (post-hoc, 2026-12-17; config/shot_zones_amendment_1.json): {D['am']['reason']} "
                                                  "It adds a 30-shot minimum and minimum differences to every summary rule; tables, ranges and xG are unchanged."]
                                                 if D.get("SL") else [])},
        "summary": {"measures": "Shots, goals, npxG by zone and situation", "method": "Counts and xg-v1.2 sums; match bootstrap for teams",
                    "data": "2024-25, 2025-26, 2026-27 rounds 1-10", "metric": "none (descriptive)", "validation": "totals equal xg-v1.2 and v6 finishing totals", "verdict": "Descriptive"},
        "report_href": "/report#v65", "card_href": "/models#m-v65-shots", "page_href": "/styles#shot-zones", "page_label": "League shot zones"}
    glossary = [
        {"term": "Shot zone", "plain": "One of seven areas a shot is taken from: six-yard box, central box, left box, right box, edge central, outside central, outside wide.",
         "technical": f"From the shot's x/y in metres on a 105 × 68 pitch; {zl} (config/shot_zones_v1.json).", "good": "Shots closer and more central are usually better chances."},
        {"term": "npxG per shot", "plain": "The average quality of a player's or team's non-penalty shots: the chance a typical shot like it is scored.",
         "technical": "Sum of xg-v1.2 over non-penalty shots / number of shots.", "good": f"League average in 2025-26: {D['L']['2025-26']['teams']['total']['npxg_per_shot']:.2f}; six-yard box: {D['L']['2025-26']['teams']['zones']['six_yard']['npxg_per_shot']:.2f}."},
        {"term": "Conversion (noisy)", "plain": "The share of shots that are scored. It swings a lot over one season, so treat it with care.",
         "technical": f"Raw: goals / shots. Shrunk: (goals + {int(cfg['shrinkage_k_shots'])} × league zone rate) / (shots + {int(cfg['shrinkage_k_shots'])}).",
         "good": "Compare with the league rate for the same zone, not across zones."},
        {"term": "Shots against", "plain": "The shots a team's opponents take against it: where they come from and how good they are.",
         "technical": "Every shot counts once FOR the shooting team and once AGAINST its opponent in that match.", "good": "Fewer and worse chances against are better."}]
    return {"cards": [card], "glossary": glossary}


def register(api, server_module):
    js = server_module.js

    @api.get("/v65/player/{pid}")
    def _player(pid: int):
        return js(player(pid))

    @api.get("/v65/team/{tid}")
    def _team(tid: int, season: str | None = None):
        return js(team(tid, season))

    @api.get("/v65/league")
    def _league(season: str | None = None):
        return js(league(season))

    @api.get("/v65/players-cols")
    def _cols(season: str | None = None):
        return js(players_cols(season))

    @api.get("/v65/models")
    def _models():
        return js(models())
