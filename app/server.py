"""Read-only JSON API and static front end for the tactical platform (local use only).

    python app/server.py [--port 8765]          binds to 127.0.0.1 only (WhoScored terms: local use)

Endpoints (all GET, all read-only): /findings, /teams, /teams/{id}, /players?search=, /players/{id},
/players/{id}/scouting, /compare?a=&b=&season=, /matches?team=&season=, /matches/{id}, /movers, /models,
/model-cards/{name}. The front end is served at / (hash routes) from app/web/. Data: app/data/ (app/build_data.py).
Players are always addressed by player_id.
"""
import json
import math
import sys
import unicodedata
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles

APP = Path(__file__).resolve().parent
DATA, WEB = APP / "data", APP / "web"
HOST = "127.0.0.1"
CURRENT = ["2025-26", "2026-27"]
STYLE_METRICS = ["axis1", "axis2", "axis3", "axis4", "axis5", "block_height_mix_m", "press_height_m", "possession_share",
                 "field_tilt", "log_ppda", "directness"]


_NODECOMP = str.maketrans({"ø": "o", "Ø": "O", "æ": "ae", "Æ": "AE", "ß": "ss", "ł": "l", "Ł": "L", "đ": "d", "Đ": "D", "ı": "i",
                           "œ": "oe", "Œ": "OE", "þ": "th"})


def fold(s: str) -> str:
    """Accent-insensitive search key (letters with no Unicode decomposition, such as ø, are mapped first)."""
    return unicodedata.normalize("NFKD", str(s).translate(_NODECOMP)).encode("ascii", "ignore").decode().lower()


def rec(df: pd.DataFrame) -> list:
    return json.loads(df.to_json(orient="records", force_ascii=False))


def js(o):
    """JSON-safe (NaN/inf -> None, numpy -> python)."""
    if isinstance(o, dict):
        return {str(k): js(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [js(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        return None if (math.isnan(o) or math.isinf(o)) else float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


class Store:
    """All exported data, loaded once (read-only)."""

    def __init__(self, data: Path = DATA):
        rd = lambda n: json.loads((data / n).read_text(encoding="utf-8"))  # noqa: E731
        self.meta, self.teams_j, self.results = rd("meta.json"), rd("teams.json"), rd("results.json")
        self.models_j, self.scout, self.role_names = rd("models.json"), rd("scouting.json"), rd("role_names.json")
        pq = lambda n: pd.read_parquet(data / n)  # noqa: E731
        self.style, self.pv, self.roles = pq("team_style.parquet"), pq("player_pv.parquet"), pq("player_roles.parquet")
        self.ages, self.risk, self.pcoe = pq("player_ages.parquet"), pq("player_risk.parquet"), pq("player_pcoe.parquet")
        self.xg, self.turn, self.shots = pq("player_xg.parquet"), pq("player_turnovers.parquet"), pq("shots.parquet")
        self.seasons, self.matches = pq("player_seasons.parquet"), pq("matches.parquet")
        self.actions = pq("actions.parquet").set_index("match_id").sort_index()
        self.team_name = {t["team_id"]: t["team"] for t in self.teams_j["teams"]}
        names = self.seasons.sort_values("season").groupby("player_id").player_name.last()
        self.player_name = names.to_dict()
        self.search_index = pd.DataFrame({"player_id": names.index, "name": names.values, "key": [fold(n) for n in names.values]})


@lru_cache(maxsize=1)
def store() -> Store:
    return Store()


app = FastAPI(title="Tactical platform (local, read-only)", docs_url=None, redoc_url=None, openapi_url=None)


# ---------------------------------------------------------------------------------------------- findings
@app.get("/findings")
def findings():
    S = store()
    R, M = S.results, S.models_j
    mv = R["movers"]["results"]["primary"]
    ha, hb = R["v3"]["h_a"], R["v3"]["h_b"]
    rha, rhb = R["v3_robust"]["h_a"], R["v3_robust"]["h_b"]
    ov = {r["metric"]: r for r in R["style"]["opponent_variance_share"]}
    rmse = {r["metric"]: r for r in R["style"]["test_rmse"]}
    mods = {m["id"]: m for m in M["models"]}
    cards = S.scout["cards"]
    pick = {c["name"]: c for c in cards.values() if c["name"] in ("Bruno Fernandes", "Florian Wirtz")}
    es = R["v2"]["event_study_vs_placebo"]
    return js({
        "question": "Does a team's tactical system change how much value a player adds, and can we forecast how a player "
                    "will fit at another club?",
        "answer": "Team style can be measured and is strongly shaped by the opponent, but we found no detectable effect of a "
                  "team's system on a player's value: after a move, quality travels and the playing profile drifts toward "
                  "the role norm rather than toward the new team, so the best transfer forecast we tested is the player's "
                  "own record shrunk toward his role.",
        "cards": [
            {"id": "style", "title": "Style ratings work", "verdict": mods["style"]["verdict"],
             "text": "On the held-out 2026-27 matches the style filter predicts each team's next-match style better than "
                     "season, last-5 or league averages on all five axes.",
             "chart": {"type": "bars", "unit": "RMSE (standardised axis units; lower is better)",
                       "series": ["filter", "season_mean", "last5_mean", "league_mean"],
                       "rows": [{"label": f"axis {i}", **{k: rmse[f'axis{i}'][k] for k in ("filter", "season_mean", "last5_mean", "league_mean")}}
                                for i in range(1, 6)]}},
            {"id": "opponent", "title": "The opponent shapes style", "verdict": "SUCCESS",
             "text": "A large share of what a team 'does' in a match comes from the opponent: on defensive height and space "
                     "conceded deep, the opponent explains half or more of the team's own style signal.",
             "chart": {"type": "bars", "unit": "opponent share of the style signal (0-1)", "series": ["opponent_share_of_a_plus_b"],
                       "rows": [{"label": f"axis {i}", "opponent_share_of_a_plus_b": ov[f"axis{i}"]["opponent_share_of_a_plus_b"]} for i in range(1, 6)]}},
            {"id": "context", "title": "Context doesn't help action models", "verdict": "FAILURE",
             "text": "Adding team context to xG and xPass changed test log loss only in the fourth decimal place.",
             "chart": {"type": "pairs", "unit": "test log loss (lower is better)",
                       "rows": [{"label": "xG", "without": mods["xg"]["summary"]["test_log_loss"], "with": mods["xg"]["summary"]["context_variant_log_loss"]},
                                {"label": "xPass", "without": mods["xpass"]["summary"]["main_log_loss"], "with": mods["xpass"]["summary"]["context_log_loss"]}]}},
            {"id": "system", "title": "No detectable system effect on value", "verdict": "FAILURE",
             "text": "Four designs, one answer: own-team style terms never beat the no-system model (v1), the mover test "
                     "failed, the IV design was not testable, and manager changes moved nothing beyond placebo.",
             "verdicts": [{"name": mods[k]["name"], "verdict": mods[k]["verdict"], "note": mods[k]["verdict_note"]}
                          for k in ("sf_v1", "movers", "sf_v2_iv", "sf_v2_es")],
             "chart": {"type": "placebo", "unit": "estimate vs placebo 95% range (rating value per 90)",
                       "rows": [{"label": k.replace("y1_rating_p90|", "rating value, axis ").replace("ds", ""), **v} for k, v in es.items()
                                if k.startswith("y1_")]}},
            {"id": "profiles", "title": "Profiles move toward the role norm, not the new team", "verdict": ha["verdict"],
             "verdict_extra": "EXPLORATORY",
             "text": "Blending a mover's profile with a template predicts his new profile (registered H-A: SUCCESS on the "
                     "previously used sample), but the league-wide role template does at least as well as the new team's "
                     "(exploratory robustness check).",
             "chart": {"type": "intervals", "unit": "difference in mean profile distance (below 0 = first is closer)",
                       "rows": [{"label": "new-team blend − unchanged (registered)", "value": ha["full"]["P3_minus_P1"], "ci": ha["full"]["P3_minus_P1_ci95"]},
                                {"label": "new-team blend − league blend (exploratory)", "value": rha["control"]["full"]["P3_minus_P3_league"],
                                 "ci": rha["control"]["full"]["P3_minus_P3_league_ci95"]}]}},
            {"id": "shrinkage", "title": "Shrinkage is the best transfer forecast tested", "verdict": mv["verdict"],
             "text": "For 52 movers, the no-system model (the player's record shrunk toward his role) had the lowest error of "
                     "every method, but not by enough to pass the registered test.",
             "chart": {"type": "intervals_abs", "unit": "RMSE of rating value per 90 after the move (95% interval)",
                       "rows": [{"label": k, "value": v, "ci": mv["rmse_ci95"][k]} for k, v in mv["rmse"].items()]}},
            {"id": "risk", "title": "Risk profiles: Bruno Fernandes vs Florian Wirtz", "verdict": "DESCRIPTIVE",
             "text": "Percentiles among players in the same role: both lose the ball a lot; Bruno converts far more of his "
                     "actions into value.",
             "chart": {"type": "risk_pair", "unit": "percentile among same-role players",
                       "players": [{"name": n, "player_id": c["player_id"], "risk": c["risk"]} for n, c in pick.items()]}},
            {"id": "unusual", "title": "Unusual players may be riskier signings", "verdict": "EXPLORATORY",
             "text": "In the exploratory check, how unusual a mover's profile is (not his fit with the new team) carried the "
                     "negative slope. Registered as H-C; awaiting fresh data.",
             "chart": {"type": "intervals", "unit": "slope on value residual (rating value per 90)",
                       "rows": [{"label": "registered H-B mismatch slope", "value": hb["primary"]["slope"], "ci": hb["primary"]["slope_ci95"]}]
                       + [{"label": f"combined model: {k.replace('_', ' ')}", "value": v["slope"], "ci": v["ci95"]}
                          for k, v in rhb["fits"]["d: combined"]["coef"].items()]}},
        ],
        "pending": M["pending"], "confirmatory_scored": M["confirmatory_scored"], "data_limit": S.meta["data_limit"]})


# ---------------------------------------------------------------------------------------------- teams
@app.get("/teams")
def teams():
    S = store()
    return js({"teams": [{k: t[k] for k in ("team_id", "team", "seasons", "current")} | {"archetypes": t["archetypes"]}
                         for t in S.teams_j["teams"]], "axis_names": S.teams_j["axis_names"]})


@app.get("/teams/{team_id}")
def team(team_id: int, season: str | None = None):
    S = store()
    t = next((t for t in S.teams_j["teams"] if t["team_id"] == team_id), None)
    if t is None:
        raise HTTPException(404, "unknown team")
    season = season or t["seasons"][-1]
    if season not in t["seasons"]:
        raise HTTPException(404, "team not in that season")
    st = S.style[(S.style.team_id == team_id) & (S.style.season == season) & S.style.metric.isin(STYLE_METRICS)].sort_values(["date", "match_id"])
    series = {m: rec(g[["match_id", "date", "opponent", "home", "a_mean", "a_sd", "observed", "b_mean"]]) for m, g in st.groupby("metric")}
    bh = S.style[(S.style.season == season) & (S.style.metric == "block_height_mix_m")]
    league = bh.groupby("team_id")["observed"].mean()                 # raw in-match block height, metres from own goal
    adj = bh.groupby("team_id").a_mean.mean()                         # opponent-adjusted rating: metres above/below league
    return js({"team_id": team_id, "team": t["team"], "season": season, "seasons": t["seasons"],
               "archetype": t["archetypes"].get(season), "manager_spells": [s for s in t["manager_spells"] if s["season"] == season],
               "series": series, "metrics": STYLE_METRICS, "axis_names": S.teams_j["axis_names"],
               "block_height": {"team": float(league.get(team_id, np.nan)), "league_min": float(league.min()), "league_max": float(league.max()),
                                "league_mean": float(league.mean()), "team_adjusted_vs_league": float(adj.get(team_id, np.nan)),
                                "unit": "metres from own goal line, season mean of raw in-match values"}})


# ---------------------------------------------------------------------------------------------- players
@app.get("/players")
def players(search: str = Query("", max_length=60), limit: int = 25):
    S = store()
    key = fold(search.strip())
    idx = S.search_index
    hit = idx[idx.key.str.contains(key, regex=False)] if key else idx
    last = S.seasons.sort_values(["season", "minutes"]).groupby("player_id").last()
    hit = hit.assign(minutes=hit.player_id.map(S.seasons.groupby("player_id").minutes.sum())).sort_values("minutes", ascending=False)
    out = [{"player_id": int(r.player_id), "name": r.name, "team": last.team.get(r.player_id), "season": last.season.get(r.player_id),
            "minutes": float(r.minutes), "has_scouting": str(int(r.player_id)) in S.scout["cards"]} for r in hit.head(limit).itertuples()]
    return js({"query": search, "results": out})


def player_seasons(S: Store, pid: int) -> list:
    pv = S.pv[S.pv.player_id == pid]
    out = []
    for r in pv.sort_values("season").itertuples():
        k = (S.roles.season == r.season) & (S.roles.player_id == pid) & (S.roles.team_id == r.team_id)
        role = S.roles[k]
        rk = S.risk[(S.risk.season == r.season) & (S.risk.player_id == pid) & (S.risk.team_id == r.team_id)]
        pc = S.pcoe[(S.pcoe.season == r.season) & (S.pcoe.player_id == pid) & (S.pcoe.team_id == r.team_id)]
        xg = S.xg[(S.xg.season == r.season) & (S.xg.player_id == pid) & (S.xg.team_id == r.team_id)]
        fam = {c.replace("rating_value_", "").replace("_per90", ""): getattr(r, c) for c in S.pv.columns
               if c.startswith("rating_value_") and c.endswith("_per90") and c not in ("rating_value_lo_per90", "rating_value_hi_per90")
               and c != "rating_value_per90"}
        out.append({
            "season": r.season, "team_id": int(r.team_id), "team": r.team, "minutes": r.minutes, "matches": r.matches,
            "value_p90": r.rating_value_per90, "value_lo": r.rating_value_lo_per90, "value_hi": r.rating_value_hi_per90,
            "families_p90": fam,
            "role": None if role.empty else {
                "role": int(role.role.iloc[0]), "membership": float(role.role_membership.iloc[0]), "depth": float(role.depth.iloc[0]),
                "listed_position": role.listed_position.iloc[0], "role_position_flag": bool(role.role_position_flag.iloc[0]),
                "projected": bool(role.projected.iloc[0]), "p_roles": [float(role[f"p_role_{i}"].iloc[0]) for i in range(1, 9)]},
            "risk": None if rk.empty else rec(rk)[0],
            "pcoe": None if pc.empty else rec(pc)[0], "xg": None if xg.empty else rec(xg)[0]})
    return out


@app.get("/players/{pid}")
def player(pid: int):
    S = store()
    if pid not in S.player_name:
        raise HTTPException(404, "unknown player")
    age = S.ages[S.ages.player_id == pid]
    tu = S.turn[S.turn.player_id == pid]
    sh = S.shots[S.shots.player_id == pid]
    return js({"player_id": pid, "name": S.player_name[pid], "age": None if age.empty else int(age.age.iloc[0]),
               "age_source": "WhoScored page 'age' at his latest allowed match", "seasons": player_seasons(S, pid),
               "turnovers": rec(tu[["season", "x", "y", "kind", "value_lost"]]),
               "shots": rec(sh[["season", "match_id", "x", "y", "goal", "is_penalty", "body_part", "xg", "minute"]]),
               "has_scouting": str(pid) in S.scout["cards"], "role_names": S.role_names})


@app.get("/players/{pid}/scouting")
def scouting(pid: int):
    S = store()
    c = S.scout["cards"].get(str(pid))
    if c is None:
        raise HTTPException(404, "no >= 900-minute unit in 2025-26 or 2026-27 rounds 1-10 for this player")
    return js({**c, "strip": S.scout["strips_by_role"][str(c["role"])], "label": S.scout["label"], "rule": S.scout["rule"],
               "disp_band": S.scout["disp_band"]})


@app.get("/compare")
def compare(a: int, b: int, season: str = "2025-26"):
    S = store()
    out = []
    for pid in (a, b):
        if pid not in S.player_name:
            raise HTTPException(404, f"unknown player {pid}")
        ss = [s for s in player_seasons(S, pid) if s["season"] == season]
        ss = sorted(ss, key=lambda s: -s["minutes"])
        card = S.scout["cards"].get(str(pid))
        out.append({"player_id": pid, "name": S.player_name[pid], "season": season, "unit": ss[0] if ss else None,
                    "scouting_risk": card["risk"] if card else None, "forecast": card["forecast"] if card else None})
    return js({"season": season, "players": out})


# ---------------------------------------------------------------------------------------------- matches
@app.get("/matches")
def matches(team: int | None = None, season: str | None = None):
    S = store()
    m = S.matches
    if team is not None:
        m = m[(m.home_team_id == team) | (m.away_team_id == team)]
    if season:
        m = m[m.season == season]
    return js({"matches": rec(m.sort_values(["date", "match_id"]))})


@app.get("/matches/{mid}")
def match(mid: int):
    S = store()
    info = S.matches[S.matches.match_id == mid]
    if info.empty:
        raise HTTPException(404, "unknown match")
    a = S.actions.loc[[mid]].reset_index().sort_values("action_seq")
    a["minute_f"] = a.t / 60.0
    tl = []
    for tid, g in a.groupby("team_id"):
        g = g.sort_values("t")
        tl.append({"team_id": int(tid), "team": S.team_name.get(int(tid)), "t": (g.t / 60).round(2).tolist(),
                   "value": g.rating_value.fillna(0).cumsum().round(4).tolist(),
                   "xg": g.xg.fillna(0).where(g.type == "shot", 0).cumsum().round(4).tolist()})
    seqs = a.groupby("seq").agg(team_id=("team_id", "first"), start=("t", "first"), end=("t", "last"), n=("type", "size"),
                                value=("rating_value", "sum"), phase=("phase", "first"),
                                shot=("type", lambda s: bool((s == "shot").any()))).reset_index()
    players = {str(int(p)): S.player_name.get(int(p), str(int(p))) for p in a.player_id.dropna().unique()}
    cols = ["action_seq", "seq", "period", "minute", "t", "team_id", "player_id", "type", "result", "x", "y", "end_x", "end_y",
            "xg", "rating_value", "phase"]
    act = {c: a[c].tolist() for c in cols}
    return js({"match": rec(info)[0], "actions": act, "players": players, "timelines": tl,
               "sequences": rec(seqs.assign(start=(seqs.start / 60).round(2), end=(seqs.end / 60).round(2)).round({"value": 4})),
               "notes": {"phase": "possession phase v1.5 matched to the sequence start by time and team (approximate; "
                                  "unlabelled where no phase start was found within 30 s)",
                         "sequence": "a run of consecutive actions by one team within a period",
                         "coordinates": "metres on 105 x 68, each team attacking left to right"}})


# ---------------------------------------------------------------------------------------------- movers / models
@app.get("/movers")
def movers():
    S = store()
    R = S.results
    pm = pd.DataFrame(R["movers"]["per_mover"])
    y1 = pm[pm.y == "y1_rating_p90"][["window", "player_id", "player_name", "old_team", "new_team", "pre_move", "M0 (kept)",
                                      "actual", "post_minutes", "B1", "B2", "B3"]].rename(columns={"M0 (kept)": "forecast"})
    return js({"label": "mover test: pre-registered, scored once; v3 results: pre-registered, previously used sample; "
                        "robustness: exploratory",
               "dumbbell": rec(y1.sort_values("actual")), "primary": R["movers"]["results"]["primary"],
               "v3": {"h_a": R["v3"]["h_a"], "h_b": R["v3"]["h_b"], "per_mover": R["v3"]["per_mover"]},
               "robust": R["v3_robust"]})


@app.get("/models")
def models():
    S = store()
    return js({**S.models_j, "data_version": S.meta["data_version"], "data_limit": S.meta["data_limit"],
               "inputs_sha256": S.meta["inputs_sha256"]})


@app.get("/model-cards/{name}", response_class=PlainTextResponse)
def model_card(name: str):
    p = DATA / "model_cards" / name
    if not name.endswith(".md") or "/" in name or "\\" in name or not p.exists():
        raise HTTPException(404, "no such model card")
    return p.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------------------------- front end
@app.get("/")
def index():
    return FileResponse(WEB / "index.html")


if WEB.exists():
    app.mount("/web", StaticFiles(directory=WEB), name="web")


def main():
    import uvicorn
    port = 8765
    if "--port" in sys.argv:
        port = int(sys.argv[sys.argv.index("--port") + 1])
    store()                                                     # load before serving
    uvicorn.run(app, host=HOST, port=port, log_level="warning")


if __name__ == "__main__":
    main()
