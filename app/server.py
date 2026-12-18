"""Read-only JSON API and static front end for the tactical platform (served on 127.0.0.1; the public site is a static export).

    python app/server.py [--port 8765]          binds to 127.0.0.1 only (public site: src/export_static.py; raw event data are not redistributed)

Endpoints (all GET, all read-only): /findings, /teams, /teams/{id}, /players?search=, /players/{id},
/players/{id}/scouting, /compare?a=&b=&season=, /matches?team=&season=, /matches/{id}, /movers, /models,
/model-cards/{name}, /value (PAR leaderboard), /value/player/{id}, /value/departure, /clubs?season=, /clubs/{id},
/transfer-room?season=, /plain-language. The front end is served at / (hash routes) from app/web/. Data: app/data/ (app/build_data.py).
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
from fastapi import APIRouter, FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles

APP = Path(__file__).resolve().parent
DATA, WEB = APP / "data", APP / "web"
sys.path.insert(0, str(APP.parent / "src"))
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
        self.td = pq("player_turnover_danger.parquet") if (data / "player_turnover_danger.parquet").exists() else None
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


class StoreV2:
    """App v2 data (app/data/v2/, app/build_data_v2.py): possessions, position metrics and templates v2.1, map events."""

    def __init__(self, data: Path = DATA / "v2"):
        pq = lambda n: pd.read_parquet(data / n)  # noqa: E731
        self.actions = pq("actions_v2.parquet").set_index("match_id").sort_index()
        self.events = pq("player_events.parquet")
        self.gk_shots = pq("gk_shots.parquet")
        self.pcoe_test = pq("pcoe_2026_27.parquet")
        self.M = pq("positions_metrics.parquet")
        self.gki = pq("gk_intervals.parquet")
        self.R = pd.read_csv(data / "positions_reliability.csv")
        self.T = json.loads((data / "position_templates_v2_1.json").read_text(encoding="utf-8"))
        self.C = json.loads((data / "positions_catalogue.json").read_text(encoding="utf-8"))
        self.cv = json.loads((data / "position_models_v2_cv.json").read_text(encoding="utf-8"))
        self.rel = {(r.metric, r.group): r for r in self.R.itertuples()}


@lru_cache(maxsize=1)
def store2() -> StoreV2:
    return StoreV2()


app = FastAPI(title="Tactical platform (local, read-only)", docs_url=None, redoc_url=None, openapi_url=None)
api = APIRouter(prefix="/api")          # v3.2: every JSON endpoint lives under /api/; every other path is a page (index.html)


# ---------------------------------------------------------------------------------------------- findings
@api.get("/findings")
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
            {"id": "shrinkage", "title": "Shrinkage had the lowest forecast error, but not significantly", "verdict": mv["verdict"],
             "text": "For 52 movers, the no-system model (the player's record shrunk toward his role) had the lowest error of "
                     "every method. Why FAILURE: the registered test needed its advantage over the best baseline (B3) to have a "
                     f"95% interval below 0, and the interval [{mv['diff_ci95'][0]:+.4f}, {mv['diff_ci95'][1]:+.4f}] includes 0.",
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
@api.get("/teams")
def teams():
    S = store()
    return js({"teams": [{k: t[k] for k in ("team_id", "team", "seasons", "current")} | {"archetypes": t["archetypes"]}
                         for t in S.teams_j["teams"]], "axis_names": S.teams_j["axis_names"]})


@api.get("/teams/{team_id}")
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
@api.get("/players")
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


RISK_METRICS = ["gains_p90", "losses_p90", "turnovers_p90", "counters_conceded_p90", "usage", "value_per100_actions", "onoff_xgd_p90"]


def group_peers(season: str, player_id: int, team_id: int):
    """The position-panel peers of a player-season-team: same positions v2 group, same season, >= 900 minutes."""
    M = store2().M
    u = M[(M.season == season) & (M.player_id == player_id) & (M.team_id == team_id)]
    if u.empty or pd.isna(u.group.iloc[0]):
        return None, None
    g = u.group.iloc[0]
    return g, M[(M.season == season) & (M.group == g) & M.peer][["season", "player_id", "team_id"]]


def risk_vs_group(S: Store, r: dict) -> dict:
    """Risk percentiles against the SAME peers as the position panel (positions v2 group), not roles-v1 roles."""
    g, peers = group_peers(r["season"], int(r["player_id"]), int(r["team_id"]))
    if peers is None:
        return {**r, "peer_label": "same-role players (no positions v2 group)", "risk_peer_ids": []}
    P = S.risk.merge(peers, on=["season", "player_id", "team_id"], how="inner")
    out = dict(r)
    for k in RISK_METRICS:
        v = r.get(k)
        p = P[k].dropna()
        out[f"{k}_pct"] = None if v is None or (isinstance(v, float) and math.isnan(v)) or p.empty else \
            float(100 * ((p < v).mean() + 0.5 * (p == v).mean()))
    out["n_peers"] = int(len(P))
    out["peer_label"] = f"{g} players (positions v2 group, the panel's peers)"
    out["risk_peer_ids"] = sorted(int(x) for x in P.player_id)
    return out


def turnover_danger(S: Store, season: str, pid: int):
    """Turnover danger for the player-season (all teams; >= 900 minutes, outfield): actual vs expected opponent chances."""
    if S.td is None:
        return None
    t = S.td[(S.td.season == season) & (S.td.player_id == pid)]
    if t.empty:
        return None
    r = rec(t)[0]
    r["note"] = ("expected = model of turnover location, type, phase, game state, home and both teams' pre-match styles; "
                 + ("out-of-fold (development season)" if season != "2026-27" else "2026-27 rounds 1-10, descriptive only"))
    return r


NPXG_COLS = ["np_shots", "npxg", "np_goals", "npxg_p90", "npxg_per_shot", "goals_minus_npxg", "goals_minus_npxg_lo90",
             "goals_minus_npxg_hi90", "goals_minus_npxg_p90"]


def npxg_card(season: str, pid: int, team_id: int):
    """Non-penalty xG fields for the player card (xg-v1.2; penalties excluded; 90% shot-bootstrap interval)."""
    P = store_v2x()
    if P is None:
        return None
    d = P.npxg[(P.npxg.season == season) & (P.npxg.player_id == pid) & (P.npxg.team_id == team_id)]
    return None if d.empty else {**rec(d[NPXG_COLS])[0], "model": "xg-v1.2, penalties excluded"}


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
            "risk": None if rk.empty else risk_vs_group(S, rec(rk)[0]),
            "value_version": getattr(r, "model_version", "pv-v1.2"), "penalties": int(getattr(r, "penalties", 0) or 0),
            "value_p90_v11": getattr(r, "rating_value_per90_v11", None),
            "pcoe": None if pc.empty else rec(pc)[0], "xg": None if xg.empty else rec(xg)[0],
            "npxg_card": npxg_card(r.season, pid, int(r.team_id)),
            "turnover_danger": turnover_danger(S, r.season, pid)})
        if out[-1]["pcoe"] is None and r.season == "2026-27":           # stored frozen xpass-v1 test predictions
            t = store2().pcoe_test
            t = t[(t.player_id == pid) & (t.team_id == r.team_id)]
            if not t.empty:
                out[-1]["pcoe"] = {**rec(t)[0], "pcoe_per100_open_play": None}
    return out


@api.get("/players/{pid}")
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


@api.get("/players/{pid}/scouting")
def scouting(pid: int):
    S = store()
    c = S.scout["cards"].get(str(pid))
    if c is None:
        raise HTTPException(404, "no >= 900-minute unit in 2025-26 or 2026-27 rounds 1-10 for this player")
    return js({**c, "strip": S.scout["strips_by_role"][str(c["role"])], "label": S.scout["label"], "rule": S.scout["rule"],
               "disp_band": S.scout["disp_band"]})


@api.get("/compare")
def compare(a: int, b: int, season: str = "2025-26"):
    S = store()
    out = []
    for pid in (a, b):
        if pid not in S.player_name:
            raise HTTPException(404, f"unknown player {pid}")
        ss = [s for s in player_seasons(S, pid) if s["season"] == season]
        ss = sorted(ss, key=lambda s: -s["minutes"])
        card = S.scout["cards"].get(str(pid))
        try:
            pos = position_panel(pid, season, maps=False)
        except HTTPException:
            pos = None
        out.append({"player_id": pid, "name": S.player_name[pid], "season": season, "unit": ss[0] if ss else None,
                    "scouting_risk": card["risk"] if card else None, "forecast": card["forecast"] if card else None,
                    "position": pos})
    pa, pb = out[0]["position"], out[1]["position"]
    cmp_ = None
    if pa and pb:
        if pa["group"] == pb["group"]:
            cmp_ = {"mode": "same group", "group": pa["group"], "note": f"both {pa['group']}: the {pa['group']} panel side by side"}
        else:
            ka = {i["metric"] for b in pa["blocks"] for i in b["items"]}
            kb = {i["metric"] for b in pb["blocks"] for i in b["items"]}
            shared = [i["metric"] for b in pa["blocks"] for i in b["items"] if i["metric"] in kb]
            cmp_ = {"mode": "cross group", "groups": [pa["group"], pb["group"]], "shared": shared,
                    "note": f"{pa['group']} vs {pb['group']}: only metrics in both templates are shown; each percentile is "
                            "against the player's own group"}
    return js({"season": season, "players": out, "position_compare": cmp_})


# ---------------------------------------------------------------------------------------------- matches
@api.get("/matches")
def matches(team: int | None = None, season: str | None = None):
    S = store()
    m = S.matches
    if team is not None:
        m = m[(m.home_team_id == team) | (m.away_team_id == team)]
    if season:
        m = m[m.season == season]
    return js({"matches": rec(m.sort_values(["date", "match_id"]))})


@api.get("/matches/{mid}")
def match(mid: int):
    S = store()
    info = S.matches[S.matches.match_id == mid]
    if info.empty:
        raise HTTPException(404, "unknown match")
    a = store2().actions.loc[[mid]].reset_index().sort_values("action_seq").reset_index(drop=True)
    tl = []
    for tid, g in a.groupby("team_id"):
        g = g.sort_values("t")
        tl.append({"team_id": int(tid), "team": S.team_name.get(int(tid)), "t": (g.t / 60).round(2).tolist(),
                   "value": g.rating_value.fillna(0).cumsum().round(4).tolist(),
                   "xg": g.xg.fillna(0).where(g.type == "shot", 0).cumsum().round(4).tolist()})
    # replays = the context layer's possessions (phases v1.5); a possession starts at every restart, so none crosses a stoppage
    order = {p: i for i, p in enumerate(dict.fromkeys(a.possession_id))}
    a["seq"] = a.possession_id.map(order).astype(int)
    seqs = a.groupby("seq").agg(possession_id=("possession_id", "first"), team_id=("team_id", "first"), minute=("minute", "first"),
                                n=("type", "size"), value=("rating_value", "sum"), phase=("phase_v1_5", "first"),
                                shot=("type", lambda s: bool((s == "shot").any()))).reset_index()
    seqs["label"] = [f"{int(r.minute)}' {S.team_name.get(int(r.team_id))} · {r.n} actions · value {r.value:+.3f} · {r.phase}"
                     for r in seqs.itertuples()]
    # passes leading to a shot: the action right before a shot in the same possession, by the same team, a pass or cross
    prev_shot = (a.type.shift(-1) == "shot") & (a.possession_id.shift(-1) == a.possession_id) & (a.team_id.shift(-1) == a.team_id)
    a["to_shot"] = prev_shot & a.type.isin(["pass", "cross"])
    players = {str(int(p)): S.player_name.get(int(p), str(int(p))) for p in a.player_id.dropna().unique()}
    cols = ["action_seq", "seq", "period", "minute", "t", "team_id", "player_id", "type", "result", "x", "y", "end_x", "end_y",
            "xg", "rating_value", "phase_v1_5", "to_shot", "restart", "score_home", "score_away"]
    act = {c: a[c].tolist() for c in cols}
    act["phase"] = act.pop("phase_v1_5")
    return js({"match": rec(info)[0], "actions": act, "players": players, "timelines": tl, "sequences": rec(seqs.round({"value": 4})),
               "notes": {"phase": "possession phase v1.5 from the context layer (stored labels)",
                         "sequence": "a possession of the context layer (phases v1.5); it starts at every restart, kick-off and "
                                     "change of control, so a replay never crosses a stoppage",
                         "coordinates": "metres on 105 x 68, each team attacking left to right"}})


# ---------------------------------------------------------------------------------------------- positions v2.1
REL_FLOOR = 0.4


def _definition(m: dict) -> str:
    den = {"90": "per 90 minutes", "opp": "per 1,000 opponent touches while he was on the pitch"}.get(m["den"], f"divided by {m['den']}")
    return f"{m['label']}: {m['num']} {den}" + (f" (x {m['scale']})" if m["scale"] not in (1, 1000) else "")


def _unit(pid: int, season: str | None):
    M = store2().M
    u = M[M.player_id == pid]
    if u.empty:
        raise HTTPException(404, "no position unit for this player")
    seasons = sorted(u.season.unique())
    if season is None:
        pref = [s for s in ("2025-26", "2024-25", "2026-27") if s in set(u[u.peer].season)] or seasons[::-1]
        season = pref[0]
    uu = u[u.season == season]
    if uu.empty:
        raise HTTPException(404, f"no unit in {season}")
    return uu.sort_values("minutes").iloc[-1], seasons, season


def _pct(row, metric, peers: pd.DataFrame, own: bool):
    v = row[metric]
    if pd.isna(v):
        return None
    if own and not pd.isna(row.get(f"{metric}_pct")):
        return float(row[f"{metric}_pct"])
    p = peers[metric].dropna()
    return None if p.empty else float(100 * ((p < v).mean() + 0.5 * (p == v).mean()))


def position_panel(pid: int, season: str | None = None, vs: str | None = None, maps: bool = True) -> dict:
    S2 = store2()
    row, seasons, season = _unit(pid, season)
    group = row.group
    cmp_group = vs if vs in (group, row.get("second_group")) and vs else group
    M = S2.M
    peers = M[(M.season == season) & (M.group == cmp_group) & M.peer]
    own = cmp_group == group and bool(row.peer)
    cat = S2.C["metrics"]
    tg = S2.T["groups"][cmp_group]

    def item(m, extra=None):
        k = m["metric"] if isinstance(m, dict) else m
        c = cat[k]
        r = S2.rel.get((k, cmp_group))
        rel = None if r is None or r.reliability != r.reliability else float(r.reliability)
        return {"metric": k, "label": c["label"], "direction": c["direction"], "value": None if pd.isna(row[k]) else float(row[k]),
                "percentile": _pct(row, k, peers, own), "reliability": rel, "r": None if r is None or r.r != r.r else float(r.r),
                "reliability_label": "low" if r is None else r.label, "n_reliability": None if r is None else int(r.n),
                "definition": _definition(c), "peers": int(len(peers)), **(extra or {})}

    blocks = []
    in_panel = set()
    for b in tg["blocks"]:
        its = []
        for m in b["chosen"]:
            it = item(m, {"always_shown": m.get("always_shown", False), "note": m.get("note")})
            if m["metric"] in ("gk_goals_prevented_p90", "gk_goals_prevented_per_sot"):
                gi = S2.gki[(S2.gki.season == season) & (S2.gki.player_id == pid) & (S2.gki.team_id == row.team_id)]
                if not gi.empty:
                    g0 = gi.iloc[0]
                    it["interval90"] = [float(g0.gp_p90_lo90), float(g0.gp_p90_hi90)] if m["metric"].endswith("p90") else \
                        [float(g0.gp_sot_lo90), float(g0.gp_sot_hi90)]
                    it["note"] = "noisy over one season"
            its.append(it)
            in_panel.add(m["metric"])
        blocks.append({"block": b["block"], "quota": b["quota"], "items": its, "unfilled": b.get("unfilled"), "note": b.get("note")})
    separate = [item(m) for m in tg.get("shown_separately", [])]
    in_panel |= {m["metric"] for m in tg.get("shown_separately", [])}
    more = []
    for k, c in cat.items():
        if cmp_group in c["groups"] and k not in in_panel:
            it = item(k)
            it["flag"] = "LOW RELIABILITY" if (it["reliability"] is None or it["reliability"] < REL_FLOOR) else None
            more.append(it)
    for k, lab in S2.C.get("model_based", {}).items():
        if (k.startswith("gk_") and cmp_group == "GK") or (not k.startswith("gk_") and cmp_group != "GK"):
            v = row.get(k)
            more.append({"metric": k, "label": lab, "direction": "good", "value": None if pd.isna(v) else float(v),
                         "percentile": _pct(row, k, peers, own), "reliability": None, "reliability_label": "n/a",
                         "flag": "CV-validated, test pending", "definition": lab + " (development seasons, out-of-fold predictions)",
                         "peers": int(len(peers))})
    pvr = store().pv[(store().pv.season == season) & (store().pv.player_id == pid) & (store().pv.team_id == row.team_id)]
    if not pvr.empty and "rating_value_per90_v11" in pvr:
        p0 = pvr.iloc[0]
        for k, lab, v in (("rating_value_per90", "Rating value per 90 (pv-v1.2, default: penalties against a penalty baseline)", p0.rating_value_per90),
                          ("rating_value_per90_v11", "Rating value per 90 (pv-v1.1, previous version: penalties at full value)",
                           p0.rating_value_per90_v11)):
            more.append({"metric": k, "label": lab, "direction": "good", "value": None if pd.isna(v) else float(v), "percentile": None,
                         "reliability": None, "reliability_label": "n/a", "flag": None,
                         "definition": f"{lab}; penalties taken: {int(p0.get('penalties', 0) or 0)}", "peers": int(len(peers))})
    out = {"player_id": pid, "name": store().player_name.get(pid, row.player_name), "season": season, "seasons": seasons,
           "peer_ids": sorted(int(x) for x in peers.player_id),
           "team": row.team, "team_id": int(row.team_id), "group": group, "share": float(row.share), "hybrid": bool(row.hybrid),
           "second_group": row.get("second_group") if row.hybrid else None,
           "second_share": float(row.second_share) if row.hybrid and not pd.isna(row.second_share) else None,
           "compared_with": cmp_group, "minutes": float(row.minutes), "peer": bool(row.peer), "peers": int(len(peers)),
           "roles_v1_role": None if pd.isna(row.roles_v1_role) else int(row.roles_v1_role), "label": row.label,
           "blocks": blocks, "shown_separately": separate, "more": more, "template_note": tg.get("note"),
           "first_block": tg.get("first_block"), "templates": "config/position_templates_v2_1.json",
           "models_note": "panels use the baselines; xDuel v2 and PSxG v2 values (CV-validated, test pending) are in 'more'"}
    if maps:
        out["maps"] = position_maps(pid, season, int(row.team_id), group)
    return out


def position_maps(pid: int, season: str, team_id: int, group: str) -> dict:
    S, S2 = store(), store2()
    E = S2.events[(S2.events.player_id == pid) & (S2.events.season == season) & (S2.events.team_id == team_id)]
    pts = lambda d, cols: rec(d[cols])  # noqa: E731
    out = {}
    if group in ("CB", "FB", "DM/CM"):
        out["defensive"] = pts(E[E.type.isin(["Tackle", "Interception", "BallRecovery", "Clearance", "Block"])], ["type", "x", "y"])
        out["aerials"] = pts(E[E.type == "Aerial"], ["x", "y", "won"])
        gd = E[E.type.isin(["Tackle", "Challenge"])].assign(won=lambda d: d.type == "Tackle")
        out["ground"] = pts(gd, ["x", "y", "won", "type"])
    if group == "DM/CM":
        out["recoveries"] = pts(E[E.type == "BallRecovery"], ["x", "y"])
        mids = E.match_id.unique().tolist()
        a = S2.actions.loc[S2.actions.index.isin(mids)]
        p = a[(a.player_id == pid) & (a.type == "pass") & (a.result == "success")]
        import positions as pos
        pr = pos.progressive(p.x.values, p.y.values, p.end_x.values, p.end_y.values)
        out["prog_passes"] = rec(p[pr][["x", "y", "end_x", "end_y"]])
        tu = S.turn[(S.turn.player_id == pid) & (S.turn.season == season) & (S.turn.team_id == team_id)]
        out["turnovers"] = pts(tu, ["x", "y", "kind"])
    if group in ("AM", "W", "ST"):
        sh = S.shots[(S.shots.player_id == pid) & (S.shots.season == season) & (S.shots.team_id == team_id) & ~S.shots.is_penalty]
        out["shots"] = pts(sh, ["x", "y", "xg", "goal", "minute"])
        kp = E[E.type == "Pass"]
        out["chances_open"] = pts(kp[~kp.set_piece], ["x", "y", "end_x", "end_y", "assist"])
        out["chances_set_piece"] = pts(kp[kp.set_piece], ["x", "y", "end_x", "end_y", "assist"])
    if group == "GK":
        g = S2.gk_shots[(S2.gk_shots.gk == pid) & (S2.gk_shots.season == season)]
        out["goal_mouth"] = pts(g, ["goal_mouth_y", "goal_mouth_z", "psxg_baseline", "goal", "minute"])
        out["claims"] = pts(E[E.type.isin(["Claim", "Punch", "KeeperSweeper", "Smother"])], ["type", "x", "y", "won"])
        gi = S2.gki[(S2.gki.season == season) & (S2.gki.player_id == pid) & (S2.gki.team_id == team_id)]
        out["goals_prevented"] = rec(gi)[0] if not gi.empty else None
        out["goal_frame"] = {"y": [30.74, 37.26], "z": 38.0}
    return out


@api.get("/players/{pid}/position")
def player_position(pid: int, season: str | None = None, vs: str | None = None):
    return js(position_panel(pid, season, vs))


# ---------------------------------------------------------------------------------------------- highlights
HL_DIR = APP.parent / "reports" / "highlights"


@api.get("/highlights/{pid}")
def player_highlights(pid: int, season: str = "2025-26", option: str | None = None, include_penalties: bool = False):
    import highlights as hl
    try:
        row, _, season = _unit(pid, season)
        group = row.group
    except HTTPException:
        group = None
    if option is not None and option not in hl.OPTIONS:
        raise HTTPException(400, f"option must be one of {list(hl.OPTIONS)}")
    H = hl.highlights(pid, season, option, group, include_penalties=include_penalties)
    vids = sorted(p.name for p in HL_DIR.glob(f"highlights_{pid}_*.mp4")) if HL_DIR.exists() else []
    H["videos"] = [f"/media/highlights/{v}" for v in vids]
    return js(H)


# ---------------------------------------------------------------------------------------------- movers / models
@api.get("/movers")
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


@api.get("/models")
def models():
    S = store()
    return js({**S.models_j, "data_version": S.meta["data_version"], "data_limit": S.meta["data_limit"],
               "inputs_sha256": S.meta["inputs_sha256"]})


@api.get("/model-cards/{name}", response_class=PlainTextResponse)
def model_card(name: str):
    p = DATA / "model_cards" / name
    if not name.endswith(".md") or "/" in name or "\\" in name or not p.exists():
        raise HTTPException(404, "no such model card")
    return p.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------------------------- value to the club (PAR)
class StorePar:
    """PAR, club data, diamonds, ratings and plain language (app/data/par/, app/content/; src/par.py export)."""

    def __init__(self, data: Path = DATA / "par"):
        pq = lambda n: pd.read_parquet(data / n)  # noqa: E731
        self.par, self.clubs, self.pos = pq("par.parquet"), pq("clubs.parquet"), pq("clubs_positions.parquet")
        self.ratings, self.scout = pq("ratings.parquet"), pq("scout_summaries.parquet")
        import ovr_v2_read                                     # v4.2: OVR = OVR v2; the old OVR kept as onball_* ("On-ball value rating")
        self.ratings = ovr_v2_read.overlay(self.ratings)
        self.diamonds = {"2025-26": pq("diamonds_2025_26.parquet"), "2024-25 (retro)": pq("diamonds_2024_25_retro.parquet")}
        D = pq("departure_draws.parquet")
        self.key = list(zip(D.season, D.player_id, D.team_id))
        self.draws = D[[c for c in D.columns if c.startswith("d") and c[1:].isdigit()]].to_numpy()
        self.idx = {k: i for i, k in enumerate(self.key)}
        self.bk = json.loads((data / "departure_bk.json").read_text(encoding="utf-8"))
        self.meta = json.loads((data / "par_meta.json").read_text(encoding="utf-8"))
        lang = APP / "content" / ("plain_language_v2.json" if (APP / "content" / "plain_language_v2.json").exists() else "plain_language.json")
        self.language = json.loads(lang.read_text(encoding="utf-8"))
        self.version = "v1"
        v2 = DATA / "par_v2"
        if (v2 / "par_v2.parquet").exists():                 # PAR v2: pooled replacement, Scout top tier, big-six diamonds rule
            self.version = "v2"
            self.par = pd.read_parquet(v2 / "par_v2.parquet")
            self.scout = pd.read_parquet(v2 / "scout_summaries_v2.parquet")
            self.diamonds = {"2025-26": pd.read_parquet(v2 / "diamonds_2025_26_v2.parquet"),
                             "2024-25 (retro)": pd.read_parquet(v2 / "diamonds_2024_25_retro_v2rule.parquet"),
                             "2025-26 (v1 rule: outside the top six)": self.diamonds["2025-26"],
                             "2024-25 (retro, v1 rule)": self.diamonds["2024-25 (retro)"]}
            self.v2 = json.loads((v2 / "par_v2.json").read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def store_par() -> StorePar:
    return StorePar()


PAR_COLS = ["season", "player_id", "team_id", "player_name", "team", "group", "minutes", "value_p90", "PAR", "PAR_lo", "PAR_hi",
            "PAA", "PAA_lo", "PAA_hi", "PAR_per38", "PAR_per38_lo", "PAR_per38_hi", "label"]
K_NOTE = ("k = amendment 1 (xG difference per unit of summed value, fitted with an intercept); the registered k (through the origin) "
          "is near 0 and gives the same rankings with points about 48x smaller")


@api.get("/value")
def value(season: str = "2025-26", group: str | None = None, team_id: int | None = None, limit: int = Query(50, le=1000)):
    P = store_par()
    d = P.par[P.par.season == season]
    if group:
        d = d[d.group == group]
    if team_id is not None:
        d = d[d.team_id == team_id]
    d = d.sort_values("PAR", ascending=False).head(limit)
    return js({"season": season, "rows": rec(d[PAR_COLS]), "k_note": K_NOTE, "bk": P.bk["B"], "seasons": sorted(P.par.season.unique())})


def card_attributes(season, pid, tid) -> list:
    """the group's top 4 used strengths (v3.1 card attributes, app/data/positions_v31); [] when not built"""
    try:
        import v3 as _v3
        V = _v3.v3()
        k = (season, int(pid), int(tid))
        import v33 as _v33
        D3 = _v33.v3data()
        g = D3["O"].at[k, "group"] if D3 is not None and k in D3["O"].index else None
        kb = _v3.key_blocks(season, pid, tid, g) if g else None
        if kb is not None:                                              # v5: the key measures on the 75 scale, with values
            return [{"metric": b["metric"], "label": b["block"], "rating": b["rating"], "value_text": b["value_text"], "risk": b["risk"]} for b in kb]
        if V.rel is None or k not in V.cards31.index:
            return []
        if _v33.small_pool(len(_v33.pool(season, V.cards31.loc[k].group if "group" in V.cards31.columns else _v33.unit_row(int(pid), season)[0].group))):
            return []                                                   # v3.4 (L2): no percentiles from a pool under 20
        return [{"metric": a["metric"], "label": _v3.metric_name(a["metric"]), "percentile": a["percentile"]}
                for a in json.loads(V.cards31.loc[k].attributes) if a["percentile"] is not None]
    except Exception:
        return []


@api.get("/value/player/{player_id}")
def value_player(player_id: int):
    P = store_par()
    d = P.par[P.par.player_id == player_id].sort_values("season")
    if d.empty:
        raise HTTPException(404, "no PAR rows for this player")
    r = P.ratings[P.ratings.player_id == player_id]
    sc = P.scout[P.scout.player_id == player_id]
    rows = []
    for x in rec(d[PAR_COLS]):
        k = (x["season"], x["player_id"], x["team_id"])
        rr = r[(r.season == k[0]) & (r.team_id == k[2])]
        ss = sc[(sc.season == k[0]) & (sc.team_id == k[2])]
        x["ovr"] = rr.iloc[0][["ovr", "ovr_lo90", "ovr_hi90", "low_minutes"]].to_dict() if len(rr) else None
        x["attributes"] = card_attributes(x["season"], x["player_id"], x["team_id"])   # v3.4: position measures, not the v2 area ratings
        x["scout"] = {"text": ss.iloc[0].scout, "template": ss.iloc[0].template, "analyst": json.loads(ss.iloc[0].analyst)} if len(ss) else None
        rows.append(x)
    return js({"player_id": player_id, "rows": rows, "k_note": K_NOTE})


@api.get("/value/departure")
def value_departure(player: int, season: str, team_id: int | None = None, replacement: int | None = None,
                    replacement_season: str | None = None):
    """Points lost if the player leaves: replaced by (a) replacement level, (b) average, (c) a named player in his minutes."""
    P = store_par()
    d = P.par[(P.par.player_id == player) & (P.par.season == season)]
    if team_id is not None:
        d = d[d.team_id == team_id]
    if d.empty:
        raise HTTPException(404, "no such player-season")
    x = d.sort_values("minutes").iloc[-1]
    out = {"player": x.player_name, "season": season, "team": x.team, "minutes": float(x.minutes), "k_note": K_NOTE,
           "vs_replacement": {"points": float(x.PAR), "lo90": float(x.PAR_lo), "hi90": float(x.PAR_hi)},
           "vs_average": {"points": float(x.PAA), "lo90": float(x.PAA_lo), "hi90": float(x.PAA_hi)}}
    if replacement is not None:
        ys = replacement_season or season
        y = P.par[(P.par.player_id == replacement) & (P.par.season == ys)]
        if y.empty:
            raise HTTPException(404, "no such replacement player-season")
        y = y.sort_values("minutes").iloc[-1]
        i, j = P.idx[(season, int(x.player_id), int(x.team_id))], P.idx[(ys, int(y.player_id), int(y.team_id))]
        b, k = np.array(P.bk["b"]), np.array(P.bk["k"])
        B = P.bk["B"]
        pts = (x.value_p90 - y.value_p90) * x.minutes / 90 * B["k"] * B["b"]
        X = (P.draws[i] - P.draws[j]) * x.minutes / 90 * k * b
        out["vs_named"] = {"named": y.player_name, "named_season": ys, "named_team": y.team, "points": float(pts),
                           "lo90": float(np.percentile(X, 5)), "hi90": float(np.percentile(X, 95))}
    return js(out)


@api.get("/clubs")
def clubs(season: str = "2025-26"):
    P = store_par()
    c = P.clubs[P.clubs.season == season].sort_values("rank")
    return js({"season": season, "rows": rec(c), "k_note": K_NOTE, "seasons": sorted(P.clubs.season.unique())})


@api.get("/clubs/{team_id}")
def club(team_id: int, season: str = "2025-26"):
    P = store_par()
    c = P.clubs[(P.clubs.team_id == team_id) & (P.clubs.season == season)]
    if c.empty:
        raise HTTPException(404, "no such club-season")
    pos = P.pos[(P.pos.team_id == team_id) & (P.pos.season == season)]
    top = P.par[(P.par.team_id == team_id) & (P.par.season == season)].sort_values("PAR", ascending=False)
    return js({**rec(c)[0], "positions": rec(pos), "players": rec(top[PAR_COLS]), "k_note": K_NOTE})


@api.get("/transfer-room")
def transfer_room(season: str = "2025-26"):
    P = store_par()
    if season not in P.diamonds:
        raise HTTPException(404, "no diamonds list for this season")
    D = P.diamonds[season]
    R = P.ratings.set_index(["season", "player_id", "team_id"])
    s0 = season.split(" ")[0]
    rows = []
    for x in rec(D[D.diamond].sort_values("rank_overall")):
        k = (s0, x["player_id"], x["team_id"])
        x["ovr"] = float(R.ovr.get(k)) if k in R.index and pd.notna(R.ovr.get(k)) else None
        rows.append({c: x.get(c) for c in ("rank_overall", "rank_in_group", "top10", "top5_group", "player_id", "player_name", "team",
                                           "team_id", "group", "age", "minutes", "score_par38", "score_lo90", "score_hi90", "score_basis",
                                           "forecast_p90", "plays_like", "unusualness_pct", "turnovers_pct", "reliability_flags",
                                           "market_value", "ovr", "top20_next", "played_900_next")})
    meta = P.meta["steps"]["6"]
    rule, retro = meta["rule"]["eligible"], meta["retro_check"]
    if P.version == "v2" and "v1 rule" not in season:
        rule = ("Age 24 or under at the end of the season, 900+ minutes, not one of the six traditional big clubs (Arsenal, Chelsea, "
                "Liverpool, Man City, Man Utd, Tottenham).")
        retro = P.v2["d_diamonds"]["retro_check_v2"]
    return js({"season": season, "rows": rows, "rule": rule, "score": meta["rule"]["score"], "par_version": P.version,
               "retro_check": retro, "seasons": list(P.diamonds), "k_note": K_NOTE})


class StoreV2X:
    """PAR v2, npxG card, rest defence, transitions and promising attacks (app/data/par_v2/; src/par_v2.py export)."""

    def __init__(self, data: Path = DATA / "par_v2"):
        pq = lambda n: pd.read_parquet(data / n)  # noqa: E731
        self.npxg, self.par = pq("player_npxg_card.parquet"), pq("par_v2.parquet")
        self.rest, self.trp = pq("rest_defence_team_season.parquet"), pq("transitions_player_season.parquet")
        self.prom = pq("promising_player_season.parquet")
        self.tsum = json.loads((data / "transitions_summary.json").read_text(encoding="utf-8"))
        self.psum = json.loads((data / "promising_summary.json").read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def _store_v2x():
    return StoreV2X()


def store_v2x():
    return _store_v2x() if (DATA / "par_v2" / "par_v2.parquet").exists() else None


@api.get("/rest-defence")
def rest_defence(season: str = "2025-26"):
    P = store_v2x()
    if P is None:
        raise HTTPException(404, "not exported")
    d = P.rest[P.rest.season == season].sort_values("rest_defence_score", ascending=False)
    cols = ["season", "team_id", "team", "n", "rest_defence_score", "rest_defence_rank", "label"] + [
        c for c in d.columns if c.startswith("above_")]
    return js({"season": season, "rows": rec(d[cols]), "note": P.tsum["off_ball_note"],
               "team_reliability": P.tsum["units"]["team_reliability"], "variance": P.tsum["variance"]})


@api.get("/players/{pid}/transitions")
def player_transitions(pid: int):
    P = store_v2x()
    if P is None:
        raise HTTPException(404, "not exported")
    t, p = P.trp[P.trp.player_id == pid], P.prom[P.prom.player_id == pid]
    return js({"player_id": pid, "transitions": rec(t), "promising": rec(p), "note": P.tsum["off_ball_note"],
               "transitions_reliability": P.tsum["units"]["player_reliability"], "promising_reliability": P.psum["reliability"],
               "promising_threshold": P.psum["threshold"]["chosen"]})


@api.get("/plain-language")
def plain_language():
    return js(store_par().language)


# ---------------------------------------------------------------------------------------------- App v3 (Matchday) view models
if (DATA / "v3" / "diamonds_pool_2025_26.parquet").exists():
    import v3 as _v3                                            # app/v3.py: story beats and plain sentences (read-only)
    _v3.register(api, sys.modules[__name__])
    import v33 as _v33                                          # app/v33.py: position profiles, compare, players table, club values (v3.3)
    _v33.register(api, sys.modules[__name__])
    import v42 as _v42                                          # app/v42.py: the player's Contract tab (v4.2)
    _v42.register(api, sys.modules[__name__])
if (DATA / "v4" / "meta.json").exists():
    import v4 as _v4                                            # app/v4.py: Teams & styles and game state (v4, read-only)
    _v4.register(api, sys.modules[__name__])
if (DATA / "v6" / "meta.json").exists():
    import v6 as _v6                                            # app/v6.py: finishing, clutch, pressure, set pieces, profiles, tactic fit (v6)
    _v6.register(api, sys.modules[__name__])
if (DATA / "v64" / "shortlists.json").exists():
    import v64 as _v64                                          # app/v64.py: budget-aware recommendations, Full shortlist, why recommended (v6.4)
    _v64.register(api, sys.modules[__name__])
if (DATA / "v65" / "teams.json").exists():
    import v65 as _v65                                          # app/v65.py: shot maps and shot zones, players and teams for and against (v6.5)
    _v65.register(api, sys.modules[__name__])
if (DATA / "v67" / "clubs.json").exists():
    import v67 as _v67                                          # app/v67.py: "At another club" panels, club role fit (v6.7)
    _v67.register(api, sys.modules[__name__])


# ---------------------------------------------------------------------------------------------- API + front end
def git_commit() -> str:
    import subprocess
    try:
        return subprocess.run(["git", "log", "-1", "--format=%h %cs"], cwd=APP.parent, capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:  # noqa: BLE001
        return "unknown"


SERVING = git_commit()


@api.get("/version")
def version():
    return {"commit": SERVING}


app.include_router(api)


REPORT_DIR = APP.parent / "reports" / "technical_report"


@app.get("/report")
def report_page():
    """The technical report (self-contained HTML built by src/report/build_report.py), served read-only."""
    p = REPORT_DIR / "technical_report.html"
    if not p.exists():
        raise HTTPException(404, "report not built: python src/report/build_report.py")
    return FileResponse(p, media_type="text/html; charset=utf-8")


@app.get("/technical_report.pdf")
def report_pdf():
    p = REPORT_DIR / "technical_report.pdf"
    if not p.exists():
        raise HTTPException(404, "no PDF: use the report's 'Download / print PDF' button")
    return FileResponse(p, media_type="application/pdf", filename="technical_report.pdf")


if WEB.exists():
    app.mount("/web", StaticFiles(directory=WEB), name="web")
HL_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/media/highlights", StaticFiles(directory=HL_DIR), name="highlights")


def _page():
    return FileResponse(WEB / "index.html", media_type="text/html; charset=utf-8", headers={"Cache-Control": "no-store"})


@app.get("/api/{rest:path}")
def api_unknown(rest: str):
    return JSONResponse({"detail": f"unknown API path /api/{rest}"}, status_code=404)


@app.get("/{path:path}")
def spa(path: str):
    """SPA fallback (v3.2): every non-/api path is a page; the client router renders it from the path."""
    return _page()


def main():
    import uvicorn
    port = 8765
    if "--port" in sys.argv:
        port = int(sys.argv[sys.argv.index("--port") + 1])
    store()                                                     # load before serving
    print(f"Serving commit {SERVING} on http://{HOST}:{port}/", flush=True)
    uvicorn.run(app, host=HOST, port=port, log_level="warning")


if __name__ == "__main__":
    main()
