"""v6 Part 3: set pieces (config/v6_definitions.json set_pieces; config/v6_prereg.json SET_PIECES).

    python src/v6_setpieces.py

Deliveries: corners (CornerTaken), free kicks (FreekickTaken / IndirectFreekickTaken), throw-ins into the box (ThrowIn ending in
the opponent box by PassEndX/PassEndY); penalties excluded. Set-piece shots: xg-v1.2 situation corner / other set piece /
direct free kick (non-penalty). Phase = 10 s after a delivery (same period). Reliability: odd/even matches over the two
development seasons pooled. Outputs (data/v6/): setpiece_players.parquet, setpiece_teams.parquet, setpiece_shots.parquet,
setpiece_summary.json.
"""
from __future__ import annotations

import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v6_common as c  # noqa: E402

ROOT = c.ROOT
SP_SIT = ["corner", "other set piece", "direct free kick"]
WINDOW_S = 10.0
TAKER = ["set_pieces_taken_p90", "corners_taken_p90", "sp_xa_p90", "sp_xa_per_delivery", "sp_chances_p90", "dfk_shots_p90", "dfk_xg_p90"]
TARGET = ["sp_shots_p90", "sp_npxg_p90", "sp_headers_won_opp_box_p90", "sp_goals_p90_shrunk"]
DEFEND = ["sp_aerials_won_own_box_p90", "sp_clearances_p90", "sp_gk_claims_p90"]
COUNTS = ["deliveries", "corners", "free_kicks", "throw_ins_box", "sp_xa", "sp_chances", "dfk_shots", "dfk_xg", "sp_shots", "sp_npxg",
          "sp_goals", "sp_headers_won_opp_box", "sp_aerials_won_own_box", "sp_clearances", "sp_gk_claims"]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def qv(q: pd.Series, name: str) -> pd.Series:
    return q.str.extract(r'"type": "' + name + r'", "value": "([^"]*)"')[0].astype(float)


def has(q: pd.Series, name: str) -> pd.Series:
    return q.str.contains(f'"type": "{name}"', regex=False)


def classify(ev: pd.DataFrame) -> np.ndarray:
    """Set-piece delivery kind per event: corner / free_kick / throw_in_box / '' (v6_definitions set_pieces.deliveries)."""
    q = ev.qualifiers
    passes = ev.type == "Pass"
    corner = passes & has(q, "CornerTaken")
    fk = passes & (has(q, "FreekickTaken") | has(q, "IndirectFreekickTaken")) & ~corner
    ti = passes & has(q, "ThrowIn")
    ti_box = pd.Series(False, index=ev.index)
    if ti.any():
        ex, ey = qv(q[ti], "PassEndX"), qv(q[ti], "PassEndY")
        ti_box.loc[ex.index] = ((ex >= 83) & (ey >= 21.1) & (ey <= 78.9)).values
    return np.select([corner, fk, ti_box], ["corner", "free_kick", "throw_in_box"], "")


def load():
    import positions as ps
    ev = pd.read_parquet(ROOT / "data" / "clean" / "events_all.parquet",
                         columns=["event_uid", "match_id", "team_id", "player_id", "type", "outcome", "period", "x_m", "y_m", "qualifiers", "season"])
    ev["season"] = c.season_fix(ev.season)
    es = pd.read_parquet(ROOT / "data" / "game_state" / "events_state.parquet", columns=["event_uid", "elapsed_s"])
    ev = ev.merge(es, on="event_uid", how="left")
    q = ev.qualifiers
    ev["sp_kind"] = classify(ev)
    passes = ev.type == "Pass"
    corner = ev.sp_kind == "corner"
    fk = ev.sp_kind == "free_kick"
    ti = passes & has(q, "ThrowIn")
    ti_box = ev.sp_kind == "throw_in_box"
    ex, ey = qv(q[ti], "PassEndX"), qv(q[ti], "PassEndY")
    won = ev.outcome == "Successful"
    ev["att_header"] = (ev.type == "Aerial") & won & ps.in_box(ev.x_m, ev.y_m)
    ev["def_aerial"] = (ev.type == "Aerial") & won & ps.in_box(ev.x_m, ev.y_m, ps.OWN_BOX)
    ev["def_clear"] = ev.type == "Clearance"
    ev["def_claim"] = ((ev.type == "Claim") & won) | (ev.type == "Punch")
    gaps = {"qualifier_counts": {k: int(v) for k, v in {"CornerTaken": corner.sum(), "FreekickTaken/IndirectFreekickTaken": fk.sum(),
                                                         "ThrowIn": ti.sum(), "ThrowIn into the box": ti_box.sum(),
                                                         "CornerAwarded events": (ev.type == "CornerAwarded").sum()}.items()},
            "throw_ins_missing_end": int((ex.isna() | ey.isna()).sum()),
            "events_missing_clock": int(ev.elapsed_s.isna().sum())}
    return ev, gaps


def phases(ev: pd.DataFrame) -> pd.DataFrame:
    """Each attacking/defending event joined to the latest delivery (any team) within 10 s in the same period and match."""
    d = ev[ev.sp_kind != ""][["match_id", "period", "elapsed_s", "team_id", "sp_kind"]].dropna(subset=["elapsed_s"])
    d = d.rename(columns={"team_id": "sp_team", "elapsed_s": "sp_t"}).sort_values("sp_t")
    a = ev[(ev.att_header | ev.def_aerial | ev.def_clear | ev.def_claim) & ev.elapsed_s.notna() & ev.player_id.notna()].sort_values("elapsed_s")
    j = pd.merge_asof(a, d, left_on="elapsed_s", right_on="sp_t", by=["match_id", "period"], direction="backward")
    j = j[(j.elapsed_s - j.sp_t <= WINDOW_S) & j.sp_team.notna()]
    att = j.sp_team == j.team_id
    out = pd.DataFrame({"match_id": j.match_id, "player_id": j.player_id.astype("int64"), "team_id": j.team_id,
                        "sp_headers_won_opp_box": (att & j.att_header).astype(float),
                        "sp_aerials_won_own_box": (~att & j.def_aerial).astype(float),
                        "sp_clearances": (~att & j.def_clear).astype(float),
                        "sp_gk_claims": (~att & j.def_claim).astype(float)})
    return out


def shots() -> pd.DataFrame:
    s = pd.read_parquet(ROOT / "data" / "model" / "xg_shots.parquet",
                        columns=["season", "match_id", "event_uid", "player_id", "team_id", "assist_player_id", "is_penalty", "goal", "situation", "x", "y", "body_part"])
    xg = pd.read_parquet(ROOT / "data" / "model" / "xg_v1.2" / "xg_shot_predictions.parquet", columns=["event_uid", "xg"])
    s = s.merge(xg, on="event_uid")
    s = s[~s.is_penalty.astype(bool)].copy()
    s["season"] = c.season_fix(s.season)
    s["sp"] = s.situation.isin(SP_SIT)
    s["goal"] = s.goal.astype(int)
    return s


def player_match(ev, ph, s) -> pd.DataFrame:
    K = ["match_id", "player_id"]
    d = ev[ev.sp_kind != ""].dropna(subset=["player_id"]).astype({"player_id": "int64"})
    parts = [pd.DataFrame({"match_id": d.match_id, "player_id": d.player_id, "deliveries": 1.0, "corners": (d.sp_kind == "corner").astype(float),
                           "free_kicks": (d.sp_kind == "free_kick").astype(float), "throw_ins_box": (d.sp_kind == "throw_in_box").astype(float)})]
    sp = s[s.sp]
    a = sp[sp.assist_player_id.notna()]
    parts.append(pd.DataFrame({"match_id": a.match_id, "player_id": a.assist_player_id.astype("int64"), "sp_xa": a.xg, "sp_chances": 1.0}))
    parts.append(pd.DataFrame({"match_id": sp.match_id, "player_id": sp.player_id.astype("int64"), "sp_shots": 1.0, "sp_npxg": sp.xg,
                               "sp_goals": sp.goal.astype(float),
                               "dfk_shots": (sp.situation == "direct free kick").astype(float),
                               "dfk_xg": np.where(sp.situation == "direct free kick", sp.xg, 0.0)}))
    parts.append(ph.drop(columns="team_id"))
    P = pd.concat(parts, ignore_index=True).fillna(0.0).groupby(K, as_index=False)[COUNTS].sum()
    pm = pd.read_parquet(ROOT / "data" / "clean" / "player_tables" / "player_match.parquet", columns=["season", "match_id", "player_id", "team_id", "minutes"])
    pm = pm[pm.minutes > 0].copy()
    pm["season"] = c.season_fix(pm.season)
    pm["player_id"] = pm.player_id.astype("int64")
    pm = pm.groupby(["season", "match_id", "player_id"], as_index=False).agg(team_id=("team_id", "first"), minutes=("minutes", "sum"))
    P = pm.merge(P, on=K, how="left").fillna({k: 0.0 for k in COUNTS})
    return P


def rates(A: pd.DataFrame) -> pd.DataFrame:
    m = A.minutes
    r = pd.DataFrame(index=A.index)
    r["set_pieces_taken_p90"] = 90 * A.deliveries / m
    r["corners_taken_p90"] = 90 * A.corners / m
    r["sp_xa_p90"] = 90 * A.sp_xa / m
    r["sp_xa_per_delivery"] = np.where(A.deliveries >= A.get("min_del", 20), A.sp_xa / A.deliveries.where(A.deliveries > 0), np.nan)
    r["sp_chances_p90"] = 90 * A.sp_chances / m
    r["dfk_shots_p90"] = 90 * A.dfk_shots / m
    r["dfk_xg_p90"] = 90 * A.dfk_xg / m
    r["sp_shots_p90"] = 90 * A.sp_shots / m
    r["sp_npxg_p90"] = 90 * A.sp_npxg / m
    r["sp_headers_won_opp_box_p90"] = 90 * A.sp_headers_won_opp_box / m
    r["sp_goals_p90"] = 90 * A.sp_goals / m
    r["sp_aerials_won_own_box_p90"] = 90 * A.sp_aerials_won_own_box / m
    r["sp_clearances_p90"] = 90 * A.sp_clearances / m
    r["sp_gk_claims_p90"] = 90 * A.sp_gk_claims / m
    return r


def main() -> int:
    D = c.defs()
    P = c.prereg()["SET_PIECES"]
    ev, gaps = load()
    log("events", len(ev), gaps)
    ph = phases(ev)
    s = shots()
    PM = player_match(ev, ph, s)
    m = c.matches()
    PM = PM.merge(m[["match_id", "date"]], on="match_id", how="left")
    U = pd.read_parquet(ROOT / "data" / "positions" / "units.parquet")
    names = pd.read_parquet(ROOT / "data" / "clean" / "player_tables" / "player_match.parquet", columns=["player_id", "player_name"]).astype({"player_id": "int64"}).groupby("player_id").player_name.last()
    # latest group per player (development seasons, most minutes)
    devU = U[U.season.isin(c.DEV)].sort_values("minutes").groupby(["player_id", "group"]).minutes.sum().reset_index()
    main_group = devU.sort_values("minutes").groupby("player_id").group.last()

    # ---- reliability (pooled development, odd/even)
    dev = PM[PM.season.isin(c.DEV)].copy()
    dev["half"] = c.odd_even(dev, "player_id")
    tot_min = dev.groupby("player_id").minutes.sum()
    elig = tot_min[tot_min >= 900].index
    H = dev.groupby(["player_id", "half"])[["minutes"] + COUNTS].sum()
    H["min_del"] = 10
    R = rates(H)
    rel = {}
    for meas in TAKER + TARGET + DEFEND:
        col = "sp_goals_p90" if meas == "sp_goals_p90_shrunk" else meas
        grp = {"sp_aerials_won_own_box_p90": ["CB", "GK", "DM/CM"], "sp_clearances_p90": ["CB", "GK", "DM/CM"], "sp_gk_claims_p90": ["GK"]}.get(meas)
        who = [p for p in elig if (main_group.get(p) in grp if grp else main_group.get(p) != "GK")]
        w = R[col].unstack()
        w = w.loc[w.index.isin(who)]
        rel[meas] = c.spearman_brown(w.get(0), w.get(1))
        rel[meas]["used"] = bool(rel[meas]["reliability"] >= 0.4)
        rel[meas]["status"] = "used" if rel[meas]["used"] else "noisy"
    log("reliability", {k: round(v["reliability"], 2) for k, v in rel.items()})

    # ---- player units: pooled development + each season
    rows = []
    for scope, d in [("development", dev)] + [(sn, PM[PM.season == sn]) for sn in c.DEV + [c.CUR]]:
        A = d.groupby("player_id")[["minutes"] + COUNTS].sum()
        A["min_del"] = 20
        Rr = rates(A)
        Rr["scope"] = scope
        Rr = Rr.join(A[["minutes"] + COUNTS])
        # set-piece goals shrunk toward the group mean (match bootstrap se)
        se2 = c.boot_se2(d.groupby(["player_id", "match_id"], as_index=False)[["sp_goals", "minutes"]].sum(), "player_id", "sp_goals", "minutes")
        Rr["se2"] = se2
        Rr["group"] = Rr.index.map(main_group)
        Rr["sp_goals_p90_shrunk"] = np.nan
        Rr["sp_goals_p90_lo"] = np.nan
        Rr["sp_goals_p90_hi"] = np.nan
        for g, gg in Rr[Rr.minutes >= 450].groupby("group"):
            eb = c.eb_normal(gg.sp_goals_p90.values, gg.se2.values)
            Rr.loc[gg.index, "sp_goals_p90_shrunk"] = eb["shrunk"]
            Rr.loc[gg.index, "sp_goals_p90_lo"] = eb["lo"]
            Rr.loc[gg.index, "sp_goals_p90_hi"] = eb["hi"]
        rows.append(Rr.reset_index())
    PL = pd.concat(rows, ignore_index=True)
    PL["player_name"] = PL.player_id.map(names)
    last_team = PM.sort_values("date").groupby("player_id").team_id.last()
    PL["team_id"] = PL.player_id.map(last_team)
    PL["version"] = "v6-setpieces"
    PL.to_parquet(c.OUT / "setpiece_players.parquet", index=False)

    # ---- teams
    ev_d = ev[ev.sp_kind != ""]
    deliv = ev_d.groupby(["season", "match_id", "team_id"]).sp_kind.value_counts().unstack(fill_value=0).reset_index()
    for k in ("corner", "free_kick", "throw_in_box"):
        if k not in deliv:
            deliv[k] = 0
    sh = s.assign(sp_xg=np.where(s.sp, s.xg, 0.0), sp_goal=np.where(s.sp, s.goal, 0), corner_xg=np.where(s.situation == "corner", s.xg, 0.0),
                  fk_xg=np.where(s.situation.isin(["other set piece", "direct free kick"]), s.xg, 0.0), dfk=(s.situation == "direct free kick").astype(int))
    tmf = sh.groupby(["season", "match_id", "team_id"], as_index=False).agg(npxg=("xg", "sum"), npg=("goal", "sum"), sp_xg=("sp_xg", "sum"),
                                                                             sp_goals=("sp_goal", "sum"), corner_xg=("corner_xg", "sum"),
                                                                             fk_xg=("fk_xg", "sum"), dfk=("dfk", "sum"))
    base = pd.concat([m.rename(columns={"home_team_id": "team_id", "away_team_id": "opp_id"})[["season", "match_id", "date", "team_id", "opp_id"]],
                      m.rename(columns={"away_team_id": "team_id", "home_team_id": "opp_id"})[["season", "match_id", "date", "team_id", "opp_id"]]])
    TM = base.merge(tmf, on=["season", "match_id", "team_id"], how="left").merge(deliv, on=["season", "match_id", "team_id"], how="left").fillna(0)
    opp = TM[["match_id", "team_id", "npxg", "npg", "sp_xg", "sp_goals", "corner", "free_kick"]].rename(
        columns={"team_id": "opp_id", "npxg": "npxg_against", "npg": "npg_against", "sp_xg": "sp_xg_against", "sp_goals": "sp_goals_against",
                 "corner": "corners_against", "free_kick": "free_kicks_against"})
    TM = TM.merge(opp, on=["match_id", "opp_id"], how="left")
    TM.to_parquet(c.OUT / "setpiece_team_matches.parquet", index=False)
    ft = c.final_tables()
    T = TM.groupby(["season", "team_id"]).agg(matches=("match_id", "nunique"), **{k: (k, "sum") for k in
                                              ["npxg", "npg", "sp_xg", "sp_goals", "corner_xg", "fk_xg", "dfk", "corner", "free_kick", "throw_in_box",
                                               "npxg_against", "npg_against", "sp_xg_against", "sp_goals_against", "corners_against", "free_kicks_against"]}).reset_index()
    T["sp_xg_p90"] = T.sp_xg / T.matches
    T["sp_goals_p90"] = T.sp_goals / T.matches
    T["sp_xg_against_p90"] = T.sp_xg_against / T.matches
    T["sp_goals_against_p90"] = T.sp_goals_against / T.matches
    T["xg_per_corner"] = T.corner_xg / T.corner.where(T.corner > 0)
    T["xg_per_free_kick"] = T.fk_xg / (T.free_kick + T.dfk).where((T.free_kick + T.dfk) > 0)
    T["share_goals_sp"] = T.sp_goals / T.npg.where(T.npg > 0)
    T["share_xg_sp"] = T.sp_xg / T.npxg.where(T.npxg > 0)
    T["sp_xg_against_vs_league"] = T.sp_xg_against_p90 - T.groupby("season").sp_xg_against_p90.transform("mean")
    for col, asc in (("sp_xg_p90", False), ("sp_goals_p90", False), ("sp_xg_against_p90", True), ("share_xg_sp", False)):
        T[f"rank_{col}"] = T.groupby("season")[col].rank(ascending=asc, method="min").astype(int)
    T = T.merge(ft[["season", "team_id", "team", "rank", "top_half"]], on=["season", "team_id"], how="left")
    T["version"] = "v6-setpieces"
    T.to_parquet(c.OUT / "setpiece_teams.parquet", index=False)
    s[s.sp][["season", "match_id", "team_id", "player_id", "situation", "x", "y", "xg", "goal", "body_part"]].assign(version="v6-setpieces").to_parquet(
        c.OUT / "setpiece_shots.parquet", index=False)

    # ---- hypothesis: bottom half vs top half (development seasons pooled; match bootstrap within season)
    TMd = TM[TM.season.isin(c.DEV)].merge(ft[["season", "team_id", "top_half"]], on=["season", "team_id"], how="left")

    def stat(d):
        out = {}
        for k, num, den in (("goals", "sp_goals", "npg"), ("xg", "sp_xg", "npxg")):
            b, t = d[~d.top_half], d[d.top_half]
            out[k] = b[num].sum() / b[den].sum() - t[num].sum() / t[den].sum()
            out[k + "_bottom"] = b[num].sum() / b[den].sum()
            out[k + "_top"] = t[num].sum() / t[den].sum()
        return out
    point = stat(TMd)
    rng = np.random.default_rng(6)
    by_season = {sn: g for sn, g in TMd.groupby("season")}
    mids = {sn: g.match_id.unique() for sn, g in by_season.items()}
    boots = {"goals": [], "xg": []}
    idx_by = {sn: g.groupby("match_id").indices for sn, g in by_season.items()}
    arr = {sn: g.reset_index(drop=True) for sn, g in by_season.items()}
    for sn in arr:
        idx_by[sn] = arr[sn].groupby("match_id").indices
    for _ in range(2000):
        parts = []
        for sn, g in arr.items():
            pick = rng.choice(mids[sn], size=len(mids[sn]), replace=True)
            parts.append(g.iloc[np.concatenate([idx_by[sn][p] for p in pick])])
        st = stat(pd.concat(parts, ignore_index=True))
        boots["goals"].append(st["goals"])
        boots["xg"].append(st["xg"])
    hyp = {"statement": P["team_hypothesis"]}
    for k in ("goals", "xg"):
        lo, hi = np.percentile(boots[k], [5, 95])
        hyp[k] = {"bottom_half_share": point[k + "_bottom"], "top_half_share": point[k + "_top"], "difference": point[k], "lo90": float(lo), "hi90": float(hi),
                  "verdict": "supported (interval above 0)" if lo > 0 else "descriptive (interval includes 0)" if hi >= 0 else "reversed (interval below 0)"}
    log("hypothesis", hyp)
    summary = {"provenance": c.provenance("src/v6_setpieces.py", data="events and xg-v1.2 shots; development seasons pooled for reliability and the test"),
               "definitions": D["set_pieces"], "gaps": gaps, "reliability": rel, "hypothesis": hyp,
               "n_set_piece_shots_dev": int(s[s.sp & s.season.isin(c.DEV)].shape[0]),
               "n_deliveries_dev": int((ev.sp_kind != "").where(ev.season.isin(c.DEV), False).sum())}
    c.dump("setpiece_summary.json", summary)
    log("done", len(PL), len(T))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
