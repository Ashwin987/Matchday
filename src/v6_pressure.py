"""v6 Part 2: win probability, leverage, clutch value, pressure (multilevel) and pressure situations.

    python src/v6_pressure.py wp          win-probability model: 5-fold match-grouped CV, keep rule, final fit, minute grid
    python src/v6_pressure.py players     per-minute player grid, event values, clutch value, situations
    python src/v6_pressure.py pressure    pressure multilevel tests per measure
    python src/v6_pressure.py all

Rules: config/v6_prereg.json WIN_PROBABILITY, LEVERAGE, CLUTCH_VALUE, PRESSURE, SITUATIONS; config/v6_definitions.json
pressure_situations. Tests use 2024-25 + 2025-26 pooled; 2026-27 rounds 1-10 are descriptive only.
Outputs (data/v6/): wp_cv.json, wp_model.json, team_minute_leverage.parquet, player_minutes.parquet (grid),
player_events.parquet, clutch.parquet, situations.parquet, pressure_tests.json, pressure_slopes.parquet.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v6_common as c  # noqa: E402

ROOT = c.ROOT
OUT = c.OUT
MEASURES = ["npxg", "xa", "box_touches", "shots", "sca", "prog_actions"]
GROUPS = ["W", "AM", "ST", "DM/CM"]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ================================================================================================ win probability
def half_ends() -> pd.DataFrame:
    import build_player_tables as bpt
    ev = pd.read_parquet(ROOT / "data" / "clean" / "events_all.parquet", columns=["match_id", "type", "period", "minute", "second"],
                         filters=[("type", "==", "End")])
    return bpt.half_ends(ev)


def minute_grid() -> pd.DataFrame:
    """One row per match per elapsed minute k (state at elapsed 60k s), home point of view."""
    tl = pd.read_parquet(ROOT / "data" / "game_state" / "timeline.parquet")
    he = half_ends()
    m = c.matches()
    elo = c.elo_prematch(m)
    rows = []
    for mid, seg in tl.groupby("match_id"):
        seg = seg.sort_values("start_s")
        L = float(he.match_length.get(mid, seg.end_s.max() / 60))
        h1 = float(he.h1_end.get(mid, 45.0))
        K = int(np.ceil(L - 1e-9))
        ts = 60.0 * np.arange(K)
        idx = np.clip(np.searchsorted(seg.start_s.values, ts, side="right") - 1, 0, len(seg) - 1)
        el = ts / 60
        mm = np.where(el < h1, el, 45 + (el - h1))
        frac = np.minimum(1.0, L - np.arange(K))
        rows.append(pd.DataFrame({"match_id": int(mid), "k": np.arange(K), "frac": frac, "match_minute": mm,
                                  "hg": seg.home_goals.values[idx], "ag": seg.away_goals.values[idx],
                                  "hp": seg.home_players.values[idx], "ap": seg.away_players.values[idx]}))
    g = pd.concat(rows, ignore_index=True)
    g = g.merge(m[["match_id", "season", "date", "home_team_id", "away_team_id", "home_score", "away_score"]], on="match_id")
    g = g.merge(elo[["match_id", "elo_home", "elo_away"]], on="match_id")
    g["y"] = np.where(g.home_score > g.away_score, 0, np.where(g.home_score == g.away_score, 1, 2))   # 0 H, 1 D, 2 A
    return g


def feats(sd, t, ma, s, full: bool) -> np.ndarray:
    sd = np.clip(np.asarray(sd, float), -3, 3)
    t = np.minimum(np.asarray(t, float), 1.1)
    cols = [sd, sd * t, sd * t ** 2, t, t ** 2]
    if full:
        ma = np.clip(np.asarray(ma, float), -2, 2)
        s = np.asarray(s, float)
        cols += [ma, ma * t, s, s * (1 - np.minimum(t, 1.0))]
    return np.column_stack(cols)


def grid_X(g: pd.DataFrame, full: bool, sd_shift: int = 0) -> np.ndarray:
    return feats(g.hg - g.ag + sd_shift, g.match_minute / 90, g.hp - g.ap, (g.elo_home - g.elo_away) / 100, full)


def model() -> LogisticRegression:
    return LogisticRegression(C=1e4, max_iter=5000)


def ece(P: np.ndarray, y: np.ndarray, w: np.ndarray) -> float:
    out = []
    for k in range(3):
        p = P[:, k]
        o = (y == k).astype(float)
        b = np.minimum((p * 10).astype(int), 9)
        e = 0.0
        for j in range(10):
            mk = b == j
            if mk.any():
                e += w[mk].sum() * abs(np.average(p[mk], weights=w[mk]) - np.average(o[mk], weights=w[mk]))
        out.append(e / w.sum())
    return float(np.mean(out))


def logloss(P, y, w) -> float:
    return float(-np.average(np.log(np.clip(P[np.arange(len(y)), y], 1e-15, 1)), weights=w))


def stage_wp() -> dict:
    P = c.prereg()["WIN_PROBABILITY"]
    g = minute_grid()
    dev = g[g.season.isin(c.DEV)].reset_index(drop=True)
    mids = np.sort(dev.match_id.unique())
    fold_of = {m: i % 5 for i, m in enumerate(mids)}
    dev["fold"] = dev.match_id.map(fold_of)
    oof = {True: np.zeros((len(dev), 3)), False: np.zeros((len(dev), 3))}
    folds = []
    for f in range(5):
        tr, te = dev.fold != f, dev.fold == f
        row = {"fold": f + 1, "n_matches": int(dev[te].match_id.nunique()), "n_rows": int(te.sum())}
        for full in (True, False):
            mdl = model().fit(grid_X(dev[tr], full), dev.y[tr], sample_weight=dev.frac[tr])
            p = mdl.predict_proba(grid_X(dev[te], full))
            oof[full][te.values] = p
            key = "full" if full else "baseline"
            row[f"logloss_{key}"] = logloss(p, dev.y[te].values, dev.frac[te].values)
            row[f"calibration_{key}"] = ece(p, dev.y[te].values, dev.frac[te].values)
        row["full_better"] = row["logloss_full"] < row["logloss_baseline"]
        folds.append(row)
        log("fold", row)
    w = dev.frac.values
    cal_full, cal_base = ece(oof[True], dev.y.values, w), ece(oof[False], dev.y.values, w)
    all5 = all(r["full_better"] for r in folds)
    keep = bool(all5 and cal_full <= cal_base + 0.002)
    res = {"provenance": c.provenance("src/v6_pressure.py wp", data="development matches 2024-25 + 2025-26, one row per played minute"),
           "rule": P["keep_rule"], "folds": folds, "logloss_full_pooled": logloss(oof[True], dev.y.values, w),
           "logloss_baseline_pooled": logloss(oof[False], dev.y.values, w), "calibration_full_pooled": cal_full,
           "calibration_baseline_pooled": cal_base, "full_better_all_folds": bool(all5), "kept": "full" if keep else "baseline",
           "verdict": ("full model kept: better log loss in all 5 folds and calibration within baseline + 0.002" if keep else
                       "baseline (score and minute) used for leverage: the full model did not meet the keep rule"),
           "n_rows": int(len(dev)), "n_matches": int(len(mids))}
    # calibration table (pooled out-of-fold, kept model) for the /models card
    Pk = oof[keep]
    cal = []
    for k, nm in enumerate(["home win", "draw", "away win"]):
        b = np.minimum((Pk[:, k] * 10).astype(int), 9)
        for j in range(10):
            mk = b == j
            if mk.sum() >= 50:
                cal.append({"outcome": nm, "bin": j, "pred": float(np.average(Pk[mk, k], weights=w[mk])),
                            "obs": float(np.average(dev.y.values[mk] == k, weights=w[mk])), "rows": int(mk.sum())})
    res["calibration_table"] = cal
    c.dump("wp_cv.json", res)
    # final fit on all development rows, then the leverage grid for every match (2026-27 descriptive)
    mdl = model().fit(grid_X(dev, keep), dev.y, sample_weight=dev.frac)
    names = ["sd", "sd_t", "sd_t2", "t", "t2"] + (["ma", "ma_t", "s", "s_1mt"] if keep else [])
    c.dump("wp_model.json", {"provenance": res["provenance"], "kept": res["kept"], "classes": ["home win", "draw", "away win"],
                             "features": names, "coef": mdl.coef_.tolist(), "intercept": mdl.intercept_.tolist()})
    p0 = mdl.predict_proba(grid_X(g, keep))
    ph = mdl.predict_proba(grid_X(g, keep, +1))     # home scores
    pa = mdl.predict_proba(grid_X(g, keep, -1))     # away scores
    E_h0, E_h1 = 3 * p0[:, 0] + p0[:, 1], 3 * ph[:, 0] + ph[:, 1]
    E_a0, E_a1 = 3 * p0[:, 2] + p0[:, 1], 3 * pa[:, 2] + pa[:, 1]
    base = g[["season", "match_id", "k", "frac", "match_minute", "home_team_id", "away_team_id", "hg", "ag", "hp", "ap", "elo_home", "elo_away"]]
    H = base.assign(team_id=g.home_team_id, opp_id=g.away_team_id, home=True, gd=g.hg - g.ag, p_win=p0[:, 0], p_draw=p0[:, 1], L=E_h1 - E_h0,
                    elo_opp=g.elo_away)
    A = base.assign(team_id=g.away_team_id, opp_id=g.home_team_id, home=False, gd=g.ag - g.hg, p_win=p0[:, 2], p_draw=p0[:, 1], L=E_a1 - E_a0,
                    elo_opp=g.elo_home)
    T = pd.concat([H, A], ignore_index=True)[["season", "match_id", "team_id", "opp_id", "home", "k", "frac", "match_minute", "gd", "p_win", "p_draw",
                                              "L", "elo_opp"]]
    Lbar = float(np.average(T.L[T.season.isin(c.DEV)], weights=T.frac[T.season.isin(c.DEV)]))
    T["w"] = T.L / Lbar
    T["version"] = "v6-wp"
    T.to_parquet(OUT / "team_minute_leverage.parquet", index=False)
    res["mean_leverage_dev"] = Lbar
    c.dump("wp_cv.json", res)
    log("wp kept", res["kept"], "mean L", Lbar)
    return res


def wp_example(sd: int, minute: float, home: bool = True, ma: int = 0, elo_diff: float = 0.0) -> dict:
    """Leverage for one hand-checkable state from the saved model (used by tests and the /models card)."""
    M = c.load("wp_model.json")
    full = M["kept"] == "full"
    coef, icpt = np.array(M["coef"]), np.array(M["intercept"])

    def probs(s):
        x = feats([s], [minute / 90], [ma], [elo_diff / 100], full)
        z = x @ coef.T + icpt
        e = np.exp(z - z.max())
        return (e / e.sum())[0]
    if home:
        p0, p1 = probs(sd), probs(sd + 1)
        E0, E1 = 3 * p0[0] + p0[1], 3 * p1[0] + p1[1]
    else:
        p0, p1 = probs(-sd), probs(-sd - 1)
        E0, E1 = 3 * p0[2] + p0[1], 3 * p1[2] + p1[1]
    return {"p_now": p0.tolist(), "p_after": p1.tolist(), "E_now": float(E0), "E_after": float(E1), "leverage": float(E1 - E0)}


# ================================================================================================ player grid and events
def player_intervals() -> pd.DataFrame:
    pm = pd.read_parquet(ROOT / "data" / "clean" / "player_tables" / "player_match.parquet",
                         columns=["season", "match_id", "date", "player_id", "player_name", "team_id", "team", "minute_on", "minute_off", "minutes",
                                  "position", "started"])
    pm = pm[pm.minutes > 0].copy()
    pm["season"] = c.season_fix(pm.season)
    pm["player_id"] = pm.player_id.astype("int64")
    he = half_ends()
    h1 = pm.match_id.map(he.h1_end).astype(float)
    to_el = lambda m: np.where(m <= 45, m, h1 + (m - 45))  # noqa: E731  (as game_state_players.player_minutes)
    pm["on_m"] = to_el(pm.minute_on.astype(float))
    length = pm.match_id.map(he.match_length).astype(float)
    off = pm.minute_off.astype(float)
    pm["off_m"] = np.where(off.isna(), length, np.minimum(to_el(off.fillna(0)), length))
    return pm


def player_grid(pm: pd.DataFrame, T: pd.DataFrame) -> pd.DataFrame:
    """Per player per elapsed minute k: overlap fraction with his on-pitch interval, joined to his team's state and leverage."""
    rows = []
    for r in pm[["season", "match_id", "player_id", "team_id", "on_m", "off_m"]].itertuples(index=False):
        k0, k1 = int(np.floor(r.on_m)), int(np.ceil(r.off_m))
        ks = np.arange(k0, max(k1, k0 + 1))
        ov = np.minimum(ks + 1, r.off_m) - np.maximum(ks, r.on_m)
        ok = ov > 1e-9
        if ok.any():
            rows.append(pd.DataFrame({"match_id": r.match_id, "player_id": r.player_id, "team_id": r.team_id, "k": ks[ok], "mins": ov[ok]}))
    G = pd.concat(rows, ignore_index=True)
    G = G.merge(T[["match_id", "team_id", "k", "season", "opp_id", "home", "match_minute", "gd", "L", "w", "elo_opp"]], on=["match_id", "team_id", "k"], how="inner")
    return G


def event_values() -> pd.DataFrame:
    """Per player x match x elapsed minute k: npxg, xa, shots, box_touches, sca, prog_actions (positions v2.1 definitions)."""
    import positions as ps
    es = pd.read_parquet(ROOT / "data" / "game_state" / "events_state.parquet", columns=["event_uid", "match_id", "elapsed_s"])
    es["k"] = (es.elapsed_s // 60).astype(int)
    kmap = es.set_index("event_uid").k
    parts = []
    xs = pd.read_parquet(ROOT / "data" / "model" / "xg_shots.parquet", columns=["event_uid", "match_id", "player_id", "assist_player_id", "is_penalty"])
    xg = pd.read_parquet(ROOT / "data" / "model" / "xg_v1.2" / "xg_shot_predictions.parquet", columns=["event_uid", "xg"])
    s = xs.merge(xg, on="event_uid")
    s = s[~s.is_penalty.astype(bool)].copy()
    s["k"] = s.event_uid.map(kmap)
    parts.append(pd.DataFrame({"match_id": s.match_id, "player_id": s.player_id, "k": s.k, "npxg": s.xg, "shots": 1.0}))
    a = s[s.assist_player_id.notna()]
    parts.append(pd.DataFrame({"match_id": a.match_id, "player_id": a.assist_player_id, "k": a.k, "xa": a.xg}))
    ev = pd.read_parquet(ROOT / "data" / "clean" / "events_all.parquet", columns=["event_uid", "match_id", "player_id", "is_touch", "x_m", "y_m"])
    bt = ev[ev.is_touch.fillna(False).astype(bool) & ps.in_box(ev.x_m, ev.y_m)]
    parts.append(pd.DataFrame({"match_id": bt.match_id, "player_id": bt.player_id, "k": bt.event_uid.map(kmap), "box_touches": 1.0}))
    del ev
    av = pd.read_parquet(ROOT / "data" / "model" / "pv_v1_1" / "action_values.parquet",
                         columns=["match_id", "action_seq", "period", "team_id", "player_id", "type", "result", "x", "y", "end_x", "end_y", "event_uid"])
    av = av.sort_values(["match_id", "action_seq"]).reset_index(drop=True)
    av["k"] = av.event_uid.str.replace(r"^carry_", "", regex=True).map(kmap)
    ok = av.result == "success"
    prog = ps.progressive(av.x.values, av.y.values, av.end_x.values, av.end_y.values)
    pr = av[(((av.type == "pass") & ok) | (av.type == "carry")) & prog]
    parts.append(pd.DataFrame({"match_id": pr.match_id, "player_id": pr.player_id, "k": pr.k, "prog_actions": 1.0}))
    pen = set(xs[xs.is_penalty.astype(bool)].event_uid)
    shot_idx = np.where((av.type == "shot").values & ~av.event_uid.isin(pen).values)[0]
    sca = []
    mid, tid, per, pid, kk = av.match_id.values, av.team_id.values, av.period.values, av.player_id.values, av.k.values
    for i in shot_idx:
        for back in (1, 2):
            j = i - back
            if j < 0 or mid[j] != mid[i] or tid[j] != tid[i] or per[j] != per[i]:
                break
            sca.append((mid[j], pid[j], kk[j]))
    sc = pd.DataFrame(sca, columns=["match_id", "player_id", "k"]).assign(sca=1.0)
    parts.append(sc)
    E = pd.concat(parts, ignore_index=True)
    E = E.dropna(subset=["player_id", "k"])
    E["player_id"] = E.player_id.astype("int64")
    E["k"] = E.k.astype(int)
    E = E.fillna(0.0).groupby(["match_id", "player_id", "k"], as_index=False)[MEASURES].sum()
    return E


def units() -> pd.DataFrame:
    return pd.read_parquet(ROOT / "data" / "positions" / "units.parquet")


def stage_players() -> None:
    D = c.defs()
    P = c.prereg()
    T = pd.read_parquet(OUT / "team_minute_leverage.parquet")
    pm = player_intervals()
    log("grid")
    G = player_grid(pm, T)
    log("grid rows", len(G))
    E = event_values()
    log("events", len(E))
    G = G.merge(E, on=["match_id", "player_id", "k"], how="left")
    for m in MEASURES:
        G[m] = G[m].fillna(0.0)
    # events in minutes where the grid says he was off (clock rounding): kept only where he was on the grid (inner)
    ft = c.final_tables()
    tops = set(zip(ft.season[ft.top_six], ft.team_id[ft.top_six]))
    bots = set(zip(ft.season[ft.bottom_six], ft.team_id[ft.bottom_six]))
    G["late"] = (G.match_minute >= 70) & (G.gd <= 0)
    G["vs_top6"] = [(s, o) in tops for s, o in zip(G.season, G.opp_id)]
    G["six_pointer"] = [((s, t) in bots) and ((s, o) in bots) for s, t, o in zip(G.season, G.team_id, G.opp_id)]
    G["at_bottom6"] = [(s, t) in bots for s, t in zip(G.season, G.team_id)]
    G.to_parquet(OUT / "player_minutes.parquet", index=False)
    log("saved grid")
    m = c.matches()[["match_id", "date"]]
    G = G.merge(m, on="match_id", how="left")
    dev = G[G.season.isin(c.DEV)]
    U = units()
    names = pm.groupby("player_id").player_name.last()

    # ---- clutch (outfield, 900+ pooled development minutes)
    gk = set(U[U.group == "GK"].player_id)
    dev_pm = dev.assign(v=dev.npxg + dev.xa, wv=lambda d: d.w * (d.npxg + d.xa), wm=lambda d: d.w * d.mins)
    per = dev_pm.groupby(["player_id", "match_id"], as_index=False)[["v", "wv", "wm", "mins"]].sum()
    tot = per.groupby("player_id")[["v", "wv", "wm", "mins"]].sum()
    tot = tot[(tot.mins >= 900) & ~tot.index.isin(gk)]
    tot["weighted_p90"] = 90 * tot.wv / tot.wm
    tot["unweighted_p90"] = 90 * tot.v / tot.mins
    tot["raw"] = tot.weighted_p90 - tot.unweighted_p90
    per = per[per.player_id.isin(tot.index)]
    rng = np.random.default_rng(6)
    se2 = {}
    for pid, gpm in per.groupby("player_id"):
        n = len(gpm)
        idx = rng.integers(0, n, size=(1000, n))
        V, WV, WM, MN = (gpm[k].to_numpy()[idx].sum(1) for k in ("v", "wv", "wm", "mins"))
        se2[pid] = float(np.var(90 * WV / WM - 90 * V / MN, ddof=1))
    tot["se2"] = pd.Series(se2)
    eb = c.eb_normal(tot.raw.values, tot.se2.values)
    tot["clutch"], tot["clutch_lo"], tot["clutch_hi"] = eb["shrunk"], eb["lo"], eb["hi"]
    # split-half (descriptive)
    per = per.merge(m, on="match_id")
    per["half"] = c.odd_even(per, "player_id")
    hh = per.groupby(["player_id", "half"])[["v", "wv", "wm", "mins"]].sum()
    hh["raw"] = 90 * hh.wv / hh.wm - 90 * hh.v / hh.mins
    hh = hh.raw.unstack()
    rel = c.spearman_brown(hh[0], hh[1])
    cl_ = tot.reset_index()[["player_id", "mins", "weighted_p90", "unweighted_p90", "raw", "se2", "clutch", "clutch_lo", "clutch_hi"]]
    cl_["player_name"] = cl_.player_id.map(names)
    cl_["version"] = "v6-clutch"
    cl_.to_parquet(OUT / "clutch.parquet", index=False)
    c.dump("clutch_summary.json", {"provenance": c.provenance("src/v6_pressure.py players", data="development seasons pooled; outfield 900+ minutes"),
                                   "rule": P["CLUTCH_VALUE"], "mu": eb["mu"], "tau2": eb["tau2"], "n_players": int(len(cl_)),
                                   "reliability_raw": rel, "no_spread": bool(eb["tau2"] <= 0),
                                   "statement": ("No player's clutch value differs from the average beyond noise." if eb["tau2"] <= 0 else
                                                 "Clutch values are shrunk toward the average; most ranges include 0.")})
    log("clutch", len(cl_), "tau2", eb["tau2"], "rel", rel)

    # ---- situations (descriptive): players with W/AM/ST/DM-CM units and 900+ pooled minutes (development) ; 2026-27 shown separately
    att = U[U.group.isin(GROUPS)]
    rows = []
    for scope, data in (("development", dev), (c.CUR, G[G.season == c.CUR])):
        if scope == "development":
            mins = att[att.season.isin(c.DEV)].groupby("player_id").minutes.sum()
        else:
            mins = att[att.season == c.CUR].groupby("player_id").minutes.sum()
        who = set(mins[mins >= (900 if scope == "development" else 0)].index)
        d = data[data.player_id.isin(who)]
        for sit in ("late", "six_pointer", "vs_top6"):
            dd = d if sit != "six_pointer" else d[d.at_bottom6]
            agg = dd.assign(sit=dd[sit]).groupby(["player_id", "match_id", "sit"])[["mins"] + MEASURES].sum().reset_index()
            for meas in MEASURES:
                a_in = agg[agg.sit].groupby("player_id")[["mins", meas]].sum()
                a_out = agg[~agg.sit].groupby("player_id")[["mins", meas]].sum()
                j = a_in.join(a_out, lsuffix="_in", rsuffix="_out", how="inner")
                j["p90_in"] = 90 * j[f"{meas}_in"] / j.mins_in
                j["p90_out"] = 90 * j[f"{meas}_out"] / j.mins_out
                j["raw"] = j.p90_in - j.p90_out
                # match bootstrap se of the difference
                se = {}
                r2 = np.random.default_rng(6)
                piv = agg.pivot_table(index=["player_id", "match_id"], columns="sit", values=["mins", meas], aggfunc="sum", fill_value=0)
                for pid, gpp in piv.groupby(level=0):
                    if pid not in j.index:
                        continue
                    mi = gpp[("mins", True)].to_numpy() if ("mins", True) in gpp else np.zeros(len(gpp))
                    vi = gpp[(meas, True)].to_numpy() if (meas, True) in gpp else np.zeros(len(gpp))
                    mo, vo = gpp[("mins", False)].to_numpy(), gpp[(meas, False)].to_numpy()
                    n = len(gpp)
                    idx = r2.integers(0, n, size=(500, n))
                    MI, VI, MO, VO = mi[idx].sum(1), vi[idx].sum(1), mo[idx].sum(1), vo[idx].sum(1)
                    okb = (MI > 0) & (MO > 0)
                    diff = 90 * VI[okb] / MI[okb] - 90 * VO[okb] / MO[okb]
                    se[pid] = float(np.var(diff, ddof=1)) if okb.sum() > 10 else np.nan
                j["se2"] = pd.Series(se)
                show = j.mins_in >= D["pressure_situations"]["min_minutes_to_show"]
                eb = c.eb_normal(np.where(show, j.raw, np.nan), np.where(show, j.se2, np.nan))
                j["diff"], j["diff_lo"], j["diff_hi"] = eb["shrunk"], eb["lo"], eb["hi"]
                j["shown"] = show
                j = j.reset_index()
                j["scope"], j["situation"], j["measure"] = scope, sit, meas
                rows.append(j[["scope", "situation", "measure", "player_id", "mins_in", "mins_out", "p90_in", "p90_out", "raw", "diff", "diff_lo", "diff_hi", "shown"]])
            log("situation", scope, sit)
    S = pd.concat(rows, ignore_index=True)
    S["version"] = "v6-situations"
    S.to_parquet(OUT / "situations.parquet", index=False)
    log("situations", len(S))


# ================================================================================================ pressure tests
def cells(G: pd.DataFrame) -> pd.DataFrame:
    """Player x match x game-state segment (score, players, 15-minute bucket, split at minute 70), on the minute grid."""
    G = G.copy()
    mm = G.match_minute
    G["bucket"] = np.select([mm < 15, mm < 30, mm < 45, mm < 60, mm < 75], [0, 1, 2, 3, 4], 5)
    G["after70"] = mm >= 70
    G["wL"] = G.L * G.mins
    keys = ["season", "match_id", "player_id", "team_id", "opp_id", "home", "gd", "bucket", "after70"]
    C = G.groupby(keys, as_index=False).agg(mins=("mins", "sum"), wL=("wL", "sum"), elo_opp=("elo_opp", "first"),
                                            **{m: (m, "sum") for m in MEASURES})
    C["lev"] = C.wL / C.mins
    return C


def design(C: pd.DataFrame, mu_p, sd_p, mu_o, sd_o):
    pz = (C.lev - mu_p) / sd_p
    oz = (C.elo_opp - mu_o) / sd_o
    B = np.column_stack([(C.bucket == b).astype(float) for b in range(1, 6)])
    X = np.column_stack([np.ones(len(C)), pz, B, oz, C.home.astype(float)])
    Z = np.column_stack([np.ones(len(C)), pz])
    return X, Z, pz.values


def fit_measure(C: pd.DataFrame, meas: str, mu_p, sd_p, mu_o, sd_o) -> dict:
    X, Z, pz = design(C, mu_p, sd_p, mu_o, sd_o)
    y = 90 * C[meas].values / C.mins.values
    w = C.mins.values / 90
    g = C.player_id.values
    full = c.lmm(y, X, Z, g, weights=w)
    ri = c.lmm(y, X, Z[:, :1], g, weights=w)
    lr = 2 * (full.llf - ri.llf)
    cov = np.asarray(full.cov_re)
    se = float(full.bse_fe[1])
    return {"full": full, "ri": ri, "lr": float(max(lr, 0)), "p": c.p_boundary(lr, 2), "slope_var": float(cov[1, 1]),
            "intercept_var": float(cov[0, 0]), "re_correlation": float(cov[0, 1] / np.sqrt(cov[0, 0] * cov[1, 1])) if cov[0, 0] > 0 and cov[1, 1] > 0 else None,
            "fixed": float(full.fe_params[1]), "fixed_se": se,
            "fixed_lo90": float(full.fe_params[1] - 1.645 * se), "fixed_hi90": float(full.fe_params[1] + 1.645 * se),
            "scale": float(full.scale)}


def stage_pressure() -> None:
    P = c.prereg()["PRESSURE"]
    G = pd.read_parquet(OUT / "player_minutes.parquet")
    G = G[G.season.isin(c.DEV)]
    U = units()
    att = U[U.group.isin(GROUPS) & U.season.isin(c.DEV)].groupby("player_id").minutes.sum()
    who = set(att[att >= 900].index)
    G = G[G.player_id.isin(who)]
    C = cells(G)
    m = c.matches()[["match_id", "date"]]
    C = C.merge(m, on="match_id", how="left")
    C["half"] = c.odd_even(C, "player_id")
    mu_p = float(np.average(C.lev, weights=C.mins))
    sd_p = float(np.sqrt(np.average((C.lev - mu_p) ** 2, weights=C.mins)))
    mu_o, sd_o = float(C.elo_opp.mean()), float(C.elo_opp.std())
    log("cells", len(C), "players", C.player_id.nunique())
    tests = {}
    slopes = []
    for meas in MEASURES:
        r = fit_measure(C, meas, mu_p, sd_p, mu_o, sd_o)
        hs = []
        for h in (0, 1):
            rh = fit_measure(C[C.half == h], meas, mu_p, sd_p, mu_o, sd_o)
            hs.append(c.lmm_blups(rh["full"], 2).set_index("group").u1)
        j = pd.concat(hs, axis=1, keys=["a", "b"]).dropna()
        rel = c.spearman_brown(j.a, j.b)
        passed = bool(r["p"] < 0.05 and rel["reliability"] >= 0.4)
        bl = c.lmm_blups(r["full"], 2).rename(columns={"group": "player_id", "u1": "slope", "u1_sd": "slope_sd"})
        bl["slope_lo"] = bl.slope - 1.645 * bl.slope_sd
        bl["slope_hi"] = bl.slope + 1.645 * bl.slope_sd
        bl["measure"] = meas
        bl["performs_under_pressure"] = passed & (bl.slope_lo > 0)
        slopes.append(bl[["player_id", "measure", "slope", "slope_lo", "slope_hi", "performs_under_pressure"]])
        tests[meas] = {"league_effect_per_sd_pressure": r["fixed"], "league_effect_lo90": r["fixed_lo90"], "league_effect_hi90": r["fixed_hi90"],
                       "slope_var": r["slope_var"], "slope_sd": float(np.sqrt(max(r["slope_var"], 0))), "intercept_var": r["intercept_var"],
                       "intercept_slope_correlation": r["re_correlation"], "n_performers": int(bl.performs_under_pressure.sum()),
                       "lr": r["lr"], "p": r["p"], "slope_reliability": rel, "variance_supported": bool(r["p"] < 0.05),
                       "reliable": bool(rel["reliability"] >= 0.4), "passes": passed,
                       "verdict": "differs under pressure (supported and reliable)" if passed else
                       "no reliable evidence that players differ under pressure on this measure"}
        log(meas, tests[meas])
    any_pass = any(t["passes"] for t in tests.values())
    out = {"provenance": c.provenance("src/v6_pressure.py pressure", data="development seasons pooled; W/AM/ST/DM-CM players with 900+ minutes"),
           "model": P["model"], "rule": P["rule"], "n_cells": int(len(C)), "n_players": int(C.player_id.nunique()),
           "pressure_scale": {"mean_leverage": mu_p, "sd_leverage": sd_p}, "tests": tests, "any_pass": any_pass,
           "statement": None if any_pass else P["no_pass_statement"],
           "passing_measures": [k for k, t in tests.items() if t["passes"]]}
    c.dump("pressure_tests.json", out)
    S = pd.concat(slopes, ignore_index=True)
    S["version"] = "v6-pressure"
    S.to_parquet(OUT / "pressure_slopes.parquet", index=False)
    log("pressure any_pass", any_pass)


def main(argv) -> int:
    st = argv[1] if len(argv) > 1 else "all"
    OUT.mkdir(parents=True, exist_ok=True)
    if st in ("wp", "all"):
        stage_wp()
    if st in ("players", "all"):
        stage_players()
    if st in ("pressure", "all"):
        stage_pressure()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
