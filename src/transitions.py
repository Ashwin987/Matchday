"""Transitions after a turnover: counter-press, opponent progression, fouls, scramble depth (data/transitions/).

Rules: config/par_v2_transitions.json step3 (verified on every run). Turnovers, features, model classes and the keep rule are
those of the turnover-danger work (src/turnover_danger.py), reused unchanged.

    python src/transitions.py build     outcomes for every counted outfield turnover followed by an opponent possession
    python src/transitions.py cv        5-fold CV per outcome, keep decision, expected values
    python src/transitions.py units     player-season and team-season actual vs expected, intervals, reliability, rank
    python src/transitions.py variance  team-season vs player variance shares (crossed random intercepts, ML)

Event data record on-ball actions only: the defending team's shape without the ball is not observed.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import par_v2  # noqa: E402
import turnover_danger as td  # noqa: E402

OUT = ROOT / "data" / "transitions"
DEV, CUR = td.DEV, td.TEST
NEW = {"regain5": "binary", "progression_m": "continuous", "final_third": "binary", "box": "binary", "foul10": "binary",
       "scramble_x": "continuous"}
REUSED = {"shot_a": "binary", "xg_a": "continuous"}
ALL = {**NEW, **REUSED}
# direction for "good rest defence / counter-press": +1 = higher is good
GOOD = {"regain5": 1, "progression_m": -1, "final_third": -1, "box": -1, "foul10": 0, "scramble_x": 1, "shot_a": -1, "xg_a": -1}
DEF_TYPES = {"tackle", "interception", "clearance", "block", "ball_recovery", "foul"}
ADV_TYPES = {"pass", "carry", "cross", "take_on"}
N_BOOT = 1000


def log(m):
    print(time.strftime("%H:%M:%S"), m, flush=True)


def cfg():
    return par_v2.rules()["step3_transitions"]


# ------------------------------------------------------------------------------------------------ build
def stage_build():
    cfg()
    OUT.mkdir(parents=True, exist_ok=True)
    T = td.counted()
    T = T[T.opp_possession.notna()].reset_index(drop=True)
    A = pd.read_parquet(ROOT / "app" / "data" / "v2" / "actions_v2.parquet",
                        columns=["match_id", "action_seq", "t", "team_id", "player_id", "type", "result", "x", "y", "end_x", "end_y", "possession_id"])
    A = A.astype({"t": "float64", "match_id": "int64", "team_id": "int64"})
    P = A.sort_values(["match_id", "action_seq"]).groupby("possession_id").agg(match_id=("match_id", "first"), pteam=("team_id", "first"),
                                                                               t_start=("t", "first"), t_end=("t", "max")).reset_index()
    T = T.astype({"t": "float64", "match_id": "int64", "team_id": "int64", "opp_id": "int64"})
    T["opp_end"] = T.opp_possession.map(P.set_index("possession_id").t_end)
    T["t_win"] = np.minimum(T.t + 10.0, T.opp_end)
    T["tid"] = np.arange(len(T))
    # opponent progression, final third, box
    oa = A[["possession_id", "t", "team_id", "type", "result", "x", "y", "end_x", "end_y"]].merge(
        T[["tid", "opp_possession", "opp_id", "t", "t_win"]].rename(columns={"opp_possession": "possession_id", "t": "t0"}), on="possession_id")
    oa = oa[(oa.team_id == oa.opp_id) & (oa.t >= oa.t0) & (oa.t <= oa.t_win)]
    adv = oa.type.isin(ADV_TYPES) & (oa.result == "success")
    pts = pd.concat([oa[["tid", "x", "y"]], oa[adv][["tid", "end_x", "end_y"]].rename(columns={"end_x": "x", "end_y": "y"})], ignore_index=True)
    pts["box"] = (pts.x >= 88.5) & pts.y.between(13.84, 54.16)
    g = pts.groupby("tid").agg(max_x=("x", "max"), box=("box", "max"))
    T["opp_actions_in_window"] = T.tid.map(oa.groupby("tid").size()).fillna(0).astype(int)
    mx = T.tid.map(g.max_x)
    T["progression_m"] = np.maximum(0.0, (mx - (105.0 - T.x)).fillna(0.0))
    T["final_third"] = (mx >= 70).fillna(False).astype(int)
    T["box"] = T.tid.map(g.box).fillna(False).astype(int)
    # regain within 5 s: the losing team's next possession starts by t + 5
    own = P.rename(columns={"pteam": "team_id"}).sort_values("t_start")
    s = T[["tid", "match_id", "team_id", "t"]].sort_values("t")
    nx = pd.merge_asof(s, own[["match_id", "team_id", "t_start"]], left_on="t", right_on="t_start", by=["match_id", "team_id"],
                       direction="forward", allow_exact_matches=False).set_index("tid")
    T["next_own_start"] = T.tid.map(nx.t_start)
    T["regain5"] = ((T.next_own_start - T.t) <= 5.0).fillna(False).astype(int)
    # fouls and first defensive action by the losing team in the window
    for name, mask in (("foul", A.type == "foul"), ("def", A.type.isin(DEF_TYPES))):
        e = A[mask][["match_id", "team_id", "t", "x"]].sort_values("t").rename(columns={"t": f"t_{name}", "x": f"x_{name}"})
        m = pd.merge_asof(s, e, left_on="t", right_on=f"t_{name}", by=["match_id", "team_id"], direction="forward",
                          allow_exact_matches=True).set_index("tid")
        T[f"t_{name}"], T[f"x_{name}"] = T.tid.map(m[f"t_{name}"]), T.tid.map(m[f"x_{name}"])
    T["foul10"] = (T.t_foul <= T.t_win).fillna(False).astype(int)
    T["scramble_x"] = np.where(T.t_def <= T.t_win, T.x_def, np.nan)
    T["off_ball_note"] = "on-ball events only; defensive shape without the ball not observed"
    T.to_parquet(OUT / "turnovers.parquet", index=False)
    sm = {k: float(T[k].mean()) for k in NEW}
    sm["scramble_present"] = float(T.scramble_x.notna().mean())
    par_v2.wjson("build_summary.json", {"settings_sha256": par_v2.sha(), "n": len(T), "by_season": T.season.value_counts().to_dict(),
                                        "means": sm}, OUT)
    log(f"built {len(T)} turnovers; means {sm}")


# ------------------------------------------------------------------------------------------------ cv
def stage_cv():
    import xg_model
    cfg()
    T = pd.read_parquet(OUT / "turnovers.parquet")
    D = T[T.season.isin(DEV)].reset_index(drop=True)
    X = T[T.season == CUR].reset_index(drop=True)
    f_all = D.match_id.map(xg_model.make_folds(D.match_id, k=5, seed=td.SEED_FOLDS)).values
    rows, decision = [], {}
    pd_ = D[["event_uid"]].copy()
    px = X[["event_uid"]].copy()
    parts = OUT / "cv_parts"
    parts.mkdir(parents=True, exist_ok=True)
    for tgt, kind in NEW.items():
        t0 = time.time()
        fp = parts / f"{tgt}.json"
        if fp.exists():                                   # saved progress: an outcome already cross-validated is not refitted
            saved = json.loads(fp.read_text(encoding="utf-8"))
            rows += saved["rows"]
            decision[tgt] = saved["decision"]
            pr_ = pd.read_parquet(parts / f"{tgt}.parquet")
            pd_[f"exp_{tgt}"] = pr_[pr_.part == "dev"][f"exp_{tgt}"].values
            px[f"exp_{tgt}"] = pr_[pr_.part == "cur"][f"exp_{tgt}"].values
            log(f"{tgt}: loaded saved CV ({decision[tgt]['used']})")
            continue
        binary = kind == "binary"
        m = D[tgt].notna().values
        d, y, f = D[m].reset_index(drop=True), D[tgt].values[m].astype(float), f_all[m]
        om, ob = np.full(len(d), np.nan), np.full(len(d), np.nan)
        trows = []
        for k in range(5):
            tr, te = f != k, f == k
            om[te] = td.Calibrated(binary).fit(d[tr], y[tr]).predict(d[te])
            ob[te] = td.Baseline(binary).fit(d[tr], y[tr]).predict(d[te])
            loss = td.logloss if binary else (lambda a, b: float(np.mean((a - b) ** 2)))
            trows.append({"target": tgt, "fold": k, "n": int(te.sum()), "mean_y": float(y[te].mean()), "metric": "log_loss" if binary else "mse",
                          "model": loss(y[te], om[te]), "baseline": loss(y[te], ob[te])})
        rows += trows
        wins = all(r["model"] < r["baseline"] for r in trows)
        cal = td.ece_binary if binary else td.ece_continuous
        em, eb = cal(y, om), cal(y, ob)
        keep = bool(wins and em <= eb + td.ECE_TOL)
        decision[tgt] = {"kind": kind, "n": int(len(d)), "model_better_all_folds": wins, "folds_model_better": int(sum(r["model"] < r["baseline"] for r in trows)),
                         "calibration_model": em, "calibration_baseline": eb, "keep_model": keep,
                         "used": "calibrated HGB" if keep else "baseline (18 zones x type)",
                         "pooled_model": float(np.mean([r["model"] for r in trows])), "pooled_baseline": float(np.mean([r["baseline"] for r in trows]))}
        e = np.full(len(D), np.nan)
        e[m] = om if keep else ob
        pd_[f"exp_{tgt}"] = e
        mx = X[tgt].notna().values
        full = (td.Calibrated if keep else td.Baseline)(binary).fit(d, y)
        ex = np.full(len(X), np.nan)
        if mx.any():
            ex[mx] = full.predict(X[mx])
        px[f"exp_{tgt}"] = ex
        pd.DataFrame({"part": ["dev"] * len(D) + ["cur"] * len(X), f"exp_{tgt}": np.r_[e, ex]}).to_parquet(parts / f"{tgt}.parquet", index=False)
        fp.write_text(json.dumps({"rows": trows, "decision": decision[tgt]}, indent=1), encoding="utf-8")
        log(f"{tgt}: keep={keep} wins {decision[tgt]['folds_model_better']}/5 cal {em:.4f} vs {eb:.4f} ({time.time() - t0:.0f}s)")
    pd.DataFrame(rows).to_csv(OUT / "cv_table.csv", index=False)
    pd.concat([pd_, px], ignore_index=True).to_parquet(OUT / "predictions.parquet", index=False)
    old = json.loads((td.OUT / "cv_decision.json").read_text(encoding="utf-8"))["decision"]
    par_v2.wjson("cv_decision.json", {"settings_sha256": par_v2.sha(), "decision": decision,
                                      "reused_turnover_danger": {k: old[k] for k in REUSED}}, OUT)


# ------------------------------------------------------------------------------------------------ units
def with_expected() -> pd.DataFrame:
    T = pd.read_parquet(OUT / "turnovers.parquet")
    T = T.merge(pd.read_parquet(OUT / "predictions.parquet"), on="event_uid", how="left")
    old = pd.read_parquet(td.OUT / "predictions.parquet", columns=["event_uid", "exp_shot_a", "exp_xg_a"])
    T = T.merge(old, on="event_uid", how="left")
    for k in ALL:
        T[f"d_{k}"] = T[k] - T[f"exp_{k}"]
    T["n_scr"] = T.scramble_x.notna().astype(int)
    assert T[[f"exp_{k}" for k in NEW if k != "scramble_x"] + ["exp_shot_a", "exp_xg_a"]].notna().all().all()
    return T


def match_sums(T, by, base=None):
    cols = {"n": ("event_uid", "size"), "n_scr": ("n_scr", "sum")}
    for k in ALL:
        cols.update({k: (k, "sum"), f"exp_{k}": (f"exp_{k}", "sum"), f"d_{k}": (f"d_{k}", "sum")})
    g = T.groupby(by + ["match_id"]).agg(**cols).reset_index()
    if base is not None:
        g = base.merge(g, on=by + ["match_id"], how="left").fillna(0.0)
    return g


def rates(S, k):
    den = S.n_scr if k == "scramble_x" else S.n / 100.0
    return S[f"d_{k}"] / den.where(den > 0)


def summarise(M, by, seed, keep_keys=None):
    """Per unit: actual / expected / actual - expected per 100 turnovers (scramble: mean metres per turnover with a defensive
    action), 90% match-bootstrap intervals."""
    agg = {c: (c, "sum") for c in M.columns if c not in by + ["match_id"]}
    S = M.groupby(by).agg(matches=("match_id", "nunique"), **agg).reset_index()
    for k in ALL:
        den = S.n_scr if k == "scramble_x" else S.n / 100.0
        S[f"{k}_rate"], S[f"exp_{k}_rate"] = S[k] / den, S[f"exp_{k}"] / den
        S[f"above_{k}"] = rates(S, k)
    rng = np.random.default_rng(seed)
    lo = {k: [] for k in ALL}
    hi = {k: [] for k in ALL}
    G = {key: g for key, g in M.groupby(by)}
    for key in map(tuple, S[by].values):
        g = G[key]
        w = rng.multinomial(len(g), np.full(len(g), 1 / len(g)), size=N_BOOT)
        n, ns = w @ g.n.values, w @ g.n_scr.values
        for k in ALL:
            d = w @ g[f"d_{k}"].values
            den = ns if k == "scramble_x" else n / 100.0
            v = np.where(den > 0, d / np.maximum(den, 1e-9), np.nan)
            q = np.nanpercentile(v, [5, 95])
            lo[k].append(q[0]), hi[k].append(q[1])
    for k in ALL:
        S[f"above_{k}_lo"], S[f"above_{k}_hi"] = lo[k], hi[k]
    return S


def split_half(M, by, keep, seed):
    dates = pd.read_parquet(ROOT / "data" / "clean" / "matches_all.parquet", columns=["match_id", "start_date"]).astype({"match_id": "int64"})
    M = M.merge(keep, on=by).merge(dates, on="match_id", how="left").sort_values(by + ["start_date", "match_id"])
    M["half"] = M.groupby(by).cumcount() % 2
    H = M.drop(columns=["start_date", "match_id"]).groupby(by + ["half"]).sum(numeric_only=True).reset_index()
    rng = np.random.default_rng(seed)
    out = {}
    for k in ALL:
        H["v"] = rates(H, k)
        w = H.pivot_table(index=by, columns="half", values="v").dropna()
        a, b = w[0].values, w[1].values
        r = float(np.corrcoef(a, b)[0, 1])
        bs = [np.corrcoef(a[i], b[i])[0, 1] for i in rng.integers(0, len(a), (N_BOOT, len(a)))]
        out[k] = {"n_units": int(len(a)), "r": r, "r_90": [float(x) for x in np.nanpercentile(bs, [5, 95])],
                  "spearman_brown": float(2 * r / (1 + r)) if r > 0 else None}
    return out


def stage_units():
    C = cfg()
    seeds = par_v2.rules()["seeds"]
    T = with_expected()
    # players
    pm = td.player_match_minutes()
    U = td.units_player_season()
    Mp = match_sums(T, ["season", "player_id"], pm.groupby(["season", "player_id", "match_id"]).minutes.sum().reset_index())
    Sp = summarise(Mp, ["season", "player_id"], seeds["transitions_boot"])
    Sp = Sp.rename(columns={"minutes": "minutes_pm"}).merge(U, on=["season", "player_id"], how="left")
    Sp["minutes"] = Sp.minutes.fillna(Sp.minutes_pm)
    Sp = Sp[(Sp.minutes >= td.MIN_MIN) & (Sp.group != "GK") & Sp.group.notna()].reset_index(drop=True)
    for k in ALL:
        Sp[f"above_{k}_pct"] = Sp.groupby(["season", "group"])[f"above_{k}"].rank(pct=True) * 100
    Sp["label"] = np.where(Sp.season == CUR, "2026-27 rounds 1-10 (descriptive)", "development (out-of-fold expected)")
    Sp.to_parquet(OUT / "player_season.parquet", index=False)
    keep = Sp[Sp.season.isin(DEV) & (Sp.minutes >= td.REL_MIN)][["season", "player_id"]]
    rel_p = split_half(Mp, ["season", "player_id"], keep, seeds["transitions_boot"] + 1)
    # teams (the losing team)
    Mt = match_sums(T, ["season", "team_id"])
    St = summarise(Mt, ["season", "team_id"], seeds["transitions_boot"] + 2)
    names = pd.read_parquet(ROOT / "data" / "clean" / "matches_all.parquet", columns=["home_team_id", "home_team"]).drop_duplicates()
    St["team"] = St.team_id.map(dict(zip(names.home_team_id, names.home_team)))
    dev = St.season.isin(DEV)
    comp = []
    for k in ["regain5", "progression_m", "box", "xg_a"]:
        sgn = GOOD[k]
        z = (St[f"above_{k}"] - St[dev][f"above_{k}"].mean()) / St[dev][f"above_{k}"].std(ddof=1)
        comp.append(sgn * z)
    St["rest_defence_score"] = pd.concat(comp, axis=1).mean(axis=1)
    St["rest_defence_rank"] = St.groupby("season").rest_defence_score.rank(ascending=False, method="min").astype(int)
    St["label"] = np.where(St.season == CUR, "2026-27 rounds 1-10 (descriptive)", "development (out-of-fold expected)")
    St.to_parquet(OUT / "team_season.parquet", index=False)
    rel_t = split_half(Mt, ["season", "team_id"], St[dev][["season", "team_id"]], seeds["transitions_boot"] + 3)
    H = rel_t.copy()
    Ht = {}
    for s in DEV:
        d = St[St.season == s].sort_values("rest_defence_score", ascending=False)
        Ht[s] = {"top5": d.head(5)[["team", "rest_defence_score"] + [f"above_{k}" for k in ["regain5", "progression_m", "box", "xg_a"]]].to_dict("records"),
                 "bottom5": d.tail(5)[["team", "rest_defence_score"] + [f"above_{k}" for k in ["regain5", "progression_m", "box", "xg_a"]]].to_dict("records")}
    unreliable = {k: (v["r"] < 0.4 or v["r_90"][0] <= 0) for k, v in rel_p.items()}
    par_v2.wjson("units.json", {"settings_sha256": par_v2.sha(), "off_ball_note": par_v2.rules()["data"]["off_ball_note"],
                                "player_reliability": rel_p, "player_unreliable": unreliable, "team_reliability": H,
                                "rest_defence_top_bottom": Ht, "n_players": int(len(Sp)), "n_team_seasons": int(len(St)),
                                "named": named(Sp)}, OUT)
    log("player reliability " + json.dumps({k: round(v["r"], 3) for k, v in rel_p.items()}))
    log("team reliability " + json.dumps({k: round(v["r"], 3) for k, v in rel_t.items()}))


def named(Sp):
    want = par_v2.rules()["step4_promising"]["named"]
    out = []
    for r in Sp[Sp.player_name.isin(want) & Sp.season.isin(DEV)].sort_values(["player_name", "season"]).itertuples():
        out.append({"player": r.player_name, "season": r.season, "group": r.group, "turnovers": int(r.n),
                    **{f"above_{k}": getattr(r, f"above_{k}") for k in ALL}, **{f"above_{k}_pct": getattr(r, f"above_{k}_pct") for k in ALL}})
    return out


# ------------------------------------------------------------------------------------------------ variance
def crossed_ml(y, g1, g2):
    """ML for y = mu + a[g1] + b[g2] + e with independent normal a, b, e. Returns variances and the intercept."""
    from scipy import sparse
    from scipy.optimize import minimize
    n = len(y)
    i1, u1 = pd.factorize(g1)
    i2, u2 = pd.factorize(g2)
    q1, q2 = len(u1), len(u2)
    Z = sparse.hstack([sparse.csr_matrix((np.ones(n), (np.arange(n), i1)), shape=(n, q1)),
                       sparse.csr_matrix((np.ones(n), (np.arange(n), i2)), shape=(n, q2))]).tocsr()
    ZtZ = (Z.T @ Z).toarray()
    Zy, Z1 = Z.T @ y, np.asarray(Z.sum(0)).ravel()
    yy, ys = float(y @ y), float(y.sum())

    def nll(th):
        from scipy.linalg import cho_factor, cho_solve
        s1, s2, se = np.exp(th)
        Ginv = np.r_[np.full(q1, 1 / s1), np.full(q2, 1 / s2)]
        M = ZtZ / se
        M[np.diag_indices_from(M)] += Ginv
        cf = cho_factor(M, lower=True)
        sol = cho_solve(cf, np.column_stack([Zy, Z1]))
        mZy, mZ1 = sol[:, 0], sol[:, 1]
        one_v_one = n / se - Z1 @ mZ1 / se ** 2
        one_v_y = ys / se - Z1 @ mZy / se ** 2
        mu = one_v_y / one_v_one
        y_v_y = yy / se - Zy @ mZy / se ** 2
        quad = y_v_y - 2 * mu * one_v_y + mu * mu * one_v_one
        logdet = n * np.log(se) + q1 * np.log(s1) + q2 * np.log(s2) + 2 * np.log(np.diag(cf[0])).sum()
        return 0.5 * (logdet + quad), mu

    v = float(np.var(y))
    x0 = np.log([v * 0.02, v * 0.05, v * 0.9])
    def f(th):
        th = np.clip(th, np.log(v) - 14, np.log(v) + 3)
        val = nll(th)[0]
        return val if np.isfinite(val) else 1e300

    r = minimize(f, x0, method="Nelder-Mead", options={"maxiter": 3000, "xatol": 1e-5, "fatol": 1e-7})
    r.x = np.clip(r.x, np.log(v) - 14, np.log(v) + 3)
    s1, s2, se = np.exp(r.x)
    return {"var_team_season": float(s1), "var_player": float(s2), "var_residual": float(se), "mu": float(nll(r.x)[1]),
            "share_team_season": float(s1 / (s1 + s2 + se)), "share_player": float(s2 / (s1 + s2 + se)),
            "team_share_of_between": float(s1 / (s1 + s2)), "converged": bool(r.success), "n": int(n), "n_team_seasons": int(q1),
            "n_players": int(q2), "nll": float(r.fun)}


def stage_variance():
    cfg()
    T = with_expected()
    D = T[T.season.isin(DEV)]
    out = {}
    for k in ALL:
        d = D[D[f"d_{k}"].notna()]
        out[k] = crossed_ml(d[f"d_{k}"].to_numpy(float), (d.season + "|" + d.team_id.astype(str)).values, d.player_id.values)
        log(f"{k}: team {out[k]['share_team_season']:.4f} player {out[k]['share_player']:.4f} team/(team+player) "
            f"{out[k]['team_share_of_between']:.3f} conv {out[k]['converged']}")
    par_v2.wjson("variance.json", {"settings_sha256": par_v2.sha(), "model": "ML, crossed random intercepts (team-season, player) on "
                                   "turnover-level actual - expected, development seasons", "shares": out}, OUT)
    s = {"settings_sha256": par_v2.sha(), "off_ball_note": par_v2.rules()["data"]["off_ball_note"],
         "build": json.loads((OUT / "build_summary.json").read_text(encoding="utf-8")),
         "cv": json.loads((OUT / "cv_decision.json").read_text(encoding="utf-8")),
         "units": json.loads((OUT / "units.json").read_text(encoding="utf-8")), "variance": out}
    par_v2.wjson("summary.json", s, OUT)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    {"build": stage_build, "cv": stage_cv, "units": stage_units, "variance": stage_variance}.get(cmd, lambda: print(__doc__))()
