"""Club-specific transfer value v1 (data/club_value/). Rules: config/club_value.json (verified on every run).

    python src/club_value.py snapshot   hashes of every earlier output -> data/club_value/prior_file_hashes.json (before anything is computed)
    python src/club_value.py minutes    1.1 (a) slots, (b) minutes model CV + keep rule, (c) mover check
    python src/club_value.py ppg        1.3 club points per goal (Poisson step 1b, bootstrap, shrunk toward b)
    python src/club_value.py value      1.1 (d) + 1.2 + 1.4 every 2025-26 pool player x every current club (point, interval, whose minutes)
    python src/club_value.py export     read-only copies for the app -> app/data/club_value/ (+ meta.json with sha256)
    python src/club_value.py check      earlier outputs vs the snapshot
    python src/club_value.py all        minutes, ppg, value, export, check

The per-90 forecast is never changed: it is read from the PAR pipeline (data/par/diamonds_pool_2025_26.parquet). Players by player_id.
"""
import hashlib
import json
import os
import pickle
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import par  # noqa: E402

OUT = ROOT / "data" / "club_value"
APP_OUT = ROOT / "app" / "data" / "club_value"
CFG = ROOT / "config" / "club_value.json"
AMEND = ROOT / "config" / "club_value_amendment1.json"
DEV, CUR, KEY, GROUPS = par.DEV, par.CUR, par.KEY, par.GROUPS
SQUAD_SEASON = "2026-27"
POOL_SEASON = "2025-26"
FEATURES = ["rank", "slots", "n_group", "age", "prior_share"]
# outputs of later steps of this task (and of Parts 2-3), never part of the "earlier outputs" snapshot
NEW = ("data/club_value/", "app/data/club_value/", "data/market/", "app/data/market/", "app/data_archive/pre_bargains/",
       "reports/app_screens/", "reports/technical_report/", "reports/cards/", "docs/technical_report.md")
NEW_FILES = ("config/club_value.json", "config/club_value_amendment1.json", "config/bargains.json")
SNAP_DIRS = ["config", "data", "app/data", "app/data_archive", "app/content", "reports", "docs"]


def log(m):
    print(time.strftime("%H:%M:%S"), m, flush=True)


def rules() -> dict:
    body = json.loads(CFG.read_text(encoding="utf-8"))
    if hashlib.sha256(par.canon(body["rules"])).hexdigest() != body["settings_sha256"]:
        raise ValueError("config/club_value.json changed after it was written")
    return body["rules"]


def amendment() -> dict:
    body = json.loads(AMEND.read_text(encoding="utf-8"))
    if hashlib.sha256(par.canon(body["amendment"])).hexdigest() != body["settings_sha256"]:
        raise ValueError("config/club_value_amendment1.json changed after it was written")
    if body["amendment"]["amends_settings_sha256"] != json.loads(CFG.read_text(encoding="utf-8"))["settings_sha256"]:
        raise ValueError("amendment 1 does not amend the current config")
    return body["amendment"]


def amendment_sha() -> str:
    amendment()
    return json.loads(AMEND.read_text(encoding="utf-8"))["settings_sha256"]


def sha() -> str:
    rules()
    return json.loads(CFG.read_text(encoding="utf-8"))["settings_sha256"]


def wjson(name, obj, out=OUT):
    out.mkdir(parents=True, exist_ok=True)
    (out / name).write_text(json.dumps(obj, indent=1, ensure_ascii=False, default=par._np) + "\n", encoding="utf-8", newline="\n")


def rjson(name, out=OUT):
    return json.loads((out / name).read_text(encoding="utf-8"))


# ------------------------------------------------------------------------------------------------ snapshot / check
def hash_tree() -> dict:
    res = {}
    for top in SNAP_DIRS:
        p = ROOT / top
        if not p.exists():
            continue
        for dp, _, fn in os.walk(p):
            if "__pycache__" in dp:
                continue
            for f in fn:
                rel = (Path(dp) / f).relative_to(ROOT).as_posix()
                if rel.startswith(NEW) or rel in NEW_FILES:
                    continue
                res[rel] = par.sha_file(ROOT / rel)
    return res


def stage_snapshot():
    f = OUT / "prior_file_hashes.json"
    if f.exists():
        raise SystemExit(f"{f} exists; never overwritten")
    h = hash_tree()
    wjson("prior_file_hashes.json", h)
    log(f"snapshot: {len(h)} files")


def stage_check() -> dict:
    prior = rjson("prior_file_hashes.json")
    now = hash_tree()
    res = {"files": len(prior), "changed": sorted(k for k in prior if k in now and now[k] != prior[k]),
           "missing": sorted(k for k in prior if k not in now)}
    log(f"check: {len(prior)} earlier files, {len(res['changed'])} changed {res['changed'][:10]}, {len(res['missing'])} missing")
    return res


# ------------------------------------------------------------------------------------------------ inputs
def units() -> pd.DataFrame:
    """PAR v2 rows (= positions v2 units with pv-v1.2 value); group-season mean value/90 and shrunk value/90 added."""
    P = pd.read_parquet(ROOT / "data" / "par_v2" / "par_v2.parquet",
                        columns=["season", "player_id", "team_id", "player_name", "team", "minutes", "group", "hybrid", "rating_value",
                                 "value_p90", "value_p90_boot_sd"])
    G = P.groupby(["season", "group"]).apply(lambda d: d.rating_value.sum() / d.minutes.sum() * 90, include_groups=False).rename("gmean")
    P = P.merge(G.reset_index(), on=["season", "group"])
    P["v_shrunk"] = (P.rating_value + 10.0 * P.gmean) / (P.minutes + 900.0) * 90
    return P


def team_minutes(U: pd.DataFrame) -> pd.DataFrame:
    m = par.match_results(DEV + [CUR])
    n = pd.concat([m[["season", "home_team_id"]].rename(columns={"home_team_id": "team_id"}),
                   m[["season", "away_team_id"]].rename(columns={"away_team_id": "team_id"})]).groupby(["season", "team_id"]).size()
    T = U.groupby(["season", "team_id"]).minutes.sum().rename("team_minutes").to_frame().join(n.rename("matches")).reset_index()
    T["L_cs"] = T.team_minutes / 11 / T.matches
    return T


def club_slots(U: pd.DataFrame, T: pd.DataFrame) -> pd.DataFrame:
    g = U.groupby(["season", "team_id", "group"]).agg(group_minutes=("minutes", "sum"), n_group=("player_id", "size")).reset_index()
    g = g.merge(T, on=["season", "team_id"])
    g["slots"] = 11 * g.group_minutes / g.team_minutes
    return g


def league_slots(CS: pd.DataFrame, T: pd.DataFrame) -> tuple[dict, float]:
    d = CS[CS.season.isin(DEV)]
    t = T[T.season.isin(DEV)]
    slots = {g: float(11 * d[d.group == g].group_minutes.sum() / t.team_minutes.sum()) for g in GROUPS}
    L = float((t.team_minutes / 11 / t.matches).mean())
    return slots, L


def shares(U: pd.DataFrame, CS: pd.DataFrame) -> pd.DataFrame:
    """minutes share of each unit within its club-season group (sums to 1 per club-season group)."""
    x = U.merge(CS[["season", "team_id", "group", "group_minutes", "slots", "n_group", "matches", "L_cs"]], on=["season", "team_id", "group"])
    x["share"] = x.minutes / x.group_minutes
    return x


def ages() -> pd.DataFrame:
    A = pd.read_parquet(ROOT / "data" / "par" / "ages_end_of_season.parquet", columns=["season", "player_id", "age"])
    return A.astype({"player_id": "int64"}).drop_duplicates(["season", "player_id"])


def add_rank(X: pd.DataFrame) -> pd.DataFrame:
    X = X.copy()
    X["rank"] = X.groupby(["season", "team_id", "group"]).v_shrunk.rank(ascending=False, method="first")
    return X


# ------------------------------------------------------------------------------------------------ 1.1 (a)-(c)
def training_frame(X: pd.DataFrame, CS: pd.DataFrame, A: pd.DataFrame) -> pd.DataFrame:
    s0, s1 = DEV
    a = X[X.season == s0]
    nxt = X[X.season == s1][["player_id", "team_id", "minutes"]].rename(columns={"minutes": "minutes_next"})
    D = a.merge(nxt, on=["player_id", "team_id"], how="inner")
    cap = CS[CS.season == s1][["team_id", "group", "group_minutes"]].rename(columns={"group_minutes": "group_minutes_next"})
    D = D.merge(cap, on=["team_id", "group"], how="left")
    D = D[D.team_id.isin(set(CS[CS.season == s1].team_id))]
    D["target"] = (D.minutes_next / D.group_minutes_next).clip(0, 1)
    D = D.merge(A[A.season == s0][["player_id", "age"]], on="player_id", how="left")
    D["prior_share"] = D.share
    return D.dropna(subset=["target"]).reset_index(drop=True)


def hgb(R):
    from sklearn.ensemble import HistGradientBoostingRegressor
    return HistGradientBoostingRegressor(loss="absolute_error", max_iter=200, learning_rate=0.05, max_depth=3, min_samples_leaf=20,
                                         random_state=20601)


class Baseline:
    def fit(self, X, y):
        from sklearn.linear_model import LinearRegression
        self.m = LinearRegression().fit(X[["prior_share"]], y)
        return self

    def predict(self, X):
        return np.clip(self.m.predict(X[["prior_share"]]), 0, 1)


class Clipped:
    def __init__(self, m):
        self.m = m

    def fit(self, X, y):
        self.m.fit(X[FEATURES], y)
        return self

    def predict(self, X):
        return np.clip(self.m.predict(X[FEATURES]), 0, 1)


def cv_minutes(D: pd.DataFrame, R: dict) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    from sklearn.model_selection import GroupKFold
    rows, oof_m, oof_b = [], np.zeros(len(D)), np.zeros(len(D))
    for f, (tr, te) in enumerate(GroupKFold(5).split(D, D.target, D.team_id)):
        m = Clipped(hgb(R)).fit(D.iloc[tr], D.target.iloc[tr])
        b = Baseline().fit(D.iloc[tr], D.target.iloc[tr])
        pm, pb = m.predict(D.iloc[te]), b.predict(D.iloc[te])
        oof_m[te], oof_b[te] = pm, pb
        y = D.target.iloc[te].to_numpy()
        rows.append({"fold": f + 1, "n_train": len(tr), "n_test": len(te), "clubs_test": int(D.team_id.iloc[te].nunique()),
                     "mae_hgb": float(np.abs(y - pm).mean()), "mae_baseline": float(np.abs(y - pb).mean())})
    T = pd.DataFrame(rows)
    T["hgb_better"] = T.mae_hgb < T.mae_baseline
    return T, oof_m, oof_b


def load_model(path: Path = None):
    with open(path or OUT / "minutes_model.pkl", "rb") as fh:
        d = pickle.load(fh)
    w = Clipped.__new__(Clipped) if d["kind"] == "hgb" else Baseline.__new__(Baseline)
    w.m = d["estimator"]
    return w


def take(v_him, s_model, inc_v, inc_s):
    """Taking rule (step 1.2), vectorised over draws. v_him, s_model: (D,). inc_v, inc_s: (n,) incumbents.
    Returns his share (D,), value-share upgrade sum (v_him - v_i) x share_i taken (D,), taken shares (D, n)."""
    v_him, s_model = np.atleast_1d(v_him).astype(float), np.atleast_1d(s_model).astype(float)
    n = len(inc_v)
    if n == 0:
        z = np.zeros(len(v_him))
        return z, z, np.zeros((len(v_him), 0))
    o = np.argsort(inc_v, kind="stable")                         # lowest-ranked first
    v, s = np.asarray(inc_v, float)[o], np.asarray(inc_s, float)[o]
    out = v[None, :] < v_him[:, None]                            # outranked (ties: incumbent stays ahead)
    avail = np.where(out, s[None, :], 0.0)
    cum_before = np.cumsum(avail, axis=1) - avail
    t = np.clip(np.minimum(avail, s_model[:, None] - cum_before), 0, None)
    up = ((v_him[:, None] - v[None, :]) * t).sum(1)
    T = np.zeros_like(t)
    T[:, o] = t
    return t.sum(1), up, T


def rank_of(v_him, inc_v):
    return 1 + (np.asarray(inc_v)[None, :] >= np.atleast_1d(v_him)[:, None]).sum(1) if len(inc_v) else np.ones(len(np.atleast_1d(v_him)))


def mover_check(X, CS, A, model, R) -> tuple[pd.DataFrame, dict]:
    M = pd.read_csv(ROOT / "data" / "system_fit" / "movers" / "movers.csv")
    M = M[M.evaluated].reset_index(drop=True)
    rows = []
    for m in M.itertuples():
        sb, sa = m.season_before, m.season_after
        me = X[(X.season == sb) & (X.player_id == m.player_id)].sort_values("minutes")
        old = me[me.team_id == m.old_team_id]
        old = old.iloc[-1] if len(old) else me.iloc[-1]
        g = me.iloc[-1].group
        sq_season = sb if ((X.season == sb) & (X.team_id == m.new_team_id)).any() else sa
        sq = X[(X.season == sq_season) & (X.team_id == m.new_team_id) & (X.group == g) & (X.player_id != m.player_id)]
        vb = X[X.season == sb].groupby("player_id").apply(lambda d: (d.rating_value.sum() + 10 * d.gmean.iloc[0]) / (d.minutes.sum() + 900) * 90,
                                                          include_groups=False)
        gm = float(X[(X.season == sb) & (X.group == g)].gmean.iloc[0])
        inc_v = np.array([vb.get(p, gm) for p in sq.player_id])
        inc_s = sq.share.to_numpy()
        tot = inc_s.sum()
        inc_s = inc_s / tot if tot > 0 else inc_s
        v_him = float(vb[m.player_id])
        cs = CS[(CS.season == sq_season) & (CS.team_id == m.new_team_id) & (CS.group == g)]
        slots = float(cs.slots.iloc[0]) if len(cs) else np.nan
        age = A[(A.season == sb) & (A.player_id == m.player_id)].age
        pt = float(old.minutes / (old.matches * old.L_cs))              # prior playing time (fraction of a full-time slot)
        f = pd.DataFrame([{"rank": rank_of(v_him, inc_v)[0], "slots": slots, "n_group": len(sq) + 1,
                           "age": float(age.iloc[0]) if len(age) else np.nan, "prior_share": float(old.share)}])
        s_raw_reg = float(model.predict(f)[0])
        s_pred_reg, _, _ = take(v_him, s_raw_reg, inc_v, inc_s)
        f["prior_share"] = pt / slots if slots > 0 else float(old.share)  # amendment 1: carried playing time, one-slot cap
        s_raw = min(float(model.predict(f)[0]), 1 / slots if slots > 0 else 1.0)
        s_pred, _, _ = take(v_him, s_raw, inc_v, inc_s)
        act = X[(X.season == sa) & (X.player_id == m.player_id) & (X.team_id == m.new_team_id)]
        cap = CS[(CS.season == sa) & (CS.team_id == m.new_team_id) & (CS.group == g)]
        actual = float(min(1.0, act.minutes.sum() / cap.group_minutes.iloc[0])) if len(cap) and len(act) else 0.0
        rows.append({"window": m.window, "player_id": int(m.player_id), "player_name": m.player_name, "old_team": m.old_team, "new_team": m.new_team,
                     "group": g, "squad_season": sq_season, "rank": int(f["rank"].iloc[0]), "n_group": len(sq) + 1, "prior_share": float(old.share),
                     "prior_playing_time": pt, "prior_share_amended": float(f.prior_share.iloc[0]), "slots_destination": slots,
                     "model_share_registered": s_raw_reg, "predicted_share_registered": float(s_pred_reg[0]),
                     "model_share": s_raw, "predicted_share": float(s_pred[0]), "actual_share": actual})
    C = pd.DataFrame(rows)
    rng = np.random.default_rng(20602)
    ep = np.abs(C.actual_share - C.predicted_share).to_numpy()
    er = np.abs(C.actual_share - C.model_share).to_numpy()
    eb = np.abs(C.actual_share - C.prior_share).to_numpy()
    idx = rng.integers(0, len(C), size=(2000, len(C)))
    dd = ep[idx].mean(1) - eb[idx].mean(1)
    epr = np.abs(C.actual_share - C.predicted_share_registered).to_numpy()
    rng2 = np.random.default_rng(20602)
    idx2 = rng2.integers(0, len(C), size=(2000, len(C)))
    ddr = epr[idx2].mean(1) - eb[idx2].mean(1)
    res = {"label": R["step1_1_minutes"]["c_mover_check"]["label"], "n": len(C), "variant": "amendment 1 (primary for the app)",
           "registered": {"mae_pipeline": float(epr.mean()), "mae_model_raw": float(np.abs(C.actual_share - C.model_share_registered).mean()),
                          "difference": float(epr.mean() - eb.mean()), "difference_ci95": [float(np.percentile(ddr, 2.5)), float(np.percentile(ddr, 97.5))],
                          "capped_by_taking_rule": int((C.predicted_share_registered < C.model_share_registered - 1e-9).sum())},
           "capped_by_taking_rule": int((C.predicted_share < C.model_share - 1e-9).sum()),
           "zero_predicted": int((C.predicted_share <= 1e-9).sum()),
           "mae_pipeline": float(ep.mean()), "mae_model_raw": float(er.mean()),
           "mae_baseline_same_share": float(eb.mean()), "difference": float(ep.mean() - eb.mean()),
           "difference_ci95": [float(np.percentile(dd, 2.5)), float(np.percentile(dd, 97.5))],
           "raw_difference": float(er.mean() - eb.mean()), "by_window": {}}
    for w, d in C.groupby("window"):
        res["by_window"][w] = {"n": len(d), "mae_pipeline": float(np.abs(d.actual_share - d.predicted_share).mean()),
                               "mae_baseline_same_share": float(np.abs(d.actual_share - d.prior_share).mean())}
    return C, res


def stage_minutes():
    R = rules()
    U = units()
    T = team_minutes(U)
    CS = club_slots(U, T)
    slots, L = league_slots(CS, T)
    X = add_rank(shares(U, CS))
    A = ages()
    D = training_frame(X, CS, A)
    cvt, oof_m, oof_b = cv_minutes(D, R)
    keep = bool(cvt.hgb_better.all())
    model = Clipped(hgb(R)) if keep else Baseline()
    model.fit(D, D.target)
    resid = D.target.to_numpy() - (oof_m if keep else oof_b)
    q = [float(np.percentile(resid, 5)), float(np.percentile(resid, 95))]
    C, mres = mover_check(X, CS, A, model, R)
    OUT.mkdir(parents=True, exist_ok=True)
    cvt.to_csv(OUT / "minutes_cv.csv", index=False)
    C.to_csv(OUT / "mover_minutes_check.csv", index=False)
    D.to_csv(OUT / "minutes_training.csv", index=False)
    pd.DataFrame({"resid": resid}).to_csv(OUT / "minutes_oof_residuals.csv", index=False)
    with open(OUT / "minutes_model.pkl", "wb") as fh:
        pickle.dump({"kind": "hgb" if keep else "baseline", "estimator": model.m}, fh)
    CS.to_csv(OUT / "club_slots.csv", index=False)
    wjson("minutes.json", {"settings_sha256": sha(), "amendment1_sha256": amendment_sha(), "league_slots": slots, "L_minutes_per_match": L, "slots_sum": sum(slots.values()),
                           "training_rows": len(D), "training_clubs": int(D.team_id.nunique()),
                           "cv": cvt.to_dict("records"), "cv_mean": {"mae_hgb": float(cvt.mae_hgb.mean()), "mae_baseline": float(cvt.mae_baseline.mean())},
                           "folds_hgb_better": int(cvt.hgb_better.sum()), "kept": "HistGradientBoosting" if keep else "baseline (prior share alone)",
                           "keep_rule": R["step1_1_minutes"]["b_model"]["keep_rule"], "residual_q05_q95": q,
                           "oof_mae_kept": float(np.abs(resid).mean()), "mover_check": mres})
    log(f"slots {({k: round(v, 2) for k, v in slots.items()})}; L {L:.2f}; training rows {len(D)}")
    log("CV\n" + cvt.to_string())
    log(f"kept: {'HGB' if keep else 'baseline'}; residual q {q}")
    log(f"mover check: {json.dumps(mres)[:400]}")


# ------------------------------------------------------------------------------------------------ 1.3 points per goal
def marginals(m: pd.DataFrame, beta: pd.Series, TS: pd.DataFrame) -> np.ndarray:
    """step 1b expected-points marginal of every team-season in TS (season, team_id) over its actual development matches."""
    mu, home = beta["const"], beta["home"]
    eff = {}
    for s in sorted(m.season.unique()):
        teams = sorted(set(m[m.season == s].home_team_id) | set(m[m.season == s].away_team_id))
        for kind in ("att", "def"):
            vals = {t: beta[f"{kind}|{s}|{t}"] for t in teams[:-1]}
            vals[teams[-1]] = -sum(vals.values())
            for t, v in vals.items():
                eff[(kind, s, t)] = v
    out = []
    for r in TS.itertuples(index=False):
        mm = m[(m.season == r.season) & ((m.home_team_id == r.team_id) | (m.away_team_id == r.team_id))]
        ih = (mm.home_team_id == r.team_id).to_numpy()
        opp = np.where(ih, mm.away_team_id, mm.home_team_id)
        at, df_ = eff[("att", r.season, r.team_id)], eff[("def", r.season, r.team_id)]
        lt = np.exp(mu + home * ih + at + np.array([eff[("def", r.season, o)] for o in opp]))
        lo = np.exp(mu + home * (~ih) + np.array([eff[("att", r.season, o)] for o in opp]) + df_)
        e0 = par.exp_points(lt, lo).sum()
        e1 = par.exp_points(lt + 0.5 / 38, np.maximum(lo - 0.5 / 38, 0.01)).sum()
        out.append(e1 - e0)
    return np.array(out)


def current_clubs() -> pd.DataFrame:
    U = pd.read_parquet(ROOT / "data" / "positions_v2" / "units.parquet", columns=["season", "team_id", "team"])
    return U[U.season == SQUAD_SEASON].drop_duplicates("team_id")[["team_id", "team"]].sort_values("team").reset_index(drop=True)


def stage_ppg():
    R = rules()
    B = json.loads((ROOT / "app" / "data" / "par" / "departure_bk.json").read_text(encoding="utf-8"))["B"]
    m = par.match_results(DEV)
    TS = par.team_seasons(DEV)[["season", "team_id", "team"]].reset_index(drop=True)
    beta, _, _ = par.poisson_fit(m)
    marg = marginals(m, beta, TS)
    ref = pd.read_csv(par.OUT / "step1_poisson_marginal.csv")
    chk = TS.assign(marginal=marg).merge(ref[["season", "team_id", "marginal"]], on=["season", "team_id"], suffixes=("", "_step1b"))
    max_diff = float((chk.marginal - chk.marginal_step1b).abs().max())
    f = marg / marg.mean()
    rng = np.random.default_rng(20603)
    FB = np.zeros((200, len(TS)))
    for j in range(200):
        parts = [d.iloc[rng.integers(0, len(d), len(d))] for _, d in m.groupby("season")]
        mb = pd.concat(parts, ignore_index=True)
        bb, _, _ = par.poisson_fit(mb)
        mj = marginals(m, bb, TS)                          # resampled fit, each team-season's actual schedule
        FB[j] = mj / mj.mean()
        if (j + 1) % 50 == 0:
            log(f"ppg bootstrap {j + 1}/200")
    se = FB.std(0, ddof=1)
    tau2 = max(0.0, float(np.var(f, ddof=1) - np.mean(se ** 2)))
    w = tau2 / (tau2 + se ** 2) if tau2 > 0 else np.zeros_like(se)
    TS = TS.assign(marginal=marg, f=f, se=se, w=w, f_shrunk=1 + w * (f - 1))
    clubs = current_clubs()
    brng = np.random.default_rng(20604)
    bj = B["b"] + B["se_b"] * brng.standard_normal(200)
    rows, draws = [], {}
    for c in clubs.itertuples():
        d = TS[TS.team_id == c.team_id].sort_values("season")
        if len(d):
            x = d.iloc[-1]
            i = int(x.name)
            fs = 1 + x.w * (FB[:, i] - 1)
            dr = bj * fs
            rows.append({"team_id": int(c.team_id), "team": c.team, "season_used": x.season, "marginal": float(x.marginal), "f": float(x.f),
                         "se": float(x.se), "w": float(x.w), "f_shrunk": float(x.f_shrunk), "ppg": float(B["b"] * x.f_shrunk),
                         "ppg_lo90": float(np.percentile(dr, 5)), "ppg_hi90": float(np.percentile(dr, 95)), "flag": None})
            draws[int(c.team_id)] = fs
        else:
            dr = bj
            rows.append({"team_id": int(c.team_id), "team": c.team, "season_used": None, "marginal": None, "f": None, "se": None, "w": None,
                         "f_shrunk": 1.0, "ppg": float(B["b"]), "ppg_lo90": float(np.percentile(dr, 5)), "ppg_hi90": float(np.percentile(dr, 95)),
                         "flag": "league slope"})
            draws[int(c.team_id)] = np.ones(200)
    P = pd.DataFrame(rows)
    P.to_csv(OUT / "club_ppg.csv", index=False)
    TS.to_csv(OUT / "ppg_team_seasons.csv", index=False)
    np.savez(OUT / "ppg_factor_draws.npz", team_id=np.array(list(draws)), f=np.array(list(draws.values())))
    wjson("ppg.json", {"settings_sha256": sha(), "b": B["b"], "se_b": B["se_b"], "tau2": tau2, "var_f": float(np.var(f, ddof=1)),
                       "mean_se2": float(np.mean(se ** 2)), "mean_marginal": float(marg.mean()), "max_abs_diff_vs_step1b": max_diff,
                       "clubs": rows, "n_boot": 200})
    log(f"marginal reproduces step 1b to {max_diff:.2e}; tau2 {tau2:.5f}; var f {np.var(f, ddof=1):.5f}; mean se2 {np.mean(se ** 2):.5f}")
    log("\n" + P[["team", "season_used", "marginal", "f", "se", "w", "ppg", "ppg_lo90", "ppg_hi90"]].to_string())


# ------------------------------------------------------------------------------------------------ 1.1 (d), 1.2, 1.4
def label(minutes: float, R: dict) -> str:
    L = R["step1_1_minutes"]["d_hypothetical"]["labels"]
    return L["words"][0] if minutes >= L["starter_from_minutes"] else L["words"][1] if minutes >= L["rotation_from_minutes"] else L["words"][2]


def latest_rows(U: pd.DataFrame) -> pd.DataFrame:
    """each player's most-minutes row in his latest season with minutes: primary group and current club."""
    last = U.groupby("player_id").season.max().rename("last")
    x = U.merge(last, on="player_id")
    x = x[x.season == x["last"]].sort_values("minutes").groupby("player_id").tail(1)
    return x.set_index("player_id")


class Context:
    def __init__(self):
        self.R = rules()
        self.U = units()
        self.T = team_minutes(self.U)
        self.CS = club_slots(self.U, self.T)
        self.X = shares(self.U, self.CS)
        mj = rjson("minutes.json")
        self.L = mj["L_minutes_per_match"]
        self.league_slots = mj["league_slots"]
        self.model = load_model()
        self.resid = pd.read_csv(OUT / "minutes_oof_residuals.csv").resid.to_numpy()
        self.q = mj["residual_q05_q95"]
        self.pool = pd.read_parquet(ROOT / "data" / "par" / "diamonds_pool_2025_26.parquet")
        self.B = json.loads((ROOT / "app" / "data" / "par" / "departure_bk.json").read_text(encoding="utf-8"))["B"]
        self.ppg = pd.read_csv(OUT / "club_ppg.csv").set_index("team_id")
        z = np.load(OUT / "ppg_factor_draws.npz")
        self.fdraw = dict(zip(z["team_id"].tolist(), z["f"]))
        self.latest = latest_rows(self.U)
        self.clubs = current_clubs()
        self.fc = self.pool.set_index("player_id").forecast_p90.to_dict()
        gm25 = self.U[self.U.season == POOL_SEASON].groupby("group").apply(lambda d: d.rating_value.sum() / d.minutes.sum() * 90,
                                                                            include_groups=False).to_dict()
        r = self.U[self.U.season.isin([POOL_SEASON, CUR])].groupby("player_id").agg(rv=("rating_value", "sum"), mins=("minutes", "sum"))
        self.own = r
        self.gm25 = gm25

    def inc_value(self, pid: int, group: str) -> float:
        if pid in self.fc:
            return float(self.fc[pid])
        r = self.own.loc[pid] if pid in self.own.index else None
        g = self.gm25[group]
        return float((r.rv + 10 * g) / (r.mins + 900) * 90) if r is not None else float(g)

    def squad(self, team_id: int, group: str, exclude: int) -> tuple[pd.DataFrame, float, str]:
        seasons = sorted(self.X[self.X.team_id == team_id].season.unique())
        s = SQUAD_SEASON if SQUAD_SEASON in seasons else seasons[-1]
        sq = self.X[(self.X.season == s) & (self.X.team_id == team_id) & (self.X.group == group)]
        cs = self.CS[(self.CS.season == s) & (self.CS.team_id == team_id) & (self.CS.group == group)]
        slots = float(cs.slots.iloc[0]) if len(cs) else float(self.league_slots[group])
        sq = sq[sq.player_id != exclude].copy()
        tot = sq.share.sum()
        sq["share_x"] = sq.share / tot if tot > 0 else sq.share          # without him (only matters for his own club)
        sq["v"] = [self.inc_value(int(p), group) for p in sq.player_id]
        return sq, slots, s

    def his(self, pid: int) -> dict:
        x = self.pool[self.pool.player_id == pid].iloc[0]
        lat = self.latest.loc[pid]
        prior = self.X[(self.X.season == POOL_SEASON) & (self.X.player_id == pid)].sort_values("minutes").iloc[-1]
        ok = bool(x.m0_ok) and x.group != "GK"
        sd = (float(x.m0_hi90) - float(x.m0_lo90)) / (2 * 1.645) if ok else float(x.value_p90_boot_sd) * float(x.minutes) / (float(x.minutes) + 900)
        return {"player_id": int(pid), "name": x.player_name, "v": float(x.forecast_p90), "sd": sd, "group": lat.group, "pool_group": x.group,
                "current_team_id": int(lat.team_id), "current_team": lat.team, "age": float(x.age) if pd.notna(x.age) else np.nan,
                "prior_share": float(prior.share), "prior_team_id": int(prior.team_id), "m0_ok": ok,
                "playing_time": float(prior.minutes / (prior.matches * prior.L_cs))}

    def features(self, h: dict, v_him, inc_v, slots, n_inc, team_id) -> pd.DataFrame:
        """amendment 1: at a club other than the one his prior share was measured at, prior share = playing time / destination slots."""
        v_him = np.atleast_1d(v_him)
        ps = h["prior_share"] if team_id == h["prior_team_id"] else (h["playing_time"] / slots if slots > 0 else h["prior_share"])
        return pd.DataFrame({"rank": rank_of(v_him, inc_v), "slots": slots, "n_group": n_inc + 1, "age": h["age"], "prior_share": ps})

    def predict(self, X: pd.DataFrame, slots: float) -> np.ndarray:
        """kept model, capped at one full-time slot (amendment 1)."""
        return np.minimum(self.model.predict(X), 1 / slots if slots > 0 else 1.0)

    def evaluate(self, pid: int, team_id: int, draws: int = 200, seed: int = 20604) -> dict:
        h = self.his(pid)
        g = h["group"]
        sq, slots, s = self.squad(team_id, g, pid)
        avail = slots * 38 * self.L
        inc_v, inc_s = sq.v.to_numpy(), sq.share_x.to_numpy()
        kb = self.B["k"] * self.B["b"]
        f0 = float(self.ppg.loc[team_id, "f_shrunk"])
        current = h["current_team_id"] == team_id
        cap = 1 / slots if slots > 0 else 1.0
        s_hat = float(self.predict(self.features(h, h["v"], inc_v, slots, len(sq), team_id), slots)[0])
        lo_s, hi_s = np.clip(s_hat + self.q[0], 0, cap), np.clip(s_hat + self.q[1], 0, cap)
        if current:
            sh, up, Tk = np.array([s_hat]), np.zeros(1), np.zeros((1, len(sq)))
            shl, shh = np.array([lo_s]), np.array([hi_s])
        else:
            sh, up, Tk = take(h["v"], s_hat, inc_v, inc_s)
            shl, _, _ = take(h["v"], lo_s, inc_v, inc_s)
            shh, _, _ = take(h["v"], hi_s, inc_v, inc_s)
        minutes = float(sh[0] * avail)
        goals = float(up[0] * avail / 90 * self.B["k"])
        pts = goals * self.B["b"] * f0
        res = {"player_id": int(pid), "team_id": int(team_id), "team": self.ppg.loc[team_id, "team"], "group": g, "squad_season": s, "is_current": current,
               "slots": slots, "available_minutes": avail, "one_slot_minutes": 38 * self.L, "model_share": s_hat, "model_minutes": s_hat * avail, "minutes": minutes,
               "minutes_lo90": float(shl[0] * avail), "minutes_hi90": float(shh[0] * avail), "label": label(minutes, self.R),
               "upgrade_goals": goals, "club_points": pts, "ppg": float(self.ppg.loc[team_id, "ppg"]), "forecast_p90": h["v"],
               "outranks": int((inc_v < h["v"]).sum()), "n_group": int(len(sq)) + (0 if current else 1),
               "rank": int(rank_of(h["v"], inc_v)[0]), "outranked_minutes": float(inc_s[inc_v < h["v"]].sum() * avail),
               "takes": [{"player_id": int(p), "name": n, "minutes": float(t * avail), "value_p90": float(v)}
                         for p, n, t, v in zip(sq.player_id, sq.player_name, Tk[0], inc_v) if t > 1e-9],
               "depth": [{"player_id": int(p), "name": n, "value_p90": float(v), "minutes": float(s_ * avail)}
                         for p, n, v, s_ in sorted(zip(sq.player_id, sq.player_name, inc_v, inc_s), key=lambda z: -z[2])]}
        res["takes"].sort(key=lambda t: -t["minutes"])
        if draws:
            rng = np.random.default_rng([seed, int(pid), int(team_id)])
            vd = h["v"] + h["sd"] * rng.standard_normal(draws)
            sd_ = self.predict(self.features(h, vd, inc_v, slots, len(sq), team_id), slots) + rng.choice(self.resid, draws)
            sd_ = np.clip(sd_, 0, cap)
            kd = self.B["k"] + self.B["se_k"] * rng.standard_normal(draws)
            bd = self.B["b"] + self.B["se_b"] * rng.standard_normal(draws)
            fd = self.fdraw[int(team_id)][np.arange(draws) % 200]
            if current:
                pd_ = np.zeros(draws)
            else:
                _, upd, _ = take(vd, sd_, inc_v, inc_s)
                pd_ = upd * avail / 90 * kd * bd * fd
            res["club_points_lo90"], res["club_points_hi90"] = float(np.percentile(pd_, 5)), float(np.percentile(pd_, 95))
        return res


def stage_value():
    t0 = time.time()
    C = Context()
    rows = []
    for i, pid in enumerate(C.pool.player_id):
        for tid in C.clubs.team_id:
            rows.append(C.evaluate(int(pid), int(tid)))
        if (i + 1) % 50 == 0:
            log(f"value {i + 1}/{len(C.pool)} players")
    D = pd.DataFrame(rows)
    D["takes"] = D.takes.map(lambda x: json.dumps(x, ensure_ascii=False))
    D["depth"] = D.depth.map(lambda x: json.dumps(x, ensure_ascii=False))
    D.to_parquet(OUT / "club_value.parquet", index=False)
    pg = C.latest.loc[C.pool.player_id, ["group", "team_id", "team"]].reset_index()
    pg.to_csv(OUT / "slotted_groups.csv", index=False)
    wjson("value.json", {"settings_sha256": sha(), "amendment1_sha256": amendment_sha(), "rows": len(D), "players": int(C.pool.player_id.nunique()), "clubs": int(C.clubs.team_id.nunique()),
                         "runtime_s": time.time() - t0, "labels": D.label.value_counts().to_dict(),
                         "zero_upgrade_when_outranks_none": bool((D[D.outranks == 0].club_points == 0).all()),
                         "slotted_differs_from_pool_group": int((pg.group.values != C.pool.set_index("player_id").loc[pg.player_id].group.values).sum())})
    log(f"value: {len(D)} rows in {time.time() - t0:.0f}s")


# ------------------------------------------------------------------------------------------------ export
def stage_export():
    APP_OUT.mkdir(parents=True, exist_ok=True)
    files = ["club_value.parquet", "club_ppg.csv", "club_slots.csv", "minutes.json", "ppg.json", "value.json", "mover_minutes_check.csv",
             "minutes_cv.csv", "minutes_oof_residuals.csv", "minutes_model.pkl", "ppg_factor_draws.npz", "slotted_groups.csv"]
    for f in files:
        shutil.copy2(OUT / f, APP_OUT / f)
        assert par.sha_file(OUT / f) == par.sha_file(APP_OUT / f)
    (APP_OUT / "meta.json").write_text(json.dumps({"settings_sha256": sha(), "amendment1_sha256": amendment_sha(), "files_sha256": {f: par.sha_file(APP_OUT / f) for f in files},
                                                   "note": __doc__.strip().splitlines()[0]}, indent=1), encoding="utf-8")
    log(f"exported {len(files)} files")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    stages = {"snapshot": stage_snapshot, "minutes": stage_minutes, "ppg": stage_ppg, "value": stage_value, "export": stage_export,
              "check": stage_check}
    if cmd == "all":
        for s in ("minutes", "ppg", "value", "export", "check"):
            stages[s]()
    else:
        stages.get(cmd, lambda: print(__doc__))()
