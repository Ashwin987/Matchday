"""System fit, Part C: the pre-registered system-fit model (config/system_fit_preregistration.json + amendment 1).

    python src/system_fit_model.py cv          M0 / M1 / M2 per outcome, 5 match-grouped folds of 2024-25 + 2025-26 (checkpointed)
    python src/system_fit_model.py full        kept model per outcome refitted on all development data (+ M2 for slopes)
    python src/system_fit_model.py test        ONE-TIME test on 2026-27 rounds 1-10 (system_fit_guard.score_test_once)
    python src/system_fit_model.py scores      fit scores, every outfield player x 20 teams (point, all outcomes)
    python src/system_fit_model.py boot [w]    200 match-bootstrap refits for outcome (1) (checkpoint every resample)
    python src/system_fit_model.py ident       identification check (opponent-induced own-team style)
    python src/system_fit_model.py settings    settings.json + hashes of every output

The mover test is NOT run here (its guard stays unused).

Weighted mixed model: statsmodels MixedLM has no weights argument, so minutes enter as variance weights by scaling
each row by sqrt(w) (w = minutes / mean development minutes): y, the fixed-effect design AND the random-effect design
are multiplied by sqrt(w). This is exactly the linear mixed model with residual variance sigma^2 / w.
"""
import json
import pickle
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import system_fit as sf  # noqa: E402
import system_fit_prereg as reg  # noqa: E402

OUT = sf.OUT
CV_DIR, FIT_DIR, BOOT_DIR = OUT / "cv", OUT / "fits", OUT / "boot"
DEV, TEST = sf.DEV, sf.TEST
SEED_FOLDS, SEED_BOOT, N_BOOT = 20241, 20251, 200
ROLES = list(range(1, 9))
OUTCOMES = {"y1_rating_p90": "(1) rating value per 90 (PRIMARY)", "y2_pass_p90": "(2) rating value from passes per 90",
            "y3_carry_p90": "(3) rating value from carries + take-ons per 90", "y4_pcoe_p100": "(4) PCOE per 100 passes",
            "y5_npxg_xa_p90": "(5) non-penalty xG + xA per 90", "y6_def_adj_p90": "(6) possession-adjusted defensive actions per 90"}
OPP = [f"opp_axis{i}" for i in range(1, 6)]
OWN = [f"own_axis{i}_lpo" for i in range(1, 6)]
OWN_ID = [f"own_axis{i}_oppinduced" for i in range(1, 6)]
GS = ["leading", "trailing", "man_up", "man_down"]
OPTIMISERS = ["powell", "nm"]
AXIS_NAME = {1: "possession vs direct", 2: "defensive height", 3: "space conceded deep", 4: "flank bias", 5: "verticality"}


def log(m):
    print(time.strftime("%H:%M:%S"), m, flush=True)


def amendment() -> dict:
    body = json.loads(reg.CFG.read_text(encoding="utf-8"))
    reg.verify()
    return body.get("amendment_1", {})


def added_features() -> list:
    return [f["name"] for f in amendment().get("features_added", [])]


# ------------------------------------------------------------------------------------------- data / design
def load_units() -> pd.DataFrame:
    f = pd.read_parquet(OUT / "player_match_frame.parquet")
    f = f[f.unit].copy()
    f["role"] = f.role.astype(int)
    return f.reset_index(drop=True)


class Design:
    """Standardisation from development rows, then the M0 / M1 / M2 design matrices."""

    def __init__(self, dev: pd.DataFrame, added: list, own=OWN):
        self.added, self.own = added, own
        self.cat = [a for a in added if a == "own_archetype"]
        self.cont = [a for a in added if a not in self.cat]
        cols = OPP + GS + list(own) + self.cont
        self.mean = dev[cols].astype(float).mean()
        self.sd = dev[cols].astype(float).std().replace(0, 1.0)
        self.levels = {c: sorted(dev[c].dropna().unique()) for c in self.cat}

    def z(self, df: pd.DataFrame) -> pd.DataFrame:
        cols = OPP + GS + list(self.own) + self.cont
        Z = (df[cols].astype(float) - self.mean) / self.sd
        Z = Z.fillna(0.0)
        Z["depth"] = df.depth.astype(float).fillna(0.0).values
        Z["home"] = df.home.astype(float).values
        for c in self.cat:
            for lv in self.levels[c][1:]:
                Z[f"{c}={lv}"] = (df[c] == lv).astype(float).values
        for r in ROLES[1:]:
            Z[f"role{r}"] = (df.role == r).astype(float).values
        return Z

    def matrix(self, df: pd.DataFrame, model: str):
        Z = self.z(df)
        add_cols = self.cont + [c for c in Z.columns if "=" in c]
        names = ["const"] + [f"role{r}" for r in ROLES[1:]] + ["depth", "home"] + OPP + GS + add_cols
        X = {n: (np.ones(len(df)) if n == "const" else Z[n].values) for n in names}
        if model in ("M1", "M2"):
            for o in self.own:
                X[o] = Z[o].values
            for r in ROLES[1:]:
                for o in self.own:
                    X[f"role{r}:{o}"] = Z[f"role{r}"].values * Z[o].values
            for o in self.own:
                X[f"depth:{o}"] = Z["depth"].values * Z[o].values
            for r in ROLES[1:]:
                for a in add_cols:
                    X[f"role{r}:{a}"] = Z[f"role{r}"].values * Z[a].values
        names = list(X)
        M = np.column_stack([X[n] for n in names])
        RE = np.ones((len(df), 1)) if model != "M2" else np.column_stack(
            [np.ones(len(df)), Z[self.own[0]].values, Z[self.own[1]].values])
        return M, names, RE


def fit_mixed(df: pd.DataFrame, y: str, model: str, des: Design, wmean: float) -> dict:
    from statsmodels.regression.mixed_linear_model import MixedLM
    d = df[df[y].notna()]
    X, names, RE = des.matrix(d, model)
    sw = np.sqrt(d.minutes.values / wmean)
    t0 = time.time()
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter("always")
        md = MixedLM(d[y].values * sw, X * sw[:, None], groups=d.player_id.values, exog_re=RE * sw[:, None])
        res, err = None, None
        for meth in OPTIMISERS:                       # L-BFGS (the statsmodels default) stalls at a zero variance with
            try:                                      # an infinite REML likelihood here; Powell, then Nelder-Mead
                res = md.fit(reml=True, method=[meth], maxiter=5000)
                if res.converged and np.isfinite(res.llf):
                    break
            except Exception as e:                                   # noqa: BLE001
                err = repr(e)
        if res is None:
            return {"ok": False, "error": err, "model": model, "y": y, "warnings": [str(w.message) for w in wl]}
    warn = sorted(set(str(w.message)[:160] for w in wl if "Convergence" in type(w.message).__name__
                      or "converge" in str(w.message).lower() or "boundary" in str(w.message).lower()))
    k = len(names)
    fe = pd.Series(np.asarray(res.fe_params), index=names)
    cov = pd.DataFrame(np.asarray(res.cov_params())[:k, :k], index=names, columns=names)
    try:
        re = {g: np.asarray(v) for g, v in res.random_effects.items()}
    except (ValueError, np.linalg.LinAlgError):            # singular covariance: random effects predicted as 0
        re = {}
    return {"ok": True, "model": model, "y": y, "names": names, "fe": fe, "fe_cov": cov, "llf": float(res.llf),
            "optimiser": meth,
            "cov_re": np.asarray(res.cov_re), "scale": float(res.scale), "re": re,
            "converged": bool(res.converged and np.isfinite(res.llf)),
            "warnings": warn, "seconds": round(time.time() - t0, 1), "n": int(len(d)),
            "bse_re": np.asarray(getattr(res, "bse_re", np.full(1, np.nan)))}


def predict(fit: dict, df: pd.DataFrame, des: Design) -> np.ndarray:
    X, names, RE = des.matrix(df, fit["model"])
    assert names == fit["names"]
    p = X @ fit["fe"].values
    q = RE.shape[1]
    U = np.array([fit["re"].get(g, np.zeros(q))[:q] if g in fit["re"] else np.zeros(q) for g in df.player_id.values])
    return p + (RE * U).sum(1)


def wrmse(y, p, w) -> float:
    ok = ~np.isnan(y)
    return float(np.sqrt(np.sum(w[ok] * (y[ok] - p[ok]) ** 2) / np.sum(w[ok])))


# --------------------------------------------------------------------------------------------------- CV
def _cv_job(args):
    import xg_model
    y, k = args
    U = load_units()
    dev = U[U.season.isin(DEV)].reset_index(drop=True)
    folds = xg_model.make_folds(dev.match_id, k=5, seed=SEED_FOLDS)
    fold = dev.match_id.map(folds).values
    tr, te = dev[fold != k], dev[fold == k]
    des = Design(tr, added_features())
    wmean = tr.minutes.mean()
    msgs = []
    for m in ("M0", "M1", "M2"):
        f = CV_DIR / f"{y}_{m}_fold{k}.json"
        if f.exists():
            continue
        r = fit_mixed(tr, y, m, des, wmean)
        rec = {"y": y, "model": m, "fold": k, "ok": r["ok"]}
        if r["ok"]:
            p = predict(r, te, des)
            rec.update({"rmse": wrmse(te[y].values, p, te.minutes.values), "converged": r["converged"],
                        "warnings": r["warnings"], "seconds": r["seconds"], "n_train": r["n"],
                        "n_test": int(te[y].notna().sum()), "cov_re": r["cov_re"].tolist(),
                        "optimiser": r["optimiser"]})
        else:
            rec.update({"error": r["error"], "warnings": r.get("warnings", [])})
        f.write_text(json.dumps(rec, indent=1), encoding="utf-8")
        msgs.append(f"{y} {m} fold {k}: " + (f"RMSE {rec['rmse']:.5f} conv {rec['converged']} ({rec['seconds']}s)"
                                             if r["ok"] else f"FAILED {rec['error'][:120]}"))
    return msgs


def stage_cv(workers=5):
    from concurrent.futures import ProcessPoolExecutor
    CV_DIR.mkdir(parents=True, exist_ok=True)
    jobs = [(y, k) for y in OUTCOMES for k in range(5)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for msgs in pool.map(_cv_job, jobs):
            for m in msgs:
                log(m)
    log("keep rule: " + chr(10) + keep_table()[["y", "kept", "M1_beats_M0_all_folds", "M2_beats_M1_all_folds"]].to_string())


def keep_table() -> pd.DataFrame:
    rows = [json.loads(f.read_text()) for f in sorted(CV_DIR.glob("*.json"))]
    cv = pd.DataFrame(rows)
    out = []
    for y in OUTCOMES:
        g = cv[cv.y == y]
        r = {m: g[g.model == m].sort_values("fold") for m in ("M0", "M1", "M2")}
        ok = {m: len(r[m]) == 5 and r[m].ok.all() and r[m].get("converged", pd.Series([True] * 5)).fillna(False).all()
              for m in r}
        def beats(a, b):
            return ok[a] and ok[b] and bool((r[a].rmse.values < r[b].rmse.values).all())
        kept = "M0"
        m1 = beats("M1", "M0")
        m2 = m1 and beats("M2", "M1")
        if m1:
            kept = "M2" if m2 else "M1"
        out.append({"y": y, "kept": kept, "M1_beats_M0_all_folds": m1, "M2_beats_M1_all_folds": m2,
                    **{f"{m}_fold{k}": (float(r[m].rmse.values[k]) if ok[m] or (len(r[m]) > k and r[m].ok.values[k]) else np.nan)
                       for m in ("M0", "M1", "M2") for k in range(5)},
                    "M0_converged": ok["M0"], "M1_converged": ok["M1"], "M2_converged": ok["M2"]})
    kt = pd.DataFrame(out)
    kt.to_csv(OUT / "cv_keep_table.csv", index=False)
    return kt


def kept_models() -> dict:
    kt = pd.read_csv(OUT / "cv_keep_table.csv")
    return dict(zip(kt.y, kt.kept))


# ------------------------------------------------------------------------------------------- full fits
class _Unpickler(pickle.Unpickler):
    def find_class(self, module, name):                 # fits written when this file ran as __main__
        if module in ("__main__", "__mp_main__"):
            module = "system_fit_model"
        return super().find_class(module, name)


def load_fit(path: Path) -> dict:
    import io
    return _Unpickler(io.BytesIO(Path(path).read_bytes())).load()


def dev_fit(y, m, U=None, own=OWN, tag=""):
    FIT_DIR.mkdir(parents=True, exist_ok=True)
    f = FIT_DIR / f"{y}_{m}{tag}.pkl"
    if f.exists():
        return load_fit(f)
    U = load_units() if U is None else U
    dev = U[U.season.isin(DEV)].reset_index(drop=True)
    des = Design(dev, added_features(), own=own)
    r = fit_mixed(dev, y, m, des, dev.minutes.mean())
    r["design"] = des
    f.write_bytes(pickle.dumps(r))
    log(f"full fit {y} {m}{tag}: ok {r['ok']} conv {r.get('converged')} ({r.get('seconds')}s)")
    return r


def _full_job(args):
    y, m = args
    r = dev_fit(y, m)
    return y, m, r.get("ok"), r.get("converged")


def stage_full(workers=5):
    from concurrent.futures import ProcessPoolExecutor
    jobs = [(y, m) for m in ("M2", "M1", "M0") for y in OUTCOMES]          # slow M2 first
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for y, m, ok, conv in pool.map(_full_job, jobs):
            log(f"full fit {y} {m}: ok {ok} converged {conv}")
    stage_slopes()


def stage_slopes():
    """Random-slope variances of M2 (all development data) with approximate 95% Wald intervals (statsmodels bse_re,
    truncated at 0) and a REML likelihood-ratio test of M2 vs M1 (same fixed effects; 5 extra covariance parameters,
    p from chi-square(5), conservative near the boundary)."""
    from scipy.stats import chi2
    rows = []
    for y in OUTCOMES:
        m2, m1 = dev_fit(y, "M2"), dev_fit(y, "M1")
        if not m2.get("ok"):
            rows.append({"y": y, "M2_ok": False})
            continue
        lr = 2 * (m2["llf"] - m1["llf"])
        for j, ix, name in [(1, 2, "own axis1 (possession vs direct)"), (2, 5, "own axis2 (defensive height)")]:
            v = float(m2["cov_re"][j, j])
            se = float(m2["bse_re"][ix]) if len(m2["bse_re"]) > ix else np.nan
            rows.append({"y": y, "slope": name, "variance": v, "sd": np.sqrt(max(v, 0)), "lo95": max(0.0, v - 1.96 * se),
                         "hi95": v + 1.96 * se, "intercept_variance": float(m2["cov_re"][0, 0]),
                         "converged": m2["converged"], "lr_M2_vs_M1": lr, "p_lr_chi2_5": float(chi2.sf(max(lr, 0), 5))})
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "random_slope_variances.csv", index=False)
    log("slopes:" + chr(10) + t.to_string())


# --------------------------------------------------------------------------------------------- the test
def score_rows(test: pd.DataFrame, dev: pd.DataFrame, kept: dict, U: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for y in OUTCOMES:
        fk, f0 = dev_fit(y, kept[y], U), dev_fit(y, "M0", U)
        t = test[test[y].notna()]
        w = t.minutes.values
        pk, p0 = predict(fk, t, fk["design"]), predict(f0, t, f0["design"])
        d = dev[dev[y].notna()]
        base = (d[y] * d.minutes).groupby(d.player_id).sum() / d.minutes.groupby(d.player_id).sum()
        pb = t.player_id.map(base).values.astype(float)
        has = ~np.isnan(pb)
        rows.append({"y": y, "kept": kept[y], "n": int(len(t)), "players": int(t.player_id.nunique()),
                     "rmse_kept": wrmse(t[y].values, pk, w), "rmse_M0": wrmse(t[y].values, p0, w),
                     "n_with_dev_baseline": int(has.sum()),
                     "rmse_kept_on_baseline_rows": wrmse(t[y].values[has], pk[has], w[has]),
                     "rmse_player_dev_per90": wrmse(t[y].values[has], pb[has], w[has])})
    return pd.DataFrame(rows)


def dry_run_test():
    """The test's scoring code on development rows only (no 2026-27 outcome is read): checks it runs end to end."""
    U = load_units()
    dev = U[U.season.isin(DEV)]
    r = score_rows(dev.sample(500, random_state=0), dev, kept_models(), U)
    log("dry run (development rows, in-sample, not a test):" + chr(10) + r.round(4).to_string())


def stage_test():
    import system_fit_guard as guard
    U = load_units()
    kept = kept_models()

    def run():
        res = score_rows(U[U.season == TEST].reset_index(drop=True), U[U.season.isin(DEV)], kept, U)
        res.to_csv(OUT / "test_2026_27.csv", index=False)
        return res.to_dict(orient="records")

    out = guard.score_test_once("development_kept_model_test", run)
    log(pd.DataFrame(out).round(5).to_string())


# ------------------------------------------------------------------------------------------- fit scores
def team_styles(U: pd.DataFrame) -> pd.DataFrame:
    """Each 2026-27 team's latest pre-match style rating (before its most recent match up to round 10), plus the
    latest pre-match values of any added team feature (from the frame: the team's latest match)."""
    pre = pd.read_parquet(sf.cl.OUT / "style_ratings_prematch.parquet")
    pre = pre[pre.season == TEST]
    last = pre.sort_values(["date", "match_id"]).groupby("team_id").tail(1)[["team_id", "team", "match_id"]]
    out = last.copy()
    for i in range(1, 6):
        a = pre[pre.metric == f"axis{i}"][["team_id", "match_id", "a_mean"]]
        out = out.merge(a.rename(columns={"a_mean": f"own_axis{i}_lpo"}), on=["team_id", "match_id"], how="left")
    team_feats = [a for a in added_features() if a.startswith("own_")]
    if team_feats:
        fr = pd.read_parquet(OUT / "player_match_frame.parquet")
        fr = fr[fr.season == TEST].sort_values(["date", "match_id"])
        tv = fr.groupby("team_id").tail(1)[["team_id"] + team_feats]    # team-level part (LPO differences are tiny)
        out = out.merge(tv, on="team_id", how="left")
    assert len(out) == 20, len(out)
    return out.sort_values("team").reset_index(drop=True)


def players_for_scores(U: pd.DataFrame) -> pd.DataFrame:
    """Every outfield player with a roles-v1 unit: the latest unit (2026-27 if any, else 2025-26, else 2024-25)."""
    sm = pd.read_parquet(sf.ROOT / "data" / "roles" / "season_memberships.parquet")
    dev_u = sm[sm.season.isin(DEV)]
    sm["depth"] = (sm.onball_mean_x - dev_u.onball_mean_x.mean()) / dev_u.onball_mean_x.std()
    sm = sm.sort_values(["season", "minutes"]).groupby("player_id").tail(1)
    sm["player_id"] = sm.player_id.astype("int64")
    return sm[["player_id", "player_name", "team", "team_id", "season", "role", "depth", "minutes"]].reset_index(drop=True)


def fit_score_matrix(fit: dict, P: pd.DataFrame, T: pd.DataFrame) -> np.ndarray:
    """players x teams: prediction in T's system minus the prediction at league-average style (own axes 0 and added
    team features at their development mean); everything else held fixed, so only own-style terms remain."""
    des = fit["design"]
    nP, nT = len(P), len(T)
    base = pd.DataFrame({"role": np.repeat(P.role.values, nT), "depth": np.repeat(P.depth.values, nT),
                         "home": 0.5, "player_id": np.repeat(P.player_id.values, nT)})
    for c in OPP:
        base[c] = des.mean[c]                     # standardised 0 = development mean
    for c in GS:
        base[c] = des.mean[c]
    for c in des.cont:
        base[c] = des.mean[c]
    for c in des.cat:
        base[c] = des.levels[c][0]
    at = base.copy()
    for c in des.own:
        base[c] = des.mean[c]
        at[c] = np.tile(T[c.replace("_oppinduced", "_lpo")].values if c not in T.columns else T[c].values, nP)
    for c in [a for a in des.added if a.startswith("own_") and a in T.columns]:
        at[c] = np.tile(T[c].values, nP)
    d = predict(fit, at, des) - predict(fit, base, des)
    return d.reshape(nP, nT)


def stage_scores():
    U = load_units()
    kept = kept_models()
    P, T = players_for_scores(U), team_styles(U)
    P.to_parquet(OUT / "fit_score_players.parquet", index=False)
    T.to_parquet(OUT / "fit_score_teams.parquet", index=False)
    rows = []
    for y in OUTCOMES:
        Mk = fit_score_matrix(dev_fit(y, kept[y], U), P, T)
        Mx = fit_score_matrix(dev_fit(y, explore_model(kept[y]), U), P, T)
        for i, p in P.iterrows():
            for j, t in T.iterrows():
                rows.append({"y": y, "model": kept[y], "player_id": p.player_id, "player_name": p.player_name,
                             "player_team": p.team, "role": int(p.role), "team": t.team, "team_id": t.team_id,
                             "fit_kept": Mk[i, j], "explore_model": explore_model(kept[y]), "fit": Mx[i, j]})
    pd.DataFrame(rows).to_parquet(OUT / "fit_scores_point.parquet", index=False)
    log(f"fit scores: {len(P)} players x {len(T)} teams x {len(OUTCOMES)} outcomes")


def explore_model(kept: str) -> str:
    """The model behind the reported fit scores: the kept model, or M1 (labelled EXPLORATORY, not kept) when the
    keep rule keeps M0, whose fit scores are identically 0 (it has no own-team style terms)."""
    return "M1" if kept == "M0" else kept


def _boot_one(b):
    f = BOOT_DIR / f"boot_{b:03d}.npz"
    if f.exists():
        return b, 0.0
    t0 = time.time()
    y = "y1_rating_p90"
    U = load_units()
    dev = U[U.season.isin(DEV)].reset_index(drop=True)
    kept = explore_model(kept_models()[y])
    mids = np.array(sorted(dev.match_id.unique()))
    rng = np.random.default_rng(SEED_BOOT + b)
    draw = rng.choice(mids, size=len(mids), replace=True)
    parts = []
    by = {m: g for m, g in dev.groupby("match_id")}
    for k, m in enumerate(draw):
        parts.append(by[m])
    d = pd.concat(parts, ignore_index=True)
    des = Design(d, added_features())
    r = fit_mixed(d, y, kept, des, d.minutes.mean())
    P = pd.read_parquet(OUT / "fit_score_players.parquet")
    T = pd.read_parquet(OUT / "fit_score_teams.parquet")
    if not r["ok"]:
        np.savez(f, fit=np.full((len(P), len(T)), np.nan), converged=False)
        return b, time.time() - t0
    r["design"] = des
    M = fit_score_matrix(r, P, T)
    np.savez(f, fit=M, converged=r["converged"], fe=r["fe"].values)
    return b, time.time() - t0


def stage_boot(workers=5):
    from concurrent.futures import ProcessPoolExecutor
    BOOT_DIR.mkdir(parents=True, exist_ok=True)
    todo = [b for b in range(N_BOOT) if not (BOOT_DIR / f"boot_{b:03d}.npz").exists()]
    log(f"bootstrap: {len(todo)} of {N_BOOT} to do")
    t0, n = time.time(), 0
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for b, sec in pool.map(_boot_one, todo):
            n += 1
            if n % 20 == 0 or n == len(todo):
                summarise_boot()
                log(f"  {n}/{len(todo)} ({(time.time() - t0) / 60:.1f} min)")


def summarise_boot():
    fs = sorted(BOOT_DIR.glob("boot_*.npz"))
    A = np.stack([np.load(f)["fit"] for f in fs])
    conv = np.array([bool(np.load(f)["converged"]) for f in fs])
    lo, hi = np.nanpercentile(A, 5, axis=0), np.nanpercentile(A, 95, axis=0)
    pt = pd.read_parquet(OUT / "fit_scores_point.parquet")
    pt = pt[pt.y == "y1_rating_p90"].reset_index(drop=True)
    P = pd.read_parquet(OUT / "fit_score_players.parquet")
    T = pd.read_parquet(OUT / "fit_score_teams.parquet")
    ii = pt.player_id.map({p: i for i, p in enumerate(P.player_id)}).values
    jj = pt.team_id.map({t: j for j, t in enumerate(T.team_id)}).values
    pt["lo90"], pt["hi90"] = lo[ii, jj], hi[ii, jj]
    pt["n_boot"], pt["n_boot_converged"] = len(fs), int(conv.sum())
    pt["kept_lo90"] = pt["kept_hi90"] = pt.fit_kept      # M0: identically 0 in every resample (no own-style terms)
    pt.to_parquet(OUT / "fit_scores_outcome1.parquet", index=False)
    return pt


# ------------------------------------------------------------------------------------- identification
def slope_table(fit: dict) -> pd.DataFrame:
    """Role-specific own-axis slopes (own + role x own) and depth x own slopes, with 95% Wald intervals."""
    fe, cov = fit["fe"], fit["fe_cov"]
    own = fit["design"].own
    rows = []
    for o in own:
        ax = int(o.split("_")[1][-1])
        for r in ROLES:
            v = pd.Series(0.0, index=fe.index)
            v[o] = 1.0
            if r > 1:
                v[f"role{r}:{o}"] = 1.0
            est = float(v @ fe)
            se = float(np.sqrt(v @ cov @ v))
            rows.append({"term": f"role {r} x axis{ax}", "role": r, "axis": ax, "estimate": est, "lo95": est - 1.96 * se,
                         "hi95": est + 1.96 * se})
        est, se = float(fe[f"depth:{o}"]), float(np.sqrt(cov.loc[f"depth:{o}", f"depth:{o}"]))
        rows.append({"term": f"depth x axis{ax}", "role": None, "axis": ax, "estimate": est, "lo95": est - 1.96 * se,
                     "hi95": est + 1.96 * se})
    return pd.DataFrame(rows)


def stage_ident():
    U = load_units()
    y = "y1_rating_p90"
    kept = kept_models()[y]
    m = kept if kept != "M0" else "M1"          # M0 has no own-style slopes: the check is run on M1 and labelled so
    main = dev_fit(y, m, U)
    alt = dev_fit(y, m, U, own=OWN_ID, tag="_oppinduced")
    a, b = slope_table(main), slope_table(alt)
    t = a.merge(b, on=["term", "role", "axis"], suffixes=("_main", "_oppinduced"))
    t["same_sign"] = np.sign(t.estimate_main) == np.sign(t.estimate_oppinduced)
    t["model"] = m + ("" if kept != "M0" else " (M0 kept; check run on M1 for information)")
    t.to_csv(OUT / "identification_check.csv", index=False)
    log(f"identification: {int(t.same_sign.sum())}/{len(t)} slopes keep their sign")


# ----------------------------------------------------------------------------------------------- settings
def stage_settings():
    import hashlib
    import pv_v11 as pv
    body = json.loads(reg.CFG.read_text(encoding="utf-8"))
    s = {"version": "system-fit-v1", "registration_sha256": reg.verify(),
         "amendment_1_sha256": body.get("amendment_1_sha256"), "added_features": added_features(),
         "kept": kept_models(), "folds": {"function": "xg_model.make_folds", "k": 5, "seed": SEED_FOLDS},
         "bootstrap": {"n": N_BOOT, "seed": SEED_BOOT, "unit": "development match", "outcome": "y1_rating_p90"},
         "weights": "minutes / mean development minutes, as variance weights (rows scaled by sqrt(w))",
         "created": time.strftime("%Y-%m-%d %H:%M:%S")}
    (OUT / "settings.json").write_text(json.dumps(s, indent=1), encoding="utf-8")
    files = sorted(p for p in OUT.rglob("*") if p.is_file() and p.suffix in (".parquet", ".csv", ".json", ".pkl", ".npz")
                   and p.name not in ("output_hashes.json",) and "lpo_check" not in p.parts)
    rec = {p.relative_to(sf.ROOT).as_posix(): pv.sha_file(p) for p in files}
    out = {"files": rec, "manifest_sha256": hashlib.sha256(json.dumps(rec, sort_keys=True).encode()).hexdigest()}
    (OUT / "output_hashes.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    log(f"settings written; {len(rec)} output files hashed; manifest {out['manifest_sha256']}")


if __name__ == "__main__":
    st = sys.argv[1] if len(sys.argv) > 1 else ""
    if st == "boot":
        stage_boot(int(sys.argv[2]) if len(sys.argv) > 2 else 5)
    else:
        {"cv": stage_cv, "full": stage_full, "slopes": stage_slopes, "dryrun": dry_run_test, "test": stage_test, "scores": stage_scores, "ident": stage_ident,
         "settings": stage_settings, "keep": lambda: print(keep_table().to_string())}.get(st, lambda: print(__doc__))()
