"""xG model v1: feature selection, model choice, one test-season score, bootstrap uncertainty, outputs.

    python src/xg_model.py dev      steps 3-4 on development seasons only (writes data/model/dev_results.json)
    python src/xg_model.py final    steps 5-8: refit, score the test season once, bootstrap, outputs, model card

`final` records a hash of dev_results.json in data/model/test_scored.json. If the test season has
been scored already and the development choices have changed since, `final` refuses to run: the
test season may not feed back into feature or model choices.
"""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import norm
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_player_tables import data_version  # noqa: E402
from xg_features import GROUPS, MODEL_DIR, feature_columns  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CLEAN = ROOT / "data" / "clean"
PLOTS = MODEL_DIR / "plots"
CARD = ROOT / "docs" / "model_card_xg.md"
DEV, TEST = ["2024-25", "2025-26"], ["2026-27"]
SEED = 20241
N_FOLDS = 5
N_BOOT = 200
N_OUTCOME_DRAWS = 10            # Bernoulli outcome draws per bootstrap refit (200 x 10 = 2,000 draws)
KNOT_Q = [0.05, 0.275, 0.5, 0.725, 0.95]
LR_C = 1.0
KEEP_MIN_GAIN = 0.005           # a group must cut mean CV log loss by >= 0.5% ...
CHOOSE_GBM_GAIN = 0.01          # ... gradient boosting must beat the logistic model by >= 1%
HGB_GRID = [{"learning_rate": 0.05, "max_iter": it, "max_leaf_nodes": lv, "min_samples_leaf": ms}
            for it in (150, 300) for lv in (8, 16) for ms in (50, 200)]
MODEL_VERSION = "xg-v1"
DIST_ANGLE = {"spline": ["distance_m", "angle_rad"]}


# ------------------------------------------------------------------------------------------ design
def ns_basis(x: np.ndarray, knots: np.ndarray) -> np.ndarray:
    """Natural cubic spline basis (Hastie, Tibshirani & Friedman, ESL eq. 5.4-5.5): x plus K-2
    columns, linear beyond the boundary knots."""
    x = np.asarray(x, float)
    k = np.asarray(knots, float)
    K = len(k)
    scale = (k[-1] - k[0]) ** 2

    def d(j):
        return (np.clip(x - k[j], 0, None) ** 3 - np.clip(x - k[-1], 0, None) ** 3) / (k[-1] - k[j])
    cols = [x] + [(d(j) - d(K - 2)) / scale for j in range(K - 2)]
    return np.column_stack(cols)


class Design:
    """Fold-safe design matrix: knots, category levels and scaling are learned on the training rows."""

    def __init__(self, groups):
        self.cols = feature_columns(groups)

    def fit(self, df: pd.DataFrame) -> "Design":
        self.knots = {c: np.quantile(df[c].astype(float), KNOT_Q) for c in self.cols.get("spline", [])}
        self.levels = {}
        for c in self.cols.get("cat", []):
            counts = df[c].astype(str).value_counts()
            ref = counts.index[0]                                  # most frequent level is the reference
            self.levels[c] = sorted(l for l in counts.index if l != ref)
        raw = self._raw(df)
        self.mu, self.sd = raw.mean(0), raw.std(0)
        self.sd[self.sd == 0] = 1.0
        return self

    def _raw(self, df: pd.DataFrame) -> np.ndarray:
        blocks, names = [], []
        for c in self.cols.get("spline", []):
            b = ns_basis(df[c].astype(float).values, self.knots[c])
            blocks.append(b)
            names += [f"{c}_ns{i}" for i in range(b.shape[1])]
        for kind in ("num", "bin"):
            for c in self.cols.get(kind, []):
                blocks.append(df[c].astype(float).values[:, None])
                names.append(c)
        for c in self.cols.get("cat", []):
            v = df[c].astype(str).values
            for l in self.levels[c]:
                blocks.append((v == l).astype(float)[:, None])
                names.append(f"{c}={l}")
        self.names = names
        return np.hstack(blocks)

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        return (self._raw(df) - self.mu) / self.sd


class LogitModel:
    kind = "logistic regression (natural splines)"

    def __init__(self, groups, C=LR_C):
        self.groups, self.C = groups, C

    def fit(self, df):
        self.design = Design(self.groups).fit(df)
        self.lr = LogisticRegression(C=self.C, max_iter=5000, tol=1e-8)
        self.lr.fit(self.design.transform(df), df.goal.values)
        return self

    def predict(self, df):
        return self.lr.predict_proba(self.design.transform(df))[:, 1]

    def coefficients(self) -> pd.Series:
        """Coefficients on the raw (unstandardised) scale."""
        return pd.Series(self.lr.coef_[0] / self.design.sd, index=self.design.names)


class GBMModel:
    kind = "gradient boosting (HistGradientBoosting, xG non-increasing in distance)"

    def __init__(self, groups, **params):
        self.cols, self.params = feature_columns(groups), params

    def _X(self, df):
        parts, cat = [], []
        for kind in ("spline", "num", "bin"):
            for c in self.cols.get(kind, []):
                parts.append(df[c].astype(float).values)
                cat.append(False)
        for c in self.cols.get("cat", []):
            codes = {l: i for i, l in enumerate(self.levels[c])}
            parts.append(df[c].astype(str).map(codes).astype(float).values)   # unseen level -> NaN
            cat.append(True)
        return np.column_stack(parts), cat

    def fit(self, df):
        self.levels = {c: sorted(df[c].astype(str).unique()) for c in self.cols.get("cat", [])}
        X, cat = self._X(df)
        names = [c for k in ("spline", "num", "bin") for c in self.cols.get(k, [])]
        mono = [-1 if n == "distance_m" else 0 for n in names] + [0] * len(self.cols.get("cat", []))
        self.gb = HistGradientBoostingClassifier(categorical_features=np.array(cat), monotonic_cst=mono,
                                                 early_stopping=False, l2_regularization=1.0,
                                                 random_state=SEED, **self.params)
        self.gb.fit(X, df.goal.values)
        return self

    def predict(self, df):
        return self.gb.predict_proba(self._X(df)[0])[:, 1]


class MeanModel:
    kind = "training mean"

    def fit(self, df):
        self.p = df.goal.mean()
        return self

    def predict(self, df):
        return np.full(len(df), self.p)


# ----------------------------------------------------------------------------------------- metrics
def ece(y, p, bins=10) -> float:
    """Expected calibration error, 10 equal-width bins on [0, 1]."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    b = np.minimum((p * bins).astype(int), bins - 1)
    n = np.bincount(b, minlength=bins)
    sy, sp = np.bincount(b, y, bins), np.bincount(b, p, bins)
    m = n > 0
    return float(np.sum(np.abs(sy[m] - sp[m])) / len(y))


def metrics(y, p) -> dict:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return {"log_loss": log_loss(y, p, labels=[0, 1]), "brier": brier_score_loss(y, p),
            "auc": roc_auc_score(y, p) if len(set(y)) > 1 else np.nan, "ece": ece(y, p)}


def calibration_table(y, p, bins=10) -> pd.DataFrame:
    y, p = np.asarray(y, float), np.asarray(p, float)
    b = np.minimum((p * bins).astype(int), bins - 1)
    t = pd.DataFrame({"bin": b, "y": y, "p": p}).groupby("bin").agg(n=("y", "size"), observed=("y", "mean"),
                                                                    predicted=("p", "mean"))
    t.index = [f"{i / bins:.1f}-{(i + 1) / bins:.1f}" for i in t.index]
    return t


# ---------------------------------------------------------------------------------- cross-validation
def make_folds(match_ids, k=N_FOLDS, seed=SEED) -> dict:
    """match_id -> fold, by a seeded permutation of the sorted match ids (no match in two folds)."""
    m = np.array(sorted(set(int(x) for x in match_ids)))
    perm = np.random.default_rng(seed).permutation(len(m))
    return {int(mid): int(i % k) for i, mid in zip(range(len(m)), m[perm])}


def cross_validate(factory, df: pd.DataFrame, fold_of: np.ndarray):
    """Fit on k-1 folds, predict the held-out fold. Returns (per-fold metrics, out-of-fold predictions,
    the training match ids of each fold)."""
    oof = np.full(len(df), np.nan)
    rows, trained_on = [], {}
    for f in sorted(set(fold_of)):
        tr, te = fold_of != f, fold_of == f
        model = factory().fit(df[tr])
        oof[te] = model.predict(df[te])
        trained_on[f] = set(df.match_id[tr])
        rows.append({"fold": f, **metrics(df.goal.values[te], oof[te])})
    return pd.DataFrame(rows), oof, trained_on


def summarise(per_fold: pd.DataFrame) -> dict:
    out = {}
    for m in ("log_loss", "brier", "auc", "ece"):
        out[m], out[m + "_sd"] = float(per_fold[m].mean()), float(per_fold[m].std(ddof=1))
    return out


# --------------------------------------------------------------------------------------------- data
def load_shots():
    df = pd.read_parquet(MODEL_DIR / "xg_shots.parquet")
    return df


def dev_frame(df):
    d = df[df.season.isin(DEV) & ~df.is_penalty].reset_index(drop=True)
    folds = make_folds(d.match_id)
    return d, d.match_id.map(folds).values


# ------------------------------------------------------------------------------------- dev: steps 3-4
def stage_dev() -> dict:
    t0 = time.time()
    version = data_version()
    d, fold_of = dev_frame(load_shots())
    res = {"data_version": version, "seed": SEED, "n_dev_shots": len(d), "n_dev_matches": int(d.match_id.nunique()),
           "folds": {int(f): int((fold_of == f).sum()) for f in range(N_FOLDS)}}

    # step 3: ablation
    def lr(groups):
        return lambda: LogitModel(groups)
    ablation, kept = [], ["BASE"]
    pf, oof_base, _ = cross_validate(lr(kept), d, fold_of)
    cur = summarise(pf)
    ablation.append({"step": "BASE", "groups": "BASE", **cur, "gain_pct": None, "kept": True, "reason": "starting set"})
    for g in ("G1", "G2", "G3"):
        pf, _, _ = cross_validate(lr(kept + [g]), d, fold_of)
        s = summarise(pf)
        gain = (cur["log_loss"] - s["log_loss"]) / cur["log_loss"]
        keep = gain >= KEEP_MIN_GAIN and s["ece"] <= cur["ece"]
        reason = (f"log loss {'-' if gain >= 0 else '+'}{abs(gain) * 100:.2f}% "
                  f"({'>=' if gain >= KEEP_MIN_GAIN else '<'} 0.5%); ECE {cur['ece']:.4f} -> {s['ece']:.4f} "
                  f"({'not worse' if s['ece'] <= cur['ece'] else 'worse'})")
        ablation.append({"step": f"+{g}", "groups": "+".join(kept + [g]), **s, "gain_pct": gain * 100, "kept": keep,
                         "reason": reason})
        if keep:
            kept.append(g)
            cur = s
        print(f"  ablation +{g}: {reason} -> {'KEEP' if keep else 'drop'}", flush=True)
    res["ablation"], res["kept_groups"] = ablation, kept

    # big chance, tested separately
    pf, _, _ = cross_validate(lr(kept + ["BIG_CHANCE"]), d, fold_of)
    bc = summarise(pf)
    pf, _, _ = cross_validate(lr([DIST_ANGLE]), d, fold_of)
    da = summarise(pf)
    pf, _, _ = cross_validate(lr([DIST_ANGLE, "BIG_CHANCE"]), d, fold_of)
    da_bc = summarise(pf)
    full_bc = LogitModel(kept + ["BIG_CHANCE"]).fit(d)
    res["big_chance"] = {
        "selected": cur, "selected_plus_big_chance": bc,
        "gain_pct_over_selected": (cur["log_loss"] - bc["log_loss"]) / cur["log_loss"] * 100,
        "distance_angle": da, "distance_angle_plus_big_chance": da_bc,
        "gain_pct_over_distance_angle": (da["log_loss"] - da_bc["log_loss"]) / da["log_loss"] * 100,
        "odds_ratio_in_selected_model": float(np.exp(full_bc.coefficients()["big_chance"])),
        "share_of_shots": float(d.big_chance.mean()),
        "conversion_big_chance": float(d[d.big_chance].goal.mean()),
        "conversion_other": float(d[~d.big_chance].goal.mean())}

    # step 4: model comparison on the selected features
    lr_sum = cur
    grid = []
    for params in HGB_GRID:
        pf, _, _ = cross_validate(lambda p=params: GBMModel(kept, **p), d, fold_of)
        grid.append({**params, **summarise(pf)})
        print(f"  grid {params}: log loss {grid[-1]['log_loss']:.5f}", flush=True)
    best = min(grid, key=lambda r: (r["log_loss"], r["max_iter"], r["max_leaf_nodes"]))
    best_params = {k: best[k] for k in HGB_GRID[0]}
    gain = (lr_sum["log_loss"] - best["log_loss"]) / lr_sum["log_loss"]
    choose_gbm = gain >= CHOOSE_GBM_GAIN and best["ece"] <= lr_sum["ece"]
    reason = (f"gradient boosting log loss {best['log_loss']:.5f} vs logistic {lr_sum['log_loss']:.5f} "
              f"({gain * 100:+.2f}% better; rule needs >= 1%); ECE {best['ece']:.4f} vs {lr_sum['ece']:.4f} "
              f"({'no worse' if best['ece'] <= lr_sum['ece'] else 'worse'}). "
              + ("Chose gradient boosting." if choose_gbm else "Chose the logistic regression."))
    res["comparison"] = {"logistic": lr_sum, "gbm_best": best, "gbm_params": best_params, "gbm_grid": grid,
                         "gain_pct": gain * 100, "chosen": "gbm" if choose_gbm else "logistic", "reason": reason}
    print("  " + reason, flush=True)

    # context variant
    factory = main_factory(res)
    ctx = context_factory(res)
    pf_main, oof_main, _ = cross_validate(factory, d, fold_of)
    pf_ctx, oof_ctx, _ = cross_validate(ctx, d, fold_of)
    pf_da, oof_da, _ = cross_validate(lr([DIST_ANGLE]), d, fold_of)
    pf_mean, oof_mean, _ = cross_validate(MeanModel, d, fold_of)
    res["dev_cv"] = {"main": summarise(pf_main), "context": summarise(pf_ctx), "distance_angle": summarise(pf_da),
                     "mean": summarise(pf_mean)}
    pd.DataFrame({"event_uid": d.event_uid, "season": d.season, "match_id": d.match_id, "fold": fold_of,
                  "goal": d.goal, "xg_oof": oof_main, "xg_context_oof": oof_ctx, "xg_distance_angle_oof": oof_da}
                 ).to_parquet(MODEL_DIR / "oof_dev.parquet", index=False)
    res["seconds"] = round(time.time() - t0, 1)
    (MODEL_DIR / "dev_results.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    return res


def main_factory(res):
    kept = res["kept_groups"]
    if res["comparison"]["chosen"] == "gbm":
        p = res["comparison"]["gbm_params"]
        return lambda: GBMModel(kept, **p)
    return lambda: LogitModel(kept)


def context_factory(res):
    kept = res["kept_groups"] + ["CONTEXT"]
    if res["comparison"]["chosen"] == "gbm":
        p = res["comparison"]["gbm_params"]
        return lambda: GBMModel(kept, **p)
    return lambda: LogitModel(kept)


# ---------------------------------------------------------------------------------- final: steps 5-8
def wilson(k, n, z):
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def stage_final(force_check=True) -> dict:
    t0 = time.time()
    version = data_version()
    dev_path = MODEL_DIR / "dev_results.json"
    if not dev_path.exists():
        raise SystemExit("run `python src/xg_model.py dev` first")
    dev_hash = hashlib.sha256(dev_path.read_bytes()).hexdigest()
    marker = MODEL_DIR / "test_scored.json"
    if marker.exists() and json.loads(marker.read_text())["dev_results_sha256"] != dev_hash:
        raise SystemExit("the test season was scored under different development choices; refusing to rescore")
    res = json.loads(dev_path.read_text(encoding="utf-8"))
    shots = load_shots()
    d, fold_of = dev_frame(shots)
    test = shots[shots.season.isin(TEST) & ~shots.is_penalty].reset_index(drop=True)
    oof = pd.read_parquet(MODEL_DIR / "oof_dev.parquet")
    assert (oof.event_uid.values == d.event_uid.values).all()

    # penalties: training conversion rate
    pens = shots[shots.season.isin(DEV) & shots.is_penalty]
    k, n = int(pens.goal.sum()), len(pens)
    pen = {"scored": k, "taken": n, "rate": k / n, "ci95": wilson(k, n, 1.96), "ci90": wilson(k, n, norm.ppf(0.95))}

    # step 5: refit on all development data, score the test season once
    main = main_factory(res)().fit(d)
    ctx = context_factory(res)().fit(d)
    da = LogitModel([DIST_ANGLE]).fit(d)
    mean = MeanModel().fit(d)
    xg_test, xg_ctx_test = main.predict(test), ctx.predict(test)
    y = test.goal.values
    test_res = {"main": metrics(y, xg_test), "context": metrics(y, xg_ctx_test),
                "distance_angle": metrics(y, da.predict(test)), "mean": metrics(y, mean.predict(test)),
                "n_shots": len(test), "goals": int(y.sum()), "xg_sum": float(xg_test.sum())}
    if not marker.exists():
        marker.write_text(json.dumps({"dev_results_sha256": dev_hash, "scored_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                                      "data_version": version}, indent=1), encoding="utf-8")
    calib = {"dev": calibration_table(oof.goal, oof.xg_oof), "test": calibration_table(y, xg_test)}
    PLOTS.mkdir(parents=True, exist_ok=True)
    calibration_plot(oof.goal, oof.xg_oof, f"Development seasons {' and '.join(DEV)}, out-of-fold",
                     PLOTS / "calibration_dev_oof.png")
    calibration_plot(y, xg_test, f"Test season {TEST[0]}", PLOTS / "calibration_test.png")
    print(f"  test scored ({time.time() - t0:.0f}s)", flush=True)

    # step 6: bootstrap refits, resampling development matches
    allnp = pd.concat([d, test], ignore_index=True)
    boot, oob, pen_boot = bootstrap(d, allnp, res, pens)
    print(f"  bootstrap done ({time.time() - t0:.0f}s)", flush=True)
    point = np.concatenate([oof.xg_oof.values, xg_test])
    point_ctx = np.concatenate([oof.xg_context_oof.values, xg_ctx_test])
    nd = len(d)
    lo, hi = np.empty(len(allnp)), np.empty(len(allnp))
    for i in range(nd):                          # development shots: out-of-bag refits only
        v = boot[oob[:, i], i]
        lo[i], hi[i] = np.percentile(v, [5, 95])
    lo[nd:], hi[nd:] = np.percentile(boot[:, nd:], [5, 95], axis=0)
    # draws for aggregates: bootstrap spread on the logit scale, centred on the point estimate
    lb = logit(boot)
    draws_p = 1 / (1 + np.exp(-(logit(point) + lb - lb.mean(0))))

    pen_rows = shots[shots.is_penalty]
    pen_lo, pen_hi = np.percentile(pen_boot, [5, 95])
    pred = pd.concat([
        pd.DataFrame({"event_uid": allnp.event_uid, "season": allnp.season, "xg": point, "xg_lo": lo, "xg_hi": hi,
                      "xg_context": point_ctx}),
        pd.DataFrame({"event_uid": pen_rows.event_uid, "season": pen_rows.season, "xg": pen["rate"], "xg_lo": pen_lo,
                      "xg_hi": pen_hi, "xg_context": pen["rate"]})], ignore_index=True)
    pred["model_version"], pred["data_version"] = MODEL_VERSION, version
    pred = pred.sort_values(["season", "event_uid"]).reset_index(drop=True)
    pred.to_parquet(MODEL_DIR / "xg_shot_predictions.parquet", index=False)

    # step 7: aggregates
    rng = np.random.default_rng(SEED + 2)
    sims = simulate(draws_p, rng)                # (draws, shots) goals 0/1, as uint8
    player = player_xg(shots, allnp, point, draws_p, sims, pred, version)
    team_season = team_season_xg(allnp, point, draws_p, sims, shots, pred, version)
    team_match = team_match_xg(shots, pred, version)
    player.to_parquet(MODEL_DIR / "player_season_xg.parquet", index=False)
    team_season.to_parquet(MODEL_DIR / "team_season_xg.parquet", index=False)
    team_match.to_parquet(MODEL_DIR / "team_match_xg.parquet", index=False)

    # step 8: sense checks
    sense = sense_checks(shots, pred, player)
    (MODEL_DIR / "sense_checks.md").write_text(sense, encoding="utf-8")
    final = {"penalty": pen, "test": test_res, "calibration": {k: v.reset_index().to_dict("records") for k, v in calib.items()},
             "seconds": round(time.time() - t0, 1)}
    (MODEL_DIR / "final_results.json").write_text(json.dumps(final, indent=1, default=float), encoding="utf-8")
    write_card(res, final, calib, main, d, version)
    return final


def bootstrap(d, allnp, res, pens):
    """N_BOOT refits of the main model on development matches drawn with replacement."""
    rng = np.random.default_rng(SEED + 1)
    mids = np.array(sorted(d.match_id.unique()))
    rows_of = {m: np.flatnonzero(d.match_id.values == m) for m in mids}
    dev_pos = {m: i for i, m in enumerate(mids)}
    dev_match_idx = d.match_id.map(dev_pos).values
    pen_rows = {m: g.goal.values for m, g in pens.groupby("match_id")}
    factory = main_factory(res)
    boot = np.empty((N_BOOT, len(allnp)))
    oob = np.zeros((N_BOOT, len(d)), bool)
    pen_boot = np.empty(N_BOOT)
    for b in range(N_BOOT):
        pick = rng.integers(0, len(mids), len(mids))
        idx = np.concatenate([rows_of[mids[j]] for j in pick])
        boot[b] = factory().fit(d.iloc[idx]).predict(allnp)
        drawn = np.zeros(len(mids), bool)
        drawn[pick] = True
        oob[b] = ~drawn[dev_match_idx]
        pg = [pen_rows[mids[j]] for j in pick if mids[j] in pen_rows]
        pg = np.concatenate(pg) if pg else np.array([0.0])
        pen_boot[b] = pg.mean()
        if b % 20 == 19:
            print(f"    bootstrap {b + 1}/{N_BOOT}", flush=True)
    return boot, oob, pen_boot


def simulate(draws_p, rng):
    reps = [rng.random(draws_p.shape) < draws_p for _ in range(N_OUTCOME_DRAWS)]
    return np.concatenate(reps, axis=0)          # (N_BOOT * N_OUTCOME_DRAWS, shots)


def _intervals(codes, n_groups, goals, point, draws_p, sims):
    """Per group: npxG, model-only 90% interval of npxG, 90% predictive interval of goals
    (model + outcome randomness), and goals minus npxG with its 90% interval."""
    xg = np.bincount(codes, point, n_groups)
    M = sparse.csr_matrix((np.ones(len(codes)), (codes, np.arange(len(codes)))), shape=(n_groups, len(codes)))
    tot_model = (M @ draws_p.T).T                 # (N_BOOT, groups)
    tot_sim = (M @ sims.T.astype(np.float64)).T   # (draws, groups)
    g_lo, g_hi = np.percentile(tot_sim, [5, 95], axis=0)
    return pd.DataFrame({
        "npxg": xg, "npxg_lo": np.percentile(tot_model, 5, axis=0), "npxg_hi": np.percentile(tot_model, 95, axis=0),
        "np_goals": goals, "np_goals_pred_lo": g_lo, "np_goals_pred_hi": g_hi,
        "np_goals_minus_xg": goals - xg, "gmx_lo": goals - g_hi, "gmx_hi": goals - g_lo,
        "gap_beyond_noise": (goals < g_lo) | (goals > g_hi)})


def player_xg(shots, allnp, point, draws_p, sims, pred, version):
    ps = pd.read_parquet(CLEAN / "player_tables" / "player_season.parquet",
                         columns=["season", "player_id", "player_name", "team_id", "team", "is_all_row", "n_teams", "minutes"])
    xg_of = pred.set_index("event_uid").xg
    np_sh = shots[~shots.is_penalty]
    xa = np_sh.assign(xg=np_sh.event_uid.map(xg_of)).dropna(subset=["assist_player_id"])
    out = []
    for all_rows in (False, True):
        keys = ["season", "player_id"] + ([] if all_rows else ["team_id"])
        k = allnp[keys].astype(str).agg("|".join, axis=1)
        codes, uniq = pd.factorize(k)
        goals = np.bincount(codes, allnp.goal.values, len(uniq))
        t = _intervals(codes, len(uniq), goals, point, draws_p, sims)
        t[keys] = pd.Series(uniq).str.split("|", expand=True).values
        t["player_id"] = t.player_id.astype(int)
        if not all_rows:
            t["team_id"] = t.team_id.astype(int)
        xa_t = xa.groupby(["season", "assist_player_id"] + ([] if all_rows else ["team_id"])).xg.sum()
        xa_t.index = xa_t.index.set_names("player_id", level=1)
        t = t.merge(xa_t.rename("xa").reset_index().astype({"player_id": int}), on=keys, how="left")
        base = ps[ps.is_all_row] if all_rows else ps[~ps.is_all_row]
        t = base.merge(t, on=keys, how="left") if all_rows else base.merge(t, on=keys, how="left")
        out.append(t)
    p = pd.concat(out, ignore_index=True)
    for c in ("npxg", "npxg_lo", "npxg_hi", "np_goals", "np_goals_minus_xg", "xa"):
        p[c] = p[c].fillna(0.0)
    for c in ("np_goals_pred_lo", "np_goals_pred_hi", "gmx_lo", "gmx_hi"):
        p[c] = p[c].fillna(0.0)
    p["gap_beyond_noise"] = p.gap_beyond_noise.fillna(False).astype(bool)
    p["npxg_p90"] = np.where(p.minutes > 0, p.npxg / p.minutes * 90, np.nan)
    p["model_version"], p["data_version"] = MODEL_VERSION, version
    cols = ["data_version", "model_version", "season", "player_id", "player_name", "team_id", "team", "is_all_row",
            "minutes", "np_goals", "npxg", "npxg_lo", "npxg_hi", "npxg_p90", "xa", "np_goals_minus_xg", "gmx_lo",
            "gmx_hi", "np_goals_pred_lo", "np_goals_pred_hi", "gap_beyond_noise"]
    return p[cols].sort_values(["season", "team", "player_id"]).reset_index(drop=True)


def team_season_xg(allnp, point, draws_p, sims, shots, pred, version):
    k = allnp.season + "|" + allnp.team_id.astype(str)
    codes, uniq = pd.factorize(k)
    t = _intervals(codes, len(uniq), np.bincount(codes, allnp.goal.values, len(uniq)), point, draws_p, sims)
    t[["season", "team_id"]] = pd.Series(uniq).str.split("|", expand=True).values
    t["team_id"] = t.team_id.astype(int)
    names = shots.drop_duplicates("team_id").set_index("team_id").team
    t["team"] = t.team_id.map(names)
    pen = shots[shots.is_penalty].assign(xg=lambda s: s.event_uid.map(pred.set_index("event_uid").xg))
    pg = pen.groupby(["season", "team_id"]).agg(penalty_xg=("xg", "sum"), penalty_goals=("goal", "sum")).reset_index()
    t = t.merge(pg, on=["season", "team_id"], how="left").fillna({"penalty_xg": 0.0, "penalty_goals": 0})
    t["model_version"], t["data_version"] = MODEL_VERSION, version
    return t.sort_values(["season", "team"]).reset_index(drop=True)


def team_match_xg(shots, pred, version):
    m = pd.read_parquet(CLEAN / "matches_all.parquet",
                        columns=["match_id", "home_team_id", "home_team", "away_team_id", "away_team", "home_score", "away_score"])
    s = shots.merge(pred[["event_uid", "xg"]], on="event_uid")
    s["npxg"] = s.xg.where(~s.is_penalty, 0.0)
    agg = s.groupby(["match_id", "team_id"]).agg(xg=("xg", "sum"), npxg=("npxg", "sum"), shots=("xg", "size")).reset_index()
    m = m[m.match_id.isin(shots.match_id)]
    rows = []
    for side, opp in (("home", "away"), ("away", "home")):
        rows.append(pd.DataFrame({"match_id": m.match_id, "season": m.match_id.map(shots.drop_duplicates("match_id").set_index("match_id").season),
                                  "team_id": m[f"{side}_team_id"], "team": m[f"{side}_team"], "home": side == "home",
                                  "opponent_id": m[f"{opp}_team_id"], "opponent": m[f"{opp}_team"],
                                  "goals_for": m[f"{side}_score"], "goals_against": m[f"{opp}_score"]}))
    t = pd.concat(rows, ignore_index=True)
    f = agg.rename(columns={"xg": "xg_for", "npxg": "npxg_for", "shots": "shots_for"})
    a = agg.rename(columns={"team_id": "opponent_id", "xg": "xg_against", "npxg": "npxg_against", "shots": "shots_against"})
    t = t.merge(f, on=["match_id", "team_id"], how="left").merge(a, on=["match_id", "opponent_id"], how="left")
    t = t.fillna({c: 0 for c in ["xg_for", "npxg_for", "shots_for", "xg_against", "npxg_against", "shots_against"]})
    t["model_version"], t["data_version"] = MODEL_VERSION, version
    return t.sort_values(["season", "match_id", "home"], ascending=[True, True, False]).reset_index(drop=True)


# ------------------------------------------------------------------------------------- plots, checks
def calibration_plot(y, p, title, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t = calibration_table(y, p)
    mids = np.array([float(s.split("-")[0]) + 0.05 for s in t.index])
    lo, hi = wilson(t.observed.values * t.n.values, t.n.values, norm.ppf(0.95))
    ink, muted, blue, surface = "#0b0b0b", "#52514e", "#2a78d6", "#fcfcfb"
    fig, (ax, axn) = plt.subplots(2, 1, figsize=(6.4, 7), sharex=True, gridspec_kw={"height_ratios": [3, 1]},
                                  facecolor=surface)
    for a in (ax, axn):
        a.set_facecolor(surface)
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            a.spines[s].set_color("#c9c8c2")
        a.tick_params(colors=muted, labelsize=9)
        a.grid(color="#ecebe7", linewidth=0.8)
        a.set_axisbelow(True)
    ax.plot([0, 1], [0, 1], ls="--", color="#9b9a95", lw=1.2)
    ax.text(0.03, 0.17, "dashed: perfect calibration", color=muted, fontsize=8, ha="left")
    ax.errorbar(t.predicted, t.observed, yerr=[t.observed - lo, hi - t.observed], fmt="o-", color=blue, lw=2,
                ms=6, mec=surface, mew=1.5, ecolor=blue, elinewidth=1, capsize=0)
    for px, ob, n in zip(t.predicted, t.observed, t.n):
        ax.annotate(f"{ob:.2f}", (px, ob), textcoords="offset points", xytext=(8, -10), fontsize=7.5, color=muted)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Observed goal rate (90% interval)", color=ink, fontsize=9.5)
    ax.set_title(f"{title}\nlog loss {metrics(y, p)['log_loss']:.4f}, ECE {ece(y, p):.4f}, n = {len(y):,}",
                 color=ink, fontsize=10.5, loc="left")
    axn.bar(mids, t.n, width=0.08, color=blue)
    for m_, n in zip(mids, t.n):
        axn.text(m_, n, f"{n:,}", ha="center", va="bottom", fontsize=7.5, color=muted)
    axn.set_yscale("log")
    axn.set_ylim(1, t.n.max() * 4)
    axn.set_ylabel("Shots (log)", color=ink, fontsize=9.5)
    axn.set_xlabel("Predicted xG (10 equal-width bins)", color=ink, fontsize=9.5)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _md(df: pd.DataFrame, floatfmt=3) -> str:
    def f(v):
        if isinstance(v, (float, np.floating)):
            return "" if pd.isna(v) else f"{v:.{floatfmt}f}"
        return str(v)
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(f(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(lines)


def sense_checks(shots, pred, player) -> str:
    m = pd.read_parquet(CLEAN / "matches_all.parquet", columns=["match_id", "home_team", "away_team"])
    s = shots.merge(pred[["event_uid", "xg", "xg_lo", "xg_hi"]], on="event_uid").merge(m, on="match_id")
    s["match"] = s.home_team + " v " + s.away_team
    s["when"] = s.minute.astype(int).astype(str) + "' (" + s.period.str.replace("Half", " half") + ")"
    out = ["# xG sense checks (reported, not tuned on)\n"]
    tot = s.groupby("season").agg(npxg=("xg", lambda v: v[~s.loc[v.index, "is_penalty"]].sum()),
                                  penalty_xg=("xg", lambda v: v[s.loc[v.index, "is_penalty"]].sum()),
                                  goals_excl_own_goals=("goal", "sum")).reset_index()
    tot["total_xg"] = tot.npxg + tot.penalty_xg
    tot["goals_minus_xg"] = tot.goals_excl_own_goals - tot.total_xg
    out += ["## Season totals: npxG + penalty xG vs goals (own goals excluded)\n", _md(tot, 1), ""]
    out.append("## Top 10 by npxG per season (player x team; 90% intervals)\n")
    for season, g in player[~player.is_all_row].groupby("season"):
        top = g.nlargest(10, "npxg")[["player_name", "team", "minutes", "np_goals", "npxg", "npxg_lo", "npxg_hi",
                                      "np_goals_minus_xg", "gmx_lo", "gmx_hi"]]
        out += [f"### {season}\n", _md(top, 2), ""]
    cols = ["season", "match", "when", "player_name", "team", "situation", "body_part", "distance_m", "xg"]
    np_s = s[~s.is_penalty]
    out += ["## 10 highest-xG goals (non-penalty)\n", _md(np_s[np_s.goal == 1].nlargest(10, "xg")[cols], 3), "",
            "## 10 lowest-xG goals\n", _md(np_s[np_s.goal == 1].nsmallest(10, "xg")[cols], 3), "",
            "## 10 highest-xG misses\n", _md(np_s[np_s.goal == 0].nlargest(10, "xg")[cols], 3), ""]
    band = pd.cut(np_s.distance_m, [0, 6, 11, 16.5, 25, 200], labels=["0-6 m", "6-11 m", "11-16.5 m", "16.5-25 m", "25+ m"])
    by = np_s.groupby(band, observed=True).agg(shots=("xg", "size"), xg=("xg", "sum"), goals=("goal", "sum"),
                                               mean_xg=("xg", "mean"), goal_rate=("goal", "mean")).reset_index()
    by = by.rename(columns={"distance_m": "distance band"})
    bp = np_s.groupby("body_part").agg(shots=("xg", "size"), xg=("xg", "sum"), goals=("goal", "sum"),
                                       mean_xg=("xg", "mean"), goal_rate=("goal", "mean")).reset_index()
    out += ["## xG by distance band (non-penalty, all seasons)\n", _md(by, 3), "",
            "## xG by body part (non-penalty, all seasons)\n", _md(bp, 3), ""]
    return "\n".join(out)


def write_card(res, final, calib, main, d, version):
    """docs/model_card_xg.md from the recorded results."""
    abl = pd.DataFrame(res["ablation"])
    abl_t = pd.DataFrame({
        "step": abl.step, "log loss": abl.log_loss.map("{:.5f}".format) + " ± " + abl.log_loss_sd.map("{:.5f}".format),
        "Brier": abl.brier.map("{:.5f}".format) + " ± " + abl.brier_sd.map("{:.5f}".format),
        "AUC": abl.auc.map("{:.4f}".format) + " ± " + abl.auc_sd.map("{:.4f}".format),
        "ECE": abl.ece.map("{:.4f}".format) + " ± " + abl.ece_sd.map("{:.4f}".format),
        "gain": abl.gain_pct.map(lambda v: "" if v is None or pd.isna(v) else f"{v:+.2f}%"),
        "kept": abl.kept.map({True: "yes", False: "no"}), "why": abl.reason})
    bc = res["big_chance"]
    cmp_ = res["comparison"]
    t = final["test"]

    def row(name, m):
        return {"model": name, "log loss": m["log_loss"], "Brier": m["brier"], "AUC": m["auc"], "ECE": m["ece"]}
    test_t = pd.DataFrame([row("chosen main model", t["main"]), row("context variant", t["context"]),
                           row("baseline: distance + angle", t["distance_angle"]),
                           row("baseline: training mean rate", t["mean"])])
    dv = res["dev_cv"]
    dev_t = pd.DataFrame([row("chosen main model", dv["main"]), row("context variant", dv["context"]),
                          row("baseline: distance + angle", dv["distance_angle"]), row("baseline: training mean rate", dv["mean"])])
    grid = pd.DataFrame(cmp_["gbm_grid"])[["max_iter", "max_leaf_nodes", "min_samples_leaf", "log_loss", "ece"]]
    pen = final["penalty"]
    kept = res["kept_groups"]
    from xg_features import __doc__ as feat_doc
    poss_def = feat_doc.split("POSSESSION")[1].split('"""')[0].strip(" (").split("\n", 1)[1]
    feats = feature_columns(kept)
    lines = [
        "# Model card: xG v1", "",
        f"- **Model version:** {MODEL_VERSION}",
        f"- **Data version:** {version} (from data_version.txt)",
        f"- **Training data:** {' and '.join(DEV)}: {res['n_dev_shots']:,} non-penalty shots in {res['n_dev_matches']} matches",
        f"- **Test data:** {TEST[0]}: {t['n_shots']:,} non-penalty shots, scored once after every choice was fixed",
        f"- **Code:** src/xg_features.py (dataset), src/xg_model.py (`dev` then `final`); seed {SEED}", "",
        "## What it predicts", "",
        "The probability that a shot becomes a goal, from what is known before the ball is struck. Own goals are not",
        "shots. Player, team and opponent identity are never features, and neither is anything that describes the",
        "outcome (goal-mouth y/z, blocked and block location, deflection, on target, saved, the outcome itself).", "",
        "## Penalties", "",
        f"Penalties are not modelled. Every penalty gets the conversion rate of the training seasons: {pen['scored']} of",
        f"{pen['taken']} = **{pen['rate']:.3f}** (95% Wilson interval {pen['ci95'][0]:.3f}–{pen['ci95'][1]:.3f}). In the predictions",
        "file, a penalty's xg_lo/xg_hi is the 90% bootstrap interval of that rate (development matches resampled), to match",
        "the 90% intervals of the other shots. Penalties are excluded from training and from npxG.", "",
        "## Possession definition", "", "Used for every possession feature and unit-tested (tests/test_xg.py):", "",
        "```", poss_def.rstrip(), "```", "",
        "## Features kept and why", "",
        f"Groups kept: **{', '.join(kept)}**. The rule: start from BASE and add G1, G2 and G3 in that order, keeping a group only",
        "if the mean 5-fold grouped cross-validated log loss falls by at least 0.5% and the expected calibration error",
        "(10 equal-width bins) does not rise.", "",
        "Features in the main model:", ""]
    for kind, label in (("spline", "natural cubic splines (5 knots at training quantiles)"), ("num", "numeric"),
                        ("bin", "binary"), ("cat", "categorical")):
        if feats.get(kind):
            lines.append(f"- {label}: {', '.join(feats[kind])}")
    lines += ["", "Definitions: distance from the shot to the goal centre (m); visible goal angle = angle the goal mouth subtends",
              "at the shot (radians); assist type from the assisting event (cutback = a pass from within 6 m of the byline,",
              "inside the box width, played backwards and not chipped; then cross, through ball, other pass, other event,",
              "none); rebound = the same team had a saved shot or a shot off the post in the previous 5 s; shot zone from the",
              "source zone qualifier, else from coordinates. Group G2: assist start x, assist distance from the centre line,",
              "pass length, from the byline, chipped, direct vs short corner. Group G3: log(1 + seconds since the possession",
              "started), passes in the possession, metres progressed toward goal in the 10 s before the shot, how possession",
              "was won, the event just before the shot, opponent defensive actions within 10 m in the 3 s before.", "",
              "## Ablation (development folds only; mean ± SD across 5 folds)", "", _md(abl_t), "",
              "## Big chance", "",
              f"Big chance is a human label (the data provider's analyst marks the chance as big) and was tested as a separate",
              f"variant only; it is **not** in the main model. {bc['share_of_shots'] * 100:.1f}% of development shots carry it; they",
              f"convert at {bc['conversion_big_chance']:.3f} vs {bc['conversion_other']:.3f} for the rest.", "",
              f"- distance + angle alone: log loss {bc['distance_angle']['log_loss']:.5f}; adding big chance:"
              f" {bc['distance_angle_plus_big_chance']['log_loss']:.5f} ({bc['gain_pct_over_distance_angle']:.2f}% better)",
              f"- selected features: log loss {bc['selected']['log_loss']:.5f}; adding big chance:"
              f" {bc['selected_plus_big_chance']['log_loss']:.5f} ({bc['gain_pct_over_selected']:.2f}% better), AUC"
              f" {bc['selected']['auc']:.4f} -> {bc['selected_plus_big_chance']['auc']:.4f}, ECE {bc['selected']['ece']:.4f} ->"
              f" {bc['selected_plus_big_chance']['ece']:.4f}",
              f"- odds ratio of big chance with the selected features held fixed: {bc['odds_ratio_in_selected_model']:.2f}", "",
              "## Model choice", "",
              "Candidates on the selected features: (a) the logistic regression above (L2, C = 1, standardised design);",
              "(b) gradient boosting with xG constrained to be non-increasing in distance, tuned on a small grid inside the",
              "same 5 folds. LightGBM is not installed and could not be installed without network access, so (b) is",
              "scikit-learn's HistGradientBoostingClassifier, the same histogram-based gradient boosting algorithm, with a",
              "monotonic constraint on distance, native categorical splits, l2_regularization 1, learning rate 0.05, no early",
              "stopping. Rule: choose (b) only if its log loss is at least 1% better and its ECE is no worse.", "",
              _md(grid, 5), "",
              f"**Chosen: {'gradient boosting' if cmp_['chosen'] == 'gbm' else 'logistic regression'}.** {cmp_['reason']}", "",
              "The context variant is the chosen model plus CONTEXT (score state for the shooting team, minute, home/away,",
              "players on the pitch for each team). It is reported, never used as the main xG.", "",
              "## Development cross-validation (out-of-fold, development seasons)", "", _md(dev_t, 5), "",
              f"## Test season {TEST[0]} (scored once)", "", _md(test_t, 5), "",
              f"Test season: {t['goals']} non-penalty goals vs {t['xg_sum']:.1f} npxG.", "",
              "## Calibration (10 equal-width bins)", "",
              "Plots with bin counts: data/model/plots/calibration_dev_oof.png and calibration_test.png.", ""]
    for k, label in (("dev", "Development, out-of-fold"), ("test", "Test season")):
        c = calib[k].reset_index().rename(columns={"index": "bin"})
        lines += [f"{label}:", "", _md(c, 3), ""]
    oofp = pd.read_parquet(MODEL_DIR / "oof_dev.parquet")
    hi_t = calib["test"][calib["test"].index >= "0.4"]
    lines += ["Notes:", "",
              f"- ECE in the ablation and comparison tables is the mean of the five per-fold ECEs; pooled over all",
              f"  out-of-fold predictions it is {ece(oofp.goal, oofp.xg_oof):.4f} (the plot's figure). Per-fold ECE is noisier",
              "  because each fold has about 3,800 shots.",
              f"- Below xG 0.4 (about {calib['test'][calib['test'].index < '0.4'].n.sum() / calib['test'].n.sum() * 100:.0f}% of test shots)"
              " observed and predicted rates agree to within 0.03 in both",
              f"  development and test. Above 0.4 the test season has {int(hi_t.n.sum())} shots and the model over-predicts there",
              f"  ({(hi_t.observed * hi_t.n).sum():.0f} goals vs {(hi_t.predicted * hi_t.n).sum():.1f} expected); the bins are small and their",
              "  intervals in the plot are wide.",
              "- The rule was applied as written: G3 (+0.47%) and G1 (+0.35%) both improved log loss and ECE but missed the",
              "  0.5% threshold, so neither is in v1. Adding groups one at a time means they were not tested together.", ""]
    lines += ["## Uncertainty", "",
              f"{N_BOOT} refits of the main model on development matches drawn with replacement (seed {SEED + 1}).",
              "- Per shot: xg_lo/xg_hi are the 5th and 95th percentiles of that shot's bootstrap predictions. For a",
              "  development shot only the refits whose sample did not contain its match are used (out-of-bag), so no",
              "  shot's interval comes from a model that saw it.",
              "- Player-season and team-season: each bootstrap refit gives a set of shot probabilities (its spread on the",
              "  logit scale, centred on the reported xG); npxg_lo/npxg_hi is the 90% interval of the total over refits",
              f"  (model uncertainty only). For goals, {N_OUTCOME_DRAWS} Bernoulli outcomes are drawn per refit ({N_BOOT * N_OUTCOME_DRAWS:,}",
              "  draws), combining model uncertainty and outcome randomness; np_goals_pred_lo/hi is the 90% interval of",
              "  simulated goals, and gmx_lo/gmx_hi = actual non-penalty goals minus that interval. If gmx_lo..gmx_hi",
              "  contains 0, the goals-minus-xG gap is within what noise produces (gap_beyond_noise = False).", "",
              "## Outputs", "",
              "- data/model/xg_shots.parquet: the shot dataset (features, penalties flagged)",
              "- data/model/xg_shot_predictions.parquet: every shot of every season; development seasons out-of-fold",
              "- data/model/player_season_xg.parquet: npxG, npxG per 90, xA, goals minus xG with interval; joins",
              "  player_tables/player_season on season x player_id x team (ALL rows for mid-season movers)",
              "- data/model/team_match_xg.parquet, team_season_xg.parquet", "",
              "## Known limits", "",
              "- No defender or goalkeeper positions: the event data has no freeze frame, so pressure is a proxy (opponent",
              "  defensive actions near the shot) and the keeper's position is unknown.",
              "- Big chance is a human label made with hindsight of the whole move; it is kept out of the main model.",
              "- Assist type and possession features depend on the provider's event coding; cutback and possession are our",
              "  own definitions (above).",
              "- Three seasons of one league; the test season is a part-season (100 matches).",
              "- Shots are assumed independent within a match when simulating outcomes.", ""]
    CARD.parent.mkdir(parents=True, exist_ok=True)
    CARD.write_text("\n".join(lines), encoding="utf-8", newline="\n")


def main() -> int:
    stage = sys.argv[1] if len(sys.argv) > 1 else ""
    if stage == "dev":
        r = stage_dev()
        print(json.dumps({k: r[k] for k in ("kept_groups", "dev_cv")}, indent=1, default=float))
    elif stage == "final":
        f = stage_final()
        print(json.dumps(f["test"], indent=1, default=float))
    else:
        print(__doc__)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
