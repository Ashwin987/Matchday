"""pv-v1 possession value models (VAEP-style): P(scores) and P(concedes) within 10 actions.

    python src/pv_model.py time        fit-speed probe (decides nothing)
    python src/pv_model.py select      nested-tuned 5-fold CV of the starting set and each added group; selection
    python src/pv_model.py baselines   xT grid, location-only and logistic regression, out-of-fold (same folds)
    python src/pv_model.py final       final tuning on all development data, frozen settings, test scored ONCE

RULES (fixed before any result was seen):
  Folds: development seasons 2024-25 + 2025-26, the 5 match-grouped folds and seed of xG / xPass (make_folds).
  Models: HistGradientBoosting per label, nested tuning inside each training fold on an inner 20% match split.
  Tuning design (the full 2 x 3 x 3 grid costs ~52 min per tuning at this size, measured; ~35 h for the selection):
  a balanced 6-point design over learning rate {0.03, 0.1} x leaves {15, 63, 255} x minimum leaf {50, 200, 400},
  every level of every factor used twice, each fitted to 600 trees and scored at every 50 trees (50-600); best
  inner log loss. Tuned once per label and fold on the starting set; the START / OPP / OWN additions are compared
  at those fold settings (so a difference comes from the features, not from re-tuning).
  Selection: start from BASE + SHOT + STATE; add START, OPP, OWN in that order; keep a group only if out-of-fold log
  loss improves in all 5 folds for BOTH labels and each label's pooled ECE rises by no more than 0.002.
  Test: 2026-27 rounds 1-10, scored once with the frozen settings (guard marker).
"""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pv_features as pf  # noqa: E402
import xg_model as v1  # noqa: E402
import xpass_model as xm  # noqa: E402
from build_player_tables import data_version  # noqa: E402

OUT = pf.OUT
CV_CACHE = OUT / "cv_cache"
MARKER = OUT / "test_scored.json"
MODEL_VERSION = "pv-v1"
SEED = v1.SEED
DEV = ["2024-25", "2025-26"]
LR_GRID, LEAVES, MIN_LEAF = (0.03, 0.1), (15, 63, 255), (50, 200, 400)
DESIGN = [(0.1, 15, 50), (0.1, 63, 200), (0.1, 255, 400), (0.03, 15, 400), (0.03, 63, 50), (0.03, 255, 200)]
TREES = list(range(50, 601, 50))
ORDER = ["START", "OPP", "OWN"]
ECE_TOL = 0.002
LABELS = pf.LABELS


def spec_of(groups) -> dict:
    return xm.merge_specs(*[pf.GROUPS[g] for g in ["BASE", "SHOT", "STATE"] + list(groups)])


def features_of(spec) -> list:
    return [c for k in ("num", "bin", "cat") for c in spec.get(k, [])]


# ------------------------------------------------------------------------------------------------- data
KEEP = ["match_id", "season", "event_uid", "action_seq", "period", "team_id", "opponent_id", "player_id", "type", "result",
        "x", "y", "end_x", "end_y", "t", "minute", "penalty", "poss_seq"] + LABELS


def load(groups=ORDER, seasons=None) -> pd.DataFrame:
    cols = list(dict.fromkeys(KEEP + features_of(spec_of(groups))))
    filt = [("season", "in", seasons)] if seasons else None
    d = pd.read_parquet(OUT / "features.parquet", columns=cols, filters=filt)
    return d.sort_values(["match_id", "action_seq"]).reset_index(drop=True)


def design(d: pd.DataFrame, spec: dict) -> tuple[np.ndarray, np.ndarray]:
    """Float32 matrix: numeric / binary columns as they are (missing stays NaN), categoricals as codes of a fixed
    vocabulary (the column's categories: action types, results, body parts, restart types; not learned)."""
    parts, cat = [], []
    for c in spec.get("num", []) + spec.get("bin", []):
        parts.append(d[c].to_numpy(np.float32, na_value=np.nan))
        cat.append(False)
    for c in spec.get("cat", []):
        s = d[c].astype("category")
        codes = s.cat.codes.to_numpy().astype(np.float32)
        codes[codes < 0] = np.nan
        parts.append(codes)
        cat.append(True)
    return np.column_stack(parts), np.array(cat)


def folds(d: pd.DataFrame) -> np.ndarray:
    return d.match_id.map(v1.make_folds(d.match_id)).values


def inner_split(match_ids: np.ndarray, seed=SEED + 11) -> np.ndarray:
    m = np.array(sorted(set(match_ids)))
    rng = np.random.default_rng(seed)
    val = set(m[rng.permutation(len(m))[: max(1, int(round(len(m) * 0.2)))]])
    return np.isin(match_ids, list(val))


# ----------------------------------------------------------------------------------------------- models
def gbm(cat, params, seed=SEED) -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(categorical_features=cat, early_stopping=False, l2_regularization=1.0,
                                          random_state=seed, **params)


def logloss(y, p) -> float:
    return v1.metrics(y, p)["log_loss"]


def tune(X, y, mids, cat, grid=None) -> tuple[dict, list]:
    """Nested tuning on an inner 20% match split of the given (training) rows only."""
    val = inner_split(mids)
    rows = []
    trees = (grid or {}).get("trees", TREES)
    for lr, lv, ms in (grid or {}).get("design", DESIGN):
        m = gbm(cat, {"learning_rate": lr, "max_leaf_nodes": lv, "min_samples_leaf": ms, "max_iter": max(trees)})
        m.fit(X[~val], y[~val])
        for k, pr in enumerate(m.staged_predict_proba(X[val]), 1):
            if k in trees:
                rows.append({"learning_rate": lr, "max_leaf_nodes": lv, "min_samples_leaf": ms, "max_iter": k,
                             "inner_log_loss": logloss(y[val], pr[:, 1])})
    best = min(rows, key=lambda r: (r["inner_log_loss"], r["max_iter"]))
    return {k: best[k] for k in ("learning_rate", "max_leaf_nodes", "min_samples_leaf", "max_iter")}, rows


def _cache_path(tag: dict) -> Path:
    return CV_CACHE / (hashlib.sha256(json.dumps(tag, sort_keys=True).encode()).hexdigest()[:24] + ".npz")


def cross_validate(d, fold_of, spec, label, grid=None, cache=True, log=print, fold_params=None, tune_fn=None) -> dict:
    """Out-of-fold predictions; settings tuned inside each training fold (nested), or the given fold_params (tuned
    the same way on the starting set). Each finished fold is saved to disk (deterministic fits)."""
    X, cat = design(d, spec)
    y = d[label].values.astype(int)
    mids = d.match_id.values
    oof = np.zeros(len(d))
    rows, params = [], {}
    for f in range(v1.N_FOLDS):
        tr, te = fold_of != f, fold_of == f
        assert not set(mids[tr]) & set(mids[te])
        tag = {"spec": spec, "label": label, "fold": f, "grid": grid or DESIGN, "n": int(len(d)),
               "params": (fold_params or {}).get(f),
               "test_matches": int(len(set(mids[te]))), "first": str(d.event_uid.values[te][0])}
        cp = _cache_path(tag)
        if cache and cp.exists():
            z = np.load(cp, allow_pickle=True)
            oof[te], params[f] = z["p"], json.loads(str(z["params"]))
        else:
            t0 = time.time()
            params[f] = fold_params[f] if fold_params else (tune_fn or tune)(X[tr], y[tr], mids[tr], cat, grid)[0]
            m = gbm(cat, params[f]).fit(X[tr], y[tr])
            oof[te] = m.predict_proba(X[te])[:, 1]
            if cache:
                CV_CACHE.mkdir(parents=True, exist_ok=True)
                np.savez(cp, p=oof[te], params=json.dumps(params[f]))
            log(f"    {label} fold {f + 1}: LL {logloss(y[te], oof[te]):.5f} {params[f]} ({time.time() - t0:.0f}s, "
                f"{time.strftime('%H:%M')})")
        rows.append({"fold": f + 1, **v1.metrics(y[te], oof[te])})
    return {"oof": oof, "folds": pd.DataFrame(rows), "params": params, "pooled": v1.metrics(y, oof)}


# -------------------------------------------------------------------------------------------- selection
def stage_select(log=print) -> dict:
    t0 = time.time()
    d = load(ORDER, DEV)
    fo = folds(d)
    runs, rows, kept = {}, [], []
    cur = {lab: cross_validate(d, fo, spec_of([]), lab, log=log) for lab in LABELS}
    runs["BASE+SHOT+STATE"] = cur
    base_params = {lab: cur[lab]["params"] for lab in LABELS}
    log(f"  start set: LL scores {cur['scores']['pooled']['log_loss']:.5f} concedes {cur['concedes']['pooled']['log_loss']:.5f} "
        f"({time.time() - t0:.0f}s)")
    for g in ORDER:
        cand = {lab: cross_validate(d, fo, spec_of(kept + [g]), lab, log=log, fold_params=base_params[lab]) for lab in LABELS}
        name = "+".join(["BASE+SHOT+STATE"] + kept + [g])
        runs[name] = cand
        row = {"candidate": name, "group": g}
        ok = True
        for lab in LABELS:
            dl = cand[lab]["folds"].log_loss.values - cur[lab]["folds"].log_loss.values
            de = cand[lab]["pooled"]["ece"] - cur[lab]["pooled"]["ece"]
            row.update({**{f"{lab}_fold{f + 1}_delta_ll": dl[f] for f in range(5)}, f"{lab}_folds_better": int((dl < 0).sum()),
                        f"{lab}_pooled_ll": cand[lab]["pooled"]["log_loss"], f"{lab}_pooled_ece": cand[lab]["pooled"]["ece"],
                        f"{lab}_ece_change": de})
            ok &= bool((dl < 0).all() and de <= ECE_TOL)
        row["kept"] = ok
        rows.append(row)
        log(f"  {name}: kept={ok} " + " ".join(f"{lab} {np.round(row[f'{lab}_fold1_delta_ll'], 5)}.." for lab in LABELS)
            + f" ({time.time() - t0:.0f}s)")
        if ok:
            kept.append(g)
            cur = cand
    sel = pd.DataFrame(rows)
    pd.DataFrame({"event_uid": d.event_uid, "season": d.season, "match_id": d.match_id, "fold": fo,
                  **{lab: d[lab].values for lab in LABELS},
                  **{f"oof_{lab}_{k}": v[lab]["oof"] for k, v in runs.items() for lab in LABELS}}
                 ).to_parquet(OUT / "oof_dev.parquet", index=False)
    res = {"selection": sel.to_dict("records"), "groups_kept": kept, "features": spec_of(kept),
           "runs": {k: {lab: {"folds": v[lab]["folds"].to_dict("list"), "pooled": v[lab]["pooled"],
                              "params": {str(a): b for a, b in v[lab]["params"].items()}} for lab in LABELS}
                    for k, v in runs.items()},
           "chosen_run": "+".join(["BASE+SHOT+STATE"] + kept), "seconds": round(time.time() - t0)}
    (OUT / "dev_results.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    return res


# ------------------------------------------------------------------------------------------- baselines
XT_NX, XT_NY = 16, 12
MOVES = {"pass", "cross", "carry", "corner", "free_kick", "throw_in", "goal_kick", "keeper_throw"}


def zone_of(x, y) -> np.ndarray:
    zx = np.clip((np.nan_to_num(x) / pf.L * XT_NX).astype(int), 0, XT_NX - 1)
    zy = np.clip((np.nan_to_num(y) / pf.W * XT_NY).astype(int), 0, XT_NY - 1)
    return zx * XT_NY + zy


def build_xt(a: pd.DataFrame, iters: int = 100) -> np.ndarray:
    """Expected threat (Singh): per zone, P(shot), P(goal | shot), P(move) and the successful-move transition
    matrix; failed moves count in the move total and end the chain. Value iteration to convergence."""
    n = XT_NX * XT_NY
    z0 = zone_of(a.x.values, a.y.values)
    mv = a.type.isin(MOVES).values
    sh = (a.type.values == "shot") & ~a.penalty.values.astype(bool)
    goal = sh & (a.result.values == "success")
    cnt = np.bincount(z0[mv | sh], minlength=n).astype(float)
    p_shot = np.divide(np.bincount(z0[sh], minlength=n), cnt, out=np.zeros(n), where=cnt > 0)
    p_move = np.divide(np.bincount(z0[mv], minlength=n), cnt, out=np.zeros(n), where=cnt > 0)
    nsh = np.bincount(z0[sh], minlength=n).astype(float)
    p_goal = np.divide(np.bincount(z0[goal], minlength=n), nsh, out=np.zeros(n), where=nsh > 0)
    ok = mv & (a.result.values == "success")
    z1 = zone_of(a.end_x.values, a.end_y.values)
    T = np.zeros((n, n))
    np.add.at(T, (z0[ok], z1[ok]), 1.0)
    nmv = np.bincount(z0[mv], minlength=n).astype(float)
    T = np.divide(T, nmv[:, None], out=np.zeros_like(T), where=nmv[:, None] > 0)
    xt = np.zeros(n)
    for _ in range(iters):
        new = p_shot * p_goal + p_move * (T @ xt)
        if np.abs(new - xt).max() < 1e-9:
            break
        xt = new
    return xt


def xt_inputs(a: pd.DataFrame, xt: np.ndarray) -> np.ndarray:
    """xT baseline inputs per action: xT of the ball for the acting team after the action (successful move: end
    zone; other successful on-ball actions: start zone), xT for the opponent if the action failed (mirrored zone),
    and goal / own goal now."""
    ze = zone_of(a.end_x.values, a.end_y.values)
    zm = zone_of(pf.L - a.end_x.values, pf.W - a.end_y.values)
    succ = a.result.values == "success"
    shot = a.type.values == "shot"
    own_after = np.where(succ & ~shot, xt[ze], 0.0)
    opp_after = np.where(~succ & ~shot, xt[zm], 0.0)
    return np.column_stack([own_after, opp_after, (shot & succ).astype(float), (a.type.values == "own_goal").astype(float)])


def stage_baselines(log=print) -> dict:
    """Out-of-fold: xT grid (built from each training fold) fed to a logistic calibration; location-only boosting
    (start and end x/y of the action, fixed settings); logistic regression on the chosen feature set."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    res = json.loads((OUT / "dev_results.json").read_text(encoding="utf-8"))
    d = load(ORDER, DEV)
    fo = folds(d)
    out = {f"{b}_{lab}": np.zeros(len(d)) for b in ("xt", "loc", "lr") for lab in LABELS}
    xts = {}
    Xl = d[["x", "y", "end_x", "end_y"]].to_numpy(np.float32)
    spec = res["features"]
    num = spec.get("num", []) + spec.get("bin", [])
    for f in range(v1.N_FOLDS):
        t0 = time.time()
        tr, te = fo != f, fo == f
        xt = build_xt(d[tr])
        xts[f] = xt.tolist()
        Xi = xt_inputs(d, xt)
        Xn = d[num].to_numpy(np.float64)
        med = np.nanmedian(Xn[tr], axis=0)
        miss = np.isnan(Xn)
        Xn = np.where(miss, med, Xn)
        sc = StandardScaler().fit(Xn[tr])
        oh = OneHotEncoder(handle_unknown="ignore", min_frequency=20).fit(d.loc[tr, spec.get("cat", [])].astype(str))
        from scipy import sparse
        Xr = sparse.hstack([sparse.csr_matrix(sc.transform(Xn)), sparse.csr_matrix(miss[:, miss[tr].any(0)].astype(float)),
                            oh.transform(d[spec.get("cat", [])].astype(str))]).tocsr()
        for lab in LABELS:
            y = d[lab].values
            lr = LogisticRegression(C=1.0, max_iter=200).fit(Xi[tr], y[tr])
            out[f"xt_{lab}"][te] = lr.predict_proba(Xi[te])[:, 1]
            g = gbm(np.zeros(4, bool), {"learning_rate": 0.1, "max_leaf_nodes": 31, "min_samples_leaf": 200, "max_iter": 200})
            out[f"loc_{lab}"][te] = g.fit(Xl[tr], y[tr]).predict_proba(Xl[te])[:, 1]
            m = LogisticRegression(C=1.0, max_iter=300, solver="lbfgs").fit(Xr[tr], y[tr])
            out[f"lr_{lab}"][te] = m.predict_proba(Xr[te])[:, 1]
        log(f"    baselines fold {f + 1} ({time.time() - t0:.0f}s)")
    xt_all = build_xt(d)
    pd.DataFrame({"event_uid": d.event_uid, **out}).to_parquet(OUT / "oof_baselines.parquet", index=False)
    (OUT / "xt_grid.json").write_text(json.dumps({"nx": XT_NX, "ny": XT_NY, "all_development": xt_all.tolist(),
                                                  "per_fold": xts}), encoding="utf-8")
    rows = []
    for lab in LABELS:
        y = d[lab].values
        oof = pd.read_parquet(OUT / "oof_dev.parquet", columns=[f"oof_{lab}_{res['chosen_run']}"]).iloc[:, 0].values
        for name, p in (("pv-v1 (boosting)", oof), ("logistic regression, same features", out[f"lr_{lab}"]),
                        ("xT grid baseline", out[f"xt_{lab}"]), ("location-only (start/end x,y)", out[f"loc_{lab}"])):
            rows.append({"label": lab, "model": name, **v1.metrics(y, p),
                         **{f"fold{f + 1}_ll": logloss(y[fo == f], p[fo == f]) for f in range(5)}})
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "model_vs_baselines_dev.csv", index=False)
    return {"table": t}


# ------------------------------------------------------------------------------------- final and test
class RescoreGuard(RuntimeError):
    pass


def settings_and_hash() -> tuple[dict, str]:
    p = OUT / "settings.json"
    h = hashlib.sha256(p.read_bytes()).hexdigest()
    if h != (OUT / "settings.sha256").read_text().strip():
        raise RuntimeError("pv-v1 settings.json changed after it was frozen")
    return json.loads(p.read_text(encoding="utf-8")), h


def test_match_ids() -> set:
    return xm.test_match_ids()


def score_test_once(results: dict, match_ids, settings_hash: str, marker: Path | None = None) -> dict:
    marker = MARKER if marker is None else marker
    ids = {int(m) for m in match_ids}
    if marker.exists():
        raise RescoreGuard(f"{MODEL_VERSION} was already scored on 2026-27 rounds 1-10 "
                           f"({json.loads(marker.read_text())['scored_at']}); it can never be re-scored on them")
    if not ids <= test_match_ids():
        raise RescoreGuard("only the 2026-27 rounds 1-10 test matches can be scored here")
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(json.dumps({"settings_sha256": settings_hash, "scored_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                                  "n_matches": len(ids), "results": results}, indent=1, default=float), encoding="utf-8")
    return results


def stage_final(log=print) -> dict:
    """Final tuning (inner split of all development data), frozen settings, final models, test scored once."""
    import pickle
    if MARKER.exists():
        raise RescoreGuard("already scored")
    res = json.loads((OUT / "dev_results.json").read_text(encoding="utf-8"))
    spec = res["features"]
    d = load(ORDER, DEV)
    X, cat = design(d, spec)
    params, models = {}, {}
    for lab in LABELS:
        params[lab], rows = tune(X, d[lab].values, d.match_id.values, cat)
        (OUT / f"final_tuning_{lab}.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
        log(f"  final {lab}: {params[lab]}")
    settings = {"model_version": MODEL_VERSION, "data_version": data_version(), "seed": SEED, "labels": LABELS,
                "window_actions": pf.WINDOW, "groups_kept": res["groups_kept"], "features": spec, "gbm_params": params,
                "grid": {"design": [list(x) for x in DESIGN], "trees": TREES},
                "fold_params": {lab: res["runs"]["BASE+SHOT+STATE"][lab]["params"] for lab in LABELS},
                "selection_rule": f"all 5 folds better for both labels; pooled ECE rise <= {ECE_TOL}",
                "carry_min_m": 3.0, "style_ratings_settings_sha256": "760f30fcbf55cc70764e078480544390741e222dc81855367b3a3b0b4e26fe31"}
    (OUT / "settings.json").write_text(json.dumps(settings, indent=1, sort_keys=True), encoding="utf-8")
    h = hashlib.sha256((OUT / "settings.json").read_bytes()).hexdigest()
    (OUT / "settings.sha256").write_text(h, encoding="utf-8")
    for lab in LABELS:
        models[lab] = gbm(cat, params[lab]).fit(X, d[lab].values)
    (OUT / "final_models.pkl").write_bytes(pickle.dumps({"models": models, "spec": spec}))
    # test: 2026-27 rounds 1-10
    t = load(ORDER, ["2026-27"])
    t = t[t.match_id.isin(test_match_ids())].reset_index(drop=True)
    Xt, _ = design_like(t, spec, d)
    pt = {lab: models[lab].predict_proba(Xt)[:, 1] for lab in LABELS}
    pd.DataFrame({"event_uid": t.event_uid, **{f"p_{lab}": pt[lab] for lab in LABELS}}).to_parquet(OUT / "test_predictions.parquet", index=False)
    xt = np.array(json.loads((OUT / "xt_grid.json").read_text())["all_development"])
    from sklearn.linear_model import LogisticRegression
    Xi_d, Xi_t = xt_inputs(d, xt), xt_inputs(t, xt)
    Xl_d, Xl_t = d[["x", "y", "end_x", "end_y"]].to_numpy(np.float32), t[["x", "y", "end_x", "end_y"]].to_numpy(np.float32)
    results = {}
    for lab in LABELS:
        y = t[lab].values
        bx = LogisticRegression(C=1.0, max_iter=200).fit(Xi_d, d[lab].values).predict_proba(Xi_t)[:, 1]
        bl = gbm(np.zeros(4, bool), {"learning_rate": 0.1, "max_leaf_nodes": 31, "min_samples_leaf": 200, "max_iter": 200}
                 ).fit(Xl_d, d[lab].values).predict_proba(Xl_t)[:, 1]
        results[lab] = {"pv-v1": v1.metrics(y, pt[lab]), "xT grid baseline": v1.metrics(y, bx),
                        "location-only": v1.metrics(y, bl), "base_rate": float(y.mean()), "actions": int(len(y))}
    score_test_once(results, t.match_id.unique(), h)
    return {"settings": settings, "sha256": h, "results": results}


def design_like(t: pd.DataFrame, spec: dict, ref: pd.DataFrame):
    """Design matrix for new rows with the categorical codes of the reference (development) frame."""
    t = t.copy()
    for c in spec.get("cat", []):
        t[c] = pd.Categorical(t[c].astype(str), categories=ref[c].astype("category").cat.categories)
    return design(t, spec)


# ---------------------------------------------------------------------------------------------- probe
def stage_time() -> None:
    d = load([], DEV)
    X, cat = design(d, spec_of([]))
    y = d.scores.values
    print(d.shape, X.shape, "scores rate", round(y.mean(), 5), "concedes rate", round(d.concedes.mean(), 5), flush=True)
    sub = np.isin(d.match_id.values, sorted(set(d.match_id))[: int(0.64 * d.match_id.nunique())])  # inner-train size
    for lv in (15, 63, 255):
        t0 = time.time()
        gbm(cat, {"learning_rate": 0.1, "max_leaf_nodes": lv, "min_samples_leaf": 200, "max_iter": 100}).fit(X[sub], y[sub])
        print(f"  {lv} leaves, 100 trees, {int(sub.sum())} rows: {time.time() - t0:.1f}s", flush=True)


def main() -> int:
    stage = sys.argv[1] if len(sys.argv) > 1 else ""
    pd.set_option("display.width", 250)
    if stage == "time":
        stage_time()
    elif stage == "select":
        r = stage_select(log=lambda s: print(s, flush=True))
        print(pd.DataFrame(r["selection"]).round(5).T.to_string())
    elif stage == "baselines":
        print(stage_baselines(log=lambda s: print(s, flush=True))["table"].round(5).to_string())
    elif stage == "final":
        r = stage_final(log=lambda s: print(s, flush=True))
        print("test scored:", json.dumps(r["results"], default=float))
    else:
        print(__doc__)
    return 0


if __name__ == "__main__":
    sys.exit(main())
