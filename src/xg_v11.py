"""xG v1.1: per-fold forward selection, big-chance and context variants, high-xG check, second look at 2026-27.

    python src/xg_v11.py select    steps 1-3, development seasons only; writes data/model/xg_v1.1/settings.json
    python src/xg_v11.py final     steps 4-6: refit once, score 2026-27 once (second look), bootstrap, outputs, card

v1 (src/xg_model.py, commit 7dd7a50) and its outputs in data/model/ are not modified: v1.1 reuses v1's
functions and writes only to data/model/xg_v1.1/ and the v1.1 section of docs/model_card_xg.md.
`final` records the SHA-256 of settings.json in data/model/xg_v1.1/test_scored.json and refuses to run
again if the settings have changed since.
"""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

sys.path.insert(0, str(Path(__file__).resolve().parent))
import xg_model as v1  # noqa: E402
from build_player_tables import data_version  # noqa: E402
from xg_features import GROUPS, MODEL_DIR, feature_columns  # noqa: E402

MODEL_VERSION = "xg-v1.1"
OUT = MODEL_DIR / "xg_v1.1"
PLOTS = OUT / "plots"
CARD = v1.CARD
CARD_MARKER = "\n---\n\n# xG v1.1"
SECOND_LOOK = "2026-27, second look (the season was used once for v1)"
ECE_TOL = 0.002
CANDIDATES = ["G1", "G2", "G3"]
HGB_GRID = [{"learning_rate": 0.05, "max_iter": it, "max_leaf_nodes": lv, "min_samples_leaf": ms}
            for it in (100, 150, 300) for lv in (4, 6, 8, 16) for ms in (50, 200)]
HIGH_BINS = [(0.4, 0.6), (0.6, 0.8), (0.8, 1.0)]
ISO_BOUNDS = (0.001, 0.999)
N_SIM = 20000


# ------------------------------------------------------------------------------------- the rule
def run_summary(per_fold: pd.DataFrame, oof: np.ndarray, y: np.ndarray) -> dict:
    return {"fold_ll": per_fold.sort_values("fold").log_loss.tolist(), "pooled_ece": v1.ece(y, oof),
            "pooled_ll": v1.metrics(y, oof)["log_loss"], **v1.summarise(per_fold)}


def rule(base: dict, cand: dict, tol: float = ECE_TOL) -> dict:
    """Keep if log loss falls in ALL folds and pooled out-of-fold ECE rises by no more than `tol`."""
    delta = np.array(cand["fold_ll"]) - np.array(base["fold_ll"])
    d_ece = cand["pooled_ece"] - base["pooled_ece"]
    gain = float(-delta.mean() / np.mean(base["fold_ll"]) * 100)
    return {"fold_delta": delta.tolist(), "folds_better": int((delta < 0).sum()), "mean_gain_pct": gain,
            "pooled_ece_change": d_ece, "meets_rule": bool((delta < 0).all() and d_ece <= tol)}


def forward_select(evaluate, start: list, candidates: list, tol: float = ECE_TOL):
    """Greedy forward selection. evaluate(groups) -> run summary. At each step every remaining
    candidate is tried; the one with the largest mean gain among those meeting the rule is added."""
    chosen, cur = list(start), evaluate(list(start))
    log = []
    step = 0
    while True:
        step += 1
        remaining = [c for c in candidates if c not in chosen]
        if not remaining:
            break
        tried = []
        for c in remaining:
            r = evaluate(chosen + [c])
            tried.append({"step": step, "base": "+".join(chosen), "candidate": c, **rule(cur, r, tol), "run": r})
        ok = [t for t in tried if t["meets_rule"]]
        best = max(ok, key=lambda t: t["mean_gain_pct"]) if ok else None
        for t in tried:
            t["added"] = best is not None and t["candidate"] == best["candidate"]
        log += tried
        if best is None:
            break
        chosen.append(best["candidate"])
        cur = best["run"]
    return chosen, cur, log


# ------------------------------------------------------------------------------------ features
def spec_of(groups) -> dict:
    return feature_columns(groups)


def spec_without(spec: dict, col: str) -> dict:
    return {k: [c for c in v if c != col] for k, v in spec.items() if [c for c in v if c != col]}


def spec_features(spec: dict) -> list:
    return [c for v in spec.values() for c in v]


def coef_table(spec, d, fold_of, groups_of) -> pd.DataFrame:
    """Raw-scale coefficients of each non-spline design column, fitted on each fold's training data."""
    rows = []
    for f in range(v1.N_FOLDS):
        m = v1.LogitModel([spec]).fit(d[fold_of != f])
        for name, c in m.coefficients().items():
            if "_ns" in name:
                continue
            rows.append({"fold": f, "column": name, "coef": c})
    t = pd.DataFrame(rows).groupby("column").coef.agg(["mean", "std", "min", "max"]).reset_index()
    t["feature"] = t.column.str.split("=").str[0]
    t["group"] = t.feature.map(groups_of)
    t["same_sign_all_folds"] = (np.sign(t["min"]) == np.sign(t["max"]))
    t["odds_ratio"] = np.exp(t["mean"])
    return t.sort_values(["group", "column"]).reset_index(drop=True)


def overlap(spec, d) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Correlation (|r| > 0.8) and VIF (> 10) on the design: raw distance and angle in place of their
    spline bases, dummies for categories."""
    raw = {k: v for k, v in spec.items() if k != "spline"}
    raw["num"] = spec.get("spline", []) + raw.get("num", [])
    des = v1.Design([raw]).fit(d)
    X = pd.DataFrame(des._raw(d), columns=des.names)
    X = X.loc[:, X.std() > 0]
    C = X.corr()
    pairs = [{"a": a, "b": b, "r": C.loc[a, b]} for i, a in enumerate(C.columns) for b in C.columns[i + 1:]
             if abs(C.loc[a, b]) > 0.8]
    vif = pd.Series(np.diag(np.linalg.pinv(C.values)), index=C.columns).sort_values(ascending=False)
    return pd.DataFrame(pairs, columns=["a", "b", "r"]), vif.rename("vif").reset_index().rename(columns={"index": "column"})


# ------------------------------------------------------------------------------------ factories
def factory_for(settings: dict, extra=None):
    spec = settings["features"]
    groups = [spec] + ([extra] if extra else [])
    if settings["model"] == "gbm":
        p = settings["gbm_params"]
        return lambda: v1.GBMModel(groups, **p)
    return lambda: v1.LogitModel(groups)


class Isotonic:
    """Main model + isotonic calibration fitted on inner out-of-fold predictions of the training data."""

    def __init__(self, factory, seed=v1.SEED):
        self.factory, self.seed = factory, seed

    def fit(self, df):
        inner = df.match_id.map(v1.make_folds(df.match_id, seed=self.seed + 7)).values
        _, oof, _ = v1.cross_validate(self.factory, df.reset_index(drop=True), inner)
        self.iso = IsotonicRegression(y_min=ISO_BOUNDS[0], y_max=ISO_BOUNDS[1], out_of_bounds="clip").fit(oof, df.goal.values)
        self.model = self.factory().fit(df)
        return self

    def predict(self, df):
        return self.iso.predict(self.model.predict(df))


def main_factory(settings):
    f = factory_for(settings)
    return (lambda: Isotonic(f)) if settings.get("isotonic") else f


# ----------------------------------------------------------------------------------- high-xG check
def binom_interval(p: np.ndarray, rng, q=(5, 95)):
    if len(p) == 0:
        return 0.0, 0.0
    sims = (rng.random((N_SIM, len(p))) < p).sum(1)
    return tuple(float(x) for x in np.percentile(sims, q))


def high_xg_check(d, xg, seed=v1.SEED + 3) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for lo, hi in HIGH_BINS:
        inb = (xg >= lo) & ((xg < hi) | (hi == 1.0))
        splits = [("all", np.ones(len(d), bool))]
        splits += [(f"body: {b}", (d.body_part == b).values) for b in sorted(d.body_part.unique())]
        splits += [("rebound", d.rebound.values.astype(bool)), ("not rebound", ~d.rebound.values.astype(bool))]
        for name, m in splits:
            sel = inb & m
            p = xg[sel]
            g = int(d.goal.values[sel].sum())
            a, b = binom_interval(p, rng)
            rows.append({"bin": f"{lo:.1f}-{hi:.1f}", "split": name, "shots": int(sel.sum()), "goals": g,
                         "predicted": float(p.sum()), "lo90": a, "hi90": b,
                         "verdict": ("" if sel.sum() == 0 else "over-predicts beyond interval" if g < a
                                     else "under-predicts beyond interval" if g > b else "within interval")})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------- stage: select
def stage_select() -> dict:
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    version = data_version()
    d, fold_of = v1.dev_frame(v1.load_shots())
    y = d.goal.values
    cache = {}

    def evaluate(groups, gbm=None, key=None):
        k = key or json.dumps(groups if not gbm else [groups, gbm], sort_keys=True, default=str)
        if k not in cache:
            fac = (lambda: v1.GBMModel(groups, **gbm)) if gbm else (lambda: v1.LogitModel(groups))
            pf, oof, _ = v1.cross_validate(fac, d, fold_of)
            cache[k] = {**run_summary(pf, oof, y), "_oof": oof}
        return cache[k]

    # a) forward selection
    chosen, cur, log = forward_select(lambda g: evaluate(g), ["BASE"], CANDIDATES)
    for t in log:
        print(f"  step {t['step']} +{t['candidate']}: folds better {t['folds_better']}/5, gain {t['mean_gain_pct']:+.2f}%,"
              f" pooled ECE {t['pooled_ece_change']:+.4f} -> {'ADD' if t['added'] else ('meets rule' if t['meets_rule'] else 'no')}",
              flush=True)
    base_run = evaluate(["BASE"])
    # b) fixed combinations, against BASE
    fixed = []
    for combo in (["BASE", "G1", "G3"], ["BASE", "G1", "G2", "G3"]):
        r = evaluate(combo)
        fixed.append({"groups": "+".join(combo), **rule(base_run, r), **{k: r[k] for k in ("log_loss", "log_loss_sd", "brier",
                      "brier_sd", "auc", "auc_sd", "ece", "ece_sd", "pooled_ece", "pooled_ll")}})
    # c) feature level: coefficients, then single-feature drops (added groups only)
    spec = spec_of(chosen)
    groups_of = {c: g for g in ["BASE"] + CANDIDATES for c in spec_features(GROUPS[g])}
    coefs = coef_table(spec, d, fold_of, groups_of)
    drops, cur_spec, cur_run = [], spec, cur
    while True:
        cands = [c for c in spec_features(cur_spec) if groups_of.get(c) in chosen and groups_of.get(c) != "BASE"]
        tried = []
        for c in cands:
            r = evaluate([spec_without(cur_spec, c)])
            tried.append({"feature": c, "group": groups_of[c], **rule(cur_run, r, tol=np.inf), "run": r})
        drops += [{k: v for k, v in t.items() if k != "run"} for t in tried]
        ok = [t for t in tried if (np.array(t["fold_delta"]) < 0).all()]
        if not ok:
            break
        best = max(ok, key=lambda t: t["mean_gain_pct"])
        for t in drops[-len(tried):]:
            t["dropped"] = t["feature"] == best["feature"]
        cur_spec, cur_run = spec_without(cur_spec, best["feature"]), best["run"]
        print(f"  dropped feature {best['feature']}", flush=True)
    spec = cur_spec
    # d) overlap
    pairs, vif = overlap(spec, d)
    # e) boosting comparison on the chosen features
    lr_run = evaluate([spec])
    grid = []
    for p in HGB_GRID:
        r = evaluate([spec], gbm=p)
        grid.append({**p, **{k: r[k] for k in ("log_loss", "log_loss_sd", "ece", "pooled_ece", "pooled_ll")}})
    best = min(grid, key=lambda r: (r["log_loss"], r["max_iter"], r["max_leaf_nodes"]))
    gbm_params = {k: best[k] for k in HGB_GRID[0]}
    gain = (lr_run["log_loss"] - best["log_loss"]) / lr_run["log_loss"]
    choose_gbm = gain >= v1.CHOOSE_GBM_GAIN and best["pooled_ece"] <= lr_run["pooled_ece"]
    reason = (f"best boosting (max_iter {best['max_iter']}, {best['max_leaf_nodes']} leaves, min leaf {best['min_samples_leaf']}) "
              f"log loss {best['log_loss']:.5f} vs logistic {lr_run['log_loss']:.5f} ({gain * 100:+.2f}%; needs >= 1%); "
              f"pooled ECE {best['pooled_ece']:.4f} vs {lr_run['pooled_ece']:.4f}. "
              + ("Chose boosting." if choose_gbm else "Chose the logistic regression."))
    print("  " + reason, flush=True)
    settings = {"model_version": MODEL_VERSION, "data_version": version, "seed": v1.SEED, "groups": chosen,
                "features": spec, "model": "gbm" if choose_gbm else "logistic", "gbm_params": gbm_params if choose_gbm else None,
                "lr_C": v1.LR_C, "isotonic": False}
    main_run = cache[json.dumps([spec] if not choose_gbm else [[spec], gbm_params], sort_keys=True, default=str)]

    # step 3: high-xG check on out-of-fold main xG; isotonic alternative if it over-predicts
    oof_main = main_run["_oof"]
    high = high_xg_check(d, oof_main)
    over = high[(high.split == "all") & (high.verdict == "over-predicts beyond interval")]
    iso = None
    if len(over):
        pf, oof_iso, _ = v1.cross_validate(lambda: Isotonic(factory_for(settings)), d, fold_of)
        iso = {"pooled_ll": v1.metrics(y, oof_iso)["log_loss"], "pooled_ece": v1.ece(y, oof_iso),
               "main_pooled_ll": main_run["pooled_ll"], "main_pooled_ece": main_run["pooled_ece"], **v1.summarise(pf)}
        iso["kept"] = bool(iso["pooled_ll"] < iso["main_pooled_ll"] and iso["pooled_ece"] < iso["main_pooled_ece"])
        settings["isotonic"] = iso["kept"]
        if iso["kept"]:
            oof_main = oof_iso
            high_iso = high_xg_check(d, oof_iso)
            iso["high_after"] = high_iso.to_dict("records")
        print(f"  isotonic: pooled LL {iso['pooled_ll']:.5f} vs {iso['main_pooled_ll']:.5f}, ECE {iso['pooled_ece']:.4f} vs"
              f" {iso['main_pooled_ece']:.4f} -> {'KEEP' if iso['kept'] else 'not kept'}", flush=True)

    # variants and baselines, out-of-fold
    bc = evaluate([spec, "BIG_CHANCE"]) if not choose_gbm else evaluate([spec, "BIG_CHANCE"], gbm=gbm_params)
    cx = evaluate([spec, "CONTEXT"]) if not choose_gbm else evaluate([spec, "CONTEXT"], gbm=gbm_params)
    da = evaluate([v1.DIST_ANGLE])
    pf_mean, oof_mean, _ = v1.cross_validate(v1.MeanModel, d, fold_of)
    mean_run = run_summary(pf_mean, oof_mean, y)
    pd.DataFrame({"event_uid": d.event_uid, "season": d.season, "match_id": d.match_id, "fold": fold_of, "goal": y,
                  "xg_oof": oof_main, "xg_bigchance_oof": bc["_oof"], "xg_context_oof": cx["_oof"],
                  "xg_distance_angle_oof": da["_oof"]}).to_parquet(OUT / "oof_dev.parquet", index=False)

    def strip(r):
        return {k: v for k, v in r.items() if k != "_oof"}
    res = {"settings": settings, "n_dev_shots": len(d), "forward": [{**{k: v for k, v in t.items() if k != "run"},
                                                                      "run": strip(t["run"])} for t in log],
           "base": strip(base_run), "final_selection_run": strip(cur), "fixed": fixed, "coefficients": coefs.to_dict("records"),
           "drops": drops, "overlap_pairs": pairs.to_dict("records"), "vif": vif.to_dict("records"),
           "gbm_grid": grid, "gbm_best": best, "gbm_gain_pct": gain * 100, "choice_reason": reason,
           "high_xg": high.to_dict("records"), "isotonic": iso,
           "dev_cv": {"main": strip(main_run) if not settings["isotonic"] else iso, "bigchance": strip(bc),
                      "context": strip(cx), "distance_angle": strip(da), "mean": mean_run},
           "seconds": round(time.time() - t0, 1)}
    (OUT / "settings.json").write_text(json.dumps(settings, indent=1, sort_keys=True), encoding="utf-8")
    (OUT / "dev_results.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    return res


# -------------------------------------------------------------------------------------- stage: final
def stage_final() -> dict:
    t0 = time.time()
    version = data_version()
    s_path = OUT / "settings.json"
    if not s_path.exists():
        raise SystemExit("run `python src/xg_v11.py select` first")
    s_hash = hashlib.sha256(s_path.read_bytes()).hexdigest()
    marker = OUT / "test_scored.json"
    if marker.exists() and json.loads(marker.read_text())["settings_sha256"] != s_hash:
        raise SystemExit("2026-27 was scored for v1.1 under different settings; refusing to rescore")
    settings = json.loads(s_path.read_text(encoding="utf-8"))
    dev = json.loads((OUT / "dev_results.json").read_text(encoding="utf-8"))
    shots = v1.load_shots()
    d, fold_of = v1.dev_frame(shots)
    test = shots[shots.season.isin(v1.TEST) & ~shots.is_penalty].reset_index(drop=True)
    oof = pd.read_parquet(OUT / "oof_dev.parquet")
    assert (oof.event_uid.values == d.event_uid.values).all()

    # step 4: refit once on all development data, score the test season once with every variant
    main = main_factory(settings)().fit(d)
    bc = factory_for(settings, "BIG_CHANCE")().fit(d)
    cx = factory_for(settings, "CONTEXT")().fit(d)
    da = v1.LogitModel([v1.DIST_ANGLE]).fit(d)
    mean = v1.MeanModel().fit(d)
    p = {"main": main.predict(test), "bigchance": bc.predict(test), "context": cx.predict(test),
         "distance_angle": da.predict(test), "mean": mean.predict(test)}
    y = test.goal.values
    test_res = {k: v1.metrics(y, v) for k, v in p.items()}
    test_res.update({"label": SECOND_LOOK, "n_shots": len(test), "goals": int(y.sum()), "xg_sum": float(p["main"].sum())})
    if not marker.exists():
        marker.write_text(json.dumps({"settings_sha256": s_hash, "scored_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                                      "label": SECOND_LOOK, "data_version": version}, indent=1), encoding="utf-8")
    calib = {"dev": v1.calibration_table(oof.goal, oof.xg_oof), "test": v1.calibration_table(y, p["main"])}
    PLOTS.mkdir(parents=True, exist_ok=True)
    v1.calibration_plot(oof.goal, oof.xg_oof, "v1.1, development seasons 2024-25 and 2025-26, out-of-fold",
                        PLOTS / "calibration_dev_oof.png")
    v1.calibration_plot(y, p["main"], f"v1.1, {SECOND_LOOK}", PLOTS / "calibration_test_second_look.png")
    print(f"  test scored ({time.time() - t0:.0f}s)", flush=True)

    # bootstrap intervals for the main model, as in v1
    pens = shots[shots.season.isin(v1.DEV) & shots.is_penalty]
    k, n = int(pens.goal.sum()), len(pens)
    pen_rate = k / n
    allnp = pd.concat([d, test], ignore_index=True)
    boot_res = {"kept_groups": [settings["features"]],
                "comparison": {"chosen": "gbm" if settings["model"] == "gbm" else "logistic", "gbm_params": settings["gbm_params"]}}
    if settings["isotonic"]:
        raise SystemExit("isotonic main model: bootstrap path not implemented")   # not reached unless step 3 keeps it
    boot, oob, pen_boot = v1.bootstrap(d, allnp, boot_res, pens)
    print(f"  bootstrap done ({time.time() - t0:.0f}s)", flush=True)
    point = np.concatenate([oof.xg_oof.values, p["main"]])
    nd = len(d)
    lo, hi = np.empty(len(allnp)), np.empty(len(allnp))
    for i in range(nd):
        lo[i], hi[i] = np.percentile(boot[oob[:, i], i], [5, 95])
    lo[nd:], hi[nd:] = np.percentile(boot[:, nd:], [5, 95], axis=0)
    lb = v1.logit(boot)
    draws_p = 1 / (1 + np.exp(-(v1.logit(point) + lb - lb.mean(0))))
    pen_rows = shots[shots.is_penalty]
    pen_lo, pen_hi = np.percentile(pen_boot, [5, 95])
    pred = pd.concat([
        pd.DataFrame({"event_uid": allnp.event_uid, "season": allnp.season, "xg": point, "xg_lo": lo, "xg_hi": hi,
                      "xg_bigchance": np.concatenate([oof.xg_bigchance_oof.values, p["bigchance"]]),
                      "xg_context": np.concatenate([oof.xg_context_oof.values, p["context"]])}),
        pd.DataFrame({"event_uid": pen_rows.event_uid, "season": pen_rows.season, "xg": pen_rate, "xg_lo": pen_lo,
                      "xg_hi": pen_hi, "xg_bigchance": pen_rate, "xg_context": pen_rate})], ignore_index=True)
    pred["model_version"], pred["data_version"] = MODEL_VERSION, version
    pred = pred.sort_values(["season", "event_uid"]).reset_index(drop=True)
    pred.to_parquet(OUT / "xg_shot_predictions.parquet", index=False)

    # step 5: tables (finishing = goals minus main xG only; big-chance xG is an extra total, never a rating)
    rng = np.random.default_rng(v1.SEED + 2)
    sims = v1.simulate(draws_p, rng)
    player = finishing_table(shots, allnp, point, draws_p, sims, pred, version)
    team_season = v1.team_season_xg(allnp, point, draws_p, sims, shots, pred, version)
    team_season = add_bigchance_totals(team_season, allnp, pred, ["season", "team_id"], "npxg_bigchance")
    team_match = v1.team_match_xg(shots, pred, version)
    team_match = add_team_match_bigchance(team_match, shots, pred)
    for t in (player, team_season, team_match):
        t["model_version"] = MODEL_VERSION
    player.to_parquet(OUT / "player_season_xg.parquet", index=False)
    team_season.to_parquet(OUT / "team_season_xg.parquet", index=False)
    team_match.to_parquet(OUT / "team_match_xg.parquet", index=False)

    # step 6: sense checks
    changes = biggest_changes(shots, pred, settings, d)
    sense = v1.sense_checks(shots, pred, player).replace("# xG sense checks", "# xG v1.1 sense checks")
    sense += "\n## 10 shots whose xG changed most from v1 to v1.1\n\n" + v1._md(changes, 3) + "\n"
    (OUT / "sense_checks.md").write_text(sense, encoding="utf-8")
    final = {"test": test_res, "penalty": {"scored": k, "taken": n, "rate": pen_rate},
             "calibration": {kk: vv.reset_index().to_dict("records") for kk, vv in calib.items()},
             "biggest_changes": changes.to_dict("records"), "seconds": round(time.time() - t0, 1)}
    (OUT / "final_results.json").write_text(json.dumps(final, indent=1, default=float), encoding="utf-8")
    write_card_section(dev, final, calib)
    return final


def finishing_table(shots, allnp, point, draws_p, sims, pred, version):
    """v1's player-season table (goals minus MAIN xG, with its interval) plus big-chance xG totals.
    Finishing (np_goals_minus_xg, gmx_lo, gmx_hi, gap_beyond_noise) uses `point` = main xG only."""
    player = v1.player_xg(shots, allnp, point, draws_p, sims, pred, version)
    bc = add_bigchance_totals(player[["season", "player_id", "team_id", "is_all_row"]].copy(), allnp, pred, None, "npxg_bigchance")
    player["npxg_bigchance"] = bc.npxg_bigchance.values
    return player


def add_bigchance_totals(t, allnp, pred, keys, col):
    xbc = allnp.event_uid.map(pred.set_index("event_uid").xg_bigchance)
    s = allnp.assign(_x=xbc.values)
    if keys:
        return t.merge(s.groupby(keys)._x.sum().rename(col).reset_index(), on=keys, how="left").fillna({col: 0.0})
    team = s.groupby(["season", "player_id", "team_id"])._x.sum()
    alls = s.groupby(["season", "player_id"])._x.sum()
    vals = [alls.get((r.season, int(r.player_id)), 0.0) if r.is_all_row else team.get((r.season, int(r.player_id), int(r.team_id)), 0.0)
            for r in t.itertuples()]
    t[col] = vals
    return t


def add_team_match_bigchance(tm, shots, pred):
    s = shots.merge(pred[["event_uid", "xg_bigchance"]], on="event_uid")
    s = s[~s.is_penalty]
    agg = s.groupby(["match_id", "team_id"]).xg_bigchance.sum()
    tm["npxg_bigchance_for"] = [agg.get((m, t), 0.0) for m, t in zip(tm.match_id, tm.team_id)]
    tm["npxg_bigchance_against"] = [agg.get((m, t), 0.0) for m, t in zip(tm.match_id, tm.opponent_id)]
    return tm


def biggest_changes(shots, pred, settings, d):
    """The 10 non-penalty shots with the largest |xG v1.1 - xG v1|, with the features that moved them:
    the largest logit contributions of features new in v1.1 (full development-data fit, relative to the
    training mean of each feature)."""
    old = pd.read_parquet(MODEL_DIR / "xg_shot_predictions.parquet")[["event_uid", "xg"]].rename(columns={"xg": "xg_v1"})
    m = pd.read_parquet(v1.CLEAN / "matches_all.parquet", columns=["match_id", "home_team", "away_team"])
    s = shots[~shots.is_penalty].merge(pred[["event_uid", "xg"]], on="event_uid").merge(old, on="event_uid").merge(m, on="match_id")
    s["change"] = s.xg - s.xg_v1
    top = s.reindex(s.change.abs().sort_values(ascending=False).index).head(10).copy()
    new = [c for c in spec_features(settings["features"]) if c not in spec_features(feature_columns(["BASE"]))]
    reasons = []
    if settings["model"] == "logistic" and new:
        full = v1.LogitModel([settings["features"]]).fit(d)
        X = full.design.transform(top)
        contrib = pd.DataFrame(X * full.lr.coef_[0], columns=full.design.names, index=top.index)
        for i in top.index:
            parts = {}
            for col in contrib.columns:
                f = col.split("=")[0].split("_ns")[0]
                if f in new:
                    parts[f] = parts.get(f, 0.0) + contrib.loc[i, col]
            best = sorted(parts.items(), key=lambda kv: -abs(kv[1]))[:3]
            reasons.append("; ".join(f"{f}={_fmt(top.loc[i, f])} ({c:+.2f} logit)" for f, c in best))
    else:
        reasons = ["model refit (no new features)"] * len(top)
    top["moved_by"] = reasons
    top["match"] = top.home_team + " v " + top.away_team
    return top[["season", "match", "minute", "player_name", "team", "situation", "body_part", "distance_m", "xg_v1", "xg",
                "change", "moved_by"]].rename(columns={"xg": "xg_v1.1"}).reset_index(drop=True)


def _fmt(v):
    if isinstance(v, (bool, np.bool_)):
        return "yes" if v else "no"
    if isinstance(v, (float, np.floating)):
        return f"{v:.1f}"
    return str(v)


# --------------------------------------------------------------------------------------- model card
def write_card_section(dev, final, calib):
    md = v1._md
    st = dev["settings"]
    fw = pd.DataFrame(dev["forward"])
    fw_t = pd.DataFrame({
        "step": fw.step, "base": fw.base, "+ group": fw.candidate,
        **{f"fold {i + 1} Δ": fw.fold_delta.map(lambda v, i=i: f"{v[i]:+.5f}") for i in range(v1.N_FOLDS)},
        "folds better": fw.folds_better.map(lambda v: f"{v}/5"), "mean gain": fw.mean_gain_pct.map("{:+.2f}%".format),
        "pooled ECE Δ": fw.pooled_ece_change.map("{:+.4f}".format), "meets rule": fw.meets_rule.map({True: "yes", False: "no"}),
        "added": fw.added.map({True: "**yes**", False: "no"})})
    fx = pd.DataFrame(dev["fixed"])
    fx_t = pd.DataFrame({"combination": fx.groups, **{f"fold {i + 1} Δ": fx.fold_delta.map(lambda v, i=i: f"{v[i]:+.5f}") for i in range(5)},
                         "mean gain vs BASE": fx.mean_gain_pct.map("{:+.2f}%".format),
                         "log loss": fx.log_loss.map("{:.5f}".format) + " ± " + fx.log_loss_sd.map("{:.5f}".format),
                         "AUC": fx.auc.map("{:.4f}".format), "pooled ECE": fx.pooled_ece.map("{:.4f}".format),
                         "meets rule vs BASE": fx.meets_rule.map({True: "yes", False: "no"})})
    co = pd.DataFrame(dev["coefficients"])
    co_t = co[["group", "column", "mean", "std", "min", "max", "odds_ratio", "same_sign_all_folds"]]
    dr = pd.DataFrame(dev["drops"])
    dr_t = (pd.DataFrame({"feature": dr.feature, "group": dr.group, "folds better without it": dr.folds_better.map(lambda v: f"{v}/5"),
                          "mean gain if dropped": dr.mean_gain_pct.map("{:+.3f}%".format),
                          "dropped": dr.get("dropped", pd.Series(False, index=dr.index)).fillna(False).map({True: "yes", False: "no"})})
            if len(dr) else pd.DataFrame())
    pairs = pd.DataFrame(dev["overlap_pairs"])
    vif = pd.DataFrame(dev["vif"])
    grid = pd.DataFrame(dev["gbm_grid"])[["max_iter", "max_leaf_nodes", "min_samples_leaf", "log_loss", "pooled_ece"]]
    high = pd.DataFrame(dev["high_xg"])
    v1res = json.loads((MODEL_DIR / "final_results.json").read_text(encoding="utf-8"))["test"]
    t = final["test"]
    names = [("main", "main (xg)"), ("bigchance", "xg_bigchance (analysis only)"), ("context", "xg_context"),
             ("distance_angle", "baseline: distance + angle"), ("mean", "baseline: training mean rate")]
    side = []
    for k, label in names:
        r = {"model": label}
        for mname, col in (("log_loss", "log loss"), ("brier", "Brier"), ("auc", "AUC"), ("ece", "ECE")):
            r[f"{col} v1.1"] = t[k][mname]
            r[f"{col} v1"] = v1res[k][mname] if k in v1res else np.nan
        side.append(r)
    side = pd.DataFrame(side)
    dv = dev["dev_cv"]
    dev_t = pd.DataFrame([{"model": label, "log loss": dv[k]["log_loss"], "Brier": dv[k]["brier"], "AUC": dv[k]["auc"],
                           "ECE (fold mean)": dv[k]["ece"], "ECE (pooled)": dv[k].get("pooled_ece", np.nan)} for k, label in names])
    iso = dev["isotonic"]
    feats = st["features"]
    lines = [CARD_MARKER.lstrip("\n").replace("# xG v1.1", "").rstrip(), "", "# xG v1.1", "",
             f"- **Model version:** {MODEL_VERSION} (v1 above is kept unchanged; v1.1 outputs are in data/model/xg_v1.1/)",
             f"- **Data version:** {st['data_version']}",
             f"- **Current model:** config/xg_model.json names the model the app and later work should read.",
             f"- **Code:** src/xg_v11.py (`select`, then `final`), reusing src/xg_model.py and src/xg_features.py", "",
             "## Why the selection rule changed", "",
             "v1 kept a group only if it cut mean log loss by at least 0.5%. G1 (0.35%) and G3 (0.47%) improved log loss and",
             "calibration but missed that size threshold, so v1 used BASE only. The threshold rewards the size of an",
             "average gain, not its reliability. v1.1 asks for consistency instead: a group is kept if it lowers log loss",
             f"in **all 5** folds and does not raise the pooled out-of-fold ECE by more than {ECE_TOL}. Groups are added by",
             "forward selection: at each step every remaining group is tried and the one with the largest mean gain that",
             "meets the rule is added, until none does. Same 5 grouped folds and seed as v1; development seasons only.", "",
             "## Forward selection (change in log loss per fold; negative = better)", "", md(fw_t), "",
             f"**Groups kept: {', '.join(st['groups'])}.**", "",
             "Fixed combinations, for reference (against BASE):", "", md(fx_t), "",
             "## Feature level", "",
             "Coefficients on the raw scale (log-odds per unit, or vs the reference level), fitted in each of the 5",
             "training folds. Spline terms for distance and angle are not shown.", "", md(co_t, 3), "",
             "Single-feature drops (only features in the added groups; a feature is dropped only if removing it lowers",
             "log loss in all 5 folds):", "", md(dr_t) if len(dr_t) else "No added groups, so nothing to test.", "",
             "Features in the v1.1 main model:", ""]
    for kind, label in (("spline", "natural cubic splines"), ("num", "numeric"), ("bin", "binary"), ("cat", "categorical")):
        if feats.get(kind):
            lines.append(f"- {label}: {', '.join(feats[kind])}")
    lines += ["", "Overlap (on the design with raw distance and angle, dummies for categories; reported, nothing dropped for it):", "",
              ("Pairs with |r| > 0.8:\n\n" + md(pairs, 3)) if len(pairs) else "No pair of columns has |r| > 0.8.", "",
              ("VIF above 10:\n\n" + md(vif[vif.vif > 10], 1)) if (vif.vif > 10).any() else
              f"No column has VIF above 10 (largest: {vif.column.iloc[0]}, {vif.vif.iloc[0]:.1f}).", "",
              "## Model comparison", "",
              "Logistic regression vs gradient boosting (scikit-learn HistGradientBoosting, as in v1; xG non-increasing in",
              "distance), grid extended to smaller models (4 and 6 leaves, 100 trees):", "", md(grid, 5), "",
              f"{dev['choice_reason']}", "",
              "## Variants (all on the chosen features)", "",
              "- **xg** (main): the chosen model. Used for npxG, xA and finishing (goals minus xG).",
              "- **xg_bigchance**: main + the big-chance label. **Analysis only; never used for finishing ratings.** The",
              "  label is a human judgment made by the data provider's analyst, and it may be influenced by how the chance",
              "  ended (a shot that goes in is easier to call a big chance in hindsight), so a model that uses it partly",
              "  sees the outcome.",
              "- **xg_context**: main + CONTEXT (score state, minute, home/away, players on the pitch for each team).", "",
              "Development cross-validation (out-of-fold):", "", md(dev_t, 5), "",
              "## High-xG check (development data, out-of-fold, before the test season was scored)", "",
              "90% interval = 5th to 95th percentile of goals simulated from the predicted probabilities (outcome",
              "randomness only).", "", md(high, 2), ""]
    if iso is None:
        lines += ["The main model did not over-predict beyond the interval in any of the three bins, so no isotonic",
                  "alternative was fitted.", ""]
    else:
        lines += [f"The main model over-predicts beyond the interval in at least one bin, so an isotonic-calibrated",
                  f"alternative was fitted (isotonic regression on inner out-of-fold predictions of each training fold,",
                  f"bounded to {ISO_BOUNDS[0]}-{ISO_BOUNDS[1]}). Pooled out-of-fold log loss {iso['pooled_ll']:.5f} vs"
                  f" {iso['main_pooled_ll']:.5f}, ECE {iso['pooled_ece']:.4f} vs {iso['main_pooled_ece']:.4f}:"
                  f" **{'kept' if iso['kept'] else 'not kept'}** (it must improve both).", ""]
    lines += [f"## Test season: {SECOND_LOOK}", "",
              "Every choice above was fixed and its settings hashed (data/model/xg_v1.1/test_scored.json) before 2026-27",
              "was scored, once, by models refitted once on all development data. 2026-27 was already scored once for v1,",
              "so these are not untouched test results: the v1 result was known when v1.1's rule was revised.", "",
              md(side, 5), "",
              f"{SECOND_LOOK}: {t['goals']} non-penalty goals vs {t['xg_sum']:.1f} npxG (v1: {v1res['xg_sum']:.1f}).", "",
              "Calibration, main model (10 equal-width bins); plots in data/model/xg_v1.1/plots/:", ""]
    for k, label in (("dev", "Development, out-of-fold"), ("test", SECOND_LOOK)):
        c = calib[k].reset_index().rename(columns={"index": "bin"})
        lines += [f"{label}:", "", md(c, 3), ""]
    lines += ["## Outputs", "",
              "- data/model/xg_v1.1/xg_shot_predictions.parquet: event_uid, season, xg, xg_lo, xg_hi, xg_bigchance, xg_context,",
              "  model_version, data_version; all seasons, development seasons out-of-fold; penalties as in v1",
              "- data/model/xg_v1.1/player_season_xg.parquet, team_match_xg.parquet, team_season_xg.parquet: v1's columns plus",
              "  big-chance xG totals; finishing columns use the main xg only",
              f"- intervals: {v1.N_BOOT} bootstrap refits of the main model, as in v1", ""]
    head = CARD.read_text(encoding="utf-8")
    head = head.split(CARD_MARKER)[0]
    CARD.write_text(head.rstrip("\n") + "\n\n" + "\n".join(lines), encoding="utf-8", newline="\n")


def main() -> int:
    stage = sys.argv[1] if len(sys.argv) > 1 else ""
    if stage == "select":
        r = stage_select()
        print(json.dumps(r["settings"], indent=1))
    elif stage == "final":
        f = stage_final()
        print(json.dumps({k: v for k, v in f["test"].items()}, indent=1, default=float))
    else:
        print(__doc__)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
