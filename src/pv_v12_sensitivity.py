"""EXPLORATORY sensitivity of registered results to pv-v1.2 ratings (registered results unchanged; no test guard is run).

    python src/pv_v12_sensitivity.py frame   player-match frame with outcome (1) recomputed from pv-v1.2 (only penalty rows differ)
    python src/pv_v12_sensitivity.py cv      (a) system-fit v1 CV keep table, outcome (1): M0 / M1 / M2, the same 5 folds and rule
    python src/pv_v12_sensitivity.py movers  (b) mover test primary comparison: M0 vs B1, B2, B3, pooled, 2,000 bootstrap (seed 20252),
                                             the same pre-move-only fits (refitted on the pv-v1.2 outcome)
    python src/pv_v12_sensitivity.py v3      (c) v3 H-B residual slope (seed 20272) and the combined robustness model (seed 20282)
Outputs: data/model/pv_v1_2/sensitivity/ ; label "exploratory sensitivity (pv-v1.2 outcome)".
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pv_v12 as v12  # noqa: E402

ROOT = v12.ROOT
OUT = v12.OUT / "sensitivity"
LABEL = "exploratory sensitivity (pv-v1.2 outcome); registered results unchanged"
Y = "y1_rating_p90"
log = v12.log


def save(name, obj):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(json.dumps(obj, indent=1, default=float), encoding="utf-8")


def stage_frame():
    import system_fit as sf
    F = pd.read_parquet(sf.OUT / "player_match_frame.parquet")
    a = pd.read_parquet(v12.OUT / "action_values.parquet", columns=["match_id", "player_id", "rating_value", "is_penalty"])
    b = pd.read_parquet(v12.v11.OUT / "action_values.parquet", columns=["rating_value"])
    a["delta"] = a.rating_value.values - b.rating_value.values
    d = a[a.is_penalty & a.player_id.notna()].groupby(["match_id", a.player_id.astype("int64")]).delta.sum().rename("delta").reset_index()
    F = F.merge(d, on=["match_id", "player_id"], how="left")
    F["delta"] = F.delta.fillna(0.0)
    F[Y] = F[Y] + F.delta * 90.0 / F.minutes
    F = F.drop(columns="delta")
    OUT.mkdir(parents=True, exist_ok=True)
    F.to_parquet(OUT / "player_match_frame_pv12.parquet", index=False)
    log(f"frame: {len(F)} rows; player-matches with a penalty change {int((d.delta != 0).sum())}")


def units12() -> pd.DataFrame:
    f = pd.read_parquet(OUT / "player_match_frame_pv12.parquet")
    f = f[f.unit].copy()
    f["role"] = f.role.astype(int)
    return f.reset_index(drop=True)


def _cv_job(k):
    import system_fit_model as sm
    import xg_model
    U = units12()
    dev = U[U.season.isin(sm.DEV)].reset_index(drop=True)
    folds = xg_model.make_folds(dev.match_id, k=5, seed=sm.SEED_FOLDS)
    fold = dev.match_id.map(folds).values
    tr, te = dev[fold != k], dev[fold == k]
    des = sm.Design(tr, sm.added_features())
    out = []
    for m in ("M0", "M1", "M2"):
        f = OUT / "cv" / f"{m}_fold{k}.json"
        if f.exists():
            out.append(json.loads(f.read_text()))
            continue
        r = sm.fit_mixed(tr, Y, m, des, tr.minutes.mean())
        rec = {"model": m, "fold": k, "ok": r["ok"]}
        if r["ok"]:
            p = sm.predict(r, te, des)
            rec.update({"rmse": sm.wrmse(te[Y].values, p, te.minutes.values), "converged": r["converged"]})
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(rec), encoding="utf-8")
        out.append(rec)
    return out


def stage_cv(workers=5):
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=workers) as pool:
        recs = [r for rs in pool.map(_cv_job, range(5)) for r in rs]
    cv = pd.DataFrame(recs)
    r = {m: cv[cv.model == m].sort_values("fold") for m in ("M0", "M1", "M2")}
    ok = {m: len(r[m]) == 5 and r[m].ok.all() and r[m].converged.fillna(False).all() for m in r}
    beats = lambda a, b: ok[a] and ok[b] and bool((r[a].rmse.values < r[b].rmse.values).all())  # noqa: E731
    m1 = beats("M1", "M0")
    kept = ("M2" if beats("M2", "M1") else "M1") if m1 else "M0"
    reg = pd.read_csv(ROOT / "data" / "system_fit" / "cv_keep_table.csv")
    reg = reg[reg.y == Y].iloc[0]
    res = {"label": LABEL, "outcome": Y, "kept": kept, "M1_beats_M0_all_folds": m1, "converged": ok,
           "rmse": {m: r[m].rmse.round(6).tolist() for m in r}, "registered_kept": reg.kept,
           "registered_rmse": {m: [float(reg[f"{m}_fold{k}"]) for k in range(5)] for m in ("M0", "M1", "M2")},
           "conclusion_changes": kept != reg.kept}
    save("a_cv_keep.json", res)
    log(f"(a) kept {kept} (registered {reg.kept}); M1 beats M0 in all folds: {m1}; folds M0 {res['rmse']['M0']} M1 {res['rmse']['M1']}")


def stage_movers():
    import system_fit_model as sm
    import system_fit_movers as sfm
    t0 = time.time()
    mv_all = sfm.movers()
    mv = mv_all[mv_all.evaluated].reset_index(drop=True)
    U = units12()
    F = pd.read_parquet(OUT / "player_match_frame_pv12.parquet")
    style = sfm.first_match_style()
    rows = []
    for w, (_, _, seasons) in sfm.WINDOWS.items():
        m = mv[mv.window == w].reset_index(drop=True)
        pre = U[U.season.isin(seasons)].reset_index(drop=True)
        des = sm.Design(pre, sm.added_features())
        f0 = sm.fit_mixed(pre, Y, "M0", des, pre.minutes.mean())
        X = sfm.model_rows(m, U, style)
        p0 = sm.predict(f0, X, des)
        B = sfm.baselines(m, U, Y, F)
        post = []
        for r in m.itertuples(index=False):
            q = F[(F.season == r.season_after) & (F.player_id == r.player_id) & (F.team_id == r.new_team_id) & (F.minutes >= 30)]
            qq = q[q[Y].notna()]
            post.append((sfm.wmean(qq[Y].values, qq.minutes.values), float(qq.minutes.sum())))
        t = pd.DataFrame(post, columns=["actual", "post_minutes"])
        rows.append(pd.concat([m[["window", "player_id", "player_name"]], t, pd.DataFrame({"M0 (kept)": p0}), B], axis=1))
    T = pd.concat(rows, ignore_index=True)
    T["B3"] = sfm.b3_loo(T[["B1", "old_role_avg", "new_role_avg", "league_role_avg"]].values, T.actual.values)
    n = len(T)
    boot = np.random.default_rng(sfm.SEED).integers(0, n, size=(sfm.N_BOOT, n))
    res = sfm.compare(T, "M0 (kept)", np.arange(n), boot)
    reg = json.loads((ROOT / "data" / "system_fit" / "movers" / "results.json").read_text(encoding="utf-8"))["primary"]
    verdict = "SUCCESS" if res["success"] else "FAILURE"
    T.to_csv(OUT / "b_movers_per_mover.csv", index=False, encoding="utf-8")
    save("b_movers.json", {"label": LABEL, **res, "verdict_rule_applied": verdict, "registered_verdict": reg["verdict"],
                           "registered_rmse": reg["rmse"], "registered_diff_ci95": reg["diff_ci95"],
                           "conclusion_changes": verdict != reg["verdict"]})
    log(f"(b) RMSE {({k: round(v, 4) for k, v in res['rmse'].items()})}; best {res['best_baseline']}; diff {res['diff_vs_best']:+.4f} "
        f"{np.round(res['diff_ci95'], 4)} -> {verdict} (registered {reg['verdict']}) ({time.time() - t0:.0f}s)")


def stage_v3():
    import system_fit_v3 as v3
    import system_fit_v3_robust as rb
    T = pd.read_csv(OUT / "b_movers_per_mover.csv")
    pm = pd.read_csv(ROOT / "data" / "system_fit_v3" / "per_mover.csv")
    cov = pd.read_csv(ROOT / "data" / "system_fit_v3_robust" / "h_b_mover_covariates.csv")
    T["resid"] = T.actual - T["M0 (kept)"]
    d = pm[["window", "player_id", "mismatch", "resid_weight"]].merge(T[["window", "player_id", "resid"]], on=["window", "player_id"])
    d = d.merge(cov[["window", "player_id", "unusualness", "relative_mismatch", "level_change"]], on=["window", "player_id"])
    assert len(d) == 52
    x, y, w = d.mismatch.values, d.resid.values, d.resid_weight.values
    b = v3.wls(x, y, w)
    ci, nb = v3.slope_boot(x, y, w, v3.SEED_B)
    ok = d.level_change.notna().values
    comb = rb.fit("combined", {"relative_mismatch": d.relative_mismatch.values[ok], "unusualness": d.unusualness.values[ok],
                               "level_change": d.level_change.values[ok]}, y[ok], w[ok])
    regb = json.loads((ROOT / "data" / "system_fit_v3" / "h_b.json").read_text(encoding="utf-8"))["primary"]
    regc = json.loads((ROOT / "data" / "system_fit_v3_robust" / "h_b_confounding.json").read_text(encoding="utf-8"))["fits"]["d: combined"]
    verdict = "SUCCESS" if b[1] < 0 and ci[1] < 0 else "FAILURE"
    res = {"label": LABEL, "h_b_slope": float(b[1]), "h_b_ci95": ci, "n_boot_used": nb, "verdict_rule_applied": verdict,
           "registered": {"slope": regb["slope"], "ci95": regb["slope_ci95"], "verdict": "SUCCESS"},
           "combined_model": comb["coef"], "registered_combined": regc["coef"],
           "conclusion_changes": {"h_b": verdict != "SUCCESS",
                                  "combined_unusualness_sign_and_ci": (comb["coef"]["unusualness"]["ci95"][1] < 0) !=
                                  (regc["coef"]["unusualness"]["ci95"][1] < 0),
                                  "combined_relative_mismatch_ci_includes_0":
                                      comb["coef"]["relative_mismatch"]["ci95"][0] < 0 < comb["coef"]["relative_mismatch"]["ci95"][1]}}
    save("c_v3.json", res)
    log(f"(c) H-B slope {b[1]:+.4f} {np.round(ci, 4)} -> {verdict}; combined: " +
        "; ".join(f"{k} {v['slope']:+.4f} {np.round(v['ci95'], 4)}" for k, v in comb["coef"].items()))


if __name__ == "__main__":
    {"frame": stage_frame, "cv": stage_cv, "movers": stage_movers, "v3": stage_v3}.get(
        sys.argv[1] if len(sys.argv) > 1 else "", lambda: print(__doc__))()
