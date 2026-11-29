"""System fit, Part A: feature screen on 2024-25 ONLY, and amendment 1 to the pre-registration.

    python src/system_fit_screen.py run          forest + gradient boosting, permutation importance (checkpointed per outcome)
    python src/system_fit_screen.py amend        apply the selection rule and write AMENDMENT 1 (refuses to overwrite)

Target: for outfield player-matches (>= 30 minutes, roles-v1 season role) in 2024-25, the deviation from the player's
2024-25 minutes-weighted season average, for outcome (1) (primary), (4) and (5). No 2025-26 or 2026-27 outcome is read:
the frame is filtered to 2024-25 before any outcome column is touched.
"""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import system_fit as sf  # noqa: E402
import system_fit_prereg as reg  # noqa: E402

OUT = sf.OUT / "screen"
SEASON = "2024-25"
SEED = 20241
N_REPEATS = 20
MAX_ADD = 6
CORR_MAX = 0.8
OUTCOMES = {"y1_rating_p90": "(1) pv-v1.1 rating value per 90 (primary)", "y4_pcoe_p100": "(4) PCOE per 100 passes",
            "y5_npxg_xa_p90": "(5) non-penalty xG + xA per 90"}
ROLES = list(range(1, 9))
ARCH = None                      # archetype levels, set from the data

# pre-registered covariates (M0 / M1): one entry per screened "feature group"
PREREG = {"role": [f"role_{r}" for r in ROLES], "depth": ["depth"], "home": ["home"],
          **{f"opp_axis{i}": [f"opp_axis{i}"] for i in range(1, 6)},
          **{g: [g] for g in ("leading", "trailing", "man_up", "man_down")},
          **{f"own_axis{i}": [f"own_axis{i}_lpo"] for i in range(1, 6)}}
NEW = ["own_archetype", "own_tempo", "own_pressing", "own_field_tilt", "own_counter_share", "own_width", "own_crossing",
       "own_block_height", "own_offside_trap", "mates_rating_p90", "target_cf_started", "opp_strength", "days_rest",
       "minutes_prev7", "since_manager_change"]
DEFINITIONS = {
    "own_archetype": "the team's style archetype: the frozen style-ratings-v1 Gaussian mixture applied to the team's "
                     "season-to-date mean axis scores (earlier matches only, the player's own actions removed via "
                     "context_lpo, shrunk toward the previous-season team mean with 5 pseudo-matches)",
    "own_tempo": "passes per minute of possession (passes per possession / seconds per possession x 60); same "
                 "season-to-date, leave-player-out, shrunk mean",
    "own_pressing": "pressing intensity = log PPDA (lower = more intense); season-to-date LPO shrunk mean",
    "own_field_tilt": "field tilt (share of final-third touches); season-to-date LPO shrunk mean",
    "own_counter_share": "share of the team's possessions classified 'counter' (phases v1.5); season-to-date shrunk mean "
                         "over earlier matches (phases are not rebuilt without the player, so earlier matches include "
                         "the player's actions; nothing from the current match)",
    "own_width": "1 - share of final-third entries through the centre; season-to-date LPO shrunk mean",
    "own_crossing": "crosses per final-third entry; season-to-date LPO shrunk mean",
    "own_block_height": "mix-adjusted defensive block height (m, block_height_mix_m); season-to-date LPO shrunk mean",
    "own_offside_trap": "sqrt(offside_trap_usage); season-to-date LPO shrunk mean",
    "mates_rating_p90": "teammates' pv-v1.1 rating value in THIS match, the player's own actions excluded, per 90 "
                        "minutes of match length. CONCURRENT (not pre-match): uses no action of the player and no goal, "
                        "but is measured in the same match",
    "target_cf_started": "1 if another starter of the player's team in this match has roles-v1 season role 8 "
                         "(target centre-forward); known from the line-up before kick-off",
    "opp_strength": "opponent's non-penalty xG difference per match over its earlier allowed matches (up to 38, across "
                    "seasons), shrunk toward 0 with 5 pseudo-matches; pre-match",
    "days_rest": "days since the player's previous Premier League match in the data (capped at 14; first match = 14)",
    "minutes_prev7": "the player's Premier League minutes in the 7 days before kick-off (other competitions are not "
                     "in the data)",
    "since_manager_change": "the team's matches under its current manager before this match, capped at 10 (a manager "
                            "in post at the team's first match in the data counts as 10)",
}


def log(m):
    print(time.strftime("%H:%M:%S"), m, flush=True)


def load() -> tuple[pd.DataFrame, dict]:
    f = pd.read_parquet(sf.OUT / "player_match_frame.parquet")
    f = f[(f.season == SEASON) & f.unit].copy()                      # 2024-25 only, before any outcome is used
    assert set(f.season) == {SEASON}
    f["role"] = f.role.astype(int)
    for r in ROLES:
        f[f"role_{r}"] = (f.role == r).astype(float)
    arch = sorted(f.own_archetype.unique())
    for a in arch:
        f[f"arch_{a}"] = (f.own_archetype == a).astype(float)
    groups = dict(PREREG)
    for n in NEW:
        groups[n] = [f"arch_{a}" for a in arch] if n == "own_archetype" else [n]
    return f.reset_index(drop=True), groups


def target(f: pd.DataFrame, y: str) -> pd.Series:
    ok = f[y].notna()
    w = f.minutes.where(ok, 0)
    num = (f[y].fillna(0) * w).groupby(f.player_id).transform("sum")
    den = w.groupby(f.player_id).transform("sum")
    return (f[y] - num / den).where(ok)


def wmse(y, p, w):
    return float(np.sum(w * (y - p) ** 2) / np.sum(w))


def perm_importance(model, X: pd.DataFrame, y, w, groups: dict, rng, repeats=N_REPEATS) -> dict:
    base = wmse(y, model.predict(X), w)
    out = {}
    for g, cols in groups.items():
        inc = []
        for _ in range(repeats):
            Xp = X.copy()
            idx = rng.permutation(len(X))
            Xp[cols] = X[cols].values[idx]
            inc.append(wmse(y, model.predict(Xp), w) - base)
        out[g] = float(np.mean(inc))
    return out


def fold_data(y):
    import xg_model
    f, groups = load()
    cols = [c for g in groups.values() for c in g]
    d = f.assign(t=target(f, y)).dropna(subset=["t"]).reset_index(drop=True)
    Xa = d[cols].astype(float)
    X = Xa.fillna(Xa.mean())
    folds = xg_model.make_folds(f.match_id, k=5, seed=SEED)
    return d, X, d.t.values, d.minutes.values, d.match_id.map(folds).values, groups


def fit_forest(X, y, w):
    from sklearn.ensemble import RandomForestRegressor
    return RandomForestRegressor(n_estimators=500, min_samples_leaf=50, random_state=SEED, n_jobs=1).fit(X, y, sample_weight=w)


def _fold_job(args):
    """One outcome x fold: forest + gradient boosting, held-out R2 and permutation importance (checkpointed)."""
    from sklearn.ensemble import HistGradientBoostingRegressor
    y, k = args
    out = OUT / "folds" / f"{y}_fold{k}.json"
    if out.exists():
        return json.loads(out.read_text())
    d, X, t, w, fold, groups = fold_data(y)
    tr, te = fold != k, fold == k
    rf = fit_forest(X[tr], t[tr], w[tr])
    hgb = HistGradientBoostingRegressor(random_state=SEED, min_samples_leaf=50, max_iter=300, learning_rate=0.05)
    hgb.fit(X[tr], t[tr], sample_weight=w[tr])
    p_rf, p_hgb = rf.predict(X[te]), hgb.predict(X[te])
    base = wmse(t[te], np.average(t[tr], weights=w[tr]), w[te])
    imp_rf = perm_importance(rf, X[te], t[te], w[te], groups, np.random.default_rng(SEED + k))
    imp_hgb = perm_importance(hgb, X[te], t[te], w[te], groups, np.random.default_rng(SEED + 100 + k))
    rec = {"y": y, "fold": k, "r2_rf": 1 - wmse(t[te], p_rf, w[te]) / base, "r2_hgb": 1 - wmse(t[te], p_hgb, w[te]) / base,
           "imp_rf": imp_rf, "imp_hgb": imp_hgb, "sse_rf": float(np.sum(w[te] * (t[te] - p_rf) ** 2)),
           "sse_hgb": float(np.sum(w[te] * (t[te] - p_hgb) ** 2)), "sst": float(np.sum(w[te] * (t[te] - np.average(t, weights=w)) ** 2)),
           "n_test": int(te.sum()), "n": int(len(d)), "players": int(d.player_id.nunique()), "matches": int(d.match_id.nunique())}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec, indent=1), encoding="utf-8")
    return rec


def _role_job(args):
    """Outcome (1), one fold: importance of the top features within each role and partial dependence by role."""
    k, top = args
    out = OUT / "folds" / f"roles_fold{k}.json"
    if out.exists():
        return json.loads(out.read_text())
    d, X, t, w, fold, groups = fold_data("y1_rating_p90")
    tr, te = fold != k, fold == k
    rf = fit_forest(X[tr], t[tr], w[tr])                  # same seed and data as _fold_job: the same forest
    rows, pdr = [], []
    for r in ROLES:
        m = te & (d.role.values == r)
        if m.sum() < 30:
            continue
        imp = perm_importance(rf, X[m], t[m], w[m], {g: groups[g] for g in top}, np.random.default_rng(SEED + 7 * k + r))
        rows += [{"fold": k, "role": r, "feature": g, "importance": v, "n": int(m.sum())} for g, v in imp.items()]
        for g in top:
            if g in ("own_archetype", "role"):
                continue
            c = groups[g][0]
            grid = np.unique(np.nanquantile(X[c].values, np.linspace(0.05, 0.95, 9)))
            Xm = X[m].copy()
            for v in grid:
                Xm[c] = v
                pdr.append({"fold": k, "role": r, "feature": g, "x": float(v), "pd": float(np.average(rf.predict(Xm), weights=w[m]))})
    rec = {"rows": rows, "pd": pdr}
    out.write_text(json.dumps(rec), encoding="utf-8")
    return rec


def correlations(f, groups) -> pd.DataFrame:
    pre_cols = [c for g in PREREG.values() for c in g]
    rows = []
    for n in NEW:
        best, with_ = 0.0, None
        for c in groups[n]:
            for p in pre_cols:
                a, b = f[c].astype(float), f[p].astype(float)
                ok = a.notna() & b.notna()
                if a[ok].std() == 0 or b[ok].std() == 0:
                    continue
                r = float(np.corrcoef(a[ok], b[ok])[0, 1])
                if abs(r) > abs(best):
                    best, with_ = r, p
        rows.append({"feature": n, "max_abs_corr": abs(best), "corr": best, "with": with_})
    return pd.DataFrame(rows)


def stage_run(workers=5):
    from concurrent.futures import ProcessPoolExecutor
    OUT.mkdir(parents=True, exist_ok=True)
    f, groups = load()
    jobs = [(y, k) for y in OUTCOMES for k in range(5)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        recs = list(pool.map(_fold_job, jobs))
    pooled = {}
    for y in OUTCOMES:
        rs = [r for r in recs if r["y"] == y]
        rows = []
        for r in rs:
            rows += [{"outcome": y, "fold": r["fold"], "feature": g, "imp_rf": r["imp_rf"][g], "imp_hgb": r["imp_hgb"][g]} for g in groups]
            rows.append({"outcome": y, "fold": r["fold"], "feature": "__r2__", "imp_rf": r["r2_rf"], "imp_hgb": r["r2_hgb"]})
            log(f"  {y} fold {r['fold']}: RF R2 {r['r2_rf']:.4f}, HGB R2 {r['r2_hgb']:.4f}")
        pd.DataFrame(rows).to_csv(OUT / f"importance_{y}.csv", index=False)
        sst = sum(r["sst"] for r in rs)
        pooled[y] = {"rf": 1 - sum(r["sse_rf"] for r in rs) / sst, "hgb": 1 - sum(r["sse_hgb"] for r in rs) / sst,
                     "fold_r2_rf": [r["r2_rf"] for r in sorted(rs, key=lambda r: r["fold"])],
                     "n": rs[0]["n"], "players": rs[0]["players"], "matches": rs[0]["matches"]}
    (OUT / "pooled_r2.json").write_text(json.dumps(pooled, indent=1), encoding="utf-8")
    imp = pd.read_csv(OUT / "importance_y1_rating_p90.csv")
    top = list(imp[imp.feature != "__r2__"].groupby("feature").imp_rf.mean().sort_values(ascending=False).index[:10])
    with ProcessPoolExecutor(max_workers=5) as pool:
        rr = list(pool.map(_role_job, [(k, top) for k in range(5)]))
    ir = pd.DataFrame([x for r in rr for x in r["rows"]]).groupby(["role", "feature"]).agg(
        importance=("importance", "mean"), lo=("importance", "min"), hi=("importance", "max"), n=("n", "sum")).reset_index()
    ir.to_csv(OUT / "importance_by_role.csv", index=False)
    pdr = pd.DataFrame([x for r in rr for x in r["pd"]]).groupby(["role", "feature", "x"]).pd.mean().reset_index()
    pdr.to_csv(OUT / "partial_dependence_by_role.csv", index=False)
    correlations(f, groups).to_csv(OUT / "correlations.csv", index=False)
    log("screen done; top 10 (outcome 1): " + ", ".join(top))


def summary() -> dict:
    pooled = json.loads((OUT / "pooled_r2.json").read_text())
    cor = pd.read_csv(OUT / "correlations.csv").set_index("feature")
    res = {}
    for y in OUTCOMES:
        imp = pd.read_csv(OUT / f"importance_{y}.csv")
        imp = imp[imp.feature != "__r2__"]
        g = imp.groupby("feature")
        res[y] = pd.DataFrame({"mean_rf": g.imp_rf.mean(), "min_rf": g.imp_rf.min(), "max_rf": g.imp_rf.max(),
                               "folds_pos_rf": g.imp_rf.apply(lambda s: int((s > 0).sum())),
                               "mean_hgb": g.imp_hgb.mean(), "folds_pos_hgb": g.imp_hgb.apply(lambda s: int((s > 0).sum()))}
                              ).sort_values("mean_rf", ascending=False)
    s1 = res["y1_rating_p90"]
    cand = s1.loc[[n for n in NEW if n in s1.index]].copy()
    cand = cand.join(cor[["max_abs_corr", "with"]])
    cand["passes"] = (cand.folds_pos_rf == 5) & (cand.max_abs_corr < CORR_MAX)
    added = list(cand[cand.passes].sort_values("mean_rf", ascending=False).index[:MAX_ADD])
    return {"pooled": pooled, "tables": res, "candidates": cand, "added": added}


def stage_amend():
    body = json.loads(reg.CFG.read_text(encoding="utf-8"))
    if "amendment_1" in body:
        raise SystemExit("amendment 1 already written; never overwritten")
    reg.verify()
    s = summary()
    cand = s["candidates"]
    am = {
        "title": "AMENDMENT 1: screened features",
        "written": time.strftime("%Y-%m-%d"),
        "status": "written after the 2024-25 feature screen and BEFORE any system-fit model was fitted or any 2025-26 / "
                  "2026-27 outcome was read; the registration above is unchanged",
        "screen": {
            "data": "2024-25 only: outfield player-matches with >= 30 minutes and a roles-v1 season role",
            "target": "deviation from the player's 2024-25 minutes-weighted season average; outcomes (1) primary, (4), (5)",
            "model": "RandomForestRegressor(500 trees, min_samples_leaf 50, seed 20241, other settings default), minutes-weighted; "
                     "5-fold match-grouped CV (xg_model.make_folds, seed 20241); permutation importance on the held-out "
                     "fold (20 repeats, increase in minutes-weighted MSE; multi-column features permuted together); "
                     "HistGradientBoosting cross-check",
            "rule": "a candidate not already pre-registered is added only if its permutation importance for outcome (1) is "
                    "> 0 in all 5 folds AND its |Pearson correlation| with every pre-registered covariate is < 0.8; "
                    "ranked by mean importance; at most 6",
            "held_out_r2": {y: round(v["rf"], 5) for y, v in s["pooled"].items()},
            "candidates_outcome_1": {n: {"mean_importance": float(r.mean_rf), "fold_min": float(r.min_rf),
                                         "fold_max": float(r.max_rf), "folds_positive": int(r.folds_pos_rf),
                                         "max_abs_corr_with_preregistered": round(float(r.max_abs_corr), 3),
                                         "passes": bool(r.passes)} for n, r in cand.iterrows()},
        },
        "features_added": [{"name": n, "definition": DEFINITIONS[n]} for n in s["added"]],
        "how_added": ("each added feature enters M0 as a main effect and M1 (and so M2) as role x feature interactions; "
                      "standardised with development means and SDs (categorical: dummy coded, reference = first level)"
                      if s["added"] else "no feature passed the rule: M0, M1 and M2 are as registered"),
        "fit_score_values": ("added team features are set to team T's latest pre-match value (before its most recent match "
                             "up to round 10); added player / situation / opponent features to their development means"
                             if s["added"] else "unchanged"),
    }
    body["amendment_1"] = am
    body["amendment_1_sha256"] = hashlib.sha256(reg.canonical(am)).hexdigest()
    reg.CFG.write_text(json.dumps(body, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print("amendment 1 written; features added:", s["added"] or "none", "; sha256", body["amendment_1_sha256"])


if __name__ == "__main__":
    st = sys.argv[1] if len(sys.argv) > 1 else ""
    {"run": stage_run, "amend": stage_amend}.get(st, lambda: print(__doc__))()
