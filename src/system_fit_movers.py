"""Mover test, exactly as pre-registered (config/system_fit_preregistration.json + amendment 1), scored ONCE.

    python src/system_fit_movers.py list      the movers (registered definition), counts, guard status
    python src/system_fit_movers.py fits      pre-move-only fits: into 2025-26 on 2024-25; into 2026-27 on 2024-25 + 2025-26
    python src/system_fit_movers.py diag      variance diagnostic of experienced own-team style (no outcome read)
    python src/system_fit_movers.py score     ONE-TIME scoring through system_fit_guard.score_test_once("mover_test")

Registered definition: a player's team in a season = the team with most minutes (ALL rows excluded); a mover changed
team between consecutive seasons with >= 900 minutes before (old team) and >= 450 after (new team; 2026-27 rounds 1-10).
The model's units are OUTFIELD player-matches (registration: goalkeepers excluded), so goalkeeper movers have no
role, depth or model prediction and are not evaluated (listed and counted separately).

Prediction rows (registered): pre-move role and depth, home 0.5, opponent style 0 (league average; amendment 1's
opponent strength also 0), game-state shares at the mover's pre-move means, plus the mover's pre-move random effects.
Targets: the mover's minutes-weighted outcome over post-move player-matches (>= 30 minutes) with the new team
(= total value / total minutes x 90 for the per-90 outcomes). Baselines use the same >= 30-minute units.
EXPLORATORY (not pre-registered): the same with M1, own-team style = the new team's pre-match style rating before its
first post-move match.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import system_fit as sf  # noqa: E402
import system_fit_model as sm  # noqa: E402
import system_fit_prereg as reg  # noqa: E402

OUT = sf.OUT / "movers"
FITS = OUT / "fits"
WINDOWS = {"2024-25 -> 2025-26": ("2024-25", "2025-26", ["2024-25"]),
           "2025-26 -> 2026-27": ("2025-26", "2026-27", ["2024-25", "2025-26"])}
UNDERPOWERED = "2025-26 -> 2026-27"
N_BOOT, SEED = 2000, 20252
METHODS = ["M0 (kept)", "B1", "B2", "B3"]


def log(m):
    print(time.strftime("%H:%M:%S"), m, flush=True)


# ------------------------------------------------------------------------------------------------- movers
def movers() -> pd.DataFrame:
    ps = pd.read_parquet(sf.ROOT / "data" / "clean" / "player_tables" / "player_season.parquet",
                         columns=["season", "player_id", "player_name", "team_id", "team", "is_all_row", "minutes"])
    ps = ps[~ps.is_all_row]
    smb = pd.read_parquet(sf.ROOT / "data" / "roles" / "season_memberships.parquet")
    gk = pd.read_parquet(sf.ROOT / "data" / "roles" / "goalkeepers.parquet")
    dev_u = smb[smb.season.isin(sf.DEV)]
    smb["depth"] = (smb.onball_mean_x - dev_u.onball_mean_x.mean()) / dev_u.onball_mean_x.std()
    rows = []
    for w, (a, b, _) in WINDOWS.items():
        A = ps[ps.season == a].sort_values("minutes").drop_duplicates("player_id", keep="last")
        B = ps[ps.season == b].sort_values("minutes").drop_duplicates("player_id", keep="last")
        m = A.merge(B, on="player_id", suffixes=("_before", "_after"))
        mv = m[(m.team_id_before != m.team_id_after) & (m.minutes_before >= 900) & (m.minutes_after >= 450)].copy()
        mv["window"] = w
        rows.append(mv)
    mv = pd.concat(rows, ignore_index=True)
    mv = mv.rename(columns={"player_name_before": "player_name", "team_before": "old_team", "team_after": "new_team",
                            "team_id_before": "old_team_id", "team_id_after": "new_team_id", "season_before": "season_before",
                            "season_after": "season_after"}).drop(columns=["player_name_after", "is_all_row_before", "is_all_row_after"])
    key = lambda d: d.set_index(["season_before", "player_id", "old_team_id"]).index  # noqa: E731
    mv["goalkeeper"] = key(mv).isin(gk.set_index(["season", "player_id", "team_id"]).index)
    u = smb.rename(columns={"season": "season_before", "team_id": "old_team_id"})[
        ["season_before", "player_id", "old_team_id", "role", "depth"]]
    mv = mv.merge(u, on=["season_before", "player_id", "old_team_id"], how="left")
    mv["evaluated"] = ~mv.goalkeeper & mv.role.notna()
    return mv.sort_values(["window", "player_name"]).reset_index(drop=True)


def stage_list():
    OUT.mkdir(parents=True, exist_ok=True)
    mv = movers()
    mv.to_csv(OUT / "movers.csv", index=False, encoding="utf-8")
    done = json.loads(reg.MARKER.read_text(encoding="utf-8")) if reg.MARKER.exists() else {}
    status = {"mover_test_already_scored": "mover_test" in done, "marker_keys": sorted(done),
              "counts": mv.groupby("window").agg(movers=("player_id", "size"), goalkeepers=("goalkeeper", "sum"),
                                                 evaluated=("evaluated", "sum")).reset_index().to_dict(orient="records")}
    (OUT / "status_before.json").write_text(json.dumps(status, indent=1, default=int), encoding="utf-8")
    log(json.dumps(status, indent=1, default=int))
    return mv


# ------------------------------------------------------------------------------------------- pre-move fits
def units() -> pd.DataFrame:
    return sm.load_units()


def _fit_job(args):
    w, y, m = args
    FITS.mkdir(parents=True, exist_ok=True)
    f = FITS / f"{w[:7]}_{y}_{m}.pkl"
    if f.exists():
        return w, y, m, "cached"
    import pickle
    U = units()
    pre = U[U.season.isin(WINDOWS[w][2])].reset_index(drop=True)      # PRE-MOVE data only
    assert not set(pre.season) - set(WINDOWS[w][2])
    des = sm.Design(pre, sm.added_features())
    r = sm.fit_mixed(pre, y, m, des, pre.minutes.mean())
    r["design"], r["fit_seasons"] = des, WINDOWS[w][2]
    f.write_bytes(pickle.dumps(r))
    return w, y, m, f"ok {r['ok']} converged {r.get('converged')} n {r.get('n')} ({r.get('seconds')}s)"


def stage_fits(workers=5):
    from concurrent.futures import ProcessPoolExecutor
    jobs = [(w, y, m) for m in ("M1", "M0") for w in WINDOWS for y in sm.OUTCOMES]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for w, y, m, msg in pool.map(_fit_job, jobs):
            log(f"pre-move fit [{w}] {y} {m}: {msg}")


def load_fit(w, y, m):
    return sm.load_fit(FITS / f"{w[:7]}_{y}_{m}.pkl")


# ------------------------------------------------------------------------------------------- predictions
def first_match_style() -> pd.DataFrame:
    """Each team's pre-match style rating (axes 1-5) before its first match of each season."""
    pre = pd.read_parquet(sf.cl.OUT / "style_ratings_prematch.parquet")
    pre = pre[pre.metric.str.startswith("axis")]
    first = pre.sort_values(["date", "match_id"]).groupby(["season", "team_id", "metric"]).head(1)
    return first.pivot_table(index=["season", "team_id"], columns="metric", values="a_mean").reset_index()


def model_rows(mv: pd.DataFrame, U: pd.DataFrame, style: pd.DataFrame) -> pd.DataFrame:
    """One prediction row per evaluated mover (registered covariate values; own style = new team's first-match style)."""
    rows = []
    for r in mv.itertuples(index=False):
        pre = U[(U.season == r.season_before) & (U.player_id == r.player_id) & (U.team_id == r.old_team_id)]
        w = pre.minutes.values
        gs = {g: float(np.average(pre[g].values, weights=w)) for g in sm.GS}
        st = style[(style.season == r.season_after) & (style.team_id == r.new_team_id)]
        row = {"player_id": r.player_id, "role": int(r.role), "depth": float(r.depth), "home": 0.5,
               **{c: 0.0 for c in sm.OPP}, **gs, "opp_strength": 0.0,
               **{f"own_axis{i}_lpo": float(st[f"axis{i}"].iloc[0]) for i in range(1, 6)}}
        rows.append(row)
    return pd.DataFrame(rows)


def wmean(v, w):
    ok = ~np.isnan(v)
    return float(np.sum(v[ok] * w[ok]) / np.sum(w[ok])) if ok.any() else np.nan


def baselines(mv, U, y, post_frame):
    """B1 (pre-move per-90), B2 (new team's role average, pre-move season; league role average if none), and the
    B3 predictors (pre-move per-90, old team's role average without the mover, new team's role average, league role
    average)."""
    out = []
    for r in mv.itertuples(index=False):
        s = U[U.season == r.season_before]
        own = s[(s.player_id == r.player_id) & (s.team_id == r.old_team_id)]
        role = s[s.role == r.role]
        league = wmean(role[y].values, role.minutes.values)
        new = role[role.team_id == r.new_team_id]
        old = role[(role.team_id == r.old_team_id) & (role.player_id != r.player_id)]
        b1 = wmean(own[y].values, own.minutes.values)
        b2 = wmean(new[y].values, new.minutes.values) if len(new) else league
        oldr = wmean(old[y].values, old.minutes.values) if len(old) else league
        out.append({"B1": b1, "B2": b2, "old_role_avg": oldr, "new_role_avg": b2, "league_role_avg": league,
                    "b2_fallback_league": len(new) == 0})
    return pd.DataFrame(out)


def b3_loo(X: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Leave-one-mover-out OLS (intercept + 4 predictors) over the movers being evaluated."""
    n = len(t)
    A = np.column_stack([np.ones(n), X])
    p = np.full(n, np.nan)
    for i in range(n):
        k = np.arange(n) != i
        ok = k & ~np.isnan(t) & ~np.isnan(A).any(1)
        beta = np.linalg.lstsq(A[ok], t[ok], rcond=None)[0]
        p[i] = A[i] @ beta
    return p


def wrmse(t, p, w):
    ok = ~np.isnan(t) & ~np.isnan(p)
    return float(np.sqrt(np.sum(w[ok] * (t[ok] - p[ok]) ** 2) / np.sum(w[ok])))


def compare(T: pd.DataFrame, model_col: str, idx: np.ndarray, boot: np.ndarray) -> dict:
    """RMSE by method on the rows idx, the best baseline, and the paired bootstrap of RMSE(model) - RMSE(best)."""
    d = T.iloc[idx].reset_index(drop=True)
    t, w = d.actual.values, d.post_minutes.values
    preds = {m: d[m].values for m in [model_col, "B1", "B2", "B3"]}
    rm = {m: wrmse(t, p, w) for m, p in preds.items()}
    best = min(["B1", "B2", "B3"], key=lambda m: rm[m])
    n = len(d)
    diffs, per = [], {m: [] for m in preds}
    for b in boot:
        j = b                                                 # resampled movers (same draws for every method)
        for m in preds:
            per[m].append(wrmse(t[j], preds[m][j], w[j]))
        diffs.append(per[model_col][-1] - per[best][-1])
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    beats_all = all(rm[model_col] < rm[m] for m in ("B1", "B2", "B3"))
    return {"n": int(n), "rmse": rm, "best_baseline": best, "diff_vs_best": rm[model_col] - rm[best],
            "diff_ci95": [float(lo), float(hi)], "beats_all_baselines": bool(beats_all),
            "success": bool(beats_all and hi < 0),
            "rmse_ci95": {m: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for m, v in per.items()}}


def boot_draws(n_max: int) -> np.ndarray:
    """2,000 resamples of movers (seed 20252), drawn once for the pooled set; window-level comparisons draw their own
    with the same seed for their own size."""
    return np.random.default_rng(SEED).integers(0, n_max, size=(N_BOOT, n_max))


def score_all(dry: bool = False) -> dict:
    mv_all = movers()
    mv = mv_all[mv_all.evaluated].reset_index(drop=True)
    U = units()
    F = pd.read_parquet(sf.OUT / "player_match_frame.parquet")
    out_dir = OUT
    if dry:                       # DRY RUN: every post-move-season outcome replaced by noise; nothing real is read
        out_dir = OUT / "dryrun_noise"
        out_dir.mkdir(parents=True, exist_ok=True)
        post = F.season.isin([b for _, b, _ in WINDOWS.values()]).values
        rng = np.random.default_rng(1)
        for y in sm.OUTCOMES:
            F.loc[post, y] = rng.normal(0, 1, post.sum())
    style = first_match_style()
    results, tables = {"primary": {}, "secondary": {}, "exploratory_M1": {}}, []
    for y in sm.OUTCOMES:
        rows = []
        for w in WINDOWS:
            m = mv[mv.window == w].reset_index(drop=True)
            X = model_rows(m, U, style)
            f0, f1 = load_fit(w, y, "M0"), load_fit(w, y, "M1")
            p0 = sm.predict(f0, X, f0["design"])
            p1 = sm.predict(f1, X, f1["design"])
            B = baselines(m, U, y, F)
            post = []
            for r in m.itertuples(index=False):        # POST-MOVE outcomes: read only here, inside the guard
                q = F[(F.season == r.season_after) & (F.player_id == r.player_id) & (F.team_id == r.new_team_id)
                      & (F.minutes >= 30)]
                qq = q[q[y].notna()]
                post.append((wmean(qq[y].values, qq.minutes.values), float(qq.minutes.sum()), len(qq)))
            t = pd.DataFrame(post, columns=["actual", "post_minutes", "post_matches"])
            pre_val = B.B1.values
            rows.append(pd.concat([m[["window", "player_id", "player_name", "old_team", "new_team", "minutes_before",
                                      "minutes_after", "role", "depth"]], t,
                                   pd.DataFrame({"M0 (kept)": p0, "M1 (EXPLORATORY)": p1, "pre_move": pre_val}), B], axis=1))
        T = pd.concat(rows, ignore_index=True)
        T["y"] = y
        Xb = T[["B1", "old_role_avg", "new_role_avg", "league_role_avg"]].values
        T["B3"] = b3_loo(Xb, T.actual.values)                       # pooled leave-one-mover-out (primary)
        n = len(T)
        boot = np.random.default_rng(SEED).integers(0, n, size=(N_BOOT, n))
        res = {"pooled": compare(T, "M0 (kept)", np.arange(n), boot)}
        ex = {"pooled_vs_baselines": compare(T, "M1 (EXPLORATORY)", np.arange(n), boot)}
        d01 = []
        t_, w_ = T.actual.values, T.post_minutes.values
        for b in boot:
            d01.append(wrmse(t_[b], T["M1 (EXPLORATORY)"].values[b], w_[b]) - wrmse(t_[b], T["M0 (kept)"].values[b], w_[b]))
        ex["M1_minus_M0"] = {"diff": wrmse(t_, T["M1 (EXPLORATORY)"].values, w_) - wrmse(t_, T["M0 (kept)"].values, w_),
                             "ci95": [float(np.percentile(d01, 2.5)), float(np.percentile(d01, 97.5))]}
        for w in WINDOWS:                                             # secondary: each window, B3 refitted within it
            ix = np.flatnonzero(T.window.values == w)
            Tw = T.iloc[ix].reset_index(drop=True).copy()
            Tw["B3"] = b3_loo(Tw[["B1", "old_role_avg", "new_role_avg", "league_role_avg"]].values, Tw.actual.values)
            bw = np.random.default_rng(SEED).integers(0, len(Tw), size=(N_BOOT, len(Tw)))
            res[w] = compare(Tw, "M0 (kept)", np.arange(len(Tw)), bw)
            res[w]["label"] = "UNDERPOWERED (labelled in advance)" if w == UNDERPOWERED else ""
            ex[w] = compare(Tw, "M1 (EXPLORATORY)", np.arange(len(Tw)), bw)
            T.loc[ix, "B3_window"] = Tw.B3.values
        if y == "y1_rating_p90":
            results["primary"] = {"outcome": y, **res["pooled"],
                                  "verdict": "SUCCESS" if res["pooled"]["success"] else "FAILURE"}
            results["secondary"][y] = {w: res[w] for w in WINDOWS}
        else:
            results["secondary"][y] = {"pooled": res["pooled"], **{w: res[w] for w in WINDOWS}}
        results["exploratory_M1"][y] = ex
        tables.append(T)
    per = pd.concat(tables, ignore_index=True)
    for m in ["M0 (kept)", "M1 (EXPLORATORY)", "B1", "B2", "B3"]:
        per[f"err {m}"] = per[m] - per.actual
    per.to_csv(out_dir / "per_mover.csv", index=False, encoding="utf-8")
    (out_dir / "results.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    return results


def stage_score():
    import system_fit_guard as guard
    done = json.loads(reg.MARKER.read_text(encoding="utf-8")) if reg.MARKER.exists() else {}
    assert "mover_test" not in done, "the mover test was already scored; it is never scored again"
    for w in WINDOWS:
        for y in sm.OUTCOMES:
            for m in ("M0", "M1"):
                assert (FITS / f"{w[:7]}_{y}_{m}.pkl").exists(), "pre-move fits missing"
    r = guard.score_test_once("mover_test", score_all)
    p = r["primary"]
    log(f"PRIMARY {p['verdict']}: RMSE {json.dumps({k: round(v, 5) for k, v in p['rmse'].items()})}, best baseline "
        f"{p['best_baseline']}, diff {p['diff_vs_best']:.5f} 95% CI {np.round(p['diff_ci95'], 5).tolist()}")


# ------------------------------------------------------------------------------------------- diagnostic
def var_shares(x: pd.Series, groups: pd.Series) -> dict:
    tot = float(((x - x.mean()) ** 2).sum())
    within = float(((x - x.groupby(groups).transform("mean")) ** 2).sum())
    return {"within_share": within / tot, "between_share": 1 - within / tot}


def stage_diag():
    """Own-team pre-match style experienced by players (own_axisK_lpo, units >= 30 minutes; no outcome is read)."""
    F = pd.read_parquet(sf.OUT / "player_match_frame.parquet")
    dev = F[F.dev & (F.minutes >= 30) & F.role.notna()]
    rows = []
    for i in range(1, 6):
        x = dev[f"own_axis{i}_lpo"]
        ts = dev.season + "|" + dev.team_id.astype(str)
        a = var_shares(x, ts)
        b = var_shares(x, dev.team_id)
        rows.append({"scope": "development units", "axis": i, "within_team_season": a["within_share"],
                     "between_team_seasons": a["between_share"], "between_teams (seasons pooled)": b["between_share"]})
    mv = movers()
    mv = mv[mv.evaluated]
    parts = []
    for r in mv.itertuples(index=False):
        b = F[(F.season == r.season_before) & (F.player_id == r.player_id) & (F.team_id == r.old_team_id) & (F.minutes >= 30)]
        a = F[(F.season == r.season_after) & (F.player_id == r.player_id) & (F.team_id == r.new_team_id) & (F.minutes >= 30)]
        parts.append(b.assign(period="before", mover=r.player_id))
        parts.append(a.assign(period="after", mover=r.player_id))
    M = pd.concat(parts, ignore_index=True)
    for i in range(1, 6):
        x = M[f"own_axis{i}_lpo"]
        g = M.mover.astype(str) + "|" + M.period
        s = var_shares(x, g)
        pm = M.groupby(["mover", "period"])[f"own_axis{i}_lpo"].mean().unstack()
        within_sd = float(np.sqrt((x - x.groupby(g).transform("mean")).pow(2).mean()))
        rows.append({"scope": "movers (before vs after)", "axis": i, "within_team_season": s["within_share"],
                     "between_team_seasons": s["between_share"],
                     "mean_abs_change_at_move": float((pm.after - pm.before).abs().mean()),
                     "within_period_sd": within_sd})
    d = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    d.to_csv(OUT / "variance_diagnostic.csv", index=False)
    log(chr(10) + d.round(3).to_string())


def stage_hash():
    import hashlib
    import pv_v11 as pv
    files = sorted(p for p in OUT.rglob("*") if p.is_file() and p.name != "output_hashes.json")
    rec = {p.relative_to(sf.ROOT).as_posix(): pv.sha_file(p) for p in files}
    out = {"files": rec, "manifest_sha256": hashlib.sha256(json.dumps(rec, sort_keys=True).encode()).hexdigest()}
    (OUT / "output_hashes.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    log(f"{len(rec)} mover files hashed; manifest {out['manifest_sha256']}")


if __name__ == "__main__":
    st = sys.argv[1] if len(sys.argv) > 1 else ""
    {"list": stage_list, "fits": stage_fits, "dryrun": lambda: print(json.dumps(score_all(dry=True)["primary"], indent=1)), "diag": stage_diag, "score": stage_score, "hash": stage_hash}.get(
        st, lambda: print(__doc__))()
