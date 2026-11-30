"""System fit v3, exactly as registered in config/system_fit_v3_preregistration.json.

    python src/system_fit_v3.py dry        the whole pipeline with targets permuted across movers (code check; no guard)
    python src/system_fit_v3.py score      H-A and H-B, each scored ONCE through system_fit_v3_prereg.score_once
    python src/system_fit_v3.py illus      exploratory: five named players vs the 20 current teams' role templates
    python src/system_fit_v3.py settings   settings.json and output hashes

All Step 2 results are labelled "pre-registered, previously used sample" (the movers' value outcomes were seen in the
mover test). Data: 2024-25, 2025-26 and 2026-27 rounds 1-10 (the roles-v1 counts contain nothing later).
"""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import roles as rl  # noqa: E402
import system_fit_v3_prereg as reg  # noqa: E402

OUT = ROOT / "data" / "system_fit_v3"
DRY = OUT / "dryrun_permuted"
DEV = ["2024-25", "2025-26"]
LABEL = "pre-registered, previously used sample"
FEATURES = rl.RAW
GROUPS = {"full": rl.RAW, "zones": rl.ON + rl.DF, "action_mix": rl.MIX, "pass_profile": rl.PROF}
N_BOOT, SEED_A, SEED_B = 2000, 20271, 20272
W_GRID = np.round(np.arange(0, 101) / 100, 2)
OUTCOMES = ["y1_rating_p90", "y2_pass_p90", "y3_carry_p90", "y4_pcoe_p100", "y5_npxg_xa_p90", "y6_def_adj_p90"]
NAMED = ["Bruno Fernandes", "Cole Palmer", "Florian Wirtz", "Martin Ødegaard", "Bukayo Saka"]
MIN_MATCH = 30


def log(m):
    print(time.strftime("%H:%M:%S"), m, flush=True)


# ------------------------------------------------------------------------------------------------ profiles
def counts() -> pd.DataFrame:
    c = rl.load_counts()
    c = c[(c.minutes >= MIN_MATCH) & ~c.is_gk].copy()
    assert set(c.season) <= {"2024-25", "2025-26", "2026-27"}
    return c


def team_season_profiles(c: pd.DataFrame) -> pd.DataFrame:
    """Raw roles-v1 features per (season, player, team) from summed counts of >= 30-minute non-GK player-matches."""
    key = ["season", "player_id", "team_id"]
    S = c.groupby(key)[rl.COUNT_COLS].sum()
    F = rl.features(S)
    F["minutes"] = S.minutes
    return F


class Profiles:
    def __init__(self):
        self.c = counts()
        self.F = team_season_profiles(self.c)
        smb = pd.read_parquet(ROOT / "data" / "roles" / "season_memberships.parquet")
        self.smb = smb
        units = smb.set_index(["season", "player_id", "team_id"])
        dev = units[units.index.get_level_values(0).isin(DEV)].index.intersection(self.F.index)
        D = self.F.loc[dev, FEATURES]
        self.mu, self.sd = D.mean(), D.std(ddof=1)
        self.n_dev_units = len(dev)
        U = units.join(self.F[["minutes"]].rename(columns={"minutes": "m30"}), how="inner")
        self.units = U.reset_index()

    def z(self, season, player_id, team_id) -> np.ndarray | None:
        k = (season, int(player_id), int(team_id))
        if k not in self.F.index:
            return None
        return ((self.F.loc[k, FEATURES] - self.mu) / self.sd).to_numpy(float)

    def zmat(self, keys) -> np.ndarray:
        return ((self.F.loc[keys, FEATURES] - self.mu) / self.sd).to_numpy(float)

    def template(self, seasons, team_id, role, exclude_player) -> tuple[np.ndarray, str, int]:
        U = self.units
        sel = U[U.season.isin(seasons) & (U.team_id == team_id) & (U.role == role) & (U.player_id != exclude_player)]
        src = "team"
        if sel.empty:
            sel = U[U.season.isin(seasons[:1]) & (U.role == role) & (U.player_id != exclude_player)]
            src = "league role mean"
        Z = self.zmat(list(zip(sel.season, sel.player_id, sel.team_id)))
        return np.average(Z, axis=0, weights=sel.m30.to_numpy()), src, len(sel)

    def unstd(self, zvec) -> pd.Series:
        return pd.Series(zvec, index=FEATURES) * self.sd + self.mu


def dist(u, v, cols=None) -> np.ndarray:
    idx = [FEATURES.index(c) for c in (cols or FEATURES)]
    d = np.asarray(u)[..., idx] - np.asarray(v)[..., idx]
    return np.sqrt((d ** 2).mean(axis=-1))


# ------------------------------------------------------------------------------------------------ movers
def mover_frame(P: Profiles) -> tuple[pd.DataFrame, dict]:
    mv = pd.read_csv(ROOT / "data" / "system_fit" / "movers" / "movers.csv")
    mv = mv[mv.evaluated].reset_index(drop=True)
    assert len(mv) == 52
    P1, A, P2, src, ntm = [], [], [], [], []
    for r in mv.itertuples(index=False):
        p1, a = P.z(r.season_before, r.player_id, r.old_team_id), P.z(r.season_after, r.player_id, r.new_team_id)
        assert p1 is not None and a is not None, r.player_name
        t, s, n = P.template([r.season_before], r.new_team_id, int(r.role), r.player_id)   # PRE-MOVE season only
        P1.append(p1), A.append(a), P2.append(t), src.append(s), ntm.append(n)
    mv["template_source"], mv["template_players"] = src, ntm
    mv["post_minutes_profile"] = [P.F.loc[(r.season_after, r.player_id, r.new_team_id), "minutes"] for r in mv.itertuples()]
    return mv, {"P1": np.array(P1), "actual": np.array(A), "P2": np.array(P2)}


def loo_w(P1, P2, A) -> tuple[np.ndarray, float]:
    """w_i on the grid minimising the mean full distance over the other movers; and the all-mover w."""
    D = np.stack([dist(w * P1 + (1 - w) * P2, A) for w in W_GRID])          # grid x movers
    tot = D.sum(1)
    n = D.shape[1]
    wi = np.array([W_GRID[np.argmin((tot - D[:, i]) / (n - 1))] for i in range(n)])
    return wi, float(W_GRID[np.argmin(tot)])


def paired_ci(a, b, seed, n_boot=N_BOOT):
    """95% percentile interval of mean(a) - mean(b) over mover resamples."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n_boot, len(a)))
    d = a[idx].mean(1) - b[idx].mean(1)
    return [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]


def h_a(mv, M, wi) -> dict:
    P1, P2, A = M["P1"], M["P2"], M["actual"]
    P3 = wi[:, None] * P1 + (1 - wi[:, None]) * P2
    out = {"label": LABEL, "n": len(mv), "w_i": {"min": float(wi.min()), "median": float(np.median(wi)),
                                                 "max": float(wi.max()), "mean": float(wi.mean())}}
    for g, cols in GROUPS.items():
        d = {k: dist(v, A, cols) for k, v in (("P1", P1), ("P2", P2), ("P3", P3))}
        out[g] = {"mean_distance": {k: float(v.mean()) for k, v in d.items()},
                  "P3_minus_P1": float(d["P3"].mean() - d["P1"].mean()), "P3_minus_P1_ci95": paired_ci(d["P3"], d["P1"], SEED_A),
                  "P2_minus_P1": float(d["P2"].mean() - d["P1"].mean()), "P2_minus_P1_ci95": paired_ci(d["P2"], d["P1"], SEED_A)}
        if g == "full":
            out["per_mover_distances"] = {k: v.tolist() for k, v in d.items()}
    out["by_window"] = {}
    for w, ix in mv.groupby("window").groups.items():
        ix = np.asarray(ix)
        d1, d3, d2 = dist(P1[ix], A[ix]), dist(P3[ix], A[ix]), dist(P2[ix], A[ix])
        out["by_window"][w] = {"n": len(ix), "mean_distance": {"P1": float(d1.mean()), "P2": float(d2.mean()), "P3": float(d3.mean())},
                               "P3_minus_P1_ci95": paired_ci(d3, d1, SEED_A), "P2_minus_P1_ci95": paired_ci(d2, d1, SEED_A)}
    f = out["full"]
    lo, hi = f["P3_minus_P1_ci95"]
    out["verdict"] = "SUCCESS" if f["P3_minus_P1"] < 0 and hi < 0 else "FAILURE"
    return out


def wls(x, y, w):
    X = np.column_stack([np.ones_like(x), x])
    W = w / w.mean()
    beta = np.linalg.lstsq(X * np.sqrt(W)[:, None], y * np.sqrt(W), rcond=None)[0]
    return beta


def slope_boot(x, y, w, seed, n_boot=N_BOOT):
    rng = np.random.default_rng(seed)
    n = len(x)
    s = []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        if np.ptp(x[i]) == 0:
            continue
        s.append(wls(x[i], y[i], w[i])[1])
    s = np.array(s)
    return [float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))], len(s)


def residuals(mv) -> pd.DataFrame:
    pm = pd.read_csv(ROOT / "data" / "system_fit" / "movers" / "per_mover.csv")
    pm = pm[pm.y.isin(OUTCOMES)]
    pm["residual"] = pm["actual"] - pm["M0 (kept)"]
    R = pm.pivot_table(index=["window", "player_id"], columns="y", values="residual")
    Wt = pm[pm.y == OUTCOMES[0]].set_index(["window", "player_id"]).post_minutes
    k = list(zip(mv.window, mv.player_id))
    return R.loc[k].reset_index(drop=True), Wt.loc[k].to_numpy(float)


def h_b(mv, M, R, wt) -> dict:
    out = {"label": LABEL, "n": len(mv), "weights": "post-move minutes (per_mover.csv post_minutes)"}
    mism = {g: dist(M["P1"], M["P2"], cols) for g, cols in GROUPS.items()}
    out["mismatch_full"] = {"mean": float(mism["full"].mean()), "min": float(mism["full"].min()), "max": float(mism["full"].max())}
    res = {}
    for y in OUTCOMES:
        for g in (GROUPS if y == OUTCOMES[0] else ["full"]):
            x, yy = mism[g], R[y].to_numpy(float)
            b = wls(x, yy, wt)
            ci, nb = slope_boot(x, yy, wt, SEED_B)
            res[f"{y}|{g}"] = {"intercept": float(b[0]), "slope": float(b[1]), "slope_ci95": ci, "n_boot_used": nb}
    out["fits"] = res
    p = res[f"{OUTCOMES[0]}|full"]
    out["primary"] = p
    out["verdict"] = "SUCCESS" if p["slope"] < 0 and p["slope_ci95"][1] < 0 else "FAILURE"
    out["mismatch_per_mover"] = mism["full"].tolist()
    return out


def run_all(dry=False):
    t0 = time.time()
    P = Profiles()
    mv, M = mover_frame(P)
    R, wt = residuals(mv)
    if dry:                                          # code check: break every target-outcome link
        rng = np.random.default_rng(1)
        M = dict(M, actual=M["actual"][rng.permutation(len(mv))])
        R = R.iloc[rng.permutation(len(R))].reset_index(drop=True)
    wi, w_all = loo_w(M["P1"], M["P2"], M["actual"])
    out_dir = DRY if dry else OUT
    out_dir.mkdir(parents=True, exist_ok=True)

    def ra():
        r = h_a(mv, M, wi)
        r["w_all_movers"] = w_all
        (out_dir / "h_a.json").write_text(json.dumps(r, indent=1), encoding="utf-8")
        return r

    def rb():
        r = h_b(mv, M, R, wt)
        (out_dir / "h_b.json").write_text(json.dumps(r, indent=1), encoding="utf-8")
        return r

    A = ra() if dry else reg.score_once("H_A_primary", ra)
    B = rb() if dry else reg.score_once("H_B_primary", rb)
    P3 = wi[:, None] * M["P1"] + (1 - wi[:, None]) * M["P2"]
    pm = mv[["window", "player_id", "player_name", "old_team", "new_team", "role", "minutes_before", "post_minutes_profile",
             "template_source", "template_players"]].copy()
    pm["w_i"] = wi
    for k, v in (("P1", M["P1"]), ("P2", M["P2"]), ("P3", P3)):
        for g, cols in GROUPS.items():
            pm[f"d_{k}_{g}"] = dist(v, M["actual"], cols)
    pm["mismatch"] = dist(M["P1"], M["P2"])
    for y in OUTCOMES:
        pm[f"resid_{y}"] = R[y].to_numpy()
    pm["resid_weight"] = wt
    pm.to_csv(out_dir / "per_mover.csv", index=False, encoding="utf-8")
    prof = []
    for name, arr in (("pre_move", M["P1"]), ("template", M["P2"]), ("P3", P3), ("actual", M["actual"])):
        d = pd.DataFrame(arr, columns=FEATURES)
        d.insert(0, "profile", name), d.insert(0, "player_id", mv.player_id.values), d.insert(0, "window", mv.window.values)
        prof.append(d)
    pd.concat(prof).to_parquet(out_dir / "mover_profiles_std.parquet", index=False)
    log(f"{'DRY (permuted) ' if dry else ''}H-A {A['verdict']}: d P1 {A['full']['mean_distance']['P1']:.4f} "
        f"P2 {A['full']['mean_distance']['P2']:.4f} P3 {A['full']['mean_distance']['P3']:.4f}; "
        f"P3-P1 {A['full']['P3_minus_P1']:+.4f} {np.round(A['full']['P3_minus_P1_ci95'], 4)}; w_all {w_all}")
    log(f"{'DRY (permuted) ' if dry else ''}H-B {B['verdict']}: slope {B['primary']['slope']:+.4f} "
        f"{np.round(B['primary']['slope_ci95'], 4)} ({time.time() - t0:.0f}s)")


# ----------------------------------------------------------------------------- exploratory diagnostics
def stage_diag(n_placebo=500, seed=20273):
    """EXPLORATORY, not registered (after scoring): (a) H-A placebo - P2 replaced by the same-role template of a random
    other team (pre-move season; neither the old nor the new team), w refitted leave-one-out as registered: does the
    NEW team's template matter, or does any blend help? (b) H-B influence: the slope leaving out each mover; unweighted."""
    P = Profiles()
    mv, M = mover_frame(P)
    R, wt = residuals(mv)
    rng = np.random.default_rng(seed)
    U = P.units
    cache = {}

    def tmpl(season, team, role, pid):
        k = (season, team, role, pid)
        if k not in cache:
            cache[k] = P.template([season], team, role, pid)[0]
        return cache[k]

    teams = {s: sorted(U[U.season == s].team_id.unique()) for s in mv.season_before.unique()}
    wi, _ = loo_w(M["P1"], M["P2"], M["actual"])
    real = dist(wi[:, None] * M["P1"] + (1 - wi[:, None]) * M["P2"], M["actual"]).mean()
    real2 = dist(M["P2"], M["actual"]).mean()
    pl3, pl2 = [], []
    for _ in range(n_placebo):
        Q = []
        for r in mv.itertuples(index=False):
            opts = [t for t in teams[r.season_before] if t not in (r.old_team_id, r.new_team_id)]
            Q.append(tmpl(r.season_before, int(rng.choice(opts)), int(r.role), r.player_id))
        Q = np.array(Q)
        qi, _ = loo_w(M["P1"], Q, M["actual"])
        pl3.append(dist(qi[:, None] * M["P1"] + (1 - qi[:, None]) * Q, M["actual"]).mean())
        pl2.append(dist(Q, M["actual"]).mean())
    pl3, pl2 = np.array(pl3), np.array(pl2)
    x, y = dist(M["P1"], M["P2"]), R[OUTCOMES[0]].to_numpy(float)
    loo = np.array([wls(np.delete(x, i), np.delete(y, i), np.delete(wt, i))[1] for i in range(len(x))])
    out = {"label": "EXPLORATORY (not registered; computed after scoring)",
           "H_A_placebo_other_team_template": {
               "n_placebo": n_placebo, "seed": seed, "real_mean_d_P3": float(real), "real_mean_d_P2": float(real2),
               "placebo_mean_d_P3_p2_5_p50_p97_5": [float(np.percentile(pl3, q)) for q in (2.5, 50, 97.5)],
               "placebo_mean_d_P2_p2_5_p50_p97_5": [float(np.percentile(pl2, q)) for q in (2.5, 50, 97.5)],
               "share_placebo_P3_at_least_as_close": float((pl3 <= real).mean()),
               "share_placebo_P2_at_least_as_close": float((pl2 <= real2).mean())},
           "H_B_influence": {"slope_unweighted": float(wls(x, y, np.ones_like(x))[1]),
                             "leave_one_out_slope_min_max": [float(loo.min()), float(loo.max())],
                             "most_influential": mv.player_name.iloc[np.argsort(-np.abs(loo - loo.mean()))[:3]].tolist(),
                             "share_loo_slopes_negative": float((loo < 0).mean())}}
    (OUT / "diagnostics_exploratory.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    log(json.dumps(out, indent=1, ensure_ascii=False))


# ------------------------------------------------------------------------------------------- illustrations
def current_teams(P: Profiles) -> pd.DataFrame:
    c = P.c[P.c.season == "2026-27"]
    return c.groupby("team_id").team.last().reset_index().sort_values("team")


def stage_illus():
    """EXPLORATORY: named players' latest roles-v1 unit vs each current team's role template (2025-26 + 2026-27 r1-10)."""
    P = Profiles()
    A = json.loads((OUT / "h_a.json").read_text(encoding="utf-8"))
    w = A["w_all_movers"]
    T = current_teams(P)
    assert len(T) == 20
    U = P.units
    rows, prof = [], []
    for name in NAMED:
        u = U[U.player_name == name].sort_values(["season", "m30"]).iloc[-1]
        now = P.z(u.season, u.player_id, u.team_id)
        for t in T.itertuples(index=False):
            tmp, src, n = P.template(["2025-26", "2026-27"], t.team_id, int(u.role), u.player_id)
            pred = w * now + (1 - w) * tmp
            rows.append({"player": name, "season_of_profile": u.season, "player_team": u.team, "role": int(u.role),
                         "team": t.team, "own_team": t.team_id == u.team_id, "mismatch": float(dist(now, tmp)),
                         **{f"mismatch_{g}": float(dist(now, tmp, c)) for g, c in GROUPS.items() if g != "full"},
                         "predicted_change": float(dist(now, pred)), "template_source": src, "template_players": n})
            prof.append(pd.DataFrame([P.unstd(now), P.unstd(pred)], index=["now", "predicted"]).assign(player=name, team=t.team))
    tab = pd.DataFrame(rows).sort_values(["player", "mismatch"])
    tab["rank_closest"] = tab.groupby("player").mismatch.rank(method="first").astype(int)
    tab.to_csv(OUT / "illustration_mismatch_tables.csv", index=False, encoding="utf-8")
    pd.concat(prof).reset_index(names="profile").to_parquet(OUT / "illustration_profiles_raw.parquet", index=False)
    log(f"illustrations (EXPLORATORY, w = {w}) written: {len(tab)} rows")
    for name, g in tab.groupby("player", sort=False):
        log(f"{name}: closest {list(g.team[:3])}; furthest {list(g.team[-3:])}")


# ------------------------------------------------------------------------------------------------ settings
def stage_settings():
    P = Profiles()
    s = {"model": "system-fit-v3", "registration_sha256": reg.verify(), "label": LABEL, "features": FEATURES,
         "groups": {k: len(v) for k, v in GROUPS.items()}, "n_dev_units_standardisation": P.n_dev_units,
         "min_match_minutes": MIN_MATCH, "n_boot": N_BOOT, "seeds": {"H_A": SEED_A, "H_B": SEED_B},
         "w_grid": [0.0, 1.0, 0.01], "named_players": NAMED, "data": "2024-25, 2025-26, 2026-27 rounds 1-10",
         "dev_means": P.mu.round(6).to_dict(), "dev_sds": P.sd.round(6).to_dict()}
    (OUT / "settings.json").write_text(json.dumps(s, indent=1, ensure_ascii=False), encoding="utf-8")
    import pv_v11 as pv
    skip = {"output_hashes.json", "prior_file_hashes.json"}
    files = sorted(p for p in OUT.rglob("*") if p.is_file() and p.name not in skip)
    rec = {p.relative_to(ROOT).as_posix(): pv.sha_file(p) for p in files}
    for p in sorted((ROOT / "reports" / "visuals" / "system_fit_v3").glob("*")):
        rec[p.relative_to(ROOT).as_posix()] = pv.sha_file(p)
    out = {"files": rec, "manifest_sha256": hashlib.sha256(json.dumps(rec, sort_keys=True).encode()).hexdigest()}
    (OUT / "output_hashes.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    log(f"{len(rec)} files hashed; manifest {out['manifest_sha256']}")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    {"dry": lambda: run_all(dry=True), "score": run_all, "illus": stage_illus, "diag": stage_diag,
     "settings": stage_settings}.get(cmd, lambda: print(__doc__))()
