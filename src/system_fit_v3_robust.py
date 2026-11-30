"""System fit v3 robustness checks: EXPLORATORY, after the registered v3 scoring. The registered verdicts do not change.

    python src/system_fit_v3_robust.py prior      hash every frozen file and every v3 output before anything runs
    python src/system_fit_v3_robust.py ha         H-A shrinkage control (league-template blend) and random-team placebo
    python src/system_fit_v3_robust.py hb         H-B confounding checks: unusualness, level change, placebo, combined
    python src/system_fit_v3_robust.py table      fit table for the app (>= 900-minute outfield units, 2025-26 / 2026-27 r1-10)
    python src/system_fit_v3_robust.py settings   settings.json and output hashes

Every result is labelled "exploratory robustness check". Same movers, profiles, residual (actual - "M0 (kept)") and
weights (post-move minutes) as the registered v3 tests. Data: 2024-25, 2025-26 and 2026-27 rounds 1-10 only.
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
import system_fit_v3 as v3  # noqa: E402

OUT = ROOT / "data" / "system_fit_v3_robust"
VIS = ROOT / "reports" / "visuals" / "system_fit_v3_robust"
LABEL = "exploratory robustness check"
N_BOOT = 2000
SEED_HA, SEED_HB, SEED_PLACEBO_A, SEED_PLACEBO_B = 20281, 20282, 20273, 20284
N_PLACEBO = 500
Y = v3.OUTCOMES[0]
CUR_SEASONS = ["2025-26", "2026-27"]
MIN_TEMPLATE_PLAYERS = 2
EXPECTED_ROLES = {"DC": {1, 2}, "DR": {3}, "DMR": {3, 7}, "DL": {5}, "DML": {5, 6}, "DMC": {4}, "MC": {4}, "ML": {6},
                  "MR": {7}, "AMC": {4}, "AML": {6}, "AMR": {7}, "FW": {6, 7, 8}, "FWL": {6, 8}, "FWR": {7, 8}}
log = v3.log


def save(name, obj):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(json.dumps(obj, indent=1, ensure_ascii=False), encoding="utf-8")


# ------------------------------------------------------------------------------------------------ prior hashes
def frozen_files() -> list[Path]:
    import pv_v11 as pv  # noqa: F401
    prior_v3 = json.loads((v3.OUT / "prior_file_hashes.json").read_text())
    fs = {ROOT / f for f in prior_v3}
    fs |= {p for p in v3.OUT.rglob("*") if p.is_file()}
    fs |= set((ROOT / "reports" / "visuals" / "system_fit_v3").glob("*"))
    fs.add(ROOT / "config" / "system_fit_v3_preregistration.json")
    return sorted(fs)


def stage_prior():
    import pv_v11 as pv
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / "prior_file_hashes.json"
    if f.exists():
        raise SystemExit("prior hashes already recorded")
    rec = {p.relative_to(ROOT).as_posix(): pv.sha_file(p) for p in frozen_files()}
    f.write_text(json.dumps(rec, indent=1))
    log(f"{len(rec)} frozen files hashed")


# ------------------------------------------------------------------------------------------------ shared
class Setup:
    def __init__(self):
        self.P = v3.Profiles()
        self.mv, self.M = v3.mover_frame(self.P)
        R, self.wt = v3.residuals(self.mv)
        self.y = R[Y].to_numpy(float)
        self.wi, self.w_all = v3.loo_w(self.M["P1"], self.M["P2"], self.M["actual"])
        self.mismatch = v3.dist(self.M["P1"], self.M["P2"])
        U = self.P.units
        self.teams = {s: sorted(U[U.season == s].team_id.unique()) for s in self.mv.season_before.unique()}
        self._cache = {}

    def tmpl(self, season, team, role, pid):
        k = (season, int(team), int(role), int(pid))
        if k not in self._cache:
            self._cache[k] = self.P.template([season], int(team), int(role), int(pid))[0]
        return self._cache[k]

    def league(self, season, role, pid):
        U = self.P.units
        sel = U[(U.season == season) & (U.role == role) & (U.player_id != pid)]
        Z = self.P.zmat(list(zip(sel.season, sel.player_id, sel.team_id)))
        return np.average(Z, axis=0, weights=sel.m30.to_numpy())

    def random_templates(self, rng):
        Q = []
        for r in self.mv.itertuples(index=False):
            opts = [t for t in self.teams[r.season_before] if t not in (r.old_team_id, r.new_team_id)]
            Q.append(self.tmpl(r.season_before, int(rng.choice(opts)), int(r.role), r.player_id))
        return np.array(Q)


def blend(wi, P1, T):
    return wi[:, None] * P1 + (1 - wi[:, None]) * T


# ------------------------------------------------------------------------------------------------ 1. H-A
def stage_ha():
    t0 = time.time()
    S = Setup()
    P1, A, P2 = S.M["P1"], S.M["actual"], S.M["P2"]
    L = np.array([S.league(r.season_before, int(r.role), r.player_id) for r in S.mv.itertuples(index=False)])
    qi, q_all = v3.loo_w(P1, L, A)
    P3, P3L = blend(S.wi, P1, P2), blend(qi, P1, L)
    out = {"label": LABEL, "n": len(S.mv), "w_i_league_blend": {"min": float(qi.min()), "max": float(qi.max()), "all": q_all},
           "w_i_team_blend": {"min": float(S.wi.min()), "max": float(S.wi.max()), "all": S.w_all}, "control": {}, "placebo": {}}
    for g, cols in v3.GROUPS.items():
        d3, dl, d1 = v3.dist(P3, A, cols), v3.dist(P3L, A, cols), v3.dist(P1, A, cols)
        out["control"][g] = {"mean_d_P3": float(d3.mean()), "mean_d_P3_league": float(dl.mean()), "mean_d_P1": float(d1.mean()),
                             "P3_minus_P3_league": float(d3.mean() - dl.mean()),
                             "P3_minus_P3_league_ci95": v3.paired_ci(d3, dl, SEED_HA),
                             "P3_league_minus_P1": float(dl.mean() - d1.mean()),
                             "P3_league_minus_P1_ci95": v3.paired_ci(dl, d1, SEED_HA),
                             "movers_P3_closer": int((d3 < dl).sum())}
    # placebo: same draws as the v3 exploratory placebo (seed 20273), now reported in distance units and by group
    rng = np.random.default_rng(SEED_PLACEBO_A)
    pl3 = {g: [] for g in v3.GROUPS}
    pl2 = {g: [] for g in v3.GROUPS}
    for _ in range(N_PLACEBO):
        Q = S.random_templates(rng)
        ri, _ = v3.loo_w(P1, Q, A)
        Q3 = blend(ri, P1, Q)
        for g, cols in v3.GROUPS.items():
            pl3[g].append(v3.dist(Q3, A, cols).mean())
            pl2[g].append(v3.dist(Q, A, cols).mean())
    draws = {}
    for g, cols in v3.GROUPS.items():
        for k, real, pl in (("P3", v3.dist(P3, A, cols).mean(), np.array(pl3[g])), ("P2", v3.dist(P2, A, cols).mean(), np.array(pl2[g]))):
            out["placebo"][f"{g}|{k}"] = {"real_mean_d": float(real), "placebo_mean_d": float(pl.mean()),
                                          "real_minus_placebo_mean": float(real - pl.mean()),
                                          "placebo_p2_5_p97_5": [float(np.percentile(pl, 2.5)), float(np.percentile(pl, 97.5))],
                                          "percentile_of_real": float(100 * (pl <= real).mean())}
            draws[f"{g}|{k}"] = pl
    out["placebo_note"] = (f"{N_PLACEBO} draws, seed {SEED_PLACEBO_A} (the same draws as the v3 exploratory placebo); each mover gets the "
                           "pre-move-season same-role template of a random team that is neither the old nor the new team; w refitted "
                           "leave-one-out on the full profile; percentile_of_real = % of placebo draws at or below the real distance "
                           "(low = the real new team is closer than random teams).")
    save("h_a_control_placebo.json", out)
    pd.DataFrame(draws).to_csv(OUT / "h_a_placebo_draws.csv", index=False, encoding="utf-8")
    pd.DataFrame({"window": S.mv.window, "player_id": S.mv.player_id, "player_name": S.mv.player_name, "w_i_league": qi,
                  **{f"d_P3_league_{g}": v3.dist(P3L, A, c) for g, c in v3.GROUPS.items()}}).to_csv(
        OUT / "h_a_league_blend_per_mover.csv", index=False, encoding="utf-8")
    c = out["control"]["full"]
    p = out["placebo"]["full|P3"]
    log(f"H-A control: P3 {c['mean_d_P3']:.4f} vs P3-league {c['mean_d_P3_league']:.4f}: {c['P3_minus_P3_league']:+.4f} "
        f"{np.round(c['P3_minus_P3_league_ci95'], 4)}; placebo P3 mean {p['placebo_mean_d']:.4f} real-placebo "
        f"{p['real_minus_placebo_mean']:+.4f} pct {p['percentile_of_real']:.1f} ({time.time() - t0:.0f}s)")


# ------------------------------------------------------------------------------------------------ 2. H-B
def wls_multi(X, y, w):
    Xd = np.column_stack([np.ones(len(y)), X])
    sw = np.sqrt(w / w.mean())
    return np.linalg.lstsq(Xd * sw[:, None], y * sw, rcond=None)[0]


def boot_multi(X, y, w, seed, n_boot=N_BOOT):
    rng = np.random.default_rng(seed)
    n = len(y)
    B = []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        if np.linalg.matrix_rank(np.column_stack([np.ones(n), X[i]])) < X.shape[1] + 1:
            continue
        B.append(wls_multi(X[i], y[i], w[i])[1:])
    return np.array(B)


def fit(name, cols: dict, y, w):
    X = np.column_stack(list(cols.values()))
    b = wls_multi(X, y, w)
    B = boot_multi(X, y, w, SEED_HB)
    return {"model": name, "n": int(len(y)), "n_boot_used": int(len(B)), "intercept": float(b[0]),
            "coef": {k: {"slope": float(b[j + 1]), "ci95": [float(np.percentile(B[:, j], 2.5)), float(np.percentile(B[:, j], 97.5))]}
                     for j, k in enumerate(cols)}}


def registered_slope_draws(x, y, w):
    """The registered H-B bootstrap (seed 20272, 2,000 mover resamples) re-generated draw by draw."""
    rng = np.random.default_rng(v3.SEED_B)
    s = []
    for _ in range(v3.N_BOOT):
        i = rng.integers(0, len(x), len(x))
        if np.ptp(x[i]) == 0:
            continue
        s.append(v3.wls(x[i], y[i], w[i])[1])
    return np.array(s)


def level_change(mv) -> np.ndarray:
    tx = pd.read_parquet(ROOT / "data" / "model" / "xg_v1.2" / "team_match_xg.parquet",
                         columns=["match_id", "season", "team_id", "npxg_for", "npxg_against"])
    allowed = set(rl.allowed_matches().match_id)
    tx = tx[tx.match_id.isin(allowed)]
    d = (tx.npxg_for - tx.npxg_against).groupby([tx.season, tx.team_id]).mean()
    get = lambda s, t: d.get((s, int(t)), np.nan)  # noqa: E731
    return np.array([get(r.season_before, r.new_team_id) - get(r.season_before, r.old_team_id) for r in mv.itertuples(index=False)])


def stage_hb():
    t0 = time.time()
    S = Setup()
    mv, P1, y, w, x = S.mv, S.M["P1"], S.y, S.wt, S.mismatch
    reg_b = json.loads((v3.OUT / "h_b.json").read_text(encoding="utf-8"))["primary"]
    assert np.isclose(v3.wls(x, y, w)[1], reg_b["slope"])
    # (a) unusualness: mean mismatch to every team's same-role template in the pre-move season (registered template rule)
    unus = np.array([np.mean([v3.dist(P1[i], S.tmpl(r.season_before, t, int(r.role), r.player_id)) for t in S.teams[r.season_before]])
                     for i, r in enumerate(mv.itertuples(index=False))])
    rel = x - unus
    lev = level_change(mv)
    ok = ~np.isnan(lev)
    out = {"label": LABEL, "outcome": Y, "residual": "actual - 'M0 (kept)' (registered)", "weights": "post-move minutes (registered)",
           "n": len(mv), "seed_bootstrap": SEED_HB, "n_boot": N_BOOT,
           "registered_primary": {"slope": reg_b["slope"], "ci95": reg_b["slope_ci95"]},
           "level_change_definition": "new team's minus old team's non-penalty xG difference per match (npxG for - against), "
                                      "pre-move season, xG v1.2; missing when either team was not in the Premier League that season",
           "n_level_change_available": int(ok.sum()),
           "movers_without_level_change": mv.loc[~ok, ["player_name", "old_team", "new_team", "window"]].to_dict("records"),
           "fits": {}}
    F = out["fits"]
    F["registered (mismatch only)"] = fit("residual ~ mismatch", {"mismatch": x}, y, w)
    F["a: relative + unusualness"] = fit("residual ~ relative mismatch + unusualness", {"relative_mismatch": rel, "unusualness": unus}, y, w)
    F["a': mismatch + unusualness"] = fit("residual ~ mismatch + unusualness", {"mismatch": x, "unusualness": unus}, y, w)
    F["b: same movers, mismatch only"] = fit("residual ~ mismatch (movers with level change)", {"mismatch": x[ok]}, y[ok], w[ok])
    F["b: mismatch + level change"] = fit("residual ~ mismatch + level change", {"mismatch": x[ok], "level_change": lev[ok]}, y[ok], w[ok])
    F["d: combined"] = fit("residual ~ relative mismatch + unusualness + level change",
                           {"relative_mismatch": rel[ok], "unusualness": unus[ok], "level_change": lev[ok]}, y[ok], w[ok])
    # (c) placebo: mismatch to a random other team's same-role template; also inside the combined model
    rng = np.random.default_rng(SEED_PLACEBO_B)
    pl, plc = [], []
    for _ in range(N_PLACEBO):
        Q = S.random_templates(rng)
        xq = v3.dist(P1, Q)
        pl.append(v3.wls(xq, y, w)[1])
        plc.append(wls_multi(np.column_stack([(xq - unus)[ok], unus[ok], lev[ok]]), y[ok], w[ok])[1])
    pl, plc = np.array(pl), np.array(plc)
    real_c = F["d: combined"]["coef"]["relative_mismatch"]["slope"]
    out["c: placebo"] = {"n_placebo": N_PLACEBO, "seed": SEED_PLACEBO_B, "real_slope": float(F["registered (mismatch only)"]["coef"]["mismatch"]["slope"]),
                         "placebo_mean": float(pl.mean()), "placebo_p2_5_p97_5": [float(np.percentile(pl, 2.5)), float(np.percentile(pl, 97.5))],
                         "percentile_of_real": float(100 * (pl <= F["registered (mismatch only)"]["coef"]["mismatch"]["slope"]).mean()),
                         "note": "percentile_of_real = % of placebo slopes at or below the real slope (low = the real slope is more "
                                 "negative than random-team slopes)"}
    out["d: combined placebo"] = {"real_relative_slope": real_c, "placebo_mean": float(plc.mean()),
                                  "placebo_p2_5_p97_5": [float(np.percentile(plc, 2.5)), float(np.percentile(plc, 97.5))],
                                  "percentile_of_real": float(100 * (plc <= real_c).mean()),
                                  "note": "combined model with the new team's template replaced by a random other team's"}
    out["correlations"] = {"mismatch~unusualness": float(np.corrcoef(x, unus)[0, 1]),
                           "mismatch~level_change": float(np.corrcoef(x[ok], lev[ok])[0, 1]),
                           "relative~unusualness": float(np.corrcoef(rel, unus)[0, 1])}
    save("h_b_confounding.json", out)
    pd.DataFrame({"placebo_slope": pl, "placebo_relative_slope_combined": plc}).to_csv(OUT / "h_b_placebo_slopes.csv", index=False)
    pd.DataFrame({"window": mv.window, "player_id": mv.player_id, "player_name": mv.player_name, "old_team": mv.old_team,
                  "new_team": mv.new_team, "mismatch": x, "unusualness": unus, "relative_mismatch": rel, "level_change": lev,
                  "residual": y, "weight": w}).to_csv(OUT / "h_b_mover_covariates.csv", index=False, encoding="utf-8")
    for k, f in F.items():
        log(f"{k}: " + "; ".join(f"{c} {v['slope']:+.4f} {np.round(v['ci95'], 4)}" for c, v in f["coef"].items()) + f" (n {f['n']})")
    log(f"placebo pct {out['c: placebo']['percentile_of_real']:.1f}; combined placebo pct "
        f"{out['d: combined placebo']['percentile_of_real']:.1f} ({time.time() - t0:.0f}s)")


# ------------------------------------------------------------------------------------------------ 3. fit table
def position_flag(listed, role) -> bool:
    exp = EXPECTED_ROLES.get(listed)
    return bool(exp is not None and int(role) not in exp)


def stage_table():
    t0 = time.time()
    S = Setup()
    P = S.P
    U = P.units
    names = json.loads((ROOT / "data" / "roles" / "role_names_draft.json").read_text(encoding="utf-8"))["names"]
    draws = registered_slope_draws(S.mismatch, S.y, S.wt)
    reg_b = json.loads((v3.OUT / "h_b.json").read_text(encoding="utf-8"))["primary"]
    assert np.allclose([np.percentile(draws, 2.5), np.percentile(draws, 97.5)], reg_b["slope_ci95"])
    slope, w = reg_b["slope"], S.w_all
    T = v3.current_teams(P)
    assert len(T) == 20
    cur = P.c[P.c.season == "2026-27"].groupby(["player_id", "team_id"]).minutes.sum().reset_index()
    cur = cur.sort_values("minutes").groupby("player_id").last()
    teamname = P.c.groupby("team_id").team.last()
    pool = U[U.season.isin(CUR_SEASONS)]
    tcache = {}

    def template(team, role, pid):
        sel = pool[(pool.team_id == team) & (pool.role == role) & (pool.player_id != pid)]
        src = "team"
        if sel.player_id.nunique() < MIN_TEMPLATE_PLAYERS:
            sel, src = pool[(pool.role == role) & (pool.player_id != pid)], "league role mean"
        n = int(sel.player_id.nunique())
        Z = P.zmat(list(zip(sel.season, sel.player_id, sel.team_id)))
        return np.average(Z, axis=0, weights=sel.m30.to_numpy()), src, n

    def tm(team, role, pid):
        k = (int(team), int(role), int(pid))
        if k not in tcache:
            tcache[k] = template(*k)
        return tcache[k]

    units = pool.sort_values(["season", "m30"]).groupby("player_id").last().reset_index()
    rows, prof, flags = [], [], []
    for u in units.itertuples(index=False):
        now = P.z(u.season, u.player_id, u.team_id)
        in_new = u.player_id in cur.index
        cur_team = int(cur.loc[u.player_id, "team_id"]) if in_new else int(u.team_id)
        m_cur = float(v3.dist(now, tm(cur_team, u.role, u.player_id)[0]))
        flag = position_flag(u.listed_position, u.role)
        if flag:
            flags.append({"player": u.player_name, "listed_position": u.listed_position, "position_group": u.position_group,
                          "role": int(u.role), "role_name": names[str(int(u.role))], "season": u.season, "team": u.team})
        for t in T.itertuples(index=False):
            tmp, src, n = tm(t.team_id, u.role, u.player_id)
            m = float(v3.dist(now, tmp))
            dv = slope * (m - m_cur)
            iv = draws * (m - m_cur)
            rows.append({"player_id": int(u.player_id), "player": u.player_name, "profile_season": u.season, "profile_team": u.team,
                         "current_team": teamname.get(cur_team, u.team), "current_team_source": "2026-27 r1-10 minutes" if in_new else
                         "profile unit (no 2026-27 minutes)", "listed_position": u.listed_position, "role": int(u.role),
                         "role_name": names[str(int(u.role))], "role_position_flag": flag, "team": t.team,
                         "is_current_team": int(t.team_id) == cur_team, "mismatch": m, "mismatch_current_team": m_cur,
                         "pred_value_change_p90": dv, "pred_value_change_p90_lo90": float(np.percentile(iv, 5)),
                         "pred_value_change_p90_hi90": float(np.percentile(iv, 95)), "template_source": src,
                         "template_players": n, "label": LABEL})
            prof.append(np.r_[w * now + (1 - w) * tmp])
    tab = pd.DataFrame(rows)
    raw = pd.DataFrame(np.array(prof) * P.sd.to_numpy() + P.mu.to_numpy(), columns=v3.FEATURES)
    raw.insert(0, "team", tab.team.values), raw.insert(0, "player", tab.player.values), raw.insert(0, "player_id", tab.player_id.values)
    tab.to_csv(OUT / "fit_table.csv", index=False, encoding="utf-8")
    raw.to_parquet(OUT / "fit_table_predicted_profiles_raw.parquet", index=False)
    fl = pd.DataFrame(flags).sort_values(["listed_position", "player"])
    fl.to_csv(OUT / "role_position_flags.csv", index=False, encoding="utf-8")
    meta = {"label": LABEL, "n_players": int(units.shape[0]), "n_rows": len(tab), "n_teams": 20, "w": w,
            "slope": slope, "slope_interval": "90%: 5th-95th percentile of the 2,000 registered H-B bootstrap slopes x mismatch difference",
            "outcome_units": "rating value per 90 (outcome 1)", "template_seasons": CUR_SEASONS,
            "template_rule": f"the team's units in the role (>= 900 minutes, him excluded), minutes-weighted; fewer than "
                             f"{MIN_TEMPLATE_PLAYERS} such players -> league role mean (both seasons)",
            "players": ">= 900 outfield minutes in a single team-season of 2025-26 or 2026-27 rounds 1-10 (roles-v1 units); "
                       "profile = latest such unit",
            "current_team": "team with most 2026-27 r1-10 minutes; else the profile unit's team",
            "expected_roles_by_listed_position": {k: sorted(v) for k, v in EXPECTED_ROLES.items()},
            "n_flagged_players": len(fl),
            "note_league_mean": "a team's template also falls back when excluding the player himself leaves fewer than "
                                f"{MIN_TEMPLATE_PLAYERS} (see template_source per row)"}
    npl = pool.groupby(["team_id", "role"]).player_id.nunique()
    meta["teams_with_fewer_than_2_role_players"] = {
        str(r): sorted(teamname[t] for t in T.team_id if npl.get((t, r), 0) < MIN_TEMPLATE_PLAYERS) for r in range(1, 9)}
    meta["rows_using_league_mean_share"] = float((tab.template_source != "team").mean())
    save("fit_table_meta.json", meta)
    log(f"fit table: {meta['n_players']} players x 20 = {len(tab)} rows; {len(fl)} role/position flags ({time.time() - t0:.0f}s)")


# ------------------------------------------------------------------------------------------------ settings
def stage_settings():
    import pv_v11 as pv
    s = {"model": "system-fit-v3-robustness", "label": LABEL, "registered_verdicts_unchanged": True,
         "seeds": {"H_A_control_bootstrap": SEED_HA, "H_B_bootstrap": SEED_HB, "H_A_placebo": SEED_PLACEBO_A,
                   "H_B_placebo": SEED_PLACEBO_B}, "n_boot": N_BOOT, "n_placebo": N_PLACEBO,
         "data": "2024-25, 2025-26, 2026-27 rounds 1-10", "v3_registration_sha256": json.loads(
             (ROOT / "config" / "system_fit_v3_preregistration.json").read_text(encoding="utf-8"))["settings_sha256"]}
    save("settings.json", s)
    skip = {"output_hashes.json", "prior_file_hashes.json"}
    rec = {p.relative_to(ROOT).as_posix(): pv.sha_file(p) for p in sorted(OUT.rglob("*")) if p.is_file() and p.name not in skip}
    for p in sorted(VIS.glob("*")):
        rec[p.relative_to(ROOT).as_posix()] = pv.sha_file(p)
    out = {"files": rec, "manifest_sha256": hashlib.sha256(json.dumps(rec, sort_keys=True).encode()).hexdigest()}
    (OUT / "output_hashes.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    prior = json.loads((OUT / "prior_file_hashes.json").read_text())
    changed = [f for f, h in prior.items() if pv.sha_file(ROOT / f) != h]
    log(f"{len(rec)} files hashed; manifest {out['manifest_sha256']}; frozen changed: {changed}")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    {"prior": stage_prior, "ha": stage_ha, "hb": stage_hb, "table": stage_table,
     "settings": stage_settings}.get(cmd, lambda: print(__doc__))()
