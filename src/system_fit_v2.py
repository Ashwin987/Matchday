"""System fit v2, exactly as registered in config/system_fit_v2_preregistration.json. Development data only.

    python src/system_fit_v2.py point        stage 1 (with cluster-robust first-stage F), stage 2 (IV), naive, reduced form
    python src/system_fit_v2.py boot [w]     200 match-bootstrap resamples of both stages (checkpoint per resample)
    python src/system_fit_v2.py test         ONE-TIME primary bootstrap Wald test (score_once('iv_primary_test'))
    python src/system_fit_v2.py events       manager-change events (count first), event study, 500 placebos, scored once
    python src/system_fit_v2.py settings     settings.json + hashes

No 2026-27 row is used: every table is filtered to 2024-25 + 2025-26 on load.
"""
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import system_fit as sf  # noqa: E402
import system_fit_model as sm  # noqa: E402
import system_fit_v2_prereg as reg  # noqa: E402

OUT = sf.ROOT / "data" / "system_fit_v2"
BOOT = OUT / "boot"
DEV = sf.DEV
ROLES = list(range(1, 9))
AX = [1, 2]
SEED_BOOT, N_BOOT = 20261, 200
SEED_PLACEBO, N_PLACEBO = 20262, 500
OUTCOMES = list(sm.OUTCOMES)
Y1 = "y1_rating_p90"
CB_ROLES = [1, 2]
MIN_SPELL, MIN_MIN = 5, 270


def log(m):
    print(time.strftime("%H:%M:%S"), m, flush=True)


# ------------------------------------------------------------------------------------------------- data
def load() -> pd.DataFrame:
    f = pd.read_parquet(sf.OUT / "player_match_frame.parquet")
    f = f[f.unit & f.season.isin(DEV)].copy()
    assert set(f.season) <= set(DEV)
    ax = pd.read_parquet(sf.OUT / "lpo_axes_team_match.parquet")
    f = f.merge(ax[["match_id", "team_id", "player_id", "axis1_lpo", "axis2_lpo"]], on=["match_id", "team_id", "player_id"],
                how="left")
    pre = pd.read_parquet(sf.cl.OUT / "style_ratings_prematch.parquet")
    for k in AX:
        p = pre[pre.metric == f"axis{k}"][["match_id", "team_id", "opp_b_mean"]].rename(columns={"opp_b_mean": f"b{k}"})
        f = f.merge(p, on=["match_id", "team_id"], how="left")
    f["role"] = f.role.astype(int)
    f["team_season"] = f.season + "|" + f.team_id.astype(str)
    f = f.dropna(subset=["axis1_lpo", "axis2_lpo", "b1", "b2"]).reset_index(drop=True)
    return f


class Spec:
    """Standardisation (development units) and the design blocks."""

    def __init__(self, f: pd.DataFrame):
        self.cont = sm.OPP + sm.GS + ["opp_strength"]
        cols = self.cont + ["axis1_lpo", "axis2_lpo", "b1", "b2"]
        self.mean, self.sd = f[cols].astype(float).mean(), f[cols].astype(float).std()
        self.ts_levels = sorted(f.team_season.unique())

    def z(self, f, c):
        return ((f[c].astype(float) - self.mean[c]) / self.sd[c]).values

    def controls(self, f) -> tuple[np.ndarray, list]:
        cols, names = [np.ones(len(f))], ["const"]
        for r in ROLES[1:]:
            cols.append((f.role.values == r).astype(float))
            names.append(f"role{r}")
        cols += [f.depth.astype(float).fillna(0).values, f.home.astype(float).values]
        names += ["depth", "home"]
        for c in self.cont:
            cols.append(np.nan_to_num(self.z(f, c)))
            names.append(c)
        for t in self.ts_levels[1:]:                                  # team-season fixed effects
            cols.append((f.team_season.values == t).astype(float))
            names.append(f"ts[{t}]")
        return np.column_stack(cols), names

    def endog(self, f) -> tuple[np.ndarray, list]:
        cols, names = [], []
        for k in AX:
            s = self.z(f, f"axis{k}_lpo")
            cols.append(s)
            names.append(f"own{k}")
            for r in ROLES[1:]:
                cols.append(s * (f.role.values == r))
                names.append(f"role{r}:own{k}")
        return np.column_stack(cols), names

    def instr(self, f) -> tuple[np.ndarray, list]:
        cols, names = [], []
        for k in AX:
            b = self.z(f, f"b{k}")
            cols.append(b)
            names.append(f"b{k}")
            for r in ROLES[1:]:
                cols.append(b * (f.role.values == r))
                names.append(f"role{r}:b{k}")
        return np.column_stack(cols), names


def stage1(f, spec, with_f=False):
    """OLS of each endogenous term on instruments + controls; residuals; optional cluster-robust first-stage F."""
    C, cn = spec.controls(f)
    E, en = spec.endog(f)
    Zi, zn = spec.instr(f)
    X = np.column_stack([Zi, C])
    beta, *_ = np.linalg.lstsq(X, E, rcond=None)
    R = E - X @ beta
    Fs = {}
    if with_f:
        from statsmodels.regression.linear_model import OLS
        for j, e in enumerate(en):
            res = OLS(E[:, j], X).fit(cov_type="cluster", cov_kwds={"groups": f.match_id.values})
            out = {}
            for k in AX:
                idx = [i for i, n in enumerate(zn) if n.endswith(f"b{k}")]
                Rm = np.zeros((len(idx), X.shape[1]))
                for a, i in enumerate(idx):
                    Rm[a, i] = 1.0
                w = res.wald_test(Rm, use_f=False, scalar=True)
                out[f"axis{k}_instruments"] = float(w.statistic) / len(idx)
            Fs[e] = out
    return R, en, Fs


def stage2(f, spec, y, resid=None, extra=None, start=None):
    """MixedLM (REML, minutes as variance weights, Powell then Nelder-Mead): y ~ endogenous [+ residuals] + controls."""
    from statsmodels.regression.mixed_linear_model import MixedLM
    C, cn = spec.controls(f)
    E, en = spec.endog(f) if extra is None else extra
    blocks, names = [E], list(en)
    if resid is not None:
        blocks.append(resid)
        names += [f"cf:{n}" for n in en]
    blocks.append(C)
    names += cn
    X = np.column_stack(blocks)
    yy = f[y].values.astype(float)
    ok = ~np.isnan(yy)
    sw = np.sqrt(f.minutes.values / f.minutes.values.mean())
    # drop all-zero columns (e.g. a team-season absent from a bootstrap resample)
    keep = np.abs(X[ok]).sum(0) > 0
    X, names = X[:, keep], [n for n, k in zip(names, keep) if k]
    t0 = time.time()
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter("always")
        md = MixedLM(yy[ok] * sw[ok], X[ok] * sw[ok, None], groups=f.player_id.values[ok], exog_re=sw[ok, None])
        res = None
        for meth in sm.OPTIMISERS:
            try:
                res = md.fit(reml=True, method=[meth], maxiter=5000)
                if res.converged and np.isfinite(res.llf):
                    break
            except Exception:                                        # noqa: BLE001
                continue
    if res is None:
        return {"ok": False}
    k = len(names)
    return {"ok": True, "fe": pd.Series(np.asarray(res.fe_params), index=names),
            "cov": pd.DataFrame(np.asarray(res.cov_params())[:k, :k], index=names, columns=names),
            "converged": bool(res.converged and np.isfinite(res.llf)), "re_var": float(np.asarray(res.cov_re)[0, 0]),
            "seconds": round(time.time() - t0, 1), "n": int(ok.sum()),
            "warnings": sorted(set(str(w.message)[:100] for w in wl if "converge" in str(w.message).lower()
                                   or "boundary" in str(w.message).lower()))}


def slopes(fe: pd.Series) -> pd.Series:
    """Role-specific slopes: own_k (role 1) and own_k + role r:own_k."""
    out = {}
    for k in AX:
        for r in ROLES:
            out[f"role{r}_axis{k}"] = fe[f"own{k}"] + (fe.get(f"role{r}:own{k}", 0.0) if r > 1 else 0.0)
    return pd.Series(out)


def team_styles(spec) -> pd.DataFrame:
    """The 20 teams of 2025-26: mean in-match (full-team) axis 1 and 2 scores over 2025-26, standardised like the
    endogenous terms."""
    ax = pd.read_parquet(sf.cl.OUT / "style_axes.parquet")
    ax = ax[ax.season == "2025-26"]
    t = ax.groupby(["team_id", "team"])[["axis1", "axis2"]].mean().reset_index()
    assert len(t) == 20
    for k in AX:
        t[f"z{k}"] = (t[f"axis{k}"] - spec.mean[f"axis{k}_lpo"]) / spec.sd[f"axis{k}_lpo"]
    return t


def fit_ranges(s: pd.Series, T: pd.DataFrame) -> pd.Series:
    out = {}
    for r in ROLES:
        v = s[f"role{r}_axis1"] * T.z1.values + s[f"role{r}_axis2"] * T.z2.values
        out[f"role{r}"] = float(v.max() - v.min())
    return pd.Series(out)


def reduced_form(f, spec, start=None):
    cb = f[f.role.isin(CB_ROLES)].reset_index(drop=True)
    B = np.column_stack([spec.z(cb, "b1"), spec.z(cb, "b2")])
    return stage2(cb, spec, "y2_pass_p90", extra=(B, ["b1", "b2"]))


def all_fits(f, spec, outcomes=OUTCOMES, with_f=False, rf=True):
    R, en, Fs = stage1(f, spec, with_f=with_f)
    out = {"F": Fs, "iv": {}, "naive": {}, "reduced_form": {}}
    for y in outcomes:
        out["iv"][y] = stage2(f, spec, y, resid=R)
        if y == Y1:
            out["naive"][y] = stage2(f, spec, y)
    if rf:
        out["reduced_form"] = reduced_form(f, spec)
    return out


def summarise(fits, T) -> dict:
    s = {}
    for kind in ("iv", "naive"):
        for y, r in fits[kind].items():
            if r.get("ok"):
                sl = slopes(r["fe"])
                s[f"{kind}|{y}|slopes"] = sl.to_dict()
                s[f"{kind}|{y}|ranges"] = fit_ranges(sl, T).to_dict()
                s[f"{kind}|{y}|converged"] = r["converged"]
    rf = fits["reduced_form"]
    if rf and rf.get("ok"):
        s["reduced_form"] = {k: float(rf["fe"][k]) for k in ("b1", "b2")}
    return s


# ------------------------------------------------------------------------------------------------ stages
def stage_point():
    OUT.mkdir(parents=True, exist_ok=True)
    f = load()
    spec = Spec(f)
    T = team_styles(spec)
    log(f"units {len(f)} (players {f.player_id.nunique()}, matches {f.match_id.nunique()}, team-seasons {f.team_season.nunique()})")
    fits = all_fits(f, spec, with_f=True)
    F = fits["F"]
    strong = {k: F[f"own{k}"][f"axis{k}_instruments"] >= 10 for k in AX}
    rec = {"n_units": int(len(f)), "first_stage_F": F, "strong": {f"axis{k}": bool(v) for k, v in strong.items()},
           "point": summarise(fits, T),
           "fits": {f"{kind}|{y}": {"converged": r.get("converged"), "seconds": r.get("seconds"), "n": r.get("n"),
                                    "re_var": r.get("re_var"), "warnings": r.get("warnings")}
                    for kind in ("iv", "naive") for y, r in fits[kind].items()},
           "reduced_form_fit": {"converged": fits["reduced_form"].get("converged"), "n": fits["reduced_form"].get("n")}}
    for y, r in fits["iv"].items():                               # model-based intervals for every outcome (descriptive)
        sl = slopes(r["fe"])
        cov = r["cov"]
        se = {}
        for k in AX:
            for ro in ROLES:
                v = pd.Series(0.0, index=cov.index)
                v[f"own{k}"] = 1.0
                if ro > 1:
                    v[f"role{ro}:own{k}"] = 1.0
                se[f"role{ro}_axis{k}"] = float(np.sqrt(v @ cov @ v))
        rec.setdefault("model_based_se", {})[y] = se
        cf = [n for n in r["fe"].index if n.startswith("cf:")]
        rec.setdefault("control_function_terms", {})[y] = {n: float(r["fe"][n]) for n in cf}
    (OUT / "point.json").write_text(json.dumps(rec, indent=1, default=float), encoding="utf-8")
    T.to_csv(OUT / "teams_2025_26_style.csv", index=False, encoding="utf-8")
    log("first-stage F: " + json.dumps({e: {k: round(v, 1) for k, v in d.items()} for e, d in F.items()
                                        if ":" not in e}))
    log(f"strong: {rec['strong']}; fits: " + json.dumps(rec["fits"], default=str)[:800])


PASSES = {"primary": ([Y1], True, "boot"), "secondary": ([y for y in OUTCOMES if y != Y1], False, "boot2")}


def _boot_one(args):
    b, pas = args
    outs, rf, prefix = PASSES[pas]
    fpath = BOOT / f"{prefix}_{b:03d}.json"
    if fpath.exists():
        return b, 0.0
    t0 = time.time()
    f = load()
    spec = Spec(f)                                              # standardisation fixed from the full data
    T = team_styles(spec)
    mids = np.array(sorted(f.match_id.unique()))
    rng = np.random.default_rng(SEED_BOOT + b)
    draw = rng.choice(mids, size=len(mids), replace=True)
    by = {m: g for m, g in f.groupby("match_id")}
    d = pd.concat([by[m].assign(match_id=m * 10000 + i) for i, m in enumerate(draw)], ignore_index=True)
    fits = all_fits(d, spec, outcomes=outs, rf=rf)
    s = summarise(fits, T)
    s["ok"] = {f"{kind}|{y}": bool(r.get("ok")) for kind in ("iv", "naive") for y, r in fits[kind].items()}
    fpath.write_text(json.dumps(s, default=float), encoding="utf-8")
    return b, time.time() - t0


def stage_boot(workers=5, pas="primary"):
    from concurrent.futures import ProcessPoolExecutor
    BOOT.mkdir(parents=True, exist_ok=True)
    prefix = PASSES[pas][2]
    todo = [(b, pas) for b in range(N_BOOT) if not (BOOT / f"{prefix}_{b:03d}.json").exists()]
    log(f"bootstrap ({pas}): {len(todo)} of {N_BOOT} to do")
    t0, n = time.time(), 0
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for b, sec in pool.map(_boot_one, todo):
            n += 1
            if n % 10 == 0 or n == len(todo):
                log(f"  {n}/{len(todo)} ({(time.time() - t0) / 60:.1f} min)")


def load_boot() -> list:
    """One dict per resample, merging the primary and secondary passes (same draws: seed 20261 + b)."""
    out = []
    for p in sorted(BOOT.glob("boot_*.json")):
        d = json.loads(p.read_text())
        q = BOOT / p.name.replace("boot_", "boot2_")
        if q.exists():
            d.update({k: v for k, v in json.loads(q.read_text()).items() if k != "ok"})
        out.append(d)
    return out


def intervals(key, q=(5, 95)) -> pd.DataFrame:
    B = pd.DataFrame([b[key] for b in load_boot() if key in b])
    return pd.DataFrame({f"p{q[0]}": B.quantile(q[0] / 100), f"p{q[1]}": B.quantile(q[1] / 100), "boot_sd": B.std(),
                         "n_boot": len(B)})


def stage_test():
    point = json.loads((OUT / "point.json").read_text())

    def run():
        from scipy.stats import chi2
        strong = [k for k in AX if point["strong"][f"axis{k}"]]
        res = {"strong_axes": strong, "n_boot": len(load_boot())}
        if not strong:
            res.update({"verdict": "NOT TESTABLE (both axes WEAK)"})
        else:
            keys = [f"role{r}_axis{k}" for k in strong for r in ROLES]
            s = pd.Series(point["point"][f"iv|{Y1}|slopes"])[keys].values
            B = pd.DataFrame([b[f"iv|{Y1}|slopes"] for b in load_boot() if f"iv|{Y1}|slopes" in b])[keys].values
            V = np.cov(B, rowvar=False)
            W = float(s @ np.linalg.solve(V, s))
            p = float(chi2.sf(W, len(keys)))
            res.update({"slopes_tested": keys, "W": W, "df": len(keys), "p": p,
                        "verdict": "REJECT H0 (role x own-style effects jointly non-zero)" if p < 0.05
                        else "DO NOT REJECT H0 (no evidence of role x own-style effects)"})
        (OUT / "primary_test.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
        return res

    r = reg.score_once("iv_primary_test", run)
    log(json.dumps({k: v for k, v in r.items() if k != "slopes_tested"}))


# ----------------------------------------------------------------------------------------- event study
def manager_events() -> tuple[pd.DataFrame, pd.DataFrame]:
    mg = pd.read_parquet(sf.cl.OUT / "manager_by_match.parquet", columns=["season", "match_id", "date", "team_id", "team", "manager"])
    mg = mg[mg.season.isin(DEV)].copy()
    mg["date"] = pd.to_datetime(mg.date)
    mg = mg.sort_values(["team_id", "season", "date", "match_id"]).reset_index(drop=True)
    mg["idx"] = mg.groupby(["team_id", "season"]).cumcount()
    events, spells_all = [], []
    for (tid, s), g in mg.groupby(["team_id", "season"]):
        sp = (g.manager != g.manager.shift()).cumsum().values
        spells = [list(g.idx.values[sp == k]) for k in sorted(set(sp))]
        names = [g.manager.values[sp == k][0] for k in sorted(set(sp))]
        i = 0
        while i < len(spells):                                   # merge interim spells (< 5) into the following one
            if len(spells) > 1 and len(spells[i]) < MIN_SPELL:
                j = i + 1 if i + 1 < len(spells) else i - 1
                spells[j] = sorted(spells[j] + spells[i])
                del spells[i], names[i]
                i = 0
                continue
            i += 1
        for a in range(len(spells) - 1):
            if len(spells[a]) >= MIN_SPELL and len(spells[a + 1]) >= MIN_SPELL:
                events.append({"season": s, "team_id": tid, "team": g.team.iloc[0], "before_manager": names[a],
                               "after_manager": names[a + 1], "break_idx": spells[a + 1][0],
                               "n_before": len(spells[a]), "n_after": len(spells[a + 1]),
                               "before_idx": spells[a], "after_idx": spells[a + 1]})
        spells_all.append({"season": s, "team_id": tid, "n_spells": len(spells), "n_matches": len(g)})
    return pd.DataFrame(events), mg


class EventData:
    """Per team-season match order, team style per match (full and per player LPO), and player units."""

    def __init__(self, mg: pd.DataFrame, spec: Spec):
        self.mg = mg
        self.spec = spec
        ax = pd.read_parquet(sf.OUT / "lpo_axes_team_match.parquet")
        ax = ax[ax.match_id.isin(set(mg.match_id))]
        fu = ax.drop_duplicates(["match_id", "team_id"])
        self.full = {(m, t): (a, b) for m, t, a, b in zip(fu.match_id, fu.team_id, fu.axis1, fu.axis2)}
        self.lpo = {(m, t, p): (a, b) for m, t, p, a, b in zip(ax.match_id, ax.team_id, ax.player_id, ax.axis1_lpo, ax.axis2_lpo)}
        f = pd.read_parquet(sf.OUT / "player_match_frame.parquet")
        self.units = f[f.unit & f.season.isin(DEV)]
        self.order = {k: g.set_index("idx").match_id for k, g in mg.groupby(["team_id", "season"])}

    def rows(self, tid, season, before_idx, after_idx, outcomes):
        mids = self.order[(tid, season)]
        mb, ma = set(mids.loc[before_idx]), set(mids.loc[after_idx])
        u = self.units[(self.units.team_id == tid) & (self.units.season == season)]
        out = []
        for pid, g in u.groupby("player_id"):
            gb, ga = g[g.match_id.isin(mb)], g[g.match_id.isin(ma)]
            if gb.minutes.sum() < MIN_MIN or ga.minutes.sum() < MIN_MIN:
                continue
            row = {"player_id": pid, "role": int(g.role.iloc[0]), "w": 2 / (1 / gb.minutes.sum() + 1 / ga.minutes.sum())}
            for y in outcomes:
                yb, ya = gb[gb[y].notna()], ga[ga[y].notna()]
                row[f"d_{y}"] = (np.average(ya[y], weights=ya.minutes) - np.average(yb[y], weights=yb.minutes)
                                 if len(ya) and len(yb) else np.nan)
            for k in AX:
                def team_mean(ms):
                    return float(np.mean([self.lpo.get((m, tid, pid), self.full[(m, tid)])[k - 1] for m in ms]))
                row[f"ds{k}"] = (team_mean(ma) - team_mean(mb)) / self.spec.sd[f"axis{k}_lpo"]
            out.append(row)
        return out


def event_regression(P: pd.DataFrame, y: str, interacted=False) -> dict:
    from statsmodels.regression.linear_model import WLS
    d = P.dropna(subset=[f"d_{y}"])
    cols = [np.ones(len(d))] + [(d.role.values == r).astype(float) for r in ROLES[1:]]
    names = ["const"] + [f"role{r}" for r in ROLES[1:]]
    for k in AX:
        cols.append(d[f"ds{k}"].values)
        names.append(f"ds{k}")
        if interacted:
            for r in ROLES[1:]:
                cols.append(d[f"ds{k}"].values * (d.role.values == r))
                names.append(f"role{r}:ds{k}")
    X = np.column_stack(cols)
    keep = np.abs(X).sum(0) > 0
    X, names = X[:, keep], [n for n, k in zip(names, keep) if k]
    res = WLS(d[f"d_{y}"].values, X, weights=d.w.values).fit()
    out = {n: float(v) for n, v in zip(names, res.params)}
    out["n_players"] = int(len(d))
    return out


def stage_events(dry=False):
    OUT.mkdir(parents=True, exist_ok=True)
    out_dir = OUT / "dryrun_noise" if dry else OUT
    out_dir.mkdir(parents=True, exist_ok=True)
    n_placebo = 3 if dry else N_PLACEBO
    ev, mg = manager_events()
    log(f"MANAGER-CHANGE EVENTS (>= 5 matches each side, interim spells merged): {len(ev)}")
    ev.drop(columns=["before_idx", "after_idx"]).to_csv(out_dir / "manager_events.csv", index=False, encoding="utf-8")
    log(chr(10) + ev.drop(columns=["before_idx", "after_idx"]).to_string())
    f = load()
    spec = Spec(f)
    E = EventData(mg, spec)
    if dry:                                   # DRY RUN: every outcome replaced by noise; nothing real is estimated
        rng0 = np.random.default_rng(3)
        E.units = E.units.copy()
        for y in OUTCOMES:
            E.units[y] = rng0.normal(0, 1, len(E.units))

    def run():
        rows = []
        for e in ev.itertuples(index=False):
            for r in E.rows(e.team_id, e.season, e.before_idx, e.after_idx, OUTCOMES):
                rows.append({**r, "team": e.team, "season": e.season})
        P = pd.DataFrame(rows)
        P.to_csv(out_dir / "event_players.csv", index=False, encoding="utf-8")
        res = {"n_events": int(len(ev)), "n_players": int(len(P))}
        if not len(P):
            res["verdict"] = "no eligible players"
            return res
        est = {y: event_regression(P, y) for y in OUTCOMES}
        est_int = {y: event_regression(P, y, interacted=True) for y in OUTCOMES}
        # placebo: team-seasons without a change
        changed = set(zip(ev.team_id, ev.season))
        allts = mg.groupby(["team_id", "season"]).idx.max() + 1
        nochange = [(t, s, n) for (t, s), n in allts.items() if (t, s) not in changed
                    and mg[(mg.team_id == t) & (mg.season == s)].manager.nunique() == 1]
        rng = np.random.default_rng(SEED_PLACEBO)
        cache = {}
        pl = []
        for rep in range(n_placebo):
            rws = []
            for _ in range(len(ev)):
                t, s, n = nochange[rng.integers(len(nochange))]
                br = int(rng.integers(MIN_SPELL, n - MIN_SPELL + 1))
                key = (t, s, br)
                if key not in cache:
                    cache[key] = E.rows(t, s, list(range(0, br)), list(range(br, n)), OUTCOMES)
                rws += cache[key]
            Pp = pd.DataFrame(rws)
            pl.append({y: {k: event_regression(Pp, y).get(k, np.nan) for k in ("ds1", "ds2")} for y in OUTCOMES})
            if (rep + 1) % 50 == 0 or dry:
                log(f"  placebo {rep + 1}/{n_placebo} (cache {len(cache)} breakpoints)")
        out = {}
        for y in OUTCOMES:
            for k in ("ds1", "ds2"):
                dist = np.array([p[y][k] for p in pl], dtype=float)
                lo, hi = np.nanpercentile(dist, [2.5, 97.5])
                v = est[y][k]
                out[f"{y}|{k}"] = {"estimate": v, "placebo_p2_5": float(lo), "placebo_p97_5": float(hi),
                                   "placebo_share_beyond": float(np.mean(np.abs(dist - np.nanmedian(dist)) >= abs(v - np.nanmedian(dist)))),
                                   "evidence": bool(v < lo or v > hi)}
        pd.DataFrame([{**{"y": y}, **{k: p[y][k] for k in ("ds1", "ds2")}} for p in pl for y in OUTCOMES]).to_csv(
            out_dir / "placebo_distribution.csv", index=False)
        res.update({"nochange_team_seasons": len(nochange), "estimates": est, "estimates_role_interacted": est_int,
                    "vs_placebo": out})
        (out_dir / "event_study.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
        return res

    r = run() if dry else reg.score_once("event_study_test", run)
    for k, v in r.get("vs_placebo", {}).items():
        log(f"{k}: {v['estimate']:+.4f} placebo [{v['placebo_p2_5']:+.4f}, {v['placebo_p97_5']:+.4f}] evidence {v['evidence']}")


def stage_settings():
    import hashlib
    import pv_v11 as pv
    s = {"version": "system-fit-v2", "registration_sha256": reg.verify(), "seasons": DEV, "bootstrap": {"n": N_BOOT, "seed": SEED_BOOT},
         "placebo": {"n": N_PLACEBO, "seed": SEED_PLACEBO}, "optimisers": sm.OPTIMISERS,
         "created": time.strftime("%Y-%m-%d %H:%M:%S")}
    (OUT / "settings.json").write_text(json.dumps(s, indent=1), encoding="utf-8")
    files = sorted(p for p in OUT.rglob("*") if p.is_file() and p.name not in ("output_hashes.json",))
    rec = {p.relative_to(sf.ROOT).as_posix(): pv.sha_file(p) for p in files}
    out = {"files": rec, "manifest_sha256": hashlib.sha256(json.dumps(rec, sort_keys=True).encode()).hexdigest()}
    (OUT / "output_hashes.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    log(f"{len(rec)} files hashed; manifest {out['manifest_sha256']}")


if __name__ == "__main__":
    st = sys.argv[1] if len(sys.argv) > 1 else ""
    if st == "boot":
        stage_boot(int(sys.argv[2]) if len(sys.argv) > 2 else 5, sys.argv[3] if len(sys.argv) > 3 else "primary")
    else:
        {"point": stage_point, "test": stage_test, "events": stage_events, "events_dry": lambda: stage_events(dry=True), "settings": stage_settings}.get(
            st, lambda: print(__doc__))()
