"""Value to the club: points above replacement (PAR), club data, diamonds, ratings and plain language (data/par/).

Rules: config/par_diamonds.json (written and committed before anything here was computed; verified on every run).

    python src/par.py snapshot   hashes of every earlier output (data/, config/, app/data, reports/) -> data/par/prior_file_hashes.json
    python src/par.py step1      points per goal of difference: OLS b (primary), Poisson marginal (sensitivity), rule of thumb
    python src/par.py step2      k: non-penalty xG difference per unit of summed pv-v1.2 rating value
    python src/par.py step3      replacement and average value/90 per positions v2 group and season
    python src/par.py step4      PAR / PAA / PAR per 38 with bootstrap intervals; validation (i)-(iii); departure examples
    python src/par.py step5      club data per team-season
    python src/par.py ages       age at the end of each development season (saved pages, read locally)
    python src/par.py step6      diamonds (2025-26) and the retro check (2024-25 list, 2024-25 data only)
    python src/par.py step7      OVR, block ratings, risk percentiles, Scout summaries; app/content/plain_language.json
    python src/par.py export     archive app/data (with hashes), then write app/data/par/
    python src/par.py check      compare every earlier output's hash with the snapshot

Unit: player-team-season (season, player_id, team_id). Development = 2024-25 + 2025-26; 2026-27 rounds 1-10 are a
labelled partial season (2025-26 levels). No pre-registered test guard is called; no network.
"""
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
OUT = ROOT / "data" / "par"
CFG = ROOT / "config" / "par_diamonds.json"
AMEND = ROOT / "config" / "par_diamonds_amendment1.json"
CONTENT = ROOT / "app" / "content"
DEV, CUR = ["2024-25", "2025-26"], "2026-27"
GROUPS = ["GK", "CB", "FB", "DM/CM", "AM", "W", "ST"]
KEY = ["season", "player_id", "team_id"]
NAMED = {123761: "Bruno Fernandes", 367185: "Bukayo Saka"}
SNAP_DIRS = ["config", "data", "app/data", "app/data_archive", "reports", "docs"]


def log(m):
    print(time.strftime("%H:%M:%S"), m, flush=True)


def canon(o):
    return json.dumps(o, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def rules() -> dict:
    body = json.loads(CFG.read_text(encoding="utf-8"))
    if hashlib.sha256(canon(body["rules"])).hexdigest() != body["settings_sha256"]:
        raise ValueError("config/par_diamonds.json changed after it was written")
    return body["rules"]


def amendment() -> dict:
    body = json.loads(AMEND.read_text(encoding="utf-8"))
    if hashlib.sha256(canon(body["amendment"])).hexdigest() != body["settings_sha256"]:
        raise ValueError("config/par_diamonds_amendment1.json changed after it was written")
    if body["amendment"]["amends_settings_sha256"] != settings_sha():
        raise ValueError("amendment 1 does not amend the current settings")
    return body["amendment"]


def amendment_sha() -> str:
    amendment()
    return json.loads(AMEND.read_text(encoding="utf-8"))["settings_sha256"]


def settings_sha() -> str:
    rules()
    return json.loads(CFG.read_text(encoding="utf-8"))["settings_sha256"]


def wjson(name, obj):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(json.dumps(obj, indent=1, ensure_ascii=False, default=_np) + "\n", encoding="utf-8", newline="\n")


def rjson(name):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def _np(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.bool_,)):
        return bool(o)
    raise TypeError(type(o))


def sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def season_fix(s):
    return s.str.replace(r"^(\d{4})/\d{2}(\d{2})$", r"\1-\2", regex=True)


def allowed() -> pd.DataFrame:
    import roles as rl
    return rl.allowed_matches()


# ------------------------------------------------------------------------------------------------ snapshot / check
def _hash_tree(skip_prefix=("data/par/", "app/data/par/", "app/data_archive/pre_par/", "app/content/")) -> dict:
    import os
    res = {}
    for top in SNAP_DIRS:
        p = ROOT / top
        if not p.exists():
            continue
        for dp, _, fn in os.walk(p):
            if "__pycache__" in dp:
                continue
            for f in fn:
                fp = Path(dp) / f
                rel = fp.relative_to(ROOT).as_posix()
                if rel.startswith(skip_prefix) or rel == "config/par_diamonds.json":
                    continue
                res[rel] = sha_file(fp)
    return res


def stage_snapshot():
    f = OUT / "prior_file_hashes.json"
    if f.exists():
        raise SystemExit(f"{f} exists; never overwritten")
    h = _hash_tree()
    wjson("prior_file_hashes.json", h)
    log(f"snapshot: {len(h)} files")


def stage_check() -> dict:
    prior = rjson("prior_file_hashes.json")
    now = _hash_tree()
    changed = sorted(k for k in prior if k in now and now[k] != prior[k])
    missing = sorted(k for k in prior if k not in now)
    added = sorted(k for k in now if k not in prior)
    res = {"files": len(prior), "changed": changed, "missing": missing, "added_outside_par": added}
    log(f"check: {len(prior)} earlier files, {len(changed)} changed, {len(missing)} missing, {len(added)} new (outside data/par)")
    for k in changed + missing:
        log(f"  !! {k}")
    return res


# ------------------------------------------------------------------------------------------------ helpers
def ols(x, y, intercept=True, level=0.95) -> dict:
    from scipy import stats
    x, y = np.asarray(x, float), np.asarray(y, float)
    n = len(x)
    X = np.column_stack([np.ones(n), x]) if intercept else x[:, None]
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    res = y - X @ beta
    df = n - X.shape[1]
    s2 = res @ res / df
    cov = s2 * np.linalg.inv(X.T @ X)
    se = np.sqrt(np.diag(cov))
    t = stats.t.ppf(0.5 + level / 2, df)
    j = 1 if intercept else 0
    ssr, sst = float(res @ res), float(((y - y.mean()) ** 2).sum())
    out = {"slope": float(beta[j]), "se": float(se[j]), "ci95": [float(beta[j] - t * se[j]), float(beta[j] + t * se[j])],
           "n": n, "df": df, "r2_centered": 1 - ssr / sst, "residual_sd": float(np.sqrt(s2))}
    if intercept:
        out |= {"intercept": float(beta[0]), "intercept_se": float(se[0])}
    else:
        out["r2_uncentered"] = 1 - ssr / float((y ** 2).sum())
    return out


def pctile(values: np.ndarray, peers: np.ndarray) -> np.ndarray:
    """100 x (peers below + 0.5 x peers equal) / n, for each value."""
    peers = np.sort(np.asarray(peers, float)[np.isfinite(peers)])
    v = np.asarray(values, float)
    if len(peers) == 0:
        return np.full(v.shape, np.nan)
    lo = np.searchsorted(peers, v, side="left")
    hi = np.searchsorted(peers, v, side="right")
    p = 100.0 * (lo + 0.5 * (hi - lo)) / len(peers)
    return np.where(np.isfinite(v), p, np.nan)


def wilson(k, n, z=1.959963984540054):
    if n == 0:
        return [np.nan, np.nan]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [float(c - h), float(c + h)]


def newcombe(k1, n1, k2, n2):
    p1, p2 = k1 / n1, k2 / n2
    l1, u1 = wilson(k1, n1)
    l2, u2 = wilson(k2, n2)
    d = p1 - p2
    return [float(d - np.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2)), float(d + np.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2))]


# ------------------------------------------------------------------------------------------------ step 1
def match_results(seasons) -> pd.DataFrame:
    m = pd.read_parquet(ROOT / "data" / "clean" / "matches_all.parquet",
                        columns=["match_id", "season", "start_date", "home_team_id", "home_team", "away_team_id", "away_team",
                                 "home_score", "away_score"])
    m["season"] = season_fix(m.season)
    m = m[m.match_id.isin(set(allowed().match_id)) & m.season.isin(seasons)]
    return m.reset_index(drop=True)


def team_seasons(seasons=DEV) -> pd.DataFrame:
    m = match_results(seasons)
    h = pd.DataFrame({"season": m.season, "match_id": m.match_id, "team_id": m.home_team_id, "team": m.home_team,
                      "gf": m.home_score, "ga": m.away_score, "home": 1})
    a = pd.DataFrame({"season": m.season, "match_id": m.match_id, "team_id": m.away_team_id, "team": m.away_team,
                      "gf": m.away_score, "ga": m.home_score, "home": 0})
    L = pd.concat([h, a], ignore_index=True)
    L["pts"] = np.select([L.gf > L.ga, L.gf == L.ga], [3, 1], 0)
    T = L.groupby(["season", "team_id"]).agg(team=("team", "last"), matches=("match_id", "size"), points=("pts", "sum"),
                                             gf=("gf", "sum"), ga=("ga", "sum")).reset_index()
    T["gd"] = T.gf - T.ga
    return T


def poisson_fit(m: pd.DataFrame):
    from statsmodels.genmod import families
    from statsmodels.genmod.generalized_linear_model import GLM
    rows = []
    for r in m.itertuples(index=False):
        rows.append((r.season, r.home_team_id, r.away_team_id, 1, r.home_score))
        rows.append((r.season, r.away_team_id, r.home_team_id, 0, r.away_score))
    D = pd.DataFrame(rows, columns=["season", "team", "opp", "home", "goals"])
    cols, X = [], {"const": np.ones(len(D)), "home": D.home.values.astype(float)}
    for s in sorted(D.season.unique()):
        teams = sorted(D[D.season == s].team.unique())
        last = teams[-1]
        for t in teams[:-1]:
            for kind, who in (("att", "team"), ("def", "opp")):
                v = np.where((D.season == s) & (D[who] == t), 1.0, 0.0) - np.where((D.season == s) & (D[who] == last), 1.0, 0.0)
                X[f"{kind}|{s}|{t}"] = v
    names = list(X)
    M = np.column_stack([X[n] for n in names])
    res = GLM(D.goals.values, M, family=families.Poisson()).fit()
    beta = pd.Series(res.params, index=names)

    def eff(kind, s, t):
        teams = sorted(D[D.season == s].team.unique())
        if t != teams[-1]:
            return beta[f"{kind}|{s}|{t}"]
        return -sum(beta[f"{kind}|{s}|{u}"] for u in teams[:-1])

    return beta, eff, res


def exp_points(lt, lo, gmax=15):
    from scipy.stats import poisson
    g = np.arange(gmax + 1)
    P = poisson.pmf(g[None, :], np.asarray(lt)[:, None])
    Q = poisson.pmf(g[None, :], np.asarray(lo)[:, None])
    J = P[:, :, None] * Q[:, None, :]
    win = np.tril(np.ones((gmax + 1, gmax + 1)), -1)[None]
    draw = np.eye(gmax + 1)[None]
    return 3 * (J * win).sum((1, 2)) + (J * draw).sum((1, 2))


def stage_step1():
    R = rules()
    T = team_seasons()
    assert len(T) == 40 and (T.matches == 38).all()
    prim = ols(T.gd, T.points)
    m = match_results(DEV)
    beta, eff, res = poisson_fit(m)
    mu, home = beta["const"], beta["home"]
    per = []
    for r in T.itertuples(index=False):
        mm = m[(m.season == r.season) & ((m.home_team_id == r.team_id) | (m.away_team_id == r.team_id))]
        lt, lo = [], []
        for x in mm.itertuples(index=False):
            is_home = x.home_team_id == r.team_id
            opp = x.away_team_id if is_home else x.home_team_id
            lt.append(np.exp(mu + home * is_home + eff("att", r.season, r.team_id) + eff("def", r.season, opp)))
            lo.append(np.exp(mu + home * (not is_home) + eff("att", r.season, opp) + eff("def", r.season, r.team_id)))
        lt, lo = np.array(lt), np.array(lo)
        e0 = exp_points(lt, lo).sum()
        e1 = exp_points(lt + 0.5 / 38, np.maximum(lo - 0.5 / 38, 0.01)).sum()
        per.append({"season": r.season, "team_id": r.team_id, "team": r.team, "exp_points": e0, "exp_points_plus1": e1,
                    "marginal": e1 - e0, "points": r.points})
    P = pd.DataFrame(per)
    goals = T.groupby("season").agg(points=("points", "sum"), goals=("gf", "sum"))
    thumb = {s: {"points": int(g.points), "goals": int(g.goals), "points_per_goal": float(g.points / g.goals)} for s, g in goals.iterrows()}
    thumb["pooled"] = {"points": int(goals.points.sum()), "goals": int(goals.goals.sum()),
                       "points_per_goal": float(goals.points.sum() / goals.goals.sum())}
    out = {"settings_sha256": settings_sha(), "rule": R["step1_points_per_goal"],
           "primary_ols": prim,
           "sensitivity_poisson": {"mean": float(P.marginal.mean()), "min": float(P.marginal.min()), "max": float(P.marginal.max()),
                                   "sd": float(P.marginal.std()), "argmin": P.loc[P.marginal.idxmin(), ["season", "team"]].tolist(),
                                   "argmax": P.loc[P.marginal.idxmax(), ["season", "team"]].tolist(),
                                   "home_effect": float(home), "mu": float(mu), "deviance": float(res.deviance), "n_rows": int(res.nobs),
                                   "corr_expected_vs_actual_points": float(np.corrcoef(P.exp_points, P.points)[0, 1])},
           "rule_of_thumb": thumb,
           "comparison": {"b_minus_thumb": prim["slope"] - thumb["pooled"]["points_per_goal"],
                          "thumb_inside_b_ci95": bool(prim["ci95"][0] <= thumb["pooled"]["points_per_goal"] <= prim["ci95"][1])}}
    OUT.mkdir(parents=True, exist_ok=True)
    T.to_csv(OUT / "team_seasons.csv", index=False)
    P.to_csv(OUT / "step1_poisson_marginal.csv", index=False)
    wjson("step1.json", out)
    log(f"b = {prim['slope']:.4f} [{prim['ci95'][0]:.4f}, {prim['ci95'][1]:.4f}]; Poisson marginal mean {P.marginal.mean():.4f} "
        f"(range {P.marginal.min():.4f} to {P.marginal.max():.4f}); points/goal {thumb['pooled']['points_per_goal']:.4f}")


# ------------------------------------------------------------------------------------------------ step 2
def pv_seasons() -> pd.DataFrame:
    p = pd.read_parquet(ROOT / "data" / "model" / "pv_v1_2" / "player_season_pv.parquet",
                        columns=["season", "player_id", "team_id", "rating_value", "minutes"])
    return p.astype({"player_id": "int64", "team_id": "int64"})


def team_xgd(seasons) -> pd.DataFrame:
    x = pd.read_parquet(ROOT / "data" / "model" / "xg_v1.2" / "team_match_xg.parquet",
                        columns=["match_id", "team_id", "npxg_for", "npxg_against"])
    m = match_results(seasons)[["match_id", "season"]]
    x = x.merge(m, on="match_id", how="inner")
    g = x.groupby(["season", "team_id"]).agg(npxg_for=("npxg_for", "sum"), npxg_against=("npxg_against", "sum"),
                                              xg_matches=("match_id", "size")).reset_index()
    g["npxgd"] = g.npxg_for - g.npxg_against
    return g


def fit_k(seasons) -> tuple[dict, pd.DataFrame]:
    T = team_seasons(seasons)
    pv = pv_seasons()
    s = pv[pv.season.isin(seasons)].groupby(["season", "team_id"]).rating_value.sum().rename("pv_sum").reset_index()
    D = T.merge(team_xgd(seasons), on=["season", "team_id"]).merge(s, on=["season", "team_id"])
    assert len(D) == len(T) and (D.xg_matches == D.matches).all()
    return {"no_intercept": ols(D.pv_sum, D.npxgd, intercept=False), "with_intercept": ols(D.pv_sum, D.npxgd, intercept=True),
            "n": len(D)}, D


def stage_step2():
    R = rules()
    k, D = fit_k(DEV)
    D.to_csv(OUT / "step2_team_seasons.csv", index=False)
    wjson("step2.json", {"settings_sha256": settings_sha(), "rule": R["step2_value_to_goals"], **k,
                         "corr_pv_sum_vs_npxgd": float(np.corrcoef(D.pv_sum, D.npxgd)[0, 1])})
    a = k["no_intercept"]
    log(f"k = {a['slope']:.4f} [{a['ci95'][0]:.4f}, {a['ci95'][1]:.4f}] (no intercept, R2 unc {a['r2_uncentered']:.3f}); "
        f"with intercept {k['with_intercept']['slope']:.4f}, R2 {k['with_intercept']['r2_centered']:.3f}")


K_FIT = {"amended": "with_intercept", "registered": "no_intercept"}


def bk(seasons=None, variant="amended") -> dict:
    """b and k (estimates and SEs): development fits, or refitted on `seasons`. variant 'amended' (amendment 1: k with an
    intercept; the headline) or 'registered' (k through the origin, as pre-set)."""
    kf = K_FIT[variant]
    if variant == "amended":
        amendment()
    if seasons is None:
        s1, s2 = rjson("step1.json"), rjson("step2.json")
        return {"b": s1["primary_ols"]["slope"], "se_b": s1["primary_ols"]["se"], "b_ci95": s1["primary_ols"]["ci95"],
                "k": s2[kf]["slope"], "se_k": s2[kf]["se"], "k_ci95": s2[kf]["ci95"], "seasons": DEV, "k_variant": variant}
    T = team_seasons(seasons)
    b = ols(T.gd, T.points)
    k, _ = fit_k(seasons)
    return {"b": b["slope"], "se_b": b["se"], "k": k[kf]["slope"], "se_k": k[kf]["se"], "seasons": list(seasons),
            "b_ci95": b["ci95"], "k_ci95": k[kf]["ci95"], "k_variant": variant}


# ------------------------------------------------------------------------------------------------ step 3
def units() -> pd.DataFrame:
    U = pd.read_parquet(ROOT / "data" / "positions_v2" / "units.parquet",
                        columns=["season", "player_id", "team_id", "player_name", "team", "minutes", "matches", "group", "share",
                                 "hybrid", "peer", "label", "roles_v1_role"])
    pv = pv_seasons().rename(columns={"minutes": "pv_minutes"})
    U = U.merge(pv, on=KEY, how="left")
    U["rating_value"] = U.rating_value.fillna(0.0)
    U["value_p90"] = U.rating_value / U.minutes * 90
    return U


def levels(U: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (s, g), d in U.groupby(["season", "group"]):
        G = d.rating_value.sum() / d.minutes.sum() * 90
        f = d[(d.minutes >= 270) & (d.minutes < 900)]
        M = f.minutes.sum()
        Rraw = f.rating_value.sum() / M * 90 if M > 0 else np.nan
        repl = (M * Rraw + 900 * G) / (M + 900) if M > 0 else G
        a = d[d.minutes >= 900]
        rows.append({"season": s, "group": g, "group_mean_p90": G, "fringe_n": len(f), "fringe_minutes": M, "replacement_raw_p90": Rraw,
                     "replacement_p90": repl, "average_n": len(a), "average_minutes": a.minutes.sum(),
                     "average_p90": a.rating_value.sum() / a.minutes.sum() * 90 if len(a) else np.nan, "all_n": len(d)})
    return pd.DataFrame(rows)


def stage_step3():
    R = rules()
    U = units()
    L = levels(U)
    L.to_csv(OUT / "step3_levels.csv", index=False)
    wjson("step3.json", {"settings_sha256": settings_sha(), "rule": R["step3_levels"],
                         "levels": L.to_dict("records"),
                         "check_pv_minutes_vs_units_max_abs": float((U.pv_minutes - U.minutes).abs().max())})
    for r in L[L.season.isin(DEV)].itertuples():
        log(f"{r.season} {r.group:6s} replacement {r.replacement_p90:.4f} (raw {r.replacement_raw_p90:.4f}, {r.fringe_n} fringe) "
            f"average {r.average_p90:.4f} (n {r.average_n})")


def level_for(L: pd.DataFrame, season: str) -> str:
    return "2025-26" if season == CUR else season


# ------------------------------------------------------------------------------------------------ step 4
def player_matches() -> pd.DataFrame:
    pm = pd.read_parquet(ROOT / "data" / "positions_v2" / "player_match_counts.parquet",
                         columns=["season", "match_id", "player_id", "team_id", "minutes"])
    pm = pm[pm.match_id.isin(set(allowed().match_id)) & (pm.minutes > 0)].astype({"player_id": "int64", "team_id": "int64"})
    av = pd.read_parquet(ROOT / "data" / "model" / "pv_v1_2" / "action_values.parquet",
                         columns=["match_id", "player_id", "team_id", "rating_value"])
    av = av[av.player_id.notna()].astype({"player_id": "int64", "team_id": "int64"})
    v = av.groupby(["match_id", "player_id", "team_id"]).rating_value.sum().rename("value").reset_index()
    pm = pm.merge(v, on=["match_id", "player_id", "team_id"], how="left")
    pm["value"] = pm.value.fillna(0.0)
    return pm


def boot_v90(U: pd.DataFrame, pm: pd.DataFrame, n_boot: int, rng) -> np.ndarray:
    g = {k: (d.value.to_numpy(), d.minutes.to_numpy()) for k, d in pm.groupby(KEY)}
    D = np.empty((len(U), n_boot))
    for i, r in enumerate(U[KEY].itertuples(index=False)):
        v, m = g.get(tuple(r), (np.zeros(0), np.zeros(0)))
        if len(v) == 0:
            D[i] = U.value_p90.iat[i]
            continue
        idx = rng.integers(0, len(v), size=(n_boot, len(v)))
        D[i] = v[idx].sum(1) / m[idx].sum(1) * 90
    return D


def par_table(U, L, B, draws, bdraw, kdraw, sfx="") -> pd.DataFrame:
    lv = L.set_index(["season", "group"])
    ls = U.season.map(lambda s: level_for(L, s))
    U = U.copy()
    U["level_season"] = ls
    U["replacement_p90"] = [lv.loc[(s, g), "replacement_p90"] for s, g in zip(ls, U.group)]
    U["average_p90"] = [lv.loc[(s, g), "average_p90"] for s, g in zip(ls, U.group)]
    kb = B["k"] * B["b"]
    U[f"goal_contribution{sfx}"] = U.rating_value * B["k"]
    U[f"PAR{sfx}"] = (U.value_p90 - U.replacement_p90) * U.minutes / 90 * kb
    U[f"PAA{sfx}"] = (U.value_p90 - U.average_p90) * U.minutes / 90 * kb
    U[f"PAR_per38{sfx}"] = (U.value_p90 - U.replacement_p90) * 38 * kb
    U[f"PAR_per90{sfx}"] = U[f"PAR{sfx}"] / U.minutes * 90
    kbj = (kdraw * bdraw)[None, :]
    for name, base, scale in (("PAR", "replacement_p90", U.minutes.values / 90), ("PAA", "average_p90", U.minutes.values / 90),
                              ("PAR_per38", "replacement_p90", np.full(len(U), 38.0))):
        X = (draws - U[base].values[:, None]) * scale[:, None] * kbj
        U[f"{name}{sfx}_lo"], U[f"{name}{sfx}_hi"] = np.percentile(X, 5, axis=1), np.percentile(X, 95, axis=1)
    U["value_p90_lo"], U["value_p90_hi"] = np.percentile(draws, 5, axis=1), np.percentile(draws, 95, axis=1)
    U["value_p90_boot_sd"] = draws.std(1, ddof=1)
    return U


def departure(T: pd.DataFrame, draws: np.ndarray, bdraw, kdraw, B, i: int, j: int | None = None, sfx="") -> dict:
    """Points lost if row i is replaced by (a) replacement, (b) average, (c) row j in i's minutes."""
    r = T.iloc[i]
    out = {"player": r.player_name, "season": r.season, "team": r.team, "minutes": float(r.minutes), "k_variant": B["k_variant"],
           "vs_replacement": {"points": float(r[f"PAR{sfx}"]), "lo90": float(r[f"PAR{sfx}_lo"]), "hi90": float(r[f"PAR{sfx}_hi"])},
           "vs_average": {"points": float(r[f"PAA{sfx}"]), "lo90": float(r[f"PAA{sfx}_lo"]), "hi90": float(r[f"PAA{sfx}_hi"])}}
    if j is not None:
        y = T.iloc[j]
        pt = (r.value_p90 - y.value_p90) * r.minutes / 90 * B["k"] * B["b"]
        X = (draws[i] - draws[j]) * r.minutes / 90 * kdraw * bdraw
        out["vs_named"] = {"named": y.player_name, "named_season": y.season, "named_team": y.team, "points": float(pt),
                           "lo90": float(np.percentile(X, 5)), "hi90": float(np.percentile(X, 95))}
    return out


def validate(T: pd.DataFrame, L: pd.DataFrame, sfx: str) -> dict:
    from scipy import stats
    PAR, P38 = f"PAR{sfx}", f"PAR_per38{sfx}"
    # (i) team level
    TS = team_seasons()
    tp = T[T.season.isin(DEV)].groupby(["season", "team_id"])[PAR].sum().rename("par_sum").reset_index()
    V = TS.merge(tp, on=["season", "team_id"])
    V["pred_points"] = V.par_sum + 20
    vi = {}
    for s, d in list(V.groupby("season")) + [("pooled", V)]:
        vi[s] = {"n": len(d), "pearson_r": float(np.corrcoef(d.pred_points, d.points)[0, 1]),
                 "mae": float((d.pred_points - d.points).abs().mean()), "mean_pred": float(d.pred_points.mean()),
                 "mean_actual": float(d.points.mean()), "mean_error_pred_minus_actual": float((d.pred_points - d.points).mean())}
    V.to_csv(OUT / f"validation_team{sfx}.csv", index=False)
    # (ii) stability
    P = T[T.season.isin(DEV)].groupby(["season", "player_id"]).agg(PAR=(PAR, "sum"), minutes=("minutes", "sum"),
                                                                       player_name=("player_name", "last")).reset_index()
    P["PAR_per90"] = P.PAR / P.minutes * 90
    W = P[P.season == "2024-25"].merge(P[P.season == "2025-26"], on="player_id", suffixes=("_a", "_b"))
    W = W[(W.minutes_a >= 900) & (W.minutes_b >= 900)].copy()
    r = float(np.corrcoef(W.PAR_per90_a, W.PAR_per90_b)[0, 1])
    z, se = np.arctanh(r), 1 / np.sqrt(len(W) - 3)
    vii = {"n": len(W), "pearson_r": r, "ci95": [float(np.tanh(z - 1.96 * se)), float(np.tanh(z + 1.96 * se))],
           "spearman": float(stats.spearmanr(W.PAR_per90_a, W.PAR_per90_b).statistic)}
    main = T[T.season == "2025-26"].sort_values("minutes").groupby("player_id").group.last()
    W["group"] = W.player_id.map(main)
    vii["by_group"] = {g: {"n": len(d), "pearson_r": float(np.corrcoef(d.PAR_per90_a, d.PAR_per90_b)[0, 1]) if len(d) > 2 else None}
                       for g, d in W.groupby("group")}
    W.to_csv(OUT / f"validation_stability{sfx}.csv", index=False)
    # (iii) by group
    G = T[T.season.isin(DEV) & (T.minutes >= 900)]
    viii = {}
    for g in GROUPS:
        d = G[G.group == g]
        viii[g] = {"n": len(d), "mean": float(d[PAR].mean()), "median": float(d[PAR].median()), "p10": float(d[PAR].quantile(.1)),
                   "p90": float(d[PAR].quantile(.9)), "share_positive": float((d[PAR] > 0).mean()),
                   "mean_per38": float(d[P38].mean()), "max": float(d[PAR].max()),
                   "top": d.sort_values(PAR).iloc[-1][["player_name", "team", "season"]].tolist()}
    return {"validation_i_team": vi, "validation_ii_stability": vii, "validation_iii_position": viii,
            "position_note": position_note(viii, L)}


def stage_step4():
    R = rules()
    B, Breg = bk(variant="amended"), bk(variant="registered")
    U = units().sort_values(KEY).reset_index(drop=True)
    L = pd.read_csv(OUT / "step3_levels.csv")
    pm = player_matches()
    chk = pm.groupby(KEY).agg(v=("value", "sum"), m=("minutes", "sum")).reset_index().merge(U[KEY + ["rating_value", "minutes"]], on=KEY, how="right")
    consist = {"max_abs_value_diff": float((chk.v.fillna(0) - chk.rating_value).abs().max()),
               "max_abs_minutes_diff": float((chk.m.fillna(0) - chk.minutes).abs().max()),
               "rows_without_matches": int(chk.v.isna().sum())}
    n_boot = R["n_boot"]
    rng = np.random.default_rng(R["seeds"]["bootstrap"])
    bdraw = rng.normal(B["b"], B["se_b"], n_boot)
    zk = rng.standard_normal(n_boot)
    kdraw, kdraw_reg = B["k"] + B["se_k"] * zk, Breg["k"] + Breg["se_k"] * zk
    draws = boot_v90(U, pm, n_boot, rng)
    T = par_table(U, L, B, draws, bdraw, kdraw)
    Treg = par_table(U, L, Breg, draws, bdraw, kdraw_reg, sfx="_reg")
    for c in [c for c in Treg.columns if c.endswith(("_reg", "_reg_lo", "_reg_hi"))]:
        T[c] = Treg[c].values
    T.to_parquet(OUT / "par.parquet", index=False)
    pd.DataFrame(draws, columns=[f"d{j}" for j in range(n_boot)]).assign(**{c: T[c].values for c in KEY}).to_parquet(
        OUT / "value_p90_draws.parquet", index=False)
    wjson("bk_draws.json", {"b": bdraw, "k": kdraw, "k_reg": kdraw_reg, "B": B, "B_reg": Breg})
    res = {"amended": validate(T, L, ""), "registered": validate(T, L, "_reg")}
    dep = {}
    for pid, nm in NAMED.items():
        for s in DEV:
            for i in T.index[(T.player_id == pid) & (T.season == s)]:
                dep[f"{nm} {s} {T.team.iat[i]}"] = {"amended": departure(T, draws, bdraw, kdraw, B, int(i)),
                                                    "registered": departure(T, draws, bdraw, kdraw_reg, Breg, int(i), sfx="_reg")}
    wjson("step4.json", {"settings_sha256": settings_sha(), "amendment_sha256": amendment_sha(), "rule": R["step4_par"],
                         "bk": B, "bk_registered": Breg, "consistency": consist, **res, "departures_named": dep})
    for v, x in res.items():
        vi, vii = x["validation_i_team"], x["validation_ii_stability"]
        log(f"[{v}] (i) {json.dumps({k: (round(q['pearson_r'], 3), round(q['mae'], 2)) for k, q in vi.items()})} "
            f"(ii) r {vii['pearson_r']:.3f} [{vii['ci95'][0]:.3f}, {vii['ci95'][1]:.3f}] n {vii['n']}")
    log(f"consistency {consist}")


def position_note(viii: dict, L: pd.DataFrame) -> str:
    gk, cb = viii["GK"], viii["CB"]
    others = [g for g in GROUPS if g not in ("GK", "CB")]
    om = np.mean([viii[g]["mean"] for g in others])
    return (f"Regular players (>= 900 minutes, development): mean PAR GK {gk['mean']:+.2f}, CB {cb['mean']:+.2f}, other outfield "
            f"groups {om:+.2f} on average. Because replacement is set within each group, PAR compares a centre-back only with "
            f"centre-backs, so a group-wide undercount does not push CBs or GKs below zero; it compresses their spread instead. "
            f"Spread (10th-90th percentile): GK {gk['p10']:+.2f} to {gk['p90']:+.2f}, CB {cb['p10']:+.2f} to {cb['p90']:+.2f}. "
            f"Possession value credits on-ball actions only (passes, carries, shots, tackles and interceptions that win the "
            f"ball, saves via the keeper family); positioning, marking, organising and shots deterred are invisible, so the "
            f"best defenders and keepers are likely under-credited relative to attackers, and cross-group comparisons of "
            f"PAR (e.g. a CB vs a winger) should be read with that in mind.")


# ------------------------------------------------------------------------------------------------ step 5
def style_table() -> pd.DataFrame:
    t = json.loads((ROOT / "app" / "data" / "teams.json").read_text(encoding="utf-8"))
    rows = []
    for tm in t["teams"]:
        for s, a in tm["archetypes"].items():
            rows.append({"season": s, "team_id": tm["team_id"], "archetype": a["name"], "archetype_id": a["id"],
                         **{f"axis{i}": a[f"axis{i}"] for i in range(1, 6)}})
    return pd.DataFrame(rows)


def style_words(S: pd.DataFrame, R: dict) -> pd.DataFrame:
    ph = R["step5_club"]["style"]["phrases"]
    dev = S[S.season.isin(DEV)]
    assert len(dev) == 40
    S = S.copy()
    for i in range(1, 6):
        a = f"axis{i}"
        sd = dev[a].std(ddof=1)
        S[f"{a}_z"] = S[a] / sd
        S[f"{a}_phrase"] = np.where(S[f"{a}_z"] >= 0.5, ph[a]["high"], np.where(S[f"{a}_z"] <= -0.5, ph[a]["low"], ph[a]["mid"]))
    S["style_plain"] = S[[f"axis{i}_phrase" for i in range(1, 6)]].apply(lambda r: "; ".join(r), axis=1)
    return S


def stage_step5():
    R = rules()
    B = bk()
    T = pd.read_parquet(OUT / "par.parquet")
    TS = team_seasons(DEV + [CUR]).merge(team_xgd(DEV + [CUR]), on=["season", "team_id"], how="left")
    TS["rank"] = TS.sort_values(["points", "gd", "gf"], ascending=False).groupby("season").cumcount().reindex(TS.index) + 1
    TS["rank"] = TS.groupby("season")[["points", "gd", "gf"]].apply(
        lambda d: d.apply(tuple, axis=1).rank(method="min", ascending=False)).reset_index(level=0, drop=True).astype(int)
    S = style_words(style_table(), R)
    kb = B["k"] * B["b"]
    rows, pos_rows = [], []
    for r in TS.itertuples(index=False):
        d = T[(T.season == r.season) & (T.team_id == r.team_id)]
        pos = d[d.PAR > 0].PAR.sum()
        top = d.sort_values("PAR").iloc[-1]
        lg = T[T.season == r.season]
        strengths = []
        for g in GROUPS:
            dg = d[d.group == g]
            lgg = lg[lg.group == g]
            rate = lgg.rating_value.sum() / lgg.minutes.sum() * 90
            mins = dg.minutes.sum()
            pts = (dg.rating_value.sum() - rate * mins / 90) * kb * 38 / r.matches
            strengths.append({"season": r.season, "team_id": r.team_id, "group": g, "team_minutes": mins,
                              "team_p90": dg.rating_value.sum() / mins * 90 if mins > 0 else np.nan, "league_p90": rate,
                              "points_per38": pts, "ranked": bool(mins >= 900)})
        sp = pd.DataFrame(strengths)
        rk = sp[sp.ranked].sort_values("points_per38")
        st = S[(S.season == r.season) & (S.team_id == r.team_id)]
        st = st.iloc[0] if len(st) else None
        rows.append({"season": r.season, "partial": r.season == CUR, "team_id": r.team_id, "team": r.team, "matches": r.matches,
                     "points": r.points, "rank": r.rank, "gf": r.gf, "ga": r.ga, "gd": r.gd, "npxg_for": r.npxg_for,
                     "npxg_against": r.npxg_against, "npxgd": r.npxgd, "par_sum": d.PAR.sum(), "par_positive_sum": pos,
                     "dependency": top.PAR / pos if pos > 0 else np.nan, "mvp_player_id": int(top.player_id),
                     "mvp": top.player_name, "mvp_par": top.PAR, "mvp_par_lo": top.PAR_lo, "mvp_par_hi": top.PAR_hi,
                     "where_to_strengthen": list(rk.group.head(3)), "strongest": list(rk.group.tail(3)[::-1]),
                     "style_plain": st.style_plain if st is not None else None, "archetype": st.archetype if st is not None else None,
                     **({f"axis{i}_phrase": st[f"axis{i}_phrase"] for i in range(1, 6)} if st is not None else {}),
                     **({f"axis{i}_z": st[f"axis{i}_z"] for i in range(1, 6)} if st is not None else {})})
        pos_rows.append(sp)
    C = pd.DataFrame(rows)
    PS = pd.concat(pos_rows, ignore_index=True)
    C.to_parquet(OUT / "clubs.parquet", index=False)
    PS.to_parquet(OUT / "clubs_positions.parquet", index=False)
    wjson("step5.json", {"settings_sha256": settings_sha(), "rule": R["step5_club"], "n_team_seasons": len(C),
                         "style_sd_dev": {f"axis{i}": float(S[S.season.isin(DEV)][f"axis{i}"].std(ddof=1)) for i in range(1, 6)}})
    log(f"clubs: {len(C)} team-seasons")


# ------------------------------------------------------------------------------------------------ ages
def stage_ages():
    """Age on the saved page of each player's last allowed match of each development season (local pages only)."""
    import extract
    from concurrent.futures import ThreadPoolExecutor
    a = allowed()
    a = a[a.season.isin(DEV)]

    def read(mid):
        p = extract.find_page(int(mid))
        text = extract.read_text(p)
        d, _ = json.JSONDecoder().raw_decode(text, text.find("{", text.find(extract.KEY)))
        return [(int(mid), int(pl["playerId"]), pl.get("age"), pl.get("name")) for side in ("home", "away") for pl in d[side]["players"]]

    with ThreadPoolExecutor(max_workers=12) as pool:
        rows = [r for rs in pool.map(read, a.match_id) for r in rs]
    df = pd.DataFrame(rows, columns=["match_id", "player_id", "age", "page_name"]).merge(a, on="match_id")
    pm = pd.read_parquet(ROOT / "data" / "positions_v2" / "player_match_counts.parquet", columns=["match_id", "player_id", "minutes"])
    played = set(zip(pm[pm.minutes > 0].match_id, pm[pm.minutes > 0].player_id))
    df["played"] = [(m, p) in played for m, p in zip(df.match_id, df.player_id)]
    df = df[df.age.notna() & df.played].sort_values(["date", "match_id"])
    last = df.groupby(["season", "player_id"]).last().reset_index()[["season", "player_id", "age", "match_id", "date", "page_name"]]
    last["source"] = "WhoScored matchCentreData 'age' on the saved page of the player's last allowed match of the season (played)"
    OUT.mkdir(parents=True, exist_ok=True)
    last.to_parquet(OUT / "ages_end_of_season.parquet", index=False)
    log(f"ages: {len(last)} player-seasons from {len(a)} pages")


# ------------------------------------------------------------------------------------------------ step 6
def m0_fit(S: str):
    """M0 (mover-test specification) on outfield player-match units of seasons <= S, outcome pv-v1.2 rating value per 90."""
    import system_fit_model as sm
    U = sm.load_units()
    seasons = [s for s in DEV if s <= S]
    U = U[U.season.isin(seasons)].copy()
    av = pd.read_parquet(ROOT / "data" / "model" / "pv_v1_2" / "action_values.parquet", columns=["match_id", "player_id", "rating_value"])
    av = av[av.player_id.notna()].astype({"player_id": "int64"})
    rv = av.groupby(["match_id", "player_id"]).rating_value.sum()
    U["rv12"] = [rv.get((m, p), 0.0) for m, p in zip(U.match_id, U.player_id.astype("int64"))]
    U["y1_v12"] = U.rv12 * 90 / U.minutes
    corr = float(np.corrcoef(U.y1_v12, U.y1_rating_p90)[0, 1])
    des = sm.Design(U, sm.added_features())
    wmean = float(U.minutes.mean())
    r = sm.fit_mixed(U, "y1_v12", "M0", des, wmean)
    r["design"], r["wmean"], r["fit_seasons"], r["corr_v11_v12_y1"] = des, wmean, seasons, corr
    return r, U


def m0_forecast(r, U, S, pids) -> pd.DataFrame:
    import system_fit_model as sm
    des = r["design"]
    tau2, s2 = float(r["cov_re"][0, 0]), float(r["scale"])
    rows, cv, ok = [], [], []
    for pid in pids:
        mine = U[(U.player_id == pid) & (U.season == S)]
        allm = U[U.player_id == pid]
        if mine.empty:
            ok.append(False)
            rows.append({"player_id": pid, "role": 1, "depth": 0.0, "home": 0.5, **{c: 0.0 for c in sm.OPP}, **{g: 0.0 for g in sm.GS},
                         "opp_strength": 0.0, **{o: float(des.mean[o]) for o in sm.OWN}})
            cv.append(np.nan)
            continue
        ok.append(True)
        w = mine.minutes.to_numpy(float)
        role = int(mine.groupby("role").minutes.sum().idxmax())
        gs = {g: float(np.average(mine[g].astype(float).values, weights=w)) for g in sm.GS}
        rows.append({"player_id": pid, "role": role, "depth": float(np.average(mine.depth.astype(float).values, weights=w)),
                     "home": 0.5, **{c: 0.0 for c in sm.OPP}, **gs, "opp_strength": 0.0, **{o: float(des.mean[o]) for o in sm.OWN}})
        sw = (allm["y1_v12"].notna() * allm.minutes / r["wmean"]).sum()
        cv.append(1.0 / (1.0 / tau2 + sw / s2) if tau2 > 0 else 0.0)
    X = pd.DataFrame(rows)
    p = sm.predict(r, X, des)
    M, names, _ = des.matrix(X, "M0")
    fe_var = np.einsum("ij,jk,ik->i", M, r["fe_cov"].loc[names, names].values, M)
    se = np.sqrt(fe_var + np.array(cv))
    z = 1.6448536269514722
    return pd.DataFrame({"player_id": list(pids), "m0_ok": ok, "m0_role": X.role.values, "m0_forecast": np.where(ok, p, np.nan),
                         "m0_lo90": np.where(ok, p - z * se, np.nan), "m0_hi90": np.where(ok, p + z * se, np.nan)})


class Unusual:
    """Unusualness of a roles-v1 unit: mean distance to every club's same-role template in the same season (scouting rule)."""

    def __init__(self):
        import system_fit_v3 as v3
        self.v3 = v3
        self.P = v3.Profiles()

    def season(self, S: str) -> pd.DataFrame:
        P, v3 = self.P, self.v3
        pool = P.units[P.units.season == S].reset_index(drop=True)
        Z = P.zmat(list(zip(pool.season, pool.player_id, pool.team_id)))
        w = pool.m30.to_numpy(float)
        clubs = sorted(pool.team_id.unique())

        def avg(mask):
            return np.average(Z[mask], axis=0, weights=w[mask])

        cache = {}

        def tmpl(team, role, pid):
            k = (team, role, pid)
            if k not in cache:
                m = ((pool.team_id == team) & (pool.role == role) & (pool.player_id != pid)).to_numpy()
                if pool[m].player_id.nunique() < 2:
                    m = ((pool.role == role) & (pool.player_id != pid)).to_numpy()
                cache[k] = avg(m)
            return cache[k]

        out = []
        for i, u in enumerate(pool.itertuples(index=False)):
            d = [float(v3.dist(Z[i], tmpl(t, int(u.role), int(u.player_id)))) for t in clubs]
            out.append({"season": S, "player_id": int(u.player_id), "team_id": int(u.team_id), "unusualness": float(np.mean(d)),
                        "n_clubs": len(clubs)})
        return pd.DataFrame(out)


def risk_percentiles(T: pd.DataFrame, unus: pd.DataFrame) -> pd.DataFrame:
    """Outfield risk measures within positions v2 group peers (>= 900 minutes, same season)."""
    rp = pd.read_parquet(ROOT / "data" / "system_fit" / "risk" / "risk_profile.parquet",
                         columns=KEY + ["gains_p90", "losses_p90", "turnovers_p90", "counters_conceded_p90", "usage", "value_per100_actions"])
    rp["losses_size_p90"] = -rp.losses_p90
    X = T[KEY + ["group", "peer"]].merge(rp, on=KEY, how="left").merge(unus[KEY + ["unusualness"]], on=KEY, how="left")
    for c in ["gains_p90", "turnovers_p90", "losses_size_p90", "counters_conceded_p90", "unusualness"]:
        X[f"{c}_pct"] = np.nan
        for (s, g), d in X.groupby(["season", "group"]):
            peers = d[d.peer][c].to_numpy(float)
            X.loc[d.index, f"{c}_pct"] = pctile(d[c].to_numpy(float), peers)
    return X


def diamonds(S: str, T: pd.DataFrame, L: pd.DataFrame, B: dict, ages: pd.DataFrame, RP: pd.DataFrame, names: dict, R: dict) -> tuple:
    kb = B["k"] * B["b"]
    d = T[T.season == S]
    agg = d.groupby("player_id").agg(minutes=("minutes", "sum"), value=("rating_value", "sum"), n_rows=("team_id", "size")).reset_index()
    main = d.sort_values("minutes").groupby("player_id").last().reset_index()
    E = main.drop(columns=["minutes"]).merge(agg, on="player_id")
    E["value_p90_season"] = E.value / E.minutes * 90
    E = E[E.minutes >= 900]
    E = E.merge(ages[ages.season == S][["player_id", "age"]], on="player_id", how="left")
    TS = team_seasons([S])
    top6 = set(TS.sort_values(["points", "gd", "gf"], ascending=False).team_id.head(6))
    E["club_top6"] = E.team_id.isin(top6)
    E["eligible"] = (E.age <= 24) & ~E.club_top6
    lv = L[L.season == S].set_index("group")
    E["replacement_p90"] = E.group.map(lv.replacement_p90)
    E["group_mean_p90"] = E.group.map(lv.group_mean_p90)
    r, U = m0_fit(S)
    fc = m0_forecast(r, U, S, E.player_id.tolist())
    E = E.merge(fc, on="player_id", how="left")
    shrunk = (E.minutes * E.value_p90_season + 900 * E.group_mean_p90) / (E.minutes + 900)
    E["score_basis"] = np.where(E.m0_ok.fillna(False).astype(bool), "M0 forecast", np.where(E.group == "GK", "GK: shrunk own value", "no M0 units: shrunk own value"))
    E["forecast_p90"] = np.where(E.m0_ok.fillna(False).astype(bool), E.m0_forecast, shrunk)
    E["score_par38"] = (E.forecast_p90 - E.replacement_p90) * 38 * kb
    E["score_lo90"] = np.where(E.m0_ok.fillna(False).astype(bool), (E.m0_lo90 - E.replacement_p90) * 38 * kb, np.nan)
    E["score_hi90"] = np.where(E.m0_ok.fillna(False).astype(bool), (E.m0_hi90 - E.replacement_p90) * 38 * kb, np.nan)
    rp = RP[RP.season == S].set_index(["player_id", "team_id"])
    E["unusualness_pct"] = [rp.unusualness_pct.get((p, t), np.nan) for p, t in zip(E.player_id, E.team_id)]
    E["turnovers_pct"] = [rp.turnovers_p90_pct.get((p, t), np.nan) for p, t in zip(E.player_id, E.team_id)]
    E["plays_like"] = [("goalkeeper" if g == "GK" else names.get(str(int(rl)), None) if pd.notna(rl) else
                        (names.get(str(int(m)), None) if pd.notna(m) else None))
                       for g, rl, m in zip(E.group, E.roles_v1_role, E.m0_role.where(E.m0_ok.fillna(False).astype(bool)))]
    flags = []
    for x in E.itertuples(index=False):
        f = []
        if x.minutes < 1800:
            f.append("one part-season (< 1,800 minutes)")
        if bool(x.hybrid):
            f.append("plays two positions (hybrid)")
        if x.n_rows > 1:
            f.append("two clubs this season")
        if x.score_basis == "M0 forecast" and (x.m0_hi90 - x.m0_lo90) > 0.15:
            f.append("wide forecast")
        if x.group == "GK":
            f.append("GK: no M0 forecast")
        elif x.score_basis != "M0 forecast":
            f.append("no M0 forecast (shrunk own value)")
        flags.append(f)
    E["reliability_flags"] = flags
    E["market_value"] = None
    el = E[E.eligible].sort_values("score_par38", ascending=False).reset_index(drop=True)
    el["rank_overall"] = np.arange(1, len(el) + 1)
    el["rank_in_group"] = el.groupby("group").cumcount() + 1
    el["top10"] = el.rank_overall <= 10
    el["top5_group"] = el.rank_in_group <= 5
    el["diamond"] = el.top10 | el.top5_group
    meta = {"season": S, "b_k": B, "m0": {"n": r["n"], "converged": r["converged"], "tau2": float(r["cov_re"][0, 0]),
                                          "sigma2": r["scale"], "fit_seasons": r["fit_seasons"], "corr_y1_v11_v12": r["corr_v11_v12_y1"],
                                          "optimiser": r["optimiser"]},
            "top6": sorted(TS[TS.team_id.isin(top6)].team.tolist()), "n_900": len(E), "n_age_known": int(E.age.notna().sum()),
            "n_eligible": len(el), "n_diamonds": int(el.diamond.sum())}
    return el, E, meta


def stage_step6():
    R = rules()
    T = pd.read_parquet(OUT / "par.parquet")
    L = pd.read_csv(OUT / "step3_levels.csv")
    ages = pd.read_parquet(OUT / "ages_end_of_season.parquet")
    names = json.loads((ROOT / "data" / "roles" / "role_names_draft.json").read_text(encoding="utf-8"))["names"]
    UN = Unusual()
    unus = pd.concat([UN.season(s) for s in DEV + [CUR]], ignore_index=True)
    unus.to_parquet(OUT / "unusualness.parquet", index=False)
    RP = risk_percentiles(T, unus)
    RP.to_parquet(OUT / "risk_percentiles.parquet", index=False)
    log("unusualness + risk percentiles done")
    main, E_main, meta_main = diamonds("2025-26", T, L, bk(), ages, RP, names, R)
    main.to_parquet(OUT / "diamonds_2025_26.parquet", index=False)
    E_main.to_parquet(OUT / "diamonds_pool_2025_26.parquet", index=False)
    log(f"2025-26: {meta_main}")
    B24 = bk(["2024-25"])
    retro, E_r, meta_r = diamonds("2024-25", T[T.season == "2024-25"], L[L.season == "2024-25"], B24, ages, RP[RP.season == "2024-25"], names, R)
    retro.to_parquet(OUT / "diamonds_2024_25_retro.parquet", index=False)
    # outcome (2025-26 values; read only after the list above is fixed)
    nx = T[T.season == "2025-26"]
    agg = nx.groupby("player_id").agg(minutes=("minutes", "sum"), value=("rating_value", "sum")).reset_index()
    agg["v90"] = agg.value / agg.minutes * 90
    agg["group"] = agg.player_id.map(nx.sort_values("minutes").groupby("player_id").group.last())
    reg = agg[agg.minutes >= 900].copy()
    reg["top20"] = False
    for g, d in reg.groupby("group"):
        thr = d.v90.quantile(0.8)
        reg.loc[d.index, "top20"] = d.v90 >= thr
    top = reg.set_index("player_id").top20
    retro["played_900_next"] = retro.player_id.isin(reg.player_id)
    retro["top20_next"] = retro.player_id.map(top)
    dd = retro[retro.diamond & retro.played_900_next]
    nd = retro[~retro.diamond & retro.played_900_next]
    k1, n1, k2, n2 = int(dd.top20_next.sum()), len(dd), int(nd.top20_next.sum()), len(nd)
    rc = {"diamonds": {"n_list": int(retro.diamond.sum()), "n_900_next": n1, "top20": k1, "share": k1 / n1 if n1 else None, "ci95": wilson(k1, n1)},
          "non_diamonds": {"n_eligible": int((~retro.diamond).sum()), "n_900_next": n2, "top20": k2, "share": k2 / n2 if n2 else None,
                           "ci95": wilson(k2, n2)},
          "difference": {"value": (k1 / n1 - k2 / n2) if n1 and n2 else None, "ci95_newcombe": newcombe(k1, n1, k2, n2) if n1 and n2 else None},
          "base_rate_top20_all_900": float(reg.top20.mean())}
    retro.to_parquet(OUT / "diamonds_2024_25_retro.parquet", index=False)
    wjson("step6.json", {"settings_sha256": settings_sha(), "rule": R["step6_diamonds"], "main": meta_main, "retro": meta_r,
                         "retro_check": rc})
    log(f"retro: {json.dumps(rc)}")


# ------------------------------------------------------------------------------------------------ step 7
BLOCK_NOUN = {"Defending": "defender", "Progression": "progressor", "Progression and retention": "progressor", "Creation": "creator",
              "Attacking": "goal threat", "Aerial": "aerial threat", "Link-up": "link-up player", "Pressing": "presser",
              "Attacking set pieces": "set-piece threat", "Shot-stopping": "shot-stopper", "Box control": "box commander",
              "Sweeping": "sweeper", "Distribution": "distributor"}
GROUP_NOUN = {"GK": "goalkeeper", "CB": "centre-back", "FB": "full-back", "DM/CM": "central midfielder", "AM": "attacking midfielder",
              "W": "winger", "ST": "striker"}
RISK_PHRASE = {"turnovers_p90": "loses the ball often", "losses_size_p90": "his mistakes cost a lot of value",
               "counters_conceded_p90": "his turnovers lead to counter-attacks", "unusualness": "unusual profile, harder to predict at a new club"}
RISK_KEYS = ["turnovers_p90", "losses_size_p90", "counters_conceded_p90", "unusualness"]


def block_ratings(T: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    tmpl = json.loads((ROOT / "config" / "position_templates_v2_1.json").read_text(encoding="utf-8"))["groups"]
    M = pd.read_parquet(ROOT / "app" / "data" / "v2" / "positions_metrics.parquet")
    M = T[KEY].merge(M, on=KEY, how="left")
    out = pd.DataFrame(T[KEY].copy())
    spec = {}
    for g, v in tmpl.items():
        spec[g] = []
        for b in v["blocks"]:
            mets = [(c["metric"], c["direction"]) for c in b["chosen"]]
            rated = [(m, d) for m, d in mets if d in ("good", "bad")]
            spec[g].append({"block": b["block"], "metrics": mets, "rated": bool(rated)})
    for g, blocks in spec.items():
        idx = M.index[(M.group == g) & M.peer.fillna(False).astype(bool)]
        for b in blocks:
            col = f"block::{b['block']}"
            if col not in out:
                out[col] = np.nan
            if not b["rated"]:
                continue
            parts = []
            for m, d in b["metrics"]:
                if d == "good":
                    parts.append(M.loc[idx, f"{m}_pct"])
                elif d == "bad":
                    parts.append(100 - M.loc[idx, f"{m}_pct"])
            out.loc[idx, col] = pd.concat(parts, axis=1).mean(axis=1, skipna=True)
    return out, spec


def ovr(T: pd.DataFrame, draws: np.ndarray) -> pd.DataFrame:
    O = T[KEY + ["group", "peer", "minutes", "value_p90"]].copy()
    O["ovr"], O["ovr_lo90"], O["ovr_hi90"] = np.nan, np.nan, np.nan
    for (s, g), d in O.groupby(["season", "group"]):
        ref = "2025-26" if s == CUR else s
        peers = T[(T.season == ref) & (T.group == g) & T.peer].value_p90.to_numpy(float)
        p = pctile(d.value_p90.to_numpy(float), peers)
        O.loc[d.index, "ovr_pct"] = p
        O.loc[d.index, "ovr"] = np.minimum(99, np.round(p))
        P = pctile(draws[d.index.to_numpy()].ravel(), peers).reshape(len(d), -1)
        O.loc[d.index, "ovr_lo90"] = np.minimum(99, np.round(np.percentile(P, 5, axis=1)))
        O.loc[d.index, "ovr_hi90"] = np.minimum(99, np.round(np.percentile(P, 95, axis=1)))
        O.loc[d.index, "ovr_peer_season"] = ref
        O.loc[d.index, "ovr_n_peers"] = len(peers)
    O["low_minutes"] = O.minutes < 900
    return O


def scout_summary(row: dict, spec_blocks: list, group: str) -> dict:
    """Rule-based statement + the Analyst numbers it rests on (templates and rules: config step7 scout_summaries)."""
    rated = [(b["block"], row.get(f"block::{b['block']}")) for b in spec_blocks if b["rated"]]
    rated = [(b, v) for b, v in rated if v is not None and np.isfinite(v)]
    rated.sort(key=lambda t: -t[1])
    if len(rated) == 0:
        return {}
    s1, v1 = rated[0]
    s2, v2 = rated[1] if len(rated) > 1 else (rated[0][0], rated[0][1])
    o = row.get("ovr")
    risk = {k: row.get(f"{k}_pct") for k in RISK_KEYS}
    risk = {k: v for k, v in risk.items() if v is not None and np.isfinite(v)}
    top_risk = max(risk, key=risk.get) if risk else None
    top_risk_pct = risk.get(top_risk) if top_risk else None
    gains = row.get("gains_p90_pct")
    turn = row.get("turnovers_p90_pct")
    fin = lambda x: x is not None and np.isfinite(x)  # noqa: E731
    w1, w2, n1 = s1.lower(), s2.lower(), BLOCK_NOUN.get(s1, s1.lower())
    if fin(gains) and fin(turn) and gains >= 90 and turn >= 85:
        tid, text = "high_risk_creator", f"High-risk, high-reward {n1}: among the top 10% for value gained but gives the ball away often."
    elif fin(o) and o >= 90 and v1 >= 80 and v2 >= 80:
        tid, text = "elite", f"Elite {GROUP_NOUN[group]}: top-level {w1} and {w2}."
    elif fin(turn) and turn <= 25 and v1 >= 70:
        tid, text = "secure", f"Secure {n1} who rarely loses the ball; also good at {w2}."
    elif v1 >= 80 and v2 < 50:
        tid, text = "specialist", f"Specialist {n1}: {w1} stands out, the rest is below the group's middle."
    elif v1 >= 70 and v2 >= 70:
        tid, text = "two_strengths", f"Strong at {w1} and {w2}."
    elif fin(o) and o < 25:
        tid, text = "below_level", f"Below his position's level on value added; best area: {w1}."
    else:
        tid, text = "default", f"Solid {GROUP_NOUN[group]}; best areas: {w1} and {w2}."
    clause = None
    if top_risk and top_risk_pct >= 85 and tid != "high_risk_creator":
        clause = top_risk
        text += f" Watch: {RISK_PHRASE[top_risk]}."
    analyst = {"ovr": o, "s1": s1, "s1_rating": v1, "s2": s2, "s2_rating": v2, "gains_p90_pct": gains, "turnovers_p90_pct": turn,
               "top_risk_flag": top_risk, "top_risk_pct": top_risk_pct, "risk_clause": clause,
               "blocks": {b: v for b, v in rated}}
    return {"template": tid, "scout": text, "analyst": analyst}


def check_summary(s: dict) -> bool:
    """Re-evaluate the template rule and the risk clause from the stored Analyst numbers."""
    a = s["analyst"]
    fin = lambda x: x is not None and np.isfinite(x)  # noqa: E731
    o, v1, v2, g, t = a["ovr"], a["s1_rating"], a["s2_rating"], a["gains_p90_pct"], a["turnovers_p90_pct"]
    order = [("high_risk_creator", fin(g) and fin(t) and g >= 90 and t >= 85),
             ("elite", fin(o) and o >= 90 and v1 >= 80 and v2 >= 80),
             ("secure", fin(t) and t <= 25 and v1 >= 70),
             ("specialist", v1 >= 80 and v2 < 50),
             ("two_strengths", v1 >= 70 and v2 >= 70),
             ("below_level", fin(o) and o < 25),
             ("default", True)]
    expect = next(k for k, ok in order if ok)
    if expect != s["template"]:
        return False
    blocks = a["blocks"]
    if max(blocks.values()) != v1 or (len(blocks) > 1 and sorted(blocks.values())[-2] != v2):
        return False
    want_clause = a["top_risk_flag"] is not None and a["top_risk_pct"] >= 85 and expect != "high_risk_creator"
    if want_clause != (a["risk_clause"] is not None) or (want_clause and RISK_PHRASE[a["top_risk_flag"]] not in s["scout"]):
        return False
    if not want_clause and "Watch:" in s["scout"]:
        return False
    return True


def stage_step7():
    R = rules()
    T = pd.read_parquet(OUT / "par.parquet")
    D = pd.read_parquet(OUT / "value_p90_draws.parquet")
    assert (D[KEY].values == T[KEY].values).all()
    draws = D[[f"d{j}" for j in range(R["n_boot"])]].to_numpy()
    O = ovr(T, draws)
    BR, spec = block_ratings(T)
    RP = pd.read_parquet(OUT / "risk_percentiles.parquet")
    X = O.merge(BR, on=KEY).merge(RP.drop(columns=["group", "peer"]), on=KEY, how="left")
    X = X.merge(T[KEY + ["player_name", "team", "PAR", "PAR_lo", "PAR_hi"]], on=KEY)
    rows = []
    for r in X.to_dict("records"):
        if not r["peer"]:
            continue
        s = scout_summary(r, spec[r["group"]], r["group"])
        if not s:
            continue
        rows.append({**{k: r[k] for k in KEY + ["player_name", "team", "group"]}, "template": s["template"], "scout": s["scout"],
                     "analyst": json.dumps(s["analyst"], default=_np)})
    SS = pd.DataFrame(rows)
    bad = [i for i, r in SS.iterrows() if not check_summary({"template": r.template, "scout": r.scout, "analyst": json.loads(r.analyst)})]
    assert not bad, f"{len(bad)} Scout statements inconsistent"
    X.to_parquet(OUT / "ratings.parquet", index=False)
    SS.to_parquet(OUT / "scout_summaries.parquet", index=False)
    wjson("block_spec.json", spec)
    import par_language
    pl = par_language.build(R)
    CONTENT.mkdir(parents=True, exist_ok=True)
    (CONTENT / "plain_language.json").write_text(json.dumps(pl, indent=1, ensure_ascii=False, default=_np) + "\n", encoding="utf-8", newline="\n")
    wjson("step7.json", {"settings_sha256": settings_sha(), "n_ovr": int(O.ovr.notna().sum()), "n_scout": len(SS),
                         "templates": SS.template.value_counts().to_dict(), "inconsistent": len(bad)})
    log(f"step7: {len(SS)} Scout summaries {SS.template.value_counts().to_dict()}; plain language {len(pl['metrics'])} metrics, "
        f"{len(pl['findings'])} findings")


# ------------------------------------------------------------------------------------------------ export
APP_PAR = ROOT / "app" / "data" / "par"
ARCHIVE = ROOT / "app" / "data_archive" / "pre_par"


def stage_export():
    R = rules()
    if not APP_PAR.exists():
        if ARCHIVE.exists():
            raise SystemExit(f"{ARCHIVE} exists; never overwritten")
        src = ROOT / "app" / "data"
        files = sorted(p for p in src.rglob("*") if p.is_file())
        before = {p.relative_to(src).as_posix(): sha_file(p) for p in files}
        for p in files:
            q = ARCHIVE / p.relative_to(src)
            q.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, q)
        after = {p.relative_to(ARCHIVE).as_posix(): sha_file(p) for p in sorted(ARCHIVE.rglob("*")) if p.is_file()}
        assert before == after
        (ARCHIVE / "archive_hashes.json").write_text(json.dumps({"archived": "before the PAR export", "files": before}, indent=1),
                                                     encoding="utf-8")
        log(f"archived {len(before)} files to {ARCHIVE.relative_to(ROOT)}")
    APP_PAR.mkdir(parents=True, exist_ok=True)
    T = pd.read_parquet(OUT / "par.parquet")
    keep = KEY + ["player_name", "team", "group", "hybrid", "label", "minutes", "matches", "rating_value", "value_p90", "value_p90_lo",
                  "value_p90_hi", "value_p90_boot_sd", "replacement_p90", "average_p90", "level_season", "goal_contribution",
                  "PAR", "PAR_lo", "PAR_hi", "PAA", "PAA_lo", "PAA_hi", "PAR_per38", "PAR_per38_lo", "PAR_per38_hi", "PAR_per90"]
    T[keep].to_parquet(APP_PAR / "par.parquet", index=False)
    shutil.copy2(OUT / "value_p90_draws.parquet", APP_PAR / "departure_draws.parquet")
    shutil.copy2(OUT / "bk_draws.json", APP_PAR / "departure_bk.json")
    for f in ["clubs.parquet", "clubs_positions.parquet", "ratings.parquet", "scout_summaries.parquet", "diamonds_2025_26.parquet",
              "diamonds_2024_25_retro.parquet", "block_spec.json"]:
        shutil.copy2(OUT / f, APP_PAR / f)
    meta = {"settings_sha256": settings_sha(), "steps": {k: rjson(f"step{k}.json") for k in (1, 2, 4, 6)},
            "levels": rjson("step3.json")["levels"]}
    (APP_PAR / "par_meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False, default=_np), encoding="utf-8")
    h = {p.relative_to(ROOT).as_posix(): sha_file(p) for p in sorted(APP_PAR.rglob("*")) if p.is_file()}
    wjson("export_hashes.json", {"settings_sha256": settings_sha(), "files": h})
    log(f"exported {len(h)} files to app/data/par")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    {"snapshot": stage_snapshot, "check": stage_check, "step1": stage_step1, "step2": stage_step2, "step3": stage_step3,
     "step4": stage_step4, "step5": stage_step5, "ages": stage_ages, "step6": stage_step6, "step7": stage_step7,
     "export": stage_export}.get(cmd, lambda: print(__doc__))()
