"""v6 shared helpers: configs (hash-checked), data loaders, final tables, Elo, splits, reliability, empirical-Bayes shrinkage,
and the multilevel fits registered in config/v6_prereg.json [registration].multilevel_method:

* logistic random-intercept models by maximum likelihood with Gauss-Hermite quadrature (numpy/scipy);
* weighted Gaussian linear mixed models by profiled maximum likelihood, own numpy/scipy implementation (`lmm`; prereg amendment 1:
  statsmodels fails to import with the installed scipy), rows scaled by sqrt(weight);
* boundary-corrected likelihood-ratio tests for variance components.

Reads saved outputs only. Writes nothing.
"""
from __future__ import annotations

import hashlib
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize, stats
from scipy.special import expit, logit

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "v6"
DEV = ["2024-25", "2025-26"]
CUR = "2026-27"


def canon(o) -> bytes:
    return json.dumps(o, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def _cfg(name: str, sec: str) -> dict:
    d = json.loads((ROOT / "config" / name).read_text(encoding="utf-8"))
    got = hashlib.sha256(canon(d[sec])).hexdigest()
    if got != d["settings_sha256"]:
        raise SystemExit(f"config/{name} [{sec}] hash mismatch: {got} != {d['settings_sha256']}")
    return d[sec]


def defs() -> dict:
    return _cfg("v6_definitions.json", "rules")


def prereg() -> dict:
    return _cfg("v6_prereg.json", "registration")


def cfg_hashes() -> dict:
    out = {}
    for n in ("v6_definitions.json", "v6_prereg.json"):
        d = json.loads((ROOT / "config" / n).read_text(encoding="utf-8"))
        out[n] = {"settings_sha256": d["settings_sha256"], "file_sha256": hashlib.sha256((ROOT / "config" / n).read_bytes()).hexdigest()}
    return out


def provenance(source: str, **extra) -> dict:
    h = cfg_hashes()
    return {"version": "v6", "source": source, "definitions_sha256": h["v6_definitions.json"]["settings_sha256"],
            "prereg_sha256": h["v6_prereg.json"]["settings_sha256"], **extra}


def clean(o):
    """JSON-safe: NaN/inf -> None, numpy scalars -> python."""
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        f = float(o)
        return None if not np.isfinite(f) else f
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, pd.Timestamp):
        return o.isoformat()
    return o


def dump(name: str, obj) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(json.dumps(clean(obj), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def load(name: str):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def season_fix(s: pd.Series) -> pd.Series:
    s = s.astype(str)
    return s.where(~s.str.contains("/"), s.str[:4] + "-" + s.str[7:9])


# ----------------------------------------------------------------------------------------------------------------- matches
def matches() -> pd.DataFrame:
    m = pd.read_parquet(ROOT / "data" / "clean" / "matches_all.parquet",
                        columns=["match_id", "season", "start_date", "home_team_id", "home_team", "away_team_id", "away_team", "home_score", "away_score"])
    m["season"] = season_fix(m.season)
    m["date"] = pd.to_datetime(m.start_date)
    return m.sort_values(["date", "match_id"]).reset_index(drop=True)


def final_tables(m: pd.DataFrame | None = None) -> pd.DataFrame:
    """Final table per season (2026-27: after round 10). Points, then GD, then GF, then name."""
    m = matches() if m is None else m
    rows = []
    for r in m.itertuples():
        hs, as_ = int(r.home_score), int(r.away_score)
        hp, ap = (3, 0) if hs > as_ else (0, 3) if hs < as_ else (1, 1)
        rows.append((r.season, r.home_team_id, r.home_team, hp, hs, as_))
        rows.append((r.season, r.away_team_id, r.away_team, ap, as_, hs))
    t = pd.DataFrame(rows, columns=["season", "team_id", "team", "pts", "gf", "ga"])
    t = t.groupby(["season", "team_id", "team"], as_index=False).sum()
    t["gd"] = t.gf - t.ga
    t = t.sort_values(["season", "pts", "gd", "gf", "team"], ascending=[True, False, False, False, True])
    t["rank"] = t.groupby("season").cumcount() + 1
    t["top_six"] = t["rank"] <= 6
    t["bottom_six"] = t["rank"] >= 15
    t["top_half"] = t["rank"] <= 10
    return t.reset_index(drop=True)


def elo_prematch(m: pd.DataFrame | None = None) -> pd.DataFrame:
    """Pre-match Elo (prereg WIN_PROBABILITY.pre_match_strength): earlier results only."""
    m = matches() if m is None else m
    K, HA, NEW = 20.0, 60.0, 1450.0
    R: dict[int, float] = {}
    season = None
    out = []
    for r in m.itertuples():
        if r.season != season:
            if season is not None:
                R = {t: 1500 + (v - 1500) * (2 / 3) for t, v in R.items()}
            season = r.season
        h, a = int(r.home_team_id), int(r.away_team_id)
        for t in (h, a):
            if t not in R:
                R[t] = 1500.0 if season == DEV[0] else NEW
        rh, ra = R[h], R[a]
        out.append((r.match_id, h, a, rh, ra))
        e = 1 / (1 + 10 ** (-(rh + HA - ra) / 400))
        s = 1.0 if r.home_score > r.away_score else 0.5 if r.home_score == r.away_score else 0.0
        R[h] = rh + K * (s - e)
        R[a] = ra - K * (s - e)
    return pd.DataFrame(out, columns=["match_id", "home_team_id", "away_team_id", "elo_home", "elo_away"])


# ----------------------------------------------------------------------------------------------------------------- splits
def odd_even(df: pd.DataFrame, who: str | list, date_col: str = "date", match_col: str = "match_id") -> pd.Series:
    """Half (0/1) per row: each unit's distinct matches sorted by date, alternately assigned (first match -> 0)."""
    who = [who] if isinstance(who, str) else list(who)
    u = df[who + [match_col, date_col]].drop_duplicates(who + [match_col]).sort_values(who + [date_col, match_col])
    u["half"] = u.groupby(who).cumcount() % 2
    return df[who + [match_col]].merge(u[who + [match_col, "half"]], on=who + [match_col], how="left")["half"].values


def spearman_brown(a, b) -> dict:
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    n = int(ok.sum())
    if n < 5 or np.std(a[ok]) == 0 or np.std(b[ok]) == 0:
        return {"r_half": None, "reliability": 0.0, "n": n}
    r = float(np.corrcoef(a[ok], b[ok])[0, 1])
    return {"r_half": r, "reliability": float(2 * r / (1 + r)) if r > 0 else 0.0, "n": n}


def eb_normal(raw, se2) -> dict:
    """Normal-normal EB (prereg CLUTCH_VALUE.shrink)."""
    raw, se2 = np.asarray(raw, float), np.asarray(se2, float)
    ok = np.isfinite(raw) & np.isfinite(se2)
    mu = float(np.mean(raw[ok])) if ok.any() else 0.0
    tau2 = float(max(0.0, np.var(raw[ok], ddof=1) - np.mean(se2[ok]))) if ok.sum() > 1 else 0.0
    f = np.where(ok, tau2 / (tau2 + se2), np.nan) if tau2 > 0 else np.where(ok, 0.0, np.nan)
    shr = mu + (raw - mu) * f
    psd = np.sqrt(np.where(ok, tau2 * se2 / (tau2 + se2), np.nan)) if tau2 > 0 else np.where(ok, 0.0, np.nan)
    return {"mu": mu, "tau2": tau2, "shrunk": shr, "lo": shr - 1.645 * psd, "hi": shr + 1.645 * psd, "factor": f}


def boot_se2(values: pd.DataFrame, who: str, num: str, den: str, B: int = 1000, seed: int = 6, scale: float = 90.0) -> pd.Series:
    """Match-bootstrap variance of scale * sum(num)/sum(den) per unit; `values` has one row per unit-match."""
    rng = np.random.default_rng(seed)
    out = {}
    for k, g in values.groupby(who, sort=False):
        n = g[num].to_numpy(float)
        d = g[den].to_numpy(float)
        if len(g) < 2 or d.sum() <= 0:
            out[k] = np.nan
            continue
        idx = rng.integers(0, len(g), size=(B, len(g)))
        ds = d[idx].sum(1)
        v = np.where(ds > 0, scale * n[idx].sum(1) / np.where(ds > 0, ds, 1), np.nan)
        out[k] = float(np.nanvar(v, ddof=1))
    return pd.Series(out)


# ----------------------------------------------------------------------------------------------------------------- variance tests
def p_boundary(lr: float, df_full: int) -> float:
    """Boundary-corrected LRT p: 1 component 0.5 chi2_1; slope+cov vs intercept 0.5 chi2_1 + 0.5 chi2_2."""
    lr = max(0.0, float(lr))
    if df_full == 1:
        return float(0.5 * stats.chi2.sf(lr, 1)) if lr > 0 else 0.5
    return float(0.5 * stats.chi2.sf(lr, 1) + 0.5 * stats.chi2.sf(lr, 2))


# ----------------------------------------------------------------------------------------------------------------- logistic GLMM
GH_X, GH_W = np.polynomial.hermite.hermgauss(25)


class LogitRI:
    """y ~ X beta + b_group, b ~ N(0, s^2); ML by Gauss-Hermite quadrature (25 nodes)."""

    def __init__(self, y, X, g):
        self.y = np.asarray(y, float)
        self.X = np.asarray(X, float)
        codes, self.levels = pd.factorize(pd.Series(g), sort=True)
        self.g = codes
        self.J = len(self.levels)

    def _ll_nodes(self, beta, s):
        eta = self.X @ beta
        b = np.sqrt(2) * s * GH_X                          # (K,)
        e = eta[:, None] + b[None, :]                       # (n, K)
        ll = self.y[:, None] * e - np.logaddexp(0, e)
        L = np.zeros((self.J, len(GH_X)))
        np.add.at(L, self.g, ll)
        return L

    def negll(self, th):
        beta, s = th[:-1], np.exp(th[-1])
        L = self._ll_nodes(beta, s)
        m = L.max(1, keepdims=True)
        lj = m[:, 0] + np.log((np.exp(L - m) * GH_W[None, :]).sum(1) / np.sqrt(np.pi))
        return -lj.sum()

    def fit_null(self):
        def f(beta):
            e = self.X @ beta
            return -(self.y * e - np.logaddexp(0, e)).sum()
        r = optimize.minimize(f, np.zeros(self.X.shape[1]), method="BFGS")
        self.beta0, self.ll0 = r.x, -r.fun
        return self

    def fit(self):
        self.fit_null()
        best = None
        for ls in (np.log(0.05), np.log(0.3)):
            r = optimize.minimize(self.negll, np.r_[self.beta0, ls], method="L-BFGS-B",
                                  bounds=[(None, None)] * self.X.shape[1] + [(np.log(1e-4), np.log(5))])
            if best is None or r.fun < best.fun:
                best = r
        self.beta, self.s, self.ll = best.x[:-1], float(np.exp(best.x[-1])), -best.fun
        if self.ll < self.ll0:          # variance at the boundary
            self.beta, self.s, self.ll = self.beta0, 0.0, self.ll0
        self.lr = 2 * (self.ll - self.ll0)
        self.p = p_boundary(self.lr, 1)
        return self

    def posterior(self, grid_n: int = 401) -> pd.DataFrame:
        """Posterior of each group's b on a grid: mean, sd, 5th and 95th percentiles."""
        s = self.s
        if s <= 1e-6:
            z = np.zeros(self.J)
            return pd.DataFrame({"group": self.levels, "b": z, "b_sd": z, "b_lo": z, "b_hi": z})
        grid = np.linspace(-6 * s, 6 * s, grid_n)
        eta = self.X @ self.beta
        L = np.zeros((self.J, grid_n))
        for k0 in range(0, grid_n, 50):
            gg = grid[k0:k0 + 50]
            e = eta[:, None] + gg[None, :]
            ll = self.y[:, None] * e - np.logaddexp(0, e)
            part = np.zeros((self.J, len(gg)))
            np.add.at(part, self.g, ll)
            L[:, k0:k0 + 50] = part
        L += stats.norm.logpdf(grid, 0, s)[None, :]
        L -= L.max(1, keepdims=True)
        P = np.exp(L)
        P /= P.sum(1, keepdims=True)
        mean = P @ grid
        sd = np.sqrt(np.maximum(P @ grid ** 2 - mean ** 2, 0))
        C = np.cumsum(P, 1)
        lo = np.array([np.interp(0.05, c, grid) for c in C])
        hi = np.array([np.interp(0.95, c, grid) for c in C])
        return pd.DataFrame({"group": self.levels, "b": mean, "b_sd": sd, "b_lo": lo, "b_hi": hi})


# ----------------------------------------------------------------------------------------------------------------- Gaussian LMM
class LMMResult:
    """Result of `lmm` (attribute names follow statsmodels MixedLM results where they overlap)."""

    def __init__(self, **kw):
        self.__dict__.update(kw)


def _lmm_profile(theta, q, S, n):
    """Profiled ML deviance pieces for relative-covariance Cholesky theta (amendment_1: own numpy/scipy implementation)."""
    Lam = np.zeros((q, q))
    Lam[np.tril_indices(q)] = theta
    ZtZ, ZtX, Zty = S["ZtZ"], S["ZtX"], S["Zty"]
    A = np.einsum("ji,gjk,kl->gil", Lam, ZtZ, Lam) + np.eye(q)[None]
    sign, logdet = np.linalg.slogdet(A)
    LtZtX = np.einsum("ji,gjp->gip", Lam, ZtX)
    LtZty = np.einsum("ji,gj->gi", Lam, Zty)
    AiX = np.linalg.solve(A, LtZtX)
    Aiy = np.linalg.solve(A, LtZty[..., None])[..., 0]
    XVX = S["XtX"] - np.einsum("gip,giq->pq", LtZtX, AiX)
    XVy = S["Xty"] - np.einsum("gip,gi->p", LtZtX, Aiy)
    yVy = S["yty"] - np.einsum("gi,gi->", LtZty, Aiy)
    beta = np.linalg.solve(XVX, XVy)
    rss = float(yVy - XVy @ beta)
    s2 = max(rss / n, 1e-300)
    ll = -0.5 * (n * np.log(2 * np.pi * s2) + logdet.sum() + n)
    return ll, beta, s2, Lam, A, XVX


def lmm(y, X, Z, groups, weights=None, reml: bool = False):
    """Weighted Gaussian LMM by maximum likelihood, own numpy/scipy implementation (config/v6_prereg.json amendment_1).

    y = X b + Z u_g + e, u_g ~ N(0, s2 * Lam Lam'), e ~ N(0, s2 / w). Rows are scaled by sqrt(w); the relative covariance
    Cholesky factor Lam is optimised on the profiled likelihood (beta and s2 profiled out). Z = random-effect design (n, q).
    """
    if reml:
        raise ValueError("ML only")
    y = np.asarray(y, float)
    X = np.asarray(X, float)
    Z = np.asarray(Z, float).reshape(len(y), -1)
    if weights is not None:
        w = np.sqrt(np.asarray(weights, float))
        y, X, Z = y * w, X * w[:, None], Z * w[:, None]
    n, q = len(y), Z.shape[1]
    codes, levels = pd.factorize(pd.Series(np.asarray(groups)), sort=True)
    G = len(levels)
    S = {"ZtZ": np.zeros((G, q, q)), "ZtX": np.zeros((G, q, X.shape[1])), "Zty": np.zeros((G, q)),
         "XtX": X.T @ X, "Xty": X.T @ y, "yty": float(y @ y)}
    np.add.at(S["ZtZ"], codes, Z[:, :, None] * Z[:, None, :])
    np.add.at(S["ZtX"], codes, Z[:, :, None] * X[:, None, :])
    np.add.at(S["Zty"], codes, Z * y[:, None])
    k = q * (q + 1) // 2
    diag = [i * (i + 1) // 2 + i for i in range(q)]          # positions of the diagonal in tril order

    def f(th):
        return -_lmm_profile(th, q, S, n)[0]
    best = None
    for start in (0.1, 0.5, 1.0):
        th0 = np.zeros(k)
        th0[diag] = start
        bounds = [(0.0, None) if i in diag else (None, None) for i in range(k)]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = optimize.minimize(f, th0, method="L-BFGS-B", bounds=bounds)
        if best is None or r.fun < best.fun:
            best = r
    ll, beta, s2, Lam, A, XVX = _lmm_profile(best.x, q, S, n)
    cov_re = s2 * Lam @ Lam.T
    # BLUPs and their conditional covariance
    resid_Z = S["Zty"] - np.einsum("gqp,p->gq", S["ZtX"], beta)
    LtR = np.einsum("ji,gj->gi", Lam, resid_Z)
    Ai = np.linalg.inv(A)
    u = np.einsum("ij,gjk,gk->gi", Lam, Ai, LtR)
    ucov = s2 * np.einsum("ij,gjk,lk->gil", Lam, Ai, Lam)
    cov_beta = s2 * np.linalg.inv(XVX)
    return LMMResult(llf=float(ll), fe_params=beta, bse_fe=np.sqrt(np.diag(cov_beta)), cov_re=cov_re, scale=float(s2),
                     random_effects={levels[i]: u[i] for i in range(G)}, random_effects_cov={levels[i]: ucov[i] for i in range(G)},
                     converged=bool(best.success), method="profiled ML, numpy/scipy (amendment_1)")


def ols_ll(y, X, weights=None) -> float:
    """ML log-likelihood of the weighted Gaussian model without random effects (same scaling as lmm)."""
    y = np.asarray(y, float)
    X = np.asarray(X, float)
    if weights is not None:
        w = np.sqrt(np.asarray(weights, float))
        y, X = y * w, X * w[:, None]
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    r = y - X @ beta
    s2 = r @ r / len(y)
    return float(-0.5 * len(y) * (np.log(2 * np.pi * s2) + 1))


def lmm_blups(res, q: int) -> pd.DataFrame:
    """BLUPs and posterior SDs of the random effects (q columns) per group."""
    re = res.random_effects
    cov = res.cov_re.values if hasattr(res.cov_re, "values") else np.asarray(res.cov_re)
    rows = []
    try:
        pcov = res.random_effects_cov
    except Exception:  # noqa: BLE001
        pcov = {}
    for g, v in re.items():
        v = np.asarray(v, float).reshape(-1)[:q]
        c = np.asarray(pcov.get(g, np.zeros((q, q))), float).reshape(q, q) if pcov else np.zeros((q, q))
        rows.append([g, *v, *np.sqrt(np.clip(np.diag(c), 0, None))])
    cols = ["group"] + [f"u{i}" for i in range(q)] + [f"u{i}_sd" for i in range(q)]
    _ = cov
    return pd.DataFrame(rows, columns=cols)


def logit_clip(p):
    return logit(np.clip(np.asarray(p, float), 1e-4, 1 - 1e-4))


__all__ = ["ROOT", "OUT", "DEV", "CUR", "defs", "prereg", "provenance", "dump", "load", "clean", "matches", "final_tables",
           "elo_prematch", "odd_even", "spearman_brown", "eb_normal", "boot_se2", "p_boundary", "LogitRI", "lmm", "ols_ll",
           "lmm_blups", "logit_clip", "expit", "season_fix"]


# ----------------------------------------------------------------------------------------------------------------- Poisson GLMM
def _pirls(y, X, Z, off, g, G, P, beta, U, lgy, max_iter: int = 60, tol: float = 1e-8):
    """Penalised IRLS for a Poisson GLMM with log link (config/v6_amendment_2.json PRESSURE_PROPORTIONAL): fixed effects and
    random effects found jointly for a given random-effect precision P (q x q). Returns the Laplace log-likelihood and the fit."""
    n, p = X.shape
    q = Z.shape[1]

    def pen(beta, U):
        eta = off + X @ beta + np.einsum("ij,ij->i", Z, U[g])
        eta = np.minimum(eta, 50)
        return float(np.sum(y * eta - np.exp(eta)) - 0.5 * np.einsum("gi,ij,gj->", U, P, U)), eta

    cur, eta = pen(beta, U)
    for _ in range(max_iter):
        mu = np.exp(eta)
        r = y - mu
        gb = X.T @ r
        gu = np.stack([np.bincount(g, weights=Z[:, a] * r, minlength=G) for a in range(q)], 1) - U @ P
        Hbb = (X * mu[:, None]).T @ X
        Hub = np.stack([np.stack([np.bincount(g, weights=mu * Z[:, a] * X[:, k], minlength=G) for k in range(p)], 1) for a in range(q)], 1)   # G,q,p
        Huu = np.stack([np.stack([np.bincount(g, weights=mu * Z[:, a] * Z[:, b], minlength=G) for b in range(q)], 1) for a in range(q)], 1)  # G,q,q
        Huu = Huu + P[None]
        Hi = np.linalg.inv(Huu)
        HiHub = Hi @ Hub                                                         # G,q,p
        A = Hbb - np.einsum("gqp,gqr->pr", Hub, HiHub)
        b = gb - np.einsum("gqp,gq->p", HiHub, gu)
        db = np.linalg.solve(A, b)
        dU = np.einsum("gqr,gr->gq", Hi, gu - np.einsum("gqp,p->gq", Hub, db))
        step = 1.0
        while True:
            nb, nU = beta + step * db, U + step * dU
            new, neta = pen(nb, nU)
            if new >= cur - 1e-10 or step < 1e-4:
                break
            step /= 2
        beta, U, eta = nb, nU, neta
        done = abs(new - cur) < tol * (1 + abs(cur)) and max(np.abs(step * db).max(), np.abs(step * dU).max()) < 1e-6
        cur = new
        if done:
            break
    mu = np.exp(eta)
    Huu = np.stack([np.stack([np.bincount(g, weights=mu * Z[:, a] * Z[:, b], minlength=G) for b in range(q)], 1) for a in range(q)], 1) + P[None]
    sign, logdetH = np.linalg.slogdet(Huu)
    sP, logdetP = np.linalg.slogdet(P)
    ll = float(np.sum(y * eta - mu) - lgy - 0.5 * np.einsum("gi,ij,gj->", U, P, U) + 0.5 * G * logdetP - 0.5 * logdetH.sum())
    return ll, beta, U, Huu


def _sigma(theta, q):
    if q == 1:
        return np.array([[np.exp(2 * theta[0])]])
    s0, s1, rho = np.exp(theta[0]), np.exp(theta[1]), np.tanh(theta[2])
    return np.array([[s0 * s0, rho * s0 * s1], [rho * s0 * s1, s1 * s1]])


def poisson_glmm(y, X, Z, groups, offset, start=None):
    """Poisson GLMM, log link, random intercept (q = 1) or random intercept and slope with free covariance (q = 2), by the
    Laplace approximation (penalised IRLS for fixed and random effects given Sigma; Sigma by Nelder-Mead on the Laplace
    log-likelihood). Own numpy/scipy implementation (config/v6_amendment_2.json). Returns a dict with llf, beta, Sigma,
    correlation, random effects (G, q), their conditional SDs and the group levels."""
    from scipy.optimize import minimize
    from scipy.special import gammaln
    y = np.asarray(y, float)
    X = np.asarray(X, float)
    Z = np.asarray(Z, float).reshape(len(y), -1)
    off = np.asarray(offset, float)
    levels, g = np.unique(np.asarray(groups), return_inverse=True)
    G, q = len(levels), Z.shape[1]
    lgy = float(gammaln(y + 1).sum())
    # start: Poisson GLM by IRLS
    beta = np.zeros(X.shape[1])
    beta[0] = np.log(max(y.sum(), 1e-9) / np.exp(off).sum())
    for _ in range(50):
        mu = np.exp(off + X @ beta)
        step = np.linalg.solve((X * mu[:, None]).T @ X, X.T @ (y - mu))
        beta = beta + step
        if np.abs(step).max() < 1e-10:
            break
    state = {"beta": beta, "U": np.zeros((G, q))}

    def nll(theta):
        S = _sigma(theta, q)
        try:
            P = np.linalg.inv(S)
        except np.linalg.LinAlgError:
            return 1e100
        ll, b, U, _ = _pirls(y, X, Z, off, g, G, P, state["beta"].copy(), state["U"].copy(), lgy)
        if not np.isfinite(ll):
            return 1e100
        state["beta"], state["U"] = b, U
        return -ll

    th0 = np.array(start, float) if start is not None else (np.array([np.log(0.3)]) if q == 1 else np.array([np.log(0.3), np.log(0.1), 0.0]))
    best = None
    for th in [th0] + ([th0 + np.array([0.0, np.log(0.2), 0.0])] if q == 2 else []):
        r = minimize(nll, th, method="Nelder-Mead", options={"xatol": 1e-4, "fatol": 1e-6, "maxiter": 2000})
        if best is None or r.fun < best.fun:
            best = r
    th = best.x
    if q == 2:
        th = np.array([th[0], max(th[1], np.log(1e-4)), th[2]])
    S = _sigma(th, q)
    ll, b, U, Huu = _pirls(y, X, Z, off, g, G, np.linalg.inv(S), state["beta"], state["U"], lgy)
    Hi = np.linalg.inv(Huu)
    corr = float(S[0, 1] / np.sqrt(S[0, 0] * S[1, 1])) if q == 2 else None
    return {"llf": ll, "beta": b, "Sigma": S, "correlation": corr, "U": U, "U_sd": np.sqrt(np.stack([Hi[:, a, a] for a in range(q)], 1)),
            "levels": levels, "theta": th, "converged": bool(best.success)}
