"""Dynamic opponent-adjusted style ratings (style-ratings-v1, steps 2-4).

    python src/style_ratings.py select    choose hyperparameters on 2024-25 + 2025-26 (one-step-ahead log-likelihood),
                                          freeze them (settings.json + hash), development validation
    python src/style_ratings.py final     score 2026-27 rounds 1-10 ONCE (guarded), then every output

MODEL (per metric, all teams at once). Observation for team i against j in match m (metric standardised with the
development mean and SD):
    y = mu + h*home + a_i(t) + b_j(t) + g' z + e,   e ~ N(0, r)
z = (share of minutes leading, share trailing, share with a man more, share with a man fewer), from team i's side.
a_i = team i's own style, b_j = the effect opponent j induces. Zero-sum metrics (possession share, field tilt): one
observation per match, the home team's value minus 0.5 = h + a_home - a_away + g' z_home + e (no mu, no b).
State = (mu, h, g, a_1..a_N, b_1..b_N); mu, h, g are static (no process noise, diffuse prior). Before every match
of a team its a gets process noise q_a and its b gets q_b (random walks between matches). At each new season every
team's a and b shrink toward 0 by a factor (1 - s) and get variance back so the marginal prior stays v0; a promoted
team (not in the previous season) restarts at a ~ N(m_p, v_p), b ~ N(0, v0_b). The first season starts at N(0, v0).
A Kalman filter runs forward in kickoff order; each match's prediction (the PRE-MATCH rating) is made before its own
update, and both teams' observations of a match are predicted jointly before either is used. An RTS smoother gives
full-season ratings (reporting only, never model input). Counts (offside_trap_usage) use the square-root transform.
"""
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import context_layer as cl  # noqa: E402
import style_axes as sx  # noqa: E402

OUT = cl.OUT
RDIR = OUT / "style_ratings_v1"
MARKER = RDIR / "test_scored.json"
VERSION = "style-ratings-v1"
DEV = cl.DEV
TEST_SEASON = "2026-27"
N_STATIC = 6                                    # mu, h, g_lead, g_trail, g_up, g_down
DESCRIPTOR_METRICS = {                         # metric -> (source column, transform)
    "possession_share": ("possession_share", "raw"), "passes_per_possession": ("passes_per_possession", "raw"),
    "directness": ("directness", "raw"), "progression_speed_ms": ("progression_speed_ms", "raw"),
    "long_ball_share": ("long_ball_share", "raw"), "field_tilt": ("field_tilt", "raw"),
    "log_ppda": ("ppda", "log"), "press_height_m": ("press_height_m", "raw"),
    "block_height_mix_m": ("block_height_mix_m", "raw"), "offside_trap_usage": ("offside_trap_usage", "sqrt"),
    "recv_mean_x_m": ("recv_mean_x_m", "raw"), "recv_share_behind_block": ("recv_share_behind_block", "raw"),
    "crosses_per_entry": ("crosses_per_entry", "raw"),
}
ZERO_SUM = {"possession_share", "field_tilt"}
PARAMS = ["log_q_a", "log_q_b", "log_r", "logit_s", "log_v0_a", "log_v0_b", "m_p", "log_v_p"]
X0 = np.array([np.log(0.01), np.log(0.002), np.log(0.7), -2.0, np.log(0.3), np.log(0.05), -0.3, np.log(0.3)])
DIFFUSE = 25.0


# ------------------------------------------------------------------------------------------------- data
def red_card_shares() -> pd.DataFrame:
    pm = pd.read_parquet(cl.CLEAN / "player_tables" / "player_match.parquet",
                         columns=["match_id", "team_id", "red_lost_minutes", "match_length"])
    g = pm.groupby(["match_id", "team_id"]).agg(lost=("red_lost_minutes", "sum"), length=("match_length", "max"))
    g["down_share"] = (g.lost / g.length).clip(0, 1)
    return g[["down_share"]].reset_index()


def load_frame() -> pd.DataFrame:
    """One row per team-match with every metric's value (transformed), covariates and order."""
    t = sx.load_team_match()
    ax = pd.read_parquet(OUT / "style_axes.parquet")
    axes = [c for c in ax.columns if c.startswith("axis")]
    t = t.merge(ax[["match_id", "team_id"] + axes], on=["match_id", "team_id"], how="left", validate="one_to_one")
    m = pd.read_parquet(cl.CLEAN / "matches_all.parquet", columns=["match_id", "start_date", "start_time"])
    t = t.merge(m, on="match_id", how="left")
    t["kickoff"] = pd.to_datetime(t.start_time.fillna(t.start_date))
    rc = red_card_shares()
    t = t.merge(rc, on=["match_id", "team_id"], how="left")
    opp = rc.rename(columns={"team_id": "opponent_id", "down_share": "up_share"})
    t = t.merge(opp, on=["match_id", "opponent_id"], how="left")
    t[["down_share", "up_share"]] = t[["down_share", "up_share"]].fillna(0.0)
    t["lead_share"] = t.minutes_leading / t.minutes
    t["trail_share"] = t.minutes_trailing / t.minutes
    for name, (col, tr) in DESCRIPTOR_METRICS.items():
        v = t[col].astype(float)
        t[f"y_{name}"] = np.log(v.clip(lower=0.5)) if tr == "log" else (np.sqrt(v.clip(lower=0)) if tr == "sqrt" else v)
    for a in axes:
        t[f"y_{a}"] = t[a]
    return t.sort_values(["kickoff", "match_id", "home"], ascending=[True, True, False]).reset_index(drop=True)


def metric_names(t: pd.DataFrame) -> list:
    return [c[2:] for c in t.columns if c.startswith("y_axis")] + list(DESCRIPTOR_METRICS)


def test_match_ids() -> set:
    import xg_v12
    blocked, _ = xg_v12.blocked_test_matches()
    return set(int(x) for x in blocked)


# --------------------------------------------------------------------------------------- the state space
class Setup:
    """Pre-computed per-match arrays for one metric (standardised)."""

    def __init__(self, t: pd.DataFrame, metric: str, scale: tuple | None = None):
        self.metric, self.zero_sum = metric, metric in ZERO_SUM
        teams = sorted(set(t.team_id))
        self.teams = teams
        self.N = len(teams)
        self.tix = {tm: i for i, tm in enumerate(teams)}
        y = t[f"y_{metric}"].astype(float).values
        dev = t.season.isin(DEV).values
        if scale is None:
            if self.zero_sum:
                scale = (0.5, float(np.nanstd(y[dev])))
            else:
                scale = (float(np.nanmean(y[dev])), float(np.nanstd(y[dev])))
        self.center, self.sd = scale
        self.y = (y - self.center) / self.sd
        self.t = t
        g = t.groupby("match_id", sort=False)
        self.match_ids = list(g.groups.keys())                    # kickoff order (t is sorted)
        self.rows = [np.asarray(ix) for ix in g.indices.values()]
        self.season = t.season.values
        self.team = t.team_id.map(self.tix).values
        self.opp = t.opponent_id.map(self.tix).values
        self.home = t.home.astype(float).values
        self.z = t[["lead_share", "trail_share", "up_share", "down_share"]].astype(float).values
        seasons = sorted(set(self.season))
        present = {s: set(t[t.season == s].team_id.map(self.tix)) for s in seasons}
        self.promoted = {s: (present[s] - present[seasons[k - 1]]) if k else set() for k, s in enumerate(seasons)}
        self.present = present
        self.dim = N_STATIC + 2 * self.N

    def ia(self, k):
        return N_STATIC + k

    def ib(self, k):
        return N_STATIC + self.N + k


def unpack(theta, opponent=True, game_state=True):
    p = dict(zip(PARAMS, theta))
    q_a, q_b, r = math.exp(p["log_q_a"]), math.exp(p["log_q_b"]), math.exp(p["log_r"])
    s = 1 / (1 + math.exp(-p["logit_s"]))
    v0_a, v0_b, v_p = math.exp(p["log_v0_a"]), math.exp(p["log_v0_b"]), math.exp(p["log_v_p"])
    if not opponent:
        q_b, v0_b = 0.0, 0.0
    return {"q_a": q_a, "q_b": q_b, "r": r, "s": s, "v0_a": v0_a, "v0_b": v0_b, "m_p": p["m_p"], "v_p": v_p,
            "opponent": opponent, "game_state": game_state}


def run(S: Setup, hp: dict, match_filter=None, store=False, smooth=False):
    """Kalman filter in kickoff order. match_filter: set of match ids to process (others skipped entirely).
    Returns log-likelihood over processed observations and, if store, per-row predictions and pre-match ratings."""
    N, D = S.N, S.dim
    x = np.zeros(D)
    P = np.zeros((D, D))
    st = np.arange(N_STATIC)
    P[st, st] = DIFFUSE
    if S.zero_sum:
        P[0, 0] = 0.0                                             # no mu for zero-sum metrics
    if not hp["game_state"]:
        P[2:6, 2:6] = 0.0
    A = N_STATIC + np.arange(N)
    B = N_STATIC + N + np.arange(N)
    P[A, A] = hp["v0_a"]
    use_b = hp["opponent"] and not S.zero_sum
    P[B, B] = hp["v0_b"] if use_b else 0.0
    ll, n_obs = 0.0, 0
    nrow = len(S.y)
    out = {}
    if store:
        out = {k: np.full(nrow, np.nan) for k in ("pred_mean", "pred_var", "a_mean", "a_var", "b_mean", "b_var",
                                                  "opp_b_mean", "opp_b_var")}
    hist = [] if smooth else None
    cur_season = None
    for mid, rows in zip(S.match_ids, S.rows):
        if match_filter is not None and mid not in match_filter:
            continue
        season = S.season[rows[0]]
        F = np.ones(D)
        c = np.zeros(D)
        Q = np.zeros(D)
        if season != cur_season:
            if cur_season is not None:                             # season boundary: shrink, then promoted resets
                f = 1 - hp["s"]
                F[A] = f
                Q[A] = (1 - f * f) * hp["v0_a"]
                if use_b:
                    F[B] = f
                    Q[B] = (1 - f * f) * hp["v0_b"]
                for k in S.promoted.get(season, set()):
                    F[N_STATIC + k], c[N_STATIC + k], Q[N_STATIC + k] = 0.0, hp["m_p"], hp["v_p"]
                    if use_b:
                        F[N_STATIC + N + k], Q[N_STATIC + N + k] = 0.0, hp["v0_b"]
            cur_season = season
        for r_ in rows:                                            # random-walk step for both teams
            Q[N_STATIC + S.team[r_]] += hp["q_a"]
            if use_b:
                Q[N_STATIC + N + S.team[r_]] += hp["q_b"]
        x = F * x + c
        P = P * F[:, None] * F[None, :]
        P[np.diag_indices(D)] += Q
        if smooth:
            hist.append({"F": F.copy(), "c": c.copy(), "x_pred": x.copy(), "P_pred": P.copy()})
        all_rows = rows
        if S.zero_sum:
            rows = rows[S.home[rows] == 1.0]                       # one observation per match: the home side
        H = np.zeros((len(rows), D))
        for k, r_ in enumerate(rows):
            if not S.zero_sum:
                H[k, 0] = 1.0
            H[k, 1] = S.home[r_] if not S.zero_sum else 1.0
            H[k, 2:6] = S.z[r_]
            H[k, N_STATIC + S.team[r_]] += 1.0
            if S.zero_sum:
                H[k, N_STATIC + S.opp[r_]] -= 1.0
            elif use_b:
                H[k, N_STATIC + N + S.opp[r_]] += 1.0
        yv = S.y[rows]
        pm = H @ x
        PH = P @ H.T
        Sm = H @ PH + hp["r"] * np.eye(len(rows))
        if store:
            for k, r_ in enumerate(rows):
                out["pred_mean"][r_], out["pred_var"][r_] = pm[k], Sm[k, k]
            for r_ in all_rows:                                    # pre-match ratings of both teams
                ia, ib, ob = N_STATIC + S.team[r_], N_STATIC + N + S.team[r_], N_STATIC + N + S.opp[r_]
                out["a_mean"][r_], out["a_var"][r_] = x[ia], P[ia, ia]
                out["b_mean"][r_], out["b_var"][r_] = x[ib], P[ib, ib]
                out["opp_b_mean"][r_], out["opp_b_var"][r_] = x[ob], P[ob, ob]
        ok = ~np.isnan(yv)
        if ok.any():
            H, yv, pm, PH = H[ok], yv[ok], pm[ok], PH[:, ok]
            Sm = Sm[np.ix_(ok, ok)]
            L = np.linalg.cholesky(Sm)
            resid = yv - pm
            sol = np.linalg.solve(L, resid)
            ll += -0.5 * (sol @ sol) - np.log(np.diag(L)).sum() - 0.5 * len(yv) * math.log(2 * math.pi)
            n_obs += len(yv)
            K = np.linalg.solve(Sm, PH.T).T
            x = x + K @ resid
            P = P - K @ PH.T
            P = 0.5 * (P + P.T)
        if smooth:
            hist[-1].update({"x_filt": x.copy(), "P_filt": P.copy(), "match_id": mid})
    res = {"ll": ll, "n_obs": n_obs, "x": x, "P": P}
    if store:
        res.update(out)
    if smooth:
        res["hist"] = hist
    return res


def rts(S: Setup, hist: list) -> tuple[np.ndarray, np.ndarray]:
    """Rauch-Tung-Striebel smoother over the stored steps; returns smoothed state means and variances per step."""
    n = len(hist)
    xs, Ps = [None] * n, [None] * n
    xs[-1], Ps[-1] = hist[-1]["x_filt"], hist[-1]["P_filt"]
    for k in range(n - 2, -1, -1):
        F = hist[k + 1]["F"]
        Pp = hist[k + 1]["P_pred"]
        Pf = hist[k]["P_filt"]
        PfF = Pf * F[None, :]
        C = np.linalg.lstsq(Pp + 1e-10 * np.eye(len(F)), PfF.T, rcond=None)[0].T
        xs[k] = hist[k]["x_filt"] + C @ (xs[k + 1] - hist[k + 1]["x_pred"])
        Ps[k] = Pf + C @ (Ps[k + 1] - Pp) @ C.T
    return np.array(xs), np.array([np.diag(p) for p in Ps])


# ------------------------------------------------------------------------------------ hyperparameters
def dev_matches(S: Setup) -> set:
    return set(S.t[S.t.season.isin(DEV)].match_id)


def fit(S: Setup, opponent=True, game_state=True, x0=None, maxiter=400) -> dict:
    from scipy.optimize import minimize
    dev = dev_matches(S)
    free = [i for i, p in enumerate(PARAMS) if opponent or p not in ("log_q_b", "log_v0_b")]
    base = (X0 if x0 is None else np.asarray(x0)).copy()
    if S.zero_sum:
        free = [i for i in free if PARAMS[i] not in ("log_q_b", "log_v0_b")]

    def nll(v):
        th = base.copy()
        th[free] = v
        if np.any(np.abs(th) > 12):
            return 1e12
        return -run(S, unpack(th, opponent and not S.zero_sum, game_state), match_filter=dev)["ll"]

    t0 = time.time()
    r = minimize(nll, base[free], method="Nelder-Mead", options={"maxiter": maxiter, "xatol": 1e-3, "fatol": 0.05})
    th = base.copy()
    th[free] = r.x
    return {"theta": th.tolist(), "dev_ll": -r.fun, "iterations": int(r.nit), "seconds": round(time.time() - t0, 1),
            "opponent": opponent and not S.zero_sum, "game_state": game_state}


# ----------------------------------------------------------------------------------------------- guard
class RescoreGuard(RuntimeError):
    pass


def score_test_once(metrics: dict, settings_hash: str, n_matches: int, marker: Path | None = None) -> dict:
    marker = MARKER if marker is None else marker
    if marker.exists():
        raise RescoreGuard(f"{VERSION} was already scored on 2026-27 rounds 1-10 "
                           f"({json.loads(marker.read_text())['scored_at']}); it can never be re-scored")
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(json.dumps({"version": VERSION, "settings_sha256": settings_hash, "n_matches": n_matches,
                                  "scored_at": time.strftime("%Y-%m-%d %H:%M:%S"), "results": metrics},
                                 indent=1, default=float), encoding="utf-8")
    return metrics


# -------------------------------------------------------------------------------------------- baselines
Z80, Z90 = 1.2815515655446004, 1.6448536269514722


def eval_rows(S: Setup, match_set: set) -> np.ndarray:
    keep = S.t.match_id.isin(match_set).values & ~np.isnan(S.y)
    if S.zero_sum:
        keep &= S.home == 1.0
    return np.flatnonzero(keep)


def baselines(S: Setup, upto: set | None = None) -> dict:
    """Season-to-date team mean, last-5 team mean and league mean, each from earlier matches only, with a
    predictive variance from the baseline's own earlier errors. Standardised units; predictions for every row."""
    n = len(S.y)
    out = {k: {"mean": np.full(n, np.nan), "var": np.full(n, np.nan)} for k in ("season_mean", "last5_mean", "league_mean")}
    hist_team: dict = {}
    hist_league: list = []
    errs = {k: [] for k in out}
    for mid, rows in zip(S.match_ids, S.rows):
        if upto is not None and mid not in upto:
            continue
        season = S.season[rows[0]]
        lg_season = [v for s_, v in hist_league if s_ == season]
        lg_all = [v for _, v in hist_league]
        for r_ in rows:
            th = hist_team.get(S.team[r_], [])
            same = [v for s_, v in th if s_ == season]
            fallback = np.mean(lg_season) if lg_season else (np.mean(lg_all) if lg_all else 0.0)
            preds = {"season_mean": np.mean(same) if same else fallback,
                     "last5_mean": np.mean([v for _, v in th[-5:]]) if th else fallback,
                     "league_mean": np.mean(lg_all) if lg_all else 0.0}
            for k, v in preds.items():
                e = errs[k]
                var = np.var(e) if len(e) >= 30 else (np.var(lg_all) if len(lg_all) >= 30 else 1.0)
                out[k]["mean"][r_], out[k]["var"][r_] = v, max(var, 1e-6)
        for r_ in rows:                                    # then learn from this match
            yv = S.y[r_]
            if np.isnan(yv):
                continue
            for k in out:
                if not S.zero_sum or S.home[r_] == 1.0:
                    errs[k].append(yv - out[k]["mean"][r_])
            hist_team.setdefault(S.team[r_], []).append((S.season[r_], yv))
            hist_league.append((S.season[r_], yv))
    return out


def scores(y, mean, var, sd) -> dict:
    e = y - mean
    return {"rmse": float(np.sqrt(np.mean(e ** 2)) * sd), "ll_per_obs": float(np.mean(-0.5 * (np.log(2 * np.pi * var) + e ** 2 / var))),
            "cover80": float(np.mean(np.abs(e) <= Z80 * np.sqrt(var))),
            "cover90": float(np.mean(np.abs(e) <= Z90 * np.sqrt(var))), "n": int(len(y))}


MODELS = ["filter", "no_opponent", "no_game_state", "season_mean", "last5_mean", "league_mean"]


def evaluate(S: Setup, theta: dict, match_set: set, upto: set | None) -> pd.DataFrame:
    """Predictions for rows in match_set by every model; the filters and baselines see only matches in `upto`
    (processed in kickoff order, so every prediction uses earlier matches only)."""
    preds = {}
    for name, (th, opp, gs) in {"filter": (theta["full"], True, True), "no_opponent": (theta["no_opponent"], False, True),
                                "no_game_state": (theta["no_game_state"], True, False)}.items():
        r = run(S, unpack(th, opp and not S.zero_sum, gs), match_filter=upto, store=True)
        preds[name] = (r["pred_mean"], r["pred_var"])
    b = baselines(S, upto)
    for k, v in b.items():
        preds[k] = (v["mean"], v["var"])
    rows = eval_rows(S, match_set)
    out = []
    for name in MODELS:
        m, v = preds[name]
        out.append({"metric": S.metric, "model": name, **scores(S.y[rows], m[rows], v[rows], S.sd)})
    return pd.DataFrame(out)


# ------------------------------------------------------------------------------------------- selection
def _fit_metric(args):
    metric, t = args
    S = Setup(t, metric)
    full = fit(S)
    no_opp = full if S.zero_sum else fit(S, opponent=False, x0=full["theta"], maxiter=250)
    no_gs = fit(S, game_state=False, x0=full["theta"], maxiter=250)
    return metric, {"scale": [S.center, S.sd], "zero_sum": S.zero_sum, "full": full, "no_opponent": no_opp,
                    "no_game_state": no_gs}


def stage_select(workers: int = 6) -> dict:
    from concurrent.futures import ProcessPoolExecutor
    t = load_frame()
    dev_t = t[t.season.isin(DEV)].reset_index(drop=True)          # hyperparameters never see 2026-27
    metrics = metric_names(t)
    RDIR.mkdir(parents=True, exist_ok=True)
    res = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for metric, r in pool.map(_fit_metric, [(m, dev_t) for m in metrics]):
            res[metric] = r
            print(f"  {metric}: dev ll {r['full']['dev_ll']:.1f} ({r['full']['seconds']}s)", flush=True)
    settings = {"version": VERSION, "data_version": cl.data_version(), "fit_seasons": DEV, "params": PARAMS,
                "zero_sum": sorted(ZERO_SUM), "count_transform": {"offside_trap_usage": "sqrt"},
                "metrics": {m: {"scale": r["scale"], "zero_sum": r["zero_sum"],
                                "theta": {k: r[k]["theta"] for k in ("full", "no_opponent", "no_game_state")},
                                "dev_ll": {k: r[k]["dev_ll"] for k in ("full", "no_opponent", "no_game_state")}}
                            for m, r in res.items()}}
    s_path = RDIR / "settings.json"
    s_path.write_text(json.dumps(settings, indent=1), encoding="utf-8")
    h = hashlib.sha256(s_path.read_bytes()).hexdigest()
    (RDIR / "settings.sha256").write_text(h, encoding="utf-8")
    # development validation: frozen settings, one-step-ahead on the development seasons only
    rows = []
    for m in metrics:
        S = Setup(dev_t, m, scale=tuple(settings["metrics"][m]["scale"]))
        dev = set(dev_t.match_id)
        rows.append(evaluate(S, settings["metrics"][m]["theta"], dev, dev))
    val = pd.concat(rows, ignore_index=True)
    val.insert(0, "version", VERSION)
    val.to_csv(RDIR / "validation_dev.csv", index=False)
    return {"settings": settings, "hash": h, "validation": val}


def settings_and_hash() -> tuple[dict, str]:
    s_path = RDIR / "settings.json"
    h = hashlib.sha256(s_path.read_bytes()).hexdigest()
    recorded = (RDIR / "settings.sha256").read_text().strip()
    if h != recorded:
        raise RuntimeError("settings.json changed after it was frozen")
    return json.loads(s_path.read_text(encoding="utf-8")), h


def stage_test() -> dict:
    """Score 2026-27 rounds 1-10 once: the frozen filters run on every match in kickoff order; the test matches
    are predicted from earlier matches only. Metrics are stored with the guard marker before anything else."""
    settings, h = settings_and_hash()
    t = load_frame()
    test = test_match_ids()
    assert test == set(t[t.season == TEST_SEASON].match_id), "test set = 2026-27 rounds 1-10"
    if MARKER.exists():
        raise RescoreGuard(f"already scored at {json.loads(MARKER.read_text())['scored_at']}")
    rows = []
    for m in metric_names(t):
        S = Setup(t, m, scale=tuple(settings["metrics"][m]["scale"]))
        rows.append(evaluate(S, settings["metrics"][m]["theta"], test, None))
    val = pd.concat(rows, ignore_index=True)
    score_test_once(val.to_dict(orient="records"), h, len(test))
    val.insert(0, "version", VERSION)
    val.to_csv(RDIR / "validation_test.csv", index=False)
    return {"validation": val, "hash": h}


def main() -> int:
    stage = sys.argv[1] if len(sys.argv) > 1 else ""
    pd.set_option("display.width", 250)
    if stage == "select":
        r = stage_select()
        print("settings sha256", r["hash"])
        print(r["validation"].pivot(index="metric", columns="model", values="rmse").round(3).to_string())
    elif stage == "final":
        import style_outputs
        r = stage_test()
        print("test scored; settings sha256", r["hash"])
        style_outputs.build_all()
    else:
        print(__doc__)
    return 0


if __name__ == "__main__":
    sys.exit(main())
