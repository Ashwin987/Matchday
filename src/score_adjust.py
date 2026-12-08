"""v4 Part E: score-adjusted team ratings and the pre-registered CV test (config/game_state_prereg_v1.json).

    python src/score_adjust.py cv          the registered test: match-grouped 5-fold CV on 2024-25 + 2025-26 (scored once)
    python src/score_adjust.py ratings     E1 team-season raw vs adjusted (+ match-bootstrap ranges, E3) and the adjusted Kalman series

Adjustment (registered): 18 cells = display state x minute bucket. For a set S of a team's matches, components are pooled per
cell; v_c is the metric from the cell's pooled components. adjusted = sum_c W_c * v_hat_c with W_c the league share of team-minutes
in c (training matches only). v_hat_c = v_c if the team has >= 45 minutes in c; else its state value + the league offset of the cell
(league v_c - league v_state) if it has >= 45 minutes in the state; else its overall value + (league v_c - league overall).
raw = the metric from all pooled components of S. Style axes: descriptors are adjusted in natural units, then transformed and scored
with the frozen style-ratings-v1 transforms and factor weights (the factor model is refitted in memory with the same seed and data
and checked to reproduce data/context/style_axes.parquet before use; nothing in data/context is written).

The held-out test (2026-27 rounds 11+) is registered but NOT run: no 2026-27 match enters any step of `cv`.
Outputs: data/teams_v4/score_adjust_*.
"""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import game_state as gs  # noqa: E402
import game_state_teams as gt  # noqa: E402
import style_axes as sx  # noqa: E402

ROOT = gs.ROOT
OUT = gt.OUT
PREREG = ROOT / "config" / "game_state_prereg_v1.json"
DEV = ["2024-25", "2025-26"]
MIN_CELL = 45.0
MIN_EARLIER = 5
AXES = ["axis1", "axis2", "axis3", "axis4", "axis5"]
CELLS = [(s, b) for s in gt.STATES3 for b in range(6)]          # 18 cells
SIDX = {s: i for i, s in enumerate(gt.STATES3)}
MIX = json.loads((gs.cl.OUT / "mix_weights_v1_1.json").read_text(encoding="utf-8"))["weights"]
V11_TYPES = ["tackles", "interceptions", "clearances", "blocks"]

# axis descriptor -> (kind, num, den)
DESC = {
    "press_height_m": ("ratio", "press_actions_x_sum", "press_actions"),
    "press_share_att_third": ("ratio", "press_actions_att_third", "press_actions"),
    "block_height_m": ("ratio", "def_actions_x_sum", "def_actions"),
    "block_share_own_third": ("ratio", "def_actions_def_third", "def_actions"),
    "possession_share": ("share", "passes", "opp_passes"),
    "passes_per_possession": ("ratio", "poss_passes", "possessions"),
    "seconds_per_possession": ("ratio", "poss_seconds", "possessions"),
    "directness": ("ratio", "dir_forward_m", "dir_total_m"),
    "progression_speed_ms": ("ratio", "prog_m", "prog_s"),
    "long_ball_share": ("ratio", "long_balls", "passes"),
    "field_tilt": ("share", "touches_final_third", "opp_touches_final_third"),
    "attacks_left_share": ("ratio", "entries_left", "entries"),
    "attacks_right_share": ("ratio", "entries_right", "entries"),
    "crosses_per_entry": ("ratio", "open_play_crosses", "entries"),
    "back_three_share": ("match", None, None),                     # formation minutes are not split by cell (see limits)
    "clearance_height_m": ("ratio", "sum_x_clearances", "n_clearances"),
    "block_height_mix_m": ("mix", None, None),
    "recv_mean_x_m": ("ratio", "sum_x_recv", "n_recv"),
    "recv_share_def_third": ("ratio", "n_recv_def_third", "n_recv"),
    "recv_share_behind_block": ("ratio", "n_recv_behind_block", "n_recv"),
    "offside_trap_usage": ("permatch", "n_offsides_against", None),
    "counter_share": ("ratio", "ph_counter", "possessions"),
    "settled_share": ("ratio", "ph_settled", "possessions"),
    "transition_share": ("ratio", "ph_transition", "possessions"),
}
OUTCOMES = {"shots_p90": ("per90", "np_shots"), "npxg_for_p90": ("per90", "npxg"), "npxg_against_p90": ("per90", "npxg_against")}
COMPS = sorted({c for k, n, d in DESC.values() for c in (n, d) if c}
               | {f"n_{t}" for t in V11_TYPES} | {f"sum_x_{t}" for t in V11_TYPES} | {"np_shots", "npxg", "npxg_against", "minutes"})
CI = {c: i for i, c in enumerate(COMPS)}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def prereg() -> dict:
    d = json.loads(PREREG.read_text(encoding="utf-8"))
    if hashlib.sha256(gs.canon(d["registration"])).hexdigest() != d["settings_sha256"]:
        raise SystemExit("pre-registration does not match its registered hash")
    return d


# --------------------------------------------------------------------------------------------- data
def team_match_cells() -> tuple[pd.DataFrame, np.ndarray, dict]:
    """Rows = team-matches in kickoff order; array (rows, 18, comps) of pooled components per cell."""
    t = pd.read_parquet(gs.OUT / "team_match_cells.parquet")
    t["cix"] = t.state3.map(SIDX) * 6 + t.bucket
    m = pd.read_parquet(gs.cl.CLEAN / "matches_all.parquet", columns=["match_id", "start_date", "start_time"])
    m["kickoff"] = pd.to_datetime(m.start_time.fillna(m.start_date))
    rows = t.groupby(["season", "match_id", "team_id", "opponent_id", "home"], as_index=False).minutes.sum()
    rows = rows.merge(m[["match_id", "kickoff"]], on="match_id").sort_values(["kickoff", "match_id", "home"], ascending=[True, True, False]).reset_index(drop=True)
    rix = {(a, b): i for i, (a, b) in enumerate(zip(rows.match_id, rows.team_id))}
    A = np.zeros((len(rows), len(CELLS), len(COMPS)))
    g = t.groupby(["match_id", "team_id", "cix"])[COMPS].sum().reset_index()
    ri = np.array([rix[(a, b)] for a, b in zip(g.match_id, g.team_id)])
    A[ri, g.cix.values, :] = g[COMPS].values
    # back three share: team-match value (minutes-weighted when pooled)
    tm = pd.read_parquet(gs.cl.OUT / "team_match_style_v1_2.parquet", columns=["match_id", "team_id", "back_three_share"])
    rows = rows.merge(tm, on=["match_id", "team_id"], how="left")
    return rows, A, {"match_len": float(rows[rows.season.isin(DEV)].minutes.mean())}


def metric_from(C: np.ndarray, name: str, extra: dict, b3: np.ndarray | None = None) -> np.ndarray:
    """Metric value(s) from pooled components C[..., comps]."""
    if name in OUTCOMES:
        _, n = OUTCOMES[name]
        mins = C[..., CI["minutes"]]
        return np.where(mins > 0, 90 * C[..., CI[n]] / np.where(mins > 0, mins, 1), np.nan)
    kind, n, d = DESC[name]
    if kind == "mix":
        num = 0.0
        den = 0.0
        for t in V11_TYPES:
            k = C[..., CI[f"n_{t}"]]
            h = C[..., CI[f"sum_x_{t}"]] / np.where(k > 0, k, 1)
            num = num + np.where(k > 0, MIX[t] * h, 0.0)
            den = den + np.where(k > 0, MIX[t], 0.0)
        return np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)
    if kind == "permatch":
        mins = C[..., CI["minutes"]]
        return np.where(mins > 0, C[..., CI[n]] / np.where(mins > 0, mins, 1) * extra["match_len"], np.nan)
    if kind == "match":
        return b3
    num = C[..., CI[n]]
    den = C[..., CI[d]] + (num if kind == "share" else 0.0)
    return np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)


def adjust(P: np.ndarray, name: str, Wc: np.ndarray, league: np.ndarray, extra: dict, b3=None) -> tuple[np.ndarray, np.ndarray]:
    """P: (n, 18, comps) pooled per row. league: (18, comps) pooled league components. Returns raw, adjusted."""
    tot = P.sum(axis=1)
    raw = metric_from(tot, name, extra, b3)
    if name == "back_three_share":
        return raw, raw
    vc = metric_from(P, name, extra)                                   # (n, 18)
    mc = P[..., CI["minutes"]]
    S = P.reshape(P.shape[0], 3, 6, -1).sum(axis=2)                    # (n, 3, comps)
    vs = metric_from(S, name, extra)                                   # (n, 3)
    ms = S[..., CI["minutes"]]
    lc = metric_from(league, name, extra)                              # (18,)
    ls = metric_from(league.reshape(3, 6, -1).sum(axis=1), name, extra)  # (3,)
    lo = metric_from(league.sum(axis=0), name, extra)                  # scalar
    sidx = np.repeat(np.arange(3), 6)
    off_state = lc - ls[sidx]
    off_all = lc - lo
    st = vs[:, sidx] + off_state[None, :]
    al = raw[:, None] + off_all[None, :]
    use_c = (mc >= MIN_CELL) & np.isfinite(vc)
    use_s = (ms[:, sidx] >= MIN_CELL) & np.isfinite(st)
    vh = np.where(use_c, vc, np.where(use_s, st, al))
    adj = (vh * Wc[None, :]).sum(axis=1)
    return raw, adj


def npxg_share(P, Wc, league, extra):
    rf, af = adjust(P, "npxg_for_p90", Wc, league, extra)
    ra, aa = adjust(P, "npxg_against_p90", Wc, league, extra)
    sh = lambda f, a: np.where((f + a) > 0, f / np.where((f + a) > 0, f + a, 1), np.nan)  # noqa: E731
    return sh(rf, ra), sh(af, aa)


class AxisScorer:
    """Frozen style-ratings-v1 transforms and factor scores (FA refitted in memory, verified)."""

    def __init__(self):
        meta = json.loads((gs.cl.OUT / "style_axes_meta.json").read_text(encoding="utf-8"))
        self.used = meta["descriptors_used"]
        self.mean = pd.Series(meta["transform_mean"])[self.used]
        self.sd = pd.Series(meta["transform_sd"])[self.used]
        t = sx.load_team_match()
        from sklearn.decomposition import FactorAnalysis
        X = sx.transform(t, self.used)
        dev = t.season.isin(sx.DEV).values
        Z = ((X - self.mean) / self.sd).fillna(0.0)
        k = meta["k"]
        fa = FactorAnalysis(n_components=k, rotation="varimax", random_state=sx.SEED).fit(Z[dev].values)
        L = fa.components_.T
        sign = np.sign(L[np.abs(L).argmax(axis=0), range(k)])
        L = L * sign
        order = np.argsort(-(L ** 2).sum(axis=0))
        self.fa, self.order, self.sign = fa, order, sign[order]
        sc = self.score_Z(Z.values)
        ref = pd.read_parquet(gs.cl.OUT / "style_axes.parquet")
        chk = t[["match_id", "team_id"]].assign(**{a: sc[:, i] for i, a in enumerate(AXES)}).merge(ref, on=["match_id", "team_id"], suffixes=("", "_ref"))
        self.max_diff = float(max((chk[a] - chk[f"{a}_ref"]).abs().max() for a in AXES))
        if self.max_diff > 1e-4:                      # transform means and SDs are stored to 6 decimals
            raise SystemExit(f"factor refit does not reproduce style_axes.parquet (max diff {self.max_diff})")

    def score_Z(self, Z: np.ndarray) -> np.ndarray:
        return self.fa.transform(Z)[:, self.order] * self.sign

    def score(self, D: pd.DataFrame) -> np.ndarray:
        X = sx.transform(D, self.used)
        Z = ((X - self.mean) / self.sd).fillna(0.0)
        return self.score_Z(Z.values)


def axis_values(P, Wc, league, extra, scorer: AxisScorer, b3) -> tuple[np.ndarray, np.ndarray]:
    raw, adj = {}, {}
    for dsc in scorer.used:
        raw[dsc], adj[dsc] = adjust(P, dsc, Wc, league, extra, b3)
    return scorer.score(pd.DataFrame(raw)), scorer.score(pd.DataFrame(adj))


# --------------------------------------------------------------------------------------------- CV (registered)
def stage_cv() -> dict:
    reg = prereg()
    R = reg["registration"]
    marker = OUT / "score_adjust_cv_scored.json"
    if marker.exists():
        raise SystemExit(f"the registered CV was already scored ({marker}); it is not re-run")
    rows, A, extra = team_match_cells()
    keep = rows.season.isin(DEV).values
    rows, A = rows[keep].reset_index(drop=True), A[keep]
    assert set(rows.season) == set(DEV)
    scorer = AxisScorer()
    ax = pd.read_parquet(gs.cl.OUT / "style_axes.parquet")[["match_id", "team_id"] + AXES]
    rows = rows.merge(ax, on=["match_id", "team_id"], how="left")
    tot = A.sum(axis=1)
    f_, a_ = tot[:, CI["npxg"]], tot[:, CI["npxg_against"]]
    rows["target_npxg_share"] = np.where((f_ + a_) > 0, f_ / np.where((f_ + a_) > 0, f_ + a_, 1), np.nan)
    seed = R["cv_design"]["seed"]
    mids = np.sort(rows.match_id.unique())
    perm = np.random.default_rng(seed).permutation(len(mids))
    fold_of = {m: int(i % 5) for m, i in zip(mids[perm], range(len(mids)))}
    rows["fold"] = rows.match_id.map(fold_of)
    rows["ts"] = rows.season + "|" + rows.team_id.astype(str)
    rows["pos"] = rows.groupby("ts").cumcount()
    out, per_target = [], {}
    targets = ["target_npxg_share"] + AXES
    for k in range(5):
        train = (rows.fold != k).values
        mins = A[train][..., CI["minutes"]].sum(axis=0)
        Wc = mins / mins.sum()
        league = A[train].sum(axis=0)
        # pooled earlier training-fold matches of the same team-season (exclusive cumulative sum)
        P = np.zeros_like(A)
        n_earlier = np.zeros(len(rows), int)
        for _, ix in rows.groupby("ts").indices.items():
            ix = np.sort(ix)
            contrib = A[ix] * train[ix][:, None, None]
            cs = np.cumsum(contrib, axis=0) - contrib
            P[ix] = cs
            n_earlier[ix] = np.cumsum(train[ix]) - train[ix]
        b3_num = np.zeros(len(rows))
        for _, ix in rows.groupby("ts").indices.items():
            ix = np.sort(ix)
            v = rows.back_three_share.values[ix] * rows.minutes.values[ix] * train[ix]
            m_ = rows.minutes.values[ix] * train[ix]
            cv_, cm_ = np.cumsum(v) - v, np.cumsum(m_) - m_
            b3_num[ix] = np.where(cm_ > 0, cv_ / np.where(cm_ > 0, cm_, 1), np.nan)
        rs, as_ = npxg_share(P, Wc, league, extra)
        ra, aa = axis_values(P, Wc, league, extra, scorer, b3_num)
        pred = {"target_npxg_share": (rs, as_)}
        for i, a in enumerate(AXES):
            pred[a] = (ra[:, i], aa[:, i])
        opp_ix = pd.Series(range(len(rows)), index=pd.MultiIndex.from_arrays([rows.match_id, rows.team_id]))
        oi = opp_ix.reindex(pd.MultiIndex.from_arrays([rows.match_id, rows.opponent_id])).values
        ok_rows = (n_earlier >= MIN_EARLIER) & (n_earlier[oi] >= MIN_EARLIER)
        for tg in targets:
            y = rows[tg].values.astype(float)
            res = {"fold": k, "target": tg}
            for lab, x in (("raw", pred[tg][0]), ("adjusted", pred[tg][1])):
                X = np.column_stack([np.ones(len(rows)), x, x[oi], rows.home.astype(float).values])
                fin = np.isfinite(X).all(axis=1) & np.isfinite(y) & ok_rows
                tr, te = fin & train, fin & ~train
                beta = np.linalg.lstsq(X[tr], y[tr], rcond=None)[0]
                e = y[te] - X[te] @ beta
                res[f"rmse_{lab}"] = float(np.sqrt(np.mean(e ** 2)))
                res[f"n_test_{lab}"] = int(te.sum())
                res[f"n_train_{lab}"] = int(tr.sum())
            res["adjusted_better"] = res["rmse_adjusted"] < res["rmse_raw"]
            out.append(res)
        log("fold", k, [(r["target"], round(r["rmse_raw"], 5), round(r["rmse_adjusted"], 5)) for r in out if r["fold"] == k][:2])
    df = pd.DataFrame(out)
    prim = df[df.target == "target_npxg_share"]
    verdict = "Passed" if bool(prim.adjusted_better.all()) else "Failed"
    df.to_csv(OUT / "score_adjust_cv_folds.csv", index=False)
    rec = {"registration_sha256": reg["settings_sha256"], "prereg_file_sha256": hashlib.sha256(PREREG.read_bytes()).hexdigest(),
           "scored_at": time.strftime("%Y-%m-%d %H:%M:%S"), "verdict": verdict,
           "rule": R["keep_rule"], "folds_adjusted_better_primary": int(prim.adjusted_better.sum()),
           "primary": prim[["fold", "rmse_raw", "rmse_adjusted", "n_test_raw", "adjusted_better"]].to_dict("records"),
           "secondary": df[df.target != "target_npxg_share"].groupby("target").apply(
               lambda d: {"folds_adjusted_better": int(d.adjusted_better.sum()), "mean_rmse_raw": float(d.rmse_raw.mean()),
                          "mean_rmse_adjusted": float(d.rmse_adjusted.mean())}, include_groups=False).to_dict(),
           "factor_refit_max_diff": scorer.max_diff, "matches": int(rows.match_id.nunique()), "seasons": DEV,
           "held_out_test": "registered, not run"}
    marker.write_text(json.dumps(rec, indent=1, default=float) + "\n", encoding="utf-8")
    log("verdict", verdict, rec["folds_adjusted_better_primary"], "/5")
    return rec


# --------------------------------------------------------------------------------------------- E1 / E3 ratings
def pooled_by(rows, A, groups) -> tuple[np.ndarray, np.ndarray, list]:
    keys = list(groups.keys())
    P = np.stack([A[groups[k]].sum(axis=0) for k in keys])
    b3 = np.array([np.average(rows.back_three_share.values[groups[k]], weights=rows.minutes.values[groups[k]]) for k in keys])
    return P, b3, keys


def stage_ratings(boot: int = 500) -> dict:
    prereg()
    rows, A, extra = team_match_cells()
    dev = rows.season.isin(DEV).values
    mins = A[dev][..., CI["minutes"]].sum(axis=0)
    Wc = mins / mins.sum()
    league = A[dev].sum(axis=0)
    scorer = AxisScorer()
    names = gt.team_names()
    groups = {k: np.array(v) for k, v in rows.groupby(["season", "team_id"]).indices.items()}
    P, b3, keys = pooled_by(rows, A, groups)
    ra, aa = axis_values(P, Wc, league, extra, scorer, b3)
    rs, as_ = npxg_share(P, Wc, league, extra)
    out = pd.DataFrame(keys, columns=["season", "team_id"])
    out.insert(2, "team", out.team_id.map(names))
    for i, a in enumerate(AXES):
        out[f"{a}_raw_pooled"], out[f"{a}_adj_pooled"] = ra[:, i], aa[:, i]
    out["npxg_share_raw"], out["npxg_share_adj"] = rs, as_
    for m in OUTCOMES:
        out[f"{m}_raw"], out[f"{m}_adj"] = adjust(P, m, Wc, league, extra)
    # display: the existing team-season axis positions (archetypes.parquet) shifted by the adjustment
    arc = pd.read_parquet(gs.cl.OUT / "archetypes.parquet")
    out = out.merge(arc[["season", "team"] + AXES + ["archetype", "prob"]], on=["season", "team"], how="left")
    for a in AXES:
        out[f"{a}_adj"] = out[a] + out[f"{a}_adj_pooled"] - out[f"{a}_raw_pooled"]
    # match bootstrap within team-season: ranges of (adjusted - raw)
    rng = np.random.default_rng(gt.SEED)
    D = {k: [] for k in ["axis1", "axis2", "npxg_share"] + list(OUTCOMES)}
    for b in range(boot):
        gb = {k: rng.choice(v, len(v), replace=True) for k, v in groups.items()}
        Pb, b3b, _ = pooled_by(rows, A, gb)
        r_, a_ = axis_values(Pb, Wc, league, extra, scorer, b3b)
        D["axis1"].append(a_[:, 0] - r_[:, 0])
        D["axis2"].append(a_[:, 1] - r_[:, 1])
        s1, s2 = npxg_share(Pb, Wc, league, extra)
        D["npxg_share"].append(s2 - s1)
        for m in OUTCOMES:
            x1, x2 = adjust(Pb, m, Wc, league, extra)
            D[m].append(x2 - x1)
        if b % 100 == 99:
            log("bootstrap", b + 1)
    for k, v in D.items():
        v = np.array(v)
        out[f"{k}_shift_lo90"], out[f"{k}_shift_hi90"] = np.nanpercentile(v, 5, axis=0), np.nanpercentile(v, 95, axis=0)
    out["axis1_shift"] = out.axis1_adj_pooled - out.axis1_raw_pooled
    out["axis2_shift"] = out.axis2_adj_pooled - out.axis2_raw_pooled
    out["npxg_share_shift"] = out.npxg_share_adj - out.npxg_share_raw
    for m in OUTCOMES:
        out[f"{m}_shift"] = out[f"{m}_adj"] - out[f"{m}_raw"]
    out.to_parquet(OUT / "score_adjust_team_season.parquet", index=False)
    kal = kalman_adjusted(rows, A, Wc, league, extra, scorer)
    kal.to_parquet(OUT / "score_adjust_kalman.parquet", index=False)
    info = {"team_seasons": int(len(out)), "bootstrap": boot, "factor_refit_max_diff": scorer.max_diff, "weights_from": "development matches (760)"}
    (OUT / "score_adjust_ratings_summary.json").write_text(json.dumps(info, indent=1) + "\n", encoding="utf-8")
    log(info)
    return info


def kalman_adjusted(rows, A, Wc, league, extra, scorer) -> pd.DataFrame:
    """Match-by-match adjusted axis scores (registered rule on one match: cells < 45 min fall back to the state or overall
    value plus league offsets) run through the style-ratings-v1 filter and smoother with the frozen hyperparameters."""
    import style_ratings as sr
    ra, aa = axis_values(A, Wc, league, extra, scorer, rows.back_three_share.values)
    adj = rows[["match_id", "team_id"]].copy()
    for i, a in enumerate(AXES):
        adj[f"adj_{a}"] = aa[:, i]
        adj[f"rawpool_{a}"] = ra[:, i]
    t = sr.load_frame()
    t = t.merge(adj, on=["match_id", "team_id"], how="left", validate="one_to_one")
    settings = json.loads((gs.cl.OUT / "style_ratings_v1" / "settings.json").read_text(encoding="utf-8"))
    out = []
    for a in AXES:
        # the adjusted observation = stored match score + (adjusted - raw) from the same pooled components
        t[f"y_{a}"] = t[a] + t[f"adj_{a}"] - t[f"rawpool_{a}"]
        cfg = settings["metrics"][a]
        S = sr.Setup(t, a, scale=tuple(cfg["scale"]))
        r = sr.run(S, sr.unpack(cfg["theta"]["full"], not S.zero_sum, True), store=True, smooth=True)
        xs, vs = sr.rts(S, r["hist"])
        step = {h["match_id"]: k for k, h in enumerate(r["hist"])}
        k = np.array([step[mid] for mid in t.match_id])
        ia = sr.N_STATIC + S.team
        d = t[["season", "match_id", "date", "team_id", "team", "opponent", "home"]].copy()
        d["metric"] = a
        d["a_mean"], d["a_sd"] = r["a_mean"] * S.sd, np.sqrt(r["a_var"]) * S.sd
        d["a_full"], d["a_full_sd"] = xs[k, ia] * S.sd, np.sqrt(vs[k, ia]) * S.sd
        d["observed"] = t[f"y_{a}"].values
        out.append(d)
    return pd.concat(out, ignore_index=True)


if __name__ == "__main__":
    st = sys.argv[1] if len(sys.argv) > 1 else "ratings"
    {"cv": stage_cv, "ratings": stage_ratings}[st]()
