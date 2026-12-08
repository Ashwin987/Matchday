"""v4 Part B: team behaviour by game state (descriptive). Reads data/game_state/team_match_cells.parquet.

    python src/game_state_teams.py          by-state tables (B1), within-team regression + bootstrap (B2), game management (B3)

Outputs in data/teams_v4/: by_state_team_season.parquet, by_state_league.csv, regression_league.csv, regression_league_5.csv,
regression_team.parquet, game_management.csv, summary.json. Rules: config/game_state_v1.json [rules] (regression_part_b,
game_management_b3). Descriptive only; no model output elsewhere is touched.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import game_state as gs  # noqa: E402

ROOT = gs.ROOT
GS = gs.OUT
OUT = ROOT / "data" / "teams_v4"
SEED = 20261208
B = 1000
STATES3 = ["leading", "drawing", "trailing"]

# metric -> (kind, numerator, denominator, weight); per90 = 90 * num / minutes; ratio = num / den
METRICS = {
    "shots_p90": ("per90", "np_shots", None, "minutes"),
    "npxg_for_p90": ("per90", "npxg", None, "minutes"),
    "npxg_per_shot": ("ratio", "npxg", "np_shots", "np_shots"),
    "npxg_against_p90": ("per90", "npxg_against", None, "minutes"),
    "shots_against_p90": ("per90", "np_shots_against", None, "minutes"),
    "npxg_share": ("share", "npxg", "npxg_against", "minutes"),
    "big_chances_for_p90": ("per90", "big_chances", None, "minutes"),
    "big_chances_against_p90": ("per90", "big_chances_against", None, "minutes"),
    "possession_share": ("share", "passes", "opp_passes", "minutes"),
    "field_tilt": ("share", "touches_final_third", "opp_touches_final_third", "minutes"),
    "ppda": ("ratio", "opp_passes_opp60", "press_actions_ppda_zone", "minutes"),
    "press_height_m": ("ratio", "press_actions_x_sum", "press_actions", "minutes"),
    "block_height_m": ("ratio", "def_actions_x_sum", "def_actions", "minutes"),
    "directness": ("ratio", "dir_forward_m", "dir_total_m", "minutes"),
    "avg_pass_length_m": ("ratio", "op_pass_length_sum", "op_passes", "minutes"),
    "crosses_p90": ("per90", "crosses", None, "minutes"),
    "value_per_possession": ("ratio", "pv_value", "possessions", "minutes"),
    "xg_incl_pen_for_p90": ("per90", "xg_incl_pen", None, "minutes"),
    "xg_incl_pen_against_p90": ("per90", "xg_incl_pen_against", None, "minutes"),
}
LABELS = {
    "shots_p90": "Shots per 90 (excl. penalties)", "npxg_for_p90": "npxG per 90", "npxg_per_shot": "npxG per shot (chance quality)",
    "npxg_against_p90": "npxG conceded per 90", "shots_against_p90": "Shots conceded per 90", "npxg_share": "npxG share",
    "big_chances_for_p90": "Big chances per 90 (xG >= 0.3)", "big_chances_against_p90": "Big chances conceded per 90",
    "possession_share": "Possession share", "field_tilt": "Field tilt", "ppda": "Pressing intensity (PPDA; lower = more intense)",
    "press_height_m": "Pressing height (m from own goal)", "block_height_m": "Block height (m from own goal)", "directness": "Directness",
    "avg_pass_length_m": "Average pass length (m, open play)", "crosses_p90": "Crosses per 90", "value_per_possession": "Value gained per possession (pv-v1.2)",
    "xg_incl_pen_for_p90": "xG per 90 incl. penalties (0.834 each)", "xg_incl_pen_against_p90": "xG conceded per 90 incl. penalties (0.834 each)",
}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def team_names() -> pd.Series:
    m = pd.read_parquet(gs.cl.CLEAN / "matches_all.parquet", columns=["home_team_id", "home_team", "away_team_id", "away_team"])
    n = pd.concat([m[["home_team_id", "home_team"]].set_axis(["team_id", "team"], axis=1),
                   m[["away_team_id", "away_team"]].set_axis(["team_id", "team"], axis=1)]).drop_duplicates("team_id")
    return n.set_index("team_id").team


def load_cells() -> pd.DataFrame:
    t = pd.read_parquet(GS / "team_match_cells.parquet")
    t["xg_incl_pen"] = t.npxg + gs.PEN_XG * t.penalties
    t["xg_incl_pen_against"] = t.npxg_against + gs.PEN_XG * t.penalties_against
    return t


def values(d: pd.DataFrame) -> pd.DataFrame:
    """Metric values from summed components (one row per row of d)."""
    out = pd.DataFrame(index=d.index)
    for k, (kind, num, den, _) in METRICS.items():
        n = d[num].astype(float)
        if kind == "per90":
            m = d.minutes.astype(float)
            out[k] = np.where(m > 0, 90 * n / m.where(m > 0, 1), np.nan)
        elif kind == "share":
            tot = n + d[den]
            out[k] = np.where(tot > 0, n / tot.where(tot > 0, 1), np.nan)
        else:
            dd = d[den].astype(float)
            out[k] = np.where(dd > 0, n / dd.where(dd > 0, 1), np.nan)
    return out


COMP = sorted({c for v in METRICS.values() for c in (v[1], v[2]) if c} | {"minutes"})


# --------------------------------------------------------------------------------------------- B1
def by_state(t: pd.DataFrame, names: pd.Series) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for col, labels in (("state5", gs.STATE5), ("state3", STATES3)):
        g = t.groupby(["season", "team_id", col])[COMP].sum().reset_index().rename(columns={col: "state"})
        g["state_level"] = "bucket" if col == "state5" else "display"
        rows.append(g)
    ts = pd.concat(rows, ignore_index=True)
    allm = t.groupby(["season", "team_id"])[COMP].sum().reset_index().assign(state="all", state_level="all")
    ts = pd.concat([ts, allm], ignore_index=True)
    ts = pd.concat([ts, values(ts)], axis=1)
    ts.insert(2, "team", ts.team_id.map(names))
    lg = []
    for col in ("state5", "state3"):
        g = t.groupby(col)[COMP].sum().reset_index().rename(columns={col: "state"})
        lg.append(g)
    lg.append(t[COMP].sum().to_frame().T.assign(state="all"))
    lg = pd.concat(lg, ignore_index=True)
    lg = pd.concat([lg, values(lg)], axis=1)
    lg["share_of_minutes"] = lg.minutes / t.minutes.sum()
    return ts, lg


# --------------------------------------------------------------------------------------------- B2
def regression_rows(t: pd.DataFrame, ts_all: pd.DataFrame) -> pd.DataFrame:
    """team x match x state bucket x minute bucket rows; man advantage = minute-weighted mean."""
    t = t.assign(ma_min=t.man_adv * t.minutes)
    keys = ["season", "match_id", "team_id", "opponent_id", "home", "state5", "state3", "bucket"]
    r = t.groupby(keys)[COMP + ["ma_min"]].sum().reset_index()
    r = r[r.minutes >= 1.0].reset_index(drop=True)
    r["man_adv"] = r.ma_min / r.minutes
    share = ts_all.set_index(["season", "team_id"]).npxg_share
    r["opp_strength"] = pd.MultiIndex.from_arrays([r.season, r.opponent_id]).map(share).astype(float) - 0.5
    r["team_season"] = r.season + "|" + r.team_id.astype(str)
    return pd.concat([r, values(r)], axis=1)


def _gmean(g, w, v, ng):
    sw = np.bincount(g, w, ng)
    return np.bincount(g, w * v, ng) / np.where(sw > 0, sw, 1), sw


def within_fit(y, X, w, g, ng):
    """Weighted LS of y on X with group intercepts g (within transformation). Returns beta, group intercepts."""
    my, sw = _gmean(g, w, y, ng)
    Xd = np.empty_like(X)
    for j in range(X.shape[1]):
        mx, _ = _gmean(g, w, X[:, j], ng)
        Xd[:, j] = X[:, j] - mx[g]
    yd = y - my[g]
    A = (Xd * w[:, None]).T @ Xd
    beta = np.linalg.lstsq(A, (Xd * w[:, None]).T @ yd, rcond=None)[0]
    alpha, _ = _gmean(g, w, y - X @ beta, ng)
    alpha = np.where(sw > 0, alpha, np.nan)
    return beta, alpha


def design(r: pd.DataFrame, states: list, ref="drawing", col="state3") -> tuple[np.ndarray, list]:
    cols, names = [], []
    for s in states:
        if s != ref:
            cols.append((r[col] == s).astype(float).values)
            names.append(f"state:{s}")
    for b in range(1, 6):
        cols.append((r.bucket == b).astype(float).values)
        names.append(f"bucket:{gs.BUCKETS[b]}")
    cols += [r.home.astype(float).values, r.man_adv.astype(float).values, r.opp_strength.astype(float).values]
    names += ["home", "man_advantage", "opponent_strength"]
    return np.column_stack(cols), names


def run_regressions(r: pd.DataFrame, names: pd.Series) -> dict:
    rng = np.random.default_rng(SEED)
    mids = np.sort(r.match_id.unique())
    midx = np.searchsorted(mids, r.match_id.values)
    draws = [np.bincount(rng.integers(0, len(mids), len(mids)), minlength=len(mids)) for _ in range(B)]
    ts_codes, ts_labels = pd.factorize(r.team_season, sort=True)
    gts = ts_codes
    tss = pd.Categorical(r.team_season + "#" + r.state3)
    gtss = tss.codes
    tss_labels = list(tss.categories)
    X3, n3 = design(r, STATES3)
    X5, n5 = design(r, gs.STATE5, col="state5")
    Xc = X3[:, 2:]                                 # covariates only (team-season x state groups carry the states)
    league, league5, team = [], [], []
    for k, (kind, num, den, wcol) in METRICS.items():
        y = r[k].values.astype(float)
        ok = np.isfinite(y) & np.isfinite(r.opp_strength.values)
        w0 = r[wcol].values.astype(float)
        ok &= w0 > 0
        yy, ww, mm = y[ok], w0[ok], midx[ok]
        drawing_mean = np.average(yy[r.state3.values[ok] == "drawing"], weights=ww[r.state3.values[ok] == "drawing"])
        fits = {}
        for tag, X, g, ng in (("league", X3, gts, len(ts_labels)), ("league5", X5, gts, len(ts_labels)), ("team", Xc, gtss, len(tss_labels))):
            Xo, go = X[ok], g[ok]
            pt = within_fit(yy, Xo, ww, go, ng)
            bs = []
            for c in draws:
                wb = ww * c[mm]
                bs.append(within_fit(yy, Xo, wb, go, ng))
            fits[tag] = (pt, bs)
        for tag, nm, out in (("league", n3, league), ("league5", n5, league5)):
            (beta, _), bs = fits[tag]
            bb = np.array([b[0] for b in bs])
            for j, name in enumerate(nm):
                lo, hi = np.nanpercentile(bb[:, j], [5, 95])
                out.append({"metric": k, "label": LABELS[k], "term": name, "coef": beta[j], "lo90": lo, "hi90": hi,
                            "drawing_mean": drawing_mean, "pct_of_drawing": 100 * beta[j] / drawing_mean if drawing_mean else np.nan,
                            "pct_lo90": 100 * lo / drawing_mean if drawing_mean else np.nan, "pct_hi90": 100 * hi / drawing_mean if drawing_mean else np.nan,
                            "rows": int(ok.sum())})
        (beta, alpha), bs = fits["team"]
        aa = np.array([b[1] for b in bs])
        lab = pd.Series(tss_labels)
        tsn, stn = lab.str.split("#").str[0], lab.str.split("#").str[1]
        idx = {(a, b): i for i, (a, b) in enumerate(zip(tsn, stn))}
        mins = r[ok].groupby(["team_season", "state3"]).minutes.sum()
        for tsv in sorted(set(tsn)):
            d = idx.get((tsv, "drawing"))
            for s in ("leading", "trailing"):
                j = idx.get((tsv, s))
                if d is None or j is None:
                    continue
                diff = alpha[j] - alpha[d]
                bd = aa[:, j] - aa[:, d]
                lo, hi = np.nanpercentile(bd, [5, 95]) if np.isfinite(bd).sum() > 10 else (np.nan, np.nan)
                season, tid = tsv.split("|")
                team.append({"metric": k, "season": season, "team_id": int(tid), "team": names.get(int(tid)), "contrast": f"{s}_minus_drawing",
                             "level_drawing": alpha[d], f"level_state": alpha[j], "diff": diff, "lo90": lo, "hi90": hi,
                             "pct_of_drawing": 100 * diff / alpha[d] if alpha[d] else np.nan,
                             "minutes_state": float(mins.get((tsv, s), 0.0)), "minutes_drawing": float(mins.get((tsv, "drawing"), 0.0))})
        log("regression", k)
    return {"league": pd.DataFrame(league), "league5": pd.DataFrame(league5), "team": pd.DataFrame(team)}


# --------------------------------------------------------------------------------------------- B3
def game_management(t: pd.DataFrame, ts_all: pd.DataFrame, names: pd.Series) -> pd.DataFrame:
    lg = t.groupby("season")[["npxg", "minutes"]].sum()
    league_p90 = (lg.npxg / lg.minutes * 90)                                 # npxG per 90 per team, per season
    att = ts_all.set_index(["season", "team_id"]).npxg_for_p90
    l1 = t[t.gd == 1]
    rate = l1.groupby(["season", "bucket"]).npxg_against.sum() / l1.groupby(["season", "bucket"]).minutes.sum() * 90
    l1 = l1.assign(opp_factor=pd.MultiIndex.from_arrays([l1.season, l1.opponent_id]).map(att).astype(float) / l1.season.map(league_p90).values,
                   league_rate=pd.MultiIndex.from_arrays([l1.season, l1.bucket]).map(rate).astype(float))
    l1["expected"] = l1.minutes / 90 * l1.league_rate * l1.opp_factor
    gm = l1.groupby(["season", "team_id"]).agg(minutes_leading_by_1=("minutes", "sum"), npxg_conceded=("npxg_against", "sum"), expected=("expected", "sum"))
    gm["npxg_conceded_p90_leading_by_1"] = gm.npxg_conceded / gm.minutes_leading_by_1 * 90
    gm["expected_p90"] = gm.expected / gm.minutes_leading_by_1 * 90
    gm["vs_expected_p90"] = gm.npxg_conceded_p90_leading_by_1 - gm.expected_p90
    mt = pd.read_parquet(gs.cl.CLEAN / "matches_all.parquet", columns=["match_id", "home_team_id", "away_team_id", "home_score", "away_score"])
    pts = pd.concat([pd.DataFrame({"match_id": mt.match_id, "team_id": mt.home_team_id,
                                   "points": np.select([mt.home_score > mt.away_score, mt.home_score == mt.away_score], [3, 1], 0)}),
                     pd.DataFrame({"match_id": mt.match_id, "team_id": mt.away_team_id,
                                   "points": np.select([mt.away_score > mt.home_score, mt.home_score == mt.away_score], [3, 1], 0)})])
    ever = t[t.minutes > 0].groupby(["season", "match_id", "team_id"]).agg(trailed=("gd", lambda s: bool((s < 0).any())), led=("gd", lambda s: bool((s > 0).any()))).reset_index()
    ever = ever.merge(pts, on=["match_id", "team_id"])
    f = ever.groupby(["season", "team_id"]).apply(lambda d: pd.Series({
        "matches_trailed": int(d.trailed.sum()), "points_from_losing_positions": int(d[d.trailed].points.sum()),
        "matches_led": int(d.led.sum()), "points_dropped_from_winning_positions": int((3 - d[d.led].points).sum())}), include_groups=False)
    out = gm.join(f, how="outer").reset_index()
    out.insert(2, "team", out.team_id.map(names))
    return out


def stratified_check(t: pd.DataFrame) -> pd.DataFrame:
    """Robustness (not registered): state minus drawing within team-season x minute bucket, ratio of pooled sums,
    averaged with weights min(minutes in state, minutes drawing). No regression, no per-cell ratios."""
    g = t.groupby(["season", "team_id", "bucket", "state3"])[COMP].sum()
    v = values(g)
    rows = []
    for k in METRICS:
        w = v[k].unstack("state3")
        m = g.minutes.unstack("state3")
        for s in ("leading", "trailing"):
            d = w[s] - w["drawing"]
            wt = np.minimum(m[s], m["drawing"])
            ok = d.notna() & (wt > 0)
            est = float(np.average(d[ok], weights=wt[ok])) if ok.any() else np.nan
            rows.append({"metric": k, "term": f"state:{s}", "stratified_diff": est})
    return pd.DataFrame(rows)


def main() -> int:
    gs.config()
    if len(sys.argv) > 1 and sys.argv[1] == "check":
        stratified_check(load_cells()).to_csv(OUT / "robustness_stratified.csv", index=False)
        return 0
    OUT.mkdir(parents=True, exist_ok=True)
    names = team_names()
    t = load_cells()
    ts, lg = by_state(t, names)
    ts.to_parquet(OUT / "by_state_team_season.parquet", index=False)
    lg.to_csv(OUT / "by_state_league.csv", index=False)
    ts_all = ts[ts.state == "all"]
    r = regression_rows(t, ts_all)
    log("regression rows", len(r))
    res = run_regressions(r, names)
    res["league"].to_csv(OUT / "regression_league.csv", index=False)
    res["league5"].to_csv(OUT / "regression_league_5.csv", index=False)
    res["team"].to_parquet(OUT / "regression_team.parquet", index=False)
    gm = game_management(t, ts_all, names)
    gm.to_csv(OUT / "game_management.csv", index=False)
    stratified_check(t).to_csv(OUT / "robustness_stratified.csv", index=False)
    summ = {"version": gs.VERSION, "bootstrap": B, "seed": SEED, "regression_rows": int(len(r)), "team_seasons": int(ts_all.shape[0]),
            "labels": LABELS}
    (OUT / "partB_summary.json").write_text(json.dumps(summ, indent=1) + "\n", encoding="utf-8")
    log("done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
