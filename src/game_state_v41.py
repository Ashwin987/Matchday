"""v4.1 (POST-HOC, follows the v4 results): robustness of the game-state findings. Rules: config/game_state_v41_posthoc.json [rules].

    python src/game_state_v41.py            all three parts -> data/teams_v4_1/

1. Robust-only rule (Part B): for every metric and contrast (leading / trailing minus drawing), the saved v4 regression estimate and its
   90% match-bootstrap range, next to the simple within-team, same-minute-window check (game_state_teams.stratified_check) with its own
   90% match-bootstrap range. Label: robust / depends on method / no clear effect.
2. Player movers (Part F): the v4 bootstrap of every 900-minute unit is reproduced draw for draw (same seed, same unit order; the
   reproduced ranges are checked against the saved ones), two-sided bootstrap p-values for the shift (+1 correction, amendment 1; two sensitivity variants), Benjamini-Hochberg at FDR 10%
   across units for each metric.
3. Manager changes: block bootstrap by match of the window means of the pre-match Kalman ratings, plus the ratings' own uncertainty;
   windows with fewer than 8 matches on either side get "too few matches to judge".

Reads only saved outputs (data/game_state/, data/teams_v4/, data/context/); writes only data/teams_v4_1/. Changes no frozen or v4 output.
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
import game_state as gs  # noqa: E402
import game_state_players as gp  # noqa: E402
import game_state_teams as gt  # noqa: E402
import warnings  # noqa: E402

warnings.filterwarnings("ignore", message="All-NaN slice encountered")

ROOT = gs.ROOT
TV = ROOT / "data" / "teams_v4"
OUT = ROOT / "data" / "teams_v4_1"
CFG = ROOT / "config" / "game_state_v41_posthoc.json"
SEED = 20261208
STATE_WORD = {"leading": "winning", "trailing": "losing"}
B_CHECK = 1000


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def canon(o) -> bytes:
    return json.dumps(o, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def rules() -> dict:
    c = json.loads(CFG.read_text(encoding="utf-8"))
    assert hashlib.sha256(canon(c["rules"])).hexdigest() == c["settings_sha256"], "v4.1 rules changed after they were hashed"
    assert hashlib.sha256(canon(c["amendment_1"])).hexdigest() == c["amendment_1_sha256"], "v4.1 amendment 1 changed after it was hashed"
    return c["rules"]


def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        return None if not math.isfinite(float(o)) else float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def dump(name: str, obj) -> None:
    (OUT / name).write_text(json.dumps(clean(obj), indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")


# --------------------------------------------------------------------------------------------- 1. robust-only rule
def label(c1: float, lo1: float, hi1: float, c2: float, lo2: float, hi2: float) -> str:
    ex1 = lo1 > 0 or hi1 < 0
    ex2 = lo2 > 0 or hi2 < 0
    if ex1 and ex2 and np.sign(c1) == np.sign(c2):
        return "robust"
    if not ex1 and not ex2:
        return "no clear effect"
    return "depends on method"


def strat_arrays(t: pd.DataFrame):
    """Index structure for the stratified check: per-row group codes and, per (team-season, bucket), the group of each state."""
    keys = ["season", "team_id", "bucket", "state3"]
    r = t.groupby(["match_id"] + keys)[gt.COMP].sum().reset_index()
    gcodes = r.groupby(keys, sort=True).ngroup().values
    gdf = r[keys].drop_duplicates().sort_values(keys).reset_index(drop=True)
    tcodes = gdf.groupby(["season", "team_id", "bucket"], sort=True).ngroup().values
    idx = {s: np.full(int(tcodes.max()) + 1, -1) for s in gt.STATES3}
    for gi, (tc, st) in enumerate(zip(tcodes, gdf.state3)):
        idx[st][tc] = gi
    mids = np.sort(r.match_id.unique())
    return r, gcodes, len(gdf), idx, np.searchsorted(mids, r.match_id.values), len(mids)


def strat_estimates(sums: pd.DataFrame, idx: dict) -> dict:
    """Same arithmetic as game_state_teams.stratified_check, on group sums indexed 0..G-1."""
    v = gt.values(sums)
    m = sums.minutes.values
    out = {}
    d_ok = idx["drawing"] >= 0
    for s in ("leading", "trailing"):
        ok = d_ok & (idx[s] >= 0)
        i_s, i_d = idx[s][ok], idx["drawing"][ok]
        wt = np.minimum(m[i_s], m[i_d])
        for k in gt.METRICS:
            x = v[k].values
            d = x[i_s] - x[i_d]
            good = np.isfinite(d) & (wt > 0)
            out[(k, s)] = float(np.average(d[good], weights=wt[good])) if good.any() else np.nan
    return out


def robust_table(R: dict) -> pd.DataFrame:
    t = gt.load_cells()
    r, gcodes, G, idx, midx, nm = strat_arrays(t)
    cols = gt.COMP
    V = r[cols].values.astype(float)

    def sums(w):
        return pd.DataFrame({c: np.bincount(gcodes, w * V[:, j], G) for j, c in enumerate(cols)})

    point = strat_estimates(sums(np.ones(len(r))), idx)
    saved = pd.read_csv(TV / "robustness_stratified.csv").set_index(["metric", "term"]).stratified_diff
    for (k, s), x in point.items():                                          # same numbers as the saved v4 check
        y = saved[(k, f"state:{s}")]
        assert (np.isnan(x) and np.isnan(y)) or abs(x - y) <= 1e-9 * max(1.0, abs(y)), (k, s, x, y)
    rng = np.random.default_rng(SEED)
    boot = {key: [] for key in point}
    for _ in range(B_CHECK):
        c = np.bincount(rng.integers(0, nm, nm), minlength=nm).astype(float)
        e = strat_estimates(sums(c[midx]), idx)
        for key, x in e.items():
            boot[key].append(x)
    reg = pd.read_csv(TV / "regression_league.csv").set_index(["metric", "term"])
    rows = []
    for k in gt.METRICS:
        for s in ("leading", "trailing"):
            g = reg.loc[(k, f"state:{s}")]
            b = np.array(boot[(k, s)], dtype=float)
            lo2, hi2 = np.nanpercentile(b, [5, 95])
            c2 = point[(k, s)]
            rows.append({"metric": k, "label_metric": gt.LABELS[k], "state": s, "contrast": f"{s}_minus_drawing",
                         "regression": g.coef, "regression_lo90": g.lo90, "regression_hi90": g.hi90, "regression_pct_of_drawing": g.pct_of_drawing,
                         "check": c2, "check_lo90": lo2, "check_hi90": hi2, "drawing_mean": g.drawing_mean,
                         "check_pct_of_drawing": 100 * c2 / g.drawing_mean if g.drawing_mean else np.nan,
                         "label": label(g.coef, g.lo90, g.hi90, c2, lo2, hi2)})
    return pd.DataFrame(rows)


PLAIN = {  # metric -> (noun phrase, unit for the sentence)
    "shots_p90": "shots", "npxg_for_p90": "expected goals (npxG)", "npxg_per_shot": "chance quality (npxG per shot)",
    "npxg_against_p90": "npxG conceded", "shots_against_p90": "shots conceded", "npxg_share": "share of the match's npxG",
    "big_chances_for_p90": "big chances", "big_chances_against_p90": "big chances conceded", "possession_share": "possession",
    "field_tilt": "territory (field tilt)", "ppda": "passes allowed per defensive action (PPDA; higher = less pressing)",
    "press_height_m": "pressing height", "block_height_m": "block height", "directness": "directness",
    "avg_pass_length_m": "average pass length", "crosses_p90": "crosses", "value_per_possession": "value gained per possession",
    "xg_incl_pen_for_p90": "xG including penalties", "xg_incl_pen_against_p90": "xG conceded including penalties"}


PLURAL = {"shots_p90", "expected goals (npxG)", "shots_against_p90", "big_chances_for_p90", "big_chances_against_p90", "crosses_p90",
          "npxg_for_p90", "ppda"}


def finding_sentence(r) -> str:
    pl = r.metric in PLURAL
    word = ("rise" if pl else "rises") if r.regression > 0 else ("fall" if pl else "falls")
    return (f"When {STATE_WORD[r.state]}, a team's {PLAIN[r.metric]} {word} by about {abs(r.regression_pct_of_drawing):.0f}% of its own drawing level "
            f"(both methods agree).")


# --------------------------------------------------------------------------------------------- 2. player movers, BH-FDR
def bh(p: np.ndarray, q: float) -> np.ndarray:
    """Benjamini-Hochberg: boolean mask of rejected hypotheses (NaN p never rejected)."""
    ok = np.isfinite(p)
    rej = np.zeros(len(p), bool)
    pv = p[ok]
    m = len(pv)
    if not m:
        return rej
    order = np.argsort(pv, kind="mergesort")
    thr = q * np.arange(1, m + 1) / m
    passed = pv[order] <= thr
    if passed.any():
        kmax = np.max(np.nonzero(passed)[0])
        sel = np.zeros(m, bool)
        sel[order[: kmax + 1]] = True
        rej[np.nonzero(ok)[0]] = sel
    return rej


def boot_p(d: np.ndarray) -> float:
    """Amendment 1 (primary): two-sided bootstrap p with the +1 correction, never 0."""
    d = d[np.isfinite(d)]
    if not len(d):
        return np.nan
    return float(min(1.0, 2 * (1 + min((d <= 0).sum(), (d >= 0).sum())) / (len(d) + 1)))


def boot_p_first(d: np.ndarray) -> float:
    """Sensitivity: the formula as first written (allows p = 0)."""
    d = d[np.isfinite(d)]
    if not len(d):
        return np.nan
    return float(min(1.0, 2 * min((d <= 0).sum(), (d >= 0).sum()) / len(d)))


def boot_p_normal(d: np.ndarray) -> float:
    """Sensitivity: normal approximation, z = bootstrap mean / bootstrap sd."""
    d = d[np.isfinite(d)]
    if len(d) < 2 or np.std(d) == 0:
        return np.nan
    return float(math.erfc(abs(np.mean(d) / np.std(d, ddof=1)) / math.sqrt(2)))


P_VARIANTS = {"primary": boot_p, "first_formula": boot_p_first, "normal_approximation": boot_p_normal}


def player_fdr(R: dict) -> dict:
    q = 0.10
    X = pd.read_parquet(TV / "player_game_state_cells.parquet")
    cols = ["minutes"] + gp.COUNTS
    tcells = pd.read_parquet(gs.OUT / "team_match_cells.parquet", columns=["season", "state3", "bucket", "minutes"])
    tdev = tcells[tcells.season.isin(["2024-25", "2025-26"])]
    w = tdev.groupby(["state3", "bucket"]).minutes.sum()
    Wc = np.array([w.get((s, b), 0.0) for s in gp.STATES3 for b in range(6)])
    Wc = Wc / Wc.sum()
    league = np.zeros((18, len(cols)))
    lg = X.groupby("cix")[cols].sum()
    league[lg.index.values] = lg.values
    units = X.groupby(["season", "player_id", "team_id"]).minutes.sum()
    units = units[units >= gp.MIN_MINUTES]
    saved = pd.read_parquet(TV / "player_game_state.parquet").set_index(["season", "player_id", "team_id"])
    rng = np.random.default_rng(gt.SEED)                                     # the v4 stream, consumed in the v4 order
    Xu = X.set_index(["season", "player_id", "team_id"]).sort_index()
    P = {v: {m: [] for m in gp.METRICS} for v in P_VARIANTS}
    keys, max_dev = [], 0.0
    for (season, pid, tid), _ in units.items():
        d = Xu.loc[(season, pid, tid)]
        mids = np.sort(d.match_id.unique())
        mi = np.searchsorted(mids, d.match_id.values)
        A = np.zeros((len(mids), 18, len(cols)))
        np.add.at(A, (mi, d.cix.values), d[cols].values)
        draws = rng.integers(0, len(mids), (gp.B, len(mids)))
        cnt = np.stack([np.bincount(r, minlength=len(mids)) for r in draws])
        Pb = np.einsum("bm,mck->bck", cnt, A)
        rb, ab = gp.values(Pb.sum(axis=1)), gp.adjusted(Pb, Wc, league)
        s = saved.loc[(season, pid, tid)]
        for j, m in enumerate(gp.METRICS):
            dd = ab[:, j] - rb[:, j]
            lo, hi = np.nanpercentile(dd, [5, 95])
            for a, b in ((lo, s[f"{m}_shift_lo90"]), (hi, s[f"{m}_shift_hi90"])):
                if np.isfinite(a) or np.isfinite(b):
                    max_dev = max(max_dev, abs(a - b))
            for v, fn in P_VARIANTS.items():
                P[v][m].append(fn(dd))
        keys.append((season, int(pid), int(tid)))
    assert max_dev < 1e-9, f"bootstrap not reproduced (max deviation {max_dev})"
    out = {"q": q, "units": len(keys), "players": len({k[1] for k in keys}), "reproduced_max_abs_deviation": max_dev, "metrics": {}, "survivors": [],
           "p_value": "amendment 1: two-sided bootstrap p with the +1 correction", "sensitivity": {}}

    def unit(i, m, p):
        s = saved.loc[keys[i]]
        return {"season": keys[i][0], "player_id": keys[i][1], "team_id": keys[i][2], "player": s.player_name, "team": s.team,
                "metric": m, "raw": s[f"{m}_raw"], "adj": s[f"{m}_adj"], "shift": s[f"{m}_shift"], "p": p, "raw_is_zero": bool(s[f"{m}_raw"] == 0)}
    for v in ("first_formula", "normal_approximation"):
        surv = []
        for m in gp.METRICS:
            p = np.array(P[v][m], dtype=float)
            surv += [unit(i, m, p[i]) for i in np.nonzero(bh(p, q))[0]]
        out["sensitivity"][v] = {"n_survivors": len(surv), "n_raw_zero": sum(x["raw_is_zero"] for x in surv), "survivors": surv}
    for m in gp.METRICS:
        p = np.array(P["primary"][m], dtype=float)
        rej = bh(p, q)
        lo_ = np.array([saved.loc[k][f"{m}_shift_lo90"] for k in keys])
        hi_ = np.array([saved.loc[k][f"{m}_shift_hi90"] for k in keys])
        unc = int(np.sum((lo_ > 0) | (hi_ < 0)))
        out["metrics"][m] = {"label": gp.LABELS[m], "tests": int(np.isfinite(p).sum()), "range_excludes_zero_uncorrected": unc,
                             "expected_by_chance_uncorrected": round(0.10 * int(np.isfinite(p).sum()), 1), "survive_bh": int(rej.sum()),
                             "smallest_p": float(np.nanmin(p)) if np.isfinite(p).any() else None,
                             "bh_threshold_rank1": q / max(1, int(np.isfinite(p).sum())),
                             "smallest_possible_p": 2 / (gp.B + 1)}
        out["survivors"] += [unit(i, m, p[i]) for i in np.nonzero(rej)[0]]
    out["n_survivors"] = len(out["survivors"])
    out["any_survive"] = bool(out["survivors"])
    out["headline"] = (R["player_movers_fdr"]["if_none_survive"].split(": ", 1)[1].split(";")[0] + "."
                       if not out["any_survive"] else
                       f"{out['n_survivors']} player-season shift(s) survive the false-discovery-rate correction.")
    rk = json.loads((TV / "v4_rankings.json").read_text(encoding="utf-8"))
    out["uncorrected_list"] = rk["player_movers_range_excludes_zero"]
    out["uncorrected_label"] = "uncorrected, likely noise" if not out["any_survive"] else "uncorrected"
    b = saved.loc[("2025-26", 123761, 32)]
    out["bruno"] = {"season": "2025-26", "team": b.team, "minutes": b.minutes, "text": R["player_movers_fdr"]["bruno_wording"],
                    **{f"{m}_{x}": b[f"{m}_{x}"] for m in gp.METRICS for x in ("raw", "adj")}}
    return out


# --------------------------------------------------------------------------------------------- 3. manager-change ranges
def block_means(a: np.ndarray, sd: np.ndarray, rng, B: int, L: int) -> np.ndarray:
    n = len(a)
    nb = math.ceil(n / L)
    starts = rng.integers(0, n - L + 1, (B, nb))
    idx = (starts[:, :, None] + np.arange(L)[None, None, :]).reshape(B, -1)[:, :n]
    m = a[idx].mean(axis=1)
    return m + rng.standard_normal(B) * float(np.mean(sd)), m           # (rule: blocks + Kalman, sensitivity: blocks only)


def manager_ranges(R: dict) -> dict:
    MR = R["manager_ranges"]
    nmin, B, L = MR["min_matches"], 2000, 3
    import teams_v4 as tv
    M = json.loads((TV / "manager_changes.json").read_text(encoding="utf-8"))
    ev = pd.read_csv(ROOT / "data" / "system_fit_v2" / "manager_events.csv", encoding="utf-8")
    pre = pd.read_parquet(gs.cl.OUT / "style_ratings_prematch.parquet")
    kal = pd.read_parquet(TV / "score_adjust_kalman.parquet")
    mg = pd.read_parquet(gs.cl.OUT / "manager_by_match.parquet")
    rng = np.random.default_rng(SEED)
    W = M["window"]
    out = []
    for e, c in zip(ev.itertuples(), M["changes"]):
        assert (c["team_id"], c["after_manager"], c["season"]) == (int(e.team_id), e.after_manager, e.season)
        g = mg[(mg.season == e.season) & (mg.team_id == e.team_id)].sort_values(["date", "match_id"]).reset_index(drop=True)
        b0 = e.break_idx
        bef = g.iloc[max(0, b0 - min(W, e.n_before)):b0]
        aft = g.iloc[b0:b0 + min(W, e.n_after)]
        assert (len(bef), len(aft)) == (c["n_before"], c["n_after"])
        enough = len(bef) >= nmin and len(aft) >= nmin
        rec = {"season": c["season"], "team": c["team"], "team_id": c["team_id"], "before_manager": c["before_manager"], "after_manager": c["after_manager"],
               "n_before": len(bef), "n_after": len(aft), "enough": enough, "too_few_text": None if enough else MR["too_few_text"],
               "ppg_before": c["before"]["ppg"], "ppg_after": c["after"]["ppg"], "ppg_note": MR["ppg"].split("the line: ")[1],
               "style": {}, "style_adjusted": {}}
        for src, key, mets in ((pre, "style", tv.MGR_METRICS), (kal, "style_adjusted", tv.AXES)):
            for m in mets:
                x = src[(src.metric == m) & (src.team_id == e.team_id) & (src.season == e.season)].set_index("match_id")
                vb, va = x.reindex(bef.match_id), x.reindex(aft.match_id)
                ab_, sb_ = vb.a_mean.values.astype(float), vb.a_sd.values.astype(float)
                aa_, sa_ = va.a_mean.values.astype(float), va.a_sd.values.astype(float)
                r = {"before": float(np.mean(ab_)), "after": float(np.mean(aa_)), "change": float(np.mean(aa_) - np.mean(ab_))}
                if enough and np.isfinite(ab_).all() and np.isfinite(aa_).all():
                    (mb, mb0), (ma, ma0) = block_means(ab_, sb_, rng, B, L), block_means(aa_, sa_, rng, B, L)
                    r.update({"before_lo90": np.percentile(mb, 5), "before_hi90": np.percentile(mb, 95),
                              "after_lo90": np.percentile(ma, 5), "after_hi90": np.percentile(ma, 95),
                              "change_lo90": np.percentile(ma - mb, 5), "change_hi90": np.percentile(ma - mb, 95)})
                    r["change_clear"] = bool(r["change_lo90"] > 0 or r["change_hi90"] < 0)
                    lo0, hi0 = np.percentile(ma0 - mb0, [5, 95])                # sensitivity (not the rule): match blocks only
                    r.update({"change_lo90_blocks_only": lo0, "change_hi90_blocks_only": hi0, "change_clear_blocks_only": bool(lo0 > 0 or hi0 < 0)})
                rec[key][m] = r
        out.append(rec)
    n_c = sum(1 for c in out for r in c["style"].values() if "change_clear" in r)
    return {"rule": MR, "block_length": L, "bootstrap": B, "changes": out, "n_style_ranges": n_c,
            "n_clear": sum(1 for c in out for r in c["style"].values() if r.get("change_clear")),
            "n_clear_blocks_only": sum(1 for c in out for r in c["style"].values() if r.get("change_clear_blocks_only")),
            "n_enough": sum(c["enough"] for c in out), "n_too_few": sum(not c["enough"] for c in out)}


def main() -> int:
    R = rules()
    OUT.mkdir(parents=True, exist_ok=True)
    log("robust table")
    T = robust_table(R)
    T.to_csv(OUT / "robust_labels.csv", index=False)
    rob = T[T.label == "robust"]
    findings = [{"metric": r.metric, "state": r.state, "text": finding_sentence(r), "pct": r.regression_pct_of_drawing} for r in rob.itertuples()]
    dump("robust_labels.json", {"rule": R["robust_rule_part_b"], "rows": T.to_dict("records"), "findings": findings,
                                "counts": T.label.value_counts().to_dict()})
    log(T.label.value_counts().to_dict())
    log("player FDR")
    F = player_fdr(R)
    dump("player_fdr.json", F)
    log({m: (v["tests"], v["range_excludes_zero_uncorrected"], v["survive_bh"]) for m, v in F["metrics"].items()})
    log("manager ranges")
    MRr = manager_ranges(R)
    dump("manager_ranges.json", MRr)
    dump("v41.json", {"label": "post-hoc (v4.1)", "settings_sha256": json.loads(CFG.read_text(encoding="utf-8"))["settings_sha256"],
                      "robust": {"findings": findings, "rows": T.to_dict("records"), "counts": T.label.value_counts().to_dict(), "bootstrap": B_CHECK},
                      "players": {k: F[k] for k in ("q", "units", "players", "metrics", "n_survivors", "any_survive", "headline", "survivors",
                                                    "uncorrected_list", "uncorrected_label", "bruno", "p_value")},
                      "managers": MRr})
    log("done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
