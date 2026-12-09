"""OVR v2 (app v4.2): position-specific overall rating. Rules: config/ovr_v2.json (committed alone, before any value was computed).

    python src/ovr_v2.py            -> data/ovr_v2/ (ratings, checks, summary, output hashes)

Descriptive rating; weights are a design choice set before results. Per position group, areas are built only from the group's USED
strength and risk measures (data/positions/relevance_final.json), plus on-ball value (pv-v1.2 value per 90) where the brief names it.
Area score = mean percentile of its measures (risk flipped); composite = weighted mean of area scores; OVR v2 = percentile of the
composite within the same group, season and 900+ minute peer pool (pools under 20: no rating). 90% range from a bootstrap by match.

Reads only saved outputs: data/positions_v2_1/player_match_counts.parquet (catalogue counts), data/ovr_v2/per_match_new.parquet (per-match
turnover cost, touches, promising, value gained/lost from src/position_relevance.per_match_new, built once), data/positions/units via
unit_metrics_v31 (unit list, peers), data/par/ratings.parquet (old OVR, value_p90), data/par_v2/par_v2.parquet (PAR). Writes only
data/ovr_v2/. Players by player_id. No frozen output is changed.
"""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parent))
import par  # noqa: E402
import position_relevance as pr  # noqa: E402
import positions_v2 as v2  # noqa: E402
import positions_v2_1 as v21  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CFG = ROOT / "config" / "ovr_v2.json"
OUT = ROOT / "data" / "ovr_v2"
KEY = ["season", "player_id", "team_id"]
GROUPS = ["GK", "CB", "FB", "DM/CM", "AM", "W", "ST"]
DEV = ["2024-25", "2025-26"]
OB = "value_p90"
GK_SHOT = ["gk_goals_prevented_p90", "gk_goals_prevented_per_sot"]
POOL_MIN = 20
REL_MIN = 1800
NEW_COLS = ["tc", "tc_own3", "tc_mid3", "tc_ownh", "n_turn", "touches", "pr_ended", "pr_exp", "gain", "loss"]
NAMED = [("Saliba", 361822), ("Gabriel", 334087), ("van Dijk", 95408), ("Senesi", 328330), ("Humphreys", 467968), ("Rice", 332325),
         ("Wharton", 430774), ("Bruno Fernandes", 123761), ("Saka", 367185), ("Haaland", 315227), ("Raya", 276366)]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def canon(o) -> bytes:
    return json.dumps(o, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def rules() -> dict:
    d = json.loads(CFG.read_text(encoding="utf-8"))
    assert hashlib.sha256(canon(d["rules"])).hexdigest() == d["settings_sha256"], "config/ovr_v2.json rules changed"
    return d


def measures(R: dict) -> list:
    return sorted({m["metric"] for G in R["groups"].values() for a in G["areas"] for m in a["measures"]})


# ------------------------------------------------------------------------------------------------ measures from summed match counts
def rates(S: pd.DataFrame, need: list) -> pd.DataFrame:
    """every OVR v2 measure from summed counts (positions v2.1 catalogue + position_relevance new rates) + value gained minus lost per 90."""
    out = v21.compute(S)
    nr = pr.new_rates(S)
    for c in nr.columns:
        out[c] = nr[c]
    out["gl_p90"] = (S.gain - S.loss) / S.minutes.where(S.minutes > 0) * 90
    return out[[m for m in need if m != OB] + ["gl_p90"]]


def load():
    C = pd.read_parquet(ROOT / "data" / "positions_v2_1" / "player_match_counts.parquet")
    PM = pd.read_parquet(OUT / "per_match_new.parquet")
    C = C.merge(PM[KEY + ["match_id"] + NEW_COLS], on=KEY + ["match_id"], how="left", validate="one_to_one")
    C[NEW_COLS] = C[NEW_COLS].fillna(0.0)
    C = C.sort_values(KEY + ["date", "match_id"]).reset_index(drop=True)
    num = [c for c in C.columns if c not in v2.META]
    UM = pd.read_parquet(ROOT / "data" / "positions" / "unit_metrics_v31.parquet", columns=KEY + ["group", "peer", "player_name", "team", "minutes"])
    Rt = pd.read_parquet(ROOT / "data" / "par" / "ratings.parquet", columns=KEY + ["value_p90", "ovr", "ovr_lo90", "ovr_hi90", "ovr_pct",
                                                                                     "ovr_peer_season", "ovr_n_peers"])
    U = UM.merge(Rt, on=KEY, how="left").sort_values(KEY).reset_index(drop=True)
    U["peer"] = U.peer.fillna(False).astype(bool)
    return C, num, U


# ------------------------------------------------------------------------------------------------ scoring
def score(vals: dict, U: pd.DataFrame, R: dict, peer_vals: dict | None = None):
    """vals: measure -> array (n_units,) or (n_units, B). Returns composite and area scores (same shape) for every unit, each ranked
    against the peer pool of its group and season. peer_vals: measure -> array of peer point values per unit's pool (if None, the peers'
    own values in `vals` are used, i.e. point estimates). Also returns the peer composites per pool."""
    n = len(U)
    shp = next(iter(vals.values())).shape
    comp = np.full(shp, np.nan)
    areas = {}
    pools = {}
    for (s, g), d in U.groupby(["season", "group"]):
        idx = d.index.to_numpy()
        pidx = d.index[d.peer.to_numpy()].to_numpy()
        G = R["groups"][g]
        num = np.zeros((len(idx),) + shp[1:])
        den = np.zeros((len(idx),) + shp[1:])
        for a in G["areas"]:
            parts = []
            for m in a["measures"]:
                ref = (peer_vals or vals)[m["metric"]][pidx]
                ref = ref if ref.ndim == 1 else ref[:, 0]
                p = par.pctile(vals[m["metric"]][idx], ref)
                parts.append(100 - p if m["direction"] == "higher is bad" else p)
            st = np.stack(parts)
            cnt = np.isfinite(st).sum(0)
            sc = np.where(cnt > 0, np.nansum(st, 0) / np.maximum(cnt, 1), np.nan)
            areas.setdefault(a["key"], np.full(shp, np.nan))[idx] = sc
            ok = np.isfinite(sc)
            num += np.where(ok, sc * a["weight"], 0)
            den += np.where(ok, a["weight"], 0)
        comp[idx] = np.where(den > 0, num / np.maximum(den, 1e-12), np.nan)
        pools[(s, g)] = pidx
    return comp, areas, pools


def gk_shrink(raw: dict, draws: dict, U: pd.DataFrame) -> tuple[dict, dict, pd.DataFrame]:
    """shrink goals prevented toward 0 by its noise (config goalkeeper_shot_stopping)."""
    out_p, out_d = dict(raw), dict(draws)
    info = []
    for m in GK_SHOT:
        x = raw[m].copy()
        D = draws[m]
        se2 = np.nanvar(D, axis=1, ddof=1)
        f = np.full(len(U), np.nan)
        for s, d in U[U.group == "GK"].groupby("season"):
            idx = d.index.to_numpy()
            pk = d.index[d.peer.to_numpy()].to_numpy()
            ok = pk[np.isfinite(x[pk]) & np.isfinite(se2[pk])]
            tau2 = max(0.0, float(np.var(x[ok], ddof=1)) - float(np.mean(se2[ok]))) if len(ok) > 2 else 0.0
            f[idx] = tau2 / (tau2 + se2[idx]) if tau2 > 0 else 0.0
            info.append({"metric": m, "season": s, "tau2": tau2, "mean_se2": float(np.mean(se2[ok])) if len(ok) else None, "n_peers": int(len(ok))})
        out_p[m] = x * f
        out_d[m] = D * f[:, None]
        U[f"{m}_shrink_factor"] = f
        U[f"{m}_raw"] = x
        U[f"{m}_raw_lo90"] = np.nanpercentile(D, 5, axis=1)
        U[f"{m}_raw_hi90"] = np.nanpercentile(D, 95, axis=1)
    return out_p, out_d, pd.DataFrame(info)


def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


def to_ovr(x: np.ndarray) -> np.ndarray:
    return np.where(np.isfinite(x), np.minimum(99, np.round(x)), np.nan)


def bootstrap(C: pd.DataFrame, num: list, U: pd.DataFrame, need: list, B: int, seed: int, point_sums: pd.DataFrame) -> dict:
    """match bootstrap: per unit, resample its matches with replacement; recompute every measure from the weighted sums."""
    key = pd.MultiIndex.from_frame(C[KEY])
    uidx = pd.MultiIndex.from_frame(U[KEY])
    code = uidx.get_indexer(key)
    assert (code >= 0).all(), "match rows without a unit"
    rows = np.arange(len(C))
    M = sparse.csr_matrix((np.ones(len(C)), (code, rows)), shape=(len(U), len(C)))
    start = np.r_[0, np.cumsum(np.bincount(code, minlength=len(U)))[:-1]]
    nmat = np.bincount(code, minlength=len(U))
    assert (np.diff(code) >= 0).all(), "rows must be sorted by unit"
    X = C[num].to_numpy(float)
    nan_unit = point_sums[num].isna().to_numpy()
    X = np.nan_to_num(X, nan=0.0)
    rng = np.random.default_rng(seed)
    out = {m: np.full((len(U), B), np.nan) for m in need + ["gl_p90"] if m != OB}
    for b in range(B):
        pick = start[code] + np.floor(rng.random(len(C)) * nmat[code]).astype(int)
        w = np.bincount(pick, minlength=len(C)).astype(float)
        S = pd.DataFrame(M @ (X * w[:, None]), columns=num, index=uidx)
        S = S.mask(nan_unit)
        r = rates(S, need)
        for m in out:
            out[m][:, b] = r[m].to_numpy(float)
        if (b + 1) % 50 == 0:
            log(f"bootstrap {b + 1}/{B}")
    return out


# ------------------------------------------------------------------------------------------------ checks
def split_half(C: pd.DataFrame, num: list, U: pd.DataFrame, need: list, R: dict, rng) -> list:
    d = C[C.season.isin(DEV)].copy()
    d["half"] = d.groupby(KEY).cumcount() % 2
    halves = []
    for h in (0, 1):
        S = d[d.half == h].groupby(KEY)[num].sum(min_count=1)
        halves.append(rates(S, need))
    keep = U[U.season.isin(DEV) & (U.minutes >= REL_MIN)].copy().reset_index(drop=True)
    kk = pd.MultiIndex.from_frame(keep[KEY])
    res = []
    scored = []
    for H in halves:
        Hk = H.reindex(kk)
        vals = {m: Hk[m].to_numpy(float) for m in need if m != OB}
        vals[OB] = Hk["gl_p90"].to_numpy(float)                       # value per 90 per half = value gained minus value lost
        kp = keep.copy()
        kp["peer"] = True                                              # each half ranked within that half's units of the group and season
        for m in GK_SHOT:                                              # the rating's own shrinkage: each keeper's factor from the full season
            f = U.set_index(KEY)[f"{m}_shrink_factor"].reindex(kk).to_numpy(float)
            vals[m] = vals[m] * f
        comp, _, pools = score(vals, kp, R)
        ovr = np.full(len(kp), np.nan)
        old = np.full(len(kp), np.nan)
        for (s, g), pidx in pools.items():
            ovr[pidx] = par.pctile(comp[pidx], comp[pidx])
            old[pidx] = par.pctile(vals[OB][pidx], vals[OB][pidx])
        scored.append((ovr, old))
    for g in GROUPS:
        m = (keep.group == g).to_numpy()
        row = {"group": g}
        for j, name in ((0, "ovr_v2"), (1, "old_ovr")):
            a, b = scored[0][j][m], scored[1][j][m]
            ok = np.isfinite(a) & np.isfinite(b)
            a, b = a[ok], b[ok]
            n = len(a)
            r = float(np.corrcoef(a, b)[0, 1]) if n > 2 else np.nan
            bs = [np.corrcoef(a[i], b[i])[0, 1] for i in (rng.integers(0, n, n) for _ in range(1000))] if n > 2 else [np.nan]
            sb = lambda x: 2 * x / (1 + x) if x > 0 else np.nan  # noqa: E731
            row.update({f"{name}_n": n, f"{name}_r": r, f"{name}_reliability": sb(r),
                        f"{name}_reliability_lo90": sb(float(np.nanpercentile(bs, 5))), f"{name}_reliability_hi90": sb(float(np.nanpercentile(bs, 95)))})
        res.append(row)
    return res


def spearman(a, b) -> float:
    a, b = pd.Series(a), pd.Series(b)
    ok = a.notna() & b.notna()
    return float(a[ok].rank().corr(b[ok].rank())) if ok.sum() > 2 else np.nan


# ------------------------------------------------------------------------------------------------ main
def main() -> int:
    t0 = time.time()
    D = rules()
    R = D["rules"]
    need = measures(R)
    OUT.mkdir(parents=True, exist_ok=True)
    C, num, U = load()
    log(f"units {len(U)}, match rows {len(C)}, measures {len(need)}")
    point_sums = C.groupby(KEY)[num].sum(min_count=1).reindex(pd.MultiIndex.from_frame(U[KEY]))
    P = rates(point_sums, need)
    # check: the point values reproduce the saved measure table
    UM = pd.read_parquet(ROOT / "data" / "positions" / "unit_metrics_v31.parquet").set_index(KEY).reindex(P.index)
    PS = pd.read_parquet(ROOT / "data" / "positions_v2_1" / "player_season_metrics.parquet").set_index(KEY).reindex(P.index)
    repro = {}
    for m in need:
        if m in (OB, "promising_above_exp_p90"):
            continue
        ref = UM[m] if m in UM else PS[m]
        repro[m] = float(np.isclose(P[m], ref, equal_nan=True, rtol=1e-6, atol=1e-9).mean())
    assert min(repro.values()) == 1.0, {k: v for k, v in repro.items() if v < 1}
    vals = {m: P[m].to_numpy(float) for m in need if m != OB}
    vals[OB] = U.value_p90.to_numpy(float)
    unc = R["uncertainty"]
    Dr = bootstrap(C, num, U, need, unc["draws"], unc["seed"], point_sums)
    Dr[OB] = vals[OB][:, None] + (Dr.pop("gl_p90") - P.gl_p90.to_numpy(float)[:, None])
    vals, Dr, shrink = gk_shrink(vals, Dr, U)
    comp, areas, pools = score(vals, U, R)
    comp_d, areas_d, _ = score(Dr, U, R, peer_vals=vals)
    O = U[KEY + ["group", "peer", "player_name", "team", "minutes"]].copy()
    O["composite"] = comp
    for k, v in areas.items():
        O[f"area::{k}"] = v
    O["n_areas"] = np.isfinite(np.stack([v for v in areas.values()])).sum(0)
    O["ovr_v2_pct"], O["ovr_v2"], O["ovr_v2_lo90"], O["ovr_v2_hi90"], O["n_peers"] = np.nan, np.nan, np.nan, np.nan, 0
    for (s, g), pidx in pools.items():
        idx = U.index[(U.season == s) & (U.group == g)].to_numpy()
        pc = comp[pidx]
        O.loc[idx, "n_peers"] = len(pidx)
        if len(pidx) < POOL_MIN:
            continue
        p = par.pctile(comp[idx], pc)
        Pd = par.pctile(comp_d[idx], pc)
        O.loc[idx, "ovr_v2_pct"] = p
        O.loc[idx, "ovr_v2"] = to_ovr(p)
        O.loc[idx, "ovr_v2_lo90"] = to_ovr(np.nanpercentile(Pd, 5, axis=1))
        O.loc[idx, "ovr_v2_hi90"] = to_ovr(np.nanpercentile(Pd, 95, axis=1))
    O["small_pool"] = O.n_peers < POOL_MIN
    for k in areas:                                                    # small pools: values only, no area scores either
        O.loc[O.small_pool, f"area::{k}"] = np.nan
    O.loc[O.small_pool, "composite"] = np.nan
    O["low_minutes"] = O.minutes < 900
    for c in ("ovr", "ovr_lo90", "ovr_hi90", "ovr_pct", "ovr_n_peers", "ovr_peer_season"):
        O[f"onball_{c}"] = U[c]
    O["value_p90"] = U.value_p90
    for m in GK_SHOT:
        for suf in ("raw", "raw_lo90", "raw_hi90", "shrink_factor"):
            O[f"{m}_{suf}"] = U[f"{m}_{suf}"].where(U.group == "GK")
    O.to_parquet(OUT / "ovr_v2.parquet", index=False)
    log(f"scored {int(O.ovr_v2.notna().sum())} units ({time.time() - t0:.0f}s)")
    # ---------------------------------------------------------------- checks (reported, not tuned)
    PV = pd.read_parquet(ROOT / "data" / "par_v2" / "par_v2.parquet", columns=KEY + ["PAR", "minutes"]).rename(columns={"minutes": "par_minutes"})
    Q = O.merge(PV, on=KEY, how="left")
    Q["PAR_p90"] = Q.PAR / Q.par_minutes * 90
    S25 = Q[(Q.season == "2025-26") & Q.peer]
    top10 = {g: d.sort_values(["ovr_v2", "composite"], ascending=False).head(10)[["player_id", "player_name", "team", "minutes", "ovr_v2", "ovr_v2_lo90",
                                                                                   "ovr_v2_hi90", "onball_ovr"]].to_dict("records")
             for g, d in S25.groupby("group")}
    named = []
    for lab, pid in NAMED:
        d = Q[(Q.season == "2025-26") & (Q.player_id == pid)].sort_values("minutes", ascending=False)
        if len(d):
            r = d.iloc[0]
            named.append({"name": r.player_name, "label": lab, "player_id": pid, "team": r.team, "group": r.group, "minutes": float(r.minutes),
                          "onball_ovr": r.onball_ovr, "ovr_v2": r.ovr_v2, "ovr_v2_lo90": r.ovr_v2_lo90, "ovr_v2_hi90": r.ovr_v2_hi90,
                          "areas": {k: (None if pd.isna(r[f"area::{k}"]) else float(r[f"area::{k}"])) for k in areas}})
    corr = [{"group": g, "n": int(len(d)), "ovr_v2_vs_par_p90": spearman(d.ovr_v2_pct, d.PAR_p90), "old_ovr_vs_par_p90": spearman(d.onball_ovr_pct, d.PAR_p90),
             "ovr_v2_vs_old_ovr": spearman(d.ovr_v2_pct, d.onball_ovr_pct)} for g, d in S25.groupby("group")]
    log("split-half reliability")
    rel = split_half(C, num, U, need, R, np.random.default_rng(unc["seed"] + 1))
    chk = {"label": R["label"], "settings_sha256": D["settings_sha256"], "season": "2025-26", "top10": top10, "named": named,
           "reliability": rel, "correlation_with_par_p90": corr, "gk_shrinkage": shrink.to_dict("records"),
           "reproduced_measures": {"n": len(repro), "all_exact": min(repro.values()) == 1.0}}
    (OUT / "checks.json").write_text(json.dumps(clean(chk), indent=1, ensure_ascii=False) + "\n",
                                     encoding="utf-8", newline="\n")
    summ = {"label": R["label"], "settings_sha256": D["settings_sha256"], "units": int(len(O)), "rated": int(O.ovr_v2.notna().sum()),
            "small_pool_units": int(O.small_pool.sum()), "pools": {f"{s}|{g}": int(len(p)) for (s, g), p in pools.items()},
            "draws": unc["draws"], "seed": unc["seed"], "runtime_s": round(time.time() - t0)}
    (OUT / "summary.json").write_text(json.dumps(clean(summ), indent=1) + "\n", encoding="utf-8", newline="\n")
    files = {f"data/ovr_v2/{n}": hashlib.sha256((OUT / n).read_bytes()).hexdigest() for n in ("ovr_v2.parquet", "checks.json", "summary.json")}
    (OUT / "output_hashes.json").write_text(json.dumps({"label": "OVR v2 outputs (app v4.2)", "files": files,
                                                        "manifest_sha256": hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()}, indent=1)
                                            + "\n", encoding="utf-8", newline="\n")
    log(f"done ({time.time() - t0:.0f}s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
