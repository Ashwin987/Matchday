"""OVR v3 (app v5): key measures on a game scale anchored to the position average. Rules: config/ovr_v3.json and config/key_measures_v1.json
(committed alone, before any value was computed).

    python src/ovr_v3.py            -> data/ovr_v3/ (ratings, reference statistics, checks, summary, output hashes)

Per key measure: z = (value - reference mean) / reference SD among the same group-season's regulars (900+ minutes; 2026-27 uses 2025-26
regulars), risk measures flipped; shrunk by z * r * m / (m + 900); composite = mean of the shrunk z's, rescaled so the reference regulars
have mean 0 and SD 1; OVR v3 = round(75 + 8 * c), clamped 55-97. Goalkeeper goals prevented: pooled over 2024-25 + 2025-26 where the keeper
has both, shrunk toward 0 by its noise, with its own pooled split-half reliability. 90% ranges from a match bootstrap through the same steps.
Uses src/ovr_v2.py's loader, measure builder and match bootstrap unchanged. Reads saved outputs only; writes only data/ovr_v3/.
"""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ovr_v2 as o2  # noqa: E402

ROOT = o2.ROOT
OUT = ROOT / "data" / "ovr_v3"
CFG, KCFG = ROOT / "config" / "ovr_v3.json", ROOT / "config" / "key_measures_v1.json"
ACFG = ROOT / "config" / "ovr_v3_amendment_1.json"                    # v5 amendment 1 (post-hoc): missing key measures are left out
AMEND = None                                                           # set in main() when the amendment file exists
KEY = o2.KEY
GROUPS = o2.GROUPS
DEV = o2.DEV
GP = "gk_goals_prevented_p90"
REF_OF = {"2024-25": "2024-25", "2025-26": "2025-26", "2026-27": "2025-26"}
NAMED = [("Saliba", 361822), ("Gabriel", 334087), ("van Dijk", 95408), ("Senesi", 328330), ("Guéhi", 374631), ("Humphreys", 467968),
         ("Rice", 332325), ("Wharton", 430774), ("Bruno", 123761), ("Saka", 367185), ("Haaland", 315227), ("Brobbey", 404568),
         ("R. Jiménez", 108186), ("Raya", 276366), ("Pickford", 110189), ("Roefs", 422814)]


def load_rules():
    out = []
    for f in (CFG, KCFG):
        d = json.loads(f.read_text(encoding="utf-8"))
        assert hashlib.sha256(o2.canon(d["rules"])).hexdigest() == d["settings_sha256"], f"{f.name} rules changed"
        out.append(d)
    assert out[0]["rules"]["key_measures"]["settings_sha256"] == out[1]["settings_sha256"]
    if ACFG.exists():
        a = json.loads(ACFG.read_text(encoding="utf-8"))
        assert hashlib.sha256(o2.canon(a["rules"])).hexdigest() == a["settings_sha256"], "amendment rules changed"
        assert a["rules"]["amends"]["settings_sha256"] == out[0]["settings_sha256"]
        out.append(a)
    return out


def to_ovr(c, R):
    s = R["scale"]
    x = s["centre"] + s["per_sd"] * np.asarray(c, float)
    return np.where(np.isfinite(x), np.clip(np.floor(x + 0.5), s["floor"], s["cap"]), np.nan)


def sb(r):
    return 2 * r / (1 + r) if np.isfinite(r) and r > 0 else 0.0


# ------------------------------------------------------------------------------------------------ goalkeeper goals prevented
def gk_pool(C, num, U, unc):
    """pooled 2024-25 + 2025-26 goals prevented per 90 for keepers with GK units in both seasons: point, draws, minutes; and the pooled reliability."""
    gk = U[(U.group == "GK") & U.season.isin(DEV)]
    both = gk.groupby("player_id").season.nunique()
    pids = both[both == 2].index
    rows = C.merge(gk[gk.player_id.isin(pids)][KEY], on=KEY)
    P = rows.copy()
    P["season"], P["team_id"] = "pool", -1
    P = P.sort_values(KEY + ["date", "match_id"]).reset_index(drop=True)
    UP = P[KEY].drop_duplicates().sort_values(KEY).reset_index(drop=True)
    sums = P.groupby(KEY)[num].sum(min_count=1).reindex(pd.MultiIndex.from_frame(UP[KEY]))
    point = o2.rates(sums, [GP])[GP].to_numpy(float)
    draws = o2.bootstrap(P, num, UP, [GP], unc["draws"], unc["seed"] + 7, sums)[GP]
    pool = pd.DataFrame({"player_id": UP.player_id.to_numpy(), "gp_pool": point, "gp_pool_minutes": sums.minutes.to_numpy(float)})
    # pooled split-half reliability: keepers with 900+ minutes in both seasons
    reg = gk[gk.minutes >= 900].groupby("player_id").season.nunique()
    rp = reg[reg == 2].index
    R = P[P.player_id.isin(rp)].copy()
    R["half"] = R.groupby("player_id").cumcount() % 2
    hv = []
    for h in (0, 1):
        S = R[R.half == h].groupby(KEY)[num].sum(min_count=1)
        hv.append(o2.rates(S, [GP])[GP])
    a, b = hv[0].align(hv[1], join="inner")
    ok = np.isfinite(a.to_numpy()) & np.isfinite(b.to_numpy())
    r = float(np.corrcoef(a.to_numpy()[ok], b.to_numpy()[ok])[0, 1]) if ok.sum() > 2 else np.nan
    return pool, draws, {"n_keepers": int(ok.sum()), "r_halves": r, "reliability": sb(r)}


# ------------------------------------------------------------------------------------------------ scoring
def ref_stats(vals: dict, U: pd.DataFrame, K: dict) -> dict:
    """per (season, group): measure mean / SD among that season's regulars."""
    st = {}
    for s in ("2024-25", "2025-26"):
        for g in GROUPS:
            reg = ((U.season == s) & (U.group == g) & U.peer).to_numpy()
            st[(s, g)] = {m["metric"]: (float(np.nanmean(vals[m["metric"]][reg])), float(np.nanstd(vals[m["metric"]][reg], ddof=1)), int(np.isfinite(vals[m["metric"]][reg]).sum()))
                          for m in K[g]}
    return st


def shrunk_z(vals: dict, U: pd.DataFrame, K: dict, st: dict, rel: dict, mins: dict, k: float) -> dict:
    """measure -> shrunk z per unit (same shape as vals[m]); NaN values contribute 0 (amendment 1: NaN values stay NaN = left out)."""
    out = {}
    for g in GROUPS:
        gi = (U.group == g).to_numpy()
        for m in K[g]:
            key = m["metric"]
            x = vals[key]
            z = np.zeros(x.shape)
            for s in ("2024-25", "2025-26", "2026-27"):
                idx = gi & (U.season == s).to_numpy()
                mu, sd, _ = st[(REF_OF[s], g)][key]
                if not (np.isfinite(sd) and sd > 0):
                    continue
                zz = (x[idx] - mu) / sd
                if m["role"] == "risk":
                    zz = -zz
                mm = mins[key][idx] if key in mins else U.minutes.to_numpy(float)[idx]
                f = rel[(g, key)] * mm / (mm + k)
                zz = zz * (f if zz.ndim == 1 else f[:, None])
                z[idx] = zz if AMEND is not None else np.where(np.isfinite(zz), zz, 0.0)
            out.setdefault(g, {})[key] = z
    return out


def composite(zs: dict, U: pd.DataFrame, K: dict, shape) -> np.ndarray:
    comp = np.full(shape, np.nan)
    for g in GROUPS:
        gi = (U.group == g).to_numpy()
        Z = np.stack([zs[g][m["metric"]][gi] for m in K[g]])
        if AMEND is None:
            comp[gi] = np.mean(Z, axis=0)
        else:                                                          # amendment 1: mean over the measures he has; >= min_key_measures
            n = np.isfinite(Z).sum(axis=0)
            with np.errstate(invalid="ignore"):
                c = np.nansum(Z, axis=0) / np.where(n > 0, n, 1)
            comp[gi] = np.where(n >= AMEND["min_key_measures"], c, np.nan)
    return comp


def n_available(zs: dict, U: pd.DataFrame, K: dict) -> np.ndarray:
    n = np.zeros(len(U), int)
    for g in GROUPS:
        gi = (U.group == g).to_numpy()
        n[gi] = np.isfinite(np.stack([zs[g][m["metric"]][gi] for m in K[g]])).sum(axis=0)
    return n


def rescale(comp: np.ndarray, U: pd.DataFrame, cref: dict | None = None):
    if cref is None:
        cref = {}
        for s in ("2024-25", "2025-26"):
            for g in GROUPS:
                reg = ((U.season == s) & (U.group == g) & U.peer).to_numpy()
                c = comp[reg] if comp.ndim == 1 else comp[reg, 0]
                c = c[np.isfinite(c)]                                  # amendment 1: regulars without enough measures are left out
                cref[(s, g)] = (float(np.mean(c)), float(np.std(c, ddof=1)))
    out = np.full(comp.shape, np.nan)
    for (s, g) in [(s, g) for s in ("2024-25", "2025-26", "2026-27") for g in GROUPS]:
        idx = ((U.season == s) & (U.group == g)).to_numpy()
        mu, sd = cref[(REF_OF[s], g)]
        out[idx] = (comp[idx] - mu) / sd
    return out, cref


def main() -> int:
    t0 = time.time()
    global AMEND
    L = load_rules()
    D, KD = L[0], L[1]
    AD = L[2] if len(L) > 2 else None
    AMEND = AD["rules"] if AD else None
    R, KR = D["rules"], KD["rules"]
    K = KR["groups"]
    need = sorted({m["metric"] for g in K.values() for m in g})
    kmin = R["shrinkage"]["k_minutes"]
    unc = R["uncertainty"]
    OUT.mkdir(parents=True, exist_ok=True)
    C, num, U = o2.load()
    o2.log(f"units {len(U)}, match rows {len(C)}, key measures {len(need)}")
    point_sums = C.groupby(KEY)[num].sum(min_count=1).reindex(pd.MultiIndex.from_frame(U[KEY]))
    P = o2.rates(point_sums, need)
    UM = pd.read_parquet(ROOT / "data" / "positions" / "unit_metrics_v31.parquet").set_index(KEY).reindex(P.index)
    PS = pd.read_parquet(ROOT / "data" / "positions_v2_1" / "player_season_metrics.parquet").set_index(KEY).reindex(P.index)
    for m in need:                                                     # exact where a saved value exists
        ref = UM[m] if m in UM else PS[m]
        ok = ref.notna()
        assert np.isclose(P[m][ok], ref[ok], rtol=1e-6, atol=1e-9).all(), m
    vals = {m: P[m].to_numpy(float) for m in need}
    Dr = o2.bootstrap(C, num, U, need, unc["draws"], unc["seed"], point_sums)
    Dr.pop("gl_p90", None)
    # ---- goalkeeper goals prevented: pool, shrink, pooled reliability
    pool, pool_draws, gprel = gk_pool(C, num, U, unc)
    o2.log(f"goals prevented pooled for {len(pool)} keepers; pooled reliability {gprel['reliability']:.3f} (r halves {gprel['r_halves']:.3f})")
    pmap = pool.set_index("player_id")
    gp_raw, gp_draw = vals[GP].copy(), Dr[GP].copy()
    gp_min = U.minutes.to_numpy(float).copy()
    pooled = (U.group == "GK").to_numpy() & U.season.isin(DEV).to_numpy() & U.player_id.isin(pmap.index).to_numpy()
    prow = {pid: i for i, pid in enumerate(pool.player_id)}
    for i in np.where(pooled)[0]:
        j = prow[int(U.player_id.iat[i])]
        gp_raw[i], gp_draw[i], gp_min[i] = pool.gp_pool.iat[j], pool_draws[j], pool.gp_pool_minutes.iat[j]
    se2 = np.nanvar(gp_draw, axis=1, ddof=1)
    fac = np.zeros(len(U))
    shrink_info = []
    for s in ("2024-25", "2025-26", "2026-27"):
        idx = ((U.group == "GK") & (U.season == s)).to_numpy()
        reg = idx & U.peer.to_numpy() & np.isfinite(gp_raw) & np.isfinite(se2)
        tau2 = max(0.0, float(np.var(gp_raw[reg], ddof=1)) - float(np.mean(se2[reg]))) if reg.sum() > 2 else 0.0
        fac[idx] = tau2 / (tau2 + se2[idx]) if tau2 > 0 else 0.0
        shrink_info.append({"season": s, "tau2": tau2, "mean_se2": float(np.mean(se2[reg])) if reg.sum() else None, "n_regulars": int(reg.sum())})
    fac = np.where(np.isfinite(fac), fac, 0.0)
    vals[GP] = gp_raw * fac
    Dr[GP] = gp_draw * fac[:, None]
    o2.log(f"goals prevented shrinkage: {shrink_info}")
    # ---- scoring
    rel = {(g, m["metric"]): (gprel["reliability"] if m["metric"] == GP else float(m["reliability"])) for g in GROUPS for m in K[g]}
    mins = {GP: gp_min}
    st = ref_stats(vals, U, K)
    zs = shrunk_z(vals, U, K, st, rel, mins, kmin)
    comp = composite(zs, U, K, (len(U),))
    cstar, cref = rescale(comp, U)
    ovr = to_ovr(cstar, R)
    zs_d = shrunk_z(Dr, U, K, st, rel, mins, kmin)
    comp_d = composite(zs_d, U, K, (len(U), unc["draws"]))
    cstar_d, _ = rescale(comp_d, U, cref)
    ovr_d = to_ovr(cstar_d, R)
    O = U[KEY + ["group", "peer", "player_name", "team", "minutes"]].copy()
    O["composite"], O["c_star"], O["ovr_v3"] = comp, cstar, ovr
    O["n_key"] = n_available(zs, U, K) if AMEND is not None else np.array([len(K[g]) for g in U.group])
    O["n_key_total"] = [len(K[g]) for g in U.group]
    O["amendment"] = "amendment 1" if AMEND is not None else "none"
    O["ovr_v3_lo90"] = to_ovr(np.nanpercentile(cstar_d, 5, axis=1), R)
    O["ovr_v3_hi90"] = to_ovr(np.nanpercentile(cstar_d, 95, axis=1), R)
    O["ovr_v3_draw_sd"] = np.nanstd(ovr_d, axis=1)
    sdc = np.array([cref[(REF_OF[s], g)][1] for s, g in zip(U.season, U.group)])
    for m in need:
        x = vals[m]
        O[f"val::{m}"] = np.where(U.group.isin([g for g in GROUPS if any(k["metric"] == m for k in K[g])]), x, np.nan)
    for g in GROUPS:
        gi = (U.group == g).to_numpy()
        n = len(K[g])
        for i, m in enumerate(K[g]):
            O.loc[gi, f"k{i}::metric"] = m["metric"]
            O.loc[gi, f"k{i}::value"] = vals[m["metric"]][gi]
            O.loc[gi, f"k{i}::z_shrunk"] = zs[g][m["metric"]][gi]
            nn = O.loc[gi, "n_key"].to_numpy(float) if AMEND is not None else n
            O.loc[gi, f"k{i}::points"] = R["scale"]["per_sd"] * zs[g][m["metric"]][gi] / nn / sdc[gi]
            mu = np.array([st[(REF_OF[s], g)][m["metric"]][0] for s in U.season[gi]])
            sd = np.array([st[(REF_OF[s], g)][m["metric"]][1] for s in U.season[gi]])
            O.loc[gi, f"k{i}::ref_mean"], O.loc[gi, f"k{i}::ref_sd"] = mu, sd
            zraw = (vals[m["metric"]][gi] - mu) / sd
            O.loc[gi, f"k{i}::z"] = -zraw if m["role"] == "risk" else zraw
            mm = gp_min[gi] if m["metric"] == GP else U.minutes.to_numpy(float)[gi]
            O.loc[gi, f"k{i}::shrink"] = rel[(g, m["metric"])] * mm / (mm + kmin)
            O.loc[gi, f"k{i}::lo90"] = np.nanpercentile(Dr[m["metric"]][gi], 5, axis=1)
            O.loc[gi, f"k{i}::hi90"] = np.nanpercentile(Dr[m["metric"]][gi], 95, axis=1)
    O["gp_raw_season"] = np.where(U.group == "GK", P[GP].to_numpy(float), np.nan)
    O["gp_pooled"] = np.where(pooled, gp_raw, np.nan)
    O["gp_minutes"] = np.where(U.group == "GK", gp_min, np.nan)
    O["gp_shrink_factor"] = np.where(U.group == "GK", fac, np.nan)
    O["gp_lo90"] = np.where(U.group == "GK", np.nanpercentile(gp_draw, 5, axis=1), np.nan)
    O["gp_hi90"] = np.where(U.group == "GK", np.nanpercentile(gp_draw, 95, axis=1), np.nan)
    npx = P["npxg_p90"].to_numpy(float)
    O["npxg_goals_season"] = np.where(np.isfinite(npx), np.floor(npx * 34 + 0.5), np.nan)
    O["onball_ovr"], O["value_p90"] = U.ovr, U.value_p90
    A1 = pd.read_parquet(ROOT / "data" / "ovr_v2_amend1" / "ovr_amend1.parquet")[KEY + ["ovr_final", "ovr_final_lo90", "ovr_final_hi90"]]
    O = O.merge(A1.rename(columns={"ovr_final": "ovr_v2", "ovr_final_lo90": "ovr_v2_lo90", "ovr_final_hi90": "ovr_v2_hi90"}), on=KEY, how="left",
                validate="one_to_one")
    O.to_parquet(OUT / "ovr_v3.parquet", index=False)
    refj = {"measures": {f"{s}|{g}": {m: {"mean": v[0], "sd": v[1], "n": v[2]} for m, v in d.items()} for (s, g), d in st.items()},
            "composite": {f"{s}|{g}": {"mean": v[0], "sd": v[1]} for (s, g), v in cref.items()},
            "reliability": {f"{g}|{m}": v for (g, m), v in rel.items()},
            "striker_goals_average": {s: float(np.floor(np.nanmean(npx[((U.season == s) & (U.group == "ST") & U.peer).to_numpy()]) * 34 + 0.5))
                                      for s in ("2024-25", "2025-26")},
            "gk_goals_prevented": {"pooled_reliability": gprel, "shrinkage": shrink_info, "n_pooled_keepers": int(len(pool))},
            "reference_of": REF_OF}
    (OUT / "reference.json").write_text(json.dumps(o2.clean(refj), indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    o2.log(f"scored {int(np.isfinite(ovr).sum())} units ({time.time() - t0:.0f}s)")
    # ---------------------------------------------------------------- checks (reported, not tuned)
    PV = pd.read_parquet(ROOT / "data" / "par_v2" / "par_v2.parquet", columns=KEY + ["PAR", "minutes"]).rename(columns={"minutes": "par_minutes"})
    Q = O.merge(PV, on=KEY, how="left")
    Q["PAR_p90"] = Q.PAR / Q.par_minutes * 90
    regs = Q[Q.peer]
    dist = [{"season": s, "group": g, "n": int(len(d)), "mean": float(d.ovr_v3.mean()), "sd": float(d.ovr_v3.std(ddof=1)),
             "min": float(d.ovr_v3.min()), "max": float(d.ovr_v3.max())} for (s, g), d in regs.groupby(["season", "group"])]
    S25 = regs[regs.season == "2025-26"]
    cols = ["player_id", "player_name", "team", "minutes", "ovr_v3", "ovr_v3_lo90", "ovr_v3_hi90", "ovr_v2"]
    top10 = {g: d.sort_values(["ovr_v3", "c_star"], ascending=False).head(10)[cols].to_dict("records") for g, d in S25.groupby("group")}
    low5 = {g: d.sort_values(["ovr_v3", "c_star"], ascending=True).head(5)[cols].to_dict("records") for g, d in S25.groupby("group")}
    named = []
    for lab, pid in NAMED:
        for _, r in Q[(Q.season == "2025-26") & (Q.player_id == pid)].sort_values("minutes", ascending=False).iterrows():
            named.append({"label": lab, "name": r.player_name, "player_id": pid, "team": r.team, "group": r.group, "minutes": float(r.minutes),
                          "ovr_v2": r.ovr_v2, "ovr_v2_lo90": r.ovr_v2_lo90, "ovr_v2_hi90": r.ovr_v2_hi90,
                          "ovr_v3": r.ovr_v3, "ovr_v3_lo90": r.ovr_v3_lo90, "ovr_v3_hi90": r.ovr_v3_hi90})
    corr = [{"group": g, "n": int(len(d)), "ovr_v3_vs_par_p90": o2.spearman(d.c_star, d.PAR_p90)} for g, d in S25.groupby("group")]
    o2.log("split-half reliability")
    rel_sh = split_half(C, num, U, K, rel, kmin, fac)
    chk = {"label": R["label"], "settings_sha256": D["settings_sha256"], "key_measures_sha256": KD["settings_sha256"], "season": "2025-26",
           "distribution_regulars": dist, "top10": top10, "lowest5_regulars": low5, "named": named, "reliability": rel_sh,
           "correlation_with_par_p90": corr, "gk_goals_prevented": refj["gk_goals_prevented"]}
    if AMEND is not None:                                              # amendment 1: who is affected
        aff = O[O.n_key < O.n_key_total]
        chk["amendment_1"] = {"settings_sha256": AD["settings_sha256"], "min_key_measures": AMEND["min_key_measures"],
                              "units_below_full": int(len(aff)), "units_no_rating": int(O.ovr_v3.isna().sum()),
                              "regulars_affected": [{"season": r.season, "player_id": int(r.player_id), "team_id": int(r.team_id), "name": r.player_name,
                                                     "team": r.team, "group": r.group, "minutes": float(r.minutes), "n_key": int(r.n_key),
                                                     "n_key_total": int(r.n_key_total), "ovr_v3": r.ovr_v3, "ovr_v3_lo90": r.ovr_v3_lo90,
                                                     "ovr_v3_hi90": r.ovr_v3_hi90} for r in aff[aff.peer].itertuples()]}
    (OUT / "checks.json").write_text(json.dumps(o2.clean(chk), indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    summ = {"label": R["label"], "settings_sha256": D["settings_sha256"], "amendment_1_sha256": AD["settings_sha256"] if AD else None,
            "units": int(len(O)), "rated": int(np.isfinite(ovr).sum()),
            "draws": unc["draws"], "seed": unc["seed"], "runtime_s": round(time.time() - t0)}
    (OUT / "summary.json").write_text(json.dumps(o2.clean(summ), indent=1) + "\n", encoding="utf-8", newline="\n")
    files = {f"data/ovr_v3/{n}": hashlib.sha256((OUT / n).read_bytes()).hexdigest() for n in ("ovr_v3.parquet", "reference.json", "checks.json", "summary.json")}
    (OUT / "output_hashes.json").write_text(json.dumps({"label": "OVR v3 outputs (app v5)", "files": files,
                                                        "manifest_sha256": hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()}, indent=1)
                                            + "\n", encoding="utf-8", newline="\n")
    o2.log(f"done ({time.time() - t0:.0f}s)")
    return 0


def split_half(C, num, U, K, rel, kmin, fac) -> list:
    """as OVR v2: 2024-25 and 2025-26 units with 1,800+ minutes, alternating matches; each half scored against that half's units."""
    need = sorted({m["metric"] for g in K.values() for m in g})
    d = C[C.season.isin(DEV)].copy()
    d["half"] = d.groupby(KEY).cumcount() % 2
    keep = U[U.season.isin(DEV) & (U.minutes >= 2 * 900)].copy().reset_index(drop=True)
    kk = pd.MultiIndex.from_frame(keep[KEY])
    f = pd.Series(fac, index=pd.MultiIndex.from_frame(U[KEY])).reindex(kk).to_numpy(float)
    scored = []
    for h in (0, 1):
        S = d[d.half == h].groupby(KEY)[num].sum(min_count=1)
        H = o2.rates(S, need).reindex(kk)
        vals = {m: H[m].to_numpy(float) for m in need}
        vals[GP] = vals[GP] * f
        Uh = keep.copy()
        Uh["peer"] = True
        Uh["minutes"] = S.minutes.reindex(kk).to_numpy(float)
        st = ref_stats(vals, Uh, K)
        zs = shrunk_z(vals, Uh, K, st, rel, {}, kmin)
        comp = composite(zs, Uh, K, (len(Uh),))
        cs, _ = rescale(comp, Uh)
        scored.append(cs)
    res = []
    for g in GROUPS:
        m = (keep.group == g).to_numpy()
        a, b = scored[0][m], scored[1][m]
        ok = np.isfinite(a) & np.isfinite(b)
        r = float(np.corrcoef(a[ok], b[ok])[0, 1]) if ok.sum() > 2 else np.nan
        res.append({"group": g, "n": int(ok.sum()), "r_halves": r, "reliability": sb(r)})
    return res


if __name__ == "__main__":
    sys.exit(main())
