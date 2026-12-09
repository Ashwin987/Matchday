"""OVR v2 amendment 1 (app v4.3, post-hoc): context-free defending, aerial, claiming and pressing measures, adopted per group only if it
passes the acceptance rule. Rules: config/ovr_v2_amendment_1.json (committed alone, before any amendment value was computed).

    python src/ovr_v2_amend1.py     -> data/ovr_v2_amend1/ (ratings, checks, summary, output hashes)

Uses src/ovr_v2.py's own functions unchanged (measures from summed match counts, scoring, match bootstrap with the same seed, goalkeeper
shrinkage, split-half reliability), so OVR v2 and amendment 1 differ only in the areas' measures. OVR v2 is recomputed in the same run and
must equal data/ovr_v2/ovr_v2.parquet and the reliabilities in data/ovr_v2/checks.json. Acceptance per group (config "acceptance"):
amendment reliability >= 0.60 and not more than 0.05 below OVR v2's; otherwise the group keeps OVR v2. Writes only data/ovr_v2_amend1/.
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
import par  # noqa: E402

ROOT = o2.ROOT
CFG = ROOT / "config" / "ovr_v2_amendment_1.json"
OUT = ROOT / "data" / "ovr_v2_amend1"
KEY = o2.KEY
NAMED = [("Saliba", 361822), ("Gabriel", 334087), ("van Dijk", 95408), ("Senesi", 328330), ("Humphreys", 467968), ("Guéhi", 374631),
         ("Fofana", 373946), ("Rice", 332325), ("Wharton", 430774), ("Haaland", 315227), ("R. Jiménez", 108186), ("Igor Jesus", 397497),
         ("Raya", 276366)]


def amendment() -> dict:
    d = json.loads(CFG.read_text(encoding="utf-8"))
    assert hashlib.sha256(o2.canon(d["rules"])).hexdigest() == d["settings_sha256"], "config/ovr_v2_amendment_1.json rules changed"
    return d


def rated(U, comp, comp_d, pools, name: str) -> pd.DataFrame:
    O = pd.DataFrame(index=U.index)
    for c in ("pct", "", "lo90", "hi90"):
        O[f"{name}_{c}".rstrip("_")] = np.nan
    for (s, g), pidx in pools.items():
        if len(pidx) < o2.POOL_MIN:
            continue
        idx = U.index[(U.season == s) & (U.group == g)].to_numpy()
        p = par.pctile(comp[idx], comp[pidx])
        Pd = par.pctile(comp_d[idx], comp[pidx])
        O.loc[idx, f"{name}_pct"] = p
        O.loc[idx, name] = o2.to_ovr(p)
        O.loc[idx, f"{name}_lo90"] = o2.to_ovr(np.nanpercentile(Pd, 5, axis=1))
        O.loc[idx, f"{name}_hi90"] = o2.to_ovr(np.nanpercentile(Pd, 95, axis=1))
    return O


def main() -> int:
    t0 = time.time()
    D2, D1 = o2.rules(), amendment()
    R2, R1 = D2["rules"], D1["rules"]
    assert R1["amends"]["settings_sha256"] == D2["settings_sha256"]
    A = R1["acceptance"]
    need = o2.measures(R2)                                             # amendment measures are a subset of OVR v2's (no measure added)
    assert set(o2.measures(R1)) <= set(need)
    for g in o2.GROUPS:                                                # weights unchanged
        assert [(a["key"], a["weight"]) for a in R1["groups"][g]["areas"]] == [(a["key"], a["weight"]) for a in R2["groups"][g]["areas"]]
    OUT.mkdir(parents=True, exist_ok=True)
    C, num, U = o2.load()
    o2.log(f"units {len(U)}, match rows {len(C)}")
    point_sums = C.groupby(KEY)[num].sum(min_count=1).reindex(pd.MultiIndex.from_frame(U[KEY]))
    P = o2.rates(point_sums, need)
    vals = {m: P[m].to_numpy(float) for m in need if m != o2.OB}
    vals[o2.OB] = U.value_p90.to_numpy(float)
    unc = R2["uncertainty"]
    assert R1["uncertainty"] == unc
    Dr = o2.bootstrap(C, num, U, need, unc["draws"], unc["seed"], point_sums)
    Dr[o2.OB] = vals[o2.OB][:, None] + (Dr.pop("gl_p90") - P.gl_p90.to_numpy(float)[:, None])
    vals, Dr, _ = o2.gk_shrink(vals, Dr, U)
    out = {}
    for name, R in (("ovr_v2", R2), ("ovr_a1", R1)):
        comp, areas, pools = o2.score(vals, U, R)
        comp_d, _, _ = o2.score(Dr, U, R, peer_vals=vals)
        out[name] = (comp, areas, pools, rated(U, comp, comp_d, pools, name))
    # OVR v2 recomputed here must equal the saved OVR v2
    V2 = pd.read_parquet(o2.OUT / "ovr_v2.parquet")
    assert (V2[KEY].to_numpy() == U[KEY].to_numpy()).all()
    for c in ("ovr_v2", "ovr_v2_lo90", "ovr_v2_hi90", "ovr_v2_pct"):
        assert np.allclose(V2[c].to_numpy(float), out["ovr_v2"][3][c].to_numpy(float), equal_nan=True), c
    o2.log("OVR v2 reproduced exactly")
    O = V2.copy()
    comp1, areas1, pools, R1o = out["ovr_a1"]
    O["composite_a1"] = comp1
    for k, v in areas1.items():
        O[f"area_a1::{k}"] = v
    for c in R1o.columns:
        O[c] = R1o[c]
    small = O.small_pool.to_numpy()
    O.loc[small, [c for c in O.columns if c.startswith("area_a1::")] + ["composite_a1"]] = np.nan
    # ---------------------------------------------------------------- reliability and acceptance (mechanical, per group)
    o2.log("split-half reliability (OVR v2 and amendment 1)")
    U2 = U.copy()                                                      # gk_shrink wrote the shrink factors onto U
    rel2 = o2.split_half(C, num, U2, need, R2, np.random.default_rng(unc["seed"] + 1))
    rel1 = o2.split_half(C, num, U2, need, R1, np.random.default_rng(unc["seed"] + 1))
    saved = {r["group"]: r for r in json.loads((o2.OUT / "checks.json").read_text(encoding="utf-8"))["reliability"]}
    for r in rel2:
        assert np.isclose(r["ovr_v2_reliability"], saved[r["group"]]["ovr_v2_reliability"]), r["group"]
    decision = {}
    for r2, r1 in zip(rel2, rel1):
        g = r2["group"]
        a, b = r1["ovr_v2_reliability"], r2["ovr_v2_reliability"]
        ok = bool(np.isfinite(a) and a >= A["min_reliability"] and a >= b - A["max_drop_vs_v2"])
        a_txt = f"{a:.2f}" if np.isfinite(a) else f"not estimable (split-half r {r1['ovr_v2_r']:.2f}, not above 0)"
        why = (f"amendment reliability {a_txt} vs OVR v2 {b:.2f}: " +
               ("passes (>= 0.60 and not more than 0.05 below OVR v2)" if ok else
                "fails (" + " and ".join(x for x, bad in (("below 0.60", not a >= A["min_reliability"]),
                                                          ("more than 0.05 below OVR v2", not a >= b - A["max_drop_vs_v2"])) if bad) + ")"))
        decision[g] = {"group": g, "adopt": ok, "version": "amendment 1" if ok else "OVR v2", "reason": why,
                       "reliability_v2": b, "reliability_v2_lo90": r2["ovr_v2_reliability_lo90"], "reliability_v2_hi90": r2["ovr_v2_reliability_hi90"],
                       "reliability_a1": a, "reliability_a1_lo90": r1["ovr_v2_reliability_lo90"], "reliability_a1_hi90": r1["ovr_v2_reliability_hi90"],
                       "r_v2": r2["ovr_v2_r"], "r_a1": r1["ovr_v2_r"], "n": r1["ovr_v2_n"]}
    adopt = O.group.map(lambda g: decision[g]["adopt"]).to_numpy()
    O["version"] = np.where(adopt, "amendment 1", "OVR v2")
    for c in ("", "_lo90", "_hi90", "_pct"):
        O[f"ovr_final{c}"] = np.where(adopt, O[f"ovr_a1{c}"], O[f"ovr_v2{c}"])
    O.to_parquet(OUT / "ovr_amend1.parquet", index=False)
    # ---------------------------------------------------------------- checks (reported, not tuned)
    PV = pd.read_parquet(ROOT / "data" / "par_v2" / "par_v2.parquet", columns=KEY + ["PAR", "minutes"]).rename(columns={"minutes": "par_minutes"})
    Q = O.merge(PV, on=KEY, how="left")
    Q["PAR_p90"] = Q.PAR / Q.par_minutes * 90
    S25 = Q[(Q.season == "2025-26") & Q.peer]
    for g, d in S25.groupby("group"):
        decision[g].update({"n_par": int(len(d)), "par_corr_v2": o2.spearman(d.ovr_v2_pct, d.PAR_p90), "par_corr_a1": o2.spearman(d.ovr_a1_pct, d.PAR_p90),
                            "par_corr_final": o2.spearman(d.ovr_final_pct, d.PAR_p90)})
    cols = ["player_id", "player_name", "team", "minutes", "ovr_a1", "ovr_a1_lo90", "ovr_a1_hi90", "ovr_v2", "onball_ovr"]
    top10 = {g: d.sort_values(["ovr_a1", "composite_a1"], ascending=False).head(10)[cols].to_dict("records")
             for g, d in S25.groupby("group") if decision[g]["adopt"]}
    named = []
    for lab, pid in NAMED:
        for _, r in Q[(Q.season == "2025-26") & (Q.player_id == pid)].sort_values("minutes", ascending=False).iterrows():
            named.append({"label": lab, "name": r.player_name, "player_id": pid, "team": r.team, "group": r.group, "minutes": float(r.minutes),
                          "onball_ovr": r.onball_ovr, "ovr_v2": r.ovr_v2, "ovr_v2_lo90": r.ovr_v2_lo90, "ovr_v2_hi90": r.ovr_v2_hi90,
                          "ovr_a1": r.ovr_a1, "ovr_a1_lo90": r.ovr_a1_lo90, "ovr_a1_hi90": r.ovr_a1_hi90, "version": r.version,
                          "ovr_final": r.ovr_final})
    chk = {"label": R1["label"], "post_hoc": True, "settings_sha256": D1["settings_sha256"], "amends_settings_sha256": D2["settings_sha256"],
           "season": "2025-26", "acceptance": A["rule"], "decision": [decision[g] for g in o2.GROUPS], "top10_adopted": top10, "named": named,
           "v2_reproduced": True}
    (OUT / "checks.json").write_text(json.dumps(o2.clean(chk), indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    summ = {"label": R1["label"], "settings_sha256": D1["settings_sha256"], "units": int(len(O)), "rated": int(O.ovr_final.notna().sum()),
            "adopted": [g for g in o2.GROUPS if decision[g]["adopt"]], "kept_v2": [g for g in o2.GROUPS if not decision[g]["adopt"]],
            "draws": unc["draws"], "seed": unc["seed"], "runtime_s": round(time.time() - t0)}
    (OUT / "summary.json").write_text(json.dumps(o2.clean(summ), indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    files = {f"data/ovr_v2_amend1/{n}": hashlib.sha256((OUT / n).read_bytes()).hexdigest() for n in ("ovr_amend1.parquet", "checks.json", "summary.json")}
    (OUT / "output_hashes.json").write_text(json.dumps({"label": "OVR v2 amendment 1 outputs (app v4.3)", "files": files,
                                                        "manifest_sha256": hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()}, indent=1)
                                            + "\n", encoding="utf-8", newline="\n")
    o2.log(f"done ({time.time() - t0:.0f}s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
