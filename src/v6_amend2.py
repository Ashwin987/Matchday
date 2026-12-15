"""v6 amendment 2 (post-hoc; config/v6_amendment_2.json, committed before any value here was computed).

    python src/v6_amend2.py pressure     proportional (Poisson, offset log minutes) refit of the three measures that passed
    python src/v6_amend2.py style        style measures per unit and per unit-match (pv-v1.1 action table + event data)
    python src/v6_amend2.py fit          style-shape tactic fit (correlation with the role template's z-profile) + sanity report
    python src/v6_amend2.py all

The registered v6 outputs (data/v6/pressure_tests.json, pressure_slopes.parquet, tactic_fit.parquet, ...) are read, never written.
Development seasons (2024-25, 2025-26) pooled for every test and reference; 2026-27 rounds 1-10 are scored descriptively.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v6_common as c  # noqa: E402

ROOT = c.ROOT
OUT = c.OUT
CFG = ROOT / "config" / "v6_amendment_2.json"
TACTICS = ["HIGH_PRESS_433", "LOW_BLOCK_541", "COUNTER_442"]
SANITY = ["Haaland", "Saka", "Rice", "Wharton", "Bruno Fernandes", "Saliba", "Senesi", "Xhaka", "Andersen"]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def amendment() -> dict:
    d = json.loads(CFG.read_text(encoding="utf-8"))
    got = hashlib.sha256(c.canon(d["amendment"])).hexdigest()
    if got != d["settings_sha256"]:
        raise SystemExit(f"config/v6_amendment_2.json hash mismatch: {got}")
    return d["amendment"]


def prov(stage: str) -> dict:
    p = c.provenance(f"src/v6_amend2.py {stage}", data="development seasons pooled (2024-25, 2025-26); 2026-27 rounds 1-10 descriptive")
    p["amendment_2_sha256"] = json.loads(CFG.read_text(encoding="utf-8"))["settings_sha256"]
    return p


# ================================================================================================ pressure (proportional)
def pressure_cells():
    """Exactly the registered cells and scales (src/v6_pressure.py stage_pressure)."""
    import v6_pressure as vp
    G = pd.read_parquet(OUT / "player_minutes.parquet")
    G = G[G.season.isin(c.DEV)]
    U = vp.units()
    att = U[U.group.isin(vp.GROUPS) & U.season.isin(c.DEV)].groupby("player_id").minutes.sum()
    G = G[G.player_id.isin(set(att[att >= 900].index))]
    C = vp.cells(G)
    C = C.merge(c.matches()[["match_id", "date"]], on="match_id", how="left")
    C["half"] = c.odd_even(C, "player_id")
    mu_p = float(np.average(C.lev, weights=C.mins))
    sd_p = float(np.sqrt(np.average((C.lev - mu_p) ** 2, weights=C.mins)))
    mu_o, sd_o = float(C.elo_opp.mean()), float(C.elo_opp.std())
    return C, (mu_p, sd_p, mu_o, sd_o), vp


def fit_prop(C, meas, sc, vp, start=None):
    X, Z, _ = vp.design(C, *sc)
    y = C[meas].to_numpy(float)
    off = np.log(C.mins.to_numpy(float))
    full = c.poisson_glmm(y, X, Z, C.player_id.values, off, start=start)
    ri = c.poisson_glmm(y, X, Z[:, :1], C.player_id.values, off)
    lr = max(2 * (full["llf"] - ri["llf"]), 0.0)
    return full, ri, lr, c.p_boundary(lr, 2)


def stage_pressure() -> None:
    A = amendment()["PRESSURE_PROPORTIONAL"]
    T = c.load("pressure_tests.json")
    C, sc, vp = pressure_cells()
    assert len(C) == T["n_cells"] and C.player_id.nunique() == T["n_players"], "cells differ from the registered fit"
    for m in A["measures"]:
        assert np.allclose(C[m], np.round(C[m])), f"{m} is not a count"
    log("cells", len(C), "players", C.player_id.nunique())
    res, slopes = {}, []
    for m in A["measures"]:
        full, ri, lr, p = fit_prop(C, m, sc, vp)
        log(m, "full", np.sqrt(np.diag(full["Sigma"])).round(4), "corr", full["correlation"], "p", p)
        hs = []
        for h in (0, 1):
            fh, _, _, _ = fit_prop(C[C.half == h], m, sc, vp, start=full["theta"])
            hs.append(pd.Series(fh["U"][:, 1], index=fh["levels"]))
        j = pd.concat(hs, axis=1, keys=["a", "b"]).dropna()
        rel = c.spearman_brown(j.a, j.b)
        corr = full["correlation"]
        var_ok, rel_ok = bool(p < 0.05), bool(rel["reliability"] >= 0.4)
        corr_ok = corr is not None and -0.7 <= corr <= 0.7
        shown = var_ok and rel_ok and corr_ok
        bl = pd.DataFrame({"player_id": full["levels"].astype("int64"), "slope": full["U"][:, 1], "slope_sd": full["U_sd"][:, 1]})
        bl["slope_lo"], bl["slope_hi"] = bl.slope - 1.645 * bl.slope_sd, bl.slope + 1.645 * bl.slope_sd
        bl["measure"] = m
        bl["above_league"] = bl.slope_lo > 0
        bl["performs_under_pressure"] = shown & bl.above_league
        slopes.append(bl)
        reg = T["tests"][m]
        res[m] = {"registered": {"verdict": reg["verdict"], "p": reg["p"], "reliability": reg["slope_reliability"]["reliability"],
                                 "intercept_slope_correlation": reg["intercept_slope_correlation"], "n_performers": reg["n_performers"]},
                  "proportional": {"league_effect_log_per_sd": float(full["beta"][1]), "rate_ratio_per_sd": float(np.exp(full["beta"][1])),
                                   "intercept_sd": float(np.sqrt(full["Sigma"][0, 0])), "slope_sd": float(np.sqrt(full["Sigma"][1, 1])),
                                   "intercept_slope_correlation": corr, "lr": lr, "p": p, "slope_reliability": rel,
                                   "n_above_league": int(bl.above_league.sum()), "converged": full["converged"]},
                  "checks": {"variance_supported": var_ok, "reliable": rel_ok, "correlation_within_0.7": corr_ok},
                  "list_shown": shown, "n_performers": int(bl.performs_under_pressure.sum()),
                  "final_verdict": "performers list shown (proportional rise differs between players)" if shown else "no performers list"}
        log(m, res[m]["proportional"], res[m]["final_verdict"])
    expl = {k: {"registered_p": T["tests"][k]["p"], "registered_reliability": T["tests"][k]["slope_reliability"]["reliability"],
                "registered_intercept_slope_correlation": T["tests"][k]["intercept_slope_correlation"],
                "explanation": "slope reliability was high because the fitted slopes are a fixed multiple of the intercepts (correlation at "
                               f"{T['tests'][k]['intercept_slope_correlation']:+.2f}): the split halves agree on who has the larger intercept, "
                               "not on a separate slope; the variance test found no slope variance beyond that."}
            for k in ("npxg", "xa", "shots")}
    any_list = any(r["list_shown"] for r in res.values())
    out = {"provenance": prov("pressure"), "model": A["model"], "fit": A["fit"], "rule": A["rule"], "n_cells": int(len(C)),
           "n_players": int(C.player_id.nunique()), "measures": res, "not_refitted": expl, "any_list": any_list,
           "lists_shown": [k for k, r in res.items() if r["list_shown"]],
           "statement": None if any_list else A["no_list_statement"], "no_list_statement": A["no_list_statement"]}
    c.dump("pressure_proportional.json", out)
    S = pd.concat(slopes, ignore_index=True)
    S["version"] = "v6-amendment-2-pressure"
    S.to_parquet(OUT / "pressure_slopes_proportional.parquet", index=False)
    log("pressure done; lists", out["lists_shown"])


# ================================================================================================ style measures
SUMS = ["n_def", "def_x_sum", "n_def_att", "n_pass", "pass_len_sum", "n_long", "fwd_sum", "n_cross", "n_onball", "n_carry",
        "n_aerial", "n_duel", "tempo_sum", "n_tempo", "n_own3", "n_fin3", "n_box"]
MIN_N = {"def_height_m": ("n_def", 10), "press_share": ("n_def", 10), "pass_length_m": ("n_pass", 20), "long_pass_share": ("n_pass", 20),
         "pass_forward_m": ("n_pass", 20), "cross_share": ("n_pass", 20), "carry_share": ("n_onball", 30), "aerial_share": ("n_duel", 10),
         "tempo_s": ("n_tempo", 20), "own_third_share": ("n_onball", 30), "final_third_share": ("n_onball", 30), "box_share": ("n_onball", 30)}
STYLE = list(MIN_N)


def measures_from_sums(S: pd.DataFrame) -> pd.DataFrame:
    d = lambda a, b: S[a] / S[b].where(S[b] > 0)  # noqa: E731
    M = pd.DataFrame({"def_height_m": d("def_x_sum", "n_def"), "press_share": d("n_def_att", "n_def"), "pass_length_m": d("pass_len_sum", "n_pass"),
                      "long_pass_share": d("n_long", "n_pass"), "pass_forward_m": d("fwd_sum", "n_pass"), "cross_share": d("n_cross", "n_pass"),
                      "carry_share": d("n_carry", "n_onball"), "aerial_share": d("n_aerial", "n_duel"), "tempo_s": d("tempo_sum", "n_tempo"),
                      "own_third_share": d("n_own3", "n_onball"), "final_third_share": d("n_fin3", "n_onball"), "box_share": d("n_box", "n_onball")}, index=S.index)
    for m, (den, k) in MIN_N.items():
        M[m] = M[m].where(S[den] >= k)
    return M


def stage_style() -> None:
    amendment()
    av = pd.read_parquet(ROOT / "data" / "model" / "pv_v1_1" / "action_values.parquet",
                         columns=["match_id", "team_id", "player_id", "type", "result", "x", "y", "end_x", "end_y"])
    av = av[av.player_id.notna()].astype({"player_id": "int64"})
    ev = pd.read_parquet(ROOT / "data" / "clean" / "events_all.parquet",
                         columns=["match_id", "event_id", "period", "minute", "second", "team_id", "player_id", "type", "outcome", "qualifiers"])
    K = ["match_id", "team_id", "player_id"]
    a = av.copy()
    dfn = a.type.isin(["tackle", "interception", "ball_recovery", "block"])
    pas = a.type.isin(["pass", "cross"])
    onb = a.type.isin(["pass", "cross", "carry", "take_on", "shot"])
    ln = np.hypot(a.end_x - a.x, a.end_y - a.y)
    box = (a.x >= 88.5) & (a.y >= 13.84) & (a.y <= 54.16)
    parts = {"n_def": dfn, "def_x_sum": a.x.where(dfn, 0), "n_def_att": dfn & (a.x >= 70), "n_pass": pas, "pass_len_sum": ln.where(pas, 0),
             "n_long": pas & (ln >= 30), "fwd_sum": (a.end_x - a.x).where(pas, 0), "n_cross": a.type == "cross", "n_onball": onb,
             "n_carry": a.type == "carry", "n_own3": onb & (a.x < 35), "n_fin3": onb & (a.x >= 70), "n_box": onb & box}
    A1 = pd.DataFrame({k: v.astype(float) for k, v in parts.items()})
    A1[K] = a[K].values
    S1 = A1.groupby(K).sum()
    # event data: duels and tempo
    e = ev[ev.player_id.notna() & ev.period.isin(["FirstHalf", "SecondHalf"])].copy()
    e["player_id"] = e.player_id.astype("int64")
    du = e[e.type.isin(["Aerial", "Tackle", "TakeOn", "Challenge"])]
    S2 = pd.DataFrame({"n_aerial": (du.type == "Aerial").astype(float), "n_duel": 1.0, **{k: du[k].values for k in K}}).groupby(K).sum()
    ea = ev[ev.period.isin(["FirstHalf", "SecondHalf"])].copy()
    ea["t"] = ea.minute.astype(float) * 60 + ea.second.astype(float)
    ea = ea.sort_values(["match_id", "period", "t", "event_id"], kind="stable")
    prev = ea.groupby(["match_id", "period"]).shift(1)
    sp = ea.qualifiers.fillna("").str.contains('"type": "(?:CornerTaken|FreekickTaken|IndirectFreekickTaken|ThrowIn|GoalKick)"', regex=True)
    ok = ((ea.type == "Pass") & ~sp & ea.player_id.notna() & (prev.type == "Pass") & (prev.outcome == "Successful") & (prev.team_id == ea.team_id)
          & (prev.player_id != ea.player_id))
    gap = (ea.t - prev.t).where(ok)
    ok = ok & gap.between(0, 15)
    tp = ea[ok]
    S3 = pd.DataFrame({"tempo_sum": gap[ok].values, "n_tempo": 1.0, "match_id": tp.match_id.values, "team_id": tp.team_id.values,
                       "player_id": tp.player_id.astype("int64").values}).groupby(K).sum()
    SM = S1.join(S2, how="outer").join(S3, how="outer").fillna(0.0).reset_index()
    m = c.matches()[["match_id", "season", "date"]]
    SM = SM.merge(m, on="match_id", how="inner")
    log("unit-match rows", len(SM), "seasons", SM.season.value_counts().to_dict())
    SM.to_parquet(OUT / "style_unit_matches.parquet", index=False)
    U = SM.groupby(["season", "player_id", "team_id"])[SUMS].sum()
    MU = measures_from_sums(U).reset_index()
    MU["version"] = "v6-amendment-2-style"
    MU.to_parquet(OUT / "style_units.parquet", index=False)
    log("style units", len(MU), MU[STYLE].notna().mean().round(2).to_dict())


# ================================================================================================ tactic fit (style shape)
def shape_fit(Zp: np.ndarray, t: np.ndarray, min_share: float = 0.7) -> np.ndarray:
    """fit = 50 * (1 + r), r = Pearson correlation across measures between each row of Zp and the template profile t (NaN-aware)."""
    Zp = np.atleast_2d(np.asarray(Zp, float))
    t = np.asarray(t, float)
    ok = np.isfinite(Zp) & np.isfinite(t)[None]
    n = ok.sum(1)
    out = np.full(len(Zp), np.nan)
    for i in range(len(Zp)):
        if n[i] < max(3, int(np.ceil(min_share * len(t)))):
            continue
        a, b = Zp[i, ok[i]], t[ok[i]]
        a, b = a - a.mean(), b - b.mean()
        den = np.sqrt((a * a).sum() * (b * b).sum())
        out[i] = 50.0 if den == 0 else 50 * (1 + float((a * b).sum() / den))
    return out


def stage_fit() -> None:
    A = amendment()["TACTIC_FIT_STYLE_SHAPE"]
    D = c.defs()
    import v6_profiles as vp
    U = vp.unit_metrics()[["season", "player_id", "team_id", "group", "peer", "player_name", "team", "minutes"]]
    SU = pd.read_parquet(OUT / "style_units.parquet")
    SM = pd.read_parquet(OUT / "style_unit_matches.parquet")
    U = U.merge(SU[["season", "player_id", "team_id"] + STYLE], on=["season", "player_id", "team_id"], how="left")
    MG = A["measures_by_group"]
    ref = {g: {m: (float(U[(U.group == g) & U.peer & U.season.isin(c.DEV)][m].mean()), float(U[(U.group == g) & U.peer & U.season.isin(c.DEV)][m].std(ddof=1)))
               for m in MG[g]} for g in MG}
    zs = lambda df, g: np.column_stack([(df[m].to_numpy(float) - ref[g][m][0]) / ref[g][m][1] for m in MG[g]])  # noqa: E731
    S, _ = vp.team_matches(D)
    pm = pd.read_parquet(ROOT / "data" / "clean" / "player_tables" / "player_match.parquet",
                         columns=["season", "match_id", "player_id", "team_id", "started", "position", "minutes"])
    pm["season"] = c.season_fix(pm.season)
    pm = pm[pm.started & (pm.minutes > 0) & pm.season.isin(c.DEV)].astype({"player_id": "int64"})
    dev_units = U[U.season.isin(c.DEV)]
    main_group = dev_units.groupby(["player_id", "group"]).minutes.sum().reset_index().sort_values("minutes").groupby("player_id").group.last()
    dev_sm = SM[SM.season.isin(c.DEV)]
    templates = {}
    for t in TACTICS:
        q = S[S[t] & S.season.isin(c.DEV)][["match_id", "team_id"]]
        pq = pm.merge(q, on=["match_id", "team_id"])
        templates[t] = {}
        for slot in D["role_slots"][t]:
            ps = pq[pq.position.isin(slot["positions"])]
            mins = ps.groupby("player_id").minutes.sum()
            who = mins[mins >= 450].index
            for g in slot["groups"]:
                pids = [p for p in who if main_group.get(p) == g]
                pooled = measures_from_sums(dev_sm[dev_sm.player_id.isin(pids)].groupby("player_id")[SUMS].sum())
                Zt = zs(pooled, g) if len(pooled) else np.zeros((0, len(MG[g])))
                prof = np.nanmean(Zt, axis=0) if len(Zt) else np.full(len(MG[g]), np.nan)
                templates[t][f"{slot['slot']}|{g}"] = {"slot": slot["slot"], "group": g, "n_players": int(len(pooled)), "measures": MG[g],
                                                      "profile_z": {m: (None if not np.isfinite(v) else float(v)) for m, v in zip(MG[g], prof)},
                                                      "too_few": bool(len(pooled) < 5)}
    log("templates", {t: {k: v["n_players"] for k, v in tt.items()} for t, tt in templates.items()})
    c.dump("tactic_templates_a2.json", {"provenance": prov("fit"), "reference": {g: {m: {"mean": a, "sd": b} for m, (a, b) in v.items()} for g, v in ref.items()},
                                        "templates": templates})
    # ---- score every unit with 450+ minutes; 90% range from 200 match-bootstrap resamples
    rng = np.random.default_rng(62)
    UU = U[U.minutes >= 450].reset_index(drop=True)
    grp = {k: v for k, v in SM.groupby(["season", "player_id", "team_id"])}
    rows = []
    for t in TACTICS:
        for key, tp in templates[t].items():
            g = tp["group"]
            Ug = UU[UU.group == g]
            if tp["too_few"]:
                for u in Ug.itertuples(index=False):
                    rows.append({"season": u.season, "player_id": u.player_id, "team_id": u.team_id, "player_name": u.player_name, "team": u.team,
                                 "group": g, "minutes": u.minutes, "tactic": t, "slot": tp["slot"], "fit": np.nan, "fit_lo": np.nan, "fit_hi": np.nan,
                                 "too_few": True, "template_players": tp["n_players"], "helps": "[]", "hurts": "[]", "n_measures": 0})
                continue
            prof = np.array([np.nan if tp["profile_z"][m] is None else tp["profile_z"][m] for m in MG[g]])
            Zp = zs(Ug, g)
            fit = shape_fit(Zp, prof)
            for i, u in enumerate(Ug.itertuples(index=False)):
                d = grp.get((u.season, u.player_id, u.team_id))
                lo = hi = np.nan
                if d is not None and np.isfinite(fit[i]) and len(d) >= 2:
                    arr = d[SUMS].to_numpy(float)
                    idx = rng.integers(0, len(arr), size=(200, len(arr)))
                    B = pd.DataFrame(arr[idx].sum(1), columns=SUMS)
                    fb = shape_fit(zs(measures_from_sums(B), g), prof)
                    fb = fb[np.isfinite(fb)]
                    if len(fb) >= 100:
                        lo, hi = np.percentile(fb, [5, 95])
                prod = Zp[i] * prof
                okm = np.isfinite(prod)
                order = np.argsort(np.where(okm, -prod, np.inf))
                helps = [{"measure": MG[g][j], "z": float(Zp[i, j]), "template_z": float(prof[j])} for j in order[:3] if okm[j] and prod[j] > 0]
                worder = np.argsort(np.where(okm, prod, np.inf))
                hurts = [{"measure": MG[g][j], "z": float(Zp[i, j]), "template_z": float(prof[j])} for j in worder[:3] if okm[j] and prod[j] < 0]
                rows.append({"season": u.season, "player_id": u.player_id, "team_id": u.team_id, "player_name": u.player_name, "team": u.team,
                             "group": g, "minutes": u.minutes, "tactic": t, "slot": tp["slot"], "fit": fit[i],
                             "fit_lo": float(np.floor(min(lo, fit[i]) + 0.5)) if np.isfinite(lo) else np.nan,
                             "fit_hi": float(np.floor(max(hi, fit[i]) + 0.5)) if np.isfinite(hi) else np.nan,
                             "too_few": False, "template_players": tp["n_players"], "helps": json.dumps(helps), "hurts": json.dumps(hurts),
                             "n_measures": int(np.isfinite(Zp[i]).sum())})
            log(t, key, len(Ug))
    F = pd.DataFrame(rows)
    sc = F[~F.too_few & F.fit.notna()]
    best = sc.groupby(["season", "player_id", "team_id", "tactic"]).fit.transform("max")
    F["best_slot"] = False
    F.loc[best.index, "best_slot"] = sc.fit == best
    F["version"] = "v6-amendment-2-tactic-fit"
    F.to_parquet(OUT / "tactic_fit_a2.parquet", index=False)
    # ---- sanity report (no tuning): top 10 per tactic and slot, named players before -> after (2025-26, best slot)
    old = pd.read_parquet(OUT / "tactic_fit.parquet")
    top = {}
    for t in TACTICS:
        top[t] = {}
        for key, tp in templates[t].items():
            if tp["too_few"]:
                top[t][key] = A["too_few_message"]
                continue
            f = F[(F.tactic == t) & (F.slot == tp["slot"]) & (F.group == tp["group"]) & (F.season == "2025-26") & (F.minutes >= 900) & F.fit.notna()]
            top[t][key] = f.sort_values("fit", ascending=False).head(10)[["player_name", "team", "fit", "fit_lo", "fit_hi"]].to_dict("records")
    named = {}
    nb = F[F.best_slot & (F.season == "2025-26")]
    ob = old[old.best_slot & (old.season == "2025-26")]
    for nm in SANITY:
        pick = lambda df: df[df.player_name.str.contains(rf"\b{nm}\b", case=False, na=False, regex=True) & ~df.player_name.str.contains("-" + nm, na=False)]  # noqa: E731
        a, b = pick(ob), pick(nb)
        named[nm] = []
        for t in TACTICS:
            ra = a[a.tactic == t].sort_values("minutes", ascending=False).head(1)
            rb = b[b.tactic == t].sort_values("minutes", ascending=False).head(1)
            named[nm].append({"tactic": t, "player_name": (rb.player_name.iloc[0] if len(rb) else (ra.player_name.iloc[0] if len(ra) else nm)),
                              "before": None if not len(ra) else {"slot": ra.slot.iloc[0], "fit": float(ra.fit.iloc[0])},
                              "after": None if not len(rb) else {"slot": rb.slot.iloc[0], "fit": float(rb.fit.iloc[0]), "lo": rb.fit_lo.iloc[0], "hi": rb.fit_hi.iloc[0]}})
    summ = {"provenance": prov("fit"), "score": A["score"], "range": A["range"], "measures_by_group": MG,
            "templates": {t: {k: {"n_players": v["n_players"], "too_few": v["too_few"]} for k, v in tt.items()} for t, tt in templates.items()},
            "n_units_scored": int(F[F.fit.notna()][["season", "player_id", "team_id"]].drop_duplicates().shape[0]),
            "sanity": {"top10": top, "named": named}}
    c.dump("profiles_a2_summary.json", summ)
    log("fit done", len(F))


def main(argv) -> int:
    st = argv[1] if len(argv) > 1 else "all"
    if st in ("pressure", "all"):
        stage_pressure()
    if st in ("style", "all"):
        stage_style()
    if st in ("fit", "all"):
        stage_fit()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
