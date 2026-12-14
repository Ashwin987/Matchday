"""v6 Parts 4-5: low-block midfielder profiles and tactic fit (descriptive; config/v6_definitions.json low_block_profiles,
tactics, role_slots, tactic_fit_measures; config/v6_prereg.json PROFILES_AND_TACTIC_FIT).

    python src/v6_profiles.py

Outputs (data/v6/): lowblock_profiles.parquet, tactic_team_matches.parquet, tactic_templates.json, tactic_fit.parquet,
tactic_clubs.parquet, profiles_summary.json (qualification counts, fallbacks, substitutions, sanity report).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v6_common as c  # noqa: E402

ROOT = c.ROOT
TACTICS = ["HIGH_PRESS_433", "LOW_BLOCK_541", "COUNTER_442"]
PROFILES = ["TECHNICAL_RETAINER", "COUNTER_LAUNCHER", "DEFENSIVE_BASE"]
SANITY = ["Wharton", "Rice", "Bruno", "Saka", "Haaland", "Saliba", "Senesi", "Xhaka", "Andersen"]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def relevance() -> dict:
    return json.loads((ROOT / "data" / "positions" / "relevance_final.json").read_text(encoding="utf-8"))["groups"]


def key_measures() -> dict:
    return json.loads((ROOT / "config" / "key_measures_v1.json").read_text(encoding="utf-8"))["rules"]["groups"]


def unit_metrics() -> pd.DataFrame:
    """Unit values as OVR v3 reads them: unit_metrics_v31 where saved, else positions v2.1 player_season_metrics."""
    U = pd.read_parquet(ROOT / "data" / "positions" / "unit_metrics_v31.parquet")
    PS = pd.read_parquet(ROOT / "data" / "positions_v2_1" / "player_season_metrics.parquet")
    K = ["season", "player_id", "team_id"]
    extra = [m for m in PS.columns if m not in U.columns and not (m.endswith("_pct") and m[:-4] in PS.columns) and PS[m].dtype.kind in "fi"]
    return U.merge(PS[K + extra], on=K, how="left")


# ================================================================================================ low-block profiles (OVR v3 method)
def ovr_scale(U: pd.DataFrame, measures: list, group: str, REL: dict) -> pd.DataFrame:
    """Score on the 75 scale for units of one group: z vs regulars (same season; 2026-27 -> 2025-26), risk flipped,
    z * r * m / (m + 900), equal weights, composite rescaled over regulars, round(75 + 8 c*) clamped 55-97."""
    G = U[U.group == group].copy()
    ref_season = {s: (s if s in c.DEV else c.DEV[-1]) for s in G.season.unique()}
    zs = []
    for metric, direction in measures:
        r = REL[group]["used"][metric]["reliability"]
        z = pd.Series(0.0, index=G.index)
        for s, idx in G.groupby("season").groups.items():
            reg = G[(G.season == ref_season[s]) & G.peer][metric].dropna()
            mu, sd = reg.mean(), reg.std(ddof=1)
            v = G.loc[idx, metric]
            zz = (v - mu) / sd if (np.isfinite(sd) and sd > 0) else v * 0
            if direction == "risk":
                zz = -zz
            z.loc[idx] = zz.fillna(0.0)
        zs.append(z * r * G.minutes / (G.minutes + 900))
    comp = sum(zs) / len(zs)
    out = pd.Series(np.nan, index=G.index)
    for s, idx in G.groupby("season").groups.items():
        regmask = (G.season == ref_season[s]) & G.peer
        cref = comp[regmask]
        out.loc[idx] = (comp.loc[idx] - cref.mean()) / cref.std(ddof=1)
    score = np.clip(np.floor(75 + 8 * out + 0.5), 55, 97)
    return pd.DataFrame({"season": G.season, "player_id": G.player_id, "team_id": G.team_id, "group": group, "score": score, "c_star": out})


def lowblock(D: dict, U: pd.DataFrame, REL: dict) -> tuple[pd.DataFrame, dict]:
    L = D["low_block_profiles"]
    frames = []
    used_check = {}
    for g in L["groups"]:
        base = None
        for prof in PROFILES:
            ms = L["measures"][prof][g]
            for m, _ in ms:
                used_check[f"{g}:{m}"] = m in REL[g]["used"]
                assert m in REL[g]["used"], f"{m} not USED for {g}"
            sc = ovr_scale(U, ms, g, REL).rename(columns={"score": prof.lower(), "c_star": prof.lower() + "_c"})
            base = sc if base is None else base.merge(sc[["season", "player_id", "team_id", prof.lower(), prof.lower() + "_c"]], on=["season", "player_id", "team_id"])
        frames.append(base)
    P = pd.concat(frames, ignore_index=True)
    P = P.merge(U[["season", "player_id", "team_id", "player_name", "team", "minutes", "peer"]], on=["season", "player_id", "team_id"], how="left")
    P["version"] = "v6-lowblock"
    return P, used_check


# ================================================================================================ tactics
def team_matches(D: dict) -> tuple[pd.DataFrame, dict]:
    T = D["tactics"]
    S = pd.read_parquet(ROOT / "data" / "context" / "team_match_style_v1_2.parquet",
                        columns=["season", "match_id", "date", "team_id", "team", "opponent_id", "formation_main", "ppda", "press_height_m",
                                 "block_height_mix_m", "possession_share", "directness"])
    S["season"] = c.season_fix(S.season)
    return qualify(S, D)


def qualify(S: pd.DataFrame, D: dict) -> tuple[pd.DataFrame, dict]:
    """Tactic qualification (v6_definitions tactics): formation + style percentiles within season; <30 -> style-only fallback."""
    T = D["tactics"]
    S = S.copy()
    S["formation_main"] = S.formation_main.astype(str)
    pct = lambda col: S.groupby("season")[col].rank(pct=True, method="average")  # noqa: E731
    p_ppda, p_press, p_block, p_dir = pct("ppda"), pct("press_height_m"), pct("block_height_mix_m"), pct("directness")
    style = {
        "HIGH_PRESS_433": (p_ppda <= 1 / 3) & (p_press >= 2 / 3),
        "LOW_BLOCK_541": (p_block <= 1 / 3) & (S.possession_share < 0.45),
        "COUNTER_442": (S.possession_share < 0.45) & (p_dir >= 2 / 3),
    }
    counts = {}
    for t in TACTICS:
        form = S.formation_main.isin(T[t]["formations"])
        S[f"{t}_style"] = style[t]
        S[f"{t}_full"] = style[t] & form
        S[t] = S[f"{t}_full"]
        counts[t] = {}
        for sn in sorted(S.season.unique()):
            n_full = int(S[(S.season == sn)][f"{t}_full"].sum())
            n_style = int(S[(S.season == sn)][f"{t}_style"].sum())
            mode = "full"
            dev_fallback = any(counts[t].get(d, {}).get("used") == "style-only" for d in c.DEV)
            if (sn in c.DEV and n_full < 30) or (sn not in c.DEV and dev_fallback):   # 2026-27 (descriptive) follows the development mode
                mode = "style-only"
                S.loc[S.season == sn, t] = S.loc[S.season == sn, f"{t}_style"]
            counts[t][sn] = {"formation_and_style": n_full, "style_only": n_style, "used": mode,
                             "qualifying": int(S[(S.season == sn)][t].sum()), "team_matches": int((S.season == sn).sum())}
    return S, counts


def fit_scores(X: np.ndarray, mu: np.ndarray, sd: np.ndarray):
    """z per measure, RMS standardised distance d (missing measures skipped) and fit = round(100 exp(-d^2/2))."""
    ok = np.isfinite(X)
    Z = np.where(ok, (X - mu) / sd, np.nan)
    d = np.sqrt(np.nanmean(Z ** 2, axis=1))
    return Z, d, np.floor(100 * np.exp(-d ** 2 / 2) + 0.5)


def fit_measures(D: dict, REL: dict, KM: dict) -> dict:
    out = {}
    for g in KM:
        ms = [k["metric"] for k in KM[g] if k["metric"] != "gk_goals_prevented_p90"]
        ms += [m for m in D["tactic_fit_measures"]["style_measures"][g] if m not in ms]
        out[g] = [m for m in ms if m in REL[g]["used"]]
    return out


def main() -> int:
    D = c.defs()
    REL = relevance()
    KM = key_measures()
    U = unit_metrics()
    summary = {"provenance": c.provenance("src/v6_profiles.py", data="unit_metrics_v31 (positions v3.1 units), team_match_style_v1_2, lineups"),
               "label_profiles": D["low_block_profiles"]["label"], "label_fit": c.prereg()["PROFILES_AND_TACTIC_FIT"]["label"],
               "earlier_result": c.prereg()["PROFILES_AND_TACTIC_FIT"]["earlier_result"]}

    # ---- Part 4
    P, used_check = lowblock(D, U, REL)
    P.to_parquet(c.OUT / "lowblock_profiles.parquet", index=False)
    summary["lowblock"] = {"measures": D["low_block_profiles"]["measures"], "substitutions": D["low_block_profiles"]["substitutions"],
                           "all_measures_used_list": all(used_check.values()),
                           "top10": {}}
    last = P[(P.season == "2025-26") & (P.minutes >= 900)]
    for prof in PROFILES:
        k = prof.lower()
        summary["lowblock"]["top10"][prof] = {g: last[last.group == g].sort_values([k, k + "_c"], ascending=False).head(10)[["player_name", "team", k]].to_dict("records")
                                              for g in D["low_block_profiles"]["groups"]}
    log("lowblock", len(P))

    # ---- Part 5: qualification
    S, counts = team_matches(D)
    S.to_parquet(c.OUT / "tactic_team_matches.parquet", index=False)
    summary["qualification"] = counts
    log("qualification", counts)

    # ---- templates
    FM = fit_measures(D, REL, KM)
    dropped = {g: [m for m in D["tactic_fit_measures"]["style_measures"][g] if m not in REL[g]["used"]] for g in KM}
    summary["fit_measures"] = FM
    summary["style_measures_dropped"] = dropped
    pm = pd.read_parquet(ROOT / "data" / "clean" / "player_tables" / "player_match.parquet",
                         columns=["season", "match_id", "player_id", "team_id", "started", "position", "minutes"])
    pm["season"] = c.season_fix(pm.season)
    pm = pm[pm.started & (pm.minutes > 0) & pm.season.isin(c.DEV)].astype({"player_id": "int64"})
    dev_units = U[U.season.isin(c.DEV)]
    main_group = dev_units.sort_values("minutes").groupby(["player_id", "group"]).minutes.sum().reset_index().sort_values("minutes").groupby("player_id").group.last()

    def pooled(pids, g):
        d = dev_units[(dev_units.group == g) & dev_units.player_id.isin(pids)]
        cols = FM[g]
        wm = d[cols].mul(d.minutes, axis=0).groupby(d.player_id).sum() / d[cols].notna().mul(d.minutes, axis=0).groupby(d.player_id).sum()
        return wm

    reg_sd = {g: {m: float(U[(U.group == g) & U.peer & U.season.isin(c.DEV)][m].std(ddof=1)) for m in FM[g]} for g in FM}
    reg_var = {g: {m: reg_sd[g][m] ** 2 for m in FM[g]} for g in FM}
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
                V = pooled(pids, g)
                key = f"{slot['slot']}|{g}"
                templates[t][key] = {"slot": slot["slot"], "group": g, "n_players": int(len(V)), "measures": FM[g],
                                     "mean": {m: float(V[m].mean()) for m in FM[g]} if len(V) else {},
                                     "sd": {m: float(V[m].std(ddof=1)) for m in FM[g]} if len(V) > 1 else {},
                                     "too_few": bool(len(V) < 5)}
    summary["templates"] = {t: {k: {"n_players": v["n_players"], "too_few": v["too_few"]} for k, v in tt.items()} for t, tt in templates.items()}
    c.dump("tactic_templates.json", {"provenance": summary["provenance"], "templates": templates, "regulars_sd": reg_sd})
    log("templates", summary["templates"])

    # ---- fit for every unit with 450+ minutes
    rng = np.random.default_rng(6)
    rows = []
    UU = U[U.minutes >= 450]
    for t in TACTICS:
        for key, tp in templates[t].items():
            g = tp["group"]
            if tp["too_few"]:
                continue
            ms = tp["measures"]
            Ug = UU[UU.group == g]
            X = Ug[ms].to_numpy(float)
            mu = np.array([tp["mean"][m] for m in ms])
            sd = np.array([max(tp["sd"][m], 0.5 * reg_sd[g][m]) for m in ms])
            r = np.array([REL[g]["used"][m]["reliability"] for m in ms])
            var = np.array([reg_var[g][m] for m in ms])
            ok = np.isfinite(X)
            Z, d, fit = fit_scores(X, mu, sd)
            se = np.sqrt((1 - r)[None, :] * var[None, :] * 1800 / (Ug.minutes.to_numpy()[:, None] + 900))
            draws = X[None] + rng.standard_normal((1000,) + X.shape) * se[None]
            Zd = (draws - mu) / sd
            fd = 100 * np.exp(-np.nanmean(Zd ** 2, axis=2) / 2)
            lo, hi = np.nanpercentile(fd, [5, 95], axis=0)
            order = np.argsort(np.where(ok, np.abs(Z), np.inf), axis=1)
            for i, u in enumerate(Ug.itertuples(index=False)):
                av = [j for j in order[i] if ok[i, j]]
                helps = [{"measure": ms[j], "z": float(Z[i, j])} for j in av[:3]]
                hurts = [{"measure": ms[j], "z": float(Z[i, j])} for j in av[::-1][:3]]
                rows.append({"season": u.season, "player_id": u.player_id, "team_id": u.team_id, "player_name": u.player_name, "team": u.team,
                             "group": g, "minutes": u.minutes, "tactic": t, "slot": tp["slot"], "fit": float(fit[i]), "fit_lo": float(np.floor(lo[i] + 0.5)),
                             "fit_hi": float(np.floor(hi[i] + 0.5)), "distance": float(d[i]), "n_measures": int(len(av)),
                             "helps": json.dumps(helps), "hurts": json.dumps(hurts), "template_players": tp["n_players"]})
    F = pd.DataFrame(rows)
    F["best_slot"] = F.groupby(["season", "player_id", "team_id", "tactic"]).fit.transform("max") == F.fit
    F["version"] = "v6-tactic-fit"
    F.to_parquet(c.OUT / "tactic_fit.parquet", index=False)
    log("fit rows", len(F))

    # ---- clubs: most-played tactic and best fits
    cl = S.groupby(["season", "team_id"]).agg(team=("team", "last"), matches=("match_id", "nunique"),
                                              **{t: (t, "sum") for t in TACTICS}).reset_index()
    cl["most_played"] = cl[TACTICS].idxmax(axis=1).where(cl[TACTICS].max(axis=1) > 0, None)
    cl["version"] = "v6-tactic-fit"
    cl.to_parquet(c.OUT / "tactic_clubs.parquet", index=False)

    # ---- sanity (no tuning): top 10 per tactic slot (2025-26, 900+ minutes) and the named players
    san = {}
    best = F[F.best_slot & (F.season == "2025-26") & (F.minutes >= 900)]
    for t in TACTICS:
        san[t] = {}
        for key, tp in templates[t].items():
            f = F[(F.tactic == t) & (F.slot == tp["slot"]) & (F.group == tp["group"]) & (F.season == "2025-26") & (F.minutes >= 900)]
            san[t][key] = f.sort_values("fit", ascending=False).head(10)[["player_name", "team", "fit", "fit_lo", "fit_hi"]].to_dict("records")
    named = {}
    for nm in SANITY:
        f = best[best.player_name.str.contains(rf"\b{nm}\b", case=False, na=False, regex=True) & ~best.player_name.str.contains("-" + nm, na=False)]
        named[nm] = f.sort_values(["player_name", "tactic"])[["player_name", "team", "group", "tactic", "slot", "fit", "fit_lo", "fit_hi"]].to_dict("records")
    summary["sanity"] = {"top10": san, "named": named}
    c.dump("profiles_summary.json", summary)
    log("done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
