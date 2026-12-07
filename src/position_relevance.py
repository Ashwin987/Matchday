"""What matters for each position (app v3.1 item 9). Rules: config/position_relevance.json (hash-verified; committed before any data check).

    python src/position_relevance.py all

Stages (all write NEW files only):
  turnover cost (9.1)  data/positions/turnover_cost.parquet: expected npxG conceded from his turnovers (turnover-danger baseline expectation,
                       window a) per 90, per 100 touches and by zone; percentiles within group peers of the same season
  data check (9.2)     data/positions/relevance_evidence.csv: reliability (split-half, Spearman-Brown), spread (IQR / |median|), association
                       with PAR per 90 (Spearman, 95% bootstrap interval) per metric x group; data/positions/relevance_final.json (final matrix)
  apply (9.3)          data/positions/unit_metrics_v31.parquet (every metric + percentile per unit), risk_profile_v31.parquet,
                       scout_summaries_v31.parquet (+ scout_changed_v31.csv), card_attributes_v31.parquet, story_picks.json, summary.json
  export               read-only copies -> app/data/positions_v31/ (+ meta.json with sha256)
Players by player_id; 2026-27 rounds 1-10 only (the upstream tables are already restricted).
"""
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import par  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CFG = ROOT / "config" / "position_relevance.json"
OUT = ROOT / "data" / "positions"
APP_OUT = ROOT / "app" / "data" / "positions_v31"
DEV = ["2024-25", "2025-26"]
KEY = ["season", "player_id", "team_id"]
REL_MIN = 1800
GROUPS = ["GK", "CB", "FB", "DM/CM", "AM", "W", "ST"]
NOUN = {"GK": "goalkeeper", "CB": "centre-back", "FB": "full-back", "DM/CM": "central midfielder", "AM": "attacking midfielder", "W": "winger",
        "ST": "striker"}
TURNOVER_COST = ["turnover_cost_p90", "turnover_cost_per100", "turnover_cost_own_third_p90", "turnover_cost_own_half_p90",
                 "turnover_cost_mid_third_p90"]
PROMISING = ["promising_ended_p90", "promising_above_exp_p90"]
ALWAYS = ["gk_goals_prevented_p90", "gk_goals_prevented_per_sot"]
RISK_PHRASE = {
    "turnover_cost_p90": "his lost balls hand opponents dangerous chances",
    "turnover_cost_per100": "his lost balls are costly for how often he has the ball",
    "turnover_cost_own_third_p90": "costly lost balls in his own third",
    "turnover_cost_own_half_p90": "costly lost balls in his own half",
    "turnover_cost_mid_third_p90": "costly lost balls in midfield",
    "errors_shot_p90": "makes errors that lead to shots",
    "errors_goal_p90": "makes errors that lead to goals",
    "dribbled_past_p90": "gets dribbled past often",
    "dribbled_past_above_exp_p90": "gets dribbled past more than expected",
    "promising_above_exp_p90": "ends promising attacks more often than expected",
    "promising_ended_p90": "ends promising attacks often",
}
RISK_TAG = {
    "turnover_cost_p90": "Costly lost balls", "turnover_cost_per100": "Costly lost balls", "turnover_cost_own_third_p90": "Costly lost balls near own goal",
    "turnover_cost_own_half_p90": "Costly lost balls in own half", "turnover_cost_mid_third_p90": "Costly lost balls in midfield",
    "errors_shot_p90": "Errors leading to shots", "errors_goal_p90": "Errors leading to goals", "dribbled_past_p90": "Gets dribbled past",
    "dribbled_past_above_exp_p90": "Gets dribbled past", "promising_above_exp_p90": "Ends promising attacks", "promising_ended_p90": "Ends promising attacks",
}


def log(m):
    print(time.strftime("%H:%M:%S"), m, flush=True)


def config() -> dict:
    d = json.loads(CFG.read_text(encoding="utf-8"))
    if hashlib.sha256(par.canon(d["rules"])).hexdigest() != d["settings_sha256"]:
        raise ValueError("config/position_relevance.json changed after it was written")
    return d


def sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# ------------------------------------------------------------------------------------------------ inputs
def units() -> pd.DataFrame:
    """positions v2.1 per-unit metrics (catalogue) + PAR v2 (PAR per 90) + PAR risk measures."""
    M = pd.read_parquet(ROOT / "data" / "positions_v2_1" / "player_season_metrics.parquet")
    M = M[[c for c in M.columns if not c.endswith("_pct")]]
    P = pd.read_parquet(ROOT / "data" / "par_v2" / "par_v2.parquet", columns=KEY + ["PAR", "minutes", "value_p90"]).rename(columns={"minutes": "par_minutes"})
    R = pd.read_parquet(ROOT / "data" / "par" / "risk_percentiles.parquet", columns=KEY + ["gains_p90", "losses_size_p90", "counters_conceded_p90",
                                                                                         "unusualness"])
    X = M.merge(P, on=KEY, how="left").merge(R, on=KEY, how="left")
    X["PAR_p90"] = X.PAR / X.par_minutes * 90
    return X


def match_minutes() -> pd.DataFrame:
    return pd.read_parquet(ROOT / "data" / "positions_v2_1" / "player_match_counts.parquet", columns=KEY + ["match_id", "minutes", "date"])


def turnover_events() -> pd.DataFrame:
    T = pd.read_parquet(ROOT / "data" / "turnover_danger" / "turnovers.parquet", columns=["event_uid", "match_id", "season", "team_id", "player_id",
                                                                                         "x", "third", "counted"])
    T = T[T.counted & T.player_id.notna()]
    Pr = pd.read_parquet(ROOT / "data" / "turnover_danger" / "predictions.parquet", columns=["event_uid", "exp_xg_a"])
    T = T.merge(Pr, on="event_uid", how="inner")
    T["player_id"] = T.player_id.astype("int64")
    T["own_third"] = np.where(T.third == "own third", T.exp_xg_a, 0.0)
    T["mid_third"] = np.where(T.third == "middle third", T.exp_xg_a, 0.0)
    T["own_half"] = np.where(T.x < 52.5, T.exp_xg_a, 0.0)
    return T


def touches(matches: set) -> pd.DataFrame:
    E = pd.read_parquet(ROOT / "data" / "clean" / "events_all.parquet", columns=["match_id", "team_id", "player_id", "is_touch"])
    E = E[E.is_touch.fillna(False).astype(bool) & E.player_id.notna() & E.match_id.isin(matches)]
    E["player_id"] = E.player_id.astype("int64")
    return E.groupby(["match_id", "team_id", "player_id"]).size().rename("touches").reset_index()


def per_match_new(MM: pd.DataFrame) -> pd.DataFrame:
    """per player-match sums for the new metrics (turnover cost by zone, touches, promising ended/expected, value gained/lost)."""
    T = turnover_events()
    tm = T.groupby(["match_id", "team_id", "player_id"]).agg(tc=("exp_xg_a", "sum"), tc_own3=("own_third", "sum"), tc_mid3=("mid_third", "sum"),
                                                              tc_ownh=("own_half", "sum"), n_turn=("exp_xg_a", "size")).reset_index()
    tt = touches(set(MM.match_id))
    i = pd.read_parquet(ROOT / "data" / "promising" / "involvements.parquet", columns=["match_id", "possession_id", "player_id", "team_id", "ended"])
    i = i.drop_duplicates(["possession_id", "player_id"])
    pr = pd.read_parquet(ROOT / "data" / "promising" / "predictions.parquet")
    pm = i.merge(pr, on=["possession_id", "player_id"], how="inner")
    pm["player_id"] = pm.player_id.astype("int64")
    pm = pm.groupby(["match_id", "team_id", "player_id"]).agg(pr_ended=("ended", "sum"), pr_exp=("exp", "sum")).reset_index()
    import system_fit_risk as sr
    av = sr.load_actions()
    av = av[av.player_id.notna() & av.match_id.isin(set(MM.match_id))].copy()
    av["player_id"] = av.player_id.astype("int64")
    av["gain"] = av.rating_value.clip(lower=0)
    av["loss"] = (-av.rating_value).clip(lower=0)
    gm = av.groupby(["match_id", "team_id", "player_id"]).agg(gain=("gain", "sum"), loss=("loss", "sum")).reset_index()
    X = MM.copy()
    for d in (tm, tt, pm, gm):
        X = X.merge(d, on=["match_id", "team_id", "player_id"], how="left")
    return X.fillna({c: 0.0 for c in ["tc", "tc_own3", "tc_mid3", "tc_ownh", "n_turn", "touches", "pr_ended", "pr_exp", "gain", "loss"]})


def new_rates(S: pd.DataFrame) -> pd.DataFrame:
    m = S.minutes.where(S.minutes > 0)
    out = pd.DataFrame(index=S.index)
    out["turnover_cost_p90"] = S.tc / m * 90
    out["turnover_cost_per100"] = S.tc / S.touches.where(S.touches > 0) * 100
    out["turnover_cost_own_third_p90"] = S.tc_own3 / m * 90
    out["turnover_cost_own_half_p90"] = S.tc_ownh / m * 90
    out["turnover_cost_mid_third_p90"] = S.tc_mid3 / m * 90
    out["promising_ended_p90"] = S.pr_ended / m * 90
    out["promising_above_exp_p90"] = (S.pr_ended - S.pr_exp) / m * 90
    out["gains_p90"] = S.gain / m * 90
    out["losses_size_p90"] = S.loss / m * 90
    return out


# ------------------------------------------------------------------------------------------------ 9.1 turnover cost
def stage_turnover_cost(U: pd.DataFrame, PM: pd.DataFrame) -> pd.DataFrame:
    S = PM.groupby(KEY)[["minutes", "tc", "tc_own3", "tc_mid3", "tc_ownh", "n_turn", "touches", "pr_ended", "pr_exp", "gain", "loss"]].sum()
    R = new_rates(S).reset_index()
    S = S.reset_index()
    TC = U[KEY + ["player_name", "team", "group", "peer", "minutes", "turnovers_p90"]].merge(
        S[KEY + ["tc", "tc_own3", "tc_mid3", "tc_ownh", "n_turn", "touches"]].rename(columns={"minutes": "match_minutes"}), on=KEY, how="left")
    TC = TC.merge(R[KEY + TURNOVER_COST], on=KEY, how="left")
    # per 90 on the unit's minutes (the PAR/positions unit), as every other per-90 measure in the app
    for c, src in [("turnover_cost_p90", "tc"), ("turnover_cost_own_third_p90", "tc_own3"), ("turnover_cost_mid_third_p90", "tc_mid3"),
                   ("turnover_cost_own_half_p90", "tc_ownh")]:
        TC[c] = TC[src].fillna(0) / TC.minutes * 90
    for c in TURNOVER_COST + ["turnovers_p90"]:
        TC[f"{c}_pct"] = np.nan
        for (s, g), d in TC.groupby(["season", "group"]):
            TC.loc[d.index, f"{c}_pct"] = par.pctile(d[c].to_numpy(float), d[d.peer][c].to_numpy(float))
    TC.to_parquet(OUT / "turnover_cost.parquet", index=False)
    return TC


# ------------------------------------------------------------------------------------------------ 9.2 data check
def split_half_new(PM: pd.DataFrame, U: pd.DataFrame, rng) -> pd.DataFrame:
    d = PM[PM.season.isin(DEV)].sort_values(KEY + ["date", "match_id"]).copy()
    d["half"] = d.groupby(KEY).cumcount() % 2
    H = d.groupby(KEY + ["half"])[["minutes", "tc", "tc_own3", "tc_mid3", "tc_ownh", "touches", "pr_ended", "pr_exp", "gain", "loss"]].sum()
    H = new_rates(H).reset_index()
    uu = U[U.season.isin(DEV) & (U.minutes >= REL_MIN)][KEY + ["group"]]
    a0, b0 = H[H.half == 0].set_index(KEY), H[H.half == 1].set_index(KEY)
    rows = []
    for g in GROUPS:
        ug = uu[uu.group == g].set_index(KEY).index
        for key in [c for c in a0.columns if c != "half"]:
            ab = pd.DataFrame({"a": a0[key].reindex(ug), "b": b0[key].reindex(ug)}).dropna()
            n = len(ab)
            if n < 10 or ab.a.std() == 0 or ab.b.std() == 0:
                rows.append({"metric": key, "group": g, "n": n, "r": None, "r_lo90": None, "r_hi90": None, "reliability": None, "label": "low",
                             "source": "computed (v3.1)", "note": "not estimable (n < 10 or no variation)"})
                continue
            a, b = ab.a.values, ab.b.values
            r = float(np.corrcoef(a, b)[0, 1])
            bs = [np.corrcoef(a[i], b[i])[0, 1] for i in (rng.integers(0, n, n) for _ in range(1000))]
            sb = 2 * r / (1 + r) if r > 0 else None
            rows.append({"metric": key, "group": g, "n": n, "r": r, "r_lo90": float(np.nanpercentile(bs, 5)), "r_hi90": float(np.nanpercentile(bs, 95)),
                         "reliability": sb, "label": "low" if (sb is None or r <= 0) else "reliable" if sb >= 0.7 else "moderate" if sb >= 0.4 else "low",
                         "source": "computed (v3.1)", "note": None if r > 0 else "r <= 0: no Spearman-Brown correction"})
    return pd.DataFrame(rows)


def spearman(a, b):
    ra, rb = pd.Series(a).rank().to_numpy(), pd.Series(b).rank().to_numpy()
    if ra.std() == 0 or rb.std() == 0:
        return np.nan
    return float(np.corrcoef(ra, rb)[0, 1])


def boot_spearman(a, b, rng, n_boot=2000):
    """95% percentile interval of Spearman's rho over paired bootstrap resamples (vectorised)."""
    from scipy.stats import rankdata
    n = len(a)
    ix = rng.integers(0, n, size=(n_boot, n))
    ra, rb = rankdata(a[ix], axis=1), rankdata(b[ix], axis=1)
    ra -= ra.mean(1, keepdims=True)
    rb -= rb.mean(1, keepdims=True)
    den = np.sqrt((ra ** 2).sum(1) * (rb ** 2).sum(1))
    r = np.where(den > 0, (ra * rb).sum(1) / np.where(den > 0, den, 1), np.nan)
    return float(np.nanpercentile(r, 2.5)), float(np.nanpercentile(r, 97.5))


def evidence(X: pd.DataFrame, REL: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    rng = np.random.default_rng(20702)
    mx = cfg["rules"]["matrix"]
    D = X[X.season.isin(DEV) & X.peer]
    rows = []
    for g in GROUPS:
        dg = D[D.group == g]
        for m, e in mx[g].items():
            rr = REL[(REL.metric == m) & (REL.group == g)]
            r0 = rr.iloc[0] if len(rr) else None
            v = dg[m].to_numpy(float) if m in dg else np.full(len(dg), np.nan)
            ok = np.isfinite(v) & np.isfinite(dg.PAR_p90.to_numpy(float))
            vv, pp = v[ok], dg.PAR_p90.to_numpy(float)[ok]
            q1, med, q3 = (np.nanpercentile(vv, [25, 50, 75]) if len(vv) else (np.nan,) * 3)
            rho = spearman(vv, pp) if len(vv) >= 10 else np.nan
            if np.isfinite(rho):
                lo, hi = boot_spearman(vv, pp, rng)
            else:
                lo = hi = np.nan
            rel = None if r0 is None or pd.isna(r0.reliability) else float(r0.reliability)
            rows.append({"group": g, "metric": m, "relevant": e["relevant"], "role": e["role"], "direction": e["direction"],
                         "reliability": rel, "split_half_r": None if r0 is None or pd.isna(r0.r) else float(r0.r),
                         "reliability_n": None if r0 is None else int(r0.n), "reliability_source": None if r0 is None else r0.get("source", "positions v2.1"),
                         "n_units": int(len(vv)), "median": float(med), "iqr": float(q3 - q1),
                         "spread_iqr_over_median": float((q3 - q1) / abs(med)) if np.isfinite(med) and abs(med) > 1e-12 else None,
                         "spearman_par_p90": rho, "spearman_lo95": lo, "spearman_hi95": hi})
    return pd.DataFrame(rows)


def final_matrix(EV: pd.DataFrame, cfg: dict) -> dict:
    thr = cfg["rules"]["final_rule"]["threshold"]
    out = {"settings_sha256": cfg["settings_sha256"], "rule": cfg["rules"]["final_rule"], "groups": {}}
    for g in GROUPS:
        e = EV[EV.group == g]
        G = {"used": {}, "noisy": {}, "not_relevant": []}
        for r in e.itertuples():
            if not r.relevant:
                G["not_relevant"].append(r.metric)
                continue
            rel = None if pd.isna(r.reliability) else float(r.reliability)
            item = {"role": r.role, "direction": r.direction, "reliability": rel, "reason": cfg["rules"]["matrix"][g][r.metric]["reason"],
                    "spearman_par_p90": None if pd.isna(r.spearman_par_p90) else float(r.spearman_par_p90)}
            if (g == "GK" and r.metric in ALWAYS) or (rel is not None and rel >= thr):
                if g == "GK" and r.metric in ALWAYS:
                    item["note"] = "noisy over one season (always shown with its range)"
                G["used"][r.metric] = item
            else:
                item["why"] = "not estimable" if rel is None else f"reliability {rel:.2f} < {thr}"
                G["noisy"][r.metric] = item
        G["counts"] = {"used": len(G["used"]), "noisy": len(G["noisy"]), "not_relevant": len(G["not_relevant"]),
                       "used_strength": sum(1 for v in G["used"].values() if v["role"] == "strength"),
                       "used_risk": sum(1 for v in G["used"].values() if v["role"] == "risk"),
                       "used_context": sum(1 for v in G["used"].values() if v["role"] == "context")}
        out["groups"][g] = G
    return out


def card_attributes(F: dict, X: pd.DataFrame) -> dict:
    D = X[X.season.isin(DEV) & X.peer]
    out = {}
    for g in GROUPS:
        st = [(m, v) for m, v in F["groups"][g]["used"].items() if v["role"] == "strength"]
        st.sort(key=lambda t: (-(abs(t[1]["spearman_par_p90"]) if t[1]["spearman_par_p90"] is not None else -1), -(t[1]["reliability"] or 0)))
        dg = D[D.group == g]
        chosen = []
        for m, _ in st:
            if any(abs(np.corrcoef(*dg[[m, c]].dropna().to_numpy().T)[0, 1]) > 0.85 for c in chosen if len(dg[[m, c]].dropna()) > 2):
                continue
            chosen.append(m)
            if len(chosen) == 4:
                break
        out[g] = chosen
    return out


# ------------------------------------------------------------------------------------------------ 9.3 apply
def percentiles(X: pd.DataFrame, metrics: list) -> pd.DataFrame:
    P = X[KEY + ["group", "peer"]].copy()
    for c in metrics:
        if c not in X:
            continue
        col = np.full(len(X), np.nan)
        for (s, g), d in X.groupby(["season", "group"]):
            col[X.index.get_indexer(d.index)] = par.pctile(d[c].to_numpy(float), d[d.peer][c].to_numpy(float))
        P[f"{c}_pct"] = col
    return P


def risk_profile(X: pd.DataFrame, P: pd.DataFrame, F: dict, cut: float) -> pd.DataFrame:
    rows = []
    for i, r in X.iterrows():
        g = r.group
        risks = [m for m, v in F["groups"][g]["used"].items() if v["role"] == "risk"]
        items = []
        for m in risks:
            pct = P.at[i, f"{m}_pct"] if f"{m}_pct" in P else np.nan
            if pd.notna(pct) and pd.notna(r.get(m)):
                items.append({"metric": m, "value": float(r[m]), "percentile": float(pct), "phrase": RISK_PHRASE.get(m, m), "tag": RISK_TAG.get(m, m)})
        items.sort(key=lambda d: -d["percentile"])
        flags = [d for d in items if d["percentile"] >= cut]
        rows.append({**{k: r[k] for k in KEY}, "group": g, "risks": json.dumps(items), "flags": json.dumps([d["metric"] for d in flags]),
                     "top_risk": items[0]["metric"] if items else None, "top_risk_pct": items[0]["percentile"] if items else None})
    return pd.DataFrame(rows)


def block_ratings(X: pd.DataFrame, P: pd.DataFrame, F: dict) -> tuple[pd.DataFrame, dict]:
    spec0 = json.loads((ROOT / "data" / "par" / "block_spec.json").read_text(encoding="utf-8"))
    spec = {}
    out = X[KEY].copy()
    for g, blocks in spec0.items():
        used = F["groups"][g]["used"]
        spec[g] = []
        for b in blocks:
            mets = [(m, used[m]["direction"]) for m, _ in b["metrics"] if m in used and used[m]["role"] == "strength"
                    and used[m]["direction"] in ("higher is good", "higher is bad")]
            spec[g].append({"block": b["block"], "metrics": mets, "rated": bool(mets)})
    for g, blocks in spec.items():
        idx = X.index[(X.group == g) & X.peer.fillna(False).astype(bool)]
        for b in blocks:
            col = f"block::{b['block']}"
            if col not in out:
                out[col] = np.nan
            if not b["rated"]:
                continue
            parts = [P.loc[idx, f"{m}_pct"] if d == "higher is good" else 100 - P.loc[idx, f"{m}_pct"] for m, d in b["metrics"]]
            out.loc[idx, col] = pd.concat(parts, axis=1).mean(axis=1, skipna=True)
    return out, spec


def turn_metrics(F: dict, g: str) -> list:
    return [m for m, v in F["groups"][g]["used"].items() if v["role"] == "risk" and m in TURNOVER_COST]


def scout_summary(row: dict, spec_blocks: list, g: str, F: dict, cut: float) -> dict:
    rated = [(b["block"], row.get(f"block::{b['block']}")) for b in spec_blocks if b["rated"]]
    rated = [(b, v) for b, v in rated if v is not None and np.isfinite(v)]
    rated.sort(key=lambda t: -t[1])
    if not rated:
        return {}
    s1, v1 = rated[0]
    s2, v2 = rated[1] if len(rated) > 1 else rated[0]
    o = row.get("ovr")
    fin = lambda x: x is not None and np.isfinite(x)  # noqa: E731
    tms = turn_metrics(F, g)
    tp = [row.get(f"{m}_pct") for m in tms]
    tp = [x for x in tp if fin(x)]
    turn = max(tp) if tp else None
    gains = row.get("gains_p90_pct") if "gains_p90" in F["groups"][g]["used"] else None
    risks = {m: row.get(f"{m}_pct") for m, v in F["groups"][g]["used"].items() if v["role"] == "risk"}
    risks = {k: v for k, v in risks.items() if fin(v)}
    top_risk = max(risks, key=risks.get) if risks else None
    top_pct = risks.get(top_risk) if top_risk else None
    w1, w2, n1 = s1.lower(), s2.lower(), par.BLOCK_NOUN.get(s1, s1.lower())
    if fin(o) and o >= 95:
        tid, text = "elite_ovr", f"Elite {NOUN[g]}: standout {w1}."
    elif fin(gains) and fin(turn) and gains >= 90 and turn >= 85:
        tid, text = "high_risk_creator", f"High-risk, high-reward {n1}: among the top 10% for value gained, but his lost balls are costly."
    elif fin(o) and o >= 90 and v1 >= 80 and v2 >= 80:
        tid, text = "elite", f"Elite {NOUN[g]}: top-level {w1} and {w2}."
    elif fin(turn) and turn <= 25 and v1 >= 70:
        tid, text = "secure", f"Secure {n1} whose lost balls rarely cost much; also good at {w2}."
    elif v1 >= 80 and v2 < 50:
        tid, text = "specialist", f"Specialist {n1}: {w1} stands out, the rest is below the group's middle."
    elif v1 >= 70 and v2 >= 70:
        tid, text = "two_strengths", f"Strong at {w1} and {w2}."
    elif fin(o) and o < 25:
        tid, text = "below_level", f"Below his position's level on value added; best area: {w1}."
    else:
        tid, text = "default", f"Solid {NOUN[g]}; best areas: {w1} and {w2}."
    clause = None
    if top_risk and top_pct >= cut and tid != "high_risk_creator":
        clause = top_risk
        text += f" Watch: {RISK_PHRASE[top_risk]}."
    metrics = sorted({m for b in spec_blocks for m, _ in b["metrics"] if b["block"] in (s1, s2)} | set(tms if tid in ("high_risk_creator", "secure") else [])
                     | ({"gains_p90"} if tid == "high_risk_creator" else set()) | ({clause} if clause else set()))
    return {"template": tid, "scout": text, "metrics": metrics,
            "analyst": {"ovr": o, "s1": s1, "s1_rating": v1, "s2": s2, "s2_rating": v2, "gains_p90_pct": gains, "turnover_cost_pct": turn,
                        "turnover_cost_metrics": tms, "top_risk_flag": top_risk, "top_risk_pct": top_pct, "risk_clause": clause,
                        "blocks": dict(rated), "rules": "v3.1 (position relevance)"}}


def story_picks(X: pd.DataFrame, P: pd.DataFrame, F: dict, cfg: dict) -> dict:
    S = "2025-26"
    st = cfg["rules"]["stories"]
    PV = pd.read_parquet(ROOT / "data" / "par_v2" / "par_v2.parquet", columns=KEY + ["player_name", "team", "group", "PAR", "PAR_lo", "PAR_hi", "minutes"])
    PV = PV[PV.season == S]
    Q = X[X.season == S][KEY + ["turnover_cost_p90", "gains_p90"]].join(P[X.season == S][["turnover_cost_p90_pct", "gains_p90_pct"]])
    Q = PV.merge(Q, on=KEY, how="inner")
    ok_groups = [g for g in GROUPS if g not in ("CB", "GK") and any(v["role"] == "risk" and (m in TURNOVER_COST or m in PROMISING)
                                                                    for m, v in F["groups"][g]["used"].items())]
    C = Q[Q.group.isin(ok_groups) & (Q.turnover_cost_p90_pct >= 85) & (Q.gains_p90_pct >= 90)].sort_values("PAR", ascending=False)
    rr = None
    if len(C):
        t = C.iloc[0]
        rr = {"player_id": int(t.player_id), "team_id": int(t.team_id), "player_name": t.player_name, "team": t.team, "group": t.group,
              "PAR": float(t.PAR), "PAR_lo": float(t.PAR_lo), "PAR_hi": float(t.PAR_hi), "turnover_cost_p90": float(t.turnover_cost_p90),
              "turnover_cost_p90_pct": float(t.turnover_cost_p90_pct), "gains_p90": float(t.gains_p90), "gains_p90_pct": float(t.gains_p90_pct),
              "eligible_groups": ok_groups, "n_candidates": int(len(C)), "rule": st["risk_reward"],
              "candidates": C.head(5)[["player_name", "team", "group", "PAR", "turnover_cost_p90_pct", "gains_p90_pct"]].to_dict("records")}
    # club dependency
    deps = []
    for tid, d in PV.groupby("team_id"):
        pos = d.PAR.clip(lower=0).sum()
        m = d.sort_values("PAR", ascending=False).iloc[0]
        if pos > 0:
            deps.append({"team_id": int(tid), "team": m.team, "mvp_player_id": int(m.player_id), "mvp": m.player_name, "mvp_par": float(m.PAR),
                         "par_positive_sum": float(pos), "dependency": float(m.PAR / pos)})
    deps.sort(key=lambda d: -d["dependency"])
    # transfer room
    mk = ROOT / "app" / "data" / "market" / "bargains.json"
    if mk.exists():
        B = json.loads(mk.read_text(encoding="utf-8"))
        rows = [r for r in B.get("rows", []) if r.get("tier") == "Bargain"]
        tr = {"kind": "bargain", **rows[0]} if rows else None
    else:
        tr = None
    if tr is None:
        D = pd.read_parquet(ROOT / "data" / "par_v2" / "diamonds_2025_26_v2.parquet")
        b = D[D.diamond].sort_values("rank_overall").iloc[0]
        tr = {"kind": "hidden_gem", "player_id": int(b.player_id), "player_name": b.player_name, "team": b.team, "group": b.group, "age": int(b.age),
              "score_par38": float(b.score_par38), "score_lo90": None if pd.isna(b.score_lo90) else float(b.score_lo90),
              "score_hi90": None if pd.isna(b.score_hi90) else float(b.score_hi90), "rank_overall": int(b.rank_overall)}
    return {"season": S, "risk_reward": rr, "club_dependency": {**deps[0], "runner_up": deps[1], "rule": st["club_dependency"]},
            "transfer_room": {**tr, "rule": st["transfer_room"]}}


def stage_all():
    t0 = time.time()
    cfg = config()
    OUT.mkdir(parents=True, exist_ok=True)
    U = units()
    log(f"units {len(U)}")
    MM = match_minutes()
    PM = per_match_new(MM)
    log(f"per-match rows {len(PM)}")
    TC = stage_turnover_cost(U, PM)
    # every metric per unit: catalogue (positions v2.1) + new (turnover cost on unit minutes; promising and value gained/lost as before)
    S = PM.groupby(KEY)[["minutes", "pr_ended", "pr_exp", "gain", "loss"]].sum()
    PR = pd.read_parquet(ROOT / "data" / "promising" / "player_season.parquet", columns=["season", "player_id", "ended_p90", "above_p90"])
    X = U.merge(TC[KEY + TURNOVER_COST], on=KEY, how="left")
    X = X.merge(PR.rename(columns={"ended_p90": "promising_ended_p90", "above_p90": "promising_above_exp_p90"}), on=["season", "player_id"], how="left")
    X = X.reset_index(drop=True)
    X["peer"] = X.peer.fillna(False).astype(bool)
    # reliability: catalogue from positions v2.1 (same method), new metrics computed here
    rng = np.random.default_rng(20701)
    R0 = pd.read_csv(ROOT / "data" / "positions_v2_1" / "reliability.csv")
    R0["source"] = "positions v2.1 (data/positions_v2_1/reliability.csv)"
    RN = split_half_new(PM, U, rng)
    REL = pd.concat([R0[~R0.metric.isin(RN.metric)], RN], ignore_index=True)
    REL.to_csv(OUT / "relevance_reliability.csv", index=False, encoding="utf-8")
    log("reliability done")
    EV = evidence(X, REL, cfg)
    EV.to_csv(OUT / "relevance_evidence.csv", index=False, encoding="utf-8")
    F = final_matrix(EV, cfg)
    F["card_attributes"] = card_attributes(F, X)
    (OUT / "relevance_final.json").write_text(json.dumps(F, indent=1, ensure_ascii=False, default=float) + "\n", encoding="utf-8")
    log("evidence + final matrix done")
    allm = sorted({m for g in GROUPS for m in cfg["rules"]["matrix"][g]})
    P = percentiles(X, allm)
    cut = cfg["rules"]["apply"]["flag_from_pct"]
    RP = risk_profile(X, P, F, cut)
    RP.to_parquet(OUT / "risk_profile_v31.parquet", index=False)
    BR, spec = block_ratings(X, P, F)
    Rt = pd.read_parquet(ROOT / "app" / "data" / "par" / "ratings.parquet", columns=KEY + ["ovr"])
    Z = X[KEY + ["group", "peer", "player_name", "team"]].join(P.drop(columns=KEY + ["group", "peer"])).merge(BR, on=KEY).merge(Rt, on=KEY, how="left")
    S2 = pd.read_parquet(ROOT / "data" / "par_v2" / "scout_summaries_v2.parquet").set_index(KEY)
    rows = []
    for r in Z.to_dict("records"):
        if not r["peer"]:
            continue
        s = scout_summary(r, spec[r["group"]], r["group"], F, cut)
        if not s:
            continue
        k = (r["season"], r["player_id"], r["team_id"])
        rows.append({**{c: r[c] for c in KEY + ["player_name", "team", "group"]}, "template": s["template"], "scout": s["scout"],
                     "metrics": json.dumps(s["metrics"]), "analyst": json.dumps(s["analyst"], default=par._np),
                     "scout_v2": S2.scout.get(k), "template_v2": S2.template.get(k)})
    SS = pd.DataFrame(rows)
    SS["changed"] = SS.scout != SS.scout_v2
    SS.to_parquet(OUT / "scout_summaries_v31.parquet", index=False)
    SS[SS.changed][KEY + ["player_name", "team", "group", "template_v2", "scout_v2", "template", "scout"]].to_csv(
        OUT / "scout_changed_v31.csv", index=False, encoding="utf-8")
    CA = X[KEY + ["group"]].copy()
    CA["attributes"] = [json.dumps([{"metric": m, "value": None if pd.isna(X.at[i, m]) else float(X.at[i, m]),
                                     "percentile": None if pd.isna(P.at[i, f"{m}_pct"]) else float(P.at[i, f"{m}_pct"])}
                                    for m in F["card_attributes"][g]]) for i, g in zip(X.index, X.group)]
    CA.to_parquet(OUT / "card_attributes_v31.parquet", index=False)
    UM = X[KEY + ["group", "peer", "player_name", "team", "minutes"] + [m for m in allm if m in X]].join(P.drop(columns=KEY + ["group", "peer"]))
    UM.to_parquet(OUT / "unit_metrics_v31.parquet", index=False)
    SP = story_picks(X, P, F, cfg)
    (OUT / "story_picks.json").write_text(json.dumps(SP, indent=1, ensure_ascii=False, default=float) + "\n", encoding="utf-8")
    # rank correlation: turnover cost vs raw count (development peers)
    D = TC[TC.season.isin(DEV) & TC.peer]
    rc = {"all_peers": spearman(D.turnover_cost_p90, D.turnovers_p90),
          "within_group": {g: spearman(d.turnover_cost_p90, d.turnovers_p90) for g, d in D.groupby("group")},
          "percentile_within_group": spearman(D.turnover_cost_p90_pct, D.turnovers_p90_pct), "n": int(len(D))}
    dropped = EV[EV.relevant & ~EV.apply(lambda r: r.metric in F["groups"][r.group]["used"], axis=1)]
    summ = {"settings_sha256": cfg["settings_sha256"], "counts": {g: F["groups"][g]["counts"] for g in GROUPS},
            "card_attributes": F["card_attributes"], "rank_correlation_turnover_cost_vs_count": rc,
            "scout_summaries": {"n": int(len(SS)), "changed": int(SS.changed.sum()), "templates": SS.template.value_counts().to_dict()},
            "dropped_by_data_check": dropped[["group", "metric", "role", "reliability"]].to_dict("records"), "runtime_s": time.time() - t0}
    (OUT / "summary.json").write_text(json.dumps(summ, indent=1, default=float) + "\n", encoding="utf-8")
    log(f"done: {json.dumps(summ['counts'])}; rank corr {rc['all_peers']:.3f}; summaries changed {int(SS.changed.sum())}/{len(SS)}; "
        f"{time.time() - t0:.0f}s")


def stage_export():
    files = ["relevance_final.json", "relevance_evidence.csv", "risk_profile_v31.parquet", "scout_summaries_v31.parquet", "card_attributes_v31.parquet",
             "unit_metrics_v31.parquet", "story_picks.json", "summary.json", "turnover_cost.parquet"]
    APP_OUT.mkdir(parents=True, exist_ok=True)
    for f in files:
        shutil.copy2(OUT / f, APP_OUT / f)
    (APP_OUT / "meta.json").write_text(json.dumps({"settings_sha256": config()["settings_sha256"],
                                                   "files_sha256": {f: sha_file(APP_OUT / f) for f in files}}, indent=1), encoding="utf-8")
    log(f"exported {len(files)} files")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "all":
        stage_all()
        stage_export()
    else:
        {"build": stage_all, "export": stage_export}.get(cmd, lambda: print(__doc__))()
