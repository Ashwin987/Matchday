"""PAR v2 fixes and npxG on the player card (data/par_v2/). Rules: config/par_v2_transitions.json (verified on every run).

    python src/par_v2.py snapshot    hashes of every earlier output -> data/par_v2/prior_file_hashes.json (before anything is computed)
    python src/par_v2.py par         (a) pooled replacement, (b) team baseline, (c) Scout top tier, (d) big-six diamonds rule + retro
    python src/par_v2.py npxg        npxG check (penalties excluded everywhere) and the card fields with 90% intervals
    python src/par_v2.py export      archive app/data (hashes) to app/data_archive/pre_par_v2/, write app/data/par_v2/
    python src/par_v2.py check       earlier outputs vs the snapshot

v1 outputs (data/par/) are read, never written. Players by player_id.
"""
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import par  # noqa: E402

OUT = ROOT / "data" / "par_v2"
CFG = ROOT / "config" / "par_v2_transitions.json"
DEV, CUR, KEY, GROUPS = par.DEV, par.CUR, par.KEY, par.GROUPS
NEW_DIRS = ("data/par_v2/", "data/transitions/", "data/promising/", "app/data/par_v2/", "app/data_archive/pre_par_v2/",
            "reports/visuals/par_v2/")
BIG6 = ["Arsenal", "Chelsea", "Liverpool", "Man City", "Man Utd", "Tottenham"]


def log(m):
    print(time.strftime("%H:%M:%S"), m, flush=True)


def rules() -> dict:
    body = json.loads(CFG.read_text(encoding="utf-8"))
    if hashlib.sha256(par.canon(body["rules"])).hexdigest() != body["settings_sha256"]:
        raise ValueError("config/par_v2_transitions.json changed after it was written")
    return body["rules"]


def sha() -> str:
    rules()
    return json.loads(CFG.read_text(encoding="utf-8"))["settings_sha256"]


def wjson(name, obj, out=OUT):
    out.mkdir(parents=True, exist_ok=True)
    (out / name).write_text(json.dumps(obj, indent=1, ensure_ascii=False, default=par._np) + "\n", encoding="utf-8", newline="\n")


def rjson(name, out=OUT):
    return json.loads((out / name).read_text(encoding="utf-8"))


# ------------------------------------------------------------------------------------------------ snapshot / check
def hash_tree() -> dict:
    res = {}
    for top in par.SNAP_DIRS:
        p = ROOT / top
        if not p.exists():
            continue
        for dp, _, fn in os.walk(p):
            if "__pycache__" in dp:
                continue
            for f in fn:
                fp = Path(dp) / f
                rel = fp.relative_to(ROOT).as_posix()
                if rel.startswith(NEW_DIRS) or rel == "config/par_v2_transitions.json":
                    continue
                res[rel] = par.sha_file(fp)
    return res


def stage_snapshot():
    f = OUT / "prior_file_hashes.json"
    if f.exists():
        raise SystemExit(f"{f} exists; never overwritten")
    h = hash_tree()
    wjson("prior_file_hashes.json", h)
    log(f"snapshot: {len(h)} files")


def stage_check() -> dict:
    prior = rjson("prior_file_hashes.json")
    now = hash_tree()
    res = {"files": len(prior), "changed": sorted(k for k in prior if k in now and now[k] != prior[k]),
           "missing": sorted(k for k in prior if k not in now), "added": sorted(k for k in now if k not in prior)}
    log(f"check: {len(prior)} earlier files, {len(res['changed'])} changed {res['changed']}, {len(res['missing'])} missing")
    return res


# ------------------------------------------------------------------------------------------------ (a) replacement
def levels_v2(U: pd.DataFrame, seasons=DEV, pseudo=1800.0) -> pd.DataFrame:
    rows = []
    d0 = U[U.season.isin(seasons)]
    for g, d in d0.groupby("group"):
        G = d.rating_value.sum() / d.minutes.sum() * 90
        f = d[(d.minutes >= 270) & (d.minutes < 900)]
        M = f.minutes.sum()
        R = f.rating_value.sum() / M * 90
        rows.append({"group": g, "pooled_seasons": "+".join(seasons), "group_mean_p90": G, "fringe_n": len(f), "fringe_minutes": M,
                     "replacement_raw_p90": R, "replacement_v2_p90": (M * R + pseudo * G) / (M + pseudo)})
    return pd.DataFrame(rows)


def dist(x: pd.Series) -> dict:
    return {"n": int(len(x)), "mean": float(x.mean()), "median": float(x.median()), "p10": float(x.quantile(.1)),
            "p90": float(x.quantile(.9)), "share_positive": float((x > 0).mean())}


def par_v2_table(T1: pd.DataFrame, L2: pd.DataFrame, draws: np.ndarray, bkd: dict) -> pd.DataFrame:
    """v1 rows with the replacement level swapped for v2 (average, b, k and draws unchanged)."""
    T = T1.copy()
    T["replacement_v1_p90"] = T.replacement_p90
    T["replacement_p90"] = T.group.map(L2.set_index("group").replacement_v2_p90)
    for sfx, B, kd in (("", bkd["B"], np.array(bkd["k"])), ("_reg", bkd["B_reg"], np.array(bkd["k_reg"]))):
        kb = B["k"] * B["b"]
        T[f"PAR_v1{sfx}"] = T[f"PAR{sfx}"]
        T[f"PAR{sfx}"] = (T.value_p90 - T.replacement_p90) * T.minutes / 90 * kb
        T[f"PAR_per38{sfx}"] = (T.value_p90 - T.replacement_p90) * 38 * kb
        T[f"PAR_per90{sfx}"] = T[f"PAR{sfx}"] / T.minutes * 90
        kbj = (kd * np.array(bkd["b"]))[None, :]
        for name, scale in (("PAR", T.minutes.values / 90), ("PAR_per38", np.full(len(T), 38.0))):
            X = (draws - T.replacement_p90.values[:, None]) * scale[:, None] * kbj
            T[f"{name}{sfx}_lo"], T[f"{name}{sfx}_hi"] = np.percentile(X, 5, axis=1), np.percentile(X, 95, axis=1)
    return T


def team_fit(T: pd.DataFrame, col: str) -> pd.DataFrame:
    TS = par.team_seasons()
    s = T[T.season.isin(DEV)].groupby(["season", "team_id"])[col].sum().rename("par_sum").reset_index()
    return TS.merge(s, on=["season", "team_id"])


def stage_par():
    R = rules()
    from scipy import stats
    T1 = pd.read_parquet(par.OUT / "par.parquet")
    D = pd.read_parquet(par.OUT / "value_p90_draws.parquet")
    assert (D[KEY].values == T1[KEY].values).all()
    draws = D[[f"d{j}" for j in range(200)]].to_numpy()
    bkd = par.rjson("bk_draws.json")
    U = par.units()
    L1 = pd.read_csv(par.OUT / "step3_levels.csv")
    L2 = levels_v2(U)
    T = par_v2_table(T1, L2, draws, bkd)
    OUT.mkdir(parents=True, exist_ok=True)
    T.to_parquet(OUT / "par_v2.parquet", index=False)
    L2.to_csv(OUT / "levels_v2.csv", index=False)
    lv = L1[L1.season.isin(DEV)].pivot(index="group", columns="season", values="replacement_p90").add_prefix("v1_")
    lv["v2_pooled"] = L2.set_index("group").replacement_v2_p90
    st = T[(T.season == "2025-26") & (T.group == "ST")]
    st900 = st[st.minutes >= 900]
    a = {"levels": lv.reset_index().to_dict("records"),
         "striker_2025_26_all_rows": {"v1": dist(st.PAR_v1), "v2": dist(st.PAR)},
         "striker_2025_26_900": {"v1": dist(st900.PAR_v1), "v2": dist(st900.PAR)}}
    # (b) team baseline
    V = team_fit(T, "PAR")
    V1 = team_fit(T1, "PAR")
    gap = V.points - V.par_sum
    c, se = float(gap.mean()), float(gap.std(ddof=1) / np.sqrt(len(gap)))
    t = stats.t.ppf(0.975, len(gap) - 1)
    pred2, pred1 = V.par_sum + c, V1.par_sum + 20
    loso = []
    for s in DEV:
        cc = gap[V.season != s].mean()
        loso.append(np.abs(V[V.season == s].par_sum + cc - V[V.season == s].points))
    b = {"c": c, "c_ci95": [c - t * se, c + t * se], "n": len(V),
         "v1": {"mae": float((pred1 - V1.points).abs().mean()), "r": float(np.corrcoef(pred1, V1.points)[0, 1]),
                "mean_error": float((pred1 - V1.points).mean())},
         "v2": {"mae": float((pred2 - V.points).abs().mean()), "r": float(np.corrcoef(pred2, V.points)[0, 1]),
                "mae_leave_one_season_out": float(pd.concat(loso).mean()),
                "by_season": {s: float((pred2 - V.points)[V.season == s].abs().mean()) for s in DEV}}}
    V.assign(pred_v2=pred2.values, pred_v1=pred1.values).to_csv(OUT / "team_baseline.csv", index=False)
    # (c) Scout summaries
    sc = scout_v2()
    # (d) diamonds
    d = diamonds_v2(T, L2)
    wjson("par_v2.json", {"settings_sha256": sha(), "rule": R["step1_par_v2"], "a_replacement": a, "b_team_baseline": b,
                          "c_scout": sc, "d_diamonds": d})
    log(f"(a) ST 2025-26 >=900 v1 {a['striker_2025_26_900']['v1']} v2 {a['striker_2025_26_900']['v2']}")
    log(f"(b) c {c:.2f} [{b['c_ci95'][0]:.2f}, {b['c_ci95'][1]:.2f}] MAE v1 {b['v1']['mae']:.2f} -> v2 {b['v2']['mae']:.2f} "
        f"(LOSO {b['v2']['mae_leave_one_season_out']:.2f})")
    log(f"(c) {sc['n_changed']} summaries changed")
    log(f"(d) {json.dumps(d['retro_check_v2'])}")


# ------------------------------------------------------------------------------------------------ (c) Scout top tier
def scout_summary_v2(row: dict, spec_blocks: list, group: str) -> dict:
    o = row.get("ovr")
    s = par.scout_summary(row, spec_blocks, group)
    if not s or o is None or not np.isfinite(o) or o < 95:
        if s:
            s["analyst"]["rules"] = "v2"
        return s
    a = s["analyst"]
    text = f"Elite {par.GROUP_NOUN[group]}: standout {a['s1'].lower()}."
    clause = a["top_risk_flag"] if (a["top_risk_flag"] and a["top_risk_pct"] >= 85) else None
    if clause:
        text += f" Watch: {par.RISK_PHRASE[clause]}."
    a["risk_clause"], a["rules"] = clause, "v2"
    return {"template": "elite_ovr", "scout": text, "analyst": a}


def check_summary_v2(s: dict) -> bool:
    a = s["analyst"]
    o = a["ovr"]
    if o is not None and np.isfinite(o) and o >= 95:
        want = a["top_risk_flag"] is not None and a["top_risk_pct"] >= 85
        return (s["template"] == "elite_ovr" and s["scout"].startswith("Elite ") and a["s1"].lower() in s["scout"]
                and (want == (a["risk_clause"] is not None)) and (("Watch:" in s["scout"]) == want)
                and max(a["blocks"].values()) == a["s1_rating"])
    return s["template"] != "elite_ovr" and par.check_summary(s)


def scout_v2() -> dict:
    X = pd.read_parquet(par.OUT / "ratings.parquet")
    spec = par.rjson("block_spec.json")
    S1 = pd.read_parquet(par.OUT / "scout_summaries.parquet").set_index(KEY)
    rows = []
    for r in X.to_dict("records"):
        if not r["peer"]:
            continue
        s = scout_summary_v2(r, spec[r["group"]], r["group"])
        if not s:
            continue
        k = (r["season"], r["player_id"], r["team_id"])
        rows.append({**{c: r[c] for c in KEY + ["player_name", "team", "group"]}, "template": s["template"], "scout": s["scout"],
                     "analyst": json.dumps(s["analyst"], default=par._np), "scout_v1": S1.scout.get(k), "template_v1": S1.template.get(k)})
    S = pd.DataFrame(rows)
    bad = [i for i, r in S.iterrows() if not check_summary_v2({"template": r.template, "scout": r.scout, "analyst": json.loads(r.analyst)})]
    assert not bad, f"{len(bad)} inconsistent"
    S["changed"] = S.scout != S.scout_v1
    S.to_parquet(OUT / "scout_summaries_v2.parquet", index=False)
    ch = S[S.changed]
    ch[KEY + ["player_name", "team", "group", "template_v1", "scout_v1", "template", "scout"]].to_csv(OUT / "scout_changed.csv", index=False)
    return {"n": len(S), "n_changed": int(len(ch)), "changed": ch[["season", "player_name", "team", "scout_v1", "scout"]].to_dict("records"),
            "templates": S.template.value_counts().to_dict()}


# ------------------------------------------------------------------------------------------------ (d) diamonds
def diamonds_v2(T: pd.DataFrame, L2: pd.DataFrame) -> dict:
    R = par.rules()
    ages = pd.read_parquet(par.OUT / "ages_end_of_season.parquet")
    names = json.loads((ROOT / "data" / "roles" / "role_names_draft.json").read_text(encoding="utf-8"))["names"]
    RP = pd.read_parquet(par.OUT / "risk_percentiles.parquet")
    out = {}

    def run(S, Tm, B, Lp):
        L = pd.read_csv(par.OUT / "step3_levels.csv")
        L = L[L.season == S].copy()
        L["replacement_p90"] = L.group.map(Lp.set_index("group").replacement_v2_p90)
        el, E, meta = par.diamonds(S, Tm[Tm.season == S], L, B, ages, RP[RP.season == S], names, R)
        E = E.copy()
        E["eligible_v1_rule"] = E.eligible
        E["eligible"] = (E.age <= 24) & ~E.team.isin(BIG6)
        el2 = E[E.eligible].sort_values("score_par38", ascending=False).reset_index(drop=True)
        el2["rank_overall"] = np.arange(1, len(el2) + 1)
        el2["rank_in_group"] = el2.groupby("group").cumcount() + 1
        el2["top10"], el2["top5_group"] = el2.rank_overall <= 10, el2.rank_in_group <= 5
        el2["diamond"] = el2.top10 | el2.top5_group
        meta.update(n_eligible_v2=len(el2), n_diamonds_v2=int(el2.diamond.sum()), rule_v2="age <= 24, >= 900 minutes, not a big-six club")
        return el, el2, meta

    main_v1, main_v2, meta = run("2025-26", T, par.bk(), L2)
    main_v1.to_parquet(OUT / "diamonds_2025_26_v1rule_v2levels.parquet", index=False)
    main_v2.to_parquet(OUT / "diamonds_2025_26_v2.parquet", index=False)
    out["main_meta"] = meta
    out["main_v2_list"] = main_v2[main_v2.diamond][["rank_overall", "rank_in_group", "player_name", "team", "group", "age", "score_par38"]].to_dict("records")
    out["main_v1rule_list"] = main_v1[main_v1.diamond][["rank_overall", "player_name", "team", "group", "age", "score_par38"]].to_dict("records")
    U = par.units()
    L24 = levels_v2(U, ["2024-25"])
    B24 = par.bk(["2024-25"])
    r1, r2, rmeta = run("2024-25", T, B24, L24)
    out["retro_meta"] = rmeta
    nx = T[T.season == "2025-26"]
    agg = nx.groupby("player_id").agg(minutes=("minutes", "sum"), value=("rating_value", "sum")).reset_index()
    agg["v90"] = agg.value / agg.minutes * 90
    agg["group"] = agg.player_id.map(nx.sort_values("minutes").groupby("player_id").group.last())
    reg = agg[agg.minutes >= 900].copy()
    reg["top20"] = reg.groupby("group").v90.transform(lambda v: v >= v.quantile(0.8))
    top = reg.set_index("player_id").top20
    for tag, r in (("v1", r1), ("v2", r2)):
        r = r.copy()
        r["played_900_next"] = r.player_id.isin(reg.player_id)
        r["top20_next"] = r.player_id.map(top)
        r.to_parquet(OUT / f"diamonds_2024_25_retro_{tag}rule.parquet", index=False)
        dd, nd = r[r.diamond & r.played_900_next], r[~r.diamond & r.played_900_next]
        k1, n1, k2, n2 = int(dd.top20_next.sum()), len(dd), int(nd.top20_next.sum()), len(nd)
        out[f"retro_check_{tag}"] = {"diamonds": {"n_list": int(r.diamond.sum()), "n_900_next": n1, "top20": k1, "share": k1 / n1 if n1 else None,
                                                  "ci95": par.wilson(k1, n1)},
                                     "non_diamonds": {"n_eligible": int((~r.diamond).sum()), "n_900_next": n2, "top20": k2,
                                                      "share": k2 / n2 if n2 else None, "ci95": par.wilson(k2, n2)},
                                     "difference": {"value": (k1 / n1 - k2 / n2) if n1 and n2 else None,
                                                    "ci95_newcombe": par.newcombe(k1, n1, k2, n2) if n1 and n2 else None}}
    return out


# ------------------------------------------------------------------------------------------------ Step 2: npxG
def shots() -> pd.DataFrame:
    xs = pd.read_parquet(ROOT / "data" / "model" / "xg_shots.parquet",
                         columns=["season", "match_id", "event_uid", "player_id", "team_id", "assist_player_id", "is_penalty", "goal", "situation"])
    xg = pd.read_parquet(ROOT / "data" / "model" / "xg_v1.2" / "xg_shot_predictions.parquet", columns=["event_uid", "xg"])
    xs = xs.merge(xg, on="event_uid", how="inner")
    xs["season"] = par.season_fix(xs.season.astype(str))
    xs = xs[xs.match_id.isin(set(par.allowed().match_id))]
    return xs.astype({"player_id": "int64", "team_id": "int64"})


def stage_npxg():
    R = rules()
    S = shots()
    np_ = S[~S.is_penalty.astype(bool)]
    K = KEY
    g = np_.groupby(K).agg(np_shots=("event_uid", "size"), npxg=("xg", "sum"), np_goals=("goal", "sum")).reset_index()
    a = np_[np_.assist_player_id.notna()].astype({"assist_player_id": "int64"})
    xa = a.groupby(["season", "assist_player_id", "team_id"]).xg.sum().rename("xa").reset_index().rename(columns={"assist_player_id": "player_id"})
    U = par.units()[KEY + ["player_name", "team", "group", "minutes"]]
    C = U.merge(g, on=K, how="left").merge(xa, on=K, how="left").fillna({"np_shots": 0, "npxg": 0.0, "np_goals": 0, "xa": 0.0})
    # checks against exported metrics
    M = pd.read_parquet(ROOT / "app" / "data" / "v2" / "positions_metrics.parquet")
    chk = M[KEY + ["minutes", "npxg_p90", "xg_per_shot", "goals_minus_xg_p90", "xa_p90", "set_piece_npxg_p90"]].merge(
        C[KEY + ["npxg", "np_shots", "np_goals", "xa"]], on=KEY, how="inner")
    sp = np_[np_.situation.isin(["corner", "other set piece"])].groupby(K).xg.sum().rename("sp").reset_index()
    chk = chk.merge(sp, on=K, how="left").fillna({"sp": 0.0})
    pen = S[S.is_penalty.astype(bool)].groupby(K).xg.sum().rename("pen_xg").reset_index()
    chk = chk.merge(pen, on=K, how="left").fillna({"pen_xg": 0.0})

    def cmp(name, ours, theirs, with_pen=None):
        m = theirs.notna()
        d = {"metric": name, "n": int(m.sum()), "max_abs_diff_vs_non_penalty": float((ours[m] - theirs[m]).abs().max())}
        if with_pen is not None:
            hp = m & (chk.pen_xg > 0)
            d["players_with_penalties"] = int(hp.sum())
            d["max_abs_diff_vs_including_penalties"] = float((with_pen[hp] - theirs[hp]).abs().max()) if hp.any() else None
        d["penalties_excluded"] = d["max_abs_diff_vs_non_penalty"] < 1e-6
        return d

    p90 = 90 / chk.minutes
    res = [cmp("positions v2 npxg_p90", chk.npxg * p90, chk.npxg_p90, (chk.npxg + chk.pen_xg) * p90),
           cmp("positions v2 xg_per_shot (npxG per shot)", chk.npxg / chk.np_shots.where(chk.np_shots > 0), chk.xg_per_shot),
           cmp("positions v2 goals_minus_xg_p90", (chk.np_goals - chk.npxg) * p90, chk.goals_minus_xg_p90),
           cmp("positions v2 xa_p90 (non-penalty)", chk.xa * p90, chk.xa_p90),
           cmp("positions v2 set_piece_npxg_p90", chk.sp * p90, chk.set_piece_npxg_p90)]
    px = pd.read_parquet(ROOT / "app" / "data" / "player_xg.parquet")
    v1 = pd.read_parquet(ROOT / "data" / "model" / "xg_shot_predictions.parquet", columns=["event_uid", "xg"]).rename(columns={"xg": "xg_v1"})
    S1 = S.merge(v1, on="event_uid", how="inner")
    np1 = S1[~S1.is_penalty.astype(bool)].groupby(K).xg_v1.sum().rename("np_v1")
    all1 = S1.groupby(K).xg_v1.sum().rename("all_v1")
    pc = px.merge(np1.reset_index(), on=K, how="left").merge(all1.reset_index(), on=K, how="left").fillna({"np_v1": 0.0, "all_v1": 0.0})
    hp = (pc.all_v1 - pc.np_v1) > 1e-9
    d = {"metric": "app player_xg npxg (players page; built from xg-v1, the earlier xG model)", "n": int(len(pc)),
         "max_abs_diff_vs_non_penalty": float((pc.npxg - pc.np_v1).abs().max()),
         "players_with_penalties": int(hp.sum()),
         "max_abs_diff_vs_including_penalties": float((pc.npxg - pc.all_v1)[hp].abs().max()) if hp.any() else None,
         "model_version_note": "xg-v1, not xg-v1.2: the new card fields use xg-v1.2"}
    d["penalties_excluded"] = d["max_abs_diff_vs_non_penalty"] < 1e-6
    res.append(d)
    tdT = pd.read_parquet(ROOT / "data" / "turnover_danger" / "turnovers.parquet", columns=["xg_a", "shot_a"])
    res.append({"metric": "turnover danger xg_a / xg_b (opponent npxG after turnovers)", "penalties_excluded": True,
                "how": "built from actions_v2 shots with is_penalty == False (src/turnover_danger.py stage_build); verified by its tests"})
    res.append({"metric": "team-season xG difference (club data, PAR k)", "penalties_excluded": True,
                "how": "npxg_for / npxg_against of data/model/xg_v1.2/team_match_xg.parquet"})
    # card fields with 90% bootstrap interval of non-penalty goals - npxG
    rng = np.random.default_rng(R["seeds"]["npxg_boot"])
    shots_by = {k: (gr.goal.to_numpy(float) - gr.xg.to_numpy()) for k, gr in np_.groupby(K)}
    lo, hi = [], []
    for k in map(tuple, C[K].values):
        v = shots_by.get(k)
        if v is None or len(v) == 0:
            lo.append(0.0), hi.append(0.0)
            continue
        bs = v[rng.integers(0, len(v), (2000, len(v)))].sum(1)
        lo.append(float(np.percentile(bs, 5))), hi.append(float(np.percentile(bs, 95)))
    C["npxg_p90"] = C.npxg / C.minutes * 90
    C["npxg_per_shot"] = C.npxg / C.np_shots.where(C.np_shots > 0)
    C["goals_minus_npxg"] = C.np_goals - C.npxg
    C["goals_minus_npxg_lo90"], C["goals_minus_npxg_hi90"] = lo, hi
    C["goals_minus_npxg_p90"] = C.goals_minus_npxg / C.minutes * 90
    C["label"] = np.where(C.season == CUR, "2026-27 rounds 1-10", "development")
    C.to_parquet(OUT / "player_npxg_card.parquet", index=False)
    wjson("npxg_check.json", {"settings_sha256": sha(), "checks": res,
                              "all_excluded": all(r.get("penalties_excluded") for r in res)})
    for r in res:
        log(f"{r['metric']}: excluded={r.get('penalties_excluded')} {r.get('max_abs_diff_vs_non_penalty', '')}")


# ------------------------------------------------------------------------------------------------ plain language v2
NEW_METRICS = [
    ("npxg_p90", "Chance quality (shots)", "Expected goals of his non-penalty shots per 90 (xg-v1.2).", "good", "npxG per 90, penalties excluded"),
    ("npxg_per_shot", "Average chance quality", "Average expected-goal value of his non-penalty shots.", "good", "npxG per non-penalty shot"),
    ("goals_minus_npxg", "Finishing above expected", "Non-penalty goals minus expected goals, with a 90% range; noisy over one season.", "good",
     "non-penalty goals - npxG (xg-v1.2), 90% shot bootstrap"),
    ("above_regain5", "Counter-press wins", "Times his team won the ball back within 5 seconds of his turnovers, beyond expectations, per 100 turnovers.",
     "good", "regain within 5 s, actual - expected per 100 turnovers"),
    ("above_progression_m", "Ground given up after losing the ball", "Metres the opponent gained toward goal in the 10 seconds after his turnovers, beyond expectations, per 100 turnovers.",
     "bad", "opponent progression (m) in 10 s, actual - expected per 100 turnovers"),
    ("above_final_third", "Opponent reached the final third", "Turnovers after which the opponent reached the final third within 10 seconds, beyond expectations, per 100.",
     "bad", "final third reached, actual - expected per 100 turnovers"),
    ("above_box", "Opponent reached the box", "Turnovers after which the opponent reached the box within 10 seconds, beyond expectations, per 100.", "bad",
     "box reached, actual - expected per 100 turnovers"),
    ("above_foul10", "Fouls to stop the break", "Fouls by his team within 10 seconds of his turnovers, beyond expectations, per 100 (event data cannot tell tactical fouls apart).",
     "neutral", "foul by the losing team within 10 s, actual - expected per 100 turnovers"),
    ("above_scramble_x", "Defending without running back", "How far from its own goal his team made its first defensive action after his turnovers, compared with expectations (higher = less running back).",
     "good", "x of the losing team's first defensive action, actual - expected (m)"),
    ("rest_defence_score", "Rest defence", "How well a team stops attacks after losing the ball, compared with what the turnover locations would predict (on-ball events only).",
     "good", "mean z of regain5 (+), progression (-), box (-), npxG conceded (-), actual - expected"),
    ("ended_p90", "Promising attacks ended", "Attacks with a real chance of a goal that ended without a shot on his failed action or turnover, per 90.", "bad",
     "promising possessions ended per 90 (threshold chosen by reliability)"),
    ("above_p90", "Promising attacks ended beyond expectations", "Promising attacks he ended per 90 minus what was expected from the situations he was in.", "bad",
     "ended - expected per 90"),
]


def stage_language():
    R = rules()
    base = json.loads((ROOT / "app" / "content" / "plain_language.json").read_text(encoding="utf-8"))
    vw = base["verdict_words"]
    have = {m["key"] for m in base["metrics"]}
    metrics = base["metrics"] + [{"key": k, "plain_name": a, "meaning": b, "higher_is": c, "technical_name": d, "source": "par v2 / transitions / promising"}
                                 for k, a, b, c, d in NEW_METRICS if k not in have]
    pv2 = rjson("par_v2.json")
    TS = json.loads((ROOT / "data" / "transitions" / "summary.json").read_text(encoding="utf-8"))
    PS = json.loads((ROOT / "data" / "promising" / "summary.json").read_text(encoding="utf-8"))
    b = pv2["b_team_baseline"]
    f = [{"id": "par_v2_baseline", "title": "A fixed 20-point floor was too low", "verdict": "DESCRIPTIVE",
          "scout": f"A squad of fringe players is worth about {b['c']:.0f} points, not 20; with that floor squad PAR misses the table by about {b['v2']['mae']:.0f} points.",
          "analyst": f"c = {b['c']:.2f}, 95% [{b['c_ci95'][0]:.2f}, {b['c_ci95'][1]:.2f}]; MAE v1 {b['v1']['mae']:.2f} -> v2 {b['v2']['mae']:.2f} "
                     f"(leave-one-season-out {b['v2']['mae_leave_one_season_out']:.2f}); r {b['v2']['r']:.3f}.", "source": "data/par_v2/par_v2.json"}]
    var = TS["variance"]
    tr_ = TS["units"]["team_reliability"]
    pr_ = TS["units"]["player_reliability"]
    f.append({"id": "transitions_team_vs_player", "title": "After a turnover, the team matters more than the player", "verdict": "DESCRIPTIVE",
              "scout": "What happens after a player loses the ball depends more on his team's set-up than on him; player-level numbers here are mostly noise.",
              "analyst": "; ".join(f"{k}: team {v['share_team_season']:.4f}, player {v['share_player']:.4f} of variance, team/(team+player) "
                                   f"{v['team_share_of_between']:.2f}; split-half r team {tr_[k]['r']:.2f}, player {pr_[k]['r']:.2f}" for k, v in var.items()) + ".",
              "source": "data/transitions/summary.json"})
    rel = PS["reliability"]
    f.append({"id": "promising_reliability", "title": "Ending promising attacks is a stable habit", "verdict": "DESCRIPTIVE",
              "scout": f"How often a player ends promising attacks repeats from one half of the season to the other (r {rel['ended_p90']['r']:.2f}), "
                       f"partly because it follows how much of the ball he gets.",
              "analyst": f"threshold {PS['threshold']['chosen']}; split-half r ended per 90 {rel['ended_p90']['r']:.3f} [{rel['ended_p90']['r_90'][0]:.3f}, "
                         f"{rel['ended_p90']['r_90'][1]:.3f}]; above expected per 90 {rel['above_p90']['r']:.3f} [{rel['above_p90']['r_90'][0]:.3f}, "
                         f"{rel['above_p90']['r_90'][1]:.3f}].", "source": "data/promising/summary.json"})
    for x in f:
        x["verdict_plain"] = vw[x["verdict"]]
    out = {**base, "version": "plain-language-v2", "settings": "config/par_v2_transitions.json (+ v1 settings)", "metrics": metrics,
           "findings": base["findings"] + f, "off_ball_note": R["data"]["off_ball_note"],
           "scout_templates": [R["step1_par_v2"]["c_scout"]["new_first_rule"]] + base["scout_templates"]}
    (ROOT / "app" / "content" / "plain_language_v2.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=par._np) + "\n",
                                                                       encoding="utf-8", newline="\n")
    log(f"plain language v2: {len(metrics)} metrics, {len(out['findings'])} findings")


# ------------------------------------------------------------------------------------------------ export
APP = ROOT / "app" / "data" / "par_v2"
ARCH = ROOT / "app" / "data_archive" / "pre_par_v2"


def stage_export():
    rules()
    if not APP.exists():
        if ARCH.exists():
            raise SystemExit(f"{ARCH} exists; never overwritten")
        src = ROOT / "app" / "data"
        files = sorted(p for p in src.rglob("*") if p.is_file())
        before = {p.relative_to(src).as_posix(): par.sha_file(p) for p in files}
        for p in files:
            q = ARCH / p.relative_to(src)
            q.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, q)
        after = {p.relative_to(ARCH).as_posix(): par.sha_file(p) for p in sorted(ARCH.rglob("*")) if p.is_file()}
        assert before == after
        (ARCH / "archive_hashes.json").write_text(json.dumps({"archived": "before the PAR v2 / transitions export", "files": before}, indent=1),
                                                  encoding="utf-8")
        log(f"archived {len(before)} files")
    APP.mkdir(parents=True, exist_ok=True)
    TR, PR = ROOT / "data" / "transitions", ROOT / "data" / "promising"
    copies = {OUT / "par_v2.parquet": "par_v2.parquet", OUT / "scout_summaries_v2.parquet": "scout_summaries_v2.parquet",
              OUT / "diamonds_2025_26_v2.parquet": "diamonds_2025_26_v2.parquet",
              OUT / "diamonds_2024_25_retro_v2rule.parquet": "diamonds_2024_25_retro_v2rule.parquet",
              OUT / "player_npxg_card.parquet": "player_npxg_card.parquet", OUT / "par_v2.json": "par_v2.json",
              OUT / "npxg_check.json": "npxg_check.json",
              TR / "team_season.parquet": "rest_defence_team_season.parquet", TR / "player_season.parquet": "transitions_player_season.parquet",
              TR / "summary.json": "transitions_summary.json", PR / "player_season.parquet": "promising_player_season.parquet",
              PR / "summary.json": "promising_summary.json"}
    for a, b in copies.items():
        shutil.copy2(a, APP / b)
    h = {p.relative_to(ROOT).as_posix(): par.sha_file(p) for p in sorted(APP.rglob("*")) if p.is_file()}
    wjson("export_hashes.json", {"settings_sha256": sha(), "files": h})
    log(f"exported {len(h)} files")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    {"snapshot": stage_snapshot, "check": stage_check, "par": stage_par, "npxg": stage_npxg, "export": stage_export,
     "language": stage_language}.get(cmd, lambda: print(__doc__))()
