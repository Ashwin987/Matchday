"""v6 Part 1: finishing / conversion (config/v6_prereg.json FINISHING, SHOT_SELECTION, TEAM_FINISHING).

    python src/v6_finishing.py

Models are fitted on 2024-25 + 2025-26 non-penalty shots only (pooled). Player values are pooled over the two development
seasons; 2026-27 rounds 1-10 shots are shown as context only. Outputs (data/v6/): finishing_players.parquet,
finishing_teams.parquet, finishing_summary.json.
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
PTS_PER_GOAL = 0.70


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def shots() -> pd.DataFrame:
    s = pd.read_parquet(ROOT / "data" / "model" / "xg_shots.parquet",
                        columns=["season", "match_id", "event_uid", "player_id", "player_name", "team_id", "team", "is_penalty", "goal", "situation"])
    xg = pd.read_parquet(ROOT / "data" / "model" / "xg_v1.2" / "xg_shot_predictions.parquet", columns=["event_uid", "xg"])
    s = s.merge(xg, on="event_uid")
    s = s[~s.is_penalty.astype(bool)].copy()
    s["season"] = c.season_fix(s.season)
    s["player_id"] = s.player_id.astype("int64")
    s["team_id"] = s.team_id.astype("int64")
    s["goal"] = s.goal.astype(int)
    sot = pd.read_parquet(ROOT / "data" / "positions" / "shots_on_target.parquet", columns=["event_uid"])
    ps = pd.read_parquet(ROOT / "data" / "positions" / "pred_PSxG.parquet", columns=["event_uid", "p_used"])
    s["on_target"] = s.event_uid.isin(set(sot.event_uid)).astype(int)
    s = s.merge(ps.rename(columns={"p_used": "psxg"}), on="event_uid", how="left")
    s.loc[s.on_target == 0, "psxg"] = np.nan
    m = c.matches()[["match_id", "date", "home_team_id", "away_team_id"]]
    s = s.merge(m, on="match_id", how="left")
    s["opp_id"] = np.where(s.team_id == s.home_team_id, s.away_team_id, s.home_team_id)
    s["lx"] = c.logit_clip(s.xg)
    return s


def fit_logit(d: pd.DataFrame, ycol: str, gcol: str):
    X = np.c_[np.ones(len(d)), d.lx.values]
    return c.LogitRI(d[ycol].values, X, d[gcol].values).fit()


def per100(d: pd.DataFrame, m, post: pd.DataFrame, gcol: str) -> pd.DataFrame:
    """Shrunk effect on the display scale: 100 * mean over his shots of [p(xG, b) - p(xG, 0)]."""
    eta = np.c_[np.ones(len(d)), d.lx.values] @ m.beta
    dd = d[[gcol]].assign(eta=eta).merge(post.rename(columns={"group": gcol}), on=gcol, how="left")
    base = c.expit(dd.eta)
    out = pd.DataFrame({gcol: dd[gcol],
                        "est": c.expit(dd.eta + dd.b) - base, "lo": c.expit(dd.eta + dd.b_lo) - base, "hi": c.expit(dd.eta + dd.b_hi) - base,
                        "fixed_p": base})
    g = out.groupby(gcol)
    return (g[["est", "lo", "hi"]].mean() * 100).join(g.fixed_p.mean()).join(post.set_index("group")[["b", "b_lo", "b_hi"]].rename_axis(gcol))


def fit_exec(d: pd.DataFrame, gcol: str):
    y = (d.psxg - d.xg).values
    X = np.ones((len(d), 1))
    res = c.lmm(y, X, X, d[gcol].values)
    ll0 = c.ols_ll(y, X)
    lr = 2 * (res.llf - ll0)
    var = float(np.asarray(res.cov_re)[0, 0])
    p = c.p_boundary(lr, 1) if var > 1e-12 else 0.5
    bl = c.lmm_blups(res, 1)
    bl["lo"] = bl.u0 - 1.645 * bl.u0_sd
    bl["hi"] = bl.u0 + 1.645 * bl.u0_sd
    return {"res": res, "lr": float(max(lr, 0)), "p": p, "var": var, "fe": float(res.fe_params[0]), "blups": bl}


def reliability(d: pd.DataFrame, gcol: str, kind: str, eligible: set) -> dict:
    d = d.copy()
    d["half"] = c.odd_even(d, gcol)
    est = []
    for h in (0, 1):
        dh = d[d.half == h]
        if kind == "exec":
            e = fit_exec(dh, gcol)["blups"].set_index("group").u0
        elif kind == "sel":
            e = dh.groupby(gcol).xg.mean()
        else:
            m = fit_logit(dh, "goal" if kind == "outcome" else "on_target", gcol)
            e = m.posterior().set_index("group").b
        est.append(e)
    j = pd.concat(est, axis=1, keys=["a", "b"]).loc[lambda x: x.index.isin(eligible)].dropna()
    return c.spearman_brown(j.a, j.b)


def verdict(p: float, rel: float) -> dict:
    real = bool(p < 0.05 and rel >= 0.4)
    return {"variance_supported": bool(p < 0.05), "reliability_ok": bool(rel >= 0.4), "real": real,
            "verdict": "real skill (variance supported and reliable)" if real else
            ("not shown to be a real skill: " + ("variance not supported" if p >= 0.05 else "") +
             ("; " if p >= 0.05 and rel < 0.4 else "") + ("reliability below 0.4" if rel < 0.4 else ""))}


def latest_units() -> pd.DataFrame:
    u = pd.read_parquet(ROOT / "data" / "positions" / "units.parquet")
    u = u.sort_values(["player_id", "season", "minutes"])
    return u


def main() -> int:
    P = c.prereg()
    s = shots()
    dev = s[s.season.isin(c.DEV)].copy()
    log("shots", len(s), "dev", len(dev))
    summary = {"provenance": c.provenance("src/v6_finishing.py", data="xg-v1.2 non-penalty shots 2024-25 + 2025-26 pooled; PSxG v2 (PSxG model test pending)"),
               "method": {**P["multilevel_method"], "gaussian": json.loads((c.ROOT / "config" / "v6_prereg.json").read_text(encoding="utf-8"))["amendment_1"]["change"],
                          "amendment": "amendment_1 (config/v6_prereg.json)"}, "n_shots": int(len(dev)), "n_on_target": int(dev.on_target.sum()), "models": {}}
    nshots = dev.groupby("player_id").size()
    elig = set(nshots[nshots >= 30].index)
    nsot = dev[dev.on_target == 1].groupby("player_id").size()
    elig_sot = set(nsot[nsot >= 15].index)

    out = {}
    for name, ycol in (("OUTCOME", "goal"), ("ON_TARGET", "on_target")):
        log("fit", name)
        m = fit_logit(dev, ycol, "player_id")
        post = m.posterior()
        rel = reliability(dev, "player_id", "outcome" if name == "OUTCOME" else "ontarget", elig)
        summary["models"][name] = {"formula": P["FINISHING"]["models"][name], "beta": m.beta.tolist(), "player_sd_logodds": m.s,
                                   "loglik": m.ll, "loglik_no_player": m.ll0, "lr": m.lr, "p": m.p, "reliability": rel,
                                   "n_players": int(m.J), **verdict(m.p, rel["reliability"])}
        out[name] = per100(dev, m, post, "player_id")
        log(name, "sd", round(m.s, 3), "p", m.p, "rel", rel)
    log("fit EXECUTION")
    sot = dev[dev.on_target == 1].dropna(subset=["psxg"])
    ex = fit_exec(sot, "player_id")
    rel = reliability(sot, "player_id", "exec", elig_sot)
    summary["models"]["EXECUTION"] = {"formula": P["FINISHING"]["models"]["EXECUTION"], "fixed_mean": ex["fe"], "player_var": ex["var"],
                                      "player_sd": float(np.sqrt(max(ex["var"], 0))), "lr": ex["lr"], "p": ex["p"], "reliability": rel,
                                      "n_players": int(sot.player_id.nunique()), "n_shots_on_target": int(len(sot)),
                                      "label": "PSxG model test pending", **verdict(ex["p"], rel["reliability"])}
    log("EXECUTION var", ex["var"], "p", ex["p"], "rel", rel)
    sel = reliability(dev, "player_id", "sel", elig)
    summary["models"]["SHOT_SELECTION"] = {"measure": "npxG per shot", "reliability": sel, "used": bool(sel["reliability"] >= 0.4)}
    log("SHOT_SELECTION rel", sel)

    # ---- player table (pooled development values) + 2026-27 context
    g = dev.groupby("player_id")
    T = pd.DataFrame({"shots": g.size(), "goals": g.goal.sum(), "npxg": g.xg.sum(), "sot": g.on_target.sum(),
                      "player_name": g.player_name.last()})
    T["conversion_pct"] = 100 * T.goals / T.shots
    T["goals_minus_npxg"] = T.goals - T.npxg
    T["npxg_per_shot"] = T.npxg / T.shots
    T["sot_pct"] = 100 * T.sot / T.shots
    o = out["OUTCOME"].rename(columns={"est": "finishing", "lo": "finishing_lo", "hi": "finishing_hi"})
    t = out["ON_TARGET"].rename(columns={"est": "on_target_skill", "lo": "on_target_skill_lo", "hi": "on_target_skill_hi", "fixed_p": "sot_exp_p"})
    T = T.join(o[["finishing", "finishing_lo", "finishing_hi"]]).join(t[["on_target_skill", "on_target_skill_lo", "on_target_skill_hi", "sot_exp_p"]])
    T["sot_pct_vs_exp"] = T.sot_pct - 100 * T.sot_exp_p
    eb = ex["blups"].set_index("group").rename_axis("player_id")
    T = T.join(eb[["u0", "lo", "hi"]].rename(columns={"u0": "execution", "lo": "execution_lo", "hi": "execution_hi"}))
    # shot-selection range: match bootstrap of npxG per shot
    pm = dev.groupby(["player_id", "match_id"]).agg(xg=("xg", "sum"), n=("xg", "size")).reset_index()
    se2 = c.boot_se2(pm, "player_id", "xg", "n", scale=1.0)
    T["npxg_per_shot_lo"] = T.npxg_per_shot - 1.645 * np.sqrt(se2.reindex(T.index))
    T["npxg_per_shot_hi"] = T.npxg_per_shot + 1.645 * np.sqrt(se2.reindex(T.index))
    cur = s[s.season == c.CUR].groupby("player_id").agg(cur_shots=("xg", "size"), cur_goals=("goal", "sum"), cur_npxg=("xg", "sum"))
    T = T.join(cur, how="outer")
    for col in ("shots", "goals", "npxg", "sot"):
        T[col] = T[col].fillna(0)
    nm = s.groupby("player_id").player_name.last()
    T["player_name"] = T.player_name.fillna(nm)
    for k, mname in (("finishing", "OUTCOME"), ("execution", "EXECUTION"), ("on_target_skill", "ON_TARGET")):
        T[f"{k}_status"] = "used" if summary["models"][mname]["real"] else "noisy"
    T["shot_selection_status"] = "used" if summary["models"]["SHOT_SELECTION"]["used"] else "noisy"
    lab_f = summary["models"]["OUTCOME"]["real"]
    lab_e = summary["models"]["EXECUTION"]["real"]
    T["clinical_finisher"] = bool(lab_f) & (T.finishing_lo > 0).fillna(False)
    T["strong_striker"] = bool(lab_e) & (T.execution_lo > 0).fillna(False)
    T = T.reset_index().rename(columns={"index": "player_id"})
    T["player_id"] = T.player_id.astype("int64")
    T["version"] = "v6-finishing"
    T.to_parquet(c.OUT / "finishing_players.parquet", index=False)
    summary["labels"] = {"clinical_finisher_allowed": bool(lab_f), "strong_striker_allowed": bool(lab_e),
                         "n_clinical_finisher": int(T.clinical_finisher.sum()), "n_strong_striker": int(T.strong_striker.sum())}
    log("players", len(T))

    # ---- teams (team-season random intercepts; dev fitted, 2026-27 posterior from dev parameters)
    s["ts"] = s.season + ":" + s.team_id.astype(str)
    dev = s[s.season.isin(c.DEV)].copy()
    tm = {}
    for name, ycol in (("OUTCOME", "goal"), ("ON_TARGET", "on_target")):
        m = fit_logit(dev, ycol, "ts")
        tm[name] = {"m": m}
        mm = c.LogitRI(s[ycol].values, np.c_[np.ones(len(s)), s.lx.values], s.ts.values)
        mm.beta, mm.s = m.beta, m.s
        tm[name]["tab"] = per100(s, mm, mm.posterior(), "ts")
        rel = reliability(dev, "ts", "outcome" if name == "OUTCOME" else "ontarget", set(dev.ts))
        summary["models"][f"TEAM_{name}"] = {"team_sd_logodds": m.s, "lr": m.lr, "p": m.p, "reliability": rel, **verdict(m.p, rel["reliability"])}
    sot_all = s[s.on_target == 1].dropna(subset=["psxg"])
    tex = fit_exec(sot_all[sot_all.season.isin(c.DEV)], "ts")
    rel = reliability(sot_all[sot_all.season.isin(c.DEV)], "ts", "exec", set(dev.ts))
    summary["models"]["TEAM_EXECUTION"] = {"team_var": tex["var"], "lr": tex["lr"], "p": tex["p"], "reliability": rel, **verdict(tex["p"], rel["reliability"])}
    # 2026-27 execution: normal posterior with dev variance
    v, fe = max(tex["var"], 0.0), tex["fe"]
    resid_var = float(tex["res"].scale)
    ge = sot_all.assign(r=sot_all.psxg - sot_all.xg - fe).groupby("ts").r.agg(["sum", "size"])
    shrink = v / (v + resid_var / ge["size"]) if v > 0 else 0 * ge["size"]
    exe = pd.DataFrame({"execution": shrink * ge["sum"] / ge["size"]})
    psd = np.sqrt(shrink * resid_var / ge["size"]) if v > 0 else 0 * ge["size"]
    exe["execution_lo"] = exe.execution - 1.645 * psd
    exe["execution_hi"] = exe.execution + 1.645 * psd

    g = s.groupby("ts")
    TT = pd.DataFrame({"season": g.season.first(), "team_id": g.team_id.first(), "team": g.team.last(), "shots": g.size(), "goals": g.goal.sum(),
                       "npxg": g.xg.sum(), "sot": g.on_target.sum()})
    TT["conversion_pct"] = 100 * TT.goals / TT.shots
    TT["npxg_per_shot"] = TT.npxg / TT.shots
    TT["goals_minus_npxg"] = TT.goals - TT.npxg
    TT["points_from_finishing"] = TT.goals_minus_npxg * PTS_PER_GOAL
    o = tm["OUTCOME"]["tab"].rename(columns={"est": "finishing", "lo": "finishing_lo", "hi": "finishing_hi"})
    t = tm["ON_TARGET"]["tab"].rename(columns={"est": "on_target_skill", "lo": "on_target_skill_lo", "hi": "on_target_skill_hi", "fixed_p": "sot_exp_p"})
    TT = TT.join(o[["finishing", "finishing_lo", "finishing_hi"]]).join(t[["on_target_skill", "on_target_skill_lo", "on_target_skill_hi", "sot_exp_p"]]).join(exe)
    TT["sot_pct_vs_exp"] = 100 * TT.sot / TT.shots - 100 * TT.sot_exp_p
    # goalkeeping: on-target non-penalty shots faced
    sa = sot_all.assign(def_ts=sot_all.season + ":" + sot_all.opp_id.astype("int64").astype(str))
    gk = sa.groupby("def_ts").agg(psxg_faced=("psxg", "sum"), goals_conceded_sot=("goal", "sum"), sot_faced=("goal", "size"))
    gk["goals_prevented"] = gk.psxg_faced - gk.goals_conceded_sot
    gk["points_from_goalkeeping"] = gk.goals_prevented * PTS_PER_GOAL
    TT = TT.join(gk)
    ft = c.final_tables()
    TT = TT.merge(ft[["season", "team_id", "rank", "pts"]], on=["season", "team_id"], how="left")
    TT["version"] = "v6-finishing"
    TT.to_parquet(c.OUT / "finishing_teams.parquet", index=False)
    summary["team_label"] = P["TEAM_FINISHING"]["label"]
    summary["points_per_goal"] = PTS_PER_GOAL
    c.dump("finishing_summary.json", summary)
    log("done; teams", len(TT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
