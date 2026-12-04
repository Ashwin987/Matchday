"""Promising attacks ended (data/promising/). Rules: config/par_v2_transitions.json step4 (verified on every run).

    python src/promising.py build     possessions, promising flags at every threshold, who ended them, involvements
    python src/promising.py choose    split-half reliability of ended per 90 at each threshold; the chosen threshold
    python src/promising.py cv        expected model at the chosen threshold (same folds and keep rule as turnover danger)
    python src/promising.py players   per player-season outputs, intervals, percentiles, reliability, named players

A possession is promising when the highest pv-v1.2 P(scores) of its team's actions reaches the threshold and the team has no
shot in it. The player who made the team's last action, if it failed (or a later counted turnover), ended it.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import par_v2  # noqa: E402
import turnover_danger as td  # noqa: E402

OUT = ROOT / "data" / "promising"
DEV, CUR = td.DEV, td.TEST
N_BOOT = 1000
FEATS = td.NUM + ["p_scores"]


def log(m):
    print(time.strftime("%H:%M:%S"), m, flush=True)


def cfg():
    return par_v2.rules()["step4_promising"]


class PHGBM(td.HGBM):
    def _x(self, d, fit=False):
        X = d[FEATS].astype(float).copy()
        for c in td.CAT:
            if fit:
                setattr(self, f"lv_{c}", sorted(d[c].astype(str).unique()))
            for lv in getattr(self, f"lv_{c}"):
                X[f"{c}={lv}"] = (d[c].astype(str) == lv).astype(float)
        return X.values


class PCalibrated(td.Calibrated):
    def fit(self, d, y):
        import xg_model
        from sklearn.isotonic import IsotonicRegression
        f = d.match_id.map(xg_model.make_folds(d.match_id, k=5, seed=td.SEED_INNER)).values
        inner = np.full(len(d), np.nan)
        for k in range(5):
            tr, te = f != k, f == k
            inner[te] = PHGBM(self.binary).fit(d[tr], y[tr]).predict(d[te])
        self.iso = IsotonicRegression(out_of_bounds="clip", y_min=1e-4, y_max=1 - 1e-4).fit(inner, y)
        self.m = PHGBM(self.binary).fit(d, y)
        return self


# ------------------------------------------------------------------------------------------------ build
def stage_build():
    C = cfg()
    OUT.mkdir(parents=True, exist_ok=True)
    A = pd.read_parquet(ROOT / "app" / "data" / "v2" / "actions_v2.parquet",
                        columns=["match_id", "season", "action_seq", "t", "team_id", "player_id", "type", "result", "x", "y", "possession_id",
                                 "phase_v1_5", "home_team_id", "score_home", "score_away"])
    pv = pd.read_parquet(ROOT / "data" / "model" / "pv_v1_2" / "action_values.parquet", columns=["match_id", "action_seq", "p_scores"])
    A = A.merge(pv, on=["match_id", "action_seq"], how="left").astype({"t": "float64", "match_id": "int64", "team_id": "int64"})
    import roles
    A = A[A.match_id.isin(set(roles.allowed_matches().match_id))]
    A = A.sort_values(["match_id", "action_seq"]).reset_index(drop=True)
    pteam = A.groupby("possession_id").team_id.first()
    A["pteam"] = A.possession_id.map(pteam)
    R = A[A.team_id == A.pteam].copy()
    P = R.groupby("possession_id").agg(match_id=("match_id", "first"), season=("season", "first"), team_id=("team_id", "first"),
                                       max_p=("p_scores", "max"), has_shot=("type", lambda s: (s == "shot").any()),
                                       n_actions=("action_seq", "size")).reset_index()
    last = R.groupby("possession_id").tail(1).set_index("possession_id")
    P["last_seq"], P["last_t"] = P.possession_id.map(last.action_seq), P.possession_id.map(last.t)
    P["last_fail"] = P.possession_id.map(last.result == "fail").astype(bool)
    P["last_player"] = P.possession_id.map(last.player_id)
    tu = td.counted()[["own_possession", "team_id", "player_id", "t", "kind"]]
    tu = tu.sort_values("t").groupby("own_possession").tail(1).set_index("own_possession")
    P["tu_t"], P["tu_player"], P["tu_team"] = P.possession_id.map(tu.t), P.possession_id.map(tu.player_id), P.possession_id.map(tu.team_id)
    use_tu = P.tu_t.notna() & (P.tu_team == P.team_id) & (P.tu_t >= P.last_t)
    P["ended_by"] = np.where(use_tu, P.tu_player, np.where(P.last_fail, P.last_player, np.nan))
    P["ended_how"] = np.where(use_tu, "turnover", np.where(P.last_fail, "failed action", "not ended by a player"))
    for th in C["thresholds"]:
        P[f"promising_{th}"] = (P.max_p >= th) & ~P.has_shot
    P.to_parquet(OUT / "possessions.parquet", index=False)
    # each player's last action in each possession (for involvements and the expected model)
    st = pd.read_parquet(ROOT / "data" / "context" / "style_ratings_prematch.parquet", columns=["match_id", "team_id", "metric", "a_mean"])
    st = st[st.metric.str.match(r"^axis\d$")].pivot_table(index=["match_id", "team_id"], columns="metric", values="a_mean").reset_index()
    I = R.groupby(["possession_id", "player_id"]).tail(1).copy()
    I = I[I.player_id.notna()].astype({"player_id": "int64"})
    I["home"] = (I.team_id == I.home_team_id).astype(int)
    diff = (I.score_home - I.score_away).fillna(0)
    I["game_state"] = np.where(I.home == 1, diff, -diff).clip(-2, 2)
    m = pd.read_parquet(ROOT / "data" / "clean" / "matches_all.parquet", columns=["match_id", "home_team_id", "away_team_id"])
    I = I.merge(m.rename(columns={"home_team_id": "h", "away_team_id": "a"}), on="match_id", how="left")
    I["opp_id"] = np.where(I.team_id == I.h, I.a, I.h)
    I = I.merge(st.rename(columns={f"axis{i}": f"own_axis{i}" for i in range(1, 6)}), on=["match_id", "team_id"], how="left")
    I = I.merge(st.rename(columns={"team_id": "opp_id", **{f"axis{i}": f"opp_axis{i}" for i in range(1, 6)}}), on=["match_id", "opp_id"], how="left")
    I["kind"], I["phase"] = I.type, I.phase_v1_5.fillna("unknown")
    # players who lost the ball by miscontrol / dispossession often have no on-ball action of their own in the possession
    # (those events are not in the actions table): add the turnover itself as their involvement so the ending is counted.
    tu_all = td.counted()
    tu_last = tu_all.sort_values("t").groupby("own_possession").tail(1)
    ended_tu = P[use_tu][["possession_id", "tu_player"]].dropna().astype({"tu_player": "int64"})
    have = pd.MultiIndex.from_frame(I[["possession_id", "player_id"]])
    miss = ended_tu[~pd.MultiIndex.from_frame(ended_tu.rename(columns={"tu_player": "player_id"})).isin(have)]
    add = tu_last[tu_last.own_possession.isin(miss.possession_id)].rename(columns={"own_possession": "possession_id"})
    add = add[["possession_id", "match_id", "season", "t", "team_id", "player_id", "x", "y", "kind", "phase", "home", "game_state"]
              + [f"own_axis{i}" for i in range(1, 6)] + [f"opp_axis{i}" for i in range(1, 6)] + ["opp_id"]].copy()
    add = add.astype({"match_id": "int64", "team_id": "int64", "player_id": "int64"})
    add["p_scores"] = add.possession_id.map(last.p_scores)
    add["type"], add["result"], add["phase"], add["from_turnover_event"] = add.kind, "fail", add.phase.fillna("unknown"), True
    I["from_turnover_event"] = False
    I = pd.concat([I, add], ignore_index=True)
    log(f"added {len(add)} turnover-event involvements for players with no on-ball action in the possession")
    I = I.merge(P[["possession_id", "max_p", "has_shot", "ended_by"]], on="possession_id", how="left")
    I["ended"] = (I.ended_by == I.player_id).astype(int)
    I.drop(columns=["h", "a", "score_home", "score_away"]).to_parquet(OUT / "involvements.parquet", index=False)
    s = {str(th): {"promising": int(P[f"promising_{th}"].sum()), "share_of_possessions": float(P[f"promising_{th}"].mean()),
                   "ended_by_a_player": float(P[P[f"promising_{th}"]].ended_by.notna().mean())} for th in C["thresholds"]}
    par_v2.wjson("build_summary.json", {"settings_sha256": par_v2.sha(), "possessions": len(P), "involvements": len(I), "by_threshold": s}, OUT)
    log(json.dumps(s))


# ------------------------------------------------------------------------------------------------ choose
def player_match(I, th, pm, extra=None):
    d = I[(I.max_p >= th) & ~I.has_shot.astype(bool)]
    cols = {"involved": ("possession_id", "size"), "ended": ("ended", "sum")}
    if extra is not None:
        d = d.merge(extra, on=["possession_id", "player_id"], how="left")
        cols.update(exp=("exp", "sum"))
    g = d.groupby(["season", "player_id", "match_id"]).agg(**cols).reset_index()
    return pm.merge(g, on=["season", "player_id", "match_id"], how="left").fillna(0.0)


def split_half(M, keep, col, seed):
    dates = pd.read_parquet(ROOT / "data" / "clean" / "matches_all.parquet", columns=["match_id", "start_date"]).astype({"match_id": "int64"})
    M = M.merge(keep, on=["season", "player_id"]).merge(dates, on="match_id", how="left").sort_values(["season", "player_id", "start_date", "match_id"])
    M["half"] = M.groupby(["season", "player_id"]).cumcount() % 2
    H = M.groupby(["season", "player_id", "half"])[[col, "minutes"]].sum().reset_index()
    H["v"] = H[col] / H.minutes * 90
    w = H.pivot_table(index=["season", "player_id"], columns="half", values="v").dropna()
    a, b = w[0].values, w[1].values
    r = float(np.corrcoef(a, b)[0, 1])
    rng = np.random.default_rng(seed)
    bs = [np.corrcoef(a[i], b[i])[0, 1] for i in rng.integers(0, len(a), (N_BOOT, len(a)))]
    return {"n": int(len(a)), "r": r, "r_90": [float(x) for x in np.percentile(bs, [5, 95])],
            "spearman_brown": float(2 * r / (1 + r)) if r > 0 else None}


def pm_and_keep():
    pm = td.player_match_minutes().groupby(["season", "player_id", "match_id"]).minutes.sum().reset_index()
    U = td.units_player_season()
    keep = U[U.season.isin(DEV) & (U.minutes >= td.REL_MIN) & (U.group != "GK")][["season", "player_id"]]
    return pm, U, keep


def stage_choose():
    C = cfg()
    I = pd.read_parquet(OUT / "involvements.parquet")
    pm, U, keep = pm_and_keep()
    rel = {}
    for th in C["thresholds"]:
        M = player_match(I, th, pm)
        rel[str(th)] = split_half(M, keep, "ended", par_v2.rules()["seeds"]["promising_boot"])
        tot = M.merge(keep, on=["season", "player_id"])
        rel[str(th)]["mean_ended_p90"] = float(tot.ended.sum() / tot.minutes.sum() * 90)
        log(f"{th}: r {rel[str(th)]['r']:.3f}")
    best = max(C["thresholds"], key=lambda t: (round(rel[str(t)]["r"], 12), -t))
    par_v2.wjson("threshold.json", {"settings_sha256": par_v2.sha(), "rule": C["choose"], "reliability": rel, "chosen": best}, OUT)
    log(f"chosen {best}")


def stage_cv():
    import xg_model
    cfg()
    th = json.loads((OUT / "threshold.json").read_text(encoding="utf-8"))["chosen"]
    I = pd.read_parquet(OUT / "involvements.parquet")
    I = I[(I.max_p >= th) & ~I.has_shot.astype(bool)].reset_index(drop=True)
    for c in td.NUM:
        I[c] = I[c].astype(float)
    D, X = I[I.season.isin(DEV)].reset_index(drop=True), I[I.season == CUR].reset_index(drop=True)
    f = D.match_id.map(xg_model.make_folds(D.match_id, k=5, seed=td.SEED_FOLDS)).values
    y = D.ended.values.astype(float)
    om, ob, rows = np.full(len(D), np.nan), np.full(len(D), np.nan), []
    for k in range(5):
        tr, te = f != k, f == k
        om[te] = PCalibrated(True).fit(D[tr], y[tr]).predict(D[te])
        ob[te] = td.Baseline(True).fit(D[tr], y[tr]).predict(D[te])
        rows.append({"fold": k, "n": int(te.sum()), "rate": float(y[te].mean()), "model": td.logloss(y[te], om[te]), "baseline": td.logloss(y[te], ob[te])})
    wins = all(r["model"] < r["baseline"] for r in rows)
    em, eb = td.ece_binary(y, om), td.ece_binary(y, ob)
    keep = bool(wins and em <= eb + td.ECE_TOL)
    D["exp"] = om if keep else ob
    X["exp"] = (PCalibrated if keep else td.Baseline)(True).fit(D, y).predict(X) if len(X) else []
    pd.concat([D, X])[["possession_id", "player_id", "exp"]].to_parquet(OUT / "predictions.parquet", index=False)
    pd.DataFrame(rows).to_csv(OUT / "cv_table.csv", index=False)
    dec = {"threshold": th, "n": int(len(D)), "folds_model_better": int(sum(r["model"] < r["baseline"] for r in rows)), "model_better_all_folds": wins,
           "calibration_model": em, "calibration_baseline": eb, "keep_model": keep, "used": "calibrated HGB" if keep else "baseline (18 zones x action type)",
           "pooled_model": float(np.mean([r["model"] for r in rows])), "pooled_baseline": float(np.mean([r["baseline"] for r in rows]))}
    par_v2.wjson("cv_decision.json", {"settings_sha256": par_v2.sha(), "decision": dec}, OUT)
    log(json.dumps(dec))


def stage_players():
    C = cfg()
    seeds = par_v2.rules()["seeds"]
    th = json.loads((OUT / "threshold.json").read_text(encoding="utf-8"))["chosen"]
    I = pd.read_parquet(OUT / "involvements.parquet")
    pm, U, keep = pm_and_keep()
    M = player_match(I, th, pm, pd.read_parquet(OUT / "predictions.parquet"))
    M["d"] = M.ended - M.exp
    S = M.groupby(["season", "player_id"]).agg(matches=("match_id", "nunique"), minutes_pm=("minutes", "sum"), involved=("involved", "sum"),
                                                 ended=("ended", "sum"), exp=("exp", "sum"), d=("d", "sum")).reset_index()
    S = S.merge(U, on=["season", "player_id"], how="left")
    S["minutes"] = S.minutes.fillna(S.minutes_pm)
    S = S[(S.minutes >= td.MIN_MIN) & (S.group != "GK") & S.group.notna()].reset_index(drop=True)
    S["ended_p90"], S["exp_p90"], S["above_p90"] = S.ended / S.minutes * 90, S.exp / S.minutes * 90, S.d / S.minutes * 90
    S["ended_per100"] = S.ended / S.involved.where(S.involved > 0) * 100
    S["above_per100"] = S.d / S.involved.where(S.involved > 0) * 100
    rng = np.random.default_rng(seeds["promising_boot"])
    G = {k: g for k, g in M.groupby(["season", "player_id"])}
    lo = {c: [] for c in ("above_p90", "above_per100")}
    hi = {c: [] for c in ("above_p90", "above_per100")}
    for k in zip(S.season, S.player_id):
        g = G[k]
        w = rng.multinomial(len(g), np.full(len(g), 1 / len(g)), size=N_BOOT)
        d, mins, inv = w @ g.d.values, w @ g.minutes.values, w @ g.involved.values
        for c, v in (("above_p90", d / mins * 90), ("above_per100", np.where(inv > 0, d / np.maximum(inv, 1) * 100, np.nan))):
            q = np.nanpercentile(v, [5, 95])
            lo[c].append(q[0]), hi[c].append(q[1])
    for c in lo:
        S[f"{c}_lo"], S[f"{c}_hi"] = lo[c], hi[c]
    for c in ["ended_p90", "ended_per100", "above_p90", "above_per100"]:
        S[f"{c}_pct"] = S.groupby(["season", "group"])[c].rank(pct=True) * 100
    S["threshold"] = th
    S["label"] = np.where(S.season == CUR, "2026-27 rounds 1-10 (descriptive)", "development (out-of-fold expected)")
    S.to_parquet(OUT / "player_season.parquet", index=False)
    rel = {"ended_p90": split_half(M, keep, "ended", seeds["promising_boot"] + 1),
           "above_p90": split_half(M.assign(dd=M.d), keep, "dd", seeds["promising_boot"] + 2)}
    nm = S[S.player_name.isin(C["named"]) & S.season.isin(DEV)].sort_values(["player_name", "season"])
    named = nm[["player_name", "season", "team_id", "group", "minutes", "involved", "ended", "exp", "ended_p90", "ended_per100", "exp_p90",
                "above_p90", "above_p90_lo", "above_p90_hi", "above_per100", "above_p90_pct", "ended_p90_pct"]].to_dict("records")
    missing = sorted(set(C["named"]) - set(nm.player_name))
    s = {"settings_sha256": par_v2.sha(), "threshold": json.loads((OUT / "threshold.json").read_text(encoding="utf-8")),
         "build": json.loads((OUT / "build_summary.json").read_text(encoding="utf-8")),
         "cv": json.loads((OUT / "cv_decision.json").read_text(encoding="utf-8")), "reliability": rel, "named": named,
         "named_missing": missing, "n_player_seasons": int(len(S))}
    par_v2.wjson("summary.json", s, OUT)
    log(f"reliability {json.dumps(rel)}; named missing {missing}")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    {"build": stage_build, "choose": stage_choose, "cv": stage_cv, "players": stage_players}.get(cmd, lambda: print(__doc__))()
