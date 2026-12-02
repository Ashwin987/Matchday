"""Turnover danger: do a player's turnovers lead to opponent chances more than expected? (data/turnover_danger/)

    python src/turnover_danger.py build      every outfield turnover with context and what followed (two windows)
    python src/turnover_danger.py prereg     config/turnover_danger.json (settings, keep rule) - written and committed BEFORE fitting
    python src/turnover_danger.py cv         5-fold match-grouped CV on 2024-25 + 2025-26, keep decision, predictions
    python src/turnover_danger.py players    per player-season: actual vs expected, intervals, percentiles, reliability
    python src/turnover_danger.py pvgap      does pv-v1.2 underprice turnovers? gap vs usage
    python src/turnover_danger.py named      the named players
    python src/turnover_danger.py settings   output hashes

Turnovers: failed open-play passes and crosses and failed take-ons (pv-v1.1 actions, as in the risk profile), dispossessions
(Dispossessed events) and miscontrols (unsuccessful BallTouch events), plus Error events (an error by a player who has another
turnover within 5 s is flagged duplicate and not counted twice). Time = expanded minute x 60 + second (the clock of the
possession table). Windows after a turnover: (a) the rest of the opponent's possession = the opponent possession of the
context layer (phases v1.5) in progress at the turnover, else the possession immediately after the turnover team's if it is
the opponent's (none if the turnover team keeps the ball); (b) the next 15 seconds. Shots: non-penalty, xg-v1.2.
2026-27 rounds 1-10 are descriptive only. Players by player_id.
"""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
OUT = ROOT / "data" / "turnover_danger"
CFG = ROOT / "config" / "turnover_danger.json"
DEV, TEST = ["2024-25", "2025-26"], "2026-27"
NAMED = {123761: "Bruno Fernandes", 394786: "Florian Wirtz", 386153: "Rayan Cherki", 395692: "Cole Palmer", 247454: "Martin Ødegaard",
         73084: "Kevin De Bruyne", 332325: "Declan Rice", 367185: "Bukayo Saka", 388098: "Jérémy Doku", 332867: "Morgan Gibbs-White"}
WIN_B_S, ERR_DUP_S = 15.0, 5.0
HGB = {"max_iter": 300, "learning_rate": 0.05, "max_leaf_nodes": 31, "min_samples_leaf": 100, "l2_regularization": 0.0,
       "early_stopping": False, "random_state": 20331}
SEED_FOLDS, SEED_INNER, SEED_BOOT, N_BOOT = 20241, 20332, 20333, 1000
ECE_TOL = 0.002
TARGETS = {"shot_a": "binary", "xg_a": "continuous", "shot_b": "binary", "xg_b": "continuous"}


def log(m):
    print(time.strftime("%H:%M:%S"), m, flush=True)


def has_q(q, name):
    return q.str.contains(f'"type": "{name}"', regex=False)


def season_fix(s):
    return s.str.replace(r"^(\d{4})/\d{2}(\d{2})$", r"\1-\2", regex=True)


# ------------------------------------------------------------------------------------------------ 1-2. build
def stage_build():
    t0 = time.time()
    import roles as rl
    OUT.mkdir(parents=True, exist_ok=True)
    allowed = set(rl.allowed_matches().match_id)
    ev = pd.read_parquet(ROOT / "data" / "clean" / "events_all.parquet",
                         columns=["match_id", "event_uid", "period", "minute", "second", "expanded_minute", "team_id", "player_id",
                                  "type", "outcome", "x_m", "y_m", "qualifiers", "season"])
    ev["season"] = season_fix(ev.season)
    ev = ev[ev.match_id.isin(allowed)]
    ev["t"] = ev.expanded_minute.astype(float) * 60 + ev.second.fillna(0).astype(float)
    av = pd.read_parquet(ROOT / "data" / "model" / "pv_v1_2" / "action_values.parquet",
                         columns=["event_uid", "match_id", "action_seq", "type", "result", "p_concedes", "rating_defensive"])
    tu = pd.read_parquet(ROOT / "data" / "system_fit" / "risk" / "turnovers.parquet", columns=["match_id", "action_seq", "kind"])
    tu = tu[tu.kind.isin(["failed pass", "failed take-on"])].dropna(subset=["action_seq"]).astype({"action_seq": "int64"})
    pa = tu.merge(av[["match_id", "action_seq", "event_uid", "p_concedes", "rating_defensive"]], on=["match_id", "action_seq"], how="left")
    pa = pa.merge(ev[["event_uid", "match_id", "period", "minute", "t", "team_id", "player_id", "x_m", "y_m", "season"]].drop(columns="match_id"),
                  on="event_uid", how="inner")
    pa["pv_action"] = True
    other = []
    for kind, mask in (("dispossessed", ev.type == "Dispossessed"), ("miscontrol", (ev.type == "BallTouch") & (ev.outcome == "Unsuccessful")),
                       ("error", ev.type == "Error")):
        x = ev[mask][["event_uid", "match_id", "period", "minute", "t", "team_id", "player_id", "x_m", "y_m", "season"]].copy()
        x["kind"] = kind
        other.append(x)
    T = pd.concat([pa] + other, ignore_index=True)
    T = T[T.player_id.notna()].astype({"player_id": "int64"})
    T["pv_action"] = T.pv_action.astype("boolean").fillna(False).astype(bool)
    T = T[T.match_id.isin(allowed)]
    gk = pd.read_parquet(ROOT / "data" / "positions_v2" / "units.parquet", columns=["season", "player_id", "group"])
    gk = set(map(tuple, gk[gk.group == "GK"][["season", "player_id"]].values))
    T = T[[(s, p) not in gk for s, p in zip(T.season, T.player_id)]]              # outfield only
    # errors duplicating another turnover by the same player within 5 s are flagged and not counted
    nonerr = T[T.kind != "error"][["match_id", "player_id", "t"]].sort_values("t")
    err = T[T.kind == "error"][["match_id", "player_id", "t"]].reset_index().sort_values("t")
    m1 = pd.merge_asof(err, nonerr.rename(columns={"t": "t_o"}), left_on="t", right_on="t_o", by=["match_id", "player_id"],
                       direction="nearest", tolerance=ERR_DUP_S)
    T["error_duplicate"] = False
    T.loc[m1[m1.t_o.notna()]["index"].values, "error_duplicate"] = True
    # context from the possession table (phases v1.5) and the score
    A = pd.read_parquet(ROOT / "app" / "data" / "v2" / "actions_v2.parquet",
                        columns=["match_id", "action_seq", "t", "team_id", "type", "result", "xg", "possession_id", "phase_v1_5", "score_home",
                                 "score_away", "home_team_id", "is_penalty"])
    A = A.astype({"t": "float64", "match_id": "int64", "team_id": "int64", "home_team_id": "int64"})
    A = A.sort_values(["match_id", "action_seq"]).reset_index(drop=True)
    T = T.astype({"t": "float64", "match_id": "int64", "team_id": "int64"})
    P = A.groupby("possession_id").agg(match_id=("match_id", "first"), team_id=("team_id", "first"), t_start=("t", "first"),
                                       phase=("phase_v1_5", "first")).reset_index()
    T = T.sort_values(["match_id", "t"]).reset_index(drop=True)
    own = pd.merge_asof(T[["match_id", "team_id", "t"]].reset_index().sort_values("t"), P.sort_values("t_start").rename(columns={"t_start": "t"}),
                        on="t", by=["match_id", "team_id"], direction="backward").set_index("index")
    T["own_possession"], T["phase"] = own.possession_id, own.phase.fillna("unknown")
    sc = pd.merge_asof(T[["match_id", "t"]].reset_index().sort_values("t"), A[["match_id", "t", "score_home", "score_away", "home_team_id"]].sort_values("t"),
                       on="t", by="match_id", direction="backward").set_index("index").sort_index()
    home = (T.team_id == sc.home_team_id)
    T["home"] = home.astype(int)
    diff = (sc.score_home - sc.score_away).fillna(0)
    T["game_state"] = np.where(home, diff, -diff).clip(-2, 2)
    T["opp_id"] = None
    m = pd.read_parquet(ROOT / "data" / "clean" / "matches_all.parquet", columns=["match_id", "home_team_id", "away_team_id"])
    T = T.merge(m, on="match_id", how="left")
    T["opp_id"] = np.where(T.team_id == T.home_team_id, T.away_team_id, T.home_team_id)
    T = T.drop(columns=["home_team_id", "away_team_id"])
    # window (a): the opponent possession in progress at the turnover (started <= t, last action >= t), else the possession
    # that immediately follows the turnover team's possession if it is the opponent's; shots of it at or after the turnover time
    P["t_end"] = A.groupby("possession_id").t.max().reindex(P.possession_id).values
    P["n"] = P.possession_id.str.rsplit("_", n=1).str[1].astype(int)
    shots = A[(A.type == "shot") & ~A.is_penalty.astype("boolean").fillna(False).astype(bool)][["match_id", "possession_id", "team_id", "t", "xg", "result"]]
    pg = {k: g.sort_values("t_start") for k, g in P.groupby(["match_id", "team_id"])}
    nxt = P.set_index(["match_id", "n"])[["possession_id", "team_id"]]
    nxt = dict(zip(nxt.index, zip(nxt.possession_id, nxt.team_id)))
    own_n = T.own_possession.str.rsplit("_", n=1).str[1].astype(float)
    # the "next possession" route applies only if the turnover ended its team's possession (no later action by that team in it)
    lo = A[A.team_id == A.possession_id.map(P.set_index("possession_id").team_id)].groupby("possession_id").t.max()
    ended = (T.own_possession.map(lo).fillna(-1) <= T.t + 0.5).values
    T["ended_possession"] = ended
    spos = {k: g for k, g in shots.groupby("possession_id")}
    opp_pos, out_a = np.full(len(T), None, dtype=object), np.zeros((len(T), 3))
    for (mid, opp), g in T.groupby(["match_id", "opp_id"]):
        q = pg.get((mid, opp))
        if q is None:
            continue
        qs, qe, qid = q.t_start.values, q.t_end.values, q.possession_id.values
        for i, t in zip(g.index, g.t.values):
            j = np.searchsorted(qs, t, side="right") - 1
            pid = None
            if j >= 0 and qe[j] >= t:
                pid = qid[j]
            elif ended[i] and own_n[i] == own_n[i]:
                c = nxt.get((mid, int(own_n[i]) + 1))
                if c is not None and c[1] == opp:
                    pid = c[0]
            if pid is None:
                continue
            opp_pos[i] = pid
            s_ = spos.get(pid)
            if s_ is not None:
                s_ = s_[s_.t >= t]
                if len(s_):
                    out_a[i] = [1, s_.xg.sum(), float((s_.result == "success").any())]
    T["opp_possession"] = opp_pos
    T["opp_phase"] = T.opp_possession.map(P.set_index("possession_id").phase)
    T["shot_a"], T["xg_a"], T["goal_a"] = out_a[:, 0].astype(int), out_a[:, 1], out_a[:, 2].astype(int)
    T["counter_a"] = (T.opp_phase == "counter").astype(int)
    # window (b): opponent non-penalty shots in the next 15 s
    sh = shots.rename(columns={"team_id": "opp_id"}).sort_values("t")
    cp = A.groupby("possession_id").phase_v1_5.first()
    sh["counter"] = sh.possession_id.map(cp).eq("counter").values
    out_b = np.zeros((len(T), 4))
    shg = {k: g for k, g in sh.groupby(["match_id", "opp_id"])}
    for (mid, opp), g in T.groupby(["match_id", "opp_id"]):
        s = shg.get((mid, opp))
        if s is None:
            continue
        st, sx, sg, sc_ = s.t.values, s.xg.values, (s.result.values == "success"), s.counter.values
        for i, t in zip(g.index, g.t.values):
            k = (st >= t) & (st <= t + WIN_B_S)
            if k.any():
                out_b[i] = [1, sx[k].sum(), float(sg[k].any()), float(sc_[k].any())]
    T["shot_b"], T["xg_b"], T["goal_b"] = out_b[:, 0].astype(int), out_b[:, 1], out_b[:, 2].astype(int)
    T["counter_shot_b"] = out_b[:, 3].astype(int)                              # a shot in the 15 s came from a counter
    T["counter_shot_a"] = (T.counter_a & T.shot_a).astype(int)
    # pre-match style axes (own and opponent)
    st = pd.read_parquet(ROOT / "data" / "context" / "style_ratings_prematch.parquet", columns=["match_id", "team_id", "metric", "a_mean"])
    st = st[st.metric.str.match(r"^axis\d$")].pivot_table(index=["match_id", "team_id"], columns="metric", values="a_mean").reset_index()
    T = T.merge(st.rename(columns={f"axis{i}": f"own_axis{i}" for i in range(1, 6)}), on=["match_id", "team_id"], how="left")
    T = T.merge(st.rename(columns={"team_id": "opp_id", **{f"axis{i}": f"opp_axis{i}" for i in range(1, 6)}}), on=["match_id", "opp_id"], how="left")
    T["third"] = np.select([T.x_m < 35, T.x_m < 70], ["own third", "middle third"], "final third")
    T["counted"] = ~((T.kind == "error") & T.error_duplicate)
    T = T.rename(columns={"x_m": "x", "y_m": "y"})
    T.to_parquet(OUT / "turnovers.parquet", index=False)
    S = T[T.counted]
    summ = {"counts_by_type": S.kind.value_counts().to_dict(), "errors_flagged_duplicate": int((~T.counted).sum()),
            "by_season": S.season.value_counts().to_dict(), "opp_possession_found_a": float(S.opp_possession.notna().mean()),
            "by_type": S.groupby("kind")[["shot_a", "xg_a", "goal_a", "counter_a", "counter_shot_a", "shot_b", "xg_b", "goal_b", "counter_shot_b"]].mean().round(4).to_dict("index"),
            "by_third": S.groupby("third")[["shot_a", "xg_a", "goal_a", "shot_b", "xg_b", "goal_b"]].mean().round(4).to_dict("index"),
            "by_type_third": S.groupby(["kind", "third"])[["shot_a", "xg_a", "shot_b", "xg_b"]].mean().round(4).reset_index().to_dict("records"),
            "overall": S[["shot_a", "xg_a", "goal_a", "counter_a", "counter_shot_a", "shot_b", "xg_b", "goal_b", "counter_shot_b"]].mean().round(4).to_dict()}
    (OUT / "build_summary.json").write_text(json.dumps(summ, indent=1, default=float), encoding="utf-8")
    log(f"turnovers {len(T)} ({len(S)} counted) ({time.time() - t0:.0f}s)\n" + json.dumps(summ["overall"]) + "\n" +
        pd.DataFrame(summ["by_type"]).T.to_string())


# ------------------------------------------------------------------------------------------------ 3. pre-registration
def registration() -> dict:
    return {
        "name": "turnover danger v1: expected opponent danger after a turnover",
        "written": "2026-12-02", "status": "written BEFORE any danger model was fitted",
        "unit": "an outfield turnover (failed open-play pass or cross, failed take-on, dispossession, miscontrol, error not duplicating "
                "another turnover within 5 s), 2024-25 and 2025-26 for fitting; 2026-27 rounds 1-10 descriptive only (no test claim)",
        "note_errors": "Error events are recorded by the provider only when the error led to a shot or goal (97% are followed by an "
                       "opponent shot in window a), so type = error is outcome-defined; errors are kept as a type with their own rates and "
                       "therefore add almost nothing to danger above expected",
        "windows": "(a) the opponent possession in progress at the turnover, else the next possession if it is the opponent's and the "
                   "turnover ended its team's possession (no later action by that team in it); shots at or after the turnover time. "
                   "(b) opponent shots from the turnover time to 15 s after it. Counter-attack flags: the possession of window a is a "
                   "counter (phases v1.5); a shot in the window came from a counter possession",
        "targets": {"shot_a": "opponent shot (non-penalty) in the rest of the opponent's next possession (phases v1.5): the opponent possession in progress at the turnover, else the next possession if it is the opponent's; shots at or after the turnover time",
                    "xg_a": "non-penalty xG (xg-v1.2) of those shots", "shot_b": "opponent shot in the 15 s from the turnover time (inclusive)",
                    "xg_b": "non-penalty xG in the next 15 s"},
        "features": ["x, y (metres, turnover team's attacking frame)", "turnover type", "phase (v1.5) of the turnover team's possession",
                     "game state (goal difference for the turnover team, clipped to [-2, 2])", "home",
                     "own team's pre-match style axes 1-5 (style_ratings_prematch a_mean)", "opponent's pre-match style axes 1-5"],
        "model": {"estimator": "sklearn HistGradientBoostingClassifier (binary) / HistGradientBoostingRegressor (xG, squared error)",
                  "params": HGB, "categorical": "one-hot (type, phase)",
                  "calibration": f"isotonic regression fitted on inner out-of-fold predictions (5 inner match-grouped folds, seed {SEED_INNER}) "
                                 "within each training fold only"},
        "baseline": "18 zones (6 x 3) x turnover type: shot rate (Laplace +1/+2) or mean xG, from the training folds",
        "cv": f"5 match-grouped folds of the development matches (xg_model.make_folds, seed {SEED_FOLDS})",
        "keep_rule": {"binary": f"keep the model only if its log loss is lower than the baseline's in ALL 5 folds AND its pooled out-of-fold ECE "
                                f"(10 equal-width bins) <= baseline ECE + {ECE_TOL}; otherwise use the baseline",
                      "continuous": f"keep only if its mean squared error is lower in ALL 5 folds AND its pooled calibration error (mean absolute "
                                    f"difference of mean predicted and mean observed xG over 10 equal-count bins of the prediction, weighted by bin "
                                    f"size) <= baseline + {ECE_TOL}; otherwise use the baseline"},
        "player_outputs": "per player-season with >= 900 minutes: actual minus expected (sum of the kept model's or baseline's predictions: "
                          f"out-of-fold for development, fitted on all development data for 2026-27), per 90 and per 100 turnovers, 90% "
                          f"match-bootstrap intervals ({N_BOOT} resamples, seed {SEED_BOOT}); percentiles within positions v2 groups; split-half "
                          "reliability (odd vs even matches, development, >= 1,800 minutes, Spearman-Brown only when r > 0)",
        "pv_gap": "for turnovers that are pv actions (failed passes, crosses, take-ons): actual opponent goal within the next 10 actions "
                  "(pv's own horizon) minus pv-v1.2 P(concede) after the turnover, summed per player-season; and the same with actual npxG "
                  "within 10 actions; correlation of the gap with usage, 90% player-bootstrap interval",
        "seeds": {"folds": SEED_FOLDS, "inner": SEED_INNER, "hgb": HGB["random_state"], "bootstrap": SEED_BOOT}}


def canon(o):
    return json.dumps(o, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def stage_prereg():
    if CFG.exists():
        raise SystemExit(f"{CFG} exists; never overwritten")
    reg = registration()
    body = {"registration": reg, "settings_sha256": hashlib.sha256(canon(reg)).hexdigest()}
    CFG.write_text(json.dumps(body, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    log(f"written {CFG}; sha256 {body['settings_sha256']}")


def verify_prereg():
    body = json.loads(CFG.read_text(encoding="utf-8"))
    h = hashlib.sha256(canon(body["registration"])).hexdigest()
    if h != body["settings_sha256"] or body["registration"] != registration():
        raise ValueError("turnover danger registration changed after it was written")
    return h


if __name__ == "__main__":
    {"build": stage_build, "prereg": stage_prereg}.get(sys.argv[1] if len(sys.argv) > 1 else "", lambda: print(__doc__))()
