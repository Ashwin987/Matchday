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


# ------------------------------------------------------------------------------------------------ 3. models and CV
NUM = ["x", "y", "game_state", "home"] + [f"own_axis{i}" for i in range(1, 6)] + [f"opp_axis{i}" for i in range(1, 6)]
CAT = ["kind", "phase"]
L_, W_ = 105.0, 68.0


def zone18(x, y):
    return np.clip((np.asarray(x) / (L_ / 6)).astype(int), 0, 5) * 3 + np.clip((np.asarray(y) / (W_ / 3)).astype(int), 0, 2)


class Baseline:
    """18 zones x type: Laplace shot rate (binary) or mean xG (continuous), from the training rows."""

    def __init__(self, binary):
        self.binary = binary

    def _key(self, d):
        return d.kind.astype(str).values + "|" + zone18(d.x.values, d.y.values).astype(str)

    def fit(self, d, y):
        g = pd.DataFrame({"k": self._key(d), "y": y}).groupby("k").y.agg(["sum", "size"])
        self.rate = (((g["sum"] + 1) / (g["size"] + 2)) if self.binary else g["sum"] / g["size"]).to_dict()
        self.base = float(np.mean(y))
        return self

    def predict(self, d):
        return np.array([self.rate.get(k, self.base) for k in self._key(d)])


class HGBM:
    def __init__(self, binary):
        self.binary = binary

    def _x(self, d, fit=False):
        X = d[NUM].astype(float).copy()
        for c in CAT:
            if fit:
                setattr(self, f"lv_{c}", sorted(d[c].astype(str).unique()))
            for lv in getattr(self, f"lv_{c}"):
                X[f"{c}={lv}"] = (d[c].astype(str) == lv).astype(float)
        return X.values

    def fit(self, d, y):
        from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
        est = HistGradientBoostingClassifier if self.binary else HistGradientBoostingRegressor
        self.m = est(**HGB).fit(self._x(d, True), y)
        return self

    def predict(self, d):
        X = self._x(d)
        return self.m.predict_proba(X)[:, 1] if self.binary else self.m.predict(X)


class Calibrated:
    """HGB + isotonic map fitted on inner out-of-fold predictions (5 match-grouped folds) of the training data only."""

    def __init__(self, binary):
        self.binary = binary

    def fit(self, d, y):
        import xg_model
        from sklearn.isotonic import IsotonicRegression
        f = d.match_id.map(xg_model.make_folds(d.match_id, k=5, seed=SEED_INNER)).values
        inner = np.full(len(d), np.nan)
        for k in range(5):
            tr, te = f != k, f == k
            inner[te] = HGBM(self.binary).fit(d[tr], y[tr]).predict(d[te])
        lo, hi = (1e-4, 1 - 1e-4) if self.binary else (0.0, None)
        self.iso = IsotonicRegression(out_of_bounds="clip", y_min=lo, y_max=hi).fit(inner, y)
        self.m = HGBM(self.binary).fit(d, y)
        return self

    def predict(self, d):
        return self.iso.predict(self.m.predict(d))


def logloss(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def ece_binary(y, p):
    import xg_model
    return xg_model.ece(y, p)


def ece_continuous(y, p, bins=10):
    """Mean |mean predicted - mean observed| over 10 equal-count bins of the prediction, weighted by bin size."""
    o = np.argsort(p, kind="mergesort")
    parts = np.array_split(o, bins)
    return float(sum(len(b) * abs(p[b].mean() - y[b].mean()) for b in parts) / len(p))


def counted():
    T = pd.read_parquet(OUT / "turnovers.parquet")
    return T[T.counted].reset_index(drop=True)


def stage_cv():
    import xg_model
    h = verify_prereg()
    T = counted()
    D = T[T.season.isin(DEV)].reset_index(drop=True)
    X = T[T.season == TEST].reset_index(drop=True)
    f = D.match_id.map(xg_model.make_folds(D.match_id, k=5, seed=SEED_FOLDS)).values
    rows, decision = [], {}
    pred_d = D[["event_uid", "match_id", "season", "player_id", "kind"]].copy()
    pred_x = X[["event_uid", "match_id", "season", "player_id", "kind"]].copy()
    for tgt, kind in TARGETS.items():
        t0 = time.time()
        binary = kind == "binary"
        y = D[tgt].values.astype(float)
        om, ob = np.full(len(D), np.nan), np.full(len(D), np.nan)
        for k in range(5):
            tr, te = f != k, f == k
            om[te] = Calibrated(binary).fit(D[tr], y[tr]).predict(D[te])
            ob[te] = Baseline(binary).fit(D[tr], y[tr]).predict(D[te])
            yt = y[te]
            loss = (lambda a, b: logloss(a, b)) if binary else (lambda a, b: float(np.mean((a - b) ** 2)))
            rows.append({"target": tgt, "fold": k, "n": int(te.sum()), "events": float(yt.sum()),
                         "metric": "log_loss" if binary else "mse", "model": loss(yt, om[te]), "baseline": loss(yt, ob[te])})
            if binary:
                rows[-1].update(auc_model=float(_auc(yt, om[te])), auc_baseline=float(_auc(yt, ob[te])))
        cal = ece_binary if binary else ece_continuous
        fr = [r for r in rows if r["target"] == tgt]
        wins = all(r["model"] < r["baseline"] for r in fr)
        em, eb = cal(y, om), cal(y, ob)
        keep = bool(wins and em <= eb + ECE_TOL)
        decision[tgt] = {"model_better_all_folds": wins, "folds_model_better": int(sum(r["model"] < r["baseline"] for r in fr)),
                         "calibration_model": em, "calibration_baseline": eb, "keep_model": keep,
                         "used": "calibrated HGB" if keep else "baseline (18 zones x type)",
                         "pooled_model": float(np.mean([r["model"] for r in fr])), "pooled_baseline": float(np.mean([r["baseline"] for r in fr]))}
        pred_d[f"exp_{tgt}"] = om if keep else ob
        pred_d[f"model_{tgt}"], pred_d[f"baseline_{tgt}"] = om, ob
        full = (Calibrated if keep else Baseline)(binary).fit(D, y)
        pred_x[f"exp_{tgt}"] = full.predict(X)
        log(f"{tgt}: keep={keep} wins={decision[tgt]['folds_model_better']}/5 cal {em:.4f} vs {eb:.4f} ({time.time() - t0:.0f}s)")
    pd.DataFrame(rows).to_csv(OUT / "cv_table.csv", index=False)
    pd.concat([pred_d, pred_x], ignore_index=True).to_parquet(OUT / "predictions.parquet", index=False)
    (OUT / "cv_decision.json").write_text(json.dumps({"settings_sha256": h, "decision": decision,
                                                      "note": "development out-of-fold; 2026-27 r1-10 predicted by the rule's choice fitted "
                                                              "on all development data (descriptive only)"}, indent=1), encoding="utf-8")
    print(pd.DataFrame(rows).to_string())


def _auc(y, p):
    from sklearn.metrics import roc_auc_score
    return roc_auc_score(y, p) if 0 < y.sum() < len(y) else np.nan


# ------------------------------------------------------------------------------------------------ 4. player-seasons
MIN_MIN, REL_MIN = 900, 1800


def player_match_minutes():
    import roles as rl
    pm = pd.read_parquet(ROOT / "data" / "clean" / "player_tables" / "player_match.parquet", columns=["season", "match_id", "player_id", "minutes"])
    pm["season"] = season_fix(pm.season)
    pm = pm[pm.minutes > 0].astype({"match_id": "int64", "player_id": "int64"})
    return pm[pm.match_id.isin(set(rl.allowed_matches().match_id))]


def units_player_season():
    u = pd.read_parquet(ROOT / "data" / "positions_v2" / "units.parquet")
    top = u.sort_values("minutes").groupby(["season", "player_id"]).last().reset_index()
    tot = u.groupby(["season", "player_id"]).agg(minutes=("minutes", "sum"), teams=("team", lambda s: " / ".join(sorted(set(s)))))
    return top[["season", "player_id", "player_name", "group", "team_id"]].merge(tot.reset_index(), on=["season", "player_id"])


def turnovers_with_expected():
    T = counted()
    pr = pd.read_parquet(OUT / "predictions.parquet", columns=["event_uid"] + [f"exp_{t}" for t in TARGETS])
    T = T.merge(pr, on="event_uid", how="left")
    assert T[[f"exp_{t}" for t in TARGETS]].notna().all().all()
    for t in TARGETS:
        T[f"d_{t}"] = T[t] - T[f"exp_{t}"]
    return T


def match_level(T, pm):
    """Per player-match: minutes, turnovers, actual / expected / difference sums (matches without a turnover kept with zeros)."""
    cols = {"n": ("event_uid", "size")}
    for t in TARGETS:
        cols.update({t: (t, "sum"), f"exp_{t}": (f"exp_{t}", "sum"), f"d_{t}": (f"d_{t}", "sum")})
    g = T.groupby(["season", "player_id", "match_id"]).agg(**cols).reset_index()
    pm = pm.groupby(["season", "player_id", "match_id"]).minutes.sum().reset_index()
    return pm.merge(g, on=["season", "player_id", "match_id"], how="left").fillna(0.0)


def stage_players():
    verify_prereg()
    T = turnovers_with_expected()
    M = match_level(T, player_match_minutes())
    U = units_player_season()
    agg = {c: (c, "sum") for c in M.columns if c not in ("season", "player_id", "match_id")}
    P = M.groupby(["season", "player_id"]).agg(matches=("match_id", "nunique"), **agg).reset_index()
    P = P.rename(columns={"minutes": "minutes_pm"}).merge(U, on=["season", "player_id"], how="left")
    P["minutes"] = P.minutes.fillna(P.minutes_pm)
    P = P[(P.minutes >= MIN_MIN) & (P.group != "GK") & P.group.notna()].reset_index(drop=True)
    P["turnovers_p90"] = P.n / P.minutes * 90
    for t in TARGETS:
        P[f"{t}_p90"], P[f"exp_{t}_p90"] = P[t] / P.minutes * 90, P[f"exp_{t}"] / P.minutes * 90
        P[f"above_{t}_p90"] = P[f"d_{t}"] / P.minutes * 90
        P[f"above_{t}_per100"] = P[f"d_{t}"] / P.n * 100
    # 90% match-bootstrap intervals (resampling the player's matches, zero-turnover matches included)
    rng = np.random.default_rng(SEED_BOOT)
    keyset = set(zip(P.season, P.player_id))
    lo_hi = {}
    for (se, pid), g in M.groupby(["season", "player_id"]):
        if (se, pid) not in keyset:
            continue
        w = rng.multinomial(len(g), np.full(len(g), 1 / len(g)), size=N_BOOT)
        mins, n = w @ g.minutes.values, w @ g.n.values
        r = {}
        for t in TARGETS:
            d = w @ g[f"d_{t}"].values
            r[f"above_{t}_p90"] = np.percentile(d / mins * 90, [5, 95])
            r[f"above_{t}_per100"] = np.nanpercentile(np.where(n > 0, d / np.maximum(n, 1) * 100, np.nan), [5, 95])
        lo_hi[(se, pid)] = r
    for t in TARGETS:
        for kind in ("p90", "per100"):
            c = f"above_{t}_{kind}"
            P[c + "_lo"] = [lo_hi[(a, b)][c][0] for a, b in zip(P.season, P.player_id)]
            P[c + "_hi"] = [lo_hi[(a, b)][c][1] for a, b in zip(P.season, P.player_id)]
    # percentiles within positions v2 groups (same season, >= 900 minutes, outfield)
    for c in ["turnovers_p90"] + [f"{p}{t}_p90" for t in TARGETS for p in ("", "exp_", "above_")] + [f"above_{t}_per100" for t in TARGETS]:
        P[c + "_pct"] = P.groupby(["season", "group"])[c].rank(pct=True) * 100
    P["label"] = np.where(P.season == TEST, "2026-27 rounds 1-10 (descriptive)", "development (out-of-fold expected)")
    P.to_parquet(OUT / "player_season.parquet", index=False)
    rel = reliability(M, P)
    (OUT / "reliability.json").write_text(json.dumps(rel, indent=1), encoding="utf-8")
    log(f"player-seasons {len(P)}; reliability: " + json.dumps({k: (round(v["r"], 3), v["spearman_brown"]) for k, v in rel.items()}))


def reliability(M, P):
    """Split-half (odd vs even matches in date order of the player's season), development, >= 1,800 minutes."""
    dates = pd.read_parquet(ROOT / "data" / "clean" / "matches_all.parquet", columns=["match_id", "start_date"])
    M = M.merge(dates.astype({"match_id": "int64"}), on="match_id", how="left").sort_values(["season", "player_id", "start_date", "match_id"])
    M["half"] = M.groupby(["season", "player_id"]).cumcount() % 2
    keep = P[(P.season.isin(DEV)) & (P.minutes >= REL_MIN)][["season", "player_id"]]
    H = M.merge(keep, on=["season", "player_id"]).drop(columns=["start_date", "match_id"]).groupby(["season", "player_id", "half"]).sum().reset_index()
    out = {}
    rng = np.random.default_rng(SEED_BOOT + 1)
    for t in TARGETS:
        for kind in ("p90", "per100"):
            v = H[f"d_{t}"] / (H.minutes / 90 if kind == "p90" else H.n.clip(lower=1) / 100)
            w = H.assign(v=v).pivot_table(index=["season", "player_id"], columns="half", values="v").dropna()
            a, b = w[0].values, w[1].values
            r = float(np.corrcoef(a, b)[0, 1])
            bs = [np.corrcoef(a[i], b[i])[0, 1] for i in rng.integers(0, len(a), (N_BOOT, len(a)))]
            out[f"above_{t}_{kind}"] = {"n_player_seasons": int(len(a)), "r": r, "r_90": [float(x) for x in np.percentile(bs, [5, 95])],
                                        "spearman_brown": float(2 * r / (1 + r)) if r > 0 else None}
    return out


# ------------------------------------------------------------------------------------------------ 5. does pv underprice turnovers?
def stage_pvgap():
    from scipy.stats import spearmanr
    verify_prereg()
    av = pd.read_parquet(ROOT / "data" / "model" / "pv_v1_2" / "action_values.parquet",
                         columns=["event_uid", "match_id", "action_seq", "team_id", "type", "result", "xg", "is_penalty", "p_concedes",
                                  "rating_defensive"]).sort_values(["match_id", "action_seq"]).reset_index(drop=True)
    n = len(av)
    mid, team = av.match_id.values, av.team_id.values
    scored = ((av.type == "shot") & (av.result == "success")).values           # goal for the acting team
    og = (av.type == "own_goal").values                                         # goal against the acting team
    npxg = np.where((av.type == "shot") & ~av.is_penalty.astype("boolean").fillna(False).astype(bool), av.xg.fillna(0).values, 0.0)
    T = turnovers_with_expected()
    T = T[T.pv_action].copy()
    pos = pd.Series(np.arange(n), index=av.event_uid.values)
    i0 = pos.reindex(T.event_uid.values).values
    assert not np.isnan(i0).any()
    i0 = i0.astype(int)
    g10, x10 = np.zeros(len(T), bool), np.zeros(len(T))
    for k in range(1, 11):
        j = np.minimum(i0 + k, n - 1)
        same = (mid[j] == mid[i0]) & (i0 + k < n)
        opp = team[j] != team[i0]
        g10 |= same & ((scored[j] & opp) | (og[j] & ~opp))
        x10 += np.where(same & opp, npxg[j], 0.0)
    T["goal10"], T["npxg10"] = g10.astype(int), x10
    T["pv_p_concedes"] = av.p_concedes.values[i0]
    T["pv_increase"] = -av.rating_defensive.values[i0]
    T.to_parquet(OUT / "pv_turnovers.parquet", index=False)
    U = units_player_season()
    rp = pd.read_parquet(ROOT / "data" / "system_fit" / "risk" / "risk_profile.parquet", columns=["season", "player_id", "minutes", "usage"]).dropna()
    rp = (rp.assign(w=rp.usage * rp.minutes).groupby(["season", "player_id"])[["w", "minutes"]].sum()
          .pipe(lambda d: (d.w / d.minutes).rename("usage")).reset_index())
    G = T.groupby(["season", "player_id"]).agg(n=("event_uid", "size"), pv_p=("pv_p_concedes", "sum"), pv_inc=("pv_increase", "sum"),
                                                goal10=("goal10", "sum"), npxg10=("npxg10", "sum"), exp_xg_a=("exp_xg_a", "sum"),
                                                xg_a=("xg_a", "sum")).reset_index()
    G = G.merge(U, on=["season", "player_id"], how="left").merge(rp, on=["season", "player_id"], how="left")
    G = G[(G.minutes >= MIN_MIN) & (G.group != "GK") & G.group.notna()].reset_index(drop=True)
    G["gap_goal"], G["gap_npxg"], G["gap_expxg"] = G.goal10 - G.pv_p, G.npxg10 - G.pv_p, G.exp_xg_a - G.pv_p
    for c in ("gap_goal", "gap_npxg", "gap_expxg"):
        G[c + "_per100"] = G[c] / G.n * 100
        G[c + "_p90"] = G[c] / G.minutes * 90
    G.to_parquet(OUT / "pv_gap_player_season.parquet", index=False)
    rng = np.random.default_rng(SEED_BOOT + 2)
    Td = T[T.season.isin(DEV)]
    pooled = {"turnovers_pv_actions": int(len(T)), "dev_turnovers": int(len(Td)),
              "mean_pv_p_concedes": float(Td.pv_p_concedes.mean()), "mean_pv_increase": float(Td.pv_increase.mean()),
              "mean_goal10": float(Td.goal10.mean()), "mean_npxg10": float(Td.npxg10.mean()), "mean_exp_xg_a": float(Td.exp_xg_a.mean())}
    mg = Td.groupby("match_id").agg(g=("goal10", "sum"), p=("pv_p_concedes", "sum"), x=("npxg10", "sum"))
    idx = rng.integers(0, len(mg), (N_BOOT, len(mg)))
    pooled["ratio_goal10_to_pv"] = float(mg.g.sum() / mg.p.sum())
    pooled["ratio_goal10_to_pv_90"] = [float(v) for v in np.percentile(mg.g.values[idx].sum(1) / mg.p.values[idx].sum(1), [5, 95])]
    pooled["ratio_npxg10_to_pv"] = float(mg.x.sum() / mg.p.sum())
    pooled["ratio_npxg10_to_pv_90"] = [float(v) for v in np.percentile(mg.x.values[idx].sum(1) / mg.p.values[idx].sum(1), [5, 95])]
    by_kind = Td.groupby("kind")[["pv_p_concedes", "pv_increase", "goal10", "npxg10", "exp_xg_a"]].mean().to_dict("index")
    corr = {}
    for scope, D in (("development", G[G.season.isin(DEV)]), ("2026-27 r1-10 (descriptive)", G[G.season == TEST])):
        D = D.dropna(subset=["usage"])
        corr[scope] = {}
        for c in ("gap_goal_per100", "gap_npxg_per100", "gap_expxg_per100", "gap_npxg_p90"):
            r = float(spearmanr(D.usage, D[c]).statistic)
            ii = rng.integers(0, len(D), (N_BOOT, len(D)))
            bs = [spearmanr(D.usage.values[i], D[c].values[i]).statistic for i in ii]
            corr[scope][c] = {"n": int(len(D)), "spearman": r, "interval90": [float(v) for v in np.percentile(bs, [5, 95])]}
        q = D.usage.quantile(0.8)
        corr[scope]["top_usage_quintile"] = {"n": int((D.usage >= q).sum()), "mean_gap_npxg_per100": float(D[D.usage >= q].gap_npxg_per100.mean()),
                                             "mean_gap_goal_per100": float(D[D.usage >= q].gap_goal_per100.mean()),
                                             "rest_mean_gap_npxg_per100": float(D[D.usage < q].gap_npxg_per100.mean()),
                                             "rest_mean_gap_goal_per100": float(D[D.usage < q].gap_goal_per100.mean())}
    res = {"pooled_development": pooled, "by_kind_development": by_kind, "gap_vs_usage": corr,
           "definitions": {"pv_p_concedes": "pv-v1.2 P(turnover team concedes within 10 actions) after the turnover action",
                           "pv_increase": "pv-v1.2 increase in P(concede) caused by the action (= -rating_defensive)",
                           "goal10": "opponent goal (incl. own goal by the turnover team) within the next 10 actions",
                           "npxg10": "opponent non-penalty xG (xg-v1.2) within the next 10 actions",
                           "gap": "sum over the player's pv-action turnovers of outcome minus pv P(concede); positive = pv underprices",
                           "usage": "risk profile usage (share of the team's on-ball actions while on the pitch), minutes-weighted over teams"}}
    (OUT / "pv_gap.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    log(json.dumps(pooled, indent=1) + "\n" + json.dumps(corr, indent=1))


# ------------------------------------------------------------------------------------------------ 6. named players
def stage_named():
    P = pd.read_parquet(OUT / "player_season.parquet")
    G = pd.read_parquet(OUT / "pv_gap_player_season.parquet")
    keep = ["season", "player_id", "player_name", "group", "teams", "minutes", "n", "turnovers_p90", "turnovers_p90_pct"]
    for t in TARGETS:
        keep += [f"{t}_p90", f"exp_{t}_p90", f"above_{t}_p90", f"above_{t}_p90_lo", f"above_{t}_p90_hi", f"above_{t}_per100",
                 f"above_{t}_per100_lo", f"above_{t}_per100_hi", f"above_{t}_p90_pct", f"above_{t}_per100_pct"]
    N = P[P.player_id.isin(NAMED)][keep].merge(
        G[["season", "player_id", "n", "pv_p", "pv_inc", "goal10", "npxg10", "exp_xg_a", "gap_goal", "gap_npxg", "gap_expxg",
           "gap_goal_per100", "gap_npxg_per100", "gap_expxg_per100", "usage"]].rename(columns={"n": "n_pv", "exp_xg_a": "exp_xg_a_pv"}),
        on=["season", "player_id"], how="left")
    N["player"] = N.player_id.map(NAMED)
    N = N.sort_values(["player", "season"])
    N.to_csv(OUT / "named_players.csv", index=False, encoding="utf-8")
    missing = [(nm, s) for pid, nm in NAMED.items() for s in DEV + [TEST] if not ((N.player_id == pid) & (N.season == s)).any()]
    (OUT / "named_missing.json").write_text(json.dumps({"below_900_minutes_or_absent": missing}, ensure_ascii=False, indent=1), encoding="utf-8")
    pd.set_option("display.width", 250)
    print(N[["player", "season", "minutes", "n", "xg_a_p90", "exp_xg_a_p90", "above_xg_a_p90", "above_xg_a_p90_lo", "above_xg_a_p90_hi",
             "above_xg_a_p90_pct", "gap_npxg_per100", "usage"]].round(3).to_string(index=False))


def stage_settings():
    import pv_v11 as pv
    skip = {"output_hashes.json", "prior_file_hashes.json"}
    files = sorted(p for p in OUT.rglob("*") if p.is_file() and p.name not in skip)
    h = {p.relative_to(ROOT).as_posix(): pv.sha_file(p) for p in files}
    (OUT / "output_hashes.json").write_text(json.dumps({"settings_sha256": verify_prereg(), "files": h}, indent=1), encoding="utf-8")
    log(f"{len(h)} output hashes")


if __name__ == "__main__":
    {"build": stage_build, "prereg": stage_prereg, "cv": stage_cv, "players": stage_players, "pvgap": stage_pvgap,
     "named": stage_named, "settings": stage_settings}.get(sys.argv[1] if len(sys.argv) > 1 else "", lambda: print(__doc__))()
