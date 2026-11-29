"""System fit, Part B: risk profile of outfield player-seasons (descriptive; roles-v1 units, >= 900 outfield minutes).
Development seasons and 2026-27 rounds 1-10 are labelled separately; peers are taken within the same label.

    python src/system_fit_risk.py          writes data/system_fit/risk/*.csv / parquet and prints the named players

Definitions (all from pv-v1.1 RATING values unless stated):
  gains / losses per 90       sum of positive / negative rating values of the player's actions, x 90 / outfield minutes
  turnovers per 90            failed open-play passes and crosses, failed take-ons, dispossessions (raw Dispossessed) and
                              miscontrols (raw BallTouch, unsuccessful)
  value lost per turnover     drop in the team's P(score) - P(concede) from the state before the turnover (after the
                              previous action) to the state after the next action (pv-v1.1 classifier probabilities)
  location                    own third (x < 35 m), middle third, final third (x >= 70 m) of the turnover
  counter risk                opponent possessions classified 'counter' (phases v1.5) that start within 5 s after the
                              player's turnover (the last turnover of the player's team before the counter starts);
                              per 90, and the xG of those counter possessions (penalties excluded)
  risky passes                through balls, passes ending in the box, crosses: attempts per 90, completion rate, xPass
                              (v1) expected rate and PCOE per 100 on these passes
  shots                       shots per 90, mean xG per shot (xg-v1.2, non-penalty), total shot rating value (xG minus
                              the possession's prior value: negative = shots that wasted better possessions)
  goals - xG                  non-penalty goals minus non-penalty xG pooled over every allowed season, 90% interval from
                              the shot-level Bernoulli variance
  usage                       the player's on-ball actions / the team's on-ball actions while the player was on the pitch
  on / off                    team non-penalty xG difference per 90 and team rating value per 90 with the player on vs
                              off (team matches of that season; off < 270 minutes flagged)
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import context_layer as cl  # noqa: E402
import pv_v11 as pv  # noqa: E402
import roles  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "system_fit" / "risk"
DEV = ["2024-25", "2025-26"]
ONBALL = ["pass", "cross", "carry", "take_on", "shot", "throw_in", "free_kick", "corner"]
NAMED = ["Bruno Fernandes", "Cole Palmer", "Martin Ødegaard", "Florian Wirtz", "Rayan Cherki", "James Maddison",
         "Mikkel Damsgaard", "Dominik Szoboszlai", "Morgan Gibbs-White", "Kevin De Bruyne"]
BOX = (88.5, 13.84, 54.16)
Z90 = 1.6448536269514722


def log(m):
    print(time.strftime("%H:%M:%S"), m, flush=True)


def third(x):
    return np.where(x < 35, "own third", np.where(x >= 70, "final third", "middle third"))


def load_actions():
    av = pd.read_parquet(pv.OUT / "action_values.parquet", columns=["event_uid", "match_id", "season", "action_seq", "period",
                                                                    "team_id", "player_id", "type", "result", "x", "y",
                                                                    "xg", "restart_kind", "p_scores", "p_concedes",
                                                                    "rating_value"])
    t = pd.read_parquet(ROOT / "data" / "model" / "pv_v1" / "actions.parquet", columns=["event_uid", "t", "minute"])
    av = av.merge(t, on="event_uid", how="left").sort_values(["match_id", "action_seq"]).reset_index(drop=True)
    av["player_id"] = av.player_id.astype("Int64")
    return av


def turnovers(av: pd.DataFrame) -> pd.DataFrame:
    """Every turnover with its location, the player's team and the value lost."""
    m_pv = (((av.type.isin(["pass", "cross"])) & (av.result == "fail") & (av.restart_kind == ""))
            | ((av.type == "take_on") & (av.result == "fail")))
    t1 = av[m_pv][["match_id", "season", "period", "t", "team_id", "player_id", "x", "y", "type", "action_seq"]].copy()
    t1["kind"] = np.where(t1.type == "take_on", "failed take-on", "failed pass")
    ev = pd.read_parquet(cl.CLEAN / "events_all.parquet", columns=["match_id", "type", "outcome", "minute", "second",
                                                                    "team_id", "player_id", "x_m", "y_m"],
                         filters=[("type", "in", ["Dispossessed", "BallTouch"])])
    ev = ev[(ev.type == "Dispossessed") | ((ev.type == "BallTouch") & (ev.outcome == "Unsuccessful"))]
    ev = ev[ev.match_id.isin(set(av.match_id))]
    t2 = pd.DataFrame({"match_id": ev.match_id.values.astype("int64"),
                       "t": (ev.minute.astype(float) * 60 + ev.second.astype(float).fillna(0)).values,
                       "team_id": ev.team_id.values, "player_id": ev.player_id.astype("Int64").values, "x": ev.x_m.values,
                       "y": ev.y_m.values, "kind": np.where(ev.type == "Dispossessed", "dispossessed", "miscontrol")})
    # place raw turnovers in the action sequence: the last pv action at or before the event time
    seq = av[["match_id", "t", "action_seq"]].astype({"match_id": "int64", "t": float}).sort_values(["t"])
    t2 = pd.merge_asof(t2.sort_values("t"), seq, on="t", by="match_id", direction="backward").dropna(subset=["action_seq"])
    t2["action_seq"] = t2.action_seq.astype(int) + 0.5                      # between that action and the next
    t2["season"] = t2.match_id.map(av.drop_duplicates("match_id").set_index("match_id").season)
    T = pd.concat([t1.drop(columns="type"), t2], ignore_index=True)
    # states before / after from the team's side (vectorised per match)
    a = av[["match_id", "action_seq", "team_id", "p_scores", "p_concedes"]].sort_values(["match_id", "action_seq"])
    T = T.reset_index(drop=True)
    before, after = np.full(len(T), np.nan), np.full(len(T), np.nan)
    tg = T.groupby("match_id").indices
    for mid, g in a.groupby("match_id", sort=False):
        if mid not in tg:
            continue
        ix = tg[mid]
        s_ = g.action_seq.values.astype(float)
        tm, v = g.team_id.values, (g.p_scores - g.p_concedes).values
        q = T.action_seq.values[ix].astype(float)
        own = T.team_id.values[ix]
        is_int = np.equal(np.mod(q, 1), 0)
        i = np.searchsorted(s_, q)                       # exact position (int) or first greater (x.5)
        b = i - 1
        n = np.where(is_int, i + 1, i)
        okb, okn = b >= 0, n < len(s_)
        bb, nn = np.clip(b, 0, len(s_) - 1), np.clip(n, 0, len(s_) - 1)
        before[ix] = np.where(okb, np.where(tm[bb] == own, v[bb], -v[bb]), np.nan)
        after[ix] = np.where(okn, np.where(tm[nn] == own, v[nn], -v[nn]), np.nan)
    T["value_lost"] = np.array(before) - np.array(after)
    T["third"] = third(T.x.values)
    return T


def view(key, mid, seq, team):
    if seq is None:
        return np.nan
    r = key.loc[(mid, seq)]
    v = r.p_scores - r.p_concedes
    return v if r.team_id == team else -v


def counters_from_turnovers(T: pd.DataFrame) -> pd.DataFrame:
    ph = pd.read_parquet(cl.OUT / "possession_phases_v1_5.parquet", columns=["match_id", "team_id", "start_s", "phase_v1_5", "xg"])
    c = ph[(ph.phase_v1_5 == "counter") & ph.match_id.isin(set(T.match_id))].copy()
    sh = pd.read_parquet(ROOT / "data" / "model" / "xg_shots.parquet", columns=["event_uid", "match_id", "team_id", "is_penalty"])
    # counter xG: possession xG minus any penalty xG in it is not separable here; penalties inside counters are rare
    c["t"] = c.start_s.astype(float)
    c["match_id"] = c.match_id.astype("int64")
    tt = T.astype({"match_id": "int64", "t": float}).sort_values("t")[["match_id", "t", "team_id", "player_id"]].rename(
        columns={"team_id": "lost_by"})
    c = pd.merge_asof(c.sort_values("t"), tt.assign(t_turn=tt.t), on="t", by="match_id", direction="backward",
                      tolerance=5.0)
    c = c[c.lost_by.notna() & (c.lost_by != c.team_id)]
    del sh
    return c


def risky_passes() -> pd.DataFrame:
    x = pd.read_parquet(ROOT / "data" / "model" / "xpass_passes.parquet",
                        columns=["event_uid", "match_id", "season", "team_id", "player_id", "completed", "end_x", "end_y",
                                 "through_ball", "cross", "set_piece"])
    pr = pd.read_parquet(ROOT / "data" / "model" / "xpass_v1" / "xpass_predictions.parquet", columns=["event_uid", "xpass"])
    x = x.merge(pr, on="event_uid", how="inner")
    into_box = (x.end_x >= BOX[0]) & x.end_y.between(BOX[1], BOX[2])
    x = x[(x.through_ball.astype(bool) | x.cross.astype(bool) | into_box) & (x.set_piece == "none")]
    x["player_id"] = x.player_id.astype("int64")
    return x


def on_windows(units: pd.DataFrame) -> pd.DataFrame:
    pm = pd.read_parquet(cl.CLEAN / "player_tables" / "player_match.parquet",
                         columns=["match_id", "player_id", "team_id", "minute_on", "minute_off", "minutes"])
    pm = pm[pm.minutes > 0].copy()
    pm["player_id"] = pm.player_id.astype("int64")
    return pm


def build():
    OUT.mkdir(parents=True, exist_ok=True)
    allowed = roles.allowed_matches()
    sm = pd.read_parquet(ROOT / "data" / "roles" / "season_memberships.parquet")
    sm["label"] = np.where(sm.season.isin(DEV), "development", "2026-27 rounds 1-10")
    dev_u = sm[sm.season.isin(DEV)]
    sm["depth"] = (sm.onball_mean_x - dev_u.onball_mean_x.mean()) / dev_u.onball_mean_x.std()
    U = sm[["season", "label", "player_id", "team_id", "player_name", "team", "role", "depth", "minutes", "position_group"]].copy()
    U["player_id"] = U.player_id.astype("int64")
    key = ["season", "player_id", "team_id"]
    log("actions")
    av = load_actions()
    av = av[av.match_id.isin(set(allowed.match_id))]
    pa = av[av.player_id.notna()].copy()
    pa["player_id"] = pa.player_id.astype("int64")
    g = pa.groupby(key)
    R = U.set_index(key)
    R["gains"] = g.rating_value.apply(lambda s: s[s > 0].sum())
    R["losses"] = g.rating_value.apply(lambda s: s[s < 0].sum())
    R["actions_onball"] = pa[pa.type.isin(ONBALL)].groupby(key).size()
    sh = pa[(pa.type == "shot")]
    xs = pd.read_parquet(ROOT / "data" / "model" / "xg_shots.parquet", columns=["event_uid", "is_penalty", "goal"])
    sh = sh.merge(xs, on="event_uid", how="left")
    np_ = sh[~sh.is_penalty.fillna(False).astype(bool)]
    R["shots"] = sh.groupby(key).size()
    R["np_shots"] = np_.groupby(key).size()
    R["np_xg"] = np_.groupby(key).xg.sum()
    R["shot_value"] = sh.groupby(key).rating_value.sum()
    R = R.fillna({"gains": 0, "losses": 0, "actions_onball": 0, "shots": 0, "np_shots": 0, "np_xg": 0, "shot_value": 0})
    p90 = 90 / R.minutes
    R["gains_p90"], R["losses_p90"] = R.gains * p90, R.losses * p90
    R["net_p90"] = R.gains_p90 + R.losses_p90
    R["value_per100_actions"] = (R.gains + R.losses) / R.actions_onball.clip(lower=1) * 100
    R["shots_p90"] = R.shots * p90
    R["xg_per_shot"] = R.np_xg / R.np_shots.where(R.np_shots > 0)
    log("turnovers")
    T = turnovers(av)
    T = T[T.player_id.notna()].copy()
    T["player_id"] = T.player_id.astype("int64")
    T.to_parquet(OUT / "turnovers.parquet", index=False)
    tg = T.groupby(key)
    R["turnovers"] = tg.size()
    R["turnovers"] = R.turnovers.fillna(0)
    R["turnovers_p90"] = R.turnovers * p90
    R["value_lost_per_turnover"] = tg.value_lost.mean()
    for th in ("own third", "middle third", "final third"):
        s = T[T.third == th].groupby(key)
        n = s.size().reindex(R.index).fillna(0)
        R[f"turnovers_p90_{th.split()[0]}"] = n * p90
        R[f"value_lost_{th.split()[0]}"] = s.value_lost.mean()
    log("counters")
    C = counters_from_turnovers(T.assign(team_id=T.team_id.astype("int64")))
    C["season"] = C.match_id.map(allowed.set_index("match_id").season)
    C["player_id"] = C.player_id.astype("int64")
    C["team_id"] = C.lost_by.astype("int64")
    C.to_parquet(OUT / "counters_after_turnovers.parquet", index=False)
    cg = C.groupby(["season", "player_id", "team_id"])
    R["counters_conceded_p90"] = cg.size().reindex(R.index).fillna(0) * p90
    R["counter_xg_conceded_p90"] = cg.xg.sum().reindex(R.index).fillna(0) * p90
    log("risky passes")
    X = risky_passes()
    X = X[X.match_id.isin(set(allowed.match_id))]
    xg_ = X.groupby(key)
    R["risky_attempts"] = xg_.size().reindex(R.index).fillna(0)
    R["risky_p90"] = R.risky_attempts * p90
    R["risky_success"] = xg_.completed.mean()
    R["risky_xpass"] = xg_.xpass.mean()
    R["risky_pcoe_per100"] = (R.risky_success - R.risky_xpass) * 100
    log("usage and on/off")
    pm = on_windows(U)
    pm = pm[pm.match_id.isin(set(allowed.match_id))]
    pm["season"] = pm.match_id.map(allowed.set_index("match_id").season)
    ob = av[av.type.isin(ONBALL)][["match_id", "team_id", "minute"]]
    obm = {k: np.sort(g.minute.values) for k, g in ob.groupby(["match_id", "team_id"])}
    team_sh = pd.read_parquet(ROOT / "data" / "model" / "xg_shots.parquet", columns=["event_uid", "match_id", "team_id", "minute", "is_penalty"])
    team_sh = team_sh.merge(pd.read_parquet(ROOT / "data" / "model" / "xg_v1.2" / "xg_shot_predictions.parquet",
                                            columns=["event_uid", "xg"]), on="event_uid")
    team_sh = team_sh[~team_sh.is_penalty.astype(bool)]
    shm = {k: (g.minute.values, g.xg.values) for k, g in team_sh.groupby(["match_id", "team_id"])}
    rvm = {k: (g.minute.values, g.rating_value.values) for k, g in av.groupby(["match_id", "team_id"])}
    mlen = av.groupby("match_id").minute.max() + 1
    opp = av.groupby("match_id").team_id.unique()
    unitset = set(zip(U.season, U.player_id, U.team_id))
    acc = {}
    for r in pm.itertuples(index=False):
        k = (r.season, r.player_id, r.team_id)
        if k not in unitset or pd.isna(r.minute_on):
            continue
        lo, hi = r.minute_on, max(r.minute_off, r.minute_on)
        a = acc.setdefault(k, {"team_onball_on": 0.0, "on_min": 0.0, "xgd_on": 0.0, "rv_on": 0.0, "matches": set()})
        a["matches"].add(r.match_id)
        mm = obm.get((r.match_id, r.team_id), np.array([]))
        a["team_onball_on"] += ((mm >= lo) & (mm < hi)).sum()
        a["on_min"] += hi - lo
        o = [t for t in opp.get(r.match_id, []) if t != r.team_id]
        for tm, sgn in [(r.team_id, 1)] + [(t, -1) for t in o]:
            mn, xv = shm.get((r.match_id, tm), (np.array([]), np.array([])))
            a["xgd_on"] += sgn * xv[(mn >= lo) & (mn < hi)].sum()
        mn, rv = rvm.get((r.match_id, r.team_id), (np.array([]), np.array([])))
        a["rv_on"] += rv[(mn >= lo) & (mn < hi)].sum()
    # team totals per season (all the team's allowed matches)
    tm_tot = {}
    for (mid, tm), (mn, rv) in rvm.items():
        s = allowed.set_index("match_id").season.get(mid)
        o = [t for t in opp.get(mid, []) if t != tm]
        xgd = shm.get((mid, tm), (None, np.array([])))[1].sum() - sum(shm.get((mid, t), (None, np.array([])))[1].sum() for t in o)
        d = tm_tot.setdefault((s, tm), {"min": 0.0, "xgd": 0.0, "rv": 0.0})
        d["min"] += mlen[mid]
        d["xgd"] += xgd
        d["rv"] += rv.sum()
    rows = []
    for k, a in acc.items():
        tt = tm_tot.get((k[0], k[2]), {"min": np.nan, "xgd": np.nan, "rv": np.nan})
        off = tt["min"] - a["on_min"]
        rows.append({"season": k[0], "player_id": k[1], "team_id": k[2], "team_onball_on": a["team_onball_on"],
                     "on_minutes": a["on_min"], "off_minutes": off,
                     "on_xgd_p90": a["xgd_on"] / a["on_min"] * 90 if a["on_min"] else np.nan,
                     "off_xgd_p90": (tt["xgd"] - a["xgd_on"]) / off * 90 if off > 0 else np.nan,
                     "on_rv_p90": a["rv_on"] / a["on_min"] * 90 if a["on_min"] else np.nan,
                     "off_rv_p90": (tt["rv"] - a["rv_on"]) / off * 90 if off > 0 else np.nan})
    O = pd.DataFrame(rows).set_index(key)
    R = R.join(O)
    R["usage"] = R.actions_onball / R.team_onball_on
    R["onoff_xgd_p90"] = R.on_xgd_p90 - R.off_xgd_p90
    R["onoff_rv_p90"] = R.on_rv_p90 - R.off_rv_p90
    R["off_minutes_lt_270"] = R.off_minutes < 270
    # goals - xG pooled over all allowed seasons (per player)
    np2 = np_.assign(var=np_.xg * (1 - np_.xg))
    gp = np2.groupby("player_id").agg(np_goals=("goal", "sum"), np_xg_all=("xg", "sum"), v=("var", "sum"))
    gp["goals_minus_xg"] = gp.np_goals - gp.np_xg_all
    gp["gmx_lo"] = gp.goals_minus_xg - Z90 * np.sqrt(gp.v)
    gp["gmx_hi"] = gp.goals_minus_xg + Z90 * np.sqrt(gp.v)
    R = R.reset_index().merge(gp[["np_goals", "np_xg_all", "goals_minus_xg", "gmx_lo", "gmx_hi"]].reset_index(),
                              on="player_id", how="left")
    # peer percentiles: same role, depth within 0.5 SD, same label
    METRICS = ["gains_p90", "losses_p90", "net_p90", "turnovers_p90", "value_lost_per_turnover", "turnovers_p90_own",
               "turnovers_p90_middle", "turnovers_p90_final", "value_lost_own", "value_lost_middle", "value_lost_final",
               "counters_conceded_p90", "counter_xg_conceded_p90", "risky_p90", "risky_success", "risky_xpass",
               "risky_pcoe_per100", "shots_p90", "xg_per_shot", "shot_value", "goals_minus_xg", "usage",
               "value_per100_actions", "onoff_xgd_p90", "onoff_rv_p90"]
    for m in METRICS:
        pct = np.full(len(R), np.nan)
        for i, r in enumerate(R.itertuples(index=False)):
            peers = R[(R.label == r.label) & (R.role == r.role) & ((R.depth - r.depth).abs() <= 0.5)]
            v = getattr(r, m)
            pv_ = peers[m].dropna()
            if pd.notna(v) and len(pv_) > 1:
                pct[i] = 100 * ((pv_ < v).sum() + 0.5 * (pv_ == v).sum()) / len(pv_)
        R[f"{m}_pct"] = pct
    R["n_peers"] = [int(((R.label == r.label) & (R.role == r.role) & ((R.depth - r.depth).abs() <= 0.5)).sum())
                    for r in R.itertuples(index=False)]
    R.to_parquet(OUT / "risk_profile.parquet", index=False)
    named = R[R.player_name.isin(NAMED)].sort_values(["player_name", "season"])
    named.to_csv(OUT / "named_players.csv", index=False, encoding="utf-8")
    missing = sorted(set(NAMED) - set(named.player_name))
    log(f"risk profile: {len(R)} player-seasons; named rows {len(named)}; not found: {missing}")
    gk_breakdown()
    return R, METRICS


def gk_breakdown():
    t = pd.read_csv(pv.OUT / "sense_top15_season.csv")
    g = t[(t.season == "2026-27") & (t.position_group == "goalkeeper")]
    av = pd.read_parquet(pv.OUT / "action_values.parquet", columns=["season", "player_id", "team_id", "type", "result", "rating_value", "match_value"])
    av = av[av.season == "2026-27"]
    pl = pd.read_parquet(pv.OUT / "player_season_pv.parquet")
    pl = pl[pl.season == "2026-27"]
    rows = []
    for r in g.itertuples(index=False):
        p = pl[(pl.player_name == r.player_name) & (pl.team == r.team)].iloc[0]
        a = av[(av.player_id == p.player_id) & (av.team_id == p.team_id)]
        s = a.groupby("type").agg(n=("rating_value", "size"), rating=("rating_value", "sum"), match=("match_value", "sum"))
        s["rating_p90"] = s.rating * 90 / r.minutes
        s["match_p90"] = s.match * 90 / r.minutes
        for ty, x in s.iterrows():
            rows.append({"player_name": r.player_name, "team": r.team, "minutes": r.minutes,
                         "rating_value_per90": r.rating_value_per90, "type": ty, "n": int(x.n),
                         "rating_p90": x.rating_p90, "match_p90": x.match_p90})
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "gk_2026_27_breakdown.csv", index=False, encoding="utf-8")
    return out


if __name__ == "__main__":
    build()
