"""v4 Part A: game state for every event and every second of the 860 matches, and component sums per game-state cell.

    python src/game_state.py build        events_state, timeline, cell minutes, score check, minutes by state
    python src/game_state.py cells        component sums per team x match x cell (Parts B, E)

Rules: config/game_state_v1.json [rules] (hash-checked on load; committed before any result).

State: goals before the event (a goal counts from the next event; own goals credited to the other team; penalties are
goals). Man advantage: 11 minus dismissals (Red or SecondYellow on a player of that team) counted from the next event.
A dismissal with no recorded player (6 cards, all staff or bench by the evidence in dismissals.csv) does not change the
number of players. Minute bucket from (period, minute) for events, from the elapsed clock for time.

Cells: a cell is (goal difference, minute bucket, man advantage) from one team's point of view. The verified component
builders of context-v1, v1.1 and v1.2 are reused unchanged: inside this module only, `context_layer.persp_state` is
replaced (for the duration of one call) by a version that returns an integer cell code instead of leading/level/trailing,
and each event's diff_home carries the home-perspective code. Nothing is written outside data/game_state/.
"""
import contextlib
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_player_tables as bpt  # noqa: E402
import context_layer as cl  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "game_state"
CFG_PATH = ROOT / "config" / "game_state_v1.json"
VERSION = "game-state-v1"
BUCKETS = ["0-15", "16-30", "31-45+", "46-60", "61-75", "76-90+"]
STATE5 = ["leading_2plus", "leading_1", "drawing", "trailing_1", "trailing_2plus"]
STATE3 = {"leading_2plus": "leading", "leading_1": "leading", "drawing": "drawing", "trailing_1": "trailing",
          "trailing_2plus": "trailing"}
PEN_XG = 0.834286                      # xg-v1.2 penalty training rate (every penalty carries this value)
BIG_CHANCE = 0.3


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def canon(o):
    return json.dumps(o, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def config() -> dict:
    d = json.loads(CFG_PATH.read_text(encoding="utf-8"))
    if hashlib.sha256(canon(d["rules"])).hexdigest() != d["settings_sha256"]:
        raise SystemExit("config/game_state_v1.json: rules do not match their registered hash")
    return d["rules"]


def state5(gd) -> np.ndarray:
    g = np.asarray(gd)
    return np.select([g >= 2, g == 1, g == 0, g == -1], STATE5[:4], STATE5[4])


def state3(gd) -> np.ndarray:
    g = np.asarray(gd)
    return np.where(g > 0, "leading", np.where(g < 0, "trailing", "drawing"))


def event_bucket(period, minute) -> np.ndarray:
    p, m = np.asarray(period), np.asarray(minute)
    h1 = np.where(m < 15, 0, np.where(m < 30, 1, 2))
    h2 = np.where(m < 60, 3, np.where(m < 75, 4, 5))
    return np.where(p == "FirstHalf", h1, h2)


# --------------------------------------------------------------------------------------------- cell codes
# code = (gd + 20) * 1000 + bucket * 100 + (man_advantage + 10), always from one team's point of view
def encode(gd, b, ma):
    return (np.asarray(gd) + 20) * 1000 + np.asarray(b) * 100 + (np.asarray(ma) + 10)


def decode(code):
    c = np.asarray(code).astype(int)
    return c // 1000 - 20, (c // 100) % 10, c % 100 - 10


def _persp_cell(team, home, code_home):
    gd, b, ma = decode(code_home)
    away = np.asarray(team) != np.asarray(home)
    return encode(np.where(away, -gd, gd), b, np.where(away, -ma, ma))


@contextlib.contextmanager
def cell_states(ev: pd.DataFrame):
    """Inside the block, context_layer.persp_state returns cell codes and ev.diff_home holds the home-perspective code."""
    saved_fn, saved_diff = cl.persp_state, ev["diff_home"].copy()
    cl.persp_state = _persp_cell
    ev["diff_home"] = ev["cell_home"].values
    try:
        yield
    finally:
        cl.persp_state = saved_fn
        ev["diff_home"] = saved_diff.values


# --------------------------------------------------------------------------------------------- load and label
def card_types() -> pd.DataFrame:
    return pd.read_parquet(cl.CLEAN / "events_all.parquet", columns=["event_uid", "card_type"])


def prepared() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    inp = cl.load_inputs()
    ev = cl.prepare(inp["events"], inp["matches"], inp["gk"])
    ct = card_types().set_index("event_uid").card_type
    ev["card_type"] = ev.event_uid.map(ct)
    return ev, inp["matches"], inp


def label_events(ev: pd.DataFrame, mt: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Adds home-perspective goals/players before each event and the cell code; returns (ev, dismissals table)."""
    g = ev.groupby("match_id")
    ev["home_goals_before"] = (g.goal_home.cumsum() - ev.goal_home).astype(int)
    ev["away_goals_before"] = (g.goal_away.cumsum() - ev.goal_away).astype(int)
    dis = ev.card_type.isin(["Red", "SecondYellow"]) & (ev.type == "Card")
    has_player = ev.player_id.notna()
    # one dismissal per player and match (a duplicate card record of the same player counts once)
    first = ~ev[dis & has_player].duplicated(["match_id", "player_id"])
    counted = pd.Series(False, index=ev.index)
    counted.loc[first[first].index] = True
    ev["dis_home"] = (counted & (ev.team_id == ev.home)).astype(int)
    ev["dis_away"] = (counted & (ev.team_id == ev.away)).astype(int)
    g = ev.groupby("match_id")
    ev["home_players"] = 11 - (g.dis_home.cumsum() - ev.dis_home)
    ev["away_players"] = 11 - (g.dis_away.cumsum() - ev.dis_away)
    ev["bucket"] = event_bucket(ev.period, ev.minute)
    gd_home = ev.home_goals_before - ev.away_goals_before
    ev["cell_home"] = encode(gd_home, ev.bucket, ev.home_players - ev.away_players)
    rows = ev[dis].assign(counted=counted[dis], reason=np.where(
        counted[dis], "player dismissed: counted from the next event",
        np.where(has_player[dis], "duplicate card record of a player already dismissed: counted once",
                 "no player recorded; the team's players all keep appearing after the card (staff or bench dismissal): not counted")))
    tbl = rows[["match_id", "event_uid", "team_id", "player_id", "player_name", "period", "minute", "second", "card_type", "counted", "reason"]]
    return ev, tbl.reset_index(drop=True)


def timeline(ev: pd.DataFrame) -> pd.DataFrame:
    """Elapsed-time segments per match, cut at goals, counted dismissals and minute-bucket edges (home perspective)."""
    ends = bpt.half_ends(ev)
    out = []
    for mid, gm in ev.groupby("match_id", sort=True):
        h1 = float(ends.h1_end[mid]) * 60.0
        length = float(ends.match_length[mid]) * 60.0
        ch = gm[(gm.goal_home + gm.goal_away + gm.dis_home + gm.dis_away) > 0]
        edges = [0.0, 900.0, 1800.0, h1, h1 + 900.0, h1 + 1800.0, length] + [min(max(t, 0.0), length) for t in ch.el]
        edges = sorted(set(e for e in edges if 0.0 <= e <= length))
        ce = ch.el.clip(0, length).values
        gh, ga = np.cumsum(ch.goal_home.values), np.cumsum(ch.goal_away.values)
        dh, da = np.cumsum(ch.dis_home.values), np.cumsum(ch.dis_away.values)
        for a, b in zip(edges[:-1], edges[1:]):
            if b <= a:
                continue
            k = int(np.searchsorted(ce, a, side="right"))            # changes at or before the segment start apply
            mid_t = (a + b) / 2
            bucket = (0 if mid_t < 900 else 1 if mid_t < 1800 else 2) if mid_t < h1 else \
                (3 if mid_t - h1 < 900 else 4 if mid_t - h1 < 1800 else 5)
            out.append({"match_id": mid, "start_s": a, "end_s": b, "bucket": bucket,
                        "home_goals": int(gh[k - 1]) if k else 0, "away_goals": int(ga[k - 1]) if k else 0,
                        "home_players": 11 - (int(dh[k - 1]) if k else 0), "away_players": 11 - (int(da[k - 1]) if k else 0)})
    t = pd.DataFrame(out)
    t["minutes"] = (t.end_s - t.start_s) / 60.0
    return t


def cell_minutes(tl: pd.DataFrame, mt: pd.DataFrame) -> pd.DataFrame:
    m = mt.set_index("match_id")
    rows = []
    for side, other, sign in (("home", "away", 1), ("away", "home", -1)):
        d = tl.assign(team_id=tl.match_id.map(m[f"{side}_team_id"]).astype("int64"),
                      opponent_id=tl.match_id.map(m[f"{other}_team_id"]).astype("int64"),
                      gd=sign * (tl.home_goals - tl.away_goals), man_adv=sign * (tl.home_players - tl.away_players),
                      home=side == "home")
        rows.append(d)
    c = pd.concat(rows, ignore_index=True)
    c = c.groupby(["match_id", "team_id", "opponent_id", "home", "gd", "bucket", "man_adv"], as_index=False).minutes.sum()
    c["cell"] = encode(c.gd, c.bucket, c.man_adv)
    c["state5"], c["state3"] = state5(c.gd), state3(c.gd)
    c["minute_bucket"] = np.array(BUCKETS)[c.bucket]
    c["season"] = c.match_id.map(m.season)
    return c


def score_check(ev: pd.DataFrame, mt: pd.DataFrame) -> pd.DataFrame:
    g = ev.groupby("match_id")[["goal_home", "goal_away"]].sum()
    c = mt.set_index("match_id")[["season", "home_team", "away_team", "home_score", "away_score"]].join(g)
    c["og_home"] = ev[ev.is_own_goal & (ev.type == "Goal") & (ev.opp == ev.home)].groupby("match_id").size().reindex(c.index).fillna(0).astype(int)
    c["og_away"] = ev[ev.is_own_goal & (ev.type == "Goal") & (ev.opp == ev.away)].groupby("match_id").size().reindex(c.index).fillna(0).astype(int)
    c = c.rename(columns={"goal_home": "reconstructed_home", "goal_away": "reconstructed_away"}).fillna({"reconstructed_home": 0, "reconstructed_away": 0})
    c["match"] = (c.reconstructed_home == c.home_score) & (c.reconstructed_away == c.away_score)
    c["reason"] = np.where(c.match, "", "reconstructed score differs from the recorded result")
    return c.reset_index()


def minutes_by_state(cm: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    names = pd.concat([pd.read_parquet(cl.CLEAN / "matches_all.parquet", columns=["home_team_id", "home_team"]).set_axis(["team_id", "team"], axis=1),
                       pd.read_parquet(cl.CLEAN / "matches_all.parquet", columns=["away_team_id", "away_team"]).set_axis(["team_id", "team"], axis=1)]
                      ).drop_duplicates("team_id").set_index("team_id").team
    rows = []
    for scope, d in [("all", cm)] + [(s, g) for s, g in cm.groupby("season")]:
        tot = d.minutes.sum()
        for s in STATE5:
            rows.append({"scope": scope, "state": s, "display": STATE3[s], "team_minutes": d[d.state5 == s].minutes.sum(),
                         "share": d[d.state5 == s].minutes.sum() / tot})
    ov = pd.DataFrame(rows)
    ts = cm.pivot_table(index=["season", "team_id"], columns="state5", values="minutes", aggfunc="sum", fill_value=0.0)
    ts = ts.reindex(columns=STATE5, fill_value=0.0)
    tot = ts.sum(axis=1)
    out = ts.div(tot, axis=0).add_prefix("share_")
    out["minutes_total"] = tot
    for s3 in ("leading", "drawing", "trailing"):
        out[f"share_{s3}"] = sum(out[f"share_{s}"] for s in STATE5 if STATE3[s] == s3)
        out[f"minutes_{s3}"] = sum(ts[s] for s in STATE5 if STATE3[s] == s3)
    out = out.reset_index()
    out.insert(2, "team", out.team_id.map(names))
    return ov, out


def stage_build() -> dict:
    cfg = config()
    OUT.mkdir(parents=True, exist_ok=True)
    log("prepare events")
    ev, mt, _ = prepared()
    ev, dis = label_events(ev, mt)
    log("timeline")
    tl = timeline(ev)
    cm = cell_minutes(tl, mt)
    sc = score_check(ev, mt)
    ov, ts = minutes_by_state(cm)
    # per-event state, both perspectives
    es = pd.DataFrame({
        "match_id": ev.match_id.values, "event_uid": ev.event_uid.values, "team_id": ev.team_id.values, "period": ev.period.values,
        "minute": ev.minute.values, "second": ev.second.values, "elapsed_s": ev.el.round(2).values,
        "minute_bucket": np.array(BUCKETS)[ev.bucket.values], "home_team_id": ev.home.values, "away_team_id": ev.away.values,
        "home_goals_before": ev.home_goals_before.values, "away_goals_before": ev.away_goals_before.values})
    gd = es.home_goals_before - es.away_goals_before
    es["home_goal_diff"], es["away_goal_diff"] = gd, -gd
    es["home_state"], es["away_state"] = state5(gd), state5(-gd)
    es["home_players"], es["away_players"] = ev.home_players.values, ev.away_players.values
    es["home_man_advantage"] = es.home_players - es.away_players
    es["away_man_advantage"] = -es.home_man_advantage
    es["season"] = ev.season.values
    es["version"] = VERSION
    es.to_parquet(OUT / "events_state.parquet", index=False)
    tl.to_parquet(OUT / "timeline.parquet", index=False)
    cm.to_parquet(OUT / "cell_minutes.parquet", index=False)
    sc.to_csv(OUT / "score_check.csv", index=False)
    dis.to_csv(OUT / "dismissals.csv", index=False)
    ov.to_csv(OUT / "minutes_by_state.csv", index=False)
    ts.to_csv(OUT / "minutes_by_state_team_season.csv", index=False)
    summ = {"version": VERSION, "config_sha256": json.loads(CFG_PATH.read_text(encoding="utf-8"))["settings_sha256"],
            "matches": int(len(sc)), "score_matches": int(sc.match.sum()), "score_mismatches": sc.loc[~sc.match, ["match_id", "reason"]].to_dict("records"),
            "events": int(len(es)), "own_goals": int(sc.og_home.sum() + sc.og_away.sum()),
            "dismissals_counted": int(dis.counted.sum()), "dismissals_not_counted": int((~dis.counted).sum()),
            "team_minutes": float(cm.minutes.sum()),
            "share_all": {r.state: round(r.share, 4) for r in ov[ov.scope == "all"].itertuples()}}
    (OUT / "build_summary.json").write_text(json.dumps(summ, indent=1, default=str) + "\n", encoding="utf-8")
    log(json.dumps({k: v for k, v in summ.items() if k != "score_mismatches"}), "mismatches:", len(summ["score_mismatches"]))
    return {"events": ev, "timeline": tl, "cells": cm, "score": sc}


# --------------------------------------------------------------------------------------------- components per cell
def shot_frame(ev: pd.DataFrame) -> pd.DataFrame:
    p = pd.read_parquet(ROOT / "data" / "model" / "xg_v1.2" / "xg_shot_predictions.parquet", columns=["event_uid", "xg", "eval_status"])
    s = ev[["event_uid", "match_id", "team_id", "opp", "home", "cell_home"]].merge(p, on="event_uid", how="inner")
    s["pen"] = s.eval_status.str.startswith("penalty")
    return s


def cell_components(ev: pd.DataFrame, mt: pd.DataFrame) -> pd.DataFrame:
    import context_v11 as v11
    import context_v12 as v12
    keys = ["match_id", "team_id", "cell"]
    log("possessions")
    with cell_states(ev):
        poss = pd.concat([cl.match_possessions(g, {}) for _, g in ev.groupby("match_id", sort=True)], ignore_index=True)
        log("event components")
        a = cl.event_components(ev).rename_axis(keys)
        b = v11.event_components(ev).rename_axis(keys)
        b = b[[c for c in b.columns if c not in a.columns]]
        o = v12.provoked_components(ev).rename_axis(keys)
        w = json.loads((cl.OUT / "mix_weights_v1_1.json").read_text(encoding="utf-8"))
        w = w.get("weights", w)
        # behind-block flag uses the match's mix height (all cells pooled), as v1.1
        tot = b.groupby(level=["match_id", "team_id"]).sum()
        mix_match = v11.mix_height(tot, w)
        rec = v11.receptions(ev, mix_match)
        behind = rec[rec.behind_block].groupby(["match_id", "team_id", "state"]).size().rename("n_recv_behind_block").rename_axis(keys)
    poss["cell"] = poss.game_state.astype(int)
    ph = pd.read_parquet(cl.OUT / "possession_phases_v1_5.parquet", columns=["match_id", "poss_seq", "team_id", "phase_v1_5"])
    poss = poss.merge(ph, on=["match_id", "poss_seq", "team_id"], how="left", validate="one_to_one")
    if poss.phase_v1_5.isna().any():
        raise SystemExit("possessions do not line up with possession_phases_v1_5")
    pc = poss.assign(possessions=1.0, poss_passes=poss.n_passes_verified, poss_seconds=poss.duration_s,
                     regains=poss.won_by.isin(cl.REGAIN), high_turnovers=poss.high_turnover, losses_open_play=poss.lost_open_play,
                     counterpress_regains=poss.counterpress_regain,
                     ph_counter=poss.phase_v1_5 == "counter", ph_settled=poss.phase_v1_5 == "settled attack",
                     ph_transition=poss.phase_v1_5 == "transition other")
    pc = pc.groupby(keys)[cl.POSS_COMPONENTS + ["ph_counter", "ph_settled", "ph_transition"]].sum().astype(float)
    # shots, xG
    log("shots and value")
    s = shot_frame(ev)
    s["cell"] = _persp_cell(s.team_id, s.home, s.cell_home)
    s["cell_opp"] = _persp_cell(s.opp, s.home, s.cell_home)
    np_ = s[~s.pen]
    f = pd.DataFrame({"np_shots": np_.groupby(["match_id", "team_id", "cell"]).size(),
                      "npxg": np_.groupby(["match_id", "team_id", "cell"]).xg.sum(),
                      "big_chances": np_[np_.xg >= BIG_CHANCE].groupby(["match_id", "team_id", "cell"]).size(),
                      "penalties": s[s.pen].groupby(["match_id", "team_id", "cell"]).size()}).rename_axis(keys)
    ag = pd.DataFrame({"np_shots_against": np_.groupby(["match_id", "opp", "cell_opp"]).size(),
                       "npxg_against": np_.groupby(["match_id", "opp", "cell_opp"]).xg.sum(),
                       "big_chances_against": np_[np_.xg >= BIG_CHANCE].groupby(["match_id", "opp", "cell_opp"]).size(),
                       "penalties_against": s[s.pen].groupby(["match_id", "opp", "cell_opp"]).size()}).rename_axis(keys)
    # pass length (open play) and value (pv-v1.2)
    xp = pd.read_parquet(ROOT / "data" / "model" / "xpass_passes.parquet", columns=["event_uid", "length", "set_piece"])
    xp = xp[xp.set_piece == "none"].merge(ev[["event_uid", "match_id", "team_id", "home", "cell_home"]], on="event_uid", how="inner")
    xp["cell"] = _persp_cell(xp.team_id, xp.home, xp.cell_home)
    pl = xp.groupby(keys).agg(op_passes=("length", "size"), op_pass_length_sum=("length", "sum"))
    av = pd.read_parquet(ROOT / "data" / "model" / "pv_v1_2" / "action_values.parquet", columns=["event_uid", "match_id", "team_id", "rating_value"])
    av["base_uid"] = av.event_uid.str.replace(r"^carry_", "", regex=True)
    av = av.merge(ev[["event_uid", "home", "cell_home"]].rename(columns={"event_uid": "base_uid"}), on="base_uid", how="left")
    miss = av.cell_home.isna()
    av = av[~miss]
    av["cell"] = _persp_cell(av.team_id, av.home, av.cell_home.astype(int))
    pv = av.groupby(["match_id", "team_id", "cell"]).rating_value.sum().rename("pv_value").rename_axis(keys).to_frame()
    comp = pd.concat([a, b, o, behind, pc, f, ag, pl, pv], axis=1).fillna(0.0)
    comp = comp.reset_index()
    comp["team_id"] = comp.team_id.astype("int64")
    comp.attrs["pv_unmatched"] = int(miss.sum())
    return comp


def stage_cells() -> pd.DataFrame:
    config()
    log("prepare events")
    ev, mt, _ = prepared()
    ev, _ = label_events(ev, mt)
    comp = cell_components(ev, mt)
    cm = pd.read_parquet(OUT / "cell_minutes.parquet")
    keys = ["match_id", "team_id", "cell"]
    t = cm.merge(comp, on=keys, how="outer", indicator=True)
    orphan = t[t._merge == "right_only"]
    # events in a cell with no clock time (e.g. an event logged at the exact second of a goal): kept with 0 minutes
    t = t.drop(columns="_merge")
    gd, b, ma = decode(t.cell)
    t["gd"], t["bucket"], t["man_adv"] = gd, b, ma
    t["state5"], t["state3"], t["minute_bucket"] = state5(gd), state3(gd), np.array(BUCKETS)[b]
    m = mt.set_index("match_id")
    t["season"] = t.match_id.map(m.season)
    t["home"] = t.team_id == t.match_id.map(m.home_team_id)
    t["opponent_id"] = np.where(t.home, t.match_id.map(m.away_team_id), t.match_id.map(m.home_team_id)).astype("int64")
    t["minutes"] = t.minutes.fillna(0.0)
    num = [c for c in comp.columns if c not in keys]
    t[num] = t[num].fillna(0.0)
    # opponent passes in the same cell (flipped perspective) for possession share
    o = t[["match_id", "team_id", "cell", "passes"]].copy()
    og, ob, oma = decode(o.cell)
    o["cell"] = encode(-og, ob, -oma)
    o = o.rename(columns={"team_id": "opponent_id", "passes": "opp_passes"})
    t = t.merge(o, on=["match_id", "opponent_id", "cell"], how="left")
    t["opp_passes"] = t.opp_passes.fillna(0.0)
    # cells with no clock time hold only period markers (Start / FormationSet at the second-half kick-off): every
    # component is zero there; they are checked and dropped
    zero = t.minutes <= 0
    if t.loc[zero, num].abs().to_numpy().sum() > 0:
        raise SystemExit("a cell without clock time carries counted actions")
    t = t[~zero].reset_index(drop=True)
    t["version"] = VERSION
    t.to_parquet(OUT / "team_match_cells.parquet", index=False)
    info = {"rows": int(len(t)), "rows_zero_time_dropped": int(zero.sum()), "pv_actions_unmatched": comp.attrs.get("pv_unmatched", 0),
            "minutes": float(t.minutes.sum()), "np_shots": float(t.np_shots.sum()), "npxg": float(t.npxg.sum()),
            "np_shots_against_equals_for": bool(abs(t.np_shots.sum() - t.np_shots_against.sum()) < 1e-9)}
    (OUT / "cells_summary.json").write_text(json.dumps(info, indent=1) + "\n", encoding="utf-8")
    log(info)
    return t


if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else "build"
    {"build": stage_build, "cells": stage_cells}[stage]()
