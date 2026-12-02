"""App v2 data export -> app/data/v2/ (the v1 export in app/data/ is left unchanged).

    python app/build_data_v2.py        (about 3 minutes)

- actions_v2.parquet: pv-v1.2 actions (with is_penalty) with the context layer's possession (phases v1.5; possession_id as stored, assigned by
  re-running xg_features.possessions read-only and checked against the stored table), its phase, and the score before the action
- player_events.parquet: on-ball and defensive events for the position maps
- gk_shots.parquet: shots on target with the goalkeeper faced, baseline PSxG (v1 rule: the v1 PSxG model was not kept) and the save
- pcoe_2026_27.parquet: PCOE 2026-27 from the STORED frozen xpass-v1 test predictions (no refit, no rescoring), "test season"
- positions: data/positions_v2_1 metrics, reliability, catalogue; config/position_templates_v2_1.json; GK intervals (v2)
Inputs are only read; their sha256 is recorded in app/data/v2/meta.json.
"""
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

APP = Path(__file__).resolve().parent
ROOT = APP.parent
OUT = APP / "data" / "v2"
sys.path.insert(0, str(ROOT / "src"))
INPUTS = {}


def log(m):
    print(time.strftime("%H:%M:%S"), m, flush=True)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def src(rel):
    INPUTS[rel] = sha(ROOT / rel)
    return ROOT / rel


def has_q(q, name):
    return q.str.contains(f'"type": "{name}"', regex=False)


def season_fix(s):
    return s.str.replace(r"^(\d{4})/\d{2}(\d{2})$", r"\1-\2", regex=True)


# ------------------------------------------------------------------------------------------------ possessions
def event_possessions() -> pd.DataFrame:
    """event_uid -> possession_id exactly as the context layer numbers them (xg_features.possessions per match)."""
    import build_player_tables as bpt
    import context_layer as cl
    import xg_features as xf
    src("data/clean/events_all.parquet")
    inp = cl.load_inputs()
    ev = inp["events"]
    ev["q"] = bpt.qsets(ev)
    rows = []
    for mid, g in ev.groupby("match_id", sort=False):
        g = g.reset_index(drop=True)
        p = xf.possessions(g)
        rows.append(pd.DataFrame({"event_uid": g.loc[p.index, "event_uid"].values,
                                  "possession_id": [f"{mid}_{i}" for i in p.poss_id.values],
                                  "poss_team": p.poss_team.values}))
    E = pd.concat(rows, ignore_index=True)
    stored = pd.read_parquet(src("data/context/possession_phases_v1_5.parquet"), columns=["possession_id", "team_id", "phase_v1_5"])
    chk = E.drop_duplicates("possession_id").merge(stored, on="possession_id", how="outer", indicator=True)
    both = chk[chk._merge == "both"]
    assert (chk._merge == "both").mean() > 0.999, chk._merge.value_counts()
    assert (both.poss_team == both.team_id).mean() > 0.999
    log(f"possessions re-derived: {E.possession_id.nunique()} (stored {len(stored)}); team agreement {(both.poss_team == both.team_id).mean():.4f}")
    return E.merge(stored[["possession_id", "phase_v1_5"]], on="possession_id", how="left")


def export_actions(EP):
    import roles as rl
    av = pd.read_parquet(src("data/model/pv_v1_2/action_values.parquet"),            # pv-v1.2 (penalty baseline) is the default
                         columns=["event_uid", "match_id", "season", "action_seq", "period", "minute", "team_id", "player_id", "type",
                                  "result", "x", "y", "end_x", "end_y", "xg", "rating_value", "is_penalty"])
    assert set(av.match_id) <= set(rl.allowed_matches().match_id)
    ev = pd.read_parquet(ROOT / "data" / "clean" / "events_all.parquet", columns=["event_uid", "expanded_minute", "second"])
    av = av.merge(ev, on="event_uid", how="left").merge(EP[["event_uid", "possession_id", "phase_v1_5"]], on="event_uid", how="left")
    av = av.sort_values(["match_id", "action_seq"]).reset_index(drop=True)
    g = av.groupby("match_id")
    av["possession_id"] = g.possession_id.ffill()          # inferred carries (no event) stay in the possession they follow
    av["phase_v1_5"] = av.groupby("match_id").phase_v1_5.ffill()
    av["t"] = (av.expanded_minute.astype(float) * 60 + av.second.astype(float))
    av["t"] = av.groupby("match_id").t.transform(lambda s: s.ffill().bfill())
    # score before each action (own goals count for the other team)
    m = pd.read_parquet(src("data/clean/matches_all.parquet"), columns=["match_id", "home_team_id", "away_team_id", "home_score", "away_score"])
    av = av.merge(m, on="match_id", how="left")
    goal = (av.type == "shot") & (av.result == "success")
    og = av.type == "own_goal"
    scorer_home = np.where(og, av.team_id != av.home_team_id, av.team_id == av.home_team_id)
    gh = ((goal | og) & scorer_home).astype(int)
    ga = ((goal | og) & ~scorer_home).astype(int)
    av["score_home"] = gh.groupby(av.match_id).cumsum() - gh
    av["score_away"] = ga.groupby(av.match_id).cumsum() - ga
    fin = av.groupby("match_id").agg(h=("score_home", "last"), a=("score_away", "last"), gh=("home_score", "first"), ga=("away_score", "first"))
    last_g = av.assign(gh_=gh, ga_=ga).groupby("match_id")[["gh_", "ga_"]].sum()
    ok = ((fin.h + 0 <= fin.gh) & (last_g.gh_ == fin.gh) & (last_g.ga_ == fin.ga)).mean()
    log(f"score check (goals in actions = final score): {ok:.3f}")
    RESTART = {"throw_in", "free_kick", "corner", "goal_kick"}
    av["restart"] = av.type.isin(RESTART)
    av = av.drop(columns=["expanded_minute", "second", "home_score", "away_score"])
    for c in ("x", "y", "end_x", "end_y", "xg", "rating_value", "t"):
        av[c] = av[c].astype("float32")
    av.to_parquet(OUT / "actions_v2.parquet", index=False)
    log(f"actions_v2 {len(av)}; with possession {av.possession_id.notna().mean():.4f}")


def export_player_events():
    ev = pd.read_parquet(ROOT / "data" / "clean" / "events_all.parquet",
                         columns=["match_id", "event_uid", "season", "player_id", "team_id", "type", "outcome", "x_m", "y_m", "end_x_m",
                                  "end_y_m", "minute", "qualifiers"])
    ev["season"] = season_fix(ev.season)
    T, q = ev.type, ev.qualifiers
    keep = T.isin(["Tackle", "Interception", "BallRecovery", "Clearance", "Aerial", "Challenge", "Claim", "Punch", "KeeperSweeper",
                   "Smother", "TakeOn"]) | ((T == "Save") & has_q(q, "OutfielderBlock")) | ((T == "Pass") & has_q(q, "KeyPass"))
    E = ev[keep].copy()
    E["type"] = np.where((E.type == "Save"), "Block", E.type)
    E["won"] = E.outcome == "Successful"
    sp = has_q(E.qualifiers, "CornerTaken") | has_q(E.qualifiers, "FreekickTaken") | has_q(E.qualifiers, "IndirectFreekickTaken")
    E["set_piece"] = (E.type == "Pass") & sp
    E["assist"] = (E.type == "Pass") & (has_q(E.qualifiers, "IntentionalGoalAssist") | has_q(E.qualifiers, "GoalAssist"))
    E["headed"] = has_q(E.qualifiers, "Head")
    E = E.drop(columns=["qualifiers", "outcome"]).rename(columns={"x_m": "x", "y_m": "y", "end_x_m": "end_x", "end_y_m": "end_y"})
    E.to_parquet(OUT / "player_events.parquet", index=False)
    log(f"player_events {len(E)}")


def export_gk():
    import positions as v1
    S = pd.read_parquet(src("data/positions/shots_on_target.parquet")).merge(pd.read_parquet(src("data/positions/pred_PSxG.parquet")),
                                                                           on="event_uid")
    pm = v1.player_matches()
    gks = v1.gk_on_pitch(pm)
    m = pd.read_parquet(ROOT / "data" / "clean" / "matches_all.parquet", columns=["match_id", "home_team_id", "away_team_id"])
    S = S.merge(m, on="match_id")
    S["opp_id"] = np.where(S.team_id == S.home_team_id, S.away_team_id, S.home_team_id)
    ev = pd.read_parquet(ROOT / "data" / "clean" / "events_all.parquet",
                         columns=["event_uid", "match_id", "team_event_id", "team_id", "type", "minute", "qualifiers"])
    S = S.merge(ev[["event_uid", "minute"]], on="event_uid", how="left")
    S["gk"] = v1.assign_gk(S, gks, "opp_id")
    # the keeper's Save event that answers each shot (OppositeRelatedEvent -> the shot's team_event_id)
    sv = ev[(ev.type == "Save") & ~has_q(ev.qualifiers, "OutfielderBlock")].copy()
    sv["rel"] = sv.qualifiers.str.extract(r'"OppositeRelatedEvent", "value": "(\d+)"')[0].astype(float)
    shot_te = ev[["event_uid", "match_id", "team_event_id", "team_id"]].rename(columns={"event_uid": "shot_uid", "team_event_id": "rel",
                                                                                      "team_id": "shot_team"})
    sv = sv.merge(shot_te, on=["match_id", "rel"], how="inner")
    sv = sv[sv.shot_team != sv.team_id].drop_duplicates("event_uid")
    S = S.merge(sv[["shot_uid", "event_uid"]].rename(columns={"shot_uid": "event_uid", "event_uid": "save_uid"}), on="event_uid", how="left")
    S = S.rename(columns={"p_used": "psxg_baseline", "y": "goal"})
    S[["match_id", "event_uid", "season", "team_id", "opp_id", "gk", "minute", "goal_mouth_y", "goal_mouth_z", "xg", "psxg_baseline",
       "goal", "save_uid", "is_penalty"]].to_parquet(OUT / "gk_shots.parquet", index=False)
    log(f"gk_shots {len(S)}; with keeper {S.gk.notna().mean():.4f}; saves linked {S.save_uid.notna().sum()}")


def export_pcoe_test():
    xp = pd.read_parquet(src("data/model/xpass_v1/xpass_predictions.parquet"), columns=["event_uid", "season", "xpass", "eval_status"])
    xp = xp[xp.season == "2026-27"]
    assert (xp.eval_status == "test (scored once)").all()
    ev = pd.read_parquet(ROOT / "data" / "clean" / "events_all.parquet", columns=["event_uid", "player_id", "team_id", "outcome", "type"])
    P = xp.merge(ev, on="event_uid", how="inner")
    P["completed"] = (P.outcome == "Successful").astype(float)
    g = P.groupby(["player_id", "team_id"]).agg(passes=("xpass", "size"), completed=("completed", "sum"), expected=("xpass", "sum")).reset_index()
    g["pcoe_per100"] = (g.completed - g.expected) / g.passes * 100
    g["season"] = "2026-27"
    g["label"] = "test season: stored frozen xpass-v1 test predictions (no refit, no rescoring)"
    g.to_parquet(OUT / "pcoe_2026_27.parquet", index=False)
    log(f"pcoe 2026-27: {len(g)} player-teams from {len(P)} stored test predictions")


def export_positions():
    for rel, name in (("data/positions_v2_1/player_season_metrics.parquet", "positions_metrics.parquet"),
                      ("data/positions_v2_1/reliability.csv", "positions_reliability.csv"),
                      ("data/positions_v2_1/catalogue.json", "positions_catalogue.json"),
                      ("config/position_templates_v2_1.json", "position_templates_v2_1.json"),
                      ("data/positions_v2/gk_goals_prevented_intervals.parquet", "gk_intervals.parquet"),
                      ("data/positions_v2/cv_results.json", "position_models_v2_cv.json")):
        shutil.copyfile(src(rel), OUT / name)
    log("positions copied")


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    EP = event_possessions()
    export_actions(EP)
    export_player_events()
    export_gk()
    export_pcoe_test()
    export_positions()
    files = {p.name: {"bytes": p.stat().st_size, "sha256": sha(p)} for p in sorted(OUT.glob("*")) if p.name != "meta.json"}
    (OUT / "meta.json").write_text(json.dumps({"built": time.strftime("%Y-%m-%d %H:%M:%S"), "inputs_sha256": INPUTS, "outputs": files},
                                              indent=1), encoding="utf-8")
    log(f"done ({time.time() - t0:.0f}s): {sum(f['bytes'] for f in files.values()) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
