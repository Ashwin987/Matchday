"""Position-specific metrics, xDuel and PSxG models, reliability, templates (data/positions/).

    python src/positions.py check       Step 0: what the saved data contain (counts)
    python src/positions.py groups      Step 1: position group per player-season-team (listed positions, minutes-weighted)
    python src/positions.py prereg      writes config/position_models_preregistration.json (BEFORE any fit; commit it alone)
    python src/positions.py base        per-event tables for the models and per player-match counts (checkpointed)
    python src/positions.py cv          Step 3: 5-fold match-grouped CV on 2024-25 + 2025-26 and the keep decision
    python src/positions.py test        Step 3: ONE-TIME scoring on 2026-27 rounds 1-10 (guard: data/positions/test_scored.json)
    python src/positions.py metrics     Step 2 + 3 outputs: player-season metric table with peer percentiles
    python src/positions.py reliability Step 4
    python src/positions.py templates   Step 5: config/position_templates.json
    python src/positions.py sanity      Step 6
    python src/positions.py settings    settings and output hashes

Data: 2024-25, 2025-26 and 2026-27 rounds 1-10 only (the saved data contain nothing later). Players by player_id.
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
OUT = ROOT / "data" / "positions"
CFG = ROOT / "config" / "position_models_preregistration.json"
MARKER = OUT / "test_scored.json"
DEV, TEST = ["2024-25", "2025-26"], "2026-27"
GROUP_OF = {"GK": "GK", "DC": "CB", "DL": "FB", "DR": "FB", "DML": "FB", "DMR": "FB", "DMC": "DM/CM", "MC": "DM/CM",
            "AMC": "AM", "AML": "W", "AMR": "W", "ML": "W", "MR": "W", "FW": "ST", "FWL": "ST", "FWR": "ST"}
GROUPS = ["GK", "CB", "FB", "DM/CM", "AM", "W", "ST"]
MIN_PEER = 900
L, W = 105.0, 68.0
BOX = (88.5, 13.84, 54.16)                    # attacking box: x >= 88.5, 13.84 <= y <= 54.16 (metres)
OWN_BOX = (16.5, 13.84, 54.16)


def log(m):
    print(time.strftime("%H:%M:%S"), m, flush=True)


def season_fix(s: pd.Series) -> pd.Series:
    return s.str.replace(r"^(\d{4})/\d{2}(\d{2})$", r"\1-\2", regex=True)


def save_json(name, obj):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(json.dumps(obj, indent=1, ensure_ascii=False, default=_d), encoding="utf-8")


def _d(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if np.isnan(o) else float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    raise TypeError(type(o))


def has_q(q: pd.Series, name: str) -> pd.Series:
    return q.str.contains(f'"type": "{name}"', regex=False)


# ------------------------------------------------------------------------------------------------ events
EV_COLS = ["match_id", "event_id", "team_event_id", "event_uid", "period", "minute", "second", "expanded_minute", "team_id",
           "player_id", "type", "outcome", "is_touch", "x_m", "y_m", "end_x_m", "end_y_m", "goal_mouth_y", "goal_mouth_z",
           "is_own_goal", "qualifiers", "season"]


def load_events() -> pd.DataFrame:
    import roles as rl
    ev = pd.read_parquet(ROOT / "data" / "clean" / "events_all.parquet", columns=EV_COLS)
    ev["season"] = season_fix(ev.season)
    allowed = set(rl.allowed_matches().match_id)
    assert set(ev.match_id) <= allowed, "events outside the allowed matches"
    ev["won"] = ev.outcome == "Successful"
    ev["rel"] = ev.qualifiers.str.extract(r'"OppositeRelatedEvent", "value": "(\d+)"')[0].astype(float)
    ev = ev.sort_values(["match_id", "period", "expanded_minute", "second", "event_id"]).reset_index(drop=True)
    return ev


def with_opponent(ev: pd.DataFrame, mask: pd.Series) -> pd.DataFrame:
    """Rows of `mask` joined to their OppositeRelatedEvent (the opposing team's event, by team_event_id)."""
    s = ev[mask].copy()
    ref = ev[["match_id", "team_event_id", "team_id", "type", "outcome", "player_id", "event_uid"]].rename(
        columns={"team_event_id": "rel", "team_id": "o_team", "type": "o_type", "outcome": "o_outcome", "player_id": "o_player",
                 "event_uid": "o_uid"})
    j = s.merge(ref, on=["match_id", "rel"], how="left")
    j = j[j.o_team.isna() | (j.o_team != j.team_id)]
    return j.drop_duplicates(["match_id", "event_id"]).reset_index(drop=True)


def game_state(ev: pd.DataFrame) -> pd.Series:
    """Goal difference for the event's team BEFORE the event (own goals credited to the opponent)."""
    m = pd.read_parquet(ROOT / "data" / "clean" / "matches_all.parquet", columns=["match_id", "home_team_id", "away_team_id"])
    e = ev[["match_id", "team_id", "type", "is_own_goal"]].merge(m, on="match_id", how="left")
    g = e.type.eq("Goal")
    own = e.is_own_goal.fillna(False).astype(bool)
    scorer_home = np.where(own, e.team_id != e.home_team_id, e.team_id == e.home_team_id)
    hg = (g & scorer_home).astype(int).groupby(e.match_id).cumsum() - (g & scorer_home).astype(int)
    ag = (g & ~scorer_home).astype(int).groupby(e.match_id).cumsum() - (g & ~scorer_home).astype(int)
    is_home = (e.team_id == e.home_team_id).values
    return pd.Series(np.where(is_home, hg - ag, ag - hg), index=ev.index), pd.Series(is_home, index=ev.index)


# ------------------------------------------------------------------------------------------------ Step 0
def stage_check():
    ev = load_events()
    q = ev.qualifiers
    c = {}
    T = ev.type
    c["events_total"] = int(len(ev))
    c["matches"] = int(ev.match_id.nunique())
    c["matches_by_season"] = ev.groupby("season").match_id.nunique().to_dict()
    aer = ev[T == "Aerial"]
    c["aerial_events"] = int(len(aer))
    c["aerial_duels_paired"] = int(with_opponent(ev, T == "Aerial").o_type.eq("Aerial").sum() // 2)
    c["aerial_qualifier_defensive_offensive"] = {"Defensive": int(has_q(aer.qualifiers, "Defensive").sum()),
                                                 "Offensive": int(has_q(aer.qualifiers, "Offensive").sum())}
    tk = with_opponent(ev, T.isin(["Tackle", "Challenge"]))
    c["tackles"] = {"total": int((T == "Tackle").sum()), "successful": int(((T == "Tackle") & ev.won).sum()),
                    "unsuccessful (still won the duel; possession not kept)": int(((T == "Tackle") & ~ev.won).sum())}
    c["challenges_dribbled_past"] = int((T == "Challenge").sum())
    c["take_ons"] = {"total": int((T == "TakeOn").sum()), "successful": int(((T == "TakeOn") & ev.won).sum())}
    c["ground_duel_pairs"] = pd.crosstab(tk.type, tk.o_type.fillna("unlinked")).to_dict()
    c["dispossessed"] = int((T == "Dispossessed").sum())
    c["interceptions"] = int((T == "Interception").sum())
    c["ball_recoveries"] = int((T == "BallRecovery").sum())
    sv = ev[T == "Save"]
    c["saves_total"] = int(len(sv))
    c["shots_blocked_by_outfielders (Save + OutfielderBlock)"] = int(has_q(sv.qualifiers, "OutfielderBlock").sum())
    c["keeper_saves (Save without OutfielderBlock)"] = int((~has_q(sv.qualifiers, "OutfielderBlock")).sum())
    c["blocked_passes"] = int((T == "BlockedPass").sum())
    cl = ev[T == "Clearance"]
    c["clearances"] = {"total": int(len(cl)), "headed": int(has_q(cl.qualifiers, "Head").sum())}
    er = ev[T == "Error"]
    c["errors"] = {"total": int(len(er)), "leading_to_attempt": int(has_q(er.qualifiers, "LeadingToAttempt").sum()),
                   "leading_to_goal": int(has_q(er.qualifiers, "LeadingToGoal").sum())}
    shots = ev[T.isin(["Goal", "SavedShot", "MissedShots", "ShotOnPost"])]
    on_t = shots[(shots.type == "Goal") & ~shots.is_own_goal.fillna(False).astype(bool) |
                 (shots.type == "SavedShot") & ~has_q(shots.qualifiers, "Blocked")]
    c["shots"] = shots.type.value_counts().to_dict()
    c["shots_on_target (goals excl. own goals + saved, not blocked)"] = int(len(on_t))
    c["goal_mouth_yz_coverage_on_target"] = {"y": float(on_t.goal_mouth_y.notna().mean()), "z": float(on_t.goal_mouth_z.notna().mean())}
    c["own_goals"] = int(((T == "Goal") & ev.is_own_goal.fillna(False).astype(bool)).sum())
    c["goalkeeper_events"] = {t: int((T == t).sum()) for t in ["Claim", "Punch", "KeeperPickup", "Smother", "KeeperSweeper",
                                                               "CrossNotClaimed", "PenaltyFaced"]}
    c["claims_successful"] = int(((T == "Claim") & ev.won).sum())
    c["crosses (Pass + Cross qualifier)"] = int(((T == "Pass") & has_q(q, "Cross")).sum())
    pm = pd.read_parquet(ROOT / "data" / "clean" / "player_tables" / "player_match.parquet", columns=["season", "position", "minutes"])
    c["listed_positions_player_matches"] = pm.position.value_counts().to_dict()
    c["listed_position_missing_or_sub"] = int((pm.position.isna() | (pm.position == "Sub")).sum())
    c["possible"] = {
        "duels (aerial, ground take-on duels, dribbled past)": True, "interceptions, recoveries by third, high regains": True,
        "shots blocked and xG blocked (Save+OutfielderBlock -> blocked shot -> xg-v1.2)": True, "clearances headed / not": True,
        "errors leading to a shot / goal": True, "PSxG (goal-mouth Y and Z on every shot on target)": True,
        "goalkeeper saves, claims, punches, pickups, smothers, sweeper actions": True, "listed position per player-match": True,
        "crosses faced into the box (for claim rate)": True}
    c["not_possible_or_limited"] = {
        "ground duels where the opponent was Dispossessed": "always a won tackle (deterministic); counted, not modelled",
        "pressures / pressing actions": "not in the event data",
        "PSxG for blocked shots": "not applicable (never reached the goal)"}
    save_json("data_check.json", c)
    log(json.dumps(c, indent=1, default=_d)[:4000])


# ------------------------------------------------------------------------------------------------ Step 1
def player_matches() -> pd.DataFrame:
    pm = pd.read_parquet(ROOT / "data" / "clean" / "player_tables" / "player_match.parquet",
                         columns=["season", "match_id", "player_id", "player_name", "team_id", "team", "position", "minutes",
                                  "minute_on", "minute_off", "started"])
    pm["season"] = season_fix(pm.season)
    pm = pm[pm.minutes > 0].copy()
    pm["group"] = pm.position.map(GROUP_OF)
    return pm


def stage_groups():
    pm = player_matches()
    k = ["season", "player_id", "team_id"]
    gm = pm.dropna(subset=["group"]).groupby(k + ["group"]).minutes.sum().reset_index()
    top = gm.sort_values("minutes").groupby(k).last().reset_index().rename(columns={"minutes": "group_minutes"})
    u = pm.groupby(k).agg(player_name=("player_name", "last"), team=("team", "last"), minutes=("minutes", "sum"),
                          matches=("match_id", "nunique")).reset_index().merge(top[k + ["group", "group_minutes"]], on=k, how="left")
    u["group_share"] = u.group_minutes / u.minutes
    smb = pd.read_parquet(ROOT / "data" / "roles" / "season_memberships.parquet", columns=k + ["role", "listed_position"])
    u = u.merge(smb.rename(columns={"role": "roles_v1_role"}), on=k, how="left")
    u["peer"] = u.minutes >= MIN_PEER
    u["label"] = np.where(u.season == TEST, "2026-27 rounds 1-10", "development")
    u.to_parquet(OUT / "units.parquet", index=False)
    sizes = u[u.peer].groupby(["season", "group"]).size().unstack(0).reindex(GROUPS)
    save_json("group_sizes.json", {"min_minutes": MIN_PEER, "sizes": sizes.fillna(0).astype(int).to_dict(),
                                   "units_all": int(len(u)), "units_without_group": int(u.group.isna().sum())})
    log("group sizes (>= 900 min):\n" + sizes.to_string())


# ------------------------------------------------------------------------------------------------ pre-registration
HGB = {"max_iter": 300, "learning_rate": 0.05, "max_leaf_nodes": 31, "min_samples_leaf": 50, "l2_regularization": 0.0,
       "early_stopping": False, "random_state": 20301}
SHRINK_K = 20
FOLD_SEED = 20241
ECE_TOL = 0.002


def registration() -> dict:
    return {
        "name": "position models v1: xDuel (aerial, ground take-on duels) and PSxG",
        "written": "2026-11-30", "status": "written BEFORE any of these models was fitted; the test is scored once",
        "data": {"development": DEV, "test": "2026-27 rounds 1-10 (100 matches); no later match is ever used",
                 "folds": f"5 match-grouped folds of the development matches (xg_model.make_folds, seed {FOLD_SEED})"},
        "keep_rule": "a model is kept only if its log loss is lower than the baseline's in ALL 5 development folds AND its pooled "
                     f"out-of-fold ECE (10 equal-width bins) is no more than the baseline's + {ECE_TOL}; then it is scored ONCE on "
                     "the test matches (fitted on all development data) with a one-time guard (data/positions/test_scored.json). "
                     "A model that is not kept is reported, its baseline is used for the outputs, and the test is still scored once "
                     "for the record.",
        "model_class": {"estimator": "sklearn HistGradientBoostingClassifier", "params": HGB,
                        "categorical": "one-hot (duel type, body part, shot type)"},
        "xDuel_aerial": {
            "unit": "every Aerial event (each participant of a paired aerial duel is one row)",
            "target": "the row's player won the aerial (outcome Successful)",
            "features": ["x, y of the duel in the player's attacking frame (metres)", "duel type: Defensive / Offensive / none qualifier",
                         "game state: goal difference before the event, clipped to [-2, 2]", "home (1/0)",
                         f"opponent player's prior aerial win rate: his aerials in EARLIER matches only, shrunk to his position "
                         f"group's development mean with k = {SHRINK_K} pseudo-duels; group mean if none"],
            "baseline": "win rate by duel type x 18 zones (6 x 3) on the training folds (Laplace +1/+2)"},
        "xDuel_ground": {
            "unit": "ground duels against a take-on, from the DEFENDER's side: Tackle linked (OppositeRelatedEvent) to an "
                    "unsuccessful TakeOn = defender won; Challenge (linked to a successful TakeOn) = defender lost (dribbled past)",
            "excluded": "Tackles linked to Dispossessed: the defender always wins (deterministic), so they are counted, not modelled",
            "target": "the defender won",
            "features": ["x, y in the defender's frame", "duel type: tackle-or-challenge vs take-on (all rows are take-on duels; "
                         "kept as a constant for the record)", "game state (clipped [-2, 2])", "home",
                         f"attacker's prior take-on success rate (earlier matches only), shrunk to his position group's development "
                         f"mean with k = {SHRINK_K}"],
            "baseline": "defender win rate by 18 zones on the training folds (Laplace)",
            "outputs": "per player-season: ground duels won above expected (sum of won - p) per 90; dribbled past above expected "
                       "(sum of lost - (1 - p)) per 90 = its negative"},
        "PSxG": {
            "unit": "shots on target: Goal (own goals excluded) and SavedShot without the Blocked qualifier; penalties included",
            "target": "goal",
            "features": ["the shot's xg-v1.2 value (penalties: the stored penalty rate)", "goal_mouth_y", "goal_mouth_z",
                         "body part (xg_shots.body_part)", "shot type (xg_shots.situation)"],
            "baseline": "xG alone recalibrated on shots on target: logistic regression on logit(xG), fitted on the training folds",
            "goalkeeper": "the conceding team's goalkeeper on the pitch at the shot (listed GK; minute_on <= shot minute < minute_off)",
            "outputs": "per goalkeeper-season: shots on target faced, PSxG faced, goals prevented = PSxG - goals conceded (own goals "
                       "excluded), per 90 and per shot on target faced, 90% intervals from 1,000 match-bootstrap resamples (seed 20302)"},
        "defensive_value_split": "no new model: for every defensive action the frozen pv-v1.1 rating value = rating_offensive "
                                 "(attack started: rise in his team's scoring chance) + rating_defensive (threat removed: fall in "
                                 "the opponent's scoring chance); the two parts are reported separately",
        "seeds": {"folds": FOLD_SEED, "hgb": HGB["random_state"], "goals_prevented_bootstrap": 20302}}


def stage_prereg():
    if CFG.exists():
        raise SystemExit(f"{CFG} exists; never overwritten")
    reg = registration()
    canon = json.dumps(reg, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    body = {"registration": reg, "settings_sha256": hashlib.sha256(canon).hexdigest()}
    CFG.write_text(json.dumps(body, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    log(f"written {CFG}; sha256 {body['settings_sha256']}")


def verify_prereg() -> str:
    body = json.loads(CFG.read_text(encoding="utf-8"))
    canon = json.dumps(body["registration"], sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    h = hashlib.sha256(canon).hexdigest()
    if h != body["settings_sha256"] or body["registration"] != registration():
        raise ValueError("position-model registration changed after it was written")
    return h


# ------------------------------------------------------------------------------------------------ main
STAGES = {"check": "stage_check", "groups": "stage_groups", "prereg": "stage_prereg"}

if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    fn = STAGES.get(cmd)
    globals()[fn]() if fn else print(__doc__)
