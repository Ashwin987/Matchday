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


# ------------------------------------------------------------------------------------------------ model tables
def match_dates() -> pd.Series:
    m = pd.read_parquet(ROOT / "data" / "clean" / "matches_all.parquet", columns=["match_id", "start_date"])
    return m.set_index("match_id").start_date.pipe(pd.to_datetime)


def prior_rate(rows: pd.DataFrame, who: str, hist: pd.DataFrame, group_of_player: pd.Series, group_mean: dict) -> np.ndarray:
    """Shrunk success rate of player `who` from `hist` (player_id, match_id, date, won) in matches BEFORE the row's match."""
    d = match_dates()
    h = hist.assign(date=hist.match_id.map(d)).groupby(["player_id", "date"]).won.agg(["sum", "size"]).reset_index()
    h = h.sort_values(["player_id", "date"])
    h["cw"] = h.groupby("player_id")["sum"].cumsum() - h["sum"]          # strictly earlier dates
    h["cn"] = h.groupby("player_id")["size"].cumsum() - h["size"]
    r = rows[[who, "match_id"]].rename(columns={who: "player_id"}).assign(date=rows.match_id.map(d).values)
    r = r.reset_index().merge(h[["player_id", "date", "cw", "cn"]], on=["player_id", "date"], how="left")
    # rows whose player has no event on that date: take the last earlier record
    miss = r.cn.isna()
    if miss.any():
        hh = h.assign(cw=h["cw"] + h["sum"], cn=h["cn"] + h["size"])[["player_id", "date", "cw", "cn"]].sort_values("date")
        rm = r[miss].drop(columns=["cw", "cn"]).sort_values("date")
        rm = pd.merge_asof(rm, hh, on="date", by="player_id", direction="backward", allow_exact_matches=False)
        r.loc[miss, ["cw", "cn"]] = rm.set_index("index").loc[r[miss]["index"], ["cw", "cn"]].values
    r = r.set_index("index").loc[rows.index]
    gm = r.player_id.map(group_of_player).map(group_mean).fillna(np.mean(list(group_mean.values()))).values
    cw, cn = r.cw.fillna(0).values, r.cn.fillna(0).values
    return (cw + SHRINK_K * gm) / (cn + SHRINK_K)


def stage_base():
    t0 = time.time()
    ev = load_events()
    gs, home = game_state(ev)
    ev["gs"], ev["home"] = gs.clip(-2, 2), home.astype(int)
    pm = player_matches()
    grp = pm.dropna(subset=["group"]).groupby("player_id").group.agg(lambda s: s.value_counts().index[0])
    dev_m = set(ev[ev.season.isin(DEV)].match_id)
    # aerial
    A = with_opponent(ev, ev.type == "Aerial")
    A = A[A.o_type == "Aerial"].copy()
    A["dtype"] = np.select([has_q(A.qualifiers, "Defensive"), has_q(A.qualifiers, "Offensive")], ["defensive", "offensive"], "none")
    hist = ev[ev.type == "Aerial"][["player_id", "match_id", "won"]]
    gmean = hist[hist.match_id.isin(dev_m)].assign(g=lambda d: d.player_id.map(grp)).groupby("g").won.mean().to_dict()
    A["opp_prior"] = prior_rate(A, "o_player", hist, grp, gmean)
    A["y"] = A.won.astype(int)
    keep = ["match_id", "event_id", "event_uid", "season", "team_id", "player_id", "o_player", "x_m", "y_m", "dtype", "gs", "home",
            "opp_prior", "y", "expanded_minute"]
    A[keep].to_parquet(OUT / "duels_aerial.parquet", index=False)
    # ground: take-on duels from the defender's side
    G = with_opponent(ev, ev.type.isin(["Tackle", "Challenge"]))
    G = G[((G.type == "Tackle") & (G.o_type == "TakeOn")) | ((G.type == "Challenge") & (G.o_type == "TakeOn"))].copy()
    G["y"] = (G.type == "Tackle").astype(int)
    G["dtype"] = "take-on duel"
    histT = ev[ev.type == "TakeOn"][["player_id", "match_id", "won"]]
    tmean = histT[histT.match_id.isin(dev_m)].assign(g=lambda d: d.player_id.map(grp)).groupby("g").won.mean().to_dict()
    G["opp_prior"] = prior_rate(G, "o_player", histT, grp, tmean)
    G[keep].to_parquet(OUT / "duels_ground.parquet", index=False)
    # shots on target
    sh = ev[ev.type.isin(["Goal", "SavedShot"])].copy()
    og = sh.is_own_goal.fillna(False).astype(bool)
    sh = sh[((sh.type == "Goal") & ~og) | ((sh.type == "SavedShot") & ~has_q(sh.qualifiers, "Blocked"))]
    xs = pd.read_parquet(ROOT / "data" / "model" / "xg_shots.parquet", columns=["event_uid", "body_part", "situation", "is_penalty"])
    xp = pd.read_parquet(ROOT / "data" / "model" / "xg_v1.2" / "xg_shot_predictions.parquet", columns=["event_uid", "xg"])
    S = sh.merge(xs, on="event_uid", how="inner").merge(xp, on="event_uid", how="inner")
    S["y"] = (S.type == "Goal").astype(int)
    S[["match_id", "event_id", "event_uid", "season", "team_id", "player_id", "period", "expanded_minute", "x_m", "y_m",
       "goal_mouth_y", "goal_mouth_z", "body_part", "situation", "is_penalty", "xg", "y"]].to_parquet(OUT / "shots_on_target.parquet", index=False)
    log(f"aerial rows {len(A)}, ground take-on duels {len(G)}, shots on target {len(S)} (of {len(sh)}) ({time.time() - t0:.0f}s)")


# ------------------------------------------------------------------------------------------------ models
def zone18(x, y):
    return (np.clip((np.asarray(x) / (L / 6)).astype(int), 0, 5) * 3 + np.clip((np.asarray(y) / (W / 3)).astype(int), 0, 2))


class RateBaseline:
    """Win rate by (type x 18 zones), Laplace-smoothed, from the training rows."""

    def __init__(self, typed=True):
        self.typed = typed

    def _key(self, d):
        z = zone18(d.x_m.values, d.y_m.values)
        return (d.dtype.astype(str).values + "|" + z.astype(str)) if self.typed else z.astype(str)

    def fit(self, d):
        k = pd.Series(self._key(d))
        g = pd.DataFrame({"k": k, "y": d.y.values}).groupby("k").y.agg(["sum", "size"])
        self.rate = ((g["sum"] + 1) / (g["size"] + 2)).to_dict()
        self.base = float(d.y.mean())
        return self

    def predict(self, d):
        return np.array([self.rate.get(k, self.base) for k in self._key(d)])


class LogitXG:
    """Baseline for PSxG: logistic regression on logit(xG), fitted on shots on target."""

    def fit(self, d):
        from sklearn.linear_model import LogisticRegression
        self.m = LogisticRegression(C=1e6, max_iter=1000).fit(self._x(d), d.y.values)
        return self

    @staticmethod
    def _x(d):
        p = np.clip(d.xg.values.astype(float), 1e-4, 1 - 1e-4)
        return np.log(p / (1 - p))[:, None]

    def predict(self, d):
        return self.m.predict_proba(self._x(d))[:, 1]


class HGBModel:
    def __init__(self, num, cat):
        self.num, self.cat = num, cat

    def _x(self, d, fit=False):
        X = d[self.num].astype(float)
        for c in self.cat:
            if fit:
                setattr(self, f"lv_{c}", sorted(d[c].astype(str).unique()))
            for lv in getattr(self, f"lv_{c}"):
                X[f"{c}={lv}"] = (d[c].astype(str) == lv).astype(float)
        return X.values

    def fit(self, d):
        from sklearn.ensemble import HistGradientBoostingClassifier
        self.m = HistGradientBoostingClassifier(**HGB).fit(self._x(d, True), d.y.values)
        return self

    def predict(self, d):
        return self.m.predict_proba(self._x(d))[:, 1]


MODELS = {
    "xDuel_aerial": {"file": "duels_aerial.parquet", "model": lambda: HGBModel(["x_m", "y_m", "gs", "home", "opp_prior"], ["dtype"]),
                     "baseline": lambda: RateBaseline(True)},
    "xDuel_ground": {"file": "duels_ground.parquet", "model": lambda: HGBModel(["x_m", "y_m", "gs", "home", "opp_prior"], ["dtype"]),
                     "baseline": lambda: RateBaseline(False)},
    "PSxG": {"file": "shots_on_target.parquet", "model": lambda: HGBModel(["xg", "goal_mouth_y", "goal_mouth_z"], ["body_part", "situation"]),
             "baseline": lambda: LogitXG()},
}


def logloss(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def stage_cv():
    import xg_model
    verify_prereg()
    res = {}
    for name, spec in MODELS.items():
        t0 = time.time()
        d = pd.read_parquet(OUT / spec["file"])
        d = d[d.season.isin(DEV)].reset_index(drop=True)
        folds = xg_model.make_folds(d.match_id, k=5, seed=FOLD_SEED)
        f = d.match_id.map(folds).values
        oof_m, oof_b, rows = np.full(len(d), np.nan), np.full(len(d), np.nan), []
        for k in range(5):
            tr, te = f != k, f == k
            pm_ = spec["model"]().fit(d[tr]).predict(d[te])
            pb_ = spec["baseline"]().fit(d[tr]).predict(d[te])
            oof_m[te], oof_b[te] = pm_, pb_
            rows.append({"fold": k, "n": int(te.sum()), "logloss_model": logloss(d.y.values[te], pm_),
                         "logloss_baseline": logloss(d.y.values[te], pb_)})
        y = d.y.values
        e_m, e_b = xg_model.ece(y, oof_m), xg_model.ece(y, oof_b)
        beats = all(r["logloss_model"] < r["logloss_baseline"] for r in rows)
        keep = bool(beats and e_m <= e_b + ECE_TOL)
        res[name] = {"n": int(len(d)), "base_rate": float(y.mean()), "folds": rows,
                     "pooled": {"logloss_model": logloss(y, oof_m), "logloss_baseline": logloss(y, oof_b), "ece_model": e_m,
                                "ece_baseline": e_b, "auc_model": _auc(y, oof_m), "auc_baseline": _auc(y, oof_b)},
                     "beats_baseline_all_folds": bool(beats), "ece_ok": bool(e_m <= e_b + ECE_TOL), "kept": keep}
        pd.DataFrame({"event_uid": d.event_uid, "oof_model": oof_m, "oof_baseline": oof_b}).to_parquet(OUT / f"oof_{name}.parquet", index=False)
        log(f"{name}: kept {keep}; folds model<baseline {[r['logloss_model'] < r['logloss_baseline'] for r in rows]}; "
            f"ECE {e_m:.4f} vs {e_b:.4f} ({time.time() - t0:.0f}s)")
    save_json("cv_results.json", {"registration_sha256": verify_prereg(), "results": res})


def _auc(y, p):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, p))


def stage_test():
    import xg_model
    h = verify_prereg()
    if MARKER.exists():
        raise SystemExit(f"the test was already scored ({MARKER}); it is never scored again")
    cv = json.loads((OUT / "cv_results.json").read_text(encoding="utf-8"))["results"]
    MARKER.write_text(json.dumps({"when": time.strftime("%Y-%m-%d %H:%M:%S"), "registration_sha256": h}, indent=1), encoding="utf-8")
    res = {}
    for name, spec in MODELS.items():
        d = pd.read_parquet(OUT / spec["file"])
        dev, te = d[d.season.isin(DEV)], d[d.season == TEST]
        m, b = spec["model"]().fit(dev), spec["baseline"]().fit(dev)
        pm_, pb_ = m.predict(te), b.predict(te)
        y = te.y.values
        res[name] = {"n": int(len(te)), "kept_on_development": cv[name]["kept"],
                     "logloss_model": logloss(y, pm_), "logloss_baseline": logloss(y, pb_),
                     "ece_model": xg_model.ece(y, pm_), "ece_baseline": xg_model.ece(y, pb_),
                     "auc_model": _auc(y, pm_), "auc_baseline": _auc(y, pb_), "observed": float(y.sum()),
                     "predicted_model": float(pm_.sum()), "predicted_baseline": float(pb_.sum())}
        oof = pd.read_parquet(OUT / f"oof_{name}.parquet")
        pred = pd.concat([oof.rename(columns={"oof_model": "p_model", "oof_baseline": "p_baseline"}),
                          pd.DataFrame({"event_uid": te.event_uid.values, "p_model": pm_, "p_baseline": pb_})])
        pred["p_used"] = pred.p_model if cv[name]["kept"] else pred.p_baseline
        pred.to_parquet(OUT / f"pred_{name}.parquet", index=False)
        log(f"TEST {name}: logloss {res[name]['logloss_model']:.4f} vs baseline {res[name]['logloss_baseline']:.4f}; "
            f"ECE {res[name]['ece_model']:.4f} vs {res[name]['ece_baseline']:.4f}")
    save_json("test_results.json", {"registration_sha256": h, "scored_once_at": json.loads(MARKER.read_text())["when"], "results": res})


# ------------------------------------------------------------------------------------------------ Step 2: counts
GOAL = (L, W / 2)
DEF_TYPES = ["tackle", "interception", "ball_recovery", "clearance", "block"]
FAM = {"pass": "passing", "cross": "passing", "carry": "carrying", "take_on": "dribbling", "shot": "shooting",
       "tackle": "defending", "interception": "defending", "clearance": "defending", "block": "defending", "ball_recovery": "defending"}


def in_box(x, y, box=BOX):
    return (x >= box[0]) & (y >= box[1]) & (y <= box[2]) if box[0] > 50 else (x <= box[0]) & (y >= box[1]) & (y <= box[2])


def progressive(x, y, ex, ey):
    d0 = np.hypot(GOAL[0] - x, GOAL[1] - y)
    d1 = np.hypot(GOAL[0] - ex, GOAL[1] - ey)
    return ((d1 <= 0.75 * d0) | (in_box(ex, ey) & ~in_box(x, y))) & (ex > x - 1e-9)


def gk_on_pitch(pm: pd.DataFrame):
    """(match_id, team_id) -> list of (player_id, minute_on, minute_off) for listed goalkeepers."""
    g = pm[pm.position == "GK"]
    return {k: list(zip(v.player_id, v.minute_on.fillna(0), v.minute_off.fillna(200))) for k, v in g.groupby(["match_id", "team_id"])}


def assign_gk(df, gks, team_col="team_id", minute_col="minute"):
    out = []
    for mid, tid, mi in zip(df.match_id.values, df[team_col].values, df[minute_col].values):
        c = gks.get((mid, tid), [])
        pid = next((p for p, a, b in c if a <= mi < b), c[0][0] if c else np.nan)
        out.append(pid)
    return np.array(out, dtype=float)


def stage_counts():
    """Per player-match counts (numerators and denominators) for every metric; checkpointed to player_match_counts.parquet."""
    t0 = time.time()
    ev = load_events()
    q = ev.qualifiers
    pm = player_matches()
    m = pd.read_parquet(ROOT / "data" / "clean" / "matches_all.parquet", columns=["match_id", "home_team_id", "away_team_id"])
    opp = pd.concat([m.rename(columns={"home_team_id": "team_id", "away_team_id": "opp_id"}),
                     m.rename(columns={"away_team_id": "team_id", "home_team_id": "opp_id"})])[["match_id", "team_id", "opp_id"]]
    K = ["match_id", "player_id"]
    C = pm[["season", "match_id", "player_id", "team_id", "minutes", "minute_on", "minute_off", "position", "group"]].copy()
    cnt = {}

    def add(name, s):
        cnt[name] = s

    T, X, Y = ev.type, ev.x_m, ev.y_m
    by = lambda mask, val=None: (ev[mask].groupby(K).size() if val is None else ev[mask].groupby(K)[val].sum())  # noqa: E731
    # defending
    add("tackles", by(T == "Tackle"))
    add("tackles_won", by((T == "Tackle") & ev.won))
    add("challenges_lost", by(T == "Challenge"))
    add("interceptions", by(T == "Interception"))
    rec = T == "BallRecovery"
    add("recoveries", by(rec))
    add("recoveries_own", by(rec & (X < 35)))
    add("recoveries_mid", by(rec & (X >= 35) & (X < 70)))
    add("recoveries_final", by(rec & (X >= 70)))
    add("high_regains", by(((T == "BallRecovery") | (T == "Interception") | ((T == "Tackle") & ev.won)) & (X >= 70)))
    blk = with_opponent(ev, (T == "Save") & has_q(q, "OutfielderBlock"))
    xg = pd.read_parquet(ROOT / "data" / "model" / "xg_v1.2" / "xg_shot_predictions.parquet", columns=["event_uid", "xg"])
    blk = blk.merge(xg.rename(columns={"event_uid": "o_uid", "xg": "o_xg"}), on="o_uid", how="left")
    add("shots_blocked", blk.groupby(K).size())
    add("xg_blocked", blk.groupby(K).o_xg.sum())
    cl = T == "Clearance"
    add("clearances", by(cl))
    add("clearances_headed", by(cl & has_q(q, "Head")))
    aer = T == "Aerial"
    add("aerials", by(aer))
    add("aerials_won", by(aer & ev.won))
    ob = in_box(X, Y, OWN_BOX)
    add("aerials_own_box", by(aer & ob))
    add("aerials_own_box_won", by(aer & ob & ev.won))
    ab = in_box(X, Y)
    add("aerials_opp_box", by(aer & ab))
    add("aerials_opp_box_won", by(aer & ab & ev.won))
    add("fouls", by((T == "Foul") & ~ev.won))
    add("errors_shot", by((T == "Error") & has_q(q, "LeadingToAttempt")))
    add("errors_goal", by((T == "Error") & has_q(q, "LeadingToGoal")))
    # creation / attack from events
    add("box_touches", by(ev.is_touch.fillna(False).astype(bool) & ab))
    add("take_ons", by(T == "TakeOn"))
    add("take_ons_won", by((T == "TakeOn") & ev.won))
    passes = T == "Pass"
    add("crosses", by(passes & has_q(q, "Cross")))
    add("key_passes", by(passes & has_q(q, "KeyPass")))
    # goalkeeper events
    add("gk_claims", by((T == "Claim") & ev.won))
    add("gk_punches", by(T == "Punch"))
    add("gk_sweeper", by(T == "KeeperSweeper"))
    add("gk_sweeper_outside_box", by((T == "KeeperSweeper") & ~in_box(X, Y, OWN_BOX)))
    add("gk_saves", by((T == "Save") & ~has_q(q, "OutfielderBlock")))
    # model outputs (the kept-or-baseline prediction, plus the exploratory model prediction)
    for name, f in (("aerial", "duels_aerial"), ("ground", "duels_ground")):
        d = pd.read_parquet(OUT / f"{f}.parquet").merge(pd.read_parquet(OUT / f"pred_xDuel_{name}.parquet"), on="event_uid")
        add(f"{name}_duels", d.groupby(K).size())
        add(f"{name}_won_minus_exp", d.assign(r=d.y - d.p_used).groupby(K).r.sum())
        add(f"{name}_won_minus_exp_model", d.assign(r=d.y - d.p_model).groupby(K).r.sum())
    # possession value (frozen pv-v1.1): families and the defensive split
    av = pd.read_parquet(ROOT / "data" / "model" / "pv_v1_1" / "action_values.parquet",
                         columns=["match_id", "action_seq", "period", "team_id", "player_id", "type", "result", "x", "y", "end_x", "end_y",
                                  "xg", "rating_value", "rating_offensive", "rating_defensive", "event_uid"])
    av = av.sort_values(["match_id", "action_seq"]).reset_index(drop=True)
    av["fam"] = av.type.map(FAM)
    for f in ("passing", "carrying", "dribbling", "shooting", "defending"):
        add(f"pv_{f}", av[av.fam == f].groupby(K).rating_value.sum())
    dfa = av[av.type.isin(DEF_TYPES)]
    add("threat_removed", dfa.groupby(K).rating_defensive.sum())
    add("attack_started", dfa.groupby(K).rating_offensive.sum())
    # progression
    ok = av.result == "success"
    pp = (av.type == "pass") & ok
    cr = (av.type == "carry")
    prog = progressive(av.x.values, av.y.values, av.end_x.values, av.end_y.values)
    add("prog_passes", av[pp & prog].groupby(K).size())
    add("prog_carries", av[cr & prog].groupby(K).size())
    add("passes_final_third", av[pp & (av.end_x >= 70) & (av.x < 70)].groupby(K).size())
    add("passes_into_box", av[pp & in_box(av.end_x, av.end_y) & ~in_box(av.x, av.y)].groupby(K).size())
    # shot-creating actions: the two actions before a non-penalty shot by the same team (stops at a team change)
    xs = pd.read_parquet(ROOT / "data" / "model" / "xg_shots.parquet", columns=["event_uid", "is_penalty", "assist_player_id", "goal",
                                                                              "match_id", "player_id"])
    pen = set(xs[xs.is_penalty].event_uid)
    shot_idx = np.where((av.type == "shot").values & ~av.event_uid.isin(pen).values)[0]
    sca = []
    for i in shot_idx:
        for back in (1, 2):
            j = i - back
            if j < 0 or av.match_id.values[j] != av.match_id.values[i] or av.team_id.values[j] != av.team_id.values[i] \
                    or av.period.values[j] != av.period.values[i]:
                break
            sca.append((av.match_id.values[j], av.player_id.values[j]))
    sca = pd.DataFrame(sca, columns=K).dropna()
    add("sca", sca.groupby(K).size())
    # shots, xG, xA (xg-v1.2, non-penalty)
    s = xs.merge(xg, on="event_uid")
    np_ = s[~s.is_penalty]
    add("np_shots", np_.groupby(K).size())
    add("npxg", np_.groupby(K).xg.sum())
    add("np_goals", np_.groupby(K).goal.sum())
    add("xa", np_.dropna(subset=["assist_player_id"]).astype({"assist_player_id": "int64"}).groupby(["match_id", "assist_player_id"]).xg.sum()
        .rename_axis(K))
    # passing: PCOE (xPass v1 per pass), long passes, launches
    xp = pd.read_parquet(ROOT / "data" / "model" / "xpass_v1" / "xpass_predictions.parquet", columns=["event_uid", "xpass"])
    P = ev[passes][["match_id", "player_id", "event_uid", "won", "qualifiers"]].merge(xp, on="event_uid", how="inner")
    P["long"] = has_q(P.qualifiers, "Longball")
    add("xp_passes", P.groupby(K).size())
    add("pcoe_sum", P.assign(r=P.won.astype(float) - P.xpass).groupby(K).r.sum())
    add("xp_long", P[P.long].groupby(K).size())
    add("pcoe_long_sum", P[P.long].assign(r=lambda d: d.won.astype(float) - d.xpass).groupby(K).r.sum())
    add("passes_all", by(passes))
    add("passes_long", by(passes & has_q(q, "Longball")))
    tu = pd.read_parquet(ROOT / "data" / "system_fit" / "risk" / "turnovers.parquet", columns=["match_id", "player_id"])
    add("turnovers", tu.groupby(K).size())
    # goalkeeper: shots on target faced, PSxG faced, goals conceded; crosses faced into the box
    gks = gk_on_pitch(pm)
    S = pd.read_parquet(OUT / "shots_on_target.parquet").merge(pd.read_parquet(OUT / "pred_PSxG.parquet"), on="event_uid")
    S = S.merge(ev[["event_uid", "minute"]], on="event_uid", how="left").merge(opp, on=["match_id", "team_id"], how="left")
    S["gk"] = assign_gk(S, gks, "opp_id")
    S = S.dropna(subset=["gk"]).astype({"gk": "int64"})
    G = S.groupby(["match_id", "gk"])
    for nm, s_ in (("gk_sot_faced", G.size()), ("gk_goals_conceded", G.y.sum()), ("gk_psxg", G.p_used.sum()),
                   ("gk_psxg_model", G.p_model.sum()), ("gk_xg_faced_sot", G.xg.sum())):
        add(nm, s_.rename_axis(K))
    xcr = ev[passes & has_q(q, "Cross") & in_box(ev.end_x_m, ev.end_y_m)][["match_id", "team_id", "minute"]].merge(opp, on=["match_id", "team_id"])
    xcr["gk"] = assign_gk(xcr, gks, "opp_id")
    add("gk_crosses_faced", xcr.dropna(subset=["gk"]).astype({"gk": "int64"}).groupby(["match_id", "gk"]).size().rename_axis(K))
    # opponent touches while the player was on the pitch (possession adjustment)
    tch = ev[ev.is_touch.fillna(False).astype(bool)][["match_id", "team_id", "minute"]]
    tsort = {k: np.sort(v.minute.values) for k, v in tch.groupby(["match_id", "team_id"])}
    C = C.merge(opp, on=["match_id", "team_id"], how="left")
    C["opp_touches"] = [np.searchsorted(tsort.get((mid, o), np.array([])), b, "left") - np.searchsorted(tsort.get((mid, o), np.array([])), a, "left")
                        for mid, o, a, b in zip(C.match_id, C.opp_id, C.minute_on.fillna(0), C.minute_off.fillna(200))]
    for k_, s_ in cnt.items():
        s_ = s_.rename(k_)
        s_.index = s_.index.set_names(K)
        C = C.merge(s_.reset_index(), on=K, how="left")
    num = list(cnt)
    C[num] = C[num].fillna(0.0)
    dts = match_dates()
    C["date"] = C.match_id.map(dts)
    C.to_parquet(OUT / "player_match_counts.parquet", index=False)
    log(f"player-match counts: {len(C)} rows x {len(num)} counts ({time.time() - t0:.0f}s)")


# ------------------------------------------------------------------------------------------------ catalogue
# key, label, category, numerator, denominator ("90" = per 90 minutes, "opp" = per 1,000 opponent touches, else a count
# column -> ratio), scale, direction (good / bad / neutral), relevant groups
ALL_OUT = ["CB", "FB", "DM/CM", "AM", "W", "ST"]
CAT = [
    ("tackles_won_p90", "Tackles won per 90", "defending", "tackles_won", "90", 1, "good", ["CB", "FB", "DM/CM"]),
    ("tackle_success", "Tackle success % (tackles / (tackles + dribbled past))", "defending", "tackles", "tackles+challenges_lost", 100, "good", ["CB", "FB", "DM/CM"]),
    ("interceptions_p90", "Interceptions per 90", "defending", "interceptions", "90", 1, "good", ["CB", "FB", "DM/CM"]),
    ("interceptions_padj", "Interceptions per 1,000 opponent touches", "defending", "interceptions", "opp", 1000, "good", ["CB", "FB", "DM/CM"]),
    ("tackles_won_padj", "Tackles won per 1,000 opponent touches", "defending", "tackles_won", "opp", 1000, "good", ["CB", "FB", "DM/CM"]),
    ("recoveries_p90", "Ball recoveries per 90", "defending", "recoveries", "90", 1, "good", ["CB", "FB", "DM/CM"]),
    ("recoveries_padj", "Ball recoveries per 1,000 opponent touches", "defending", "recoveries", "opp", 1000, "good", ["DM/CM"]),
    ("recoveries_own_p90", "Recoveries in own third per 90", "defending", "recoveries_own", "90", 1, "neutral", ["CB", "FB"]),
    ("recoveries_mid_p90", "Recoveries in middle third per 90", "defending", "recoveries_mid", "90", 1, "good", ["DM/CM"]),
    ("recoveries_final_p90", "Recoveries in final third per 90", "defending", "recoveries_final", "90", 1, "good", ["AM", "W", "ST"]),
    ("high_regains_p90", "High regains (final-third wins) per 90", "defending", "high_regains", "90", 1, "good", ["AM", "W", "ST", "DM/CM"]),
    ("shots_blocked_p90", "Shots blocked per 90", "defending", "shots_blocked", "90", 1, "good", ["CB", "FB"]),
    ("xg_blocked_p90", "xG blocked per 90", "defending", "xg_blocked", "90", 1, "good", ["CB"]),
    ("clearances_p90", "Clearances per 90", "defending", "clearances", "90", 1, "neutral", ["CB", "FB"]),
    ("clearances_padj", "Clearances per 1,000 opponent touches", "defending", "clearances", "opp", 1000, "neutral", ["CB"]),
    ("headed_clearance_share", "Headed clearances %", "defending", "clearances_headed", "clearances", 100, "neutral", ["CB"]),
    ("aerials_won_p90", "Aerials won per 90", "defending", "aerials_won", "90", 1, "good", ["CB", "FB", "DM/CM", "ST"]),
    ("aerial_win_pct", "Aerial win %", "defending", "aerials_won", "aerials", 100, "good", ["CB", "FB", "DM/CM", "ST"]),
    ("aerial_win_pct_own_box", "Aerial win % in own box", "defending", "aerials_own_box_won", "aerials_own_box", 100, "good", ["CB"]),
    ("aerials_opp_box_won_p90", "Aerials won in the opponent box per 90", "attack", "aerials_opp_box_won", "90", 1, "good", ["ST", "CB"]),
    ("aerial_above_exp_p90", "Aerials won above expected per 90 (xDuel)", "defending", "aerial_won_minus_exp", "90", 1, "good", ["CB", "FB", "DM/CM", "ST"]),
    ("aerial_above_exp_per_duel", "Aerials won above expected per duel (xDuel)", "defending", "aerial_won_minus_exp", "aerial_duels", 100, "good", ["CB", "ST"]),
    ("ground_above_exp_p90", "Ground duels won above expected per 90 (xDuel)", "defending", "ground_won_minus_exp", "90", 1, "good", ["CB", "FB", "DM/CM"]),
    ("dribbled_past_p90", "Times dribbled past per 90", "defending", "challenges_lost", "90", 1, "bad", ["CB", "FB", "DM/CM"]),
    ("dribbled_past_above_exp_p90", "Dribbled past above expected per 90 (xDuel)", "defending", "-ground_won_minus_exp", "90", 1, "bad", ["FB", "CB"]),
    ("fouls_p90", "Fouls committed per 90", "defending", "fouls", "90", 1, "bad", ALL_OUT),
    ("errors_shot_p90", "Errors leading to a shot per 90", "defending", "errors_shot", "90", 1, "bad", ["CB", "FB", "DM/CM", "GK"]),
    ("errors_goal_p90", "Errors leading to a goal per 90", "defending", "errors_goal", "90", 1, "bad", ["CB", "FB", "DM/CM", "GK"]),
    ("threat_removed_p90", "Threat removed per 90 (pv-v1.1 defensive part of defensive actions)", "defending", "threat_removed", "90", 1, "good", ["CB", "FB", "DM/CM"]),
    ("attack_started_p90", "Attack started per 90 (pv-v1.1 offensive part of defensive actions)", "defending", "attack_started", "90", 1, "good", ["CB", "FB", "DM/CM"]),
    ("pv_defending_p90", "pv-v1.1 defending value per 90", "defending", "pv_defending", "90", 1, "good", ["CB", "FB", "DM/CM"]),
    ("prog_passes_p90", "Progressive passes per 90", "progression", "prog_passes", "90", 1, "good", ["CB", "FB", "DM/CM", "AM"]),
    ("prog_carries_p90", "Progressive carries per 90", "progression", "prog_carries", "90", 1, "good", ["CB", "FB", "DM/CM", "AM", "W"]),
    ("passes_final_third_p90", "Passes into the final third per 90", "progression", "passes_final_third", "90", 1, "good", ["CB", "FB", "DM/CM", "AM"]),
    ("passes_into_box_p90", "Passes into the box per 90", "creation", "passes_into_box", "90", 1, "good", ["FB", "DM/CM", "AM", "W"]),
    ("pcoe_per100", "PCOE per 100 passes (xPass v1)", "progression", "pcoe_sum", "xp_passes", 100, "good", ["CB", "FB", "DM/CM", "AM", "W"]),
    ("pcoe_long_per100", "PCOE per 100 long passes", "progression", "pcoe_long_sum", "xp_long", 100, "good", ["CB", "DM/CM"]),
    ("turnovers_p90", "Turnovers per 90", "progression", "turnovers", "90", 1, "bad", ALL_OUT),
    ("pv_passing_p90", "pv-v1.1 passing value per 90", "progression", "pv_passing", "90", 1, "good", ["CB", "FB", "DM/CM", "AM", "W"]),
    ("pv_carrying_p90", "pv-v1.1 carrying value per 90", "progression", "pv_carrying", "90", 1, "good", ["FB", "DM/CM", "AM", "W"]),
    ("xa_p90", "xA per 90 (xg-v1.2, non-penalty)", "creation", "xa", "90", 1, "good", ["FB", "AM", "W", "ST", "DM/CM"]),
    ("key_passes_p90", "Key passes per 90", "creation", "key_passes", "90", 1, "good", ["FB", "AM", "W", "ST"]),
    ("sca_p90", "Shot-creating actions per 90", "creation", "sca", "90", 1, "good", ["FB", "DM/CM", "AM", "W", "ST"]),
    ("crosses_p90", "Crosses per 90", "creation", "crosses", "90", 1, "neutral", ["FB", "W"]),
    ("npxg_p90", "npxG per 90", "attack", "npxg", "90", 1, "good", ["AM", "W", "ST"]),
    ("np_shots_p90", "Non-penalty shots per 90", "attack", "np_shots", "90", 1, "good", ["AM", "W", "ST"]),
    ("xg_per_shot", "npxG per shot", "attack", "npxg", "np_shots", 1, "good", ["AM", "W", "ST"]),
    ("goals_minus_xg_p90", "Non-penalty goals - npxG per 90", "attack", "np_goals-npxg", "90", 1, "good", ["AM", "W", "ST"]),
    ("box_touches_p90", "Touches in the opponent box per 90", "attack", "box_touches", "90", 1, "good", ["AM", "W", "ST", "FB"]),
    ("take_ons_p90", "Take-ons attempted per 90", "attack", "take_ons", "90", 1, "neutral", ["FB", "AM", "W", "ST"]),
    ("take_on_success", "Take-on success %", "attack", "take_ons_won", "take_ons", 100, "good", ["FB", "AM", "W", "ST"]),
    ("pv_shooting_p90", "pv-v1.1 shooting value per 90", "attack", "pv_shooting", "90", 1, "good", ["AM", "W", "ST"]),
    ("pv_dribbling_p90", "pv-v1.1 dribbling value per 90", "attack", "pv_dribbling", "90", 1, "good", ["AM", "W", "ST", "FB"]),
    ("gk_sot_faced_p90", "Shots on target faced per 90", "goalkeeping", "gk_sot_faced", "90", 1, "neutral", ["GK"]),
    ("gk_psxg_p90", "PSxG faced per 90 (recalibrated xG baseline; model not kept)", "goalkeeping", "gk_psxg", "90", 1, "neutral", ["GK"]),
    ("gk_goals_prevented_p90", "Goals prevented per 90 (PSxG - goals conceded)", "goalkeeping", "gk_psxg-gk_goals_conceded", "90", 1, "good", ["GK"]),
    ("gk_goals_prevented_per_sot", "Goals prevented per 100 shots on target faced", "goalkeeping", "gk_psxg-gk_goals_conceded", "gk_sot_faced", 100, "good", ["GK"]),
    ("gk_goals_prevented_model_p90", "Goals prevented per 90, PSxG model (EXPLORATORY: model not kept)", "goalkeeping", "gk_psxg_model-gk_goals_conceded", "90", 1, "good", ["GK"]),
    ("gk_save_pct_vs_exp", "Save % minus expected save %", "goalkeeping", "gk_psxg-gk_goals_conceded", "gk_sot_faced", 100, "good", ["GK"]),
    ("gk_cross_claim_rate", "Crosses claimed or punched per cross faced into the box (%)", "goalkeeping", "gk_claims+gk_punches", "gk_crosses_faced", 100, "good", ["GK"]),
    ("gk_sweeper_outside_p90", "Sweeper actions outside the box per 90", "goalkeeping", "gk_sweeper_outside_box", "90", 1, "neutral", ["GK"]),
    ("gk_long_pcoe_per100", "Long-pass PCOE per 100 long passes", "goalkeeping", "pcoe_long_sum", "xp_long", 100, "good", ["GK"]),
    ("gk_launch_share", "Launch share: long passes / all passes (%)", "goalkeeping", "passes_long", "passes_all", 100, "neutral", ["GK"]),
    ("gk_prog_passes_p90", "Progressive passes per 90", "goalkeeping", "prog_passes", "90", 1, "good", ["GK"]),
]
CATALOGUE = {c[0]: dict(zip(("key", "label", "category", "num", "den", "scale", "direction", "groups"), c)) for c in CAT}
MIN_DEN = {"tackle_success": 10, "headed_clearance_share": 10, "aerial_win_pct": 20, "aerial_win_pct_own_box": 10,
           "aerial_above_exp_per_duel": 20, "pcoe_per100": 100, "pcoe_long_per100": 30, "xg_per_shot": 10, "take_on_success": 10,
           "gk_goals_prevented_per_sot": 20, "gk_save_pct_vs_exp": 20, "gk_cross_claim_rate": 20, "gk_long_pcoe_per100": 30,
           "gk_launch_share": 100}


def _expr(df: pd.DataFrame, expr: str) -> pd.Series:
    """'a', '-a', 'a+b' or 'a-b' over summed count columns."""
    if expr.startswith("-"):
        return -df[expr[1:]]
    for op in ("+", "-"):
        if op in expr:
            a, b = expr.split(op)
            return df[a] + df[b] if op == "+" else df[a] - df[b]
    return df[expr]


def compute(S: pd.DataFrame) -> pd.DataFrame:
    """Metric values from summed counts (one row per unit / half)."""
    out = pd.DataFrame(index=S.index)
    for k, c in CATALOGUE.items():
        num = _expr(S, c["num"])
        if c["den"] == "90":
            v = num / S.minutes.where(S.minutes > 0) * 90
        elif c["den"] == "opp":
            v = num / S.opp_touches.where(S.opp_touches > 0) * c["scale"]
        else:
            den = _expr(S, c["den"])
            v = num / den.where(den >= MIN_DEN.get(k, 1)) * c["scale"]
        out[k] = v
    return out


def stage_metrics():
    C = pd.read_parquet(OUT / "player_match_counts.parquet")
    U = pd.read_parquet(OUT / "units.parquet")
    k = ["season", "player_id", "team_id"]
    num = [c for c in C.columns if c not in k + ["match_id", "minute_on", "minute_off", "position", "group", "opp_id", "date"]]
    S = C.groupby(k)[num].sum()
    M = compute(S).reset_index()
    T = U.merge(M, on=k, how="left")
    # percentiles against same-group peers (>= 900 minutes) in the same season
    for key in CATALOGUE:
        T[f"{key}_pct"] = np.nan
        for (s, g), idx in T[T.peer].groupby(["season", "group"]).groups.items():
            v = T.loc[idx, key]
            T.loc[idx, f"{key}_pct"] = v.rank(pct=True) * 100
    T.to_parquet(OUT / "player_season_metrics.parquet", index=False)
    S.reset_index().to_parquet(OUT / "player_season_counts.parquet", index=False)
    save_json("catalogue.json", {"metrics": CATALOGUE, "min_denominators": MIN_DEN,
                                 "definitions": {"progressive": "a successful pass or a carry that ends >= 25% closer to the centre "
                                                                "of the opponent goal than it started, or enters the box from outside",
                                                 "possession adjusted": "per 1,000 opponent touches while the player was on the pitch",
                                                 "shot-creating actions": "the two actions before a non-penalty shot by the same "
                                                                          "team (stops at a change of team or period)",
                                                 "xDuel and PSxG": "the pre-registered keep rule was not met by any model, so the "
                                                                   "baselines are used; model-based values are labelled EXPLORATORY"},
                                 "label": {"development": DEV, "test": "2026-27 rounds 1-10 (labelled)"}})
    log(f"metrics: {len(T)} units x {len(CATALOGUE)} metrics")


# ------------------------------------------------------------------------------------------------ Step 4: reliability
REL_MIN = 1800


def rel_label(r):
    return None if r is None or np.isnan(r) else ("reliable" if r >= 0.7 else "moderate" if r >= 0.4 else "low")


def stage_reliability():
    """Split-half (odd vs even matches within each player-season-team, by date), Spearman-Brown corrected; development
    seasons; units with >= 1,800 minutes; per metric and position group (Pearson r between halves)."""
    C = pd.read_parquet(OUT / "player_match_counts.parquet")
    U = pd.read_parquet(OUT / "units.parquet")
    k = ["season", "player_id", "team_id"]
    C = C[C.season.isin(DEV)].sort_values(k + ["date", "match_id"])
    C["half"] = C.groupby(k).cumcount() % 2
    num = [c for c in C.columns if c not in k + ["match_id", "minute_on", "minute_off", "position", "group", "opp_id", "date", "half"]]
    H = C.groupby(k + ["half"])[num].sum()
    V = compute(H).reset_index()
    u = U[U.season.isin(DEV) & (U.minutes >= REL_MIN)][k + ["group"]]
    rows = []
    for g in GROUPS:
        ug = u[u.group == g]
        for key, c in CATALOGUE.items():
            a = V[V.half == 0].merge(ug, on=k)[k + [key]].rename(columns={key: "a"})
            b = V[V.half == 1].merge(ug, on=k)[k + [key]].rename(columns={key: "b"})
            ab = a.merge(b, on=k).dropna()
            if len(ab) < 10 or ab.a.std() == 0 or ab.b.std() == 0:
                rows.append({"metric": key, "group": g, "n": int(len(ab)), "r_half": None, "reliability": None, "label": None})
                continue
            r = float(np.corrcoef(ab.a, ab.b)[0, 1])
            sb = 2 * r / (1 + r) if r > -1 else np.nan
            rows.append({"metric": key, "group": g, "n": int(len(ab)), "r_half": r, "reliability": float(sb), "label": rel_label(sb)})
    R = pd.DataFrame(rows)
    R.to_csv(OUT / "reliability.csv", index=False, encoding="utf-8")
    log("reliability (Spearman-Brown):\n" + R.pivot(index="metric", columns="group", values="reliability").reindex(columns=GROUPS).round(2).to_string())


# ------------------------------------------------------------------------------------------------ Step 5: templates
HEADLINE = {"CB": ["aerial_above_exp_p90", "threat_removed_p90", "prog_passes_p90"],
            "FB": ["ground_above_exp_p90", "prog_carries_p90", "xa_p90"],
            "DM/CM": ["recoveries_p90", "prog_passes_p90", "pcoe_per100"],
            "AM": ["xa_p90", "npxg_p90", "sca_p90"], "W": ["xa_p90", "npxg_p90", "sca_p90"],
            "ST": ["npxg_p90", "xg_per_shot", "aerials_opp_box_won_p90"],
            "GK": ["gk_goals_prevented_p90", "gk_cross_claim_rate", "gk_long_pcoe_per100"]}
PANEL_MIN, PANEL_MAX, REL_FLOOR = 8, 12, 0.4


def stage_templates():
    R = pd.read_csv(OUT / "reliability.csv")
    rel = {(r.metric, r.group): r.reliability for r in R.itertuples()}
    out = {"rule": f"a metric enters a group's default panel only if it is relevant to the group (catalogue) AND its split-half "
                   f"reliability (Spearman-Brown, development seasons, players >= {REL_MIN} minutes) is >= {REL_FLOOR}; at most "
                   f"{PANEL_MAX} per panel: the group's headline metrics first, then one per category, then metrics where higher is good, "
                   "then neutral and bad ones, each by reliability; everything else relevant goes "
                   "to 'more' with its reliability label (low = < 0.4)",
           "reliability_labels": {"reliable": ">= 0.7", "moderate": "0.4-0.7", "low": "< 0.4"}, "groups": {}}
    for g in GROUPS:
        rel_m = [k for k, c in CATALOGUE.items() if g in c["groups"]]
        ok = [k for k in rel_m if rel.get((k, g)) is not None and not np.isnan(rel.get((k, g))) and rel[(k, g)] >= REL_FLOOR]
        # order among eligible metrics: the group's headline metrics, then "good" metrics, then neutral / bad ones
        pri = {"good": 0, "neutral": 1, "bad": 2}
        ok = sorted(ok, key=lambda k: (k not in HEADLINE[g], pri[CATALOGUE[k]["direction"]], -rel[(k, g)]))
        panel = [k for k in ok if k in HEADLINE[g]]
        for cat in ("defending", "progression", "creation", "attack", "goalkeeping"):     # one per category first
            best = next((k for k in ok if CATALOGUE[k]["category"] == cat and k not in panel), None)
            if best:
                panel.append(best)
        for k in ok:                                   # already ordered: good before neutral / bad
            if len(panel) >= PANEL_MAX:
                break
            if k not in panel:
                panel.append(k)
        more = [k for k in rel_m if k not in panel]
        out["groups"][g] = {
            "panel": [{"metric": k, "label": CATALOGUE[k]["label"], "reliability": round(rel[(k, g)], 3),
                       "reliability_label": rel_label(rel[(k, g)]), "direction": CATALOGUE[k]["direction"],
                       "reason": f"relevant to {g}; reliability {rel[(k, g)]:.2f}"} for k in panel],
            "more": [{"metric": k, "label": CATALOGUE[k]["label"],
                      "reliability": None if rel.get((k, g)) is None or np.isnan(rel.get((k, g))) else round(rel[(k, g)], 3),
                      "reliability_label": rel_label(rel.get((k, g))) or "not estimable",
                      "flag": "LOW RELIABILITY" if (rel.get((k, g)) is None or np.isnan(rel.get((k, g))) or rel[(k, g)] < REL_FLOOR)
                      else "relevant, beyond the panel size"} for k in more],
            "panel_size_note": None if len(panel) >= PANEL_MIN else
            f"only {len(panel)} relevant metrics reach reliability >= {REL_FLOOR}; the panel is not padded with unreliable metrics"}
    p = ROOT / "config" / "position_templates.json"
    p.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    for g, v in out["groups"].items():
        log(f"{g}: {[d['metric'] for d in v['panel']]}" + (f"  NOTE {v['panel_size_note']}" if v["panel_size_note"] else ""))


# ------------------------------------------------------------------------------------------------ Step 6: sanity
def stage_sanity():
    T = pd.read_parquet(OUT / "player_season_metrics.parquet")
    out, flags = {}, []
    for g, ms in HEADLINE.items():
        for s in ["2024-25", "2025-26", "2026-27"]:
            P = T[(T.group == g) & (T.season == s) & T.peer]
            for mtr in ms:
                top = P.dropna(subset=[mtr]).sort_values(mtr, ascending=False).head(10)
                out[f"{g}|{s}|{mtr}"] = [{"player_id": int(r.player_id), "player": r.player_name, "team": r.team,
                                          "minutes": round(float(r.minutes)), "value": round(float(getattr(r, mtr)), 4)}
                                         for r in top.itertuples()]
                if s == "2026-27" and len(P) < 10:
                    flags.append(f"{g} {s}: only {len(P)} players with >= 900 minutes after 10 rounds; lists are short and noisy")
    R = pd.read_csv(OUT / "reliability.csv")
    rel = {(r.metric, r.group): r.reliability for r in R.itertuples()}
    for g, ms in HEADLINE.items():
        for mtr in ms:
            r = rel.get((g, mtr)) if False else rel.get((mtr, g))
            if r is None or np.isnan(r) or r < REL_FLOOR:
                flags.append(f"{g} {mtr}: split-half reliability {('n/a' if r is None or np.isnan(r) else f'{r:.2f}')} (< {REL_FLOOR}); "
                             "its top-10 is mostly noise, not a skill ranking")
    flags.append("FB lists include players listed at full-back who are usually midfielders or centre-backs (e.g. Wieffer, "
                 "Matheus Nunes, O'Brien): groups follow the listed position, as specified")
    flags.append("GK goals prevented: baseline PSxG (xG recalibrated on shots on target) because the PSxG model failed the "
                 "calibration part of the keep rule; the goal-mouth placement is therefore not used in the reported values")
    save_json("sanity_top10.json", {"lists": out, "flags": sorted(set(flags))})
    log(f"{len(out)} top-10 lists written")


# ------------------------------------------------------------------------------------------------ settings
def stage_settings():
    import pv_v11 as pv
    s = {"model": "positions-v1", "registration_sha256": verify_prereg(), "groups": GROUP_OF, "min_peer_minutes": MIN_PEER,
         "reliability_min_minutes": REL_MIN, "panel": [PANEL_MIN, PANEL_MAX, REL_FLOOR], "headline": HEADLINE,
         "data": "2024-25, 2025-26 (development) and 2026-27 rounds 1-10 (labelled)"}
    save_json("settings.json", s)
    skip = {"output_hashes.json", "prior_file_hashes.json"}
    rec = {p.relative_to(ROOT).as_posix(): pv.sha_file(p) for p in sorted(OUT.rglob("*")) if p.is_file() and p.name not in skip}
    for p in [ROOT / "config" / "position_templates.json"] + sorted((ROOT / "reports" / "visuals" / "positions").glob("*")):
        if p.exists():
            rec[p.relative_to(ROOT).as_posix()] = pv.sha_file(p)
    out = {"files": rec, "manifest_sha256": hashlib.sha256(json.dumps(rec, sort_keys=True).encode()).hexdigest()}
    (OUT / "output_hashes.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    prior = json.loads((OUT / "prior_file_hashes.json").read_text())
    log(f"{len(rec)} files hashed; manifest {out['manifest_sha256']}; frozen changed: {[f for f, h in prior.items() if pv.sha_file(ROOT / f) != h]}")


# ------------------------------------------------------------------------------------------------ main
STAGES = {"check": "stage_check", "groups": "stage_groups", "prereg": "stage_prereg", "base": "stage_base", "cv": "stage_cv",
          "test": "stage_test", "counts": "stage_counts", "metrics": "stage_metrics", "reliability": "stage_reliability",
          "templates": "stage_templates", "sanity": "stage_sanity", "settings": "stage_settings"}

if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    fn = STAGES.get(cmd)
    globals()[fn]() if fn else print(__doc__)
