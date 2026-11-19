"""Team context layer v1 (context-v1): style descriptors per team and match, phase labels for every
possession, possession-adjusted defensive stats by position. No predictive model.

    python src/context_layer.py build      steps 1-2: team_match_style, possession_phases, verification, reliability
    python src/context_layer.py adjust     step 3: possession-adjusted defensive stats (fit on development seasons)
    python src/context_layer.py all        both, then the report (data/context/context_report.md)

Definitions are in docs/context_definitions.md. Every output carries context_version and data_version.
Event counts reuse the verified player-table definitions (build_player_tables.event_masks) and the
possession definition of the xG / xPass datasets (xg_features.possessions), so nothing is redefined.
Coordinates: each event is in its own team's attacking frame (toward x = 105, y = 0 on the right); an
opponent event is rotated (105 - x, 68 - y) when it is used in a team's frame.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_player_tables as bpt  # noqa: E402
import xg_features as xf  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CLEAN = ROOT / "data" / "clean"
OUT = ROOT / "data" / "context"
CONTEXT_VERSION = "context-v1"
DEV = ["2024-25", "2025-26"]
SEASONS = ["2024-25", "2025-26", "2026-27"]
L, W = 105.0, 68.0
STATES = ("leading", "level", "trailing")
FINAL_THIRD = 70.0
OWN_THIRD = 35.0
PPDA_X = 42.0                 # the opponent's own 60% of the pitch = x >= 42 in our frame (x < 63 in theirs)
HIGH_TURNOVER_M = 40.0
COUNTERPRESS_S = 5.0
COUNTER_M, COUNTER_S = 30.0, 10.0
SETTLED_S, SETTLED_PASSES = 20.0, 8
REGAIN = ("high regain", "other regain")
SP_KIND = [("CornerTaken", "corner"), ("ThrowIn", "throw-in"), ("GoalKick", "goal kick"), ("Penalty", "penalty"),
           ("FreekickTaken", "free kick"), ("IndirectFreekickTaken", "free kick"), ("DirectFreekick", "free kick")]
POSITION_GROUP = {"GK": "goalkeeper", "DC": "centre-back", "DL": "full-back", "DR": "full-back", "DML": "full-back",
                  "DMR": "full-back", "DMC": "defensive midfield", "MC": "central midfield", "ML": "wide midfield",
                  "MR": "wide midfield", "AMC": "attacking midfield", "AML": "winger", "AMR": "winger", "FWL": "winger",
                  "FWR": "winger", "FW": "forward"}

# components counted per team, match and game state (sums; every descriptor is a ratio of these)
EVENT_COMPONENTS = ["passes", "passes_completed", "opp_passes_opp60", "press_actions", "press_actions_x_sum",
                    "press_actions_att_third", "press_actions_ppda_zone", "def_actions", "def_actions_x_sum",
                    "def_actions_def_third", "def_actions_mid_third", "def_actions_att_third", "tackles_attempted",
                    "interceptions", "clearances", "blocks", "fouls_committed", "ball_recoveries", "crosses",
                    "open_play_crosses", "long_balls", "touches", "touches_final_third", "opp_touches_final_third", "entries",
                    "entries_left", "entries_centre", "entries_right", "passes_def_third", "passes_mid_third",
                    "passes_att_third"]
POSS_COMPONENTS = ["possessions", "poss_passes", "poss_seconds", "dir_forward_m", "dir_total_m", "prog_m", "prog_s",
                   "regains", "high_turnovers", "losses_open_play", "counterpress_regains"]
SHAPE_COMPONENTS = ["min_back_three", "min_back_four"]
COMPONENTS = EVENT_COMPONENTS + POSS_COMPONENTS + SHAPE_COMPONENTS

# descriptor -> (family, numerator, denominator, scale); value = scale * num / den (NaN if den == 0)
DESCRIPTORS = {
    "ppda": ("pressing", "opp_passes_opp60", "press_actions_ppda_zone", 1.0),
    "press_height_m": ("pressing", "press_actions_x_sum", "press_actions", 1.0),
    "press_share_att_third": ("pressing", "press_actions_att_third", "press_actions", 1.0),
    "high_turnovers": ("pressing", "high_turnovers", None, 1.0),
    "counterpress_regains": ("pressing", "counterpress_regains", None, 1.0),
    "counterpress_rate": ("pressing", "counterpress_regains", "losses_open_play", 1.0),
    "block_height_m": ("block", "def_actions_x_sum", "def_actions", 1.0),
    "block_share_own_third": ("block", "def_actions_def_third", "def_actions", 1.0),
    "possession_share": ("possession and tempo", "passes", "_passes_both", 1.0),
    "passes_per_possession": ("possession and tempo", "poss_passes", "possessions", 1.0),
    "seconds_per_possession": ("possession and tempo", "poss_seconds", "possessions", 1.0),
    "directness": ("possession and tempo", "dir_forward_m", "dir_total_m", 1.0),
    "progression_speed_ms": ("possession and tempo", "prog_m", "prog_s", 1.0),
    "long_ball_share": ("possession and tempo", "long_balls", "passes", 1.0),
    "field_tilt": ("territory and width", "touches_final_third", "_touches_final_third_both", 1.0),
    "attacks_left_share": ("territory and width", "entries_left", "entries", 1.0),
    "attacks_centre_share": ("territory and width", "entries_centre", "entries", 1.0),
    "attacks_right_share": ("territory and width", "entries_right", "entries", 1.0),
    "crosses_per_entry": ("territory and width", "open_play_crosses", "entries", 1.0),
    "back_three_share": ("shape", "min_back_three", "minutes", 1.0),
}
# verified player-table columns the event rebuild must reproduce exactly (team totals per match)
VERIFY = ["passes", "passes_completed", "tackles_attempted", "interceptions", "clearances", "blocks", "fouls_committed",
          "ball_recoveries", "crosses", "long_balls", "touches", "passes_def_third", "passes_mid_third", "passes_att_third",
          "def_actions_def_third", "def_actions_mid_third", "def_actions_att_third"]


def season_f(s: str) -> str:
    return s.replace("/20", "-") if "/" in s else s


def data_version() -> str:
    return bpt.data_version()


# --------------------------------------------------------------------------------------------- loading
def load_inputs(match_ids=None) -> dict:
    cols = ["match_id", "event_uid", "period", "minute", "second", "team_id", "player_id", "player_name", "type", "outcome", "is_touch",
            "x_m", "y_m", "end_x_m", "end_y_m", "is_own_goal", "qualifiers"]
    filt = [("match_id", "in", sorted(match_ids))] if match_ids is not None else None
    ev = pd.read_parquet(CLEAN / "events_all.parquet", columns=cols, filters=filt)
    mt = pd.read_parquet(CLEAN / "matches_all.parquet", columns=["match_id", "season", "start_date", "home_team_id",
                                                                  "home_team", "away_team_id", "away_team", "home_score",
                                                                  "away_score"], filters=filt)
    mt["season"] = mt.season.map(season_f)
    fm = pd.read_parquet(CLEAN / "formations_all.parquet", columns=["match_id", "team_id", "seq", "formation",
                                                                     "start_minute", "end_minute"], filters=filt)
    lu = pd.read_parquet(CLEAN / "lineups_all.parquet", columns=["match_id", "player_id", "team_id", "position", "season"])
    lu["season"] = lu.season.map(season_f)
    # blocks: a Save by an outfield player; outfield = not listed as GK in any lineup of that season (player tables)
    gk = lu[lu.position == "GK"].groupby("season").player_id.apply(lambda s: set(s.astype(int))).to_dict()
    # a card's team is the recipient's lineup team (as in the xG / xPass datasets)
    lu1 = lu[lu.match_id.isin(set(ev.match_id))][["match_id", "player_id", "team_id"]].rename(columns={"team_id": "lu_team"})
    ev = ev.merge(lu1, on=["match_id", "player_id"], how="left")   # keeps the left order
    ev["team_id"] = np.where((ev.type == "Card") & ev.lu_team.notna(), ev.lu_team, ev.team_id).astype("int64")
    ev = ev.drop(columns="lu_team")
    return {"events": ev, "matches": mt, "formations": fm, "gk": gk}


def load_xg_dev() -> dict:
    """event_uid -> xG (current xG model, development seasons only, out-of-fold)."""
    from model_config import current_xg
    cfg = current_xg()
    p = pd.read_parquet(cfg["predictions"], columns=["event_uid", "season", "xg", "eval_status"])
    p = p[p.season.isin(DEV)]
    assert p.eval_status.isin(["out-of-fold", "penalty: training rate"]).all()
    return dict(zip(p.event_uid, p.xg)), cfg["version"]


# ------------------------------------------------------------------------------------- event-level frame
def prepare(ev: pd.DataFrame, mt: pd.DataFrame, gk: dict) -> pd.DataFrame:
    """Event-level masks, elapsed seconds and the score before each event. `ev` in source order per match."""
    ev = ev.reset_index(drop=True).copy()
    m = mt.set_index("match_id")
    ev["season"] = ev.match_id.map(m.season)
    ev["home"] = ev.match_id.map(m.home_team_id).astype("int64")
    ev["away"] = ev.match_id.map(m.away_team_id).astype("int64")
    ev["opp"] = np.where(ev.team_id == ev.home, ev.away, ev.home)
    ev["is_own_goal"] = ev.is_own_goal.fillna(False).astype(bool)
    ev["is_touch"] = ev.is_touch.fillna(False).astype(bool)
    q = bpt.qsets(ev)
    ev["q"] = q
    # the player tables use the season's own GK set; masks are built per season to match them exactly
    masks = {}
    for s, idx in ev.groupby("season").groups.items():
        part = ev.loc[idx]
        mk = bpt.event_masks(part, q.loc[idx], gk.get(s, set()))
        for k, v in mk.items():
            masks.setdefault(k, []).append(v)
    mk = {k: pd.concat(v).reindex(ev.index).fillna(False).astype(bool) for k, v in masks.items()}
    for k in ("passes", "passes_completed", "tackles_attempted", "interceptions", "clearances", "blocks",
              "fouls_committed", "ball_recoveries", "crosses", "long_balls", "touches"):
        ev[f"m_{k}"] = mk[k]
    # touches: player-attributed only, as in the verified player tables (a few player-less Foul events are touches)
    ev["m_touches"] = ev.m_touches & ev.player_id.notna()
    ev["m_open_play_crosses"] = mk["crosses"] & ~q.map(lambda s: bool(s & {"CornerTaken", "FreekickTaken",
                                                                            "IndirectFreekickTaken"}))
    ev["m_def"] = mk["tackles_attempted"] | mk["interceptions"] | mk["clearances"] | mk["blocks"]
    ev["m_press"] = mk["tackles_attempted"] | mk["interceptions"] | mk["fouls_committed"]
    # time: elapsed seconds (first-half added time counted), as in the player tables
    ends = bpt.half_ends(ev) if (ev.type == "End").any() else pd.DataFrame(columns=["h1_end", "h2_end", "match_length"])
    ev["h1_end"] = ev.match_id.map(ends.h1_end).fillna(45.0)
    clock = ev.minute + ev.second.fillna(0) / 60
    ev["el"] = bpt.elapsed(ev.period, clock, ev.h1_end).values * 60.0
    # score before each event (a goal belongs to the state before it); own goals count for the other team
    goal = ev.type == "Goal"
    scorer = np.where(ev.is_own_goal, ev.opp, ev.team_id)
    ev["goal_home"] = (goal & (scorer == ev.home)).astype(int)
    ev["goal_away"] = (goal & (scorer == ev.away)).astype(int)
    g = ev.groupby("match_id")
    ev["diff_home"] = (g.goal_home.cumsum() - ev.goal_home) - (g.goal_away.cumsum() - ev.goal_away)
    return ev


def state_of(diff) -> np.ndarray:
    d = np.asarray(diff)
    return np.where(d > 0, "leading", np.where(d < 0, "trailing", "level"))


def persp_state(team, home, diff_home) -> np.ndarray:
    """Game state from `team`'s point of view."""
    return state_of(np.where(np.asarray(team) == np.asarray(home), diff_home, -np.asarray(diff_home)))


# ------------------------------------------------------------------------------------------ possessions
def match_possessions(g: pd.DataFrame, xg_map: dict) -> pd.DataFrame:
    """One row per possession of ONE match (g in source order, prepared). Phase labels included."""
    g = g.reset_index(drop=True)
    poss = xf.possessions(g)
    if poss.empty:
        return pd.DataFrame()
    P = g.loc[poss.index].join(poss)
    P["own"] = P.team_id == P.poss_team
    P["t0"] = P.groupby("poss_id").el.transform("first")
    cp = P.own & (P.type == "Pass") & (P.outcome == "Successful") & P.end_x_m.notna()
    P["fwd"] = np.where(cp, P.end_x_m - P.x_m, 0.0)
    P["plen"] = np.where(cp, np.hypot(P.end_x_m - P.x_m, P.end_y_m - P.y_m), 0.0)
    reach = np.where(cp, np.fmax(P.x_m, P.end_x_m), P.x_m)
    P["reach10"] = np.where(P.own & (P.el - P.t0 <= COUNTER_S), reach, np.nan)
    shot = P.own & P.type.isin(xf.SHOT_TYPES) & ~P.is_own_goal
    P["shot"] = shot
    P["goal"] = shot & (P.type == "Goal")
    P["own_goal_conceded"] = (P.type == "Goal") & P.is_own_goal      # by the possession team into its own net
    P["xg"] = np.where(shot, P.event_uid.map(xg_map).astype(float), 0.0)
    P["vpass"] = P.own & P.m_passes
    P["anypass"] = P.own & (P.type == "Pass")
    grp = P.groupby("poss_id", sort=True)
    first = grp.head(1).set_index("poss_id")
    own = P[P.own].groupby("poss_id")
    out = pd.DataFrame({
        "match_id": first.match_id, "season": first.season, "team_id": first.poss_team.astype("int64"),
        "opponent_id": np.where(first.poss_team == first.home, first.away, first.home),
        "period": first.period, "start_s": first.el.round(2), "duration_s": (grp.el.last() - grp.el.first()).round(2),
        "n_events": grp.size(), "n_passes": grp.anypass.sum().astype(int), "n_passes_verified": grp.vpass.sum().astype(int),
        "start_x": first.x_m, "start_y": first.y_m, "start_type_event": first.type, "won_by": first.won_by,
        "game_state": persp_state(first.poss_team, first.home, first.diff_home),
        "dir_forward_m": grp.fwd.sum(), "dir_total_m": grp.plen.sum(),
        "advance_10s_m": grp.reach10.max() - first.x_m,
        "own_first_x": own.x_m.first(), "own_last_x": own.x_m.last(), "own_first_s": own.el.first(),
        "own_last_s": own.el.last(), "n_own_events": own.size(),
        "shots": grp.shot.sum().astype(int), "goals": grp.goal.sum().astype(int),
        "own_goals_conceded": grp.own_goal_conceded.sum().astype(int), "xg": grp.xg.sum(),
    })
    out["n_own_events"] = out.n_own_events.fillna(0).astype(int)
    q0 = first.q
    restart = (((first.type == "Pass") & q0.map(lambda s: bool(s & xf.RESTART_PASS)))
               | (first.type.isin(xf.SHOT_TYPES) & q0.map(lambda s: bool(s & xf.RESTART_SHOT))))
    kind = q0.map(lambda s: next((lab for k, lab in SP_KIND if k in s), None))
    out["start_type"] = np.where(restart, kind.fillna("free kick"),
                                 np.where(out.won_by.isin(REGAIN), "regain", np.where(out.won_by == "set piece",
                                                                                      "kick-off", "other")))
    out["set_piece_kind"] = np.where(restart, kind.fillna("free kick"), None)
    out["phase"] = phase_label(out)
    # links to the neighbouring possessions (same match, same period)
    nxt, prv = out.shift(-1), out.shift(1)
    out["lost_open_play"] = (nxt.team_id != out.team_id) & nxt.won_by.isin(REGAIN) & (nxt.period == out.period)
    out["counterpress_regain"] = (out.won_by.isin(REGAIN) & (prv.team_id != out.team_id) & prv.won_by.isin(REGAIN)
                                  & (prv.period == out.period) & (out.start_s - prv.start_s <= COUNTERPRESS_S))
    out["high_turnover"] = out.won_by.isin(REGAIN) & (np.hypot(L - out.start_x, W / 2 - out.start_y) <= HIGH_TURNOVER_M)
    has_prog = (out.n_own_events >= 2) & (out.own_last_s > out.own_first_s)
    out["prog_m"] = np.where(has_prog, out.own_last_x - out.own_first_x, 0.0)
    out["prog_s"] = np.where(has_prog, out.own_last_s - out.own_first_s, 0.0)
    return out.reset_index().rename(columns={"poss_id": "poss_seq"})


def phase_label(p: pd.DataFrame) -> np.ndarray:
    """Rule-based phase; first matching rule wins: set piece > counter > high regain > settled attack > other.
    p needs start_type (restart kind or 'regain'/'kick-off'/'other'), won_by, advance_10s_m, start_x,
    duration_s, n_passes."""
    regain = p.won_by.isin(REGAIN)
    set_piece = p.start_type.isin(["corner", "free kick", "throw-in", "goal kick", "penalty"])
    counter = regain & (p.advance_10s_m.fillna(-1) >= COUNTER_M)
    high = regain & (p.start_x >= FINAL_THIRD)
    settled = (p.duration_s >= SETTLED_S) | (p.n_passes >= SETTLED_PASSES)
    return np.select([set_piece, counter, high, settled], ["set piece", "counter", "high regain", "settled attack"],
                     "transition other")


# ------------------------------------------------------------------------------------- team-match frames
def event_components(ev: pd.DataFrame) -> pd.DataFrame:
    """Per (match, team, state) sums of the event components; each event is counted for the team whose frame
    it is measured in (own events) or for the opponent (opp_* components), with that team's game state."""
    x, ex, ey = ev.x_m, ev.end_x_m, ev.end_y_m
    third = pd.cut(x, [-np.inf, OWN_THIRD, FINAL_THIRD, np.inf], right=False, labels=["def", "mid", "att"])
    entry = (ev.type == "Pass") & (ev.outcome == "Successful") & (x < FINAL_THIRD) & (ex >= FINAL_THIRD)
    own = pd.DataFrame({
        "passes": ev.m_passes, "passes_completed": ev.m_passes_completed,
        "press_actions": ev.m_press, "press_actions_x_sum": np.where(ev.m_press, x, 0.0),
        "press_actions_att_third": ev.m_press & (x >= FINAL_THIRD), "press_actions_ppda_zone": ev.m_press & (x >= PPDA_X),
        "def_actions": ev.m_def, "def_actions_x_sum": np.where(ev.m_def, x, 0.0),
        "def_actions_def_third": ev.m_def & (third == "def"), "def_actions_mid_third": ev.m_def & (third == "mid"),
        "def_actions_att_third": ev.m_def & (third == "att"),
        "tackles_attempted": ev.m_tackles_attempted, "interceptions": ev.m_interceptions, "clearances": ev.m_clearances,
        "blocks": ev.m_blocks, "fouls_committed": ev.m_fouls_committed, "ball_recoveries": ev.m_ball_recoveries,
        "crosses": ev.m_crosses, "open_play_crosses": ev.m_open_play_crosses, "long_balls": ev.m_long_balls, "touches": ev.m_touches,
        "touches_final_third": ev.m_touches & (x >= FINAL_THIRD),
        "entries": entry, "entries_left": entry & (ey >= 2 * W / 3), "entries_centre": entry & (ey >= W / 3) & (ey < 2 * W / 3),
        "entries_right": entry & (ey < W / 3),
        "passes_def_third": ev.m_passes & (third == "def"), "passes_mid_third": ev.m_passes & (third == "mid"),
        "passes_att_third": ev.m_passes & (third == "att"),
    }).astype(float)
    own["match_id"], own["team_id"] = ev.match_id.values, ev.team_id.values
    own["state"] = persp_state(ev.team_id, ev.home, ev.diff_home)
    opp = pd.DataFrame({"opp_passes_opp60": ev.m_passes & (x < L - PPDA_X),       # their own 60%: x < 63 in their frame
                        "opp_touches_final_third": ev.m_touches & (x >= FINAL_THIRD)}).astype(float)
    opp["match_id"], opp["team_id"] = ev.match_id.values, ev.opp.values
    opp["state"] = persp_state(ev.opp, ev.home, ev.diff_home)
    keys = ["match_id", "team_id", "state"]
    a = own.groupby(keys).sum()
    b = opp.groupby(keys).sum()
    return a.join(b, how="outer").fillna(0.0)


def poss_components(poss: pd.DataFrame) -> pd.DataFrame:
    p = poss.assign(possessions=1.0, poss_passes=poss.n_passes_verified, poss_seconds=poss.duration_s,
                    regains=poss.won_by.isin(REGAIN), high_turnovers=poss.high_turnover,
                    losses_open_play=poss.lost_open_play, counterpress_regains=poss.counterpress_regain,
                    state=poss.game_state)
    return p.groupby(["match_id", "team_id", "state"])[POSS_COMPONENTS].sum().astype(float)


def state_minutes(ev: pd.DataFrame) -> pd.DataFrame:
    """Minutes in each game state per (match, team): the elapsed timeline [0, match length] cut at the goals."""
    ends = bpt.half_ends(ev)
    rows = []
    for mid, g in ev.groupby("match_id", sort=False):
        length = float(ends.match_length.get(mid, np.nan)) * 60.0
        home, away = int(g.home.iloc[0]), int(g.away.iloc[0])
        goals = g[(g.goal_home + g.goal_away) > 0]
        cuts = [0.0] + [min(max(t, 0.0), length) for t in goals.el] + [length]
        diffs = [0] + list(np.cumsum(goals.goal_home.values - goals.goal_away.values))
        acc = {s: 0.0 for s in STATES}
        for k in range(len(cuts) - 1):
            acc[state_of([diffs[k]])[0]] += max(cuts[k + 1] - cuts[k], 0.0) / 60.0
        for team, flip in ((home, False), (away, True)):
            for s in STATES:
                s2 = {"leading": "trailing", "trailing": "leading"}.get(s, s) if flip else s
                rows.append({"match_id": mid, "team_id": team, "state": s2, "minutes": acc[s]})
    return pd.DataFrame(rows).groupby(["match_id", "team_id", "state"]).sum()


def back_line(formation: str) -> str:
    """'three' for back three / five (three centre-backs, wing-backs counted in the five), else 'four'."""
    return "three" if str(formation)[:1] in ("3", "5") else "four"


def shape_frames(fm: pd.DataFrame, ev: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Formation segments on the elapsed timeline, minutes per back line per state, and per-match summaries.
    Formation rows carry clock minutes; clock m > 45 maps to h1_end + (m - 45) (a change in first-half added
    time is placed at the start of the second half). The last segment runs to the final whistle."""
    ends = bpt.half_ends(ev)
    goals = ev[(ev.goal_home + ev.goal_away) > 0]
    home = ev.groupby("match_id").home.first()
    comp_rows, summ = [], []
    for (mid, team), f in fm.sort_values("seq").groupby(["match_id", "team_id"], sort=False):
        if mid not in ends.index:
            continue
        h1, length = float(ends.h1_end[mid]), float(ends.match_length[mid])
        to_el = lambda m: m if m <= 45 else h1 + (m - 45)  # noqa: E731
        starts = [min(to_el(m), length) for m in f.start_minute]
        stops = starts[1:] + [length]
        g = goals[goals.match_id == mid]
        sign = 1 if team == home[mid] else -1
        cuts = [0.0] + [min(t / 60.0, length) for t in g.el] + [length]
        diffs = [0] + list(np.cumsum(sign * (g.goal_home.values - g.goal_away.values)))
        mins = {}
        by_state = {(s, b): 0.0 for s in STATES for b in ("three", "four")}
        by_state_form: dict = {}
        for form, a, b in zip(f.formation, starts, stops):
            mins[form] = mins.get(form, 0.0) + max(b - a, 0.0)
            for k in range(len(cuts) - 1):
                ov = max(min(b, cuts[k + 1]) - max(a, cuts[k]), 0.0)
                if ov > 0:
                    st = state_of([diffs[k]])[0]
                    by_state[(st, back_line(form))] += ov
                    by_state_form[(st, form)] = by_state_form.get((st, form), 0.0) + ov
        for s in STATES:
            comp_rows.append({"match_id": mid, "team_id": team, "state": s, "min_back_three": by_state[(s, "three")],
                              "min_back_four": by_state[(s, "four")]})
        seq = f.formation.tolist()
        changes = sum(1 for a, b in zip(seq, seq[1:]) if a != b)
        used = []
        for x in seq:
            if not used or used[-1] != x:
                used.append(x)
        main = max(mins, key=mins.get)
        rec = {"match_id": mid, "team_id": team, "formations": " > ".join(used), "formation_main": main,
               "formation_minutes": json.dumps({k: round(v, 2) for k, v in sorted(mins.items(), key=lambda kv: -kv[1])}),
               "n_formation_changes": changes, "back_line_main": "back three" if back_line(main) == "three" else "back four"}
        for s in STATES:
            fs = {k[1]: v for k, v in by_state_form.items() if k[0] == s}
            rec[f"formation_main_{s}"] = max(fs, key=fs.get) if fs else None
        summ.append(rec)
    comp = pd.DataFrame(comp_rows).groupby(["match_id", "team_id", "state"]).sum()
    return comp, pd.DataFrame(summ)


def descriptor_values(c: pd.DataFrame, sfx: str = "") -> pd.DataFrame:
    """Descriptors from component columns (suffix '' for the match, '_leading' etc. for a state)."""
    out = {}
    for name, (_, num, den, scale) in DESCRIPTORS.items():
        n = c[num + sfx].astype(float)
        if den is None:
            out[name + sfx] = n
            continue
        if den == "_passes_both":
            d = c["passes" + sfx] + c["opp_passes" + sfx]
        elif den == "_touches_final_third_both":
            d = c["touches_final_third" + sfx] + c["opp_touches_final_third" + sfx]
        else:
            d = c[den + sfx].astype(float)
        out[name + sfx] = np.where(d > 0, scale * n / d.where(d > 0, 1), np.nan)
    return pd.DataFrame(out, index=c.index)


def team_match_style(ev: pd.DataFrame, poss: pd.DataFrame, mt: pd.DataFrame, fm: pd.DataFrame, version: str) -> pd.DataFrame:
    ec, pc = event_components(ev), poss_components(poss)
    sm = state_minutes(ev)
    shp_c, shp = shape_frames(fm, ev)
    teams =pd.concat([mt[["match_id", "home_team_id"]].rename(columns={"home_team_id": "team_id"}),
                       mt[["match_id", "away_team_id"]].rename(columns={"away_team_id": "team_id"})])
    idx = pd.MultiIndex.from_tuples([(m, t, s) for m, t in zip(teams.match_id, teams.team_id) for s in STATES],
                                    names=["match_id", "team_id", "state"])
    comp = pd.concat([ec, pc, shp_c, sm], axis=1).reindex(idx).fillna(0.0)
    wide = comp.unstack("state")
    wide.columns = [f"{c}_{s}" for c, s in wide.columns]
    for c in COMPONENTS + ["minutes"]:
        wide[c] = sum(wide[f"{c}_{s}"] for s in STATES)
    # the opponent's passes (for possession share); our state s is the opponent's flipped state
    m = mt.set_index("match_id")
    tm = wide.reset_index()
    tm["opponent_id"] = np.where(tm.team_id == tm.match_id.map(m.home_team_id), tm.match_id.map(m.away_team_id),
                                 tm.match_id.map(m.home_team_id))
    flip = {"leading": "trailing", "trailing": "leading", "level": "level"}
    o = tm.set_index(["match_id", "team_id"])
    opp_idx = pd.MultiIndex.from_arrays([tm.match_id, tm.opponent_id])
    tm["opp_passes"] = o["passes"].reindex(opp_idx).values
    for s in STATES:
        tm[f"opp_passes_{s}"] = o[f"passes_{flip[s]}"].reindex(opp_idx).values
    for s in [""] + [f"_{x}" for x in STATES]:
        dv = descriptor_values(tm, s)
        tm = pd.concat([tm, dv[[c for c in dv if c not in tm]]], axis=1)   # count descriptors = their component
    tm = tm.merge(shp, on=["match_id", "team_id"], how="left")
    names = pd.concat([mt[["home_team_id", "home_team"]].set_axis(["team_id", "team"], axis=1),
                       mt[["away_team_id", "away_team"]].set_axis(["team_id", "team"], axis=1)]).drop_duplicates("team_id")
    nm = names.set_index("team_id").team
    tm.insert(2, "team", tm.team_id.map(nm))
    tm.insert(4, "opponent", tm.opponent_id.map(nm))
    tm.insert(0, "season", tm.match_id.map(m.season))
    tm.insert(2, "date", pd.to_datetime(tm.match_id.map(m.start_date)).dt.strftime("%Y-%m-%d"))
    tm.insert(5, "home", tm.team_id == tm.match_id.map(m.home_team_id))
    tm.insert(0, "data_version", version)
    tm.insert(0, "context_version", CONTEXT_VERSION)
    lead = ["context_version", "data_version", "season", "match_id", "date", "team_id", "team", "home", "opponent_id",
            "opponent", "minutes"] + [f"minutes_{s}" for s in STATES]
    desc = [d + s for d in DESCRIPTORS for s in [""] + [f"_{x}" for x in STATES]]
    shape = ["formations", "formation_main", "formation_minutes", "n_formation_changes", "back_line_main"] + \
            [f"formation_main_{s}" for s in STATES]
    comps = [c + s for c in COMPONENTS + ["opp_passes"] for s in [""] + [f"_{x}" for x in STATES] if c + s not in desc]
    return tm[lead + desc + shape + comps].sort_values(["season", "date", "match_id", "team"]).reset_index(drop=True)


# --------------------------------------------------------------------------------------------- build all
def build_all(match_ids=None, xg_map=None) -> dict:
    version = data_version()
    inp = load_inputs(match_ids)
    if xg_map is None:
        xg_map, _ = load_xg_dev()
    ev = prepare(inp["events"], inp["matches"], inp["gk"])
    parts = []
    for i, (mid, g) in enumerate(ev.groupby("match_id", sort=True)):
        parts.append(match_possessions(g, xg_map))
        if i % 200 == 199:
            print(f"  possessions: {i + 1} matches", flush=True)
    poss = pd.concat(parts, ignore_index=True)
    tm = team_match_style(ev, poss, inp["matches"], inp["formations"], version)
    names = tm.drop_duplicates("team_id").set_index("team_id").team
    poss.insert(0, "context_version", CONTEXT_VERSION)
    poss.insert(1, "data_version", version)
    poss["team"] = poss.team_id.map(names)
    poss["opponent"] = poss.opponent_id.map(names)
    poss.loc[~poss.season.isin(DEV), "xg"] = np.nan          # xG: development seasons only
    poss["possession_id"] = poss.match_id.astype(str) + "_" + poss.poss_seq.astype(str)
    keep = ["context_version", "data_version", "season", "match_id", "possession_id", "poss_seq", "team_id", "team",
            "opponent_id", "opponent", "period", "start_s", "duration_s", "game_state", "won_by", "start_type",
            "set_piece_kind", "start_x", "start_y", "advance_10s_m", "n_events", "n_passes", "n_passes_verified", "phase",
            "high_turnover", "counterpress_regain", "lost_open_play", "shots", "goals", "own_goals_conceded", "xg"]
    return {"team_match_style": tm, "possession_phases": poss[keep], "events": ev, "inputs": inp}


# ------------------------------------------------------------------------------------------ verification
def verify_against_player_tables(tm: pd.DataFrame) -> pd.DataFrame:
    pm = pd.read_parquet(CLEAN / "player_tables" / "player_match.parquet", columns=["match_id", "team_id"] + VERIFY)
    pm = pm[pm.match_id.isin(set(tm.match_id))]
    pt = pm.groupby(["match_id", "team_id"])[VERIFY].sum()
    ours = tm.set_index(["match_id", "team_id"])[VERIFY]
    both = ours.join(pt, rsuffix="_pt", how="outer")
    rows = []
    for c in VERIFY:
        diff = both[c].fillna(-1) - both[f"{c}_pt"].fillna(-1)
        rows.append({"quantity": c, "team_matches": len(both), "mismatches": int((diff != 0).sum()),
                     "total_events": int(both[c].sum()), "total_player_tables": int(both[f"{c}_pt"].sum())})
    return pd.DataFrame(rows)


def check_scores(tm: pd.DataFrame, poss: pd.DataFrame, mt: pd.DataFrame) -> dict:
    """Goals in possessions + own goals = the final score of every match."""
    g = poss.groupby(["match_id", "team_id"]).goals.sum()
    og = poss.groupby(["match_id", "team_id"]).own_goals_conceded.sum()
    bad = 0
    for r in mt.itertuples():
        h = g.get((r.match_id, r.home_team_id), 0) + og.get((r.match_id, r.away_team_id), 0)
        a = g.get((r.match_id, r.away_team_id), 0) + og.get((r.match_id, r.home_team_id), 0)
        bad += int((h, a) != (r.home_score, r.away_score))
    return {"matches": len(mt), "score_mismatches": bad}


# ------------------------------------------------------------------------------------------- reliability
def split_half(tm: pd.DataFrame) -> pd.DataFrame:
    """Per season and descriptor: correlation across teams of the season mean over odd vs even matches
    (each team's matches in date order), and the Spearman-Brown full-season reliability."""
    rows = []
    for s, d in tm.groupby("season"):
        d = d.sort_values(["team", "date", "match_id"]).copy()
        d["k"] = d.groupby("team").cumcount()
        for name in list(DESCRIPTORS) + ["n_formation_changes"]:
            odd = d[d.k % 2 == 0].groupby("team")[name].mean()
            even = d[d.k % 2 == 1].groupby("team")[name].mean()
            j = pd.concat([odd, even], axis=1, keys=["a", "b"]).dropna()
            r = j.a.corr(j.b) if len(j) > 2 and j.a.std() > 0 and j.b.std() > 0 else np.nan
            rows.append({"season": s, "descriptor": name, "family": DESCRIPTORS.get(name, ("shape",))[0], "teams": len(j),
                         "matches_per_team": round(d.groupby("team").size().mean(), 1), "split_half_r": r,
                         "spearman_brown": 2 * r / (1 + r) if pd.notna(r) and r > -1 else np.nan})
    out = pd.DataFrame(rows)
    out.insert(0, "context_version", CONTEXT_VERSION)
    return out


# ------------------------------------------------------------------------------------------ phase summary
def phase_summary(poss: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    counts = poss.groupby(["season", "team", "phase"]).size().unstack(fill_value=0)
    counts["total"] = counts.sum(axis=1)
    rows = []
    for scope, d in [("2024-25", poss[poss.season == "2024-25"]), ("2025-26", poss[poss.season == "2025-26"]),
                     ("development", poss[poss.season.isin(DEV)]), ("2026-27", poss[poss.season == "2026-27"])]:
        for ph, e in d.groupby("phase"):
            rows.append({"scope": scope, "phase": ph, "possessions": len(e), "share_possessions": len(e) / len(d),
                         "goals": int(e.goals.sum()), "share_goals": e.goals.sum() / d.goals.sum(),
                         "shots": int(e.shots.sum()),
                         "xg": e.xg.sum() if scope != "2026-27" else np.nan,
                         "share_xg": e.xg.sum() / d.xg.sum() if scope != "2026-27" else np.nan,
                         "goals_per_100_poss": 100 * e.goals.sum() / len(e)})
    return counts.reset_index(), pd.DataFrame(rows)


def write_build(res: dict) -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    tm, poss = res["team_match_style"], res["possession_phases"]
    tm.to_parquet(OUT / "team_match_style.parquet", index=False)
    poss.to_parquet(OUT / "possession_phases.parquet", index=False)
    ver = verify_against_player_tables(tm)
    ver.insert(0, "context_version", CONTEXT_VERSION)
    ver.to_csv(OUT / "verification.csv", index=False)
    sc = check_scores(tm, poss, res["inputs"]["matches"])
    rel = split_half(tm)
    rel.to_csv(OUT / "reliability_split_half.csv", index=False)
    counts, shares = phase_summary(poss)
    counts.insert(0, "context_version", CONTEXT_VERSION)
    counts.to_csv(OUT / "phase_counts_team_season.csv", index=False)
    shares.insert(0, "context_version", CONTEXT_VERSION)
    shares.to_csv(OUT / "phase_shares.csv", index=False)
    split_ok = check_state_sums(tm)
    summary = {"context_version": CONTEXT_VERSION, "data_version": data_version(), "team_matches": len(tm),
               "possessions": len(poss), "verification_mismatches": int(ver.mismatches.sum()), "scores": sc,
               "state_split_max_abs_diff": split_ok}
    (OUT / "build_summary.json").write_text(json.dumps(summary, indent=1, default=float), encoding="utf-8")
    return summary


def check_state_sums(tm: pd.DataFrame) -> float:
    worst = 0.0
    for c in COMPONENTS + ["minutes"]:
        d = (tm[[f"{c}_{s}" for s in STATES]].sum(axis=1) - tm[c]).abs().max()
        worst = max(worst, float(d))
    return worst


# ------------------------------------------------------------------- step 3: possession-adjusted defending
DEF_STATS = ["tackles_attempted", "interceptions", "clearances", "blocks", "ball_recoveries"]
MIN_MINUTES_MATCH = 45
MIN_MINUTES_SEASON = 900


def def_frame(tm: pd.DataFrame) -> pd.DataFrame:
    pm = pd.read_parquet(CLEAN / "player_tables" / "player_match.parquet",
                         columns=["season", "match_id", "player_id", "player_name", "team_id", "team", "position", "minutes"]
                         + DEF_STATS)
    pm = pm[pm.minutes > 0].copy()
    ps = tm.set_index(["match_id", "team_id"]).possession_share
    pm["own_possession_share"] = ps.reindex(pd.MultiIndex.from_arrays([pm.match_id, pm.team_id])).values
    pm["opp_possession_share"] = 1 - pm.own_possession_share
    pm["position_group"] = pm.position.map(POSITION_GROUP)
    return pm


def possession_correlations(pm: pd.DataFrame) -> pd.DataFrame:
    rows = []
    d = pm[(pm.minutes >= MIN_MINUTES_MATCH) & pm.position_group.notna()]
    for (g), e in d.groupby("position_group"):
        for c in DEF_STATS:
            p90 = e[c] / e.minutes * 90
            rows.append({"position_group": g, "stat": c, "player_matches": len(e),
                         "pearson_r": p90.corr(e.opp_possession_share),
                         "spearman_r": p90.corr(e.opp_possession_share, method="spearman")})
    return pd.DataFrame(rows)


def fit_adjustment(pm: pd.DataFrame, seasons=tuple(DEV)) -> pd.DataFrame:
    """Per position group and stat: Poisson rate per minute = exp(a + b * opponent possession share), fitted by
    maximum likelihood on the given (development) seasons only, minutes as exposure. Returns a, b."""
    from sklearn.linear_model import PoissonRegressor
    d = pm[pm.season.isin(seasons) & pm.position_group.notna() & pm.opp_possession_share.notna()]
    rows = []
    for g, e in d.groupby("position_group"):
        X = e[["opp_possession_share"]].values
        for c in DEF_STATS:
            m = PoissonRegressor(alpha=0.0, max_iter=1000, tol=1e-10).fit(X, (e[c] / e.minutes).values,
                                                                             sample_weight=e.minutes.values)
            rows.append({"position_group": g, "stat": c, "a": float(m.intercept_), "b": float(m.coef_[0]),
                         "player_matches": len(e), "fit_seasons": "+".join(sorted(set(e.season)))})
    return pd.DataFrame(rows)


def apply_adjustment(pm: pd.DataFrame, fit: pd.DataFrame, ref: float = 0.5) -> pd.DataFrame:
    """adjusted = raw * exp(-b * (opponent possession share - 0.5)): the count expected at 50% opponent possession.
    Raw columns are kept; adjusted columns are new (<stat>_adj)."""
    out = pm.copy()
    b = fit.set_index(["position_group", "stat"]).b
    for c in DEF_STATS:
        bc = out.position_group.map(lambda g: b.get((g, c), np.nan))
        out[f"{c}_adj"] = out[c] * np.exp(-bc * (out.opp_possession_share - ref))
        out[f"{c}_factor"] = np.exp(-bc * (out.opp_possession_share - ref))
    return out


def season_def(adj: pd.DataFrame) -> pd.DataFrame:
    a = adj
    main_group = (a.dropna(subset=["position_group"]).groupby(["season", "player_id", "team_id", "position_group"])
                  .minutes.sum().reset_index().sort_values("minutes").drop_duplicates(["season", "player_id", "team_id"], keep="last")
                  .set_index(["season", "player_id", "team_id"]).position_group)
    agg = {"player_name": ("player_name", "last"), "team": ("team", "last"), "minutes": ("minutes", "sum"),
           "matches": ("match_id", "nunique"), "mean_opp_possession_share": ("opp_possession_share", "mean")}
    for c in DEF_STATS:
        agg[c] = (c, "sum")
        agg[f"{c}_adj"] = (f"{c}_adj", "sum")
    s = a.groupby(["season", "player_id", "team_id"]).agg(**agg)
    s["position_group"] = main_group.reindex(s.index).values
    for c in DEF_STATS:
        s[f"{c}_p90"] = s[c] / s.minutes * 90
        s[f"{c}_adj_p90"] = s[f"{c}_adj"] / s.minutes * 90
    return s.reset_index()


def ranking_changes(ps: pd.DataFrame) -> pd.DataFrame:
    rows = []
    d = ps[(ps.minutes >= MIN_MINUTES_SEASON) & ps.position_group.notna() & ps.season.isin(DEV)]
    for (g), e in d.groupby("position_group"):
        for c in DEF_STATS:
            rch, sp, top = [], [], []
            for s, f in e.groupby("season"):
                if len(f) < 5:
                    continue
                r0 = f[f"{c}_p90"].rank(ascending=False, method="first")
                r1 = f[f"{c}_adj_p90"].rank(ascending=False, method="first")
                rch.append((r1 - r0).abs())
                sp.append(f[f"{c}_p90"].corr(f[f"{c}_adj_p90"], method="spearman"))
                k = min(10, len(f))
                top.append(len(set(r0[r0 <= k].index) & set(r1[r1 <= k].index)) / k)
            if not rch:
                continue
            ch = pd.concat(rch)
            rows.append({"position_group": g, "stat": c, "player_seasons": len(ch), "spearman_raw_vs_adj": np.mean(sp),
                         "mean_abs_rank_change": ch.mean(), "median_abs_rank_change": ch.median(),
                         "max_rank_change": int(ch.max()), "share_moved_5plus": float((ch >= 5).mean()),
                         "top10_overlap": np.mean(top)})
    return pd.DataFrame(rows)


def run_adjust(tm: pd.DataFrame) -> dict:
    version = data_version()
    pm = def_frame(tm)
    corr = possession_correlations(pm)
    fit = fit_adjustment(pm)
    adj = apply_adjustment(pm, fit)
    ps = season_def(adj)
    rk = ranking_changes(ps)
    for df in (adj, ps, fit, corr, rk):
        df.insert(0, "data_version", version)
        df.insert(0, "context_version", CONTEXT_VERSION)
    adj.to_parquet(OUT / "player_match_def_adjusted.parquet", index=False)
    ps.to_parquet(OUT / "player_season_def_adjusted.parquet", index=False)
    fit.to_csv(OUT / "def_adjustment_factors.csv", index=False)
    corr.to_csv(OUT / "def_possession_correlations.csv", index=False)
    rk.to_csv(OUT / "def_ranking_changes.csv", index=False)
    return {"corr": corr, "fit": fit, "ranks": rk}


def main() -> int:
    stage = sys.argv[1] if len(sys.argv) > 1 else "all"
    if stage in ("build", "all"):
        res = build_all()
        print(json.dumps(write_build(res), indent=1, default=float))
    if stage in ("adjust", "all"):
        tm = pd.read_parquet(OUT / "team_match_style.parquet")
        r = run_adjust(tm)
        print(r["corr"].round(3).to_string())
        print(r["ranks"].round(3).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
