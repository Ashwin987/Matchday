"""Writes config/position_relevance.json: what matters for each position (football relevance, direction, role, reason) and the rule that
turns it into the final matrix after the data check. Written and committed BEFORE any data check (item 9.0 of app v3.1).

Run:  python src/position_relevance_config.py
"""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GROUPS = ["GK", "CB", "FB", "DM/CM", "AM", "W", "ST"]
NOUN = {"GK": "goalkeeper", "CB": "centre-back", "FB": "full-back", "DM/CM": "central midfielder", "AM": "attacking midfielder", "W": "winger",
        "ST": "striker"}

# ------------------------------------------------------------------------------------------------ metric catalogue
# positions v2.1 catalogue (data/positions_v2_1/catalogue.json, 83 metrics + 3 model-based) plus the risk/context metrics used elsewhere in the app
# and the new position-fair turnover cost (item 9.1). Base reason: why the number matters in football terms (one line).
WHY = {
    "tackles_won_p90": "winning the ball back in a challenge",
    "tackle_success": "how often his tackles beat the dribbler (noisy share)",
    "interceptions_p90": "reading passes and cutting them out",
    "interceptions_padj": "interceptions adjusted for how much the opponent has the ball",
    "tackles_won_padj": "tackles won adjusted for how much the opponent has the ball",
    "recoveries_p90": "picking up loose balls, the base of regaining possession",
    "recoveries_padj": "recoveries adjusted for how much the opponent has the ball",
    "recoveries_own_p90": "mopping up loose balls near his own goal",
    "recoveries_mid_p90": "regaining loose balls in midfield",
    "recoveries_final_p90": "regaining the ball high up the pitch",
    "high_regains_p90": "winning the ball in the final third, close to goal",
    "shots_blocked_p90": "putting his body in front of shots",
    "xg_blocked_p90": "how much shot danger his blocks removed",
    "clearances_p90": "getting the ball out of danger",
    "clearances_padj": "clearances adjusted for how much the opponent has the ball",
    "headed_clearance_share": "how many of his clearances are headers (style)",
    "aerials_won_p90": "winning headers",
    "aerial_win_pct": "share of headers won",
    "aerial_win_pct_own_box": "share of headers won in his own box",
    "aerials_opp_box_won_p90": "winning headers in the opponent box (set pieces, crosses)",
    "aerial_above_exp_p90": "winning more headers than the situations predict",
    "aerial_above_exp_per_duel": "winning more headers than the situations predict, per duel",
    "ground_above_exp_p90": "winning more ground duels than the situations predict",
    "dribbled_past_p90": "how often a dribbler gets past him",
    "dribbled_past_above_exp_p90": "dribbled past more than the situations predict",
    "fouls_p90": "fouls conceded (discipline, free kicks given away)",
    "errors_shot_p90": "mistakes that hand the opponent a shot",
    "errors_goal_p90": "mistakes that hand the opponent a goal (very rare)",
    "threat_removed_p90": "danger his defensive actions take away",
    "attack_started_p90": "attacks his defensive actions start",
    "pv_defending_p90": "total value of his defending (possession value)",
    "prog_passes_p90": "passes that move the ball well forward",
    "prog_carries_p90": "running with the ball well forward",
    "passes_final_third_p90": "getting the ball into the final third",
    "passes_into_box_p90": "passes into the penalty box",
    "pcoe_per100": "completing passes harder than average (passing vs expected)",
    "pcoe_long_per100": "completing long passes harder than average",
    "turnovers_p90": "raw count of balls lost (depends on how much he has the ball and where; context only)",
    "pv_passing_p90": "value his passing adds (possession value)",
    "pv_carrying_p90": "value his carrying adds (possession value)",
    "xa_p90": "quality of the chances he sets up (expected assists)",
    "key_passes_p90": "passes that lead to a shot",
    "sca_p90": "actions that lead to a shot (shot-creating actions)",
    "crosses_p90": "delivery from wide",
    "npxg_p90": "quality of his own chances, penalties excluded",
    "np_shots_p90": "how often he shoots, penalties excluded",
    "xg_per_shot": "average quality of his chances",
    "goals_minus_xg_p90": "finishing above or below his chances (very noisy over one season)",
    "box_touches_p90": "getting on the ball in the opponent box",
    "take_ons_p90": "trying to beat a player",
    "take_on_success": "share of take-ons that beat the player",
    "pv_shooting_p90": "value of his shooting (possession value)",
    "pv_dribbling_p90": "value of his dribbling (possession value)",
    "gk_sot_faced_p90": "how many shots on target he faces (team context)",
    "gk_psxg_p90": "how dangerous the shots he faces are (team context)",
    "gk_goals_prevented_p90": "goals saved beyond what the shots predicted (noisy over one season)",
    "gk_goals_prevented_per_sot": "goals saved beyond expectation per shot on target (noisy over one season)",
    "gk_goals_prevented_model_p90": "goals prevented from a model that was not kept",
    "gk_save_pct_vs_exp": "save percentage above expected (the same numbers as goals prevented per shot on target)",
    "gk_cross_claim_rate": "coming for crosses and claiming or punching them",
    "gk_sweeper_outside_p90": "leaving his box to clear danger behind the defence",
    "gk_long_pcoe_per100": "completing long distribution harder than average",
    "gk_launch_share": "how often he kicks long (style, depends on the team)",
    "gk_prog_passes_p90": "distribution that moves the ball well forward",
    "interceptions_own_half_p90": "cutting out passes in his own half",
    "interceptions_own_half_padj": "own-half interceptions adjusted for opponent possession",
    "clearances_own_box_p90": "clearing the ball from his own box",
    "clearances_own_box_padj": "own-box clearances adjusted for opponent possession",
    "recoveries_own_padj": "own-third recoveries adjusted for opponent possession",
    "def_actions_own_box_p90": "defending in his own box (tackles, interceptions, clearances, blocks)",
    "def_actions_own_box_padj": "own-box defending adjusted for opponent possession",
    "dribbled_past_per_takeon": "share of take-ons against him that beat him",
    "dribbled_past_padj": "dribbled past, adjusted for opponent possession",
    "aerials_own_box_won_p90": "winning headers in his own box",
    "aerials_own_box_won_padj": "own-box headers won adjusted for opponent possession",
    "ball_winning_value_p90": "value of his ball winning (tackles, interceptions, recoveries)",
    "ball_winning_value_padj": "ball-winning value adjusted for opponent possession",
    "high_regains_padj": "high regains adjusted for opponent possession",
    "set_piece_npxg_p90": "chance quality from set pieces",
    "gk_claims_punches_p90": "crosses claimed or punched",
    "set_piece_shots_p90": "shots from set pieces",
    "key_passes_open_p90": "open-play passes that lead to a shot",
    "key_passes_setpiece_p90": "set-piece deliveries that lead to a shot (depends on who takes them)",
    "aerial_above_exp_v2model_p90": "headers won above expected (newer duel model, test pending)",
    "ground_above_exp_v2model_p90": "ground duels won above expected (newer duel model, test pending)",
    "gk_goals_prevented_v2model_p90": "goals prevented from the newer shot model (test pending)",
    # added for app v3.1
    "turnover_cost_p90": "how much danger his lost balls hand the opponent, by where and how he loses it (expected non-penalty xG conceded per 90)",
    "turnover_cost_per100": "danger from his lost balls per 100 touches (fair to players who see a lot of the ball)",
    "turnover_cost_own_third_p90": "danger from balls he loses in his own third",
    "turnover_cost_own_half_p90": "danger from balls he loses in his own half",
    "turnover_cost_mid_third_p90": "danger from balls he loses in the middle third",
    "promising_ended_p90": "promising attacks that end on his lost ball or failed action",
    "promising_above_exp_p90": "promising attacks he ends, compared with what his situations predict",
    "gains_p90": "value his successful actions add (possession value gained)",
    "losses_size_p90": "value lost on his failed actions",
    "counters_conceded_p90": "counter-attacks after his turnovers",
    "unusualness": "how unusual his profile is (harder to predict at a new club)",
}
NEW_METRICS = {  # label, unit, source
    "turnover_cost_p90": ("Turnover cost per 90", "expected npxG conceded per 90", "data/turnover_danger (baseline expectation, window a)"),
    "turnover_cost_per100": ("Turnover cost per 100 touches", "expected npxG conceded per 100 touches", "data/turnover_danger + touches"),
    "turnover_cost_own_third_p90": ("Turnover cost in own third per 90", "expected npxG conceded per 90", "data/turnover_danger"),
    "turnover_cost_own_half_p90": ("Turnover cost in own half per 90", "expected npxG conceded per 90", "data/turnover_danger"),
    "turnover_cost_mid_third_p90": ("Turnover cost in middle third per 90", "expected npxG conceded per 90", "data/turnover_danger"),
    "promising_ended_p90": ("Promising attacks ended per 90", "per 90", "data/promising/player_season.parquet ended_p90"),
    "promising_above_exp_p90": ("Promising attacks ended vs expected per 90", "per 90", "data/promising/player_season.parquet above_p90"),
    "gains_p90": ("Value gained per 90", "pv-v1.2 per 90", "PAR ratings gains_p90"),
    "losses_size_p90": ("Value lost on failed actions per 90", "pv-v1.2 per 90", "PAR ratings losses_size_p90"),
    "counters_conceded_p90": ("Counters conceded after his turnovers per 90", "per 90", "PAR ratings counters_conceded_p90"),
    "unusualness": ("Unusual profile", "distance", "PAR ratings unusualness"),
}

TURNOVER_COST = ["turnover_cost_p90", "turnover_cost_per100", "turnover_cost_own_third_p90", "turnover_cost_own_half_p90",
                 "turnover_cost_mid_third_p90"]
PV_PARTS = ["pv_passing_p90", "pv_carrying_p90", "pv_shooting_p90", "pv_dribbling_p90", "pv_defending_p90", "threat_removed_p90",
            "attack_started_p90", "ball_winning_value_p90", "ball_winning_value_padj"]

# ------------------------------------------------------------------------------------------------ the table (start: the task's table)
# role: strength | risk | context ; anything not listed here for a group is NOT relevant for that group.
T = {
    "GK": {
        "strength": ["gk_goals_prevented_p90", "gk_goals_prevented_per_sot", "gk_cross_claim_rate", "gk_claims_punches_p90", "gk_sweeper_outside_p90",
                     "gk_long_pcoe_per100", "gk_prog_passes_p90", "passes_final_third_p90", "gk_save_pct_vs_exp"],
        "risk": ["errors_shot_p90", "errors_goal_p90", "turnover_cost_p90", "turnover_cost_per100"],
        "context": ["gk_sot_faced_p90", "gk_psxg_p90", "gk_launch_share", "gk_goals_prevented_model_p90", "gk_goals_prevented_v2model_p90"],
        "not": {"turnovers_p90": "a goalkeeper's raw ball losses are mostly long kicks contested by design; turnover cost measures the danger instead",
                "xa_p90": "goalkeepers do not set up chances", "npxg_p90": "goalkeepers do not shoot", "take_ons_p90": "goalkeepers do not dribble past players",
                "take_on_success": "goalkeepers do not dribble past players"},
    },
    "CB": {
        "strength": ["aerials_won_p90", "aerial_win_pct", "aerial_above_exp_p90", "aerial_above_exp_per_duel", "interceptions_p90", "interceptions_padj",
                     "interceptions_own_half_p90", "clearances_p90", "clearances_padj", "clearances_own_box_p90", "shots_blocked_p90", "xg_blocked_p90",
                     "tackles_won_p90", "tackles_won_padj", "def_actions_own_box_p90", "def_actions_own_box_padj", "aerials_own_box_won_p90",
                     "prog_passes_p90", "passes_final_third_p90", "aerials_opp_box_won_p90", "set_piece_npxg_p90", "pcoe_long_per100",
                     "recoveries_p90", "ground_above_exp_p90", "pv_passing_p90", "pv_defending_p90", "threat_removed_p90", "ball_winning_value_p90"],
        "risk": ["errors_shot_p90", "errors_goal_p90", "turnover_cost_own_third_p90", "dribbled_past_p90", "dribbled_past_above_exp_p90"],
        "context": ["turnovers_p90", "turnover_cost_p90", "fouls_p90", "headed_clearance_share", "pcoe_per100", "recoveries_own_p90", "gains_p90",
                    "losses_size_p90", "unusualness"],
        "not": {"take_ons_p90": "centre-backs are not asked to beat players", "take_on_success": "centre-backs are not asked to beat players",
                "xa_p90": "chance creation is not a centre-back's job", "npxg_p90": "open-play shooting is not a centre-back's job (set-piece threat is listed separately)",
                "np_shots_p90": "open-play shooting is not a centre-back's job", "promising_ended_p90": "centre-backs are rarely involved in promising attacks",
                "promising_above_exp_p90": "centre-backs are rarely involved in promising attacks"},
    },
    "FB": {
        "strength": ["recoveries_p90", "recoveries_padj", "aerials_won_p90", "aerial_above_exp_p90", "prog_carries_p90", "prog_passes_p90",
                     "passes_final_third_p90", "crosses_p90", "xa_p90", "sca_p90", "key_passes_open_p90", "passes_into_box_p90", "box_touches_p90",
                     "tackles_won_p90", "interceptions_p90", "ground_above_exp_p90", "pv_passing_p90", "pv_carrying_p90", "gains_p90"],
        "risk": ["dribbled_past_p90", "dribbled_past_above_exp_p90", "turnover_cost_own_half_p90", "errors_shot_p90"],
        "context": ["npxg_p90", "turnovers_p90", "turnover_cost_p90", "turnover_cost_per100", "fouls_p90", "clearances_p90", "def_actions_own_box_p90",
                    "take_ons_p90", "promising_ended_p90", "promising_above_exp_p90", "losses_size_p90", "unusualness"],
        "not": {},
    },
    "DM/CM": {
        "strength": ["recoveries_p90", "recoveries_padj", "recoveries_mid_p90", "interceptions_p90", "interceptions_padj", "tackles_won_p90",
                     "tackles_won_padj", "prog_passes_p90", "prog_carries_p90", "pcoe_per100", "pcoe_long_per100", "sca_p90", "passes_into_box_p90",
                     "passes_final_third_p90", "high_regains_p90", "ground_above_exp_p90", "pv_passing_p90", "pv_carrying_p90", "ball_winning_value_p90",
                     "xa_p90", "key_passes_open_p90", "gains_p90"],
        "risk": ["turnover_cost_mid_third_p90", "turnover_cost_own_third_p90", "errors_shot_p90", "dribbled_past_p90"],
        "context": ["aerials_won_p90", "aerial_win_pct", "turnovers_p90", "turnover_cost_p90", "turnover_cost_per100", "fouls_p90", "npxg_p90",
                    "promising_ended_p90", "promising_above_exp_p90", "losses_size_p90", "unusualness"],
        "not": {},
    },
    "AM": {
        "strength": ["xa_p90", "key_passes_open_p90", "sca_p90", "npxg_p90", "np_shots_p90", "box_touches_p90", "prog_carries_p90", "take_ons_p90",
                     "take_on_success", "high_regains_p90", "high_regains_padj", "passes_into_box_p90", "passes_final_third_p90", "pv_passing_p90",
                     "pv_carrying_p90", "pv_dribbling_p90", "pv_shooting_p90", "recoveries_final_p90", "gains_p90"],
        "risk": ["promising_above_exp_p90", "turnover_cost_p90", "turnover_cost_per100"],
        "context": ["promising_ended_p90", "turnovers_p90", "goals_minus_xg_p90", "xg_per_shot", "fouls_p90", "key_passes_setpiece_p90",
                    "losses_size_p90", "unusualness"],
        "not": {"clearances_p90": "clearing the ball is not an attacking midfielder's job", "aerials_won_p90": "headers are not an attacking midfielder's job"},
    },
    "W": {
        "strength": ["xa_p90", "sca_p90", "npxg_p90", "np_shots_p90", "take_ons_p90", "take_on_success", "prog_carries_p90", "crosses_p90",
                     "box_touches_p90", "high_regains_p90", "high_regains_padj", "key_passes_open_p90", "passes_into_box_p90", "pv_carrying_p90",
                     "pv_dribbling_p90", "pv_shooting_p90", "pv_passing_p90", "recoveries_final_p90", "ball_winning_value_p90", "gains_p90"],
        "risk": ["promising_above_exp_p90", "turnover_cost_p90", "turnover_cost_per100"],
        "context": ["promising_ended_p90", "turnovers_p90", "goals_minus_xg_p90", "xg_per_shot", "tackles_won_p90", "fouls_p90", "prog_passes_p90",
                    "key_passes_setpiece_p90", "losses_size_p90", "unusualness"],
        "not": {"clearances_p90": "clearing the ball is not a winger's job"},
    },
    "ST": {
        "strength": ["npxg_p90", "np_shots_p90", "xg_per_shot", "box_touches_p90", "aerials_opp_box_won_p90", "sca_p90", "pcoe_per100",
                     "high_regains_p90", "high_regains_padj", "pv_shooting_p90", "aerials_won_p90", "aerial_above_exp_per_duel", "xa_p90",
                     "key_passes_open_p90", "set_piece_npxg_p90", "recoveries_final_p90", "gains_p90"],
        "risk": ["promising_above_exp_p90"],
        "context": ["goals_minus_xg_p90", "promising_ended_p90", "turnovers_p90", "turnover_cost_p90", "take_ons_p90", "fouls_p90", "losses_size_p90",
                    "unusualness"],
        "not": {"tackles_won_p90": "tackling is not a striker's job (pressing is measured by high regains)",
                "prog_passes_p90": "a striker's passing is judged by link-up (passing vs expected), not progression"},
    },
}

DIRECTION = {"good": "higher is good", "bad": "higher is bad", "neutral": "neutral"}
BAD = {"dribbled_past_p90", "dribbled_past_above_exp_p90", "dribbled_past_per_takeon", "dribbled_past_padj", "fouls_p90", "errors_shot_p90",
       "errors_goal_p90", "turnovers_p90", "losses_size_p90", "counters_conceded_p90", "promising_ended_p90", "promising_above_exp_p90",
       *TURNOVER_COST}
NEUTRAL = {"recoveries_own_p90", "clearances_p90", "clearances_padj", "headed_clearance_share", "crosses_p90", "take_ons_p90", "gk_sot_faced_p90",
           "gk_psxg_p90", "gk_launch_share", "clearances_own_box_p90", "clearances_own_box_padj", "recoveries_own_padj", "def_actions_own_box_p90",
           "def_actions_own_box_padj", "key_passes_setpiece_p90", "unusualness", "goals_minus_xg_p90"}
# per-group direction overrides: for these groups the job makes "more" good
DIR_OVERRIDE = {("CB", "clearances_p90"): "good", ("CB", "clearances_padj"): "good", ("CB", "clearances_own_box_p90"): "good",
                ("CB", "def_actions_own_box_p90"): "good", ("CB", "def_actions_own_box_padj"): "good", ("FB", "crosses_p90"): "good",
                ("W", "crosses_p90"): "good", ("AM", "take_ons_p90"): "good", ("W", "take_ons_p90"): "good", ("GK", "gk_sweeper_outside_p90"): "good"}

ROLE_LEAD = {"strength": "Strength for a {n}: ", "risk": "Risk for a {n}: ", "context": "Context for a {n}: "}


def catalogue() -> list:
    cat = json.loads((ROOT / "data" / "positions_v2_1" / "catalogue.json").read_text(encoding="utf-8"))
    return list(cat["metrics"]) + list(cat["model_based"]) + [m for m in NEW_METRICS if m not in cat["metrics"]]


def direction(g, m):
    if (g, m) in DIR_OVERRIDE:
        return DIRECTION[DIR_OVERRIDE[(g, m)]]
    return DIRECTION["bad" if m in BAD else "neutral" if m in NEUTRAL else "good"]


def matrix() -> dict:
    out = {}
    cat = catalogue()
    missing = [m for m in cat if m not in WHY]
    assert not missing, missing
    for g in GROUPS:
        t = T[g]
        listed = {m: role for role in ("strength", "risk", "context") for m in t[role]}
        bad = [m for m in listed if m not in cat] + [m for m in t["not"] if m not in cat]
        assert not bad, (g, bad)
        dup = [m for m in t["not"] if m in listed]
        assert not dup, (g, dup)
        out[g] = {}
        for m in cat:
            if m in listed:
                role = listed[m]
                out[g][m] = {"relevant": True, "direction": direction(g, m), "role": role,
                             "reason": ROLE_LEAD[role].format(n=NOUN[g]) + WHY[m] + "."}
            else:
                why = t["not"].get(m) or f"not part of how a {NOUN[g]} is judged here ({WHY[m]})"
                out[g][m] = {"relevant": False, "direction": direction(g, m), "role": None, "reason": "Not relevant: " + why + "."}
    return out


RULES = {
    "name": "What matters for each position v1 (position relevance)",
    "written": "2026-12-07",
    "status": "written and committed BEFORE any data check of the relevance matrix (app v3.1 item 9.0)",
    "groups": GROUPS,
    "group_rule": "a player's group is his positions v2 primary group: the group with the most minutes in his latest season (as the club-value rule)",
    "catalogue": "positions v2.1 catalogue (data/positions_v2_1/catalogue.json: metrics + model_based) plus the metrics in 'new_metrics'",
    "new_metrics": {k: {"label": v[0], "unit": v[1], "source": v[2]} for k, v in NEW_METRICS.items()},
    "fields": {"relevant": "football relevance for the group (yes/no)", "direction": "higher is good / higher is bad / neutral",
               "role": "strength / risk / context (null when not relevant)", "reason": "one-line football reason"},
    "turnover_cost": {
        "definition": "per player-season: the sum over his counted outfield turnovers (data/turnover_danger/turnovers.parquet counted = True) of the turnover-danger expectation of non-penalty xG conceded in window a (predictions exp_xg_a: the kept rule's choice, the 18-zone x type baseline, i.e. by location and type); 2024-25 and 2025-26 out-of-fold, 2026-27 rounds 1-10 descriptive",
        "per_90": "sum / his minutes x 90 (minutes = PAR v2 unit minutes; a player with several clubs in a season: per club unit, turnovers matched by team_id)",
        "per_100_touches": "sum / his touches (events with is_touch in data/clean/events_all.parquet, same matches) x 100",
        "zones": "own third / middle third / own half by the turnover location (third column; own half = x < 52.5 m in the turnover team's attacking frame)",
        "percentiles": "within the group's peers (PAR v2 peer units, >= 900 minutes) of the same season, as every other percentile in the app",
        "replaces": "the raw turnover count in risk flags, Scout summaries and stories; the raw count stays in Analyst view as context"},
    "data_check": {
        "sample": "development seasons 2024-25 and 2025-26",
        "reliability": "split-half reliability: alternate matches per player-season (sorted by date), players >= 1,800 minutes, Pearson r of the halves corrected by Spearman-Brown (2r / (1 + r), r > 0) - the positions v2 method; catalogue metrics read from data/positions_v2_1/reliability.csv, new metrics computed the same way (seed 20701, 1,000 bootstrap resamples for the 90% interval of r)",
        "spread": "between-player spread: IQR / |median| over peer units (>= 900 minutes) of the group; reported, not part of the rule",
        "association": "Spearman correlation with PAR per 90 (PAR / minutes x 90, PAR v2) within the group over peer units, 95% percentile bootstrap interval (2,000 resamples, seed 20702); reported, not part of the rule"},
    "final_rule": {
        "used": "a metric is USED for a group only if it is football-relevant for the group AND its reliability >= 0.4",
        "exception": "GK goals prevented (gk_goals_prevented_p90, gk_goals_prevented_per_sot) is always used, always shown with its 90% range and the label 'noisy over one season'",
        "noisy": "relevant but reliability < 0.4 or not estimable: listed under 'more metrics' with a 'noisy' badge; never used for strengths, flags, stories or card attributes",
        "not_relevant": "not shown for the group",
        "threshold": 0.4},
    "apply": {
        "risk_profile": "a player's risks come only from his group's USED risk metrics: percentile within group peers of the same season (higher = riskier for 'higher is bad' metrics)",
        "flag_from_pct": 85,
        "scout_summaries": "the PAR v2 Scout summary rules re-run with (i) block ratings from the group's USED strength metrics only (good: percentile, bad: 100 - percentile; neutral metrics are not rated), (ii) the turnover test ('secure', 'high-risk creator') on the group's USED turnover-cost risk metric instead of the raw turnover count (skipped for groups with none), (iii) the 'Watch:' clause from the group's USED risk metrics only (highest percentile >= 85)",
        "card_attributes": "the group's top 4 USED strength metrics, ordered by |Spearman association with PAR per 90| (largest first), skipping a metric whose |Pearson r| with one already chosen is > 0.85 (redundancy, as positions v2); the player's percentile in each",
        "transfer_room_tags": "risk tags from the group's USED risk metrics with percentile >= 85; otherwise 'No big risk flag'",
        "highlight_default": "unchanged: defenders = ball wins, goalkeepers = saves, others = value"},
    "stories": {
        "risk_reward": "highest-PAR 2025-26 player (PAR v2) whose group's USED risk metrics include a turnover-cost metric or promising attacks ended, excluding centre-backs and goalkeepers, with turnover cost per 90 percentile >= 85 AND value gained per 90 percentile >= 90 (both within group peers, 2025-26)",
        "club_dependency": "the 2025-26 club with the highest share of its positive PAR carried by its top player (PAR v2)",
        "transfer_room": "the top hidden gem (2025-26, v2 rule); once market values exist (app/data/market/bargains.json), the top bargain instead"},
}


def canon(o) -> str:
    return json.dumps(o, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def main():
    rules = {**RULES, "matrix": matrix()}
    doc = {"rules": rules, "settings_sha256": hashlib.sha256(canon(rules).encode("utf-8")).hexdigest()}
    p = ROOT / "config" / "position_relevance.json"
    p.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    n = {g: {r: sum(1 for v in rules["matrix"][g].values() if v["role"] == r) for r in ("strength", "risk", "context")} for g in GROUPS}
    print(p, doc["settings_sha256"], n)


if __name__ == "__main__":
    main()
