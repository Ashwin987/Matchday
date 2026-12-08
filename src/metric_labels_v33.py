"""App v3.3: one plain-English label map for every metric key in the position relevance matrix (used and noisy, every group).

    python src/metric_labels_v33.py      writes app/content/metric_labels.json

The frozen catalogues (data/positions/catalogue.json, data/positions_v2_1/catalogue.json) are NOT edited; this file is the single map the
app uses for metric names (app/v33.py label()). Each entry: label (with its unit), unit (per90 | pct | per100 | ratio | score),
category (the "All measures" group) and meaning (one line; from the app's plain-language file where it has one).
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "app" / "content" / "metric_labels.json"

# key: (label, unit, category)
L = {
    # ball-winning
    "tackles_won_p90": ("Tackles won per 90", "per90", "Ball-winning"),
    "tackles_won_padj": ("Tackles won per 90 (adjusted for possession)", "per90", "Ball-winning"),
    "interceptions_p90": ("Interceptions per 90", "per90", "Ball-winning"),
    "interceptions_padj": ("Interceptions per 90 (adjusted for possession)", "per90", "Ball-winning"),
    "interceptions_own_half_p90": ("Interceptions in own half per 90", "per90", "Ball-winning"),
    "recoveries_p90": ("Ball recoveries per 90", "per90", "Ball-winning"),
    "recoveries_padj": ("Ball recoveries per 90 (adjusted for possession)", "per90", "Ball-winning"),
    "recoveries_own_p90": ("Recoveries in own third per 90", "per90", "Ball-winning"),
    "recoveries_mid_p90": ("Recoveries in middle third per 90", "per90", "Ball-winning"),
    "recoveries_final_p90": ("Recoveries in final third per 90", "per90", "Ball-winning"),
    "high_regains_p90": ("High regains (won back in the final third) per 90", "per90", "Ball-winning"),
    "high_regains_padj": ("High regains per 90 (adjusted for possession)", "per90", "Ball-winning"),
    "ball_winning_value_p90": ("Value of balls won per 90", "per90", "Ball-winning"),
    "ground_above_exp_p90": ("Ground duels won above expected per 90", "per90", "Ball-winning"),
    "dribbled_past_p90": ("Times dribbled past per 90", "per90", "Ball-winning"),
    "dribbled_past_above_exp_p90": ("Times dribbled past above expected per 90", "per90", "Ball-winning"),
    "threat_removed_p90": ("Danger stopped per 90", "per90", "Ball-winning"),
    "pv_defending_p90": ("Defending value per 90", "per90", "Ball-winning"),
    "fouls_p90": ("Fouls committed per 90", "per90", "Ball-winning"),
    # aerial & box defending
    "aerials_won_p90": ("Headers won per 90", "per90", "Aerial & box defending"),
    "aerial_win_pct": ("Headers won (%)", "pct", "Aerial & box defending"),
    "aerial_above_exp_p90": ("Headers won above expected per 90", "per90", "Aerial & box defending"),
    "aerial_above_exp_per_duel": ("Header win rate above expected (points per 100 duels)", "per100", "Aerial & box defending"),
    "aerials_own_box_won_p90": ("Headers won in own box per 90", "per90", "Aerial & box defending"),
    "clearances_p90": ("Clearances per 90", "per90", "Aerial & box defending"),
    "clearances_padj": ("Clearances per 90 (adjusted for possession)", "per90", "Aerial & box defending"),
    "clearances_own_box_p90": ("Clearances in own box per 90", "per90", "Aerial & box defending"),
    "headed_clearance_share": ("Clearances made with the head (%)", "pct", "Aerial & box defending"),
    "shots_blocked_p90": ("Shots blocked per 90", "per90", "Aerial & box defending"),
    "xg_blocked_p90": ("Expected goals blocked per 90", "per90", "Aerial & box defending"),
    "def_actions_own_box_p90": ("Defensive actions in own box per 90", "per90", "Aerial & box defending"),
    "def_actions_own_box_padj": ("Defensive actions in own box per 90 (adjusted for possession)", "per90", "Aerial & box defending"),
    # progression
    "prog_passes_p90": ("Progressive passes per 90", "per90", "Progression"),
    "prog_carries_p90": ("Progressive carries per 90", "per90", "Progression"),
    "passes_final_third_p90": ("Passes into the final third per 90", "per90", "Progression"),
    "pcoe_per100": ("Pass completion above expected (per 100 passes)", "per100", "Progression"),
    "pcoe_long_per100": ("Long-pass completion above expected (per 100 long passes)", "per100", "Progression"),
    "pv_passing_p90": ("Passing value per 90", "per90", "Progression"),
    "pv_carrying_p90": ("Carrying value per 90", "per90", "Progression"),
    "gains_p90": ("Value gained per 90", "per90", "Progression"),
    "turnovers_p90": ("Ball losses per 90", "per90", "Progression"),
    # creation
    "xa_p90": ("Expected assists per 90", "per90", "Creation"),
    "key_passes_open_p90": ("Open-play key passes per 90", "per90", "Creation"),
    "key_passes_setpiece_p90": ("Set-piece key passes per 90", "per90", "Creation"),
    "sca_p90": ("Shot-creating actions per 90", "per90", "Creation"),
    "crosses_p90": ("Crosses per 90", "per90", "Creation"),
    "passes_into_box_p90": ("Passes into the box per 90", "per90", "Creation"),
    # shooting
    "npxg_p90": ("Non-penalty expected goals per 90", "per90", "Shooting"),
    "np_shots_p90": ("Non-penalty shots per 90", "per90", "Shooting"),
    "xg_per_shot": ("Expected goals per shot", "ratio", "Shooting"),
    "goals_minus_xg_p90": ("Goals above expected per 90", "per90", "Shooting"),
    "pv_shooting_p90": ("Shooting value per 90", "per90", "Shooting"),
    "box_touches_p90": ("Touches in the opponent box per 90", "per90", "Shooting"),
    "set_piece_npxg_p90": ("Set-piece expected goals per 90", "per90", "Shooting"),
    "aerials_opp_box_won_p90": ("Headers won in the opponent box per 90", "per90", "Shooting"),
    # dribbling
    "take_ons_p90": ("Take-ons attempted per 90", "per90", "Dribbling"),
    "take_on_success": ("Take-ons completed (%)", "pct", "Dribbling"),
    "pv_dribbling_p90": ("Dribbling value per 90", "per90", "Dribbling"),
    # goalkeeping
    "gk_goals_prevented_p90": ("Goals prevented per 90", "per90", "Goalkeeping"),
    "gk_goals_prevented_per_sot": ("Goals prevented per 100 shots on target", "per100", "Goalkeeping"),
    "gk_goals_prevented_model_p90": ("Goals prevented per 90 (experimental model)", "per90", "Goalkeeping"),
    "gk_goals_prevented_v2model_p90": ("Goals prevented per 90 (shot-quality model v2)", "per90", "Goalkeeping"),
    "gk_save_pct_vs_exp": ("Save rate above expected (%)", "pct", "Goalkeeping"),
    "gk_psxg_p90": ("Shot quality faced on target per 90", "per90", "Goalkeeping"),
    "gk_sot_faced_p90": ("Shots on target faced per 90", "per90", "Goalkeeping"),
    "gk_cross_claim_rate": ("Crosses claimed (%)", "pct", "Goalkeeping"),
    "gk_claims_punches_p90": ("Claims and punches per 90", "per90", "Goalkeeping"),
    "gk_sweeper_outside_p90": ("Actions outside the box per 90", "per90", "Goalkeeping"),
    "gk_long_pcoe_per100": ("Long-pass completion above expected (per 100 long passes)", "per100", "Goalkeeping"),
    "gk_launch_share": ("Passes kicked long (%)", "pct", "Goalkeeping"),
    "gk_prog_passes_p90": ("Progressive passes per 90", "per90", "Goalkeeping"),
    # risks (by role in the group; listed here with their natural home)
    "errors_shot_p90": ("Errors leading to a shot per 90", "per90", "Risks"),
    "errors_goal_p90": ("Errors leading to a goal per 90", "per90", "Risks"),
    "losses_size_p90": ("Value lost per 90", "per90", "Risks"),
    "turnover_cost_p90": ("Turnover cost per 90", "per90", "Risks"),
    "turnover_cost_per100": ("Turnover cost per 100 touches", "per100", "Risks"),
    "turnover_cost_own_third_p90": ("Turnover cost in own third per 90", "per90", "Risks"),
    "turnover_cost_own_half_p90": ("Turnover cost in own half per 90", "per90", "Risks"),
    "turnover_cost_mid_third_p90": ("Turnover cost in middle third per 90", "per90", "Risks"),
    "promising_ended_p90": ("Promising attacks ended by his loss per 90", "per90", "Risks"),
    "promising_above_exp_p90": ("Promising attacks ended above expected per 90", "per90", "Risks"),
    "unusualness": ("Unusual profile (distance from the typical player of his position)", "score", "Context"),
}

EXTRA_MEANING = {
    "aerial_win_pct": "share of his aerial duels he wins",
    "gains_p90": "value his successful actions add to his team's chance of scoring, per 90",
    "losses_size_p90": "value his failed actions cost his team, per 90",
    "turnover_cost_p90": "the danger his lost balls hand the opponent (expected goals conceded), per 90",
    "turnover_cost_per100": "the danger his lost balls hand the opponent, per 100 touches",
    "turnover_cost_own_third_p90": "the danger of balls he loses in his own third",
    "turnover_cost_own_half_p90": "the danger of balls he loses in his own half",
    "turnover_cost_mid_third_p90": "the danger of balls he loses in the middle third",
    "promising_ended_p90": "attacks that reached a dangerous area and ended with his lost ball or failed action",
    "promising_above_exp_p90": "promising attacks he ended, compared with what his situations would predict",
    "gk_claims_punches_p90": "crosses he catches or punches away",
    "interceptions_own_half_p90": "passes he cuts out in his own half",
    "set_piece_npxg_p90": "quality of the chances he gets from set pieces",
    "key_passes_open_p90": "passes that set up a shot in open play",
    "key_passes_setpiece_p90": "corners and free kicks that set up a shot",
    "ball_winning_value_p90": "value of the possessions he wins back",
    "high_regains_padj": "balls he wins back in the final third, adjusted for how much his team has the ball",
    "clearances_own_box_p90": "clearances from inside his own box",
    "aerials_own_box_won_p90": "headers he wins inside his own box",
    "def_actions_own_box_p90": "tackles, interceptions, clearances and blocks inside his own box",
    "def_actions_own_box_padj": "defensive actions inside his own box, adjusted for possession",
    "gk_goals_prevented_v2model_p90": "goals he kept out beyond what the shots on target were worth (newer shot model)",
    "unusualness": "how far his mix of actions is from the typical player of his position",
}


def main():
    lang = {m["key"]: m for m in json.loads((ROOT / "app" / "content" / "plain_language_v3.json").read_text(encoding="utf-8"))["metrics"]}
    rel = json.loads((ROOT / "app" / "data" / "positions_v31" / "relevance_final.json").read_text(encoding="utf-8"))
    keys = sorted({m for g in rel["groups"].values() for m in list(g["used"]) + list(g["noisy"])} | {m for v in rel["card_attributes"].values() for m in v})
    missing = [k for k in keys if k not in L]
    if missing:
        raise SystemExit(f"no label for: {missing}")
    out = {}
    for k in keys:
        lab, unit, cat = L[k]
        mean = EXTRA_MEANING.get(k) or lang.get(k, {}).get("meaning") or ""
        out[k] = {"label": lab, "unit": unit, "category": cat, "meaning": mean.rstrip(".")}
    body = {"note": "App v3.3 single label map (src/metric_labels_v33.py); every metric key in app/data/positions_v31/relevance_final.json",
            "categories": ["Ball-winning", "Aerial & box defending", "Progression", "Creation", "Shooting", "Dribbling", "Goalkeeping", "Risks", "Context"],
            "metrics": out}
    OUT.write_text(json.dumps(body, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(f"{len(out)} labels -> {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
