"""Plain-language content for the app (app/content/plain_language.json), built by `python src/par.py step7`.

Metrics: every metric the app shows (positions v2 catalogue, risk profile, turnover danger, possession value, xG, team style,
PAR, ratings), each with a plain name, a one-sentence meaning, whether higher is good / bad / neutral, and the technical name.
Findings: the app's findings cards, the model and test list, and the PAR / diamonds findings, each with a one-sentence Scout
summary and an Analyst summary carrying the exact numbers (read from the stored result files, never typed in).
"""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAR = ROOT / "data" / "par"


def rj(p):
    return json.loads((ROOT / p).read_text(encoding="utf-8"))


# hand-written entries for model-based and technical metrics: key -> (plain name, meaning, direction)
CUSTOM = {
    "tackle_success": ("Tackle success", "Share of his tackle attempts that win the ball rather than leave him dribbled past.", "good"),
    "aerial_above_exp_p90": ("Headers won beyond expectations", "Aerial duels he wins per 90 beyond what an average player would win in the same duels (xDuel model).", "good"),
    "aerial_above_exp_per_duel": ("Header win rate beyond expectations", "How much more often he wins an aerial duel than an average player would in the same duel (xDuel model).", "good"),
    "ground_above_exp_p90": ("Ground duels won beyond expectations", "Ground duels he wins per 90 beyond what an average player would in the same duels (xDuel model).", "good"),
    "dribbled_past_above_exp_p90": ("Beaten more than expected", "How often per 90 he is dribbled past beyond what an average defender facing the same take-ons would be.", "bad"),
    "threat_removed_p90": ("Danger stopped", "Possession value his tackles, interceptions and clearances take away from the opponent's attack, per 90.", "good"),
    "attack_started_p90": ("Attacks started from defence", "Possession value his team gains straight after he wins the ball, per 90.", "good"),
    "pv_defending_p90": ("Defending value", "Total possession value of his defensive actions per 90.", "good"),
    "pcoe_per100": ("Pass completion above expected", "Passes completed per 100 beyond what the xPass model expects given how hard his passes were.", "good"),
    "pcoe_long_per100": ("Long-pass accuracy above expected", "Long passes completed per 100 beyond what the xPass model expects.", "good"),
    "gk_long_pcoe_per100": ("Keeper long-pass accuracy above expected", "The goalkeeper's long passes completed per 100 beyond what the xPass model expects.", "good"),
    "turnovers_p90": ("Ball losses", "How many times per 90 he loses the ball through a failed pass, take-on, miscontrol or being dispossessed.", "bad"),
    "pv_passing_p90": ("Passing value", "Possession value his passes add per 90: how much more likely his team is to score after them.", "good"),
    "pv_carrying_p90": ("Carrying value", "Possession value his carries with the ball add per 90.", "good"),
    "pv_shooting_p90": ("Shooting value", "Possession value of his shots per 90 (a shot's chance of scoring compared with the attack it ended).", "good"),
    "pv_dribbling_p90": ("Dribbling value", "Possession value his take-ons add per 90.", "good"),
    "xa_p90": ("Chances created (quality)", "Expected goals of the shots his passes set up, per 90 (non-penalty).", "good"),
    "sca_p90": ("Shot-creating actions", "Actions (passes, take-ons, fouls won) that lead directly to a shot, per 90.", "good"),
    "npxg_p90": ("Chance quality (shots)", "Expected goals of his non-penalty shots per 90: how good his chances were, not whether they went in.", "good"),
    "xg_per_shot": ("Average chance quality", "The average expected-goal value of his non-penalty shots.", "good"),
    "goals_minus_xg_p90": ("Finishing above expected", "Non-penalty goals minus expected goals per 90; noisy over one season.", "good"),
    "gk_psxg_p90": ("Shot quality faced on target", "Post-shot expected goals of the shots on target he faces per 90.", "neutral"),
    "gk_goals_prevented_p90": ("Goals saved beyond expectations", "Post-shot expected goals faced minus goals conceded per 90; noisy over one season.", "good"),
    "gk_goals_prevented_per_sot": ("Goals saved per 100 shots on target", "Goals he prevents beyond expectations per 100 shots on target faced; noisy over one season.", "good"),
    "gk_goals_prevented_model_p90": ("Goals saved (experimental model)", "Goals prevented per 90 using the PSxG model that was not kept; exploratory only.", "good"),
    "gk_save_pct_vs_exp": ("Save rate above expected", "His save percentage minus the save percentage expected from the shots he faced.", "good"),
    "gk_cross_claim_rate": ("Crosses claimed", "Share of crosses into his box that he catches or punches.", "good"),
    "gk_sweeper_outside_p90": ("Sweeping outside the box", "Defensive actions he makes outside his box per 90; describes style more than quality.", "neutral"),
    "gk_launch_share": ("Long kicking", "Share of his passes that are long balls; describes style.", "neutral"),
    "ball_winning_value_p90": ("Ball-winning value", "Possession value of his tackles, interceptions and recoveries per 90.", "good"),
    "ball_winning_value_padj": ("Ball-winning value (adjusted)", "Ball-winning value per 1,000 opponent touches, so players on teams that rarely defend are not penalised.", "good"),
    "set_piece_npxg_p90": ("Set-piece chance quality", "Expected goals of his shots from corners and other set pieces per 90.", "good"),
    "errors_shot_p90": ("Errors leading to a shot", "Mistakes per 90 that hand the opponent a shot.", "bad"),
    "errors_goal_p90": ("Errors leading to a goal", "Mistakes per 90 that lead straight to a goal against.", "bad"),
    "fouls_p90": ("Fouls committed", "Fouls he commits per 90.", "bad"),
    "dribbled_past_p90": ("Times beaten", "How often per 90 an opponent dribbles past him.", "bad"),
    "dribbled_past_per_takeon": ("Beaten per take-on faced", "Share of take-ons against him that get past him.", "bad"),
    "dribbled_past_padj": ("Times beaten (adjusted)", "Times dribbled past per 1,000 opponent touches.", "bad"),
    # risk profile (players page, scouting cards)
    "gains_p90": ("Value gained", "Possession value of his actions that helped his team, per 90.", "good"),
    "losses_p90": ("Value lost", "Size of the possession value his failed actions cost his team, per 90.", "bad"),
    "counters_conceded_p90": ("Counter-attacks conceded", "Opponent counter-attacks per 90 that start from his turnovers.", "bad"),
    "usage": ("Share of the ball", "Share of his team's on-ball actions that are his while he is on the pitch.", "neutral"),
    "value_per100_actions": ("Efficiency", "Possession value he adds per 100 on-ball actions.", "good"),
    "onoff_xgd_p90": ("Team xG difference with him on", "Team expected-goal difference per 90 with him on the pitch minus with him off.", "good"),
    "unusualness": ("Unusual profile", "How far his playing profile is from what every club asks of his role; higher = harder to predict at a new club (exploratory).", "neutral"),
    # turnover danger
    "above_xg_a_p90": ("Turnover danger (rest of possession)", "Opponent expected goals after his turnovers, in the rest of the opponent's possession, minus what was expected, per 90.", "bad"),
    "above_xg_b_p90": ("Turnover danger (next 15 seconds)", "Opponent expected goals in the 15 seconds after his turnovers minus what was expected, per 90.", "bad"),
    "gap_npxg_per100": ("Turnover cost missed by possession value", "Actual opponent xG after his turnovers minus what possession value already charged him, per 100 turnovers.", "bad"),
    # possession value / xG summaries
    "value_p90": ("Value added per 90", "Possession value (pv-v1.2) he adds per 90: how much his on-ball actions raise his team's chance of scoring and lower the opponent's.", "good"),
    "families_p90": ("Value by action type", "His value per 90 split into passing, carrying, dribbling, shooting, defending, set pieces and fouls.", "good"),
    "npxg_xa_p90": ("Goal threat (shots + chances made)", "Non-penalty expected goals plus expected assists per 90.", "good"),
    # team style
    "axis1": ("Keeps the ball vs goes direct", "Team style axis 1: higher = longer possessions and more passes, lower = long balls and quick transitions.", "neutral"),
    "axis2": ("Defensive height", "Team style axis 2: higher = presses and defends further up the pitch.", "neutral"),
    "axis3": ("Space conceded near goal", "Team style axis 3: higher = opponents receive the ball more often in the team's own third.", "bad"),
    "axis4": ("Left vs right attacks", "Team style axis 4: higher = more attacks down the left, lower = down the right.", "neutral"),
    "axis5": ("Verticality", "Team style axis 5: higher = moves the ball forward quickly once it has it.", "neutral"),
    "block_height_mix_m": ("Defensive line height", "Average height of the team's defensive block in metres from its own goal, adjusted for the mix of situations.", "neutral"),
    "press_height_m": ("Pressing height", "Average distance from its own goal at which the team wins or contests the ball, in metres.", "neutral"),
    "possession_share": ("Possession", "Share of the ball the team has.", "neutral"),
    "field_tilt": ("Field tilt", "Share of final-third touches in the match that belong to the team.", "good"),
    "log_ppda": ("Pressing intensity (PPDA)", "Opponent passes allowed per defensive action (log); lower = more intense pressing.", "neutral"),
    "directness": ("Directness", "How straight towards goal the team's possessions travel.", "neutral"),
    # PAR and ratings
    "PAR": ("Points above replacement", "League points the player's value is worth to his club over a fringe player of his position in the same minutes.", "good"),
    "PAA": ("Points above average", "League points the player's value is worth over an average regular of his position in the same minutes.", "good"),
    "PAR_per38": ("Points above replacement per season", "PAR scaled to 38 full matches, so part-time players can be compared.", "good"),
    "goal_contribution": ("Goal contribution", "His possession value turned into goals of expected goal difference.", "good"),
    "dependency": ("Reliance on one player", "Share of the club's positive PAR held by its most valuable player.", "neutral"),
    "positional_strength": ("Positional strength", "How many points per 38 matches a position group is worth compared with a league-average group.", "good"),
    "ovr": ("Overall rating (OVR)", "0-99 percentile of value added per 90 among regulars of his position that season.", "good"),
    "block_rating": ("Area rating", "Average percentile of the panel metrics in one area (e.g. Defending) among regulars of his position.", "good"),
    "diamond_score": ("Diamond score", "Forecast points above replacement per 38 matches from the shrinkage forecast (M0) of his value per 90.", "good"),
}


def _auto(key: str, label: str, direction: str) -> tuple:
    """Plain name and meaning for catalogue metrics not in CUSTOM, from the catalogue label."""
    base = re.sub(r"\s*\((?:xDuel|xg-v1\.2|pv-v1\.1)[^)]*\)", "", label)
    plain = base
    for a, b in ((" per 90", ""), (" per 1,000 opponent touches", " (adjusted)"), ("Aerials", "Headers"), ("aerials", "headers")):
        plain = plain.replace(a, b)
    plain = plain.strip()
    if "per 1,000 opponent touches" in label:
        meaning = f"{base.replace(' per 1,000 opponent touches', '')} per 1,000 opponent touches, so players whose team defends less are not penalised."
    elif label.endswith("per 90"):
        meaning = f"{base[:-len(' per 90')]} in an average 90 minutes on the pitch."
    elif "success" in label.lower() or "win %" in label.lower():
        meaning = f"{base.replace(' %', '')}: the share of his attempts that succeed."
    elif "%" in label:
        meaning = f"{base.replace(' %', '')}, as a percentage of the relevant actions."
    else:
        meaning = f"{base}."
    return plain[:1].upper() + plain[1:], meaning


def metrics() -> list:
    cat = rj("app/data/v2/positions_catalogue.json")["metrics"]
    out, seen = [], set()
    for k, m in cat.items():
        if k in CUSTOM:
            p, mean, d = CUSTOM[k]
        else:
            p, mean = _auto(k, m["label"], m["direction"])
            d = m["direction"]
        out.append({"key": k, "plain_name": p, "meaning": mean, "higher_is": d, "technical_name": m["label"], "source": "positions v2 catalogue"})
        seen.add(k)
    tech = {"gains_p90": "pv-v1.2 gains per 90 (risk profile)", "losses_p90": "pv-v1.2 losses per 90 (risk profile, size)",
            "counters_conceded_p90": "counters conceded per 90 after his turnovers (phases v1.5)", "usage": "usage: share of team on-ball actions while on",
            "value_per100_actions": "pv-v1.2 value per 100 on-ball actions", "onoff_xgd_p90": "on/off team npxG difference per 90",
            "unusualness": "mean profile distance to all clubs' same-role templates (system-fit v3, exploratory)",
            "above_xg_a_p90": "turnover danger: actual minus expected npxG, window a, per 90",
            "above_xg_b_p90": "turnover danger: actual minus expected npxG, window b (15 s), per 90",
            "gap_npxg_per100": "turnover danger: npxG within 10 actions minus pv-v1.2 P(concede), per 100 turnovers",
            "value_p90": "pv-v1.2 rating value per 90", "families_p90": "pv-v1.2 rating value per 90 by action family",
            "npxg_xa_p90": "npxG + xA per 90 (xg-v1.2)", "axis1": "style axis 1: possession vs direct (style-ratings-v1)",
            "axis2": "style axis 2: defensive height", "axis3": "style axis 3: space conceded deep", "axis4": "style axis 4: flank bias (left +)",
            "axis5": "style axis 5: verticality", "block_height_mix_m": "block_height_mix_m", "press_height_m": "press_height_m",
            "possession_share": "possession_share", "field_tilt": "field_tilt", "log_ppda": "log PPDA", "directness": "directness",
            "PAR": "(value/90 - replacement/90) x minutes/90 x k x b", "PAA": "(value/90 - average/90) x minutes/90 x k x b",
            "PAR_per38": "(value/90 - replacement/90) x 38 x k x b", "goal_contribution": "rating value total x k",
            "dependency": "top player's PAR / sum of positive PAR", "positional_strength": "(group value - league rate x minutes) x k x b x 38 / matches",
            "ovr": "percentile of pv-v1.2 value/90 within positions v2 group (>= 900 minutes)",
            "block_rating": "mean positions v2 percentile of a template block's metrics", "diamond_score": "(M0 forecast value/90 - replacement/90) x 38 x k x b"}
    for k, t in tech.items():
        if k in seen:
            continue
        p, mean, d = CUSTOM[k]
        out.append({"key": k, "plain_name": p, "meaning": mean, "higher_is": d, "technical_name": t, "source": "app"})
    for m in out:
        assert m["higher_is"] in ("good", "bad", "neutral"), m
        assert m["meaning"].endswith(".") and m["plain_name"], m
    return out


def f(x, n=3):
    return f"{x:+.{n}f}"


def findings(R: dict, verdict_words: dict) -> list:
    res = rj("app/data/results.json")
    mods = {m["id"]: m for m in rj("app/data/models.json")["models"]}
    mv = res["movers"]["results"]["primary"]
    ha, hb = res["v3"]["h_a"], res["v3"]["h_b"]
    rha = res["v3_robust"]["h_a"]
    rmse = {r["metric"]: r for r in res["style"]["test_rmse"]}
    ov = {r["metric"]: r for r in res["style"]["opponent_variance_share"]}
    out = []

    def add(fid, title, verdict, scout, analyst, source):
        out.append({"id": fid, "title": title, "verdict": verdict, "verdict_plain": next(w for k, w in verdict_words.items() if verdict.startswith(k)),
                    "scout": scout, "analyst": analyst, "source": source})

    add("style", "Style ratings work", mods["style"]["verdict"],
        "Our team-style ratings predict how a team will play next match better than simple averages.",
        "Held-out 2026-27 r1-10 RMSE, filter vs season mean: " + "; ".join(
            f"axis {i} {rmse[f'axis{i}']['filter']:.3f} vs {rmse[f'axis{i}']['season_mean']:.3f}" for i in range(1, 6)) + ".",
        "app/data/results.json style.test_rmse")
    add("opponent", "The opponent shapes style", "SUCCESS",
        "How high a team defends and how much space it gives near goal depend on the opponent as much as on the team itself.",
        "Opponent share of the style signal: " + "; ".join(f"axis {i} {ov[f'axis{i}']['opponent_share_of_a_plus_b']:.3f}" for i in range(1, 6)) + ".",
        "app/data/results.json style.opponent_variance_share")
    add("context", "Context doesn't help action models", "FAILURE",
        "Adding team context to the shot and pass models made no practical difference.",
        f"Test log loss xG {mods['xg']['summary']['test_log_loss']:.5f} vs {mods['xg']['summary']['context_variant_log_loss']:.5f} with context; "
        f"xPass {mods['xpass']['summary']['main_log_loss']:.5f} vs {mods['xpass']['summary']['context_log_loss']:.5f}.",
        "app/data/models.json")
    add("system", "No detectable system effect on value", "FAILURE",
        "We found no sign that a team's tactical system changes how much value a player adds.",
        "; ".join(f"{mods[k]['name']}: {mods[k]['verdict']} ({mods[k]['verdict_note']})" for k in ("sf_v1", "movers", "sf_v2_iv", "sf_v2_es")) + ".",
        "app/data/models.json")
    add("profiles", "Profiles move toward the role norm, not the new team", ha["verdict"] if "verdict" in ha else mods["sf_v3_a"]["verdict"],
        "After a move, a player's style drifts toward what his role usually looks like, not toward his new team.",
        f"Registered H-A: new-team blend minus unchanged profile distance {f(ha['full']['P3_minus_P1'], 4)}, 95% "
        f"[{f(ha['full']['P3_minus_P1_ci95'][0], 4)}, {f(ha['full']['P3_minus_P1_ci95'][1], 4)}] (n {ha['n']}); exploratory: new-team blend minus "
        f"league blend {f(rha['control']['full']['P3_minus_P3_league'], 4)}, 95% [{f(rha['control']['full']['P3_minus_P3_league_ci95'][0], 4)}, "
        f"{f(rha['control']['full']['P3_minus_P3_league_ci95'][1], 4)}].", "app/data/results.json v3.h_a, v3_robust.h_a")
    add("shrinkage", "Shrinkage had the lowest forecast error, but not significantly", mv["verdict"],
        "The best way we found to forecast a signing is his own record pulled toward his role's norm, but its edge was not proven.",
        "Mover test (n 52) RMSE: " + "; ".join(f"{k} {v:.4f}" for k, v in mv["rmse"].items()) +
        f"; M0 minus best baseline {f(mv['diff_vs_best'], 4)}, 95% [{f(mv['diff_ci95'][0], 4)}, {f(mv['diff_ci95'][1], 4)}].",
        "app/data/results.json movers.results.primary")
    add("risk", "Risk profiles: Bruno Fernandes vs Florian Wirtz", "DESCRIPTIVE",
        "Both lose the ball a lot; Bruno turns far more of his actions into value.",
        "Percentiles among same-role players are shown on the card (scouting cards, risk block).", "app/data/scouting.json")
    add("unusual", "Unusual players may be riskier signings", "EXPLORATORY",
        "Players with unusual profiles may do worse after a move; this is registered and awaits fresh data.",
        f"Registered H-B mismatch slope {f(hb['primary']['slope'], 4)}, 95% [{f(hb['primary']['slope_ci95'][0], 4)}, {f(hb['primary']['slope_ci95'][1], 4)}] "
        f"(rating value per 90 per unit of mismatch).", "app/data/results.json v3.h_b")
    for k, m in mods.items():
        add(f"model:{k}", m["name"], m["verdict"],
            {"SUCCESS": f"{m['name'].split(' (')[0]} passed its test on matches it had never seen.",
             "FAILURE": f"{m['name'].split(' (')[0]}: the effect we tested for did not show up clearly enough.",
             "NOT TESTABLE": f"{m['name'].split(' (')[0]}: the data could not answer this question.",
             "EXPLORATORY": f"{m['name'].split(' (')[0]}: early checks, not a formal test.",
             "DESCRIPTIVE": f"{m['name'].split(' (')[0]}: a description of the data, not a test."}[m["verdict"]],
            f"{m['verdict_note']}" + (f"; summary {json.dumps(m['summary'])}" if m.get("summary") else "") + ".", "app/data/models.json")
    # PAR findings
    s1, s2, s4, s6 = (json.loads((PAR / f"step{i}.json").read_text(encoding="utf-8")) for i in (1, 2, 4, 6))
    b, po = s1["primary_ols"], s1["sensitivity_poisson"]
    add("par_b", "A goal of difference is worth about 0.7 points", "DESCRIPTIVE",
        f"Each extra goal of goal difference was worth about {b['slope']:.2f} league points, less than the 'one point per goal' rule of thumb.",
        f"OLS points on GD (40 team-seasons): b = {b['slope']:.4f}, 95% [{b['ci95'][0]:.4f}, {b['ci95'][1]:.4f}], R^2 {b['r2_centered']:.3f}; "
        f"Poisson match-level marginal mean {po['mean']:.4f} (range {po['min']:.4f} to {po['max']:.4f}); league points per goal "
        f"{s1['rule_of_thumb']['pooled']['points_per_goal']:.4f}.", "data/par/step1.json")
    kn, ki = s2["no_intercept"], s2["with_intercept"]
    add("par_k_registered", "The pre-set value-to-goals conversion was unusable", "DESCRIPTIVE",
        "The pre-set way of turning possession value into goals did not work, because every team piles up positive value; we use a labelled fix.",
        f"k through the origin {kn['slope']:.4f}, 95% [{kn['ci95'][0]:.4f}, {kn['ci95'][1]:.4f}], uncentred R^2 {kn['r2_uncentered']:.3f}; "
        f"with intercept (amendment 1) {ki['slope']:.4f}, 95% [{ki['ci95'][0]:.4f}, {ki['ci95'][1]:.4f}], R^2 {ki['r2_centered']:.3f}.",
        "data/par/step2.json; config/par_diamonds_amendment1.json")
    for var in ("amended", "registered"):
        v = s4[var]
        vi, vii = v["validation_i_team"], v["validation_ii_stability"]
        tag = "" if var == "amended" else " (registered k)"
        add(f"par_team_{var}", f"Team PAR tracks the table{tag}", "DESCRIPTIVE",
            f"Clubs with more PAR finished higher (correlation {vi['pooled']['pearson_r']:.2f}), but PAR + 20 misses actual points by about "
            f"{vi['pooled']['mae']:.0f} on average.",
            "; ".join(f"{s}: r {x['pearson_r']:.3f}, MAE {x['mae']:.2f}, mean predicted {x['mean_pred']:.2f} vs actual {x['mean_actual']:.2f}"
                      for s, x in vi.items()) + ".", "data/par/step4.json")
        add(f"par_stability_{var}", f"PAR per 90 carries over between seasons{tag}", "DESCRIPTIVE",
            f"A player's PAR per 90 in one season moderately predicts the next (r {vii['pearson_r']:.2f}).",
            f"Pearson r {vii['pearson_r']:.4f}, 95% [{vii['ci95'][0]:.4f}, {vii['ci95'][1]:.4f}], Spearman {vii['spearman']:.4f}, n {vii['n']}.",
            "data/par/step4.json")
    rc = s6["retro_check"]
    d, nd = rc["diamonds"], rc["non_diamonds"]
    add("diamonds_retro", "Did last season's diamonds shine?", "DESCRIPTIVE",
        f"Of the 2024-25 diamonds who played regularly in 2025-26, {d['top20']} of {d['n_900_next']} were in their position's top 20%, "
        f"against {nd['top20']} of {nd['n_900_next']} other eligible players.",
        f"Diamonds {d['share']:.3f} (Wilson 95% [{d['ci95'][0]:.3f}, {d['ci95'][1]:.3f}]); non-diamonds {nd['share']:.3f} "
        f"([{nd['ci95'][0]:.3f}, {nd['ci95'][1]:.3f}]); difference {rc['difference']['value']:+.3f}, Newcombe 95% "
        f"[{rc['difference']['ci95_newcombe'][0]:+.3f}, {rc['difference']['ci95_newcombe'][1]:+.3f}].", "data/par/step6.json")
    return out


def build(R: dict) -> dict:
    vw = R["step7_ratings_language"]["verdict_words"]
    sc = R["step7_ratings_language"]["scout_summaries"]
    return {"version": "plain-language-v1", "settings": "config/par_diamonds.json (+ amendment 1)",
            "verdict_words": vw, "metrics": metrics(), "findings": findings(R, vw),
            "scout_templates": sc["templates_in_order_first_match_wins"], "scout_risk_clause": sc["risk_clause"],
            "scout_risk_phrases": sc["risk_phrases"]}
