"""Model Results page content (app v3.1 item 6): one card per model + a metrics glossary -> app/content/model_results_v31.json.

    python src/model_results.py

Every number is read from a saved output, configuration or model card through the technical report's provenance reader
(src/report/core.py Prov); the file stores each number's source and field, and tests/test_app_v31.py re-reads them. No number is typed here.
"""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "report"))
from core import Prov  # noqa: E402

OUT = ROOT / "app" / "content" / "model_results_v31.json"
WORD = {"SUCCESS": "Proven", "FAILURE": "Not proven", "NOT TESTABLE": "Couldn't test", "EXPLORATORY": "Early sign", "DESCRIPTIVE": "Description"}
NOUN = {"GK": "goalkeeper", "CB": "centre-back", "FB": "full-back", "DM/CM": "central midfielder", "AM": "attacking midfielder", "W": "winger",
        "ST": "striker"}
UM = "data/positions/unit_metrics_v31.parquet"


class Card:
    def __init__(self, P, cid, title, report, verdict):
        self.P, self.d = P, {"id": cid, "title": title, "report_href": f"/report#{report}", "verdict": verdict, "verdict_plain": WORD[verdict],
                            "sections": {}}

    def sec(self, key, scout, analyst=None):
        self.d["sections"][key] = {"scout": scout, "analyst": analyst or scout}
        return self


def t(n):
    return n.text


def example(P, metric, group, season="2025-26", worst=False):
    """the 2025-26 peer with the highest (or, for a risk, highest) value of a metric in a group where it is used; name and numbers read."""
    U = pd.read_parquet(ROOT / UM)
    d = U[(U.season == season) & (U.group == group) & U.peer & U[metric].notna()].sort_values(metric, ascending=False)
    r = d.iloc[0]
    sel = f"@season={season}&player_id={int(r.player_id)}&team_id={int(r.team_id)}"
    return {"name": P.v(UM, "player_name" + sel, "s"), "team": P.v(UM, "team" + sel, "s"), "value": P.v(UM, metric + sel, ".2f"),
            "pct": P.v(UM, f"{metric}_pct" + sel, ".0f"), "noun": NOUN[group]}


def build():
    P = Prov()
    v = P.v
    M = "app/data/models.json"
    mods = {m["id"]: i for i, m in enumerate(P.load(M)["models"])}
    mv = lambda mid, f, fmt=".3f": v(M, f"models/{mods[mid]}/{f}", fmt)  # noqa: E731
    verdict = lambda mid: P.load(M)["models"][mods[mid]]["verdict"]  # noqa: E731
    cards = []
    nmov = lambda: t(v("app/data/club_value/amendment2/value.json", "mover_check/n", "int"))  # noqa: E731

    # 1 xG
    c = Card(P, "xg", "Expected goals (xG)", "xg", verdict("xg"))
    e = example(P, "npxg_p90", "ST")
    ll, base, auc = mv("xg", "summary/test_log_loss", ".3f"), mv("xg", "summary/baseline_distance_angle_log_loss", ".3f"), mv("xg", "summary/test_auc", ".2f")
    goals, xs = v("data/model/final_results.json", "test/goals", "int"), v("data/model/final_results.json", "test/xg_sum", ".1f")
    c.sec("what", f"The chance that a shot is scored, from where and how it was taken. For a striker it separates good chances from good finishing: "
                  f"{t(e['name'])} ({t(e['team'])}) had the most expected goals per 90 among strikers in 2025-26 ({t(e['value'])}, penalties excluded).",
          f"P(goal | shot features) for non-penalty shots. Example: {t(e['name'])}, npxG per 90 {t(e['value'])} (percentile {t(e['pct'])} among "
          f"2025-26 strikers with 900+ minutes).")
    c.sec("how", "Distance and angle to goal, body part, situation, assist type and the build-up before the shot; never who shot or what happened after.",
          "Logistic regression with natural cubic splines for distance and visible angle plus categorical features (body part, situation, assist "
          "type, possession and previous-event features). Equation: P(G=1|x) = σ(β0 + Σ f_j(x_j)). Current model: "
          f"{t(v('config/xg_model.json', 'current', 's'))}.")
    c.sec("why", "Simpler than a black box and easy to check; more complex versions were tried and kept only if they beat it every time.",
          f"Alternatives: gradient boosting, interactions, isotonic and Platt calibration. Keep rule: better log loss in every development fold and "
          f"calibration within tolerance. Decision recorded: “{t(v('data/model/xg_v1.2/dev_results.json', 'reason', 's'))}”")
    c.sec("well", f"On matches it never saw (2026-27 rounds 1-10) it predicted better than a distance-and-angle model; {t(goals)} goals were scored "
                  f"against {t(xs)} expected.",
          f"Test log loss {t(ll)} vs {t(base)} for the distance + angle baseline (lower is better); AUC {t(auc)} (0.5 = guessing, 1 = perfect). "
          f"Goals {t(goals)} vs xG sum {t(xs)}.")
    c.sec("trust", f"Verdict: {WORD[c.d['verdict']]}. Tested once on new matches.", f"{c.d['verdict']}: scored once on held-out 2026-27 rounds 1-10.")
    c.sec("limits", "It over-predicts the very best chances; penalties get a flat rate; no defender or keeper positions are recorded.")
    cards.append(c)

    # 2 xPass / PCOE
    c = Card(P, "xpass", "Expected pass completion (xPass) and passing vs expected (PCOE)", "xpass", verdict("xpass"))
    e = example(P, "pcoe_per100", "DM/CM")
    c.sec("what", f"How likely a pass is to be completed; PCOE = completed passes above that expectation. It credits midfielders who complete hard "
                  f"passes: {t(e['name'])} ({t(e['team'])}) led 2025-26 central midfielders ({t(e['value'])} per 100 passes).",
          f"P(completion | pass start, end, type, pressure proxies); PCOE per 100 = 100 × (completed − Σ xPass) / passes. Example {t(e['name'])} "
          f"{t(e['value'])} (percentile {t(e['pct'])}).")
    c.sec("how", "Where the pass starts and ends, its length, direction and type (cross, through ball, long ball, header).",
          "Gradient-boosted classifier on start/end location, length, angle, direction, pass type and body part; calibrated; compared with pass-type "
          "and start-zone rate baselines.")
    c.sec("why", "A pass-type average ignores how hard the pass was; the model adds location and length.",
          "Alternatives: pass-type rate, start zone + pass type, a team-context variant. Team context added nothing, so the main model was kept.")
    c.sec("well", "On new matches it predicted completions much better than the pass-type averages.",
          f"Test log loss {t(mv('xpass', 'summary/main_log_loss', '.3f'))} vs {t(mv('xpass', 'summary/baseline_pass_type_log_loss', '.3f'))} "
          f"(pass-type rate; lower is better); AUC {t(v('data/model/xpass_v1/final_results.json', 'test/main/auc', '.2f'))}; "
          f"{t(v('data/model/xpass_v1/final_results.json', 'n_test_passes', ',.0f'))} test passes.")
    c.sec("trust", f"Verdict: {WORD[c.d['verdict']]}.", f"{c.d['verdict']}: held-out 2026-27 rounds 1-10, scored once.")
    c.sec("limits", "No pressure or receiver position in event data; PCOE rewards risky completed passes but not the danger of the failed ones.")
    cards.append(c)

    # 3 possession value
    c = Card(P, "pv", "Possession value (v1 → v1.1 → v1.2)", "pv", verdict("pv"))
    e = example(P, "pv_passing_p90", "AM")
    c.sec("what", f"How much each action changes a team's chance of scoring and of conceding soon. It is the base of every player's value: "
                  f"{t(e['name'])} ({t(e['team'])}) added the most passing value per 90 among attacking midfielders in 2025-26.",
          f"Δ[P(score in next 10 actions) − P(concede in next 10 actions)] per action (VAEP-style). Example {t(e['name'])} passing value per 90 "
          f"{t(e['value'])}.")
    c.sec("how", "Two models estimate, before and after each action, the chance of a goal for and against; the difference is the action's value.",
          "Gradient-boosted classifiers for P(scores) and P(concedes) on the game state of the last actions; value = ΔP_score − ΔP_concede. v1.1 "
          "fixed restarts and dead balls; v1.2 changed the penalty baseline (penalties no longer credit the taker for winning them).")
    c.sec("why", "Counts like passes or tackles miss what the action did; xT-style grids miss the context.",
          "Alternatives: an xT grid and a location-only model, both beaten on the test matches. Versions were changed only for documented errors.")
    sc = "results/scores/"
    c.sec("well", "On new matches it predicted goals better than the grid and location-only baselines.",
          f"Test log loss (scores) {t(v('data/model/pv_v1/test_scored.json', sc + 'pv-v1/log_loss', '.4f'))} vs xT grid "
          f"{t(v('data/model/pv_v1/test_scored.json', sc + 'xT grid baseline/log_loss', '.4f'))} and location-only "
          f"{t(v('data/model/pv_v1/test_scored.json', sc + 'location-only/log_loss', '.4f'))}; "
          f"{t(v('data/model/pv_v1/test_scored.json', sc + 'actions', ',.0f'))} test actions.")
    c.sec("trust", f"Verdict for v1: {WORD[c.d['verdict']]}. v1.1 and v1.2 corrections are documented and their test is waiting for new matches.",
          f"{c.d['verdict']} (pv-v1, scored once); pv-v1.2 changed {t(v('data/model/pv_v1_2/report.json', 'n_player_seasons_changed', 'int'))} player-seasons.")
    c.sec("limits", "On-ball actions only: positioning, pressing without the ball and decoys are invisible.")
    cards.append(c)

    # 4 PSxG and xDuel
    c = Card(P, "psxg_xduel", "Post-shot xG (PSxG) and duel model (xDuel)", "xduel", "EXPLORATORY")
    R = "data/positions_v2/cv_results.json"
    e = example(P, "gk_goals_prevented_p90", "GK")
    c.sec("what", f"PSxG: how likely a shot on target is to go in, used to judge goalkeepers (goals prevented). xDuel: the chance of winning a duel, used "
                  f"to judge headers above expected. {t(e['name'])} ({t(e['team'])}) prevented the most goals per 90 among 2025-26 keepers "
                  f"({t(e['value'])}), a number that is noisy over one season.",
          f"PSxG = P(goal | shot on target, placement); goals prevented = PSxG faced − goals conceded. Example {t(e['name'])} {t(e['value'])} per 90.")
    c.sec("how", "Shot placement and type for PSxG; location and duel type for xDuel.", "Gradient-boosted classifiers, 5-fold match-grouped CV, calibrated.")
    c.sec("why", "Raw save percentage and aerial win share ignore how hard the shots and duels were.",
          "Keep rule: better log loss than the baseline in all folds and calibration within tolerance; all three passed. The fresh-data test has not run, "
          "so panels use the baselines.")
    c.sec("well", "Each model predicted better than its simple baseline in every fold.",
          f"Pooled log loss PSxG {t(v(R, 'results/PSxG_v2/pooled/logloss_model', '.3f'))} vs baseline {t(v(R, 'results/PSxG_v2/pooled/logloss_baseline', '.3f'))}; "
          f"aerial xDuel {t(v(R, 'results/xDuel_aerial_v2/pooled/logloss_model', '.3f'))} vs {t(v(R, 'results/xDuel_aerial_v2/pooled/logloss_baseline', '.3f'))} "
          f"(lower is better); {t(v(R, 'results/PSxG_v2/n', ',.0f'))} shots on target.")
    c.sec("trust", "Early sign: validated in cross-validation, test waiting for new matches.", f"Status: {t(v(R, 'results/PSxG_v2/status', 's'))}.")
    c.sec("limits", "No keeper position or defender positions; goals prevented swings a lot within one season.")
    cards.append(c)

    # 5 style ratings
    c = Card(P, "style", "Team style ratings", "style", verdict("style"))
    c.sec("what", "Five scores that describe how a team plays (for example how directly it attacks and how high it presses), updated match by match.",
          "Five factor axes from team style descriptors, tracked with a state-space filter (pre-match ratings) that adjusts for opponent and game state.")
    c.sec("how", "Each match's style numbers are combined into five axes; a filter carries the rating from match to match.",
          "Factor analysis of descriptors, Kalman-type filter with opponent and game-state terms.")
    c.sec("why", "A season average lags; a filter reacts but does not overreact.", "Compared with season mean, last-5 mean, league mean and versions without the opponent or game-state terms.")
    c.sec("well", "On new matches the filter predicted every axis better than season, last-five and league averages.",
          f"Axis 1 RMSE {t(mv('style', 'summary/axis_rmse/axis1/filter', '.3f'))} vs season mean {t(mv('style', 'summary/axis_rmse/axis1/season_mean', '.3f'))} "
          f"and last-5 mean {t(mv('style', 'summary/axis_rmse/axis1/last5_mean', '.3f'))} (lower is better).")
    c.sec("trust", f"Verdict: {WORD[c.d['verdict']]}.", f"{c.d['verdict']}, scored once on 2026-27 rounds 1-10.")
    c.sec("limits", "Describes style from on-ball events; off-ball shape and pressing distances are not recorded.")
    cards.append(c)

    # 6 roles
    c = Card(P, "roles", "Roles", "roles", verdict("roles"))
    c.sec("what", "Groups of players who do similar jobs (where they receive, carry and defend), used to describe a player's job at another club.",
          f"Gaussian mixture on NMF zone profiles; selection rule: “{t(v('data/roles/select.json', 'rule', 's'))}”.")
    c.sec("how", "Each player's actions are mapped to pitch zones; similar maps form a role.",
          f"{t(v('data/roles/select.json', 'dims', 'int'))} dimensions after NMF and PCA; {t(v('data/roles/select.json', 'units_dev', 'int'))} development player-seasons.")
    c.sec("why", "Positions on a team sheet hide very different jobs.", "Chosen for stability under bootstrap resampling (adjusted Rand index), not for prediction.")
    c.sec("well", "Roles are stable when the data are resampled.", "Validated by bootstrap ARI; no outcome is predicted.")
    c.sec("trust", "Description: not a prediction, so no proven/not proven test.", "DESCRIPTIVE.")
    c.sec("limits", "Built from on-ball and defensive actions only; a player's role can change with the manager.")
    cards.append(c)

    # 7 positions and OVR
    c = Card(P, "positions", "Positions and the 0-99 rating (OVR)", "positions", "DESCRIPTIVE")
    mm = v("data/positions_v2/settings.json", "min_peer_minutes", ",.0f")
    c.sec("what", "Each player's position group (from where he played most) and a 0-99 rating: his value per 90 as a percentile of regulars in "
                  "his group, with a likely range.",
          f"Group = positions v2 (most minutes); OVR = percentile of value per 90 among group peers with ≥ {t(mm)} minutes, with a 90% range from bootstrap draws.")
    c.sec("how", "Minutes by formation slot decide the group; value per 90 decides the rating.", "pv-v1.2 value per 90; percentile against same-season peers (2026-27 against 2025-26).")
    c.sec("why", "Comparing a striker with a centre-back on the same scale is unfair; within-group ranks are comparable.", "Alternatives: raw value per 90 (not comparable across positions).")
    c.sec("well", "Ratings follow value; the range shows how sure we are.", "No external target; the range comes from bootstrap draws of value per 90.")
    c.sec("trust", "Description.", "DESCRIPTIVE.")
    c.sec("limits", "Players who switch positions get the group where they played most; a short season gives a wide range.")
    cards.append(c)

    # 8 what matters for each position
    c = Card(P, "relevance", "What matters for each position", "relevance", "DESCRIPTIVE")
    RS = "data/positions/summary.json"
    c.sec("what", "For each position, which measures are strengths, which are risks and which are only context; a player is only judged on "
                  "the ones that matter for his position and repeat reliably.",
          f"Football relevance (written first, config/position_relevance.json) × data check (split-half reliability ≥ "
          f"{t(P.rx('config/position_relevance.json', 'rules/final_rule/used', r'reliability >= ([0-9.]+)', fmt='.1f'))}) = used; relevant but "
          "unreliable = noisy (Analyst view only).")
    c.sec("how", "We wrote the football table first, then checked each measure: does it repeat from one half of the season to the other?",
          "Reliability: alternate matches, Spearman-Brown, long-minute players only; spread (IQR / median) and Spearman association with points "
          "above replacement per 90 are reported, not used in the rule.")
    c.sec("why", "A centre-back's take-ons or a goalkeeper's turnovers say little about him; unreliable numbers mislead.",
          "Alternatives: every measure for every player (the earlier app), or a purely data-driven selection; the rule combines football reasons with a reliability floor.")
    c.sec("well", f"Turnover cost ranks players differently from the raw turnover count (rank correlation {t(v(RS, 'rank_correlation_turnover_cost_vs_count/all_peers', '.2f'))}).",
          f"Spearman between turnover cost per 90 and turnovers per 90: {t(v(RS, 'rank_correlation_turnover_cost_vs_count/all_peers', '.3f'))} "
          f"({t(v(RS, 'rank_correlation_turnover_cost_vs_count/n', 'int'))} development player-seasons). Scout summaries that changed: "
          f"{t(v(RS, 'scout_summaries/changed', 'int'))} of {t(v(RS, 'scout_summaries/n', 'int'))}.")
    c.sec("trust", "Description: the table is a rule, not a test.", "DESCRIPTIVE; config hash in config/position_relevance.json.")
    c.sec("limits", "Reliability is measured on two seasons; some relevant measures (errors, rare events) cannot be estimated and stay 'noisy'.")
    c.d["matrix"] = True
    cards.append(c)

    # 9 risk profile and turnover cost
    c = Card(P, "risk", "Risk profile and turnover cost", "risk", "DESCRIPTIVE")
    e = example(P, "turnover_cost_mid_third_p90", "DM/CM")
    c.sec("what", f"Turnover cost = how much danger a player's lost balls hand the opponent, by where and how he loses the ball. It replaces the "
                  f"raw turnover count in flags: {t(e['name'])} ({t(e['team'])}) had the highest midfield turnover cost among 2025-26 central midfielders.",
          f"Σ over his turnovers of the expected non-penalty xG conceded in the opponent's next possession (turnover-danger expectation), per 90 "
          f"and per 100 touches, by zone. Example {t(e['name'])} {t(e['value'])} per 90 in the middle third.")
    c.sec("how", "Each lost ball gets the average danger of lost balls of that type in that zone; we add them up.", "Zone × turnover-type baseline (the kept rule's choice for xG after turnovers).")
    c.sec("why", "Players who see a lot of the ball lose it more; what matters is where and how.", "Alternatives: raw turnovers per 90 (kept as Analyst context), value lost on failed actions.")
    c.sec("well", "It is reliable enough to use for most outfield positions (see the position table).", "Reliability per group in the 'What matters' card; ranks differ from the raw count.")
    c.sec("trust", "Description.", "DESCRIPTIVE.")
    c.sec("limits", "It uses the average danger of a zone and type, not what actually happened after each turnover; goalkeepers' long kicks are not counted.")
    cards.append(c)

    # 10 turnover danger
    c = Card(P, "turnover_danger", "Turnover danger", "risk", "DESCRIPTIVE")
    TD = "data/turnover_danger/cv_decision.json"
    c.sec("what", "The chance the opponent gets a shot after a team loses the ball, and how good that shot is likely to be.",
          "P(opponent shot in their next possession | turnover) and expected npxG, by location, type, phase, game state and both teams' styles.")
    c.sec("how", "Learned from every turnover in two seasons.", "Calibrated gradient boosting vs an 18-zone × type baseline; 5 match-grouped folds.")
    c.sec("why", "Location and type explain most of the danger; the model is kept only where it wins every fold.",
          f"Keep rule: better in all folds and calibration within tolerance. Shots: {t(v(TD, 'decision/shot_a/used', 's'))}; xG: {t(v(TD, 'decision/xg_a/used', 's'))}.")
    c.sec("well", "The shot model beat the baseline in every fold; for expected goals the simple baseline was kept.",
          f"Shot log loss {t(v(TD, 'decision/shot_a/pooled_model', '.4f'))} vs {t(v(TD, 'decision/shot_a/pooled_baseline', '.4f'))}; xG model better in "
          f"{t(v(TD, 'decision/xg_a/folds_model_better', 'int'))} folds, not all (not kept).")
    c.sec("trust", "Description.", "DESCRIPTIVE (no pre-registered test).")
    c.sec("limits", "Off-ball positions at the moment of the turnover are unknown.")
    cards.append(c)

    # 11 transitions
    c = Card(P, "transitions", "Transitions after turnovers", "transitions", "DESCRIPTIVE")
    TS = "data/transitions/summary.json"
    c.sec("what", "What happens in the seconds after a team loses the ball: does it win it back, does the opponent reach the final third or the box?",
          "Outcome rates after turnovers vs expected from the turnover spot, per player and per team (rest defence).")
    c.sec("how", "Each turnover's outcome is compared with what turnovers like it usually lead to.", "Calibrated classifiers per outcome; above expected = actual − expected.")
    c.sec("why", "Team shape after losing the ball matters, but most of it is invisible in event data.", "Model kept per outcome only if it beat the baseline in every fold.")
    c.sec("well", "Team rest-defence numbers are moderately stable; player numbers mostly are not.",
          f"Player split-half r for reaching the final third: {t(v(TS, 'units/player_reliability/final_third/r', '.2f'))}; regains within 5 s: "
          f"{t(v(TS, 'units/player_reliability/regain5/r', '.2f'))} (below 0.4: Analyst only).")
    c.sec("trust", "Description.", "DESCRIPTIVE.")
    c.sec("limits", t(v(TS, "off_ball_note", "s")))
    cards.append(c)

    # 12 promising attacks ended
    c = Card(P, "promising", "Promising attacks ended", "promising", "DESCRIPTIVE")
    PC = "data/promising/cv_decision.json"
    e = example(P, "promising_above_exp_p90", "W")
    c.sec("what", f"Attacks that reached a dangerous moment and then ended on this player's lost ball or failed action, compared with what his "
                  f"situations predict. A risk for wingers and strikers: {t(e['name'])} ({t(e['team'])}) ended the most above expectation among 2025-26 wingers.",
          f"Possessions with P(scores) ≥ {t(v(PC, 'decision/threshold', '.2f'))} ended by him without a shot, minus the model's expectation, per 90. "
          f"Example {t(e['name'])} {t(e['value'])}.")
    c.sec("how", "A model says how often an attack like this ends badly; we compare the player with it.", "Calibrated gradient boosting vs a baseline, 5 match-grouped folds.")
    c.sec("why", "Attackers in dangerous areas lose the ball more; the expectation makes the comparison fair.", f"Kept: {t(v(PC, 'decision/used', 's'))} (better in every fold).")
    c.sec("well", "The model beat the baseline in every fold.",
          f"Log loss {t(v(PC, 'decision/pooled_model', '.3f'))} vs {t(v(PC, 'decision/pooled_baseline', '.3f'))}; "
          f"{t(v(PC, 'decision/n', ',.0f'))} involvements.")
    c.sec("trust", "Description; reliable enough to use only where the position table says so.", "DESCRIPTIVE.")
    c.sec("limits", "A failed final pass can still be the right choice; teammates' runs are not recorded.")
    cards.append(c)

    # 13 transfer forecast M0
    c = Card(P, "m0", "The transfer forecast (M0)", "movers", verdict("movers"))
    c.sec("what", "What a player's value per 90 will be next season, pulled toward his position's average when he has played little.",
          "M0: shrinkage forecast of next-season value per 90 from previous seasons (weights by minutes), the same at every club.")
    c.sec("how", "His recent seasons, weighted by minutes, blended with the position average.", "Empirical-Bayes shrinkage; compared with baselines B1-B3 on movers.")
    c.sec("why", "Simple, honest about uncertainty, and the system-fit tests found nothing to add.", "Kept because no system-fit design beat it.")
    c.sec("well", f"On {nmov()} players who changed club it was the most accurate, though not by a proven margin.",
          f"RMSE M0 {t(mv('movers', 'summary/rmse/M0 (kept)', '.4f'))} vs best baseline {t(mv('movers', 'summary/rmse/B3', '.4f'))} (lower is better).")
    c.sec("trust", f"Verdict of the mover test: {WORD[c.d['verdict']]} (the system did not add accuracy).", f"{c.d['verdict']}: {t(mv('movers', 'verdict_note', 's'))}.")
    c.sec("limits", f"Goalkeepers have no forecast; one league only; {nmov()} movers.")
    cards.append(c)

    # 14 system fit
    c = Card(P, "system_fit", "System-fit models (v1, mover test, v2, v3 and robustness)", "sf1", "FAILURE")
    c.sec("what", "Does the team's system change how much value a player adds? Four pre-registered designs said no; v3 found that a player's profile "
                  "moves toward his new team's and mismatch costs a little value, but not specifically for the new team.",
          f"v1: {t(mv('sf_v1', 'verdict', 's'))}; movers: {t(mv('movers', 'verdict', 's'))}; v2 IV: {t(mv('sf_v2_iv', 'verdict', 's'))}; "
          f"v2 event study: {t(mv('sf_v2_es', 'verdict', 's'))}; v3 H-A: {t(mv('sf_v3_a', 'verdict', 's'))}; v3 H-B: {t(mv('sf_v3_b', 'verdict', 's'))}; "
          f"robustness: {t(mv('sf_v3_robust', 'verdict', 's'))}.")
    c.sec("how", "Role-by-style interactions, players who moved, instruments and manager changes, then profile and mismatch tests.",
          f"v3 H-B mismatch slope {t(mv('sf_v3_b', 'summary/slope', '.3f'))} (95% interval {t(mv('sf_v3_b', 'summary/ci95/0', '.3f'))} to "
          f"{t(mv('sf_v3_b', 'summary/ci95/1', '.3f'))}).")
    c.sec("why", "Each design fixes a weakness of the one before; all were written down before the results.", "Pre-registrations in config/system_fit_*_preregistration.json.")
    c.sec("well", "No design proved that the system changes a player's value.", f"v2 IV: {t(mv('sf_v2_iv', 'verdict_note', 's'))}.")
    c.sec("trust", "Mixed verdicts; the app treats a player's level per game as the same at every club.", "Registered verdicts unchanged by the robustness checks.")
    c.sec("limits", f"{nmov()} movers; v3 used a sample already seen; style is measured from on-ball events.")
    cards.append(c)

    # 15 PAR / PAA
    c = Card(P, "par", "Points above replacement and above average (PAR / PAA)", "par", "DESCRIPTIVE")
    PV2 = "data/par_v2/par_v2.json"
    c.sec("what", "How many league points a player's value is worth over a fringe player (PAR) or an average regular (PAA) of his position.",
          "PAR = (value/90 − replacement/90) × minutes/90 × k × b; PAA uses the group average.")
    c.sec("how", "Value per 90 → goals (k) → points (b).",
          f"k = goals per unit of value ({t(v('data/par/step4.json', 'bk/k', '.2f'))}), b = points per goal of difference ({t(v('data/par/step4.json', 'bk/b', '.2f'))}); replacement = minutes-weighted value of fringe players, pooled over both seasons (PAR v2).")
    c.sec("why", "Points are the currency clubs care about; replacement level is the cost of doing nothing.", "Alternatives: per-season replacement (v1, unstable for small groups).")
    c.sec("well", "Squad PAR plus a constant tracks team points.",
          f"Team points vs squad PAR v2 + c: MAE {t(v(PV2, 'b_team_baseline/v2/mae', '.1f'))} points, r {t(v(PV2, 'b_team_baseline/v2/r', '.2f'))} "
          f"({t(v(PV2, 'b_team_baseline/n', 'int'))} team-seasons).")
    c.sec("trust", "Description with a range for every player.", "DESCRIPTIVE; 90% ranges from bootstrap draws of value, k and b.")
    c.sec("limits", "Inherits possession value's blind spots (off-ball work); k was amended after the first run (labelled).")
    cards.append(c)

    # 16 club value + minutes model
    c = Card(P, "club_value", "Club-specific transfer value and the minutes model", "clubvalue", "DESCRIPTIVE")
    MJ, A2 = "app/data/club_value/minutes.json", "app/data/club_value/amendment2/value.json"
    c.sec("what", "What a player would add to a particular club: his level per game travels; his minutes, whom he replaces and the club's points "
                  "per goal change.",
          "Club value = Σ (his v90 − their v90) × minutes taken/90 × k × club points per goal; minutes from the kept minutes model, capped at one place.")
    c.sec("how", "Predict his share of the position's minutes, take minutes from weaker players first, then in rotation; convert to points.",
          f"Post-hoc amendment 2: primary-group depth charts, rotation minutes (never 0), formation gaps excluded. Kept minutes model: "
          f"{t(v(MJ, 'kept', 's'))}.")
    c.sec("why", "The same player is worth more where he would play more and replace weaker players.",
          f"Keep rule: {t(v(MJ, 'keep_rule', 's'))}; HistGradientBoosting won {t(v(MJ, 'folds_hgb_better', 'int'))} folds, not all, so the baseline was kept.")
    c.sec("well", f"On {nmov()} past transfers the amended rule was about as accurate as assuming a player keeps his old share of minutes (checked after the change).",
          f"Mover check (post-hoc amendment, previously used sample): MAE {t(v(A2, 'mover_check/amendment2/mae', '.3f'))} vs "
          f"{t(v(A2, 'mover_check/mae_baseline_same_share', '.3f'))} for 'same share'; amendment 1 {t(v(A2, 'mover_check/amendment1/mae', '.3f'))}, "
          f"registered {t(v(A2, 'mover_check/registered/mae', '.3f'))}.")
    c.sec("trust", "Description: not validated as a forecast of points. Amendments 1 and 2 were made after seeing results.", "DESCRIPTIVE; post-hoc amendment 2.")
    c.sec("limits", f"Assumes he keeps his usual position; squads are 2026-27 rounds 1-10; {nmov()} movers.")
    cards.append(c)

    # 17 hidden gems and bargains
    c = Card(P, "gems", "Hidden gems and bargains", "diamonds", "EXPLORATORY")
    c.sec("what", "Young players outside the big six whose forecast says they are worth a look (hidden gems), and, once market values are entered, value for money (bargains).",
          f"Hidden gem rule: “{t(v(PV2, 'rule/d_diamonds/rule', 's'))}”.")
    c.sec("how", "The forecast per 90 turned into points a season over a fringe player; ranked within the rules.", "M0 forecast → PAR per 38; bargains: points per £10m of market value (config/bargains.json).")
    c.sec("why", "Performance first; price and contract come later and are entered by hand.", "Bargain tiers are written before any market data.")
    c.sec("well", "Last season's list did better than other players, but not by enough to prove it.",
          f"Retro check: {t(v(PV2, 'd_diamonds/retro_check_v2/diamonds/top20', 'int'))} of {t(v(PV2, 'd_diamonds/retro_check_v2/diamonds/n_900_next', 'int'))} "
          f"gems with 900+ minutes next season reached the top 20% (share {t(v(PV2, 'd_diamonds/retro_check_v2/diamonds/share', '.2f'))}).")
    c.sec("trust", "Early sign.", "EXPLORATORY (retro check, not registered).")
    c.sec("limits", "Chosen on performance only; price and contract are not considered until market values are entered.")
    cards.append(c)

    glossary = [
        ("Log loss", "How wrong the predicted chances were, punishing confident mistakes.", "Mean of −[y log p + (1 − y) log(1 − p)].", "Lower is better; compare with a baseline on the same data."),
        ("Calibration error (ECE)", "Whether events predicted at 20% happen about 20% of the time.", "Expected calibration error: weighted mean |observed − predicted| over probability bins.", "Close to 0."),
        ("AUC", "How well the model ranks events above non-events.", "Area under the ROC curve.", "0.5 = guessing, 1 = perfect; 0.75+ is good for football events."),
        ("RMSE", "Typical size of an error, with big errors counting more.", "√ mean (actual − predicted)².", "Lower is better, in the unit of the target."),
        ("MAE", "Typical size of an error.", "Mean |actual − predicted|.", "Lower is better, in the unit of the target."),
        ("R²", "Share of the differences the model explains.", "1 − SS_res / SS_tot.", "Closer to 1 is better; can be negative out of sample."),
        ("Percentile", "Share of comparable players he is above.", "100 × (peers below + ½ peers equal) / peers, same group and season, 900+ minutes.", "Context: 50 is the middle; flags start at 85."),
        ("Reliability (split-half)", "Whether a measure repeats: his number in one half of the season predicts the other half.", "Pearson r between alternate-match halves, stepped up by Spearman-Brown 2r / (1 + r).", "0.4+ is usable here; 0.7+ is reliable."),
        ("90% interval", "The likely range: the true value is in it 9 times out of 10. Shown as 'likely between A and B'.", "5th and 95th percentiles of bootstrap or Monte Carlo draws; stored in the data files as lo90 (low end) and hi90 (high end).", "Narrower is more certain."),
        ("95% confidence interval", "The range used to decide a test: if it excludes 0, the effect is clear.", "2.5th and 97.5th percentiles (bootstrap) or estimate ± 1.96 SE.", "Excluding 0 means the effect is distinguishable from none."),
        ("Bootstrap", "Re-running a calculation on many resampled versions of the data to see how much it could vary.", "Resampling units with replacement (players, matches or team-seasons).", "More resamples give stabler intervals (we use 200 to 2,000)."),
        ("Permutation importance", "How much a model gets worse when one input is shuffled.", "Increase in loss after randomly permuting a feature.", "Larger means the model relies on it more."),
        ("First-stage F", "Whether an instrument actually moves the thing it is meant to move.", "F statistic of the instrument in the first-stage regression.", "Above about 10; below that the instrument is weak."),
        ("Pre-registration", "Writing the test and its pass mark down before looking at the result.", "A hashed config committed before the outcome data are read.", "Every confirmatory verdict here has one."),
        ("Keep rule", "A new model is used only if it beats the simpler one every time.", "Better loss in all cross-validation folds and calibration within tolerance.", "All folds better; otherwise the simpler model stays."),
        ("Per 90", "A count scaled to a full match, so players with different minutes compare fairly.", "count / minutes × 90.", "Only meaningful with enough minutes (we use 900+)."),
        ("Turnover cost", "How much danger a player's lost balls hand the opponent, by where and how he loses the ball.", "Σ expected non-penalty xG conceded after his turnovers (turnover-danger baseline), per 90 or per 100 touches.", "Lower is better; compare within a position."),
    ]
    doc = {"note": "Generated by src/model_results.py; every number read from a saved file (see provenance).",
           "cards": [c.d for c in cards],
           "glossary": [{"term": a, "plain": b, "technical": c_, "good": d} for a, b, c_, d in glossary],
           "provenance": [{"id": n.id, "text": n.text, "kind": n.kind, "src": n.src, "field": n.field, "fmt": n.fmt, "scale": n.scale,
                           **({"col": n.col, "func": n.func, "where": n.where, "path": n.path} if n.kind == "agg" else {}),
                           **({"pattern": n.pattern, "group": n.group, "field0": n.field0} if n.kind == "regex" else {})} for n in P.items]}
    OUT.write_text(json.dumps(doc, indent=1, ensure_ascii=False, default=str) + "\n", encoding="utf-8", newline="\n")
    print(f"{len(cards)} cards, {len(glossary)} glossary terms, {len(P.items)} numbers -> {OUT}")


if __name__ == "__main__":
    build()
