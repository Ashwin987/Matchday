"""Report content, part 2: chapters 5-9. Every number goes through the provenance functions."""
from content1 import CN, J, M


def idx(lst, **kw):
    return next(i for i, r in enumerate(lst) if all(str(r.get(k)) == str(v) for k, v in kw.items()))


def key_like(d, s):
    return next(k for k in d if s in k)


# ---------------------------------------------------------------------------------------------- chapter 5
def ch5(doc, P):
    doc.ch("Action models", "ch-5")
    # ---------------- xG
    doc.sec("Expected goals (xG)", "xg")
    d1, f1, f11, d12, f12 = (J(P, x) for x in ("data/model/dev_results.json", "data/model/final_results.json", "data/model/xg_v1.1/final_results.json",
                                                "data/model/xg_v1.2/dev_results.json", "data/model/xg_v1.2/final_results.json"))
    pre = J(P, "config/xg_preregistration.json")
    doc.p(f"The xG model predicts the probability that a non-penalty shot is scored from information available before the shot: distance and "
          f"visible angle to goal (natural cubic splines), body part, situation, assist type and, from version 1.1, features of the possession and the "
          f"previous event. Player, team and opponent identity and anything describing the outcome (goal-mouth location, blocks, deflections) are "
          f"never features. With features x and spline terms f_j the model is a logistic regression ([[eq:xg]]):")
    doc.eq("xg", M('<mi>P</mi><mo>(</mo><mi>G</mi><mo>=</mo><mn>1</mn><mo>∣</mo><mi mathvariant="bold">x</mi><mo>)</mo><mo>=</mo><mi>σ</mi><mo>(</mo>'
                   '<msub><mi>β</mi><mn>0</mn></msub><mo>+</mo><munder><mo>∑</mo><mi>j</mi></munder><msub><mi>f</mi><mi>j</mi></msub><mo>(</mo>'
                   '<msub><mi>x</mi><mi>j</mi></msub><mo>)</mo><mo>)</mo><mo>,</mo><mspace width="1em"/><mi>σ</mi><mo>(</mo><mi>z</mi><mo>)</mo><mo>=</mo>'
                   '<mfrac><mn>1</mn><mrow><mn>1</mn><mo>+</mo><msup><mi>e</mi><mrow><mo>−</mo><mi>z</mi></mrow></msup></mrow></mfrac>'),
           r"P(G=1\mid \mathbf{x})=\sigma\big(\beta_0+\textstyle\sum_j f_j(x_j)\big),\quad \sigma(z)=\frac{1}{1+e^{-z}}",
           "P(G=1|x) = sigma(beta_0 + sum_j f_j(x_j)),  sigma(z) = 1/(1+exp(-z))")
    doc.p(f"**Versions.** xg-v1 kept only the base feature group because the two candidate groups missed its fixed size threshold; gradient boosting "
          f"was rejected because it improved log loss by only {d1('comparison/gain_pct', '.2f')}% against a required one percent. xg-v1.1 replaced the "
          f"size rule with the keep rule (better in all folds, ECE tolerance) and added two groups by forward selection. xg-v1.2 fixed an unstable "
          f"free-kick coefficient: the previous-event feature duplicated the direct-free-kick flag, and {d12('free_kick/n_odd_dev', 'int')} development "
          f"direct free kicks that followed a pass rather than a foul had received xG near zero. Four further candidates (interactions, boosting, "
          f"isotonic and Platt calibration) were evaluated; the decision recorded is “{d12('reason', 's')}”. The current model is "
          f"{P.v('config/xg_model.json', 'current', 's')} ({P.v('config/xg_model.json', 'current_reason', 's')}).")
    rows = []
    for lab, src, key in [("xg-v1, development (out-of-fold)", d1, "dev_cv/main"), ("baseline distance + angle, development", d1, "dev_cv/distance_angle"),
                          ("xg-v1, test 2026-27", f1, "test/main"), ("baseline distance + angle, test", f1, "test/distance_angle"),
                          ("xg-v1.1, test (second look)", f11, "test/main"), ("xg-v1.2, development (out-of-fold)", f12, "variants_dev/main")]:
        rows.append([lab] + [src(f"{key}/{m}", ".5f") for m in ("log_loss", "brier", "auc", "ece")])
    doc.table("xg_metrics", "xG: development cross-validation and test-season results. Test 2026-27 was scored once for v1; the v1.1 result on the "
              "same matches is a second look, not a clean test, and v1.2 has not been tested (its test is registered for fresh data).",
              ["Model and data", "Log loss", "Brier", "AUC", "ECE"], rows)
    doc.p(f"[[tab:xg_metrics]] shows the results. On the test season xg-v1 recorded {f1('test/goals', 'int')} non-penalty goals against "
          f"{f1('test/xg_sum', '.1f')} expected. **Penalties** are not modelled: each receives the development conversion rate, "
          f"{f1('penalty/scored', 'int')} of {f1('penalty/taken', 'int')} = {f1('penalty/rate', '.3f')} (95% Wilson interval "
          f"{f1('penalty/ci95/0', '.3f')} to {f1('penalty/ci95/1', '.3f')}).")
    hx = P.load("data/model/xg_v1.2/dev_results.json")["high_xg"]["A"]
    rows, binlab = [], {}
    for b in ("0.4-0.6", "0.6-0.8", "0.8-1.0"):
        i = idx(hx, bin=b, split="all")
        binlab[b] = d12(f"high_xg/A/{i}/bin", "s")
        rows.append([binlab[b], d12(f"high_xg/A/{i}/shots", "int"), d12(f"high_xg/A/{i}/goals", "int"),
                     d12(f"high_xg/A/{i}/predicted", ".1f"), d12(f"high_xg/A/{i}/lo90", ".0f"), d12(f"high_xg/A/{i}/hi90", ".0f")])
    doc.table("xg_high", "High-xG check for the current model (development, out-of-fold): goals against the sum of predicted probabilities, with the "
              "90% interval of goals simulated from the predictions (outcome randomness only).", ["xG bin", "Shots", "Goals", "Predicted", "Lower 90%", "Upper 90%"], rows)
    doc.p(f"The high-xG check ([[tab:xg_high]], [[fig:xg_cal]]) shows the main limitation: in the {binlab['0.4-0.6']} and {binlab['0.6-0.8']} bins the "
          f"model predicts more goals than occur, and in both bins the shortfall is outside the simulation interval. Isotonic and Platt recalibration reduced the over-prediction "
          "but failed the all-folds log-loss condition, so they were not adopted on development data; instead a Platt-calibrated boosting challenger "
          "is registered against the current model for fresh data.")
    doc.fig("xg_cal", "reports/visuals/xg/calibration.png",
            "xG calibration: observed against predicted goal rate in equal-width bins with 90% intervals and shot counts. Data: development shots, "
            "out-of-fold predictions of the current model.")
    doc.p(f"**Pre-registered challenger.** The registration (config/xg_preregistration.json, {P.sha('config/xg_preregistration.json')}…) states the "
          f"test set (“{pre('test_set', 's')}”), the trigger (“{pre('trigger', 's')}”) and three conditions: (i) “{pre('rule/i', 's')}”; (ii) "
          f"“{pre('rule/ii', 's')}”; (iii) “{pre('rule/iii', 's')}”. Decision: “{pre('rule/decision', 's')}”. [[fig:xg_feat]] shows the fitted effects.")
    doc.fig("xg_feat", "reports/visuals/xg/feature_effects.png",
            "Odds ratios with fold ranges for every feature of the main xG model (spline terms shown as curves). Data: development shots, five fold fits.")
    # ---------------- xPass
    doc.sec("Expected pass completion (xPass)", "xpass")
    lk = J(P, "data/model/xpass_v1/leakage.json")
    xf = J(P, "data/model/xpass_v1/final_results.json")
    x2d, x2c, x2t = (J(P, x) for x in ("data/model/xpass_v2/dev_results.json", "data/model/xpass_v2/dev_results_clarified.json",
                                       "data/model/xpass_v2/test_scored.json"))
    xp = J(P, "config/xpass_v2_preregistration.json")
    doc.p(f"xPass predicts whether a pass is completed. A **start-only design** is essential: for failed passes the recorded end point is mostly where "
          f"the ball was stopped, not where it was aimed. Of {lk('failed_passes', 'int')} failed passes, those stopped by an interception, block, "
          f"recovery or clearance end within two metres of the stopping event in {lk('within2_stop', 'pct0')} of cases (median distance ratio "
          f"{lk('ratio_median', '.2f')}), so end point, length and progression partly encode the outcome. The pass angle, by contrast, matches the "
          f"start-to-end direction (median difference {lk('angle_diff', '.4f')} rad) and is known when the ball is played. The recorded verdict is "
          f"“{lk('verdict', 's')}”: the main model uses start information and direction only, and a FULL variant that uses the end point is reported "
          f"for comparison and is optimistic by construction.")
    rows = [["xpass-v1 START-ONLY (main), test"] + [xf(f"test/main/{m}", ".4f") for m in ("log_loss", "brier", "auc", "ece")],
            ["xpass-v1 FULL variant, test"] + [xf(f"test/FULL variant/{m}", ".4f") for m in ("log_loss", "brier", "auc", "ece")],
            ["baseline start + pass type, test"] + [xf(f"test/baseline: start + pass type/{m}", ".4f") for m in ("log_loss", "brier", "auc", "ece")],
            ["xpass-v2, test (same matches)"] + [x2t(f"results/xpass-v2/{m}", ".4f") for m in ("log_loss", "brier", "auc", "ece")]]
    doc.table("xpass_metrics", "xPass results on the test season (2026-27 rounds of the test split). xpass-v1 was scored once; its final stage crashed "
              "after scoring and the metrics were recomputed once from the saved predictions with the original settings hash verified. xpass-v2 was "
              "chosen on development data and scored on the same matches, which therefore are not a clean test of v1 against v2.",
              ["Model", "Log loss", "Brier", "AUC", "ECE"], rows)
    doc.p(f"[[tab:xpass_metrics]] gives the test results; the main model beats both baselines. **xPass v2** adds pre-match team context (how the possession started, the opponent's and the own team's style ratings). On development "
          f"data, path (a) (context groups on v1's retuned features) beat v1 in {x2d('folds_v2_better', 'd')} of five folds; the rule's “no worse” "
          f"calibration was then clarified as an ECE tolerance, under which path (b) (base plus START) beat v1 in {x2c('folds_v2_better', 'd')} of five "
          f"folds with pooled log loss {x2c('v2_pooled/log_loss', '.5f')} against {x2c('v1_pooled/log_loss', '.5f')}, but failed the by-type calibration "
          f"rule, so v2 did not replace v1 (recorded replaces_v1 = {x2c('replaces_v1', 's')}). The clean comparison is registered for fresh data with "
          f"path (b) as challenger; its amendment explains that “{xp('amendment/reason', 's')}”, and a second amendment recomputed the by-type limits "
          f"at the test-set size (through balls: {xp('by_type_ece_check/p95_limits/through ball', '.5f')}).")
    doc.p(f"**PCOE** (pass completion over expected, per 100 passes) inherits a positional bias from the start-only design: centre-backs, whose passes "
          f"are mostly safe and short, have a median of {P.v('data/model/xpass_v2/pcoe_by_position_v1_v2.csv', 'median_pcoe_per100@version=v1&position_group=centre-back', '+.2f')} "
          f"under v1, attacking midfielders {P.v('data/model/xpass_v2/pcoe_by_position_v1_v2.csv', 'median_pcoe_per100@version=v1&position_group=attacking midfield', '+.2f')}. "
          f"PCOE is therefore compared within position groups only ([[fig:pcoe_pos]]).")
    doc.fig("pcoe_pos", "reports/visuals/xpass/pcoe_by_position.png",
            "Open-play PCOE per 100 passes by position group, players with at least a thousand open-play passes. Data: xpass-v1 out-of-fold predictions, development seasons.")
    doc.fig("xp_sel", "reports/visuals/xpass_v2/selection_per_fold.png",
            "xPass v2 selection: per-fold change in log loss as the START, OPP and OWN context groups are added, for paths (a) and (b). Data: development passes, match-grouped folds.")
    doc.p("[[fig:xp_sel]] shows the per-fold selection on which the v2 decision rests.")
    # ---------------- possession value
    doc.sec("Possession value (VAEP)", "pv")
    B = "data/model/pv_v1/model_vs_baselines_dev.csv"
    T = J(P, "data/model/pv_v1/test_scored.json")
    tr = P.load("data/model/pv_v1/test_scored.json")["results"]
    pb = J(P, "data/model/pv_v1_2/penalty_baseline.json")
    rc = "data/model/pv_v1_1/rule_counts.csv"
    doc.p("Every on-ball action (passes, carries, recoveries, clearances, tackles, take-ons, interceptions, shots and restarts) is valued by two "
          "classifiers that predict whether the acting team scores, and whether it concedes, within the action and the next nine actions of the same "
          "period [@decroos2019]. Carries are not in the source and are inferred when the ball moves between two consecutive actions of the same team "
          "with no event between them, never across a dead ball. With P_s and P_c the predicted probabilities after action i and S_i the game state, "
          "the value of an action is ([[eq:vaep]]):")
    doc.eq("vaep", M('<mi>V</mi><mo>(</mo><msub><mi>a</mi><mi>i</mi></msub><mo>)</mo><mo>=</mo><mo>[</mo><msub><mi>P</mi><mi>s</mi></msub><mo>(</mo>'
                     '<msub><mi>S</mi><mi>i</mi></msub><mo>)</mo><mo>−</mo><msub><mi>P</mi><mi>s</mi></msub><mo>(</mo><msub><mi>S</mi><mrow><mi>i</mi><mo>−</mo><mn>1</mn></mrow></msub>'
                     '<mo>)</mo><mo>]</mo><mo>−</mo><mo>[</mo><msub><mi>P</mi><mi>c</mi></msub><mo>(</mo><msub><mi>S</mi><mi>i</mi></msub><mo>)</mo><mo>−</mo>'
                     '<msub><mi>P</mi><mi>c</mi></msub><mo>(</mo><msub><mi>S</mi><mrow><mi>i</mi><mo>−</mo><mn>1</mn></mrow></msub><mo>)</mo><mo>]</mo>'),
           r"V(a_i)=\big[P_s(S_i)-P_s(S_{i-1})\big]-\big[P_c(S_i)-P_c(S_{i-1})\big]",
           "V(a_i) = [P_s(S_i) - P_s(S_{i-1})] - [P_c(S_i) - P_c(S_{i-1})]")
    rows = []
    for lab in ("scores", "concedes"):
        for mod in ("pv-v1 (boosting)", "logistic regression, same features", "xT grid baseline", "location-only (start/end x,y)"):
            rows.append([f"{lab}: {mod}"] + [P.v(B, f"{m}@label={lab}&model={mod}", ".5f") for m in ("log_loss", "auc", "ece")])
    doc.table("pv_base", "Possession value against baselines on development data (out-of-fold, same match-grouped folds). The xT baseline is an "
              "expected-threat grid [@singh2018] built in each training fold and calibrated to probabilities.", ["Label and model", "Log loss", "AUC", "ECE"], rows)
    ks = key_like(tr["scores"], "xT")
    doc.p(f"The boosted classifiers beat every baseline in every fold ([[tab:pv_base]]); no context group (possession start, opponent or own style) "
          f"improved both labels in all folds, so none was kept. On the test season the scores model recorded log loss {T('results/scores/pv-v1/log_loss', '.4f')} "
          f"against {T(f'results/scores/{ks}/log_loss', '.4f')} for the xT baseline, and the concedes model {T('results/concedes/pv-v1/log_loss', '.4f')}. "
          f"[[fig:pv_surface]] compares the value surfaces.")
    doc.fig("pv_surface", "reports/visuals/pv/value_surface_pv_vs_xt.png",
            "Value surface of a successful pass ending at each point: possession value (pv-v1) against the expected-threat grid. Data: development actions.")
    doc.p(f"**Rating variants.** Outcome-based values credit a shot with the goal it produced, which adds finishing noise to player ratings. pv-v1.1 "
          f"keeps the match values but defines rating values in which a shot is valued by its xG ({P.v(rc, 'actions@rule=shot: xG - P(scores) before', 'int')} "
          f"shots), own goals are moved to a separate column, and restarts are valued against a dead-ball baseline (for example "
          f"{P.v(rc, 'actions@rule=restart baseline: goal_kick', 'int')} goal kicks and {P.v(rc, 'actions@rule=restart baseline: throw_in', 'int')} throw-ins), "
          f"removing the credit a restart otherwise collects for the end of the opponent's attack. pv-v1.2 adds a **penalty baseline**: a penalty's "
          f"offensive rating is its xG ({pb('penalty_xg', '.3f')}) minus the development mean P(scores) at a penalty ({pb('penalty_baseline_p_scores', '.3f')}), "
          f"so the mean penalty rating moved from {pb('penalty_rating_mean_v11', '.3f')} to {pb('penalty_rating_mean_v12', '.4f')} and penalty takers are "
          f"no longer rewarded for the award. Sensitivity re-runs of the system-fit analyses on pv-v1.2 are reported in Section 8.5.")
    # ---------------- xDuel / PSxG
    doc.sec("xDuel and PSxG", "xduel")
    c1, c2 = J(P, "data/positions/cv_results.json"), J(P, "data/positions_v2/cv_results.json")
    rows = []
    for a, b, lab in (("xDuel_aerial", "xDuel_aerial_v2", "aerial duel won"), ("xDuel_ground", "xDuel_ground_v2", "ground duel won"), ("PSxG", "PSxG_v2", "shot on target scored")):
        rows.append([lab, c1(f"results/{a}/pooled/logloss_model", ".4f"), c1(f"results/{a}/pooled/logloss_baseline", ".4f"), c1(f"results/{a}/ece_ok", "s"),
                     c2(f"results/{b}/pooled/logloss_model", ".4f"), c2(f"results/{b}/ece_ok", "s"), c2(f"results/{b}/status", "s")])
    doc.table("xduel", "Duel and post-shot models: v1 (no calibration step) and v2 (isotonic calibration), development cross-validation. Both "
              "versions beat their baselines in every fold; v1 failed the calibration condition.",
              ["Target", "v1 log loss", "Baseline", "v1 ECE ok", "v2 log loss", "v2 ECE ok", "v2 status"], rows)
    doc.p("Expected duel models (xDuel) predict whether a duel is won from its location and context; the post-shot model (PSxG) predicts whether a shot "
          "on target is scored from its goal-mouth location. The v1 models ranked well but were miscalibrated [@guo2017]; v2 adds an isotonic "
          "calibration fitted on inner out-of-fold predictions ([[tab:xduel]]). Their fresh-data test is registered and pending, so position panels "
          "use the baselines.")


# ---------------------------------------------------------------------------------------------- chapter 6
def ch6(doc, P):
    sm = J(P, "data/context/style_axes_meta.json")
    R = J(P, "app/data/results.json")
    doc.ch("Team context", "ch-6")
    doc.sec("Style descriptors, managers and possession phases", "phases")
    doc.p(f"For each team and match, {P.agg('data/context/style_axes_meta.json', None, 'len', path='descriptors_used', fmt='d')} style descriptors are "
          f"computed from events: pressing height and share, block height (including a version adjusted for the mix of phases), possession share, "
          f"passes and seconds per possession, directness, progression speed, long-ball share, field tilt, flank shares, crosses per entry, the share "
          f"of matches with a back three, clearance height, where opponents receive the ball, offside-trap usage and the shares of counters, settled "
          f"attacks and transitions. Their split-half reliabilities are in data/context. The manager table "
          f"({P.agg('data/context/managers_validated.csv', None, 'count', fmt='d')} validated spells) was cross-checked against the line-ups.")
    doc.p("Possession phases were revised five times, each change motivated by an observed failure. v1.1 restricted set pieces to corners, "
          "attacking-half free kicks and penalties, letting other restarts take the phase of what follows. v1.2 required a real open-play turnover for "
          "counters and high regains. v1.3 allowed any open-play change of possession (not only a defensive action) to start one. v1.4 treated a "
          "possession regained after a brief loss as a continuation, and counted only ground gained while the ball was kept. v1.5 replaced that count "
          "with the net metres gained by kept-ball actions starting within the first ten seconds. [[tab:phases]] shows how the shares moved.")
    F = "data/context/phase_shares_v1_3_v1_4_v1_5.csv"
    df = P.load(F)
    rows = []
    for ph in ("counter", "high regain", "settled attack", "transition other", "set piece"):
        r = [ph]
        for ver in ("v1.3", "v1.4", "v1.5"):
            if ((df.version == ver) & (df.phase == ph)).any():
                r += [P.v(F, f"share_possessions@version={ver}&phase={ph}", "pct1"), P.v(F, f"share_goals@version={ver}&phase={ph}", "pct1")]
            else:
                r += ["", ""]
        rows.append(r)
    doc.table("phases", "Share of possessions and of goals by phase under phases v1.3, v1.4 and v1.5 (development seasons).",
              ["Phase", "v1.3 possessions", "v1.3 goals", "v1.4 possessions", "v1.4 goals", "v1.5 possessions", "v1.5 goals"], rows)
    doc.sec("Style ratings", "style")
    doc.p(f"**Axes.** A factor analysis of the standardised descriptors (development team-matches) retained "
          f"{sm('k', 'd')} factors by parallel analysis (the first eigenvalues are {sm('eigenvalues/0', '.2f')}, {sm('eigenvalues/1', '.2f')}, "
          f"{sm('eigenvalues/2', '.2f')}, {sm('eigenvalues/3', '.2f')} and {sm('eigenvalues/4', '.2f')}), explaining {sm('variance_explained/0', 'pct1')}, "
          f"{sm('variance_explained/1', 'pct1')}, {sm('variance_explained/2', 'pct1')}, {sm('variance_explained/3', 'pct1')} and {sm('variance_explained/4', 'pct1')} "
          f"of the variance. They are named possession against direct play, defensive height, space conceded deep, flank bias and verticality "
          f"([[fig:loadings]]). A diagonal Gaussian mixture on team-season axis scores chose {sm('n_archetypes', 'd')} archetypes by BIC.")
    doc.fig("loadings", "reports/visuals/style_ratings/axis_loadings.png",
            "Factor loadings of the five style axes on the style descriptors. Data: development team-matches, standardised descriptors.")
    doc.p("**Dynamic model.** For team i against team j in match m, a standardised style metric y is modelled with a team's own style a_i(t), the "
          "effect b_j(t) that the opponent induces, a home effect h, a game-state vector z (shares of minutes leading, trailing, with more and with "
          "fewer players) and noise; the latent states follow random walks between matches [@koopman2015]:")
    doc.eq("state", M('<msub><mi>y</mi><mrow><mi>i</mi><mi>j</mi><mi>m</mi></mrow></msub><mo>=</mo><mi>μ</mi><mo>+</mo><mi>h</mi><mo>⋅</mo>'
                      '<msub><mi>home</mi><mi>i</mi></msub><mo>+</mo><msub><mi>a</mi><mi>i</mi></msub><mo>(</mo><mi>t</mi><mo>)</mo><mo>+</mo>'
                      '<msub><mi>b</mi><mi>j</mi></msub><mo>(</mo><mi>t</mi><mo>)</mo><mo>+</mo><msup><mi>γ</mi><mo>⊤</mo></msup><mi mathvariant="bold">z</mi>'
                      '<mo>+</mo><mi>ε</mi><mo>,</mo><mspace width="0.6em"/><msub><mi>a</mi><mi>i</mi></msub><mo>(</mo><mi>t</mi><mo>+</mo><mn>1</mn><mo>)</mo>'
                      '<mo>=</mo><msub><mi>a</mi><mi>i</mi></msub><mo>(</mo><mi>t</mi><mo>)</mo><mo>+</mo><msub><mi>η</mi><mi>a</mi></msub><mo>,</mo>'
                      '<mspace width="0.6em"/><msub><mi>b</mi><mi>j</mi></msub><mo>(</mo><mi>t</mi><mo>+</mo><mn>1</mn><mo>)</mo><mo>=</mo>'
                      '<msub><mi>b</mi><mi>j</mi></msub><mo>(</mo><mi>t</mi><mo>)</mo><mo>+</mo><msub><mi>η</mi><mi>b</mi></msub>'),
           r"y_{ijm}=\mu+h\,\mathrm{home}_i+a_i(t)+b_j(t)+\gamma^\top\mathbf{z}+\varepsilon,\; a_i(t+1)=a_i(t)+\eta_a,\; b_j(t+1)=b_j(t)+\eta_b",
           "y_ijm = mu + h*home_i + a_i(t) + b_j(t) + gamma'z + eps;  a_i(t+1) = a_i(t) + eta_a;  b_j(t+1) = b_j(t) + eta_b")
    doc.p("with ε ~ N(0, r), η_a ~ N(0, q_a) and η_b ~ N(0, q_b) ([[eq:state]]). The state vector x stacks every team's a and b and the static "
          "coefficients; with observation matrix H, observation noise R and state covariance P, the Kalman filter [@kalman1960] updates the state after "
          "each match ([[eq:kalman]]):")
    doc.eq("kalman", M('<mi>K</mi><mo>=</mo><msup><mi>P</mi><mo>−</mo></msup><msup><mi>H</mi><mo>⊤</mo></msup><msup><mrow><mo>(</mo><mi>H</mi>'
                       '<msup><mi>P</mi><mo>−</mo></msup><msup><mi>H</mi><mo>⊤</mo></msup><mo>+</mo><mi>R</mi><mo>)</mo></mrow><mrow><mo>−</mo><mn>1</mn></mrow></msup>'
                       '<mo>,</mo><mspace width="0.6em"/><mover><mi>x</mi><mo>^</mo></mover><mo>=</mo><msup><mover><mi>x</mi><mo>^</mo></mover><mo>−</mo></msup>'
                       '<mo>+</mo><mi>K</mi><mo>(</mo><mi>y</mi><mo>−</mo><mi>H</mi><msup><mover><mi>x</mi><mo>^</mo></mover><mo>−</mo></msup><mo>)</mo><mo>,</mo>'
                       '<mspace width="0.6em"/><mi>P</mi><mo>=</mo><mo>(</mo><mi>I</mi><mo>−</mo><mi>K</mi><mi>H</mi><mo>)</mo><msup><mi>P</mi><mo>−</mo></msup>'),
           r"K=P^-H^\top(HP^-H^\top+R)^{-1},\;\hat x=\hat x^-+K(y-H\hat x^-),\;P=(I-KH)P^-",
           "K = P- H' (H P- H' + R)^-1;  x = x- + K (y - H x-);  P = (I - K H) P-")
    doc.p("where the minus superscript denotes the prediction before the match. Both teams' observations of a match are predicted jointly before either "
          "updates, so a pre-match rating uses earlier matches only; at a new season the states shrink toward zero and promoted teams restart from a "
          "prior. Zero-sum metrics (possession share, field tilt) enter once per match as the home value minus one half. Hyperparameters were chosen on "
          "the development seasons only.")
    tr = P.load("app/data/results.json")["style"]["test_rmse"]
    rows = []
    for ax in ("axis1", "axis2", "axis3", "axis4", "axis5", "block_height_mix_m", "possession_share", "log_ppda"):
        i = idx(tr, metric=ax)
        rows.append([R(f"style/test_rmse/{i}/metric", "s")] + [R(f"style/test_rmse/{i}/{c}", ".3f") for c in ("filter", "no_opponent", "season_mean", "last5_mean", "league_mean")])
    doc.table("style_test", "Style ratings on the test season: one-step-ahead RMSE of the filter's pre-match prediction against a filter without the "
              "opponent term and three averages.", ["Metric", "Filter", "No opponent", "Season mean", "Last five", "League mean"], rows)
    ov = P.load("app/data/results.json")["style"]["opponent_variance_share"]
    rows = []
    for ax in ("axis1", "axis2", "axis3", "axis4", "axis5", "log_ppda", "press_height_m", "block_height_mix_m"):
        i = idx(ov, metric=ax)
        rows.append([R(f"style/opponent_variance_share/{i}/metric", "s"), R(f"style/opponent_variance_share/{i}/var_own_a_share_of_y", ".3f"),
                     R(f"style/opponent_variance_share/{i}/var_opponent_share_of_y", ".3f"), R(f"style/opponent_variance_share/{i}/opponent_share_of_a_plus_b", ".3f")])
    doc.table("opp_share", "How much of the style signal the opponent explains (smoothed states, development): variance of the own-style state and of "
              "the opponent's induced effect as shares of the metric's variance, and the opponent's share of their sum.",
              ["Metric", "Own share", "Opponent share", "Opponent / (own + opponent)"], rows)
    doc.p("On every axis the filter beats the season, last-five and league averages on the test season ([[tab:style_test]], [[fig:style_val]]; on "
          "axis 4 a variant without the game-state terms is marginally better, Appendix C); the recorded verdict is SUCCESS. The opponent "
          "matters: for defensive height and space conceded deep the opponent explains about half or more of the combined style signal "
          "([[tab:opp_share]]), so a team's in-match style is partly a property of the fixture. A descriptive manager-change check compared rating "
          "jumps after the development seasons' changes with random windows (data/context/style_ratings_v1/manager_change_jumps.csv); it makes no claim "
          "about results. [[fig:traj]] shows example trajectories.")
    doc.fig("style_val", "reports/visuals/style_ratings/validation_vs_baselines.png",
            "One-step-ahead RMSE of the style filter against five baselines, per metric. Data: development matches (predictions made before each match).")
    doc.fig("traj", "reports/visuals/style_ratings/rating_trajectories.png",
            "Style-rating trajectories with 80% bands for six teams, manager changes marked. Data: filtered pre-match ratings, all seasons.")
    doc.fig("stylemap", "reports/visuals/style_ratings/team_season_style_map.png",
            "Team-seasons on the first two style axes, coloured by archetype. Data: development team-season axis scores.")
    doc.p("[[fig:stylemap]] places every team-season on the first two axes.")


# ---------------------------------------------------------------------------------------------- chapter 7
def ch7(doc, P):
    rs = J(P, "data/roles/settings.json")
    K = "data/roles/k_table.csv"
    doc.ch("Player measurement", "ch-7")
    doc.sec("Roles", "roles")
    doc.p(f"Roles describe what a player does on the ball and off it, independently of his listed position: zone shares of on-ball actions and of "
          f"defensive actions, reduced by non-negative matrix factorisation and principal components, are clustered with a Gaussian mixture on "
          f"development player-seasons. The registered rule was “{P.v('data/roles/select.json', 'rule', 's')}”. No k met both conditions "
          f"([[tab:roles_k]]); the recorded deviation is: “{rs('k_deviation', 's')}”.")
    rows = []
    for k in ("6", "7", "8", "9", "10", "11", "12", "13", "14"):
        rows.append([P.v(K, f"k@k={k}", "d"), P.v(K, f"bic@k={k}", ",.0f"), P.v(K, f"bic_gap_pct@k={k}", ".1f"), P.v(K, f"ari_mean@k={k}", ".3f"),
                     P.v(K, f"smallest_role@k={k}", "d")])
    doc.table("roles_k", "Role clustering: BIC, its gap to the best BIC (percent), mean bootstrap adjusted Rand index (stability) and the size of the "
              "smallest role, by number of roles k.", ["k", "BIC", "Gap to best (%)", "Mean ARI", "Smallest role"], rows)
    doc.fig("roles", "reports/visuals/roles/role_pitch_maps.png",
            "Each role's average on-ball and defensive zone shares on a six-by-three grid. Data: development player-seasons, roles v1.")
    doc.p("[[fig:roles]] shows the eight roles' zone profiles. Roles are descriptive; they enter the system-fit models as role indicators.")
    doc.sec("Positions and panels", "positions")
    g = J(P, "data/positions_v2/groups.json")
    Rl = "data/positions_v2/reliability.csv"
    doc.p(f"Position groups (positions v2) map the source's listed positions to seven groups by the position with most minutes; a player with less "
          f"than half his minutes in that group is flagged hybrid. In 2025-26 the groups hold {g('sizes/2025-26/GK', 'd')} goalkeepers, "
          f"{g('sizes/2025-26/CB', 'd')} centre-backs, {g('sizes/2025-26/FB', 'd')} full-backs, {g('sizes/2025-26/DM/CM', 'd')} central midfielders, "
          f"{g('sizes/2025-26/AM', 'd')} attacking midfielders, {g('sizes/2025-26/W', 'd')} wingers and {g('sizes/2025-26/ST', 'd')} strikers with at least "
          f"{P.v('data/positions_v2/settings.json', 'min_peer_minutes', 'd')} minutes. A catalogue of metrics per group is scored for split-half "
          f"reliability; of {P.agg(Rl, None, 'count', fmt='d')} metric-group pairs, {P.agg(Rl, None, 'count', where='label=reliable', fmt='d')} are "
          f"reliable, {P.agg(Rl, None, 'count', where='label=moderate', fmt='d')} moderate and {P.agg(Rl, None, 'count', where='label=low', fmt='d')} low. "
          f"Panels (config/position_templates_v2_1.json) fill blocks per group with fixed quotas, preferring reliable and non-redundant metrics "
          f"([[fig:poscard]]).")
    doc.fig("poscard", "reports/visuals/positions_v2/position_card_v2_declan_rice.png",
            "Example position panel (central midfielder, 2025-26): block panels with percentiles against group peers and reliability markers. Data: positions v2.1 metrics.")
    import content6                                                    # v4.2: the overall rating (OVR v2) and the on-ball value rating
    content6.ovr_v2(doc, P)
    content6.ovr_v3(doc, P)                                            # v5: OVR v3 (key measures, game scale)
    doc.sec("Risk profiles and turnover danger", "risk")
    tc = J(P, "data/turnover_danger/cv_decision.json")
    trl = J(P, "data/turnover_danger/reliability.json")
    doc.p("Risk profiles describe gains, losses, turnovers and counters conceded per 90 against group peers ([[fig:risk]]). Turnover danger asks "
          "whether a player's turnovers lead to more opponent danger than their locations and types predict: expected danger comes from a model of the "
          "turnover's location, type, phase, game state and both teams' styles, kept only if it beats a zone-by-type baseline in every fold. For opponent "
          f"shots in the rest of the possession the model won {tc('decision/shot_a/folds_model_better', 'd')} of five folds and was kept; for npxG it won "
          f"{tc('decision/xg_a/folds_model_better', 'd')} and the baseline was used. Player-level actual-minus-expected danger is not reliable: the "
          f"split-half correlation of npxG above expected per 90 is {trl('above_xg_a_p90/r', '.3f')} (Spearman-Brown {trl('above_xg_a_p90/spearman_brown', '.3f')}). "
          f"It is reported as DESCRIPTIVE only.")
    doc.fig("risk", "reports/visuals/system_fit/risk_gains_vs_losses.png",
            "Risk profile: possession value gained against value lost per 90, outfield player-seasons. Data: pv-v1.1 rating values, development seasons.")
    doc.sec("Transitions after turnovers", "transitions")
    S = J(P, "data/transitions/summary.json")
    rows, shares = [], {}
    for j, k in enumerate(("regain5", "progression_m", "final_third", "box", "foul10", "scramble_x", "shot_a", "xg_a")):
        a, b = S(f"variance/{k}/share_team_season", ".4f"), S(f"variance/{k}/share_player", ".4f")
        shares[f"t{j}"], shares[f"p{j}"] = a, b
        rows.append([k, a, b, S(f"variance/{k}/team_share_of_between", ".2f"), S(f"units/player_reliability/{k}/r", ".2f"), S(f"units/team_reliability/{k}/r", ".2f")])
    doc.table("trans", "Outcomes in the ten seconds (or the opponent's possession) after a turnover: share of turnover-level variance (actual minus "
              "expected) explained by team-season and player random intercepts in a crossed mixed model, the team's share of the between-unit "
              "variance, and split-half reliability of player and team measures.",
              ["Outcome", "Team share", "Player share", "Team / (team + player)", "Player r", "Team r"], rows)
    mx = P.d("max(" + ", ".join(f"t{j}+p{j}" for j in range(8)) + ")", shares, "pct1", "largest team + player share over the eight outcomes")
    doc.p(f"[[tab:trans]] shows that team and player together explain almost none of the variation after a turnover: the largest combined share for "
          f"any outcome is {mx}. Only the final-third outcome reaches moderate player reliability. Event data record on-ball actions only, so "
          f"off-ball rest-defence positioning is not observed: “{S('off_ball_note', 's')}”. A plain-language sentence written before these results "
          f"claimed that the team matters more than the player; it contradicted the shares and was replaced by a generated sentence (Section 4.8).")
    doc.sec("Promising attacks ended", "promising")
    th = J(P, "data/promising/threshold.json")
    ps = J(P, "data/promising/summary.json")
    rows = [[t, th(f"reliability/{t}/r", ".3f"), th(f"reliability/{t}/r_90/0", ".3f"), th(f"reliability/{t}/r_90/1", ".3f")] for t in ("0.03", "0.05", "0.08", "0.12", "0.2")]
    doc.table("prom", "Promising attacks ended: split-half reliability of attacks ended per 90 for each candidate threshold of the possession's "
              "maximum P(scores), with 90% bootstrap intervals.", ["Threshold", "Split-half r", "Lower 90%", "Upper 90%"], rows)
    doc.p(f"A possession is promising when its maximum P(scores) reaches a threshold and it ends without a shot; the player whose failed action or "
          f"turnover ended it is credited. The rule chose the threshold with the highest reliability ([[tab:prom]]), {th('chosen', 's')}. The count per 90 "
          f"is stable, but the count above expectation is not (r {ps('reliability/above_p90/r', '.3f')}), so only the former is shown in the plain view.")
    import content5
    content5.relevance(doc, P)


# ---------------------------------------------------------------------------------------------- chapter 8
def ch8(doc, P):
    R = J(P, "app/data/results.json")
    doc.ch("System fit", "ch-8")
    doc.sec("System fit v1: role-by-style interactions", "sf1")
    doc.p("Let y_pm be the outcome of player p in match m (rating value per 90 and five secondary outcomes), r(p) his role, d_p his depth (distance from "
          "the role centroid), s_km the leave-player-out in-match value of his team's style axis k, and x_pm the covariates (home, opponent's pre-match "
          "style, game state). Three nested mixed models with player random intercepts u_p were registered ([[eq:m0]]):")
    doc.eq("m0", M('<msub><mi>M</mi><mn>0</mn></msub><mo>:</mo><msub><mi>y</mi><mrow><mi>p</mi><mi>m</mi></mrow></msub><mo>=</mo><msub><mi>α</mi><mrow><mi>r</mi><mo>(</mo><mi>p</mi><mo>)</mo></mrow></msub>'
                   '<mo>+</mo><mi>δ</mi><msub><mi>d</mi><mi>p</mi></msub><mo>+</mo><msup><mi>β</mi><mo>⊤</mo></msup><msub><mi mathvariant="bold">x</mi><mrow><mi>p</mi><mi>m</mi></mrow></msub>'
                   '<mo>+</mo><msub><mi>u</mi><mi>p</mi></msub><mo>+</mo><msub><mi>ε</mi><mrow><mi>p</mi><mi>m</mi></mrow></msub><mo>;</mo><mspace width="0.6em"/>'
                   '<msub><mi>M</mi><mn>1</mn></msub><mo>:</mo><mo>+</mo><munder><mo>∑</mo><mi>k</mi></munder><msub><mi>θ</mi><mrow><mi>r</mi><mo>(</mo><mi>p</mi><mo>)</mo><mi>k</mi></mrow></msub>'
                   '<msub><mi>s</mi><mrow><mi>k</mi><mi>m</mi></mrow></msub><mo>;</mo><mspace width="0.6em"/><msub><mi>M</mi><mn>2</mn></msub><mo>:</mo><mo>+</mo>'
                   '<munder><mo>∑</mo><mi>k</mi></munder><msub><mi>v</mi><mrow><mi>p</mi><mi>k</mi></mrow></msub><msub><mi>s</mi><mrow><mi>k</mi><mi>m</mi></mrow></msub>'),
           r"M_0: y_{pm}=\alpha_{r(p)}+\delta d_p+\beta^\top\mathbf{x}_{pm}+u_p+\varepsilon_{pm};\; M_1: +\sum_k\theta_{r(p)k}s_{km};\; M_2: +\sum_k v_{pk}s_{km}",
           "M0: y = alpha_role + delta*depth + beta'x + u_p + eps;  M1: + sum_k theta_role,k s_k;  M2: + sum_k v_pk s_k (player random slopes)")
    doc.p("M1 adds role-specific slopes θ on own-team style; M2 adds player-specific random slopes v. By the keep rule M1 must beat M0, and M2 must beat "
          "M1, in every fold.")
    kt = P.load("app/data/results.json")["v1"]["keep_table"]
    rows = []
    for i, r in enumerate(kt):
        rows.append([R(f"v1/keep_table/{i}/y", "s"), R(f"v1/keep_table/{i}/kept", "s"), R(f"v1/keep_table/{i}/M1_beats_M0_all_folds", "s"),
                     P.d("(a+b+c+d+e)/5", {k: R(f"v1/keep_table/{i}/M0_fold{j}", ".4f") for j, k in enumerate("abcde")}, ".4f"),
                     P.d("(a+b+c+d+e)/5", {k: R(f"v1/keep_table/{i}/M1_fold{j}", ".4f") for j, k in enumerate("abcde")}, ".4f")])
    doc.table("sf1", "System fit v1: model kept by the keep rule for each outcome, whether M1 beat M0 in all folds, and the mean fold RMSE of M0 and M1.",
              ["Outcome", "Kept", "M1 beats M0 in all folds", "M0 mean RMSE", "M1 mean RMSE"], rows)
    ic = "data/system_fit/identification_check.csv"
    doc.p(f"M0 was kept for every outcome ([[tab:sf1]]), so the registered verdict is FAILURE. An identification check refitted M1 with own-team "
          f"style replaced by its opponent-induced component: of {P.agg(ic, None, 'count', fmt='d')} role-by-axis terms, "
          f"{P.agg(ic, None, 'count', where='same_sign=True', fmt='d')} kept their sign; "
          f"{P.agg(ic, None, 'count', where='q:lo95_main > 0 or hi95_main < 0', fmt='d')} intervals in the main fit and "
          f"{P.agg(ic, None, 'count', where='q:lo95_oppinduced > 0 or hi95_oppinduced < 0', fmt='d')} in the opponent-induced fit excluded zero, "
          f"about what chance produces across this many terms, so the check gives no consistent role-by-style pattern.")
    doc.sec("The mover test", "movers")
    rows = []
    for m in ("M0 (kept)", "B1", "B2", "B3"):
        rows.append([m, R(f"movers/results/primary/rmse/{m}", ".4f"), R(f"movers/results/primary/rmse_ci95/{m}/0", ".4f"), R(f"movers/results/primary/rmse_ci95/{m}/1", ".4f")])
    doc.table("movers", "Pre-registered mover test (primary outcome: rating value per 90 after the move): RMSE of each forecast with 95% bootstrap "
              "intervals. B1 = pre-move value, B2 = new team's role average, B3 = the best of the registered shrinkage baselines.",
              ["Method", "RMSE", "Lower 95%", "Upper 95%"], rows)
    diff, lo, hi, n = (R("movers/results/primary/diff_vs_best", ".4f"), R("movers/results/primary/diff_ci95/0", ".4f"),
                       R("movers/results/primary/diff_ci95/1", ".4f"), R("movers/results/primary/n", "d"))
    doc.p(f"Players who changed club between consecutive seasons with enough minutes on both sides (n = {n}) were forecast from their pre-move "
          f"data by the kept model M0, which has no team terms, and by three baselines ([[tab:movers]], [[fig:movers]]). M0 had the lowest RMSE of every "
          f"method; the registered success condition required the 95% interval of its difference to the best baseline to lie below zero. The difference "
          f"was {diff} with interval [{lo}, {hi}], so the verdict is {R('movers/results/primary/verdict', 's')}. For the secondary outcomes M0 "
          f"also had the lowest pooled RMSE except for carries, where the B3 baseline was lower (Appendix C). The exploratory M1 forecast was worse than M0 (difference {R('movers/results/exploratory_M1/y1_rating_p90/M1_minus_M0/diff', '+.4f')}, "
          f"interval [{R('movers/results/exploratory_M1/y1_rating_p90/M1_minus_M0/ci95/0', '+.4f')}, {R('movers/results/exploratory_M1/y1_rating_p90/M1_minus_M0/ci95/1', '+.4f')}]).")
    doc.fig("movers", "reports/visuals/movers/mover_rmse_by_method.png",
            "Mover test: RMSE of post-move value forecasts by method with bootstrap intervals. Data: per-mover forecasts and outcomes (pre-registered test).")
    pm = "data/system_fit/movers/per_mover.csv"
    sd_a = P.agg(pm, "actual", "std", where="y=y1_rating_p90", fmt=".4f")
    sd_f = P.agg(pm, "M0 (kept)", "std", where="y=y1_rating_p90", fmt=".4f")
    doc.p(f"**Variance diagnostic.** Across movers the actual post-move values have a standard deviation of {sd_a}, the M0 forecasts {sd_f}: shrinkage "
          f"compresses the forecasts to {P.d('b/a', {'a': sd_a, 'b': sd_f}, 'pct0')} of the actual spread, so errors are dominated by the movers whose "
          f"value changed most. [[tab:misses]] lists the largest misses.")
    df = P.load(pm)
    d1 = df[df.y == "y1_rating_p90"].copy()
    d1["e"] = d1["err M0 (kept)"].astype(float).abs()
    rows = []
    for i in d1.sort_values("e", ascending=False).index[:6]:
        rows.append([P.v(pm, f"player_name@#{i}", "s"), P.v(pm, f"old_team@#{i}", "s"), P.v(pm, f"new_team@#{i}", "s"), P.v(pm, f"pre_move@#{i}", ".3f"),
                     P.v(pm, f"M0 (kept)@#{i}", ".3f"), P.v(pm, f"actual@#{i}", ".3f")])
    doc.table("misses", "Largest absolute M0 forecast errors in the mover test (rating value per 90).", ["Player", "From", "To", "Pre-move", "M0 forecast", "Actual"], rows)
    se = P.d("(hi-lo)/(2*1.959964)", {"hi": hi, "lo": lo}, ".5f", "bootstrap standard error implied by the 95% interval")
    nn = P.d("n*((1.959964+0.841621)*se/abs(d))**2", {"n": n, "se": se, "d": diff}, "int", "movers needed for 80% power at alpha 0.05, two-sided")
    doc.p(f"**Power analysis (post-hoc, EXPLORATORY).** The interval implies a standard error of {se} for the difference at n = {n}. If the observed "
          f"difference were the true one, a two-sided test at the five percent level would need about {nn} movers for eighty percent power, under the "
          f"usual assumption that the standard error scales with the inverse square root of n. The mover test was underpowered for an effect of "
          f"this size; this calculation was not registered.")
    doc.sec("System fit v2: instruments and manager changes", "sf2")
    doc.p("v2 attacked identification directly. **Design A** (control function): a team's in-match style is endogenous to its players, so the "
          "opponent's pre-match induced effect on each axis (and its role interactions) instruments the team's style in a first stage; the residual "
          "v̂ enters the outcome equation ([[eq:cf]]):")
    doc.eq("cf", M('<msub><mi>s</mi><mrow><mi>k</mi><mi>m</mi></mrow></msub><mo>=</mo><msup><mi>π</mi><mo>⊤</mo></msup><msub><mi mathvariant="bold">z</mi><mi>m</mi></msub>'
                   '<mo>+</mo><msub><mi>v</mi><mrow><mi>k</mi><mi>m</mi></mrow></msub><mo>,</mo><mspace width="0.6em"/><msub><mi>y</mi><mrow><mi>p</mi><mi>m</mi></mrow></msub>'
                   '<mo>=</mo><mo>…</mo><mo>+</mo><msub><mi>θ</mi><mrow><mi>r</mi><mi>k</mi></mrow></msub><msub><mi>s</mi><mrow><mi>k</mi><mi>m</mi></mrow></msub>'
                   '<mo>+</mo><mi>ρ</mi><msub><mover><mi>v</mi><mo>^</mo></mover><mrow><mi>k</mi><mi>m</mi></mrow></msub><mo>+</mo><msub><mi>ε</mi><mrow><mi>p</mi><mi>m</mi></mrow></msub>'),
           r"s_{km}=\pi^\top\mathbf{z}_m+v_{km},\quad y_{pm}=\dots+\theta_{rk}s_{km}+\rho\hat v_{km}+\varepsilon_{pm}",
           "s_km = pi'z_m + v_km;  y_pm = ... + theta_rk s_km + rho v_hat_km + eps")
    rows = []
    for t in ("own1", "own2"):
        rows.append([t, R(f"v2/first_stage_F/{t}/axis1_instruments", ".2f"), R(f"v2/first_stage_F/{t}/axis2_instruments", ".2f")])
    doc.table("fstage", "First-stage strength of the instruments (cluster-robust Wald statistic divided by the number of instruments) for the pooled "
              "axis terms. own1 / own2 = the team's in-match axis 1 / axis 2.", ["Endogenous term", "Axis-1 instruments F", "Axis-2 instruments F"], rows)
    doc.p(f"The registered strength rule was “{P.v('config/system_fit_v2_preregistration.json', 'registration/A_iv_design_primary/instrument_strength_rule', 's')}”. "
          f"Neither pooled axis term reached it with its own instruments ([[tab:fstage]], [[fig:fstage]]), so the verdict is "
          f"{R('v2/primary_test/verdict', 's')} [@staiger1997]. **Design B** (event study): around {R('v2/event_study_counts/n_events', 'd')} mid-season "
          f"manager changes ({R('v2/event_study_counts/n_players', 'd')} players), the change in player output was compared with a placebo distribution "
          f"of breakpoints in teams without a change ([[tab:es]]).")
    doc.fig("fstage", "reports/visuals/system_fit_v2/first_stage_strength.png",
            "First stage: team in-match style against the opponent's pre-match induced effect on that axis, with the strength statistic. Data: development player-matches.")
    es = P.load("app/data/results.json")["v2"]["event_study_vs_placebo"]
    rows, ein = [], {}
    for j, k in enumerate(es):
        e, l_, h_ = (R(f"v2/event_study_vs_placebo/{k}/estimate", ".4f"), R(f"v2/event_study_vs_placebo/{k}/placebo_p2_5", ".4f"),
                     R(f"v2/event_study_vs_placebo/{k}/placebo_p97_5", ".4f"))
        ein[f"e{j}"], ein[f"l{j}"], ein[f"h{j}"] = e, l_, h_
        rows.append([k, e, l_, h_])
    n_out = P.d(" + ".join(f"(e{j} < l{j} or e{j} > h{j})" for j in range(len(es))), ein, "d", "estimates outside their placebo range")
    n_est = P.d("len([" + ", ".join(f"e{j}" for j in range(len(es))) + "])", ein, "d", "number of estimates")
    doc.table("es", "Manager-change event study: estimated change in each outcome per unit change of the team's style on axis 1 or on axis 2 (ds1, ds2) against "
              "the 2.5th and 97.5th percentiles of placebo estimates.", ["Outcome | axis change", "Estimate", "Placebo 2.5%", "Placebo 97.5%"], rows)
    doc.p(f"Of the {n_est} estimates, {n_out} lie outside the placebo range, about what chance alone produces with this many comparisons "
          f"at the five percent level; the registered verdict is {P.v('app/data/models.json', 'models/' + str(idx(P.load('app/data/models.json')['models'], id='sf_v2_es')) + '/verdict', 's')}.")
    doc.sec("System fit v3: profiles and mismatch, and the robustness checks", "sf3")
    doc.p(f"v3 moved from value to profile. **H-A** predicts a mover's post-move zone profile P3 as a blend of his pre-move profile and the new team's "
          f"template for his role, and compares its distance to the actual profile with the unchanged pre-move profile P1. **H-B** regresses the M0 "
          f"residual on the mismatch between the player's profile and the new team's template, weighted by post-move minutes. Both were SUCCESS on the "
          f"previously used mover sample: the mean distance fell from {R('v3/h_a/full/mean_distance/P1', '.3f')} (P1) to {R('v3/h_a/full/mean_distance/P3', '.3f')} "
          f"(P3), and the H-B slope was {R('v3/h_b/primary/slope', '.4f')} with interval [{R('v3/h_b/primary/slope_ci95/0', '.4f')}, {R('v3/h_b/primary/slope_ci95/1', '.4f')}].")
    doc.p(f"Exploratory robustness checks (labelled as such before running) changed the interpretation of both. For H-A, blending with the **league** "
          f"template of the role instead of the new team's gave a mean distance of {R('v3_robust/h_a/control/full/mean_d_P3_league', '.3f')} against "
          f"{R('v3_robust/h_a/control/full/mean_d_P3', '.3f')}: the profile moves toward the role norm, not toward the new team ([[fig:h_a]]). For H-B, "
          f"mismatch correlates {R('v3_robust/h_b/correlations/mismatch~unusualness', '.2f')} with how unusual the player's profile is against every club; "
          f"in a combined model the unusualness slope is {R('v3_robust/h_b/fits/d: combined/coef/unusualness/slope', '.4f')} "
          f"[{R('v3_robust/h_b/fits/d: combined/coef/unusualness/ci95/0', '.4f')}, {R('v3_robust/h_b/fits/d: combined/coef/unusualness/ci95/1', '.4f')}] and the "
          f"relative mismatch slope {R('v3_robust/h_b/fits/d: combined/coef/relative_mismatch/slope', '.4f')} "
          f"[{R('v3_robust/h_b/fits/d: combined/coef/relative_mismatch/ci95/0', '.4f')}, {R('v3_robust/h_b/fits/d: combined/coef/relative_mismatch/ci95/1', '.4f')}]: "
          f"unusual players do worse after a move, whatever the new team ([[fig:h_b]]). A confirmatory test of this reading (H-C) is registered for "
          f"fresh data.")
    doc.fig("h_a", "reports/visuals/system_fit_v3_robust/h_a_control_and_placebo.png",
            "H-A robustness (exploratory): distance of the predicted to the actual profile for the new-team blend, the league-template blend and random-team placebos. Data: the movers' zone profiles.")
    doc.fig("h_b", "reports/visuals/system_fit_v3_robust/h_b_coefficients.png",
            "H-B slopes with and without controls for unusualness and for the change in team level (exploratory). Data: movers' M0 residuals and profiles.")
    doc.sec("Sensitivity to pv-v1.2", "sens")
    sb = J(P, "data/model/pv_v1_2/sensitivity/b_movers.json")
    doc.p(f"All system-fit analyses used pv-v1.1. Re-running them on pv-v1.2 (EXPLORATORY; registered results unchanged): the v1 keep decision does not "
          f"change (conclusion changes = {P.v('data/model/pv_v1_2/sensitivity/a_cv_keep.json', 'conclusion_changes', 's')}); H-B keeps its sign and "
          f"interval; but the **mover test flips**: the difference to the best baseline becomes {sb('diff_vs_best', '.4f')} with interval "
          f"[{sb('diff_ci95/0', '.4f')}, {sb('diff_ci95/1', '.4f')}], which excludes zero, so the registered rule applied to pv-v1.2 would have given "
          f"SUCCESS (success = {sb('success', 's')}). Because pv-v1.2 was defined after the mover test was scored, this result is exploratory and does "
          f"not change the registered verdict; it is consistent with the power analysis above.")
    doc.sec("Synthesis", "synth")
    mods = {m["id"]: i for i, m in enumerate(P.load("app/data/models.json")["models"])}
    Mo = J(P, "app/data/models.json")
    rows = [[Mo(f"models/{mods[k]}/name", "s"), Mo(f"models/{mods[k]}/verdict", "s"), q] for k, q in [
        ("sf_v1", "Do role-by-style terms improve forecasts of player output?"), ("movers", "Does the no-system forecast beat baselines for movers?"),
        ("sf_v2_iv", "Does instrumented team style change player output?"), ("sf_v2_es", "Do manager changes shift player output beyond placebo?"),
        ("sf_v3_a", "Does a profile move toward the new team?"), ("sf_v3_b", "Does mismatch with the new team cost value?"),
        ("sf_v3_robust", "Are H-A and H-B about the new team?")]]
    doc.table("synth", "System-fit designs, the question each answers and its recorded verdict.", ["Design", "Verdict", "Question"], rows)
    doc.p("[[tab:synth]] brings the designs together. Four designs aimed at a system effect on value found none; the two that succeeded on profiles "
          "were explained, in exploratory checks, by the role norm and by unusualness rather than by the new team. Within the precision available, "
          "quality travels and the system does not measurably change it.")


# ---------------------------------------------------------------------------------------------- chapter 9
def ch9(doc, P):
    s1, s2, s4, s6 = (J(P, f"data/par/step{i}.json") for i in (1, 2, 4, 6))
    v2 = J(P, "data/par_v2/par_v2.json")
    doc.ch("Value to the club", "ch-9")
    doc.sec("Points per goal of difference", "ppg")
    doc.p(f"Possession value is in goal-probability units. To express it in league points we need two exchange rates. The first, b, is points per "
          f"goal of goal difference, estimated by ordinary least squares of team-season points on goal difference over "
          f"{s1('primary_ols/n', 'd')} development team-seasons ([[eq:b]]): b = {s1('primary_ols/slope', '.4f')} (95% interval "
          f"{s1('primary_ols/ci95/0', '.4f')} to {s1('primary_ols/ci95/1', '.4f')}, R² {s1('primary_ols/r2_centered', '.3f')}). A sensitivity analysis "
          f"with independent Poisson goals gives a mean marginal value of {s1('sensitivity_poisson/mean', '.3f')} (range {s1('sensitivity_poisson/min', '.3f')} "
          f"to {s1('sensitivity_poisson/max', '.3f')} across teams). The rule of thumb of total points over total goals ({s1('rule_of_thumb/pooled/points_per_goal', '.3f')}) "
          f"lies outside the interval of b ([[fig:ptsgd]]).")
    doc.eq("b", M('<msub><mtext>points</mtext><mi>t</mi></msub><mo>=</mo><msub><mi>α</mi><mi>b</mi></msub><mo>+</mo><mi>b</mi><mo>⋅</mo><msub><mtext>GD</mtext><mi>t</mi></msub>'
                  '<mo>+</mo><msub><mi>e</mi><mi>t</mi></msub><mo>,</mo><mspace width="0.6em"/><msub><mtext>xGD</mtext><mi>t</mi></msub><mo>=</mo><msub><mi>α</mi><mi>k</mi></msub>'
                  '<mo>+</mo><mi>k</mi><mo>⋅</mo><msub><mi>V</mi><mi>t</mi></msub><mo>+</mo><msub><mi>u</mi><mi>t</mi></msub>'),
           r"\mathrm{points}_t=\alpha_b+b\cdot\mathrm{GD}_t+e_t,\quad \mathrm{xGD}_t=\alpha_k+k\cdot V_t+u_t",
           "points_t = alpha_b + b*GD_t + e_t;  xGD_t = alpha_k + k*V_t + u_t")
    doc.fig("ptsgd", "reports/visuals/par/points_vs_goal_difference.png",
            "League points against goal difference with the OLS fit and its interval, development team-seasons. Data: verified match results.")
    doc.sec("Value to goals, and the amendment", "k")
    doc.p(f"The second rate, k, converts summed possession value V_t into goals, using team-season non-penalty xG difference (xGD) as the target. The "
          f"registered fit was through the origin; it gave k = {s2('no_intercept/slope', '.4f')} (interval {s2('no_intercept/ci95/0', '.4f')} to "
          f"{s2('no_intercept/ci95/1', '.4f')}, R² {s2('no_intercept/r2_centered', '.3f')}) because every team accumulates positive value (the restart and "
          f"period-start credits of Section 5.3). **Amendment 1** ({P.sha('config/par_diamonds_amendment1.json')}…, labelled, registered k kept and "
          f"reported) fits k with an intercept: k = {s2('with_intercept/slope', '.4f')} (interval {s2('with_intercept/ci95/0', '.4f')} to "
          f"{s2('with_intercept/ci95/1', '.4f')}, R² {s2('with_intercept/r2_centered', '.3f')}); summed value and xGD correlate "
          f"{s2('corr_pv_sum_vs_npxgd', '.3f')}. Rankings are identical under both; only the scale differs.")
    doc.sec("Replacement and average levels; PAR and PAA", "par")
    doc.p("For a player with value per 90 v, minutes m and position group g with replacement level r_g and average level a_g (minutes-weighted value "
          "per 90 of regulars), points above replacement and above average are ([[eq:par]]):")
    doc.eq("par", M('<mi>PAR</mi><mo>=</mo><mo>(</mo><mi>v</mi><mo>−</mo><msub><mi>r</mi><mi>g</mi></msub><mo>)</mo><mo>⋅</mo><mfrac><mi>m</mi><mn>90</mn></mfrac>'
                    '<mo>⋅</mo><mi>k</mi><mo>⋅</mo><mi>b</mi><mo>,</mo><mspace width="0.6em"/><mi>PAA</mi><mo>=</mo><mo>(</mo><mi>v</mi><mo>−</mo><msub><mi>a</mi><mi>g</mi></msub>'
                    '<mo>)</mo><mo>⋅</mo><mfrac><mi>m</mi><mn>90</mn></mfrac><mo>⋅</mo><mi>k</mi><mo>⋅</mo><mi>b</mi>'),
           r"\mathrm{PAR}=(v-r_g)\cdot\frac{m}{90}\cdot k\cdot b,\quad \mathrm{PAA}=(v-a_g)\cdot\frac{m}{90}\cdot k\cdot b",
           "PAR = (v - r_g) * m/90 * k * b;  PAA = (v - a_g) * m/90 * k * b")
    rr = "data/par_v2/par_v2.json"
    doc.p(f"PAR per 38 matches replaces m/90 by 38. The replacement level is the value of fringe players (player-team-seasons with "
          f"{P.rx(rr, 'rule/a_replacement', r'rows with (\d+)-(\d+) minutes', 1)} to {P.rx(rr, 'rule/a_replacement', r'rows with (\d+)-(\d+) minutes', 2)} "
          f"minutes); v2 pools both development seasons and shrinks the fringe rate R_raw (fringe minutes M) toward the group mean G with a pseudo-count "
          f"of λ = {P.rx(rr, 'rule/a_replacement', r'\+ (\d+) x G')} minutes ([[eq:repl]]). Intervals are 90% percentile intervals over draws that "
          f"resample the player's matches and draw b and k from their sampling distributions.")
    doc.eq("repl", M('<msub><mi>r</mi><mi>g</mi></msub><mo>=</mo><mfrac><mrow><mi>M</mi><msub><mi>R</mi><mtext>raw</mtext></msub><mo>+</mo><mi>λ</mi><mi>G</mi></mrow>'
                     '<mrow><mi>M</mi><mo>+</mo><mi>λ</mi></mrow></mfrac>'), r"r_g=\frac{M R_{\mathrm{raw}}+\lambda G}{M+\lambda}", "r_g = (M R_raw + lambda G) / (M + lambda)")
    L = "data/par_v2/levels_v2.csv"
    rows = [[g, P.v(L, f"fringe_n@group={g}", "d"), P.v(L, f"replacement_raw_p90@group={g}", ".4f"), P.v(L, f"group_mean_p90@group={g}", ".4f"),
             P.v(L, f"replacement_v2_p90@group={g}", ".4f")] for g in ("GK", "CB", "FB", "DM/CM", "AM", "W", "ST")]
    doc.p("[[tab:levels]] gives the replacement levels per group.")
    doc.table("levels", "Replacement levels (PAR v2): fringe players per group, their raw rate, the group mean and the shrunk replacement level, value per 90.",
              ["Group", "Fringe players", "Raw fringe rate", "Group mean", "Replacement (v2)"], rows)
    doc.sec("Validation", "parval")
    doc.p(f"Three checks were registered. (i) Team: squad PAR plus a replacement-squad baseline against actual points. With the registered baseline of "
          f"twenty points the mean absolute error was {v2('b_team_baseline/v1/mae', '.1f')}; PAR v2 estimates the baseline from the data as "
          f"c = {v2('b_team_baseline/c', '.1f')} (95% interval {v2('b_team_baseline/c_ci95/0', '.1f')} to {v2('b_team_baseline/c_ci95/1', '.1f')}), and the "
          f"error falls to {v2('b_team_baseline/v2/mae', '.1f')} (correlation {v2('b_team_baseline/v2/r', '.3f')}; [[fig:teampar]]). (ii) Stability: PAR "
          f"per 90 in one season correlates {s4('amended/validation_ii_stability/pearson_r', '.3f')} with the next "
          f"(n = {s4('amended/validation_ii_stability/n', 'd')}). (iii) Position: “{s4('amended/position_note', 's')}”.")
    doc.fig("teampar", "reports/visuals/par/team_par_vs_points.png",
            "Squad PAR plus a replacement-level baseline against actual points per development team-season. Data: PAR (amended k) and the league tables.")
    doc.fig("partop", "reports/visuals/par/par_top20_2025-26.png",
            "Top twenty players by points above replacement, 2025-26, with 90% intervals (match bootstrap and uncertainty in b and k). Data: PAR, pv-v1.2 rating values.")
    doc.sec("Club metrics and the departure tool", "clubs")
    bd = "departures_named/Bruno Fernandes 2025-26 Man Utd/amended"
    doc.p(f"Per club and season the app reports summed PAR, the most valuable player and his share of positive squad PAR (dependency), and positional "
          f"strength in points per 38 against a league-average group ({P.v('data/par/step5.json', 'n_team_seasons', 'd')} team-seasons). The departure "
          f"tool computes the points lost if a player's minutes were played by a fringe player (PAR), an average regular (PAA) or a named player. For "
          f"example, for Bruno Fernandes in 2025-26 ({s4(f'{bd}/minutes', 'int')} minutes) a fringe replacement would cost "
          f"{s4(f'{bd}/vs_replacement/points', '.1f')} points (90% interval {s4(f'{bd}/vs_replacement/lo90', '.1f')} to {s4(f'{bd}/vs_replacement/hi90', '.1f')}) "
          f"([[fig:partop]]).")
    doc.sec("Diamonds and the retro check", "diamonds")
    rc1, rc2 = "d_diamonds/retro_check_v1", "d_diamonds/retro_check_v2"
    rows = []
    for lab, rc in (("v1 rule (outside the season's top six)", rc1), ("v2 rule (outside the big six)", rc2)):
        rows.append([lab, v2(f"{rc}/diamonds/top20", "d"), v2(f"{rc}/diamonds/n_900_next", "d"), v2(f"{rc}/non_diamonds/top20", "d"),
                     v2(f"{rc}/non_diamonds/n_900_next", "d"), v2(f"{rc}/difference/value", "+.3f"), v2(f"{rc}/difference/ci95_newcombe/0", "+.3f"),
                     v2(f"{rc}/difference/ci95_newcombe/1", "+.3f")])
    s6f = "data/par/step6.json"
    top = P.rx(s6f, "rule/retro_check/outcome", r"top (\d+)%")
    mn = P.rx(s6f, "rule/eligible", r">= (\d+) minutes")
    age = P.rx(s6f, "rule/eligible", r"age <= (\d+)")
    doc.table("retro", f"Retro check of the 2024-25 diamonds list (built with 2024-25 data only): share of players in the top {top}% of their position "
              f"by value per 90 in 2025-26 among those with at least {mn} minutes, diamonds against other eligible players, with the Newcombe 95% interval of the difference.",
              ["List rule", "Diamonds in top group", "Diamonds n", "Others in top group", "Others n", "Difference", "Lower 95%", "Upper 95%"], rows)
    doc.p(f"Diamonds are players aged {age} or under outside the leading clubs, ranked by forecast PAR per 38 from the mover-test M0 model "
          f"({s6('main/n_900', 'd')} players with at least {mn} minutes in 2025-26; {s6('main/n_eligible', 'd')} eligible under the v1 rule). The retro check "
          f"([[tab:retro]]) is positive under both rules but its interval includes zero: an early sign, not proven (EXPLORATORY). [[fig:dcards]] shows "
          f"the 2025-26 list.")
    doc.fig("dcards", "reports/visuals/par/diamonds_cards_2025-26.png",
            "Diamonds 2025-26 as game-style cards: on-ball value rating (the earlier OVR), forecast PAR per 38, risk tags and the role they play like. Data: PAR v1 diamonds list.")
    import content4
    content4.club_value(doc, P)
