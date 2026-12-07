# [TITLE]

**[AUTHOR NAME]**, [AFFILIATION]  
Date: 2026-12-06  
Data version: pl-2024-27-v1  
Repository commit: 206f0cc


# Abstract

Does the tactical system of a football team change how much value a player adds, and can a player's performance at another club be predicted? This report studies both questions on 860 verified English Premier League matches (1,311,615 events) from the 2024-25 and 2025-26 seasons and the first rounds of 2026-27, using event data only. We build and validate action models (expected goals, expected pass completion and a VAEP-style possession-value model), a team-context layer (possession phases, style descriptors and a Kalman-filtered dynamic style rating with opponent effects), position-specific player measures with split-half reliability, and a points-above-replacement (PAR) conversion that expresses possession value in league points. Every confirmatory claim was pre-registered with a settings hash and scored once on held-out data; exploratory and post-hoc analyses are labelled as such. The models beat their baselines on unseen matches, and the style ratings forecast a team's next match better than averages, but four system-fit designs (a mixed model with role-by-style interactions, a mover test, an instrumental-variable control function and a manager-change event study) found no detectable effect of a team's system on player value. In the pre-registered mover test (n = 52) the no-system shrinkage forecast had the lowest error (RMSE 0.0615 against 0.0687 for the best baseline), but the 95% interval of the difference [-0.0148, 0.0007] included zero, so the registered verdict is FAILURE. A player's playing profile after a move drifts toward the norm of his role rather than toward the new team. Squad PAR tracks the league table: with a fringe-squad floor estimated from the data, it misses actual points by 8.1 on average. We conclude that, within the precision available from two and a half seasons of event data, quality travels and system fit is not measurable; several confirmatory tests are registered and await fresh matches.


# 1 Introduction

Clubs pay for players on the assumption that what a player did at one club predicts what he will do at the next, and coaches argue that this transfer of performance depends on whether the player fits the new team's system. The first claim is the basis of every scouting model; the second is widely asserted and rarely tested [CITATION NEEDED]. This report asks two questions. **RQ1:** does a player's output, measured as possession value per 90 minutes and related on-ball measures, depend on the tactical system of the team he plays for? **RQ2:** can a player's performance at another club be predicted, and if so, does knowledge of the new club's system improve the prediction?

Answering either question requires three things that are not standard: an action-valuation model whose outputs are trustworthy on matches it has not seen; a quantitative, opponent-adjusted description of each team's style that is available before a match; and a testing protocol that prevents the analyst from finding the effect he is looking for by trying enough specifications. The work reported here builds all three on event data collected and verified for this project, and then confronts the two questions with four independent designs.


## 1.1 Contributions

- A verified, frozen event-data set of the Premier League with every parsed team and player statistic compared against the source page (Chapter 3).
- Validated action models: expected goals (xG), expected pass completion (xPass) with an explicit treatment of end-point leakage, and a VAEP-style possession-value model with rating variants that remove outcome noise from shots, restarts and penalties (Chapter 5).
- A team-context layer with documented possession-phase rules and a dynamic state-space style rating that separates a team's own style from the effect it induces on opponents (Chapter 6).
- Position-specific player measures with split-half reliability, and descriptive measures of risk, turnover danger, transitions and promising attacks ended, each with its reliability stated (Chapter 7).
- Four pre-registered system-fit designs, with their robustness checks and sensitivity analyses (Chapter 8).
- A points-above-replacement conversion with uncertainty intervals, validated against the league table, and its use for departures and shortlists (Chapter 9).
- A reproducible pipeline in which every number of this report is read from a saved output, with a provenance table (Appendix G).


## 1.2 Summary of findings


**Table 1.** Recorded verdicts of every model and test, as written to app/data/models.json by the pipeline. Verdict wording is the registered one: SUCCESS, FAILURE, NOT TESTABLE, EXPLORATORY or DESCRIPTIVE.

| Model or test | Verdict | Note |
|---|---|---|
| xG (xg-v1.2) | SUCCESS | beats both baselines on the held-out 2026-27 rounds 1-10 (scored once) |
| Possession value (pv-v1 / v1.1) | SUCCESS | beats the xT grid and location-only baselines on 2026-27 rounds 1-10 (scored once) |
| xPass (xpass-v1) | SUCCESS | beats pass-type baselines on 2026-27 rounds 1-10; team context added nothing |
| Style ratings (style-ratings-v1) | SUCCESS | the filter beats season, last-5 and league means on every axis in 2026-27 rounds 1-10; removing the opponent term worsens it |
| Roles (roles-v1) | DESCRIPTIVE | unsupervised; validated by stability (bootstrap ARI), not a prediction test |
| System fit v1 (pre-registered) | FAILURE | own-team style terms (M1) never beat the no-system model (M0) in cross-validation; M0 kept for all six outcomes |
| Mover test (pre-registered) | FAILURE | M0 vs best baseline RMSE difference -0.0072, 95% interval [-0.0148, +0.0007] (52 movers) |
| System fit v2: IV design (pre-registered) | NOT TESTABLE | both style axes had weak instruments |
| System fit v2: manager-change event study (pre-registered, secondary) | FAILURE | primary outcome inside the placebo range on both axes (1 of 12 outcome-axis cells beyond placebo: defensive actions, axis 2) |
| System fit v3 H-A: profile follows the new system | SUCCESS | pre-registered, previously used sample; exploratory robustness: the league-role template does at least as well as the new team's |
| System fit v3 H-B: mismatch costs value | SUCCESS | pre-registered, previously used sample; exploratory robustness: not specific to the new team (random-team placebo at the 19th percentile) |
| System fit v3 robustness | EXPLORATORY | shrinkage control, placebos and confounder checks; registered verdicts unchanged |

Table 1 lists the verdicts. In short, the measurement models pass their tests (xG, xPass, possession value and the style ratings are SUCCESS); every design aimed at RQ1 returns FAILURE or NOT TESTABLE; and for RQ2 the best forecast of a mover's value is his own record shrunk toward the norm of his role, which had the lowest error of every method but not by a margin the registered test could distinguish from zero. The two system-fit v3 hypotheses were SUCCESS on a previously used sample, but exploratory robustness checks attribute both to effects that do not involve the new team (Section 8.4).


## 1.3 Structure of the report

Chapter 2 reviews related work. Chapter 3 describes the data and Chapter 4 the general methodology. Chapters 5 to 7 present the action models, the team-context layer and the player measures. Chapter 8 reports the system-fit designs and Chapter 9 the conversion to league points. Chapter 10 discusses validity and limitations and Chapter 11 concludes. The appendices list every pre-registration, the commit history, full tables, reproduction steps, a glossary and the provenance of every number.


# 2 Related work


## 2.1 Possession value and action valuation

Valuing individual actions by their effect on the probability of scoring and conceding was formalised in the VAEP framework (Decroos et al., 2019), which labels each action by whether its team scores or concedes within the next actions and values the action as the change in these probabilities. Expected possession value models extend the idea with spatio-temporal tracking data and a decomposition of the possession into pass, drive and shot options (Fernández et al., 2021). Without tracking data, as here, only the VAEP family is available; our possession-value model follows it closely (Section 5.3).


## 2.2 Expected goals and expected threat

Expected-goals (xG) models estimate the probability that a shot is scored from features known before the shot. Expected threat (xT) values ball locations by the probability that possession from there leads to a goal, computed on a grid by value iteration over observed moves and shots (Singh, 2018). We use xG as an input to possession value and xT as a baseline for it. The general form of xG models as calibrated classifiers of shot outcomes is standard practice in the field [CITATION NEEDED].


## 2.3 Team style and dynamic ratings

Dynamic models of team strength treat a team's attacking and defensive abilities as latent states that evolve over time. Dixon and Coles (Dixon and Coles, 1997) model scores with team-specific parameters down-weighted by age; Koopman and Lit (Koopman and Lit, 2015) use a dynamic bivariate Poisson model whose states follow random walks and are estimated by Kalman-type filtering (Kalman, 1960). Our style ratings transfer this state-space machinery from strength to style: each team has a latent own-style state and a latent state for the effect it induces on opponents (Section 6.2).


## 2.4 Player value above replacement

Expressing a player's contribution as wins or points above a replacement-level player is established in other sports: nflWAR estimates wins above replacement for American football from play-level expected points (Yurko et al., 2019). In football, expected goals above replacement has been proposed (Altman, n.d.), positional value has been quantified with a Skellam regression of goal difference on positional ratings (Pelechrinis and Winston, 2018), and a factor model separates player skill from team effects (Andorra and Göbel, 2024). Our PAR conversion (Chapter 9) follows the replacement-level logic of these works but estimates the goal-to-points and value-to-goals exchange rates from the league table.


## 2.5 Transfer and performance prediction

Predicting how a player performs after a transfer is a natural use of player ratings, and the claim that team context changes player output motivates factor models that separate the two (Andorra and Göbel, 2024). Published evaluations of transfer forecasts on held-out movers are rare [CITATION NEEDED]. Our mover test (Section 8.2) is a pre-registered out-of-sample evaluation of exactly this task.


## 2.6 Calibration, resampling and instruments

We report expected calibration error (ECE) alongside log loss because modern classifiers can rank well while being miscalibrated (Guo et al., 2017). Uncertainty is quantified with the bootstrap (Efron, 1979), resampling matches rather than events to respect within-match dependence. The instrumental-variable design of Section 8.3 is judged by first-stage strength because weak instruments bias two-stage estimates toward ordinary least squares and invalidate conventional inference (Staiger and Stock, 1997).


## 2.7 Pre-registration and reliability

Pre-registration, writing down hypotheses, data and analysis before seeing outcomes, separates confirmatory from exploratory research (Nosek et al., 2018). We register every confirmatory test with a hash of its settings file, run it once and record the result even when it fails. Reliability of player measures is estimated by split-half correlation between odd and even matches, stepped up to the full season with the Spearman-Brown formula (Spearman, 1910; Brown, 1910). The models are fitted with scikit-learn (Pedregosa et al., 2011) and statsmodels (Seabold and Perktold, 2010).


# 3 Data


## 3.1 Source and collection

The data are the match-centre pages of a public football statistics website (WhoScored), which embed each match's event stream with coordinates and qualifiers. Pages were saved manually by the project owner from a normal browser session and parsed offline; no access control, rate limit or other protection was bypassed, and the collection tool's rules (one request at a time, cache every response, stop on any block) are recorded in the repository README. The project owner reports holding written research permission from the data owner for private research; the pages, and any derived data that would substitute for them, are not redistributed (Section 3.6).

The frozen data version pl-2024-27-v1 contains 860 matches that passed every check: 380 in 2024-25, 380 in 2025-26 and 100 in 2026-27, with 1,311,615 events from 860 raw files. Pages saved twice or superseded were set aside, not deleted (duplicate 5, superseded 1).


## 3.2 Parsing

Each page is parsed into an events table (one row per event, with team, player, minute and second, period, type, outcome, qualifiers and start and end coordinates), a lineups table and a match table. Coordinates are converted from the source's percentage scale to metres on a standard pitch, with each team attacking left to right. Event identifiers are made unique by match, team and team event number.


## 3.3 Verification


**Table 2.** Verification of parsed statistics against the totals printed on each match page (QA check 27). Every team and player statistic of the verified list (passes, shots, tackles attempted, touches, interceptions, clearances, fouls, offsides, dribbles attempted, aerial duels and aerial duels won) is recomputed from the events and compared with the page.

| Season | Matches passing | Comparisons | Team | Player | Mismatches |
|---|---|---|---|---|---|
| 2024-25 | 380 | 175,428 | 8,360 | 167,068 | 0 |
| 2025-26 | 380 | 175,439 | 8,360 | 167,079 | 0 |
| 2026-27 | 100 | 46,200 | 2,200 | 44,000 | 0 |

Table 2 summarises the comparison. A match is quarantined if any verified statistic disagrees; none did. A further thirty checks cover file integrity, competition and season labels, fixtures per team and round, scores against goal events, line-ups, cards, periods, coordinates, pass lengths, shot locations and player identities; their results are in data/checks/qa_summary.csv and the accepted exceptions (for example cards without a recipient in the source) in data/checks/accepted_issues.csv. Figure 1 shows the comparison counts by statistic.


![Figure 1](../reports/visuals/data/verification_summary.png)

**Figure 1.** Verification: comparisons and mismatches per season and statistic, at team and player level. Data: QA check outputs for the frozen data version.


## 3.4 League-table check

The final tables of the two completed seasons were recomputed from the verified match scores (three points for a win, one for a draw). In 2024-25 the table sums to 1,047 points from 287 wins and 93 draws; in 2025-26 to 1,036 points from 276 wins and 104 draws. Every team plays every other twice and the fixture checks pass (Figure 2). The tables were not compared with an outside source.


![Figure 2](../reports/visuals/data/league_table_2025-26.png)

**Figure 2.** League table 2025-26 computed from the verified match results (points, goal difference, goals). Data: match table of the frozen data version.


## 3.5 The freeze, seasons and splits

The data were frozen on 2026-11-15 with a manifest hash (75a2e41d65d0…) and a hash of the raw files (1b8fb95c4250…); src/data_version.py refuses to regenerate the record if the manifest changes. Three splits are used throughout. The **development** seasons are 2024-25 and 2025-26: every choice of features, models, thresholds and rules is made on them, with cross-validation. The **test** season is 2026-27 rounds 1-10, saved before any model existed and scored once per model with a guard against rescoring. **Fresh data** are 2026-27 matches from the next round onwards: none had been saved when the confirmatory tests were registered (0 at registration), and the registered tests run once when enough such matches exist (Chapter 11).


## 3.6 Data rights and publication

The source's terms restrict reuse of its data. The repository therefore ignores data/ in version control, the app binds to the local machine only, and this report publishes aggregate model results, not the event data. A public version of this work would need either a licence for the event data or a re-run on an openly licensed data set; the methods do not depend on the source.


# 4 General methodology


## 4.1 Match-grouped cross-validation and fixed seeds

All model selection uses five-fold cross-validation on the development seasons with folds formed by match, so that no match contributes to both training and validation. The folds are generated once by xg_model.make_folds with seed 20241 and reused by every later model, so comparisons between models are paired by fold. For xG, the development set has 19,178 non-penalty shots in 760 matches. Seeds for inner splits, boosting and bootstraps are fixed per model and stored in its settings file.


## 4.2 The keep rule and the ECE tolerance

Probabilistic models are compared by log loss and expected calibration error. For a binary outcome with predictions p and outcomes o, the log loss is the mean negative log-likelihood and the ECE uses ten equal-width probability bins:


$$ \mathrm{ECE}=\sum_{b=1}^{B}\frac{n_b}{n}\,\lvert \bar o_b-\bar p_b\rvert \qquad (1) $$

where n_b is the number of predictions in bin b, and ō_b and p̄_b are the mean outcome and mean prediction in that bin (Equation 1). After xG v1 kept a feature group only if it reduced the mean log loss by a fixed percentage, a rule that rewards the size of an average gain rather than its consistency, every later model used the **keep rule**: a candidate is kept only if it beats the incumbent in all five folds and its pooled ECE is no more than a tolerance above the incumbent's. The rule as registered for turnover danger reads: “keep the model only if its log loss is lower than the baseline's in ALL 5 folds AND its pooled out-of-fold ECE (10 equal-width bins) <= baseline ECE + 0.002; otherwise use the baseline”. Where a rule is ambiguous about “no worse” calibration, the clarification that was applied is stated with the result (Section 5.2).


## 4.3 One-time test guards

Test-season scoring is performed by a dedicated stage that writes a file containing the settings hash and the time of scoring, and refuses to run if that file exists. When a stage crashed after scoring but before saving metrics (xPass v1), the metrics were recomputed once from the saved predictions, and the recomputation is recorded with the original hash (Section 5.2). Where a season had already been scored for an earlier version, later results on it are labelled as a second look rather than a clean test.


## 4.4 Pre-registration, settings hashes and amendments

Every confirmatory test is written to a configuration file before the data it uses are touched, committed on its own, and identified by the sha256 of that file. The analysis code verifies the hash before running. Amendments are new files or new commits that state what changed, why, and that no outcome had been seen; Appendix A lists every registration and amendment with its hash, commit, date and verdict. A test's verdict is one of SUCCESS, FAILURE or NOT TESTABLE; analyses that were not registered are labelled EXPLORATORY, and summaries that test nothing are DESCRIPTIVE (Nosek et al., 2018).


## 4.5 Bootstrap intervals

Intervals are percentile intervals from a non-parametric bootstrap (Efron, 1979) in which matches, not events or actions, are resampled, so that dependence within a match is preserved. Model-based intervals for player values refit the model on resampled development matches. For differences between methods evaluated on the same units (for example forecast errors of movers) the bootstrap resamples units and recomputes the difference, giving a paired interval.


## 4.6 Leave-player-out context

When team style is used to explain a player's output, the team's style in that match includes the player's own actions. To avoid this mechanical dependence, style axes are recomputed with the player's own events removed (leave-player-out). Across 24,425 player-matches the in-match axis values changed by a mean absolute 0.101 on axis 1 (standard deviation 0.991), and pre-match ratings by 0.054.


## 4.7 Split-half reliability

Reliability of a player measure is estimated by splitting each player-season's matches into odd and even halves in date order, computing the measure on each half, and correlating the halves across players; the bootstrap gives a 90% interval. The half-season correlation r is stepped up to the full season with the Spearman-Brown formula (Spearman, 1910; Brown, 1910):


$$ \rho_{SB}=\frac{2r}{1+r} \qquad (2) $$

Measures with a reliability below 0.4 are labelled low and hidden from the plain-language view of the app (Equation 2).


## 4.8 The Scout/Analyst consistency test

The app presents every result twice: as a plain sentence for scouts and as exact numbers for analysts. Each plain sentence is generated from numbers with written rules (config/app_v3.json), and returned together with those numbers; an automated test re-derives every word that depends on a number (for example “clearly worth it”, “very different”, “likely between X and Y”) and fails if a sentence contradicts its numbers. The test found one such contradiction in an earlier finding sentence, which was corrected (Section 7.5).


# 5 Action models


## 5.1 Expected goals (xG)

The xG model predicts the probability that a non-penalty shot is scored from information available before the shot: distance and visible angle to goal (natural cubic splines), body part, situation, assist type and, from version 1.1, features of the possession and the previous event. Player, team and opponent identity and anything describing the outcome (goal-mouth location, blocks, deflections) are never features. With features x and spline terms f_j the model is a logistic regression (Equation 3):


$$ P(G=1\mid \mathbf{x})=\sigma\big(\beta_0+\textstyle\sum_j f_j(x_j)\big),\quad \sigma(z)=\frac{1}{1+e^{-z}} \qquad (3) $$

**Versions.** xg-v1 kept only the base feature group because the two candidate groups missed its fixed size threshold; gradient boosting was rejected because it improved log loss by only 0.11% against a required one percent. xg-v1.1 replaced the size rule with the keep rule (better in all folds, ECE tolerance) and added two groups by forward selection. xg-v1.2 fixed an unstable free-kick coefficient: the previous-event feature duplicated the direct-free-kick flag, and 31 development direct free kicks that followed a pass rather than a foul had received xG near zero. Four further candidates (interactions, boosting, isotonic and Platt calibration) were evaluated; the decision recorded is “No candidate met all three conditions; kept A. Failed: B: i, iii; C: i; D-isotonic: i; D-Platt: i.”. The current model is xg-v1.2 (v1.1 plus the free-kick fix; better than v1.1 in all 5 folds).


**Table 3.** xG: development cross-validation and test-season results. Test 2026-27 was scored once for v1; the v1.1 result on the same matches is a second look, not a clean test, and v1.2 has not been tested (its test is registered for fresh data).

| Model and data | Log loss | Brier | AUC | ECE |
|---|---|---|---|---|
| xg-v1, development (out-of-fold) | 0.28388 | 0.08025 | 0.75421 | 0.01044 |
| baseline distance + angle, development | 0.29769 | 0.08370 | 0.70952 | 0.00653 |
| xg-v1, test 2026-27 | 0.26601 | 0.07406 | 0.74690 | 0.00708 |
| baseline distance + angle, test | 0.28028 | 0.07703 | 0.69074 | 0.00896 |
| xg-v1.1, test (second look) | 0.26127 | 0.07277 | 0.75838 | 0.00916 |
| xg-v1.2, development (out-of-fold) | 0.28102 | 0.07976 | 0.76329 | 0.00520 |

Table 3 shows the results. On the test season xg-v1 recorded 243 non-penalty goals against 257.7 expected. **Penalties** are not modelled: each receives the development conversion rate, 146 of 175 = 0.834 (95% Wilson interval 0.772 to 0.882).


**Table 4.** High-xG check for the current model (development, out-of-fold): goals against the sum of predicted probabilities, with the 90% interval of goals simulated from the predictions (outcome randomness only).

| xG bin | Shots | Goals | Predicted | Lower 90% | Upper 90% |
|---|---|---|---|---|---|
| 0.4-0.6 | 401 | 173 | 191.9 | 175 | 208 |
| 0.6-0.8 | 125 | 75 | 85.9 | 77 | 94 |
| 0.8-1.0 | 40 | 35 | 35.3 | 32 | 38 |

The high-xG check (Table 4, Figure 3) shows the main limitation: in the 0.4-0.6 and 0.6-0.8 bins the model predicts more goals than occur, and in both bins the shortfall is outside the simulation interval. Isotonic and Platt recalibration reduced the over-prediction but failed the all-folds log-loss condition, so they were not adopted on development data; instead a Platt-calibrated boosting challenger is registered against the current model for fresh data.


![Figure 3](../reports/visuals/xg/calibration.png)

**Figure 3.** xG calibration: observed against predicted goal rate in equal-width bins with 90% intervals and shot counts. Data: development shots, out-of-fold predictions of the current model.

**Pre-registered challenger.** The registration (config/xg_preregistration.json, 0113957acb33…) states the test set (“2026-27 matches from round 11 onwards (rounds inferred from dates as in src/qa_report.py rounds_with_rearranged; rearranged matches dated after the end of round 10 included), saved and passing verification; non-penalty shots, own goals excluded”), the trigger (“run once, when at least 50 such matches are saved; never before, never again”) and three conditions: (i) “D-Platt's log loss is lower than A's in at least 4 of the 5 groups”; (ii) “D-Platt's pooled ECE (10 equal-width bins) is no worse than A's”; (iii) “in the 0.4-0.6 and 0.6-0.8 xG bins (each model's own xG), D-Platt's goals are inside the 90% interval (5th-95th percentile of goals simulated from its predictions), or at most half as far from it as A's”. Decision: “D-Platt becomes current only if it meets all three; otherwise A stays current. The result is reported whichever way it goes.”. Figure 4 shows the fitted effects.


![Figure 4](../reports/visuals/xg/feature_effects.png)

**Figure 4.** Odds ratios with fold ranges for every feature of the main xG model (spline terms shown as curves). Data: development shots, five fold fits.


## 5.2 Expected pass completion (xPass)

xPass predicts whether a pass is completed. A **start-only design** is essential: for failed passes the recorded end point is mostly where the ball was stopped, not where it was aimed. Of 158,506 failed passes, those stopped by an interception, block, recovery or clearance end within two metres of the stopping event in 41% of cases (median distance ratio 1.00), so end point, length and progression partly encode the outcome. The pass angle, by contrast, matches the start-to-end direction (median difference 0.0026 rad) and is known when the ball is played. The recorded verdict is “strong end-point leakage: START-ONLY is the main model”: the main model uses start information and direction only, and a FULL variant that uses the end point is reported for comparison and is optimistic by construction.


**Table 5.** xPass results on the test season (2026-27 rounds of the test split). xpass-v1 was scored once; its final stage crashed after scoring and the metrics were recomputed once from the saved predictions with the original settings hash verified. xpass-v2 was chosen on development data and scored on the same matches, which therefore are not a clean test of v1 against v2.

| Model | Log loss | Brier | AUC | ECE |
|---|---|---|---|---|
| xpass-v1 START-ONLY (main), test | 0.3038 | 0.0941 | 0.9004 | 0.0024 |
| xpass-v1 FULL variant, test | 0.2528 | 0.0780 | 0.9333 | 0.0032 |
| baseline start + pass type, test | 0.3959 | 0.1231 | 0.8028 | 0.0098 |
| xpass-v2, test (same matches) | 0.3033 | 0.0939 | 0.9006 | 0.0013 |

Table 5 gives the test results; the main model beats both baselines. **xPass v2** adds pre-match team context (how the possession started, the opponent's and the own team's style ratings). On development data, path (a) (context groups on v1's retuned features) beat v1 in 1 of five folds; the rule's “no worse” calibration was then clarified as an ECE tolerance, under which path (b) (base plus START) beat v1 in 5 of five folds with pooled log loss 0.29788 against 0.30027, but failed the by-type calibration rule, so v2 did not replace v1 (recorded replaces_v1 = False). The clean comparison is registered for fresh data with path (b) as challenger; its amendment explains that “the fixed 0.002 by-type tolerance failed even the no-context model (path a, v1's features retuned) on through balls (ECE 0.05140 vs v1 0.04641, 2,544 development passes), so it measures noise in small pass types rather than an effect of team context”, and a second amendment recomputed the by-type limits at the test-set size (through balls: 0.03243).

**PCOE** (pass completion over expected, per 100 passes) inherits a positional bias from the start-only design: centre-backs, whose passes are mostly safe and short, have a median of +1.99 under v1, attacking midfielders -1.08. PCOE is therefore compared within position groups only (Figure 5).


![Figure 5](../reports/visuals/xpass/pcoe_by_position.png)

**Figure 5.** Open-play PCOE per 100 passes by position group, players with at least a thousand open-play passes. Data: xpass-v1 out-of-fold predictions, development seasons.


![Figure 6](../reports/visuals/xpass_v2/selection_per_fold.png)

**Figure 6.** xPass v2 selection: per-fold change in log loss as the START, OPP and OWN context groups are added, for paths (a) and (b). Data: development passes, match-grouped folds.

Figure 6 shows the per-fold selection on which the v2 decision rests.


## 5.3 Possession value (VAEP)

Every on-ball action (passes, carries, recoveries, clearances, tackles, take-ons, interceptions, shots and restarts) is valued by two classifiers that predict whether the acting team scores, and whether it concedes, within the action and the next nine actions of the same period (Decroos et al., 2019). Carries are not in the source and are inferred when the ball moves between two consecutive actions of the same team with no event between them, never across a dead ball. With P_s and P_c the predicted probabilities after action i and S_i the game state, the value of an action is (Equation 4):


$$ V(a_i)=\big[P_s(S_i)-P_s(S_{i-1})\big]-\big[P_c(S_i)-P_c(S_{i-1})\big] \qquad (4) $$


**Table 6.** Possession value against baselines on development data (out-of-fold, same match-grouped folds). The xT baseline is an expected-threat grid (Singh, 2018) built in each training fold and calibrated to probabilities.

| Label and model | Log loss | AUC | ECE |
|---|---|---|---|
| scores: pv-v1 (boosting) | 0.05820 | 0.79555 | 0.00020 |
| scores: logistic regression, same features | 0.06031 | 0.78521 | 0.00114 |
| scores: xT grid baseline | 0.06230 | 0.73597 | 0.00059 |
| scores: location-only (start/end x,y) | 0.06412 | 0.76515 | 0.00015 |
| concedes: pv-v1 (boosting) | 0.01965 | 0.81140 | 0.00007 |
| concedes: logistic regression, same features | 0.02023 | 0.80645 | 0.00012 |
| concedes: xT grid baseline | 0.02343 | 0.55828 | 0.00001 |
| concedes: location-only (start/end x,y) | 0.02177 | 0.74344 | 0.00002 |

The boosted classifiers beat every baseline in every fold (Table 6); no context group (possession start, opponent or own style) improved both labels in all folds, so none was kept. On the test season the scores model recorded log loss 0.0558 against 0.0599 for the xT baseline, and the concedes model 0.0193. Figure 7 compares the value surfaces.


![Figure 7](../reports/visuals/pv/value_surface_pv_vs_xt.png)

**Figure 7.** Value surface of a successful pass ending at each point: possession value (pv-v1) against the expected-threat grid. Data: development actions.

**Rating variants.** Outcome-based values credit a shot with the goal it produced, which adds finishing noise to player ratings. pv-v1.1 keeps the match values but defines rating values in which a shot is valued by its xG (22,086 shots), own goals are moved to a separate column, and restarts are valued against a dead-ball baseline (for example 12,883 goal kicks and 29,614 throw-ins), removing the credit a restart otherwise collects for the end of the opponent's attack. pv-v1.2 adds a **penalty baseline**: a penalty's offensive rating is its xG (0.834) minus the development mean P(scores) at a penalty (0.839), so the mean penalty rating moved from 0.214 to -0.0051 and penalty takers are no longer rewarded for the award. Sensitivity re-runs of the system-fit analyses on pv-v1.2 are reported in Section 8.5.


## 5.4 xDuel and PSxG


**Table 7.** Duel and post-shot models: v1 (no calibration step) and v2 (isotonic calibration), development cross-validation. Both versions beat their baselines in every fold; v1 failed the calibration condition.

| Target | v1 log loss | Baseline | v1 ECE ok | v2 log loss | v2 ECE ok | v2 status |
|---|---|---|---|---|---|---|
| aerial duel won | 0.6685 | 0.6866 | False | 0.6706 | True | CV-validated, test pending |
| ground duel won | 0.6786 | 0.6884 | False | 0.6763 | True | CV-validated, test pending |
| shot on target scored | 0.5107 | 0.5420 | False | 0.5019 | True | CV-validated, test pending |

Expected duel models (xDuel) predict whether a duel is won from its location and context; the post-shot model (PSxG) predicts whether a shot on target is scored from its goal-mouth location. The v1 models ranked well but were miscalibrated (Guo et al., 2017); v2 adds an isotonic calibration fitted on inner out-of-fold predictions (Table 7). Their fresh-data test is registered and pending, so position panels use the baselines.


# 6 Team context


## 6.1 Style descriptors, managers and possession phases

For each team and match, 24 style descriptors are computed from events: pressing height and share, block height (including a version adjusted for the mix of phases), possession share, passes and seconds per possession, directness, progression speed, long-ball share, field tilt, flank shares, crosses per entry, the share of matches with a back three, clearance height, where opponents receive the ball, offside-trap usage and the shares of counters, settled attacks and transitions. Their split-half reliabilities are in data/context. The manager table (84 validated spells) was cross-checked against the line-ups.

Possession phases were revised five times, each change motivated by an observed failure. v1.1 restricted set pieces to corners, attacking-half free kicks and penalties, letting other restarts take the phase of what follows. v1.2 required a real open-play turnover for counters and high regains. v1.3 allowed any open-play change of possession (not only a defensive action) to start one. v1.4 treated a possession regained after a brief loss as a continuation, and counted only ground gained while the ball was kept. v1.5 replaced that count with the net metres gained by kept-ball actions starting within the first ten seconds. Table 8 shows how the shares moved.


**Table 8.** Share of possessions and of goals by phase under phases v1.3, v1.4 and v1.5 (development seasons).

| Phase | v1.3 possessions | v1.3 goals | v1.4 possessions | v1.4 goals | v1.5 possessions | v1.5 goals |
|---|---|---|---|---|---|---|
| counter | 9.4% | 21.2% | 7.6% | 17.6% | 7.1% | 17.3% |
| high regain | 5.0% | 12.6% | 3.7% | 8.7% | 3.7% | 8.8% |
| settled attack | 17.6% | 23.4% | 18.2% | 23.6% | 18.5% | 23.9% |
| transition other | 60.2% | 13.5% | 61.8% | 19.4% | 61.9% | 19.4% |
| set piece | 7.9% | 29.4% | 8.8% | 30.6% | 8.8% | 30.6% |


## 6.2 Style ratings

**Axes.** A factor analysis of the standardised descriptors (development team-matches) retained 5 factors by parallel analysis (the first eigenvalues are 9.66, 2.92, 1.78, 1.62 and 1.26), explaining 23.9%, 19.6%, 10.9%, 6.5% and 5.9% of the variance. They are named possession against direct play, defensive height, space conceded deep, flank bias and verticality (Figure 8). A diagonal Gaussian mixture on team-season axis scores chose 3 archetypes by BIC.


![Figure 8](../reports/visuals/style_ratings/axis_loadings.png)

**Figure 8.** Factor loadings of the five style axes on the style descriptors. Data: development team-matches, standardised descriptors.

**Dynamic model.** For team i against team j in match m, a standardised style metric y is modelled with a team's own style a_i(t), the effect b_j(t) that the opponent induces, a home effect h, a game-state vector z (shares of minutes leading, trailing, with more and with fewer players) and noise; the latent states follow random walks between matches (Koopman and Lit, 2015):


$$ y_{ijm}=\mu+h\,\mathrm{home}_i+a_i(t)+b_j(t)+\gamma^\top\mathbf{z}+\varepsilon,\; a_i(t+1)=a_i(t)+\eta_a,\; b_j(t+1)=b_j(t)+\eta_b \qquad (5) $$

with ε ~ N(0, r), η_a ~ N(0, q_a) and η_b ~ N(0, q_b) (Equation 5). The state vector x stacks every team's a and b and the static coefficients; with observation matrix H, observation noise R and state covariance P, the Kalman filter (Kalman, 1960) updates the state after each match (Equation 6):


$$ K=P^-H^\top(HP^-H^\top+R)^{-1},\;\hat x=\hat x^-+K(y-H\hat x^-),\;P=(I-KH)P^- \qquad (6) $$

where the minus superscript denotes the prediction before the match. Both teams' observations of a match are predicted jointly before either updates, so a pre-match rating uses earlier matches only; at a new season the states shrink toward zero and promoted teams restart from a prior. Zero-sum metrics (possession share, field tilt) enter once per match as the home value minus one half. Hyperparameters were chosen on the development seasons only.


**Table 9.** Style ratings on the test season: one-step-ahead RMSE of the filter's pre-match prediction against a filter without the opponent term and three averages.

| Metric | Filter | No opponent | Season mean | Last five | League mean |
|---|---|---|---|---|---|
| axis1 | 0.721 | 0.847 | 0.990 | 0.939 | 1.068 |
| axis2 | 0.767 | 0.792 | 0.958 | 0.894 | 0.899 |
| axis3 | 0.847 | 0.900 | 1.004 | 1.015 | 0.931 |
| axis4 | 0.863 | 0.877 | 0.969 | 0.969 | 0.865 |
| axis5 | 0.906 | 0.912 | 0.994 | 0.987 | 0.943 |
| block_height_mix_m | 3.550 | 3.799 | 4.787 | 4.475 | 4.437 |
| possession_share | 0.069 | 0.069 | 0.127 | 0.119 | 0.130 |
| log_ppda | 0.295 | 0.315 | 0.383 | 0.352 | 0.372 |


**Table 10.** How much of the style signal the opponent explains (smoothed states, development): variance of the own-style state and of the opponent's induced effect as shares of the metric's variance, and the opponent's share of their sum.

| Metric | Own share | Opponent share | Opponent / (own + opponent) |
|---|---|---|---|
| axis1 | 0.391 | 0.126 | 0.244 |
| axis2 | 0.134 | 0.144 | 0.517 |
| axis3 | 0.110 | 0.198 | 0.643 |
| axis4 | 0.068 | 0.041 | 0.374 |
| axis5 | 0.124 | 0.054 | 0.303 |
| log_ppda | 0.142 | 0.192 | 0.575 |
| press_height_m | 0.160 | 0.181 | 0.530 |
| block_height_mix_m | 0.171 | 0.208 | 0.549 |

On every axis the filter beats the season, last-five and league averages on the test season (Table 9, Figure 9; on axis 4 a variant without the game-state terms is marginally better, Appendix C); the recorded verdict is SUCCESS. The opponent matters: for defensive height and space conceded deep the opponent explains about half or more of the combined style signal (Table 10), so a team's in-match style is partly a property of the fixture. A descriptive manager-change check compared rating jumps after the development seasons' changes with random windows (data/context/style_ratings_v1/manager_change_jumps.csv); it makes no claim about results. Figure 10 shows example trajectories.


![Figure 9](../reports/visuals/style_ratings/validation_vs_baselines.png)

**Figure 9.** One-step-ahead RMSE of the style filter against five baselines, per metric. Data: development matches (predictions made before each match).


![Figure 10](../reports/visuals/style_ratings/rating_trajectories.png)

**Figure 10.** Style-rating trajectories with 80% bands for six teams, manager changes marked. Data: filtered pre-match ratings, all seasons.


![Figure 11](../reports/visuals/style_ratings/team_season_style_map.png)

**Figure 11.** Team-seasons on the first two style axes, coloured by archetype. Data: development team-season axis scores.

Figure 11 places every team-season on the first two axes.


# 7 Player measurement


## 7.1 Roles

Roles describe what a player does on the ball and off it, independently of his listed position: zone shares of on-ball actions and of defensive actions, reduced by non-negative matrix factorisation and principal components, are clustered with a Gaussian mixture on development player-seasons. The registered rule was “smallest k with BIC within 1% of best and mean ARI >= 0.75”. No k met both conditions (Table 11); the recorded deviation is: “{'by': 'project owner', 'date': '2026-11-24', 'k': 8, 'reason': 'no k met both conditions; k = 8 is the only k with mean bootstrap ARI >= 0.75 (0.768); its BIC is 6.6% above the best, which sits at the edge of the range (k = 14)'}”.


**Table 11.** Role clustering: BIC, its gap to the best BIC (percent), mean bootstrap adjusted Rand index (stability) and the size of the smallest role, by number of roles k.

| k | BIC | Gap to best (%) | Mean ARI | Smallest role |
|---|---|---|---|---|
| 6 | 24,121 | 13.8 | 0.714 | 55 |
| 7 | 23,278 | 9.8 | 0.649 | 55 |
| 8 | 22,598 | 6.6 | 0.768 | 55 |
| 9 | 22,136 | 4.4 | 0.674 | 46 |
| 10 | 21,875 | 3.2 | 0.745 | 38 |
| 11 | 21,627 | 2.0 | 0.671 | 31 |
| 12 | 21,366 | 0.8 | 0.648 | 28 |
| 13 | 21,277 | 0.4 | 0.594 | 30 |
| 14 | 21,199 | 0.0 | 0.590 | 23 |


![Figure 12](../reports/visuals/roles/role_pitch_maps.png)

**Figure 12.** Each role's average on-ball and defensive zone shares on a six-by-three grid. Data: development player-seasons, roles v1.

Figure 12 shows the eight roles' zone profiles. Roles are descriptive; they enter the system-fit models as role indicators.


## 7.2 Positions and panels

Position groups (positions v2) map the source's listed positions to seven groups by the position with most minutes; a player with less than half his minutes in that group is flagged hybrid. In 2025-26 the groups hold 25 goalkeepers, 70 centre-backs, 63 full-backs, 77 central midfielders, 29 attacking midfielders, 55 wingers and 36 strikers with at least 900 minutes. A catalogue of metrics per group is scored for split-half reliability; of 567 metric-group pairs, 193 are reliable, 178 moderate and 196 low. Panels (config/position_templates_v2_1.json) fill blocks per group with fixed quotas, preferring reliable and non-redundant metrics (Figure 13).


![Figure 13](../reports/visuals/positions_v2/position_card_v2_declan_rice.png)

**Figure 13.** Example position panel (central midfielder, 2025-26): block panels with percentiles against group peers and reliability markers. Data: positions v2.1 metrics.


## 7.3 Risk profiles and turnover danger

Risk profiles describe gains, losses, turnovers and counters conceded per 90 against group peers (Figure 14). Turnover danger asks whether a player's turnovers lead to more opponent danger than their locations and types predict: expected danger comes from a model of the turnover's location, type, phase, game state and both teams' styles, kept only if it beats a zone-by-type baseline in every fold. For opponent shots in the rest of the possession the model won 5 of five folds and was kept; for npxG it won 3 and the baseline was used. Player-level actual-minus-expected danger is not reliable: the split-half correlation of npxG above expected per 90 is 0.051 (Spearman-Brown 0.097). It is reported as DESCRIPTIVE only.


![Figure 14](../reports/visuals/system_fit/risk_gains_vs_losses.png)

**Figure 14.** Risk profile: possession value gained against value lost per 90, outfield player-seasons. Data: pv-v1.1 rating values, development seasons.


## 7.4 Transitions after turnovers


**Table 12.** Outcomes in the ten seconds (or the opponent's possession) after a turnover: share of turnover-level variance (actual minus expected) explained by team-season and player random intercepts in a crossed mixed model, the team's share of the between-unit variance, and split-half reliability of player and team measures.

| Outcome | Team share | Player share | Team / (team + player) | Player r | Team r |
|---|---|---|---|---|---|
| regain5 | 0.0000 | 0.0018 | 0.01 | 0.13 | 0.07 |
| progression_m | 0.0000 | 0.0027 | 0.00 | 0.17 | -0.14 |
| final_third | 0.0000 | 0.0070 | 0.00 | 0.41 | 0.02 |
| box | 0.0001 | 0.0016 | 0.05 | 0.07 | -0.20 |
| foul10 | 0.0007 | 0.0006 | 0.54 | 0.15 | 0.47 |
| scramble_x | 0.0000 | 0.0075 | 0.00 | 0.06 | -0.22 |
| shot_a | 0.0006 | 0.0007 | 0.50 | 0.13 | 0.44 |
| xg_a | 0.0013 | 0.0000 | 1.00 | 0.07 | 0.44 |

Table 12 shows that team and player together explain almost none of the variation after a turnover: the largest combined share for any outcome is 0.7%. Only the final-third outcome reaches moderate player reliability. Event data record on-ball actions only, so off-ball rest-defence positioning is not observed: “Event data record on-ball actions only: the defending team's shape, distances and runs without the ball (rest-defence positioning) are not observed; these measures describe what happened next on the ball.”. A plain-language sentence written before these results claimed that the team matters more than the player; it contradicted the shares and was replaced by a generated sentence (Section 4.8).


## 7.5 Promising attacks ended


**Table 13.** Promising attacks ended: split-half reliability of attacks ended per 90 for each candidate threshold of the possession's maximum P(scores), with 90% bootstrap intervals.

| Threshold | Split-half r | Lower 90% | Upper 90% |
|---|---|---|---|
| 0.03 | 0.896 | 0.879 | 0.913 |
| 0.05 | 0.781 | 0.749 | 0.815 |
| 0.08 | 0.572 | 0.527 | 0.616 |
| 0.12 | 0.328 | 0.233 | 0.424 |
| 0.2 | 0.135 | 0.040 | 0.242 |

A possession is promising when its maximum P(scores) reaches a threshold and it ends without a shot; the player whose failed action or turnover ended it is credited. The rule chose the threshold with the highest reliability (Table 13), 0.03. The count per 90 is stable, but the count above expectation is not (r 0.298), so only the former is shown in the plain view.


# 8 System fit


## 8.1 System fit v1: role-by-style interactions

Let y_pm be the outcome of player p in match m (rating value per 90 and five secondary outcomes), r(p) his role, d_p his depth (distance from the role centroid), s_km the leave-player-out in-match value of his team's style axis k, and x_pm the covariates (home, opponent's pre-match style, game state). Three nested mixed models with player random intercepts u_p were registered (Equation 7):


$$ M_0: y_{pm}=\alpha_{r(p)}+\delta d_p+\beta^\top\mathbf{x}_{pm}+u_p+\varepsilon_{pm};\; M_1: +\sum_k\theta_{r(p)k}s_{km};\; M_2: +\sum_k v_{pk}s_{km} \qquad (7) $$

M1 adds role-specific slopes θ on own-team style; M2 adds player-specific random slopes v. By the keep rule M1 must beat M0, and M2 must beat M1, in every fold.


**Table 14.** System fit v1: model kept by the keep rule for each outcome, whether M1 beat M0 in all folds, and the mean fold RMSE of M0 and M1.

| Outcome | Kept | M1 beats M0 in all folds | M0 mean RMSE | M1 mean RMSE |
|---|---|---|---|---|
| y1_rating_p90 | M0 | False | 0.1921 | 0.1923 |
| y2_pass_p90 | M0 | False | 0.1108 | 0.1108 |
| y3_carry_p90 | M0 | False | 0.0679 | 0.0680 |
| y4_pcoe_p100 | M0 | False | 6.7939 | 6.7893 |
| y5_npxg_xa_p90 | M0 | False | 0.2292 | 0.2292 |
| y6_def_adj_p90 | M0 | False | 3.6707 | 3.6761 |

M0 was kept for every outcome (Table 14), so the registered verdict is FAILURE. An identification check refitted M1 with own-team style replaced by its opponent-induced component: of 45 role-by-axis terms, 21 kept their sign; 3 intervals in the main fit and 1 in the opponent-induced fit excluded zero, about what chance produces across this many terms, so the check gives no consistent role-by-style pattern.


## 8.2 The mover test


**Table 15.** Pre-registered mover test (primary outcome: rating value per 90 after the move): RMSE of each forecast with 95% bootstrap intervals. B1 = pre-move value, B2 = new team's role average, B3 = the best of the registered shrinkage baselines.

| Method | RMSE | Lower 95% | Upper 95% |
|---|---|---|---|
| M0 (kept) | 0.0615 | 0.0477 | 0.0762 |
| B1 | 0.0744 | 0.0577 | 0.0911 |
| B2 | 0.0836 | 0.0641 | 0.1046 |
| B3 | 0.0687 | 0.0540 | 0.0857 |

Players who changed club between consecutive seasons with enough minutes on both sides (n = 52) were forecast from their pre-move data by the kept model M0, which has no team terms, and by three baselines (Table 15, Figure 15). M0 had the lowest RMSE of every method; the registered success condition required the 95% interval of its difference to the best baseline to lie below zero. The difference was -0.0072 with interval [-0.0148, 0.0007], so the verdict is FAILURE. For the secondary outcomes M0 also had the lowest pooled RMSE except for carries, where the B3 baseline was lower (Appendix C). The exploratory M1 forecast was worse than M0 (difference +0.0031, interval [-0.0002, +0.0064]).


![Figure 15](../reports/visuals/movers/mover_rmse_by_method.png)

**Figure 15.** Mover test: RMSE of post-move value forecasts by method with bootstrap intervals. Data: per-mover forecasts and outcomes (pre-registered test).

**Variance diagnostic.** Across movers the actual post-move values have a standard deviation of 0.0799, the M0 forecasts 0.0475: shrinkage compresses the forecasts to 59% of the actual spread, so errors are dominated by the movers whose value changed most. Table 16 lists the largest misses.


**Table 16.** Largest absolute M0 forecast errors in the mover test (rating value per 90).

| Player | From | To | Pre-move | M0 forecast | Actual |
|---|---|---|---|---|---|
| Yoane Wissa | Brentford | Newcastle | 0.225 | 0.181 | 0.377 |
| Jan Paul van Hecke | Brighton | Tottenham | 0.228 | 0.218 | 0.403 |
| Noni Madueke | Chelsea | Arsenal | 0.274 | 0.246 | 0.077 |
| Youri Tielemans | Aston Villa | Man Utd | 0.222 | 0.196 | 0.360 |
| Alexander Isak | Newcastle | Liverpool | 0.246 | 0.203 | 0.049 |
| Brennan Johnson | Tottenham | Crystal Palace | 0.167 | 0.182 | 0.041 |

**Power analysis (post-hoc, EXPLORATORY).** The interval implies a standard error of 0.00396 for the difference at n = 52. If the observed difference were the true one, a two-sided test at the five percent level would need about 123 movers for eighty percent power, under the usual assumption that the standard error scales with the inverse square root of n. The mover test was underpowered for an effect of this size; this calculation was not registered.


## 8.3 System fit v2: instruments and manager changes

v2 attacked identification directly. **Design A** (control function): a team's in-match style is endogenous to its players, so the opponent's pre-match induced effect on each axis (and its role interactions) instruments the team's style in a first stage; the residual v̂ enters the outcome equation (Equation 8):


$$ s_{km}=\pi^\top\mathbf{z}_m+v_{km},\quad y_{pm}=\dots+\theta_{rk}s_{km}+\rho\hat v_{km}+\varepsilon_{pm} \qquad (8) $$


**Table 17.** First-stage strength of the instruments (cluster-robust Wald statistic divided by the number of instruments) for the pooled axis terms. own1 / own2 = the team's in-match axis 1 / axis 2.

| Endogenous term | Axis-1 instruments F | Axis-2 instruments F |
|---|---|---|
| own1 | 7.96 | 1.24 |
| own2 | 0.59 | 1.35 |

The registered strength rule was “first stage of the pooled axis-k term (the axis-k main endogenous term, which is the role-1 slope's regressor): cluster-robust (by match) Wald statistic of the 8 axis-k instruments (b_k and b_k x role) divided by 8 = F. F >= 10 = STRONG; otherwise the axis is reported as WEAK and no causal claim is made for it. The same F is reported for every first stage (descriptive)”. Neither pooled axis term reached it with its own instruments (Table 17, Figure 16), so the verdict is NOT TESTABLE (both axes WEAK) (Staiger and Stock, 1997). **Design B** (event study): around 15 mid-season manager changes (159 players), the change in player output was compared with a placebo distribution of breakpoints in teams without a change (Table 18).


![Figure 16](../reports/visuals/system_fit_v2/first_stage_strength.png)

**Figure 16.** First stage: team in-match style against the opponent's pre-match induced effect on that axis, with the strength statistic. Data: development player-matches.


**Table 18.** Manager-change event study: estimated change in each outcome per unit change of the team's style on axis 1 or on axis 2 (ds1, ds2) against the 2.5th and 97.5th percentiles of placebo estimates.

| Outcome \| axis change | Estimate | Placebo 2.5% | Placebo 97.5% |
|---|---|---|---|
| y1_rating_p90\|ds1 | 0.0038 | -0.0095 | 0.0698 |
| y1_rating_p90\|ds2 | 0.0146 | -0.0332 | 0.0465 |
| y2_pass_p90\|ds1 | 0.0033 | -0.0216 | 0.0251 |
| y2_pass_p90\|ds2 | -0.0005 | -0.0227 | 0.0351 |
| y3_carry_p90\|ds1 | 0.0047 | -0.0018 | 0.0343 |
| y3_carry_p90\|ds2 | 0.0037 | -0.0145 | 0.0204 |
| y4_pcoe_p100\|ds1 | 0.6971 | -0.6768 | 2.5429 |
| y4_pcoe_p100\|ds2 | 0.7680 | -1.0045 | 2.1645 |
| y5_npxg_xa_p90\|ds1 | 0.0187 | -0.0297 | 0.1089 |
| y5_npxg_xa_p90\|ds2 | 0.0038 | -0.0619 | 0.0680 |
| y6_def_adj_p90\|ds1 | -0.3914 | -0.6504 | 1.2449 |
| y6_def_adj_p90\|ds2 | 1.5138 | -0.8012 | 1.3009 |

Of the 12 estimates, 1 lie outside the placebo range, about what chance alone produces with this many comparisons at the five percent level; the registered verdict is FAILURE.


## 8.4 System fit v3: profiles and mismatch, and the robustness checks

v3 moved from value to profile. **H-A** predicts a mover's post-move zone profile P3 as a blend of his pre-move profile and the new team's template for his role, and compares its distance to the actual profile with the unchanged pre-move profile P1. **H-B** regresses the M0 residual on the mismatch between the player's profile and the new team's template, weighted by post-move minutes. Both were SUCCESS on the previously used mover sample: the mean distance fell from 0.881 (P1) to 0.809 (P3), and the H-B slope was -0.0639 with interval [-0.1242, -0.0070].

Exploratory robustness checks (labelled as such before running) changed the interpretation of both. For H-A, blending with the **league** template of the role instead of the new team's gave a mean distance of 0.791 against 0.809: the profile moves toward the role norm, not toward the new team (Figure 17). For H-B, mismatch correlates 0.75 with how unusual the player's profile is against every club; in a combined model the unusualness slope is -0.0928 [-0.1983, -0.0015] and the relative mismatch slope -0.0334 [-0.2455, 0.0576]: unusual players do worse after a move, whatever the new team (Figure 18). A confirmatory test of this reading (H-C) is registered for fresh data.


![Figure 17](../reports/visuals/system_fit_v3_robust/h_a_control_and_placebo.png)

**Figure 17.** H-A robustness (exploratory): distance of the predicted to the actual profile for the new-team blend, the league-template blend and random-team placebos. Data: the movers' zone profiles.


![Figure 18](../reports/visuals/system_fit_v3_robust/h_b_coefficients.png)

**Figure 18.** H-B slopes with and without controls for unusualness and for the change in team level (exploratory). Data: movers' M0 residuals and profiles.


## 8.5 Sensitivity to pv-v1.2

All system-fit analyses used pv-v1.1. Re-running them on pv-v1.2 (EXPLORATORY; registered results unchanged): the v1 keep decision does not change (conclusion changes = False); H-B keeps its sign and interval; but the **mover test flips**: the difference to the best baseline becomes -0.0081 with interval [-0.0151, -0.0008], which excludes zero, so the registered rule applied to pv-v1.2 would have given SUCCESS (success = True). Because pv-v1.2 was defined after the mover test was scored, this result is exploratory and does not change the registered verdict; it is consistent with the power analysis above.


## 8.6 Synthesis


**Table 19.** System-fit designs, the question each answers and its recorded verdict.

| Design | Verdict | Question |
|---|---|---|
| System fit v1 (pre-registered) | FAILURE | Do role-by-style terms improve forecasts of player output? |
| Mover test (pre-registered) | FAILURE | Does the no-system forecast beat baselines for movers? |
| System fit v2: IV design (pre-registered) | NOT TESTABLE | Does instrumented team style change player output? |
| System fit v2: manager-change event study (pre-registered, secondary) | FAILURE | Do manager changes shift player output beyond placebo? |
| System fit v3 H-A: profile follows the new system | SUCCESS | Does a profile move toward the new team? |
| System fit v3 H-B: mismatch costs value | SUCCESS | Does mismatch with the new team cost value? |
| System fit v3 robustness | EXPLORATORY | Are H-A and H-B about the new team? |

Table 19 brings the designs together. Four designs aimed at a system effect on value found none; the two that succeeded on profiles were explained, in exploratory checks, by the role norm and by unusualness rather than by the new team. Within the precision available, quality travels and the system does not measurably change it.


# 9 Value to the club


## 9.1 Points per goal of difference

Possession value is in goal-probability units. To express it in league points we need two exchange rates. The first, b, is points per goal of goal difference, estimated by ordinary least squares of team-season points on goal difference over 40 development team-seasons (Equation 9): b = 0.6965 (95% interval 0.6383 to 0.7547, R² 0.939). A sensitivity analysis with independent Poisson goals gives a mean marginal value of 0.627 (range 0.458 to 0.725 across teams). The rule of thumb of total points over total goals (0.964) lies outside the interval of b (Figure 19).


$$ \mathrm{points}_t=\alpha_b+b\cdot\mathrm{GD}_t+e_t,\quad \mathrm{xGD}_t=\alpha_k+k\cdot V_t+u_t \qquad (9) $$


![Figure 19](../reports/visuals/par/points_vs_goal_difference.png)

**Figure 19.** League points against goal difference with the OLS fit and its interval, development team-seasons. Data: verified match results.


## 9.2 Value to goals, and the amendment

The second rate, k, converts summed possession value V_t into goals, using team-season non-penalty xG difference (xGD) as the target. The registered fit was through the origin; it gave k = 0.0361 (interval -0.0503 to 0.1225, R² 0.018) because every team accumulates positive value (the restart and period-start credits of Section 5.3). **Amendment 1** (5f9b4cfb22c3…, labelled, registered k kept and reported) fits k with an intercept: k = 1.7293 (interval 1.5015 to 1.9571, R² 0.861); summed value and xGD correlate 0.928. Rankings are identical under both; only the scale differs.


## 9.3 Replacement and average levels; PAR and PAA

For a player with value per 90 v, minutes m and position group g with replacement level r_g and average level a_g (minutes-weighted value per 90 of regulars), points above replacement and above average are (Equation 10):


$$ \mathrm{PAR}=(v-r_g)\cdot\frac{m}{90}\cdot k\cdot b,\quad \mathrm{PAA}=(v-a_g)\cdot\frac{m}{90}\cdot k\cdot b \qquad (10) $$

PAR per 38 matches replaces m/90 by 38. The replacement level is the value of fringe players (player-team-seasons with 270 to 899 minutes); v2 pools both development seasons and shrinks the fringe rate R_raw (fringe minutes M) toward the group mean G with a pseudo-count of λ = 1,800 minutes (Equation 11). Intervals are 90% percentile intervals over draws that resample the player's matches and draw b and k from their sampling distributions.


$$ r_g=\frac{M R_{\mathrm{raw}}+\lambda G}{M+\lambda} \qquad (11) $$

Table 20 gives the replacement levels per group.


**Table 20.** Replacement levels (PAR v2): fringe players per group, their raw rate, the group mean and the shrunk replacement level, value per 90.

| Group | Fringe players | Raw fringe rate | Group mean | Replacement (v2) |
|---|---|---|---|---|
| GK | 19 | 0.1242 | 0.1594 | 0.1298 |
| CB | 31 | 0.0925 | 0.1242 | 0.0954 |
| FB | 35 | 0.1035 | 0.1182 | 0.1048 |
| DM/CM | 27 | 0.1363 | 0.1601 | 0.1387 |
| AM | 10 | 0.1228 | 0.1792 | 0.1354 |
| W | 45 | 0.1456 | 0.1778 | 0.1478 |
| ST | 31 | 0.1049 | 0.0851 | 0.1031 |


## 9.4 Validation

Three checks were registered. (i) Team: squad PAR plus a replacement-squad baseline against actual points. With the registered baseline of twenty points the mean absolute error was 20.5; PAR v2 estimates the baseline from the data as c = 40.0 (95% interval 36.8 to 43.2), and the error falls to 8.1 (correlation 0.829; Figure 20). (ii) Stability: PAR per 90 in one season correlates 0.526 with the next (n = 219). (iii) Position: “Regular players (>= 900 minutes, development): mean PAR GK +1.16, CB +0.92, other outfield groups +0.55 on average. Because replacement is set within each group, PAR compares a centre-back only with centre-backs, so a group-wide undercount does not push CBs or GKs below zero; it compresses their spread instead. Spread (10th-90th percentile): GK -0.71 to +2.61, CB -0.85 to +2.84. Possession value credits on-ball actions only (passes, carries, shots, tackles and interceptions that win the ball, saves via the keeper family); positioning, marking, organising and shots deterred are invisible, so the best defenders and keepers are likely under-credited relative to attackers, and cross-group comparisons of PAR (e.g. a CB vs a winger) should be read with that in mind.”.


![Figure 20](../reports/visuals/par/team_par_vs_points.png)

**Figure 20.** Squad PAR plus a replacement-level baseline against actual points per development team-season. Data: PAR (amended k) and the league tables.


![Figure 21](../reports/visuals/par/par_top20_2025-26.png)

**Figure 21.** Top twenty players by points above replacement, 2025-26, with 90% intervals (match bootstrap and uncertainty in b and k). Data: PAR, pv-v1.2 rating values.


## 9.5 Club metrics and the departure tool

Per club and season the app reports summed PAR, the most valuable player and his share of positive squad PAR (dependency), and positional strength in points per 38 against a league-average group (60 team-seasons). The departure tool computes the points lost if a player's minutes were played by a fringe player (PAR), an average regular (PAA) or a named player. For example, for Bruno Fernandes in 2025-26 (3,397 minutes) a fringe replacement would cost 10.5 points (90% interval 7.4 to 13.6) (Figure 21).


## 9.6 Diamonds and the retro check


**Table 21.** Retro check of the 2024-25 diamonds list (built with 2024-25 data only): share of players in the top 20% of their position by value per 90 in 2025-26 among those with at least 900 minutes, diamonds against other eligible players, with the Newcombe 95% interval of the difference.

| List rule | Diamonds in top group | Diamonds n | Others in top group | Others n | Difference | Lower 95% | Upper 95% |
|---|---|---|---|---|---|---|---|
| v1 rule (outside the season's top six) | 6 | 21 | 0 | 10 | +0.286 | -0.029 | +0.500 |
| v2 rule (outside the big six) | 5 | 20 | 0 | 4 | +0.250 | -0.259 | +0.469 |

Diamonds are players aged 24 or under outside the leading clubs, ranked by forecast PAR per 38 from the mover-test M0 model (356 players with at least 900 minutes in 2025-26; 66 eligible under the v1 rule). The retro check (Table 21) is positive under both rules but its interval includes zero: an early sign, not proven (EXPLORATORY). Figure 22 shows the 2025-26 list.


![Figure 22](../reports/visuals/par/diamonds_cards_2025-26.png)

**Figure 22.** Diamonds 2025-26 as game-style cards: overall rating, forecast PAR per 38, risk tags and the role they play like. Data: PAR v1 diamonds list.


## 9.7 Club-specific transfer value

The simulator's forecast per 90 is the same at every club, because no system-fit design found that a player's value depends on the team. What can differ between clubs is how much he would play, whose minutes he would take, and how many points a goal is worth to that club. The rules (814e26bc32c6…) were committed before anything was computed; one labelled amendment (5747a1a3a1ab…) followed the first run (Section 9.7.4). The value is DESCRIPTIVE: derived from the models, not yet checked as a forecast of points.


### 9.7.1 Squad depth and expected minutes

A group's slot count is the minutes-weighted average number of its players on the pitch: eleven times its share of all minutes, over the development seasons (Table 22; the seven add up to 11.0). One club's slots are computed the same way from that club's own minutes. A player's minutes share is his minutes divided by the club's minutes in his group, so the shares within one club-season group add up to one. Available minutes over a season are the club's slots times 38 matches times L = 99.9 on-pitch minutes per match (stoppage time included) (Equation 12).


**Table 22.** Slots per position group: the minutes-weighted average number of players of the group on the pitch, development seasons.

| Group | Slots |
|---|---|
| GK | 1.00 |
| CB | 2.24 |
| FB | 1.98 |
| DM/CM | 2.28 |
| AM | 0.83 |
| W | 1.67 |
| ST | 1.00 |


$$ A_{cg}=s_{cg}\cdot 38\cdot L,\quad \sigma_i=\frac{m_i}{\sum_{j\in cg} m_j} \qquad (12) $$

The minutes model was trained on the 297 players who stayed at the same club (17 clubs) from 2024-25 to 2025-26. It predicts the next-season share from his rank in the club's group (by value per 90 shrunk toward the group-season mean with 900 pseudo-minutes), the club's slot count for the group, the number of players in it, his age and his prior share. A gradient-boosted model was compared with a baseline (a linear fit on the prior share alone) in club-grouped five-fold cross-validation. The keep rule required it to beat the baseline in every fold; it did so in 2 (Table 23), so the baseline is used (mean absolute error 0.114 against 0.116). Intervals come from the out-of-fold residuals (the lower and upper twentieth: -0.211 and +0.248 of the group's minutes).


**Table 23.** Minutes model: club-grouped five-fold cross-validation, mean absolute error of the next-season minutes share. The candidate (HistGradientBoosting) had to beat the baseline (prior share alone) in all folds to be kept.

| Fold | Train rows | Test rows | Test clubs | MAE candidate | MAE baseline | Candidate better |
|---|---|---|---|---|---|---|
| 1 | 243 | 54 | 3 | 0.111 | 0.117 | True |
| 2 | 229 | 68 | 4 | 0.142 | 0.134 | False |
| 3 | 243 | 54 | 3 | 0.111 | 0.102 | False |
| 4 | 229 | 68 | 4 | 0.108 | 0.113 | True |
| 5 | 244 | 53 | 3 | 0.109 | 0.104 | False |


### 9.7.2 Who he replaces and what he adds

A hypothetical signing is put into the club's current group: the 2026-27 squad (the first ten rounds). He always plays his primary position group, the one with most minutes in his latest season, and no position change is modelled. He is ranked by his M0 forecast against the group's players; incumbents are valued by their own M0 forecast where one exists, otherwise by their shrunk value per 90. His minutes come from the players he outranks, lowest-ranked first, and never exceed what they would have played. The upgrade in goals sums, over the minutes he takes, his value per 90 minus theirs, times the minutes divided by ninety, times k (Equation 13). If he outranks no one, the upgrade is zero. Labels: starter from 2,200 expected minutes a season, rotation from 1,000, otherwise squad player.


$$ U=\sum_{i:\,v_i<v}(v-v_i)\cdot\frac{t_i}{90}\cdot k,\quad \mathrm{CV}_c=U\cdot b\cdot f^{*}_c \qquad (13) $$


### 9.7.3 Points per goal by club

The match-level Poisson model of Section 9.1 gives each team-season's expected points over its fixtures and how much one more goal of expected difference adds. Each club's factor f is its marginal value divided by the league mean (0.627). A bootstrap of matches (200 refits) gives its standard error, and the factor is shrunk toward one with weight τ²/(τ² + se²), τ² = 0.0041 (Equation 14). Club points per goal = b × f* (Table 24, Figure 23). The marginal values reproduce the PAR sensitivity model exactly (largest difference 0.0). Clubs with no development season use b.


$$ f^{*}_c=1+w_c(f_c-1),\quad w_c=\frac{\tau^2}{\tau^2+se_c^2} \qquad (14) $$


**Table 24.** Club points per goal of difference (2026-27 clubs): the development season used, the Poisson factor f, the shrinkage weight w and the shrunk points per goal with its 90% interval (bootstrap of matches and the sampling error of b).

| Club | Season used | f | w | Points per goal | Lower 90% | Upper 90% |
|---|---|---|---|---|---|---|
| Arsenal | 2025-26 | 0.984 | 0.47 | 0.691 | 0.641 | 0.748 |
| Aston Villa | 2025-26 | 1.052 | 0.59 | 0.718 | 0.670 | 0.784 |
| Bournemouth | 2025-26 | 1.018 | 0.59 | 0.704 | 0.656 | 0.769 |
| Brentford | 2025-26 | 1.041 | 0.56 | 0.712 | 0.662 | 0.776 |
| Brighton | 2025-26 | 1.087 | 0.67 | 0.737 | 0.686 | 0.797 |
| Chelsea | 2025-26 | 1.028 | 0.71 | 0.710 | 0.662 | 0.775 |
| Coventry | none (league slope) | – | – | 0.696 | 0.657 | 0.742 |
| Crystal Palace | 2025-26 | 1.092 | 0.52 | 0.730 | 0.684 | 0.798 |
| Everton | 2025-26 | 1.083 | 0.58 | 0.730 | 0.681 | 0.793 |
| Fulham | 2025-26 | 1.076 | 0.61 | 0.729 | 0.679 | 0.791 |
| Hull | none (league slope) | – | – | 0.696 | 0.657 | 0.742 |
| Ipswich | 2024-25 | 0.815 | 0.46 | 0.637 | 0.576 | 0.694 |
| Leeds | 2025-26 | 1.036 | 0.51 | 0.709 | 0.657 | 0.767 |
| Liverpool | 2025-26 | 1.001 | 0.64 | 0.697 | 0.647 | 0.759 |
| Man City | 2025-26 | 0.940 | 0.53 | 0.674 | 0.630 | 0.739 |
| Man Utd | 2025-26 | 0.980 | 0.68 | 0.687 | 0.635 | 0.743 |
| Newcastle | 2025-26 | 1.031 | 0.64 | 0.710 | 0.657 | 0.769 |
| Nottingham Forest | 2025-26 | 1.073 | 0.67 | 0.730 | 0.680 | 0.794 |
| Sunderland | 2025-26 | 1.114 | 0.55 | 0.740 | 0.689 | 0.805 |
| Tottenham | 2025-26 | 1.031 | 0.61 | 0.710 | 0.660 | 0.771 |


![Figure 23](../reports/visuals/club_value/club_points_per_goal.png)

**Figure 23.** Points a goal is worth by club, shrunk toward the league slope b (dashed), with 90% intervals. Data: verified match results, the PAR Poisson sensitivity model.


### 9.7.4 The mover check and the amendment

The 52 evaluated movers of the mover test give a check of the minutes rule. This is a previously used sample: their value outcomes were seen in that test, but their minutes were not modelled. Each mover was put into his new club's group from the season before the move and given the full rule. Under the registered rule the mean absolute error was 0.261 against 0.186 for 'same share as before' (difference +0.075, paired bootstrap 95% interval +0.023 to +0.133). The rule capped 25 movers, most of them at zero, because they outranked no one or the new club had no player in the group that season. Amendment 1, written after this run, carries a player's playing time across clubs and caps his minutes at one full-time slot: the first run had predicted more minutes than one player can play. It leaves stayers, the cross-validation and the kept model unchanged. With it the error is 0.270 (difference +0.084, 95% interval +0.031 to +0.142; 23 movers predicted at zero). The model share alone, before the taking rule, did better than the baseline (0.175). So for past movers the minutes rule was less accurate than assuming no change (Figure 24). The app says so next to every minutes estimate.


![Figure 24](../reports/visuals/club_value/mover_minutes_check.png)

**Figure 24.** Mover minutes check: predicted against actual share of the group's minutes after the move, for the minutes rule (squares) and for 'same share as before' (circles). Data: mover test sample, positions v2 minutes.


### 9.7.5 Three examples

Table 25 and Figure 25 show the club value of Bruno Fernandes, Declan Rice and Adam Wharton at every 2026-27 club: role label, expected minutes and points added a season with the 90% interval. At a player's current club the value is zero by definition.


**Table 25.** Club value at every 2026-27 club: role label, expected minutes a season and extra league points with the 90% interval (amendment 1). Zero at the current club, or where he would outrank nobody in his group.

| Club | Bruno Fernandes | Declan Rice | Adam Wharton |
|---|---|---|---|
| Arsenal | starter, 2,621 min, 1.9 [0.6, 3.3] | starter, 2,777 min, 0.0 [0.0, 0.0] | starter, 2,682 min, 4.8 [1.8, 6.8] |
| Aston Villa | starter, 2,635 min, 4.8 [3.0, 6.8] | starter, 3,049 min, 2.9 [1.0, 4.6] | starter, 2,630 min, 4.4 [1.8, 7.1] |
| Bournemouth | starter, 2,482 min, 4.2 [2.8, 5.2] | starter, 3,093 min, 3.5 [1.5, 5.5] | starter, 2,674 min, 4.8 [1.7, 7.7] |
| Brentford | starter, 2,579 min, 2.8 [1.5, 3.9] | starter, 3,035 min, 2.2 [0.7, 4.2] | starter, 2,616 min, 3.7 [1.3, 6.1] |
| Brighton | starter, 2,818 min, 6.8 [3.9, 10.2] | starter, 2,842 min, 1.9 [0.6, 3.4] | starter, 2,423 min, 3.4 [1.4, 5.5] |
| Chelsea | starter, 2,996 min, 5.2 [2.0, 7.5] | starter, 3,029 min, 2.1 [0.3, 3.5] | starter, 2,610 min, 3.6 [1.2, 5.7] |
| Coventry | starter, 2,721 min, 4.7 [3.1, 6.9] | starter, 3,101 min, 3.8 [1.3, 5.6] | starter, 2,682 min, 5.2 [1.6, 8.3] |
| Crystal Palace | starter, 3,235 min, 5.6 [2.5, 8.2] | rotation, 2,129 min, 1.6 [0.5, 2.4] | rotation, 1,850 min, 0.0 [0.0, 0.0] |
| Everton | starter, 2,670 min, 4.2 [2.3, 6.5] | starter, 3,047 min, 3.2 [1.1, 5.1] | starter, 2,628 min, 4.5 [1.7, 7.6] |
| Fulham | starter, 2,616 min, 5.1 [3.3, 7.3] | starter, 2,956 min, 3.1 [0.8, 4.6] | starter, 2,537 min, 4.4 [2.3, 7.2] |
| Hull | squad player, 0 min, 0.0 [0.0, 0.0] | starter, 3,118 min, 3.5 [1.1, 5.5] | starter, 2,699 min, 4.8 [1.4, 8.1] |
| Ipswich | starter, 2,623 min, 1.8 [0.6, 2.9] | starter, 2,998 min, 3.8 [1.8, 5.5] | starter, 2,579 min, 5.0 [2.0, 7.5] |
| Leeds | starter, 3,212 min, 7.8 [3.1, 10.1] | starter, 2,915 min, 2.4 [1.0, 4.1] | starter, 2,496 min, 3.8 [1.4, 5.8] |
| Liverpool | starter, 2,614 min, 3.6 [2.1, 5.4] | starter, 3,075 min, 2.7 [1.0, 4.2] | starter, 2,656 min, 4.1 [0.8, 6.6] |
| Man City | starter, 2,336 min, 2.1 [0.9, 3.1] | starter, 2,980 min, 0.7 [0.1, 2.1] | starter, 2,561 min, 2.3 [0.9, 4.1] |
| Man Utd | rotation, 1,377 min, 0.0 [0.0, 0.0] | starter, 3,051 min, 2.9 [1.1, 4.5] | starter, 2,632 min, 4.3 [2.0, 7.2] |
| Newcastle | starter, 2,815 min, 6.1 [3.5, 8.3] | starter, 3,057 min, 3.4 [1.1, 5.3] | starter, 2,638 min, 4.8 [1.7, 7.0] |
| Nottingham Forest | starter, 2,943 min, 7.1 [3.1, 10.1] | starter, 3,056 min, 2.2 [0.8, 3.5] | starter, 2,637 min, 3.8 [1.5, 6.2] |
| Sunderland | starter, 2,652 min, 5.3 [3.4, 7.6] | starter, 3,019 min, 4.1 [0.6, 6.1] | starter, 2,600 min, 5.4 [1.6, 8.7] |
| Tottenham | starter, 2,726 min, 5.9 [4.4, 7.9] | starter, 2,877 min, 3.4 [1.6, 4.8] | starter, 2,458 min, 4.8 [2.4, 7.4] |


![Figure 25](../reports/visuals/club_value/three_players_club_value.png)

**Figure 25.** Club value of three players at each 2026-27 club with 90% intervals. Data: club-value v1 (amendment 1), M0 forecasts, positions v2 squads.


### 9.7.6 Limitations

- Injuries and availability enter only through the prior minutes share.
- Managers' choices are not modelled; the depth chart is a ranking by forecast value.
- Formation and position changes are not modelled: every player is slotted into his primary group, and a club that has not used a group this season offers no minutes in it.
- Incumbents' values are fixed point estimates; the 2026-27 squads cover the first ten rounds only.
- The minutes rule did worse than 'same share as before' for past movers (Section 9.7.4), and club value has not been checked against points.


### 9.7.7 Market data: values, contracts and wages

Hidden gems are chosen on performance only. Prices, contracts and wages are entered by hand into a template of 291 players (Table 26); nothing is downloaded. The template lists every hidden-gem-eligible player of 2025-26, the leading players by PAR v2 and the top two of every position group at every club. A checker (src/market_check.py) validates a filled copy without changing it: identifiers, positive numbers, currencies, valid dates, no value date in the future, contract expiry after the value date, and a source for every value. The bargain rules (ee4ef613df97…) were committed before any market data existed. Value for money is forecast PAR per 38 matches per £10m of market value (at a given club, club value per £10m). Players in the top quarter for value for money and valued at no more than £40m are Bargains. Players in the bottom quarter, or valued above £80m, are Premium. Players with a forecast at or below zero are 'not recommended on performance'. Contracts with at most 18 months left are flagged as expiring. Wages are shown as an annual estimate and never enter the score. Euro values are converted at a fixed rate the user sets with its date; scoring refuses to run until it is set. The list is DESCRIPTIVE.


**Table 26.** Market-value template: players per priority (one: hidden-gem-eligible in 2025-26; two: leading players by PAR v2 not already listed; three: the current top two per position group at every club, not already listed).

| Priority | Players |
|---|---|
| 1 | 61 |
| 2 | 43 |
| 3 | 187 |
| All | 291 |

Limitations and terms of use. Market values are estimates published by third parties at a date; they lag transfers and differ between sources, and wages are rarely public, so they are labelled estimates. Values are entered manually, each one shown with its source and date and quoted individually with credit; the table is not republished in bulk. Until values are entered the app shows 'price not entered'.


# 10 Discussion


## 10.1 What can and cannot be claimed

The measurement models (xG, xPass, possession value, style ratings) were tested once on matches they had not seen and beat their baselines; claims that rest on them, such as player values, PAR and the description of team styles, are supported within the stated intervals. The central substantive claim is negative: four designs with different identifying assumptions found no detectable effect of a team's system on how much value a player adds. This is evidence of absence only to the extent of the designs' power. The mover test in particular had n = 52 and, by the post-hoc calculation of Section 8.2, would have needed considerably more movers to detect the difference it observed. What can be claimed is that any system effect on value is small relative to player quality and to the noise of a season's data; what cannot be claimed is that it is zero.


## 10.2 Threats to validity

- **No off-ball information.** Event data record on-ball actions; positioning, runs and pressing without the ball are invisible. Style axes and possession value capture only their on-ball consequences, which biases any system effect that works through off-ball behaviour toward zero.
- **Sample sizes.** Movers, manager changes and team-seasons are few; intervals are correspondingly wide, and the instrumental-variable design was not testable because its instruments were weak.
- **Multiple testing.** Many outcomes, axes and roles were examined. Registered primary outcomes limit the problem for confirmatory claims; secondary and exploratory results (for example the single event-study estimate outside its placebo range) are not corrected and should be read as such.
- **Post-hoc analyses.** The robustness checks of v3, the pv-v1.2 sensitivity re-runs, the PAR amendment and the power analysis were defined after outcomes were known. Each is labelled EXPLORATORY or as an amendment, the registered results are reported unchanged, and the hypotheses they suggest are registered for fresh data.
- **Reused test season.** 2026-27's first rounds were scored for more than one version of some models; later results on them are labelled as second looks, and clean tests are registered on later rounds.
- **Measurement choices.** Possession value assigns large defensive credit to restarts and penalties; the rating variants remove the most visible artefacts, and the system-fit conclusions were re-checked on the latest variant (Section 8.5).


## 10.3 Ethics and data rights

The data concern identifiable professional players' public on-field actions. Results are presented as estimates with uncertainty, and low-reliability measures are hidden from the plain-language view, to reduce the risk of over-interpreting noise about individuals. The data were collected without bypassing any protection and are not redistributed; publication of player-level outputs requires the data owner's permission. The applicable terms are those of the data source's terms of use [CITATION NEEDED].


# 11 Conclusion and future work

Within two and a half seasons of verified event data, player quality, measured as possession value, travels between clubs, and no design detected an effect of the team's system on it. The best forecast for a signing is his own record shrunk toward his role's norm; his playing profile drifts toward that norm too. These conclusions are provisional in a precise sense: several confirmatory tests are registered and will run once on matches that did not exist when they were written (Table 27).


**Table 27.** Tests awaiting fresh data: what each tests, where it is registered, when it runs, and the first twelve hexadecimal digits of its registration hash.

| Test | Registered in | Gate | Hash |
|---|---|---|---|
| v3 confirmatory H-A (profile follows the new system) | v3 registration | 2026-27 round 11 onwards; >= 30 movers with >= 450 post-move minutes | 7f066c47f8b2 |
| v3 confirmatory H-B (mismatch costs value) | v3 registration | 2026-27 round 11 onwards; >= 30 movers with >= 450 post-move minutes | 7f066c47f8b2 |
| H-D competition for the ball (displacement slope > 0) | v3 amendment 2 | 2026-27 round 11 onwards; >= 30 movers with >= 450 post-move minutes | 4bb1a837a4f0 |
| H-E age (age slope < 0) | v3 amendment 2 | 2026-27 round 11 onwards; >= 30 movers with >= 450 post-move minutes | 4bb1a837a4f0 |
| H-A2 new-team blend beats league-template blend | v3 amendment 3 | 2026-27 round 11 onwards; >= 30 movers with >= 450 post-move minutes | d3a86d84af95 |
| H-B2 relative-mismatch slope < 0 (with unusualness) | v3 amendment 3 | 2026-27 round 11 onwards; >= 30 movers with >= 450 post-move minutes | d3a86d84af95 |
| H-C unusualness slope < 0 | v3 amendment 3 | 2026-27 round 11 onwards; >= 30 movers with >= 450 post-move minutes | d3a86d84af95 |
| xPass v2 challenger vs v1 | config/xpass_v2_preregistration.json | 2026-27 round 11 onwards, >= 100 new matches | ee9d2cdcf36c |
| xG D-Platt vs A | config/xg_preregistration.json | run once, when at least 50 such matches are saved; never before, never again | 0113957acb33 |

Future work follows from the limitations. More seasons would raise the number of movers and manager changes, the binding constraint on power. Tracking data would make off-ball behaviour, and therefore most of what coaches mean by a system, observable. Finer roles, estimated within position groups, would sharpen both the forecasts and the mismatch measures. Goalkeeper credit needs a dedicated treatment: possession value rewards restarts, and shot-stopping is noisy over a single season.


# References

1. Decroos, T., Bransen, L., Van Haaren, J. and Davis, J. (2019). Actions Speak Louder than Goals: Valuing Player Actions in Soccer. In Proceedings of the 25th ACM SIGKDD International Conference on Knowledge Discovery & Data Mining (KDD '19).
2. Fernández, J., Bornn, L. and Cervone, D. (2021). A framework for the fine-grained evaluation of the instantaneous expected value of soccer possessions. Machine Learning.
3. Singh, K. (2018). Introducing Expected Threat (xT). Blog post.
4. Dixon, M. J. and Coles, S. G. (1997). Modelling association football scores and inefficiencies in the football betting market. Journal of the Royal Statistical Society: Series C (Applied Statistics).
5. Koopman, S. J. and Lit, R. (2015). A dynamic bivariate Poisson model for analysing and forecasting match results in the English Premier League. Journal of the Royal Statistical Society: Series A (Statistics in Society).
6. Kalman, R. E. (1960). A New Approach to Linear Filtering and Prediction Problems. Journal of Basic Engineering.
7. Yurko, R., Ventura, S. and Horowitz, M. (2019). nflWAR: a reproducible method for offensive player evaluation in football. Journal of Quantitative Analysis in Sports.
8. Altman, D. (n.d.). Introducing xGAR: expected goals above replacement. smarterscout (web article).
9. Pelechrinis, K. and Winston, W. (2018). A Skellam Regression Model for Quantifying Positional Value in Soccer. arXiv:1807.07536.
10. Andorra, A. and Göbel, M. (2024). Unveiling True Talent: The Soccer Factor Model for Skill Evaluation. arXiv:2412.05911.
11. Guo, C., Pleiss, G., Sun, Y. and Weinberger, K. Q. (2017). On Calibration of Modern Neural Networks. In Proceedings of the 34th International Conference on Machine Learning (ICML).
12. Efron, B. (1979). Bootstrap Methods: Another Look at the Jackknife. The Annals of Statistics.
13. Staiger, D. and Stock, J. H. (1997). Instrumental Variables Regression with Weak Instruments. Econometrica.
14. Nosek, B. A., Ebersole, C. R., DeHaven, A. C. and Mellor, D. T. (2018). The preregistration revolution. Proceedings of the National Academy of Sciences (PNAS).
15. Spearman, C. (1910). Correlation calculated from faulty data. British Journal of Psychology.
16. Brown, W. (1910). Some experimental results in the correlation of mental abilities. British Journal of Psychology.
17. Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python. Journal of Machine Learning Research.
18. Seabold, S. and Perktold, J. (2010). statsmodels: Econometric and statistical modeling with Python. In Proceedings of the 9th Python in Science Conference.


# Appendix A. Pre-registrations and amendments


**Table 28.** Every registration and amendment file: what it registers, its current sha256 (first twelve digits), the commit that first added it and that commit's date, and the recorded verdict or status. Amendments inside a file are dated in the file.

| File | Registers | sha256 | Commit | Date | Verdict / status |
|---|---|---|---|---|---|
| config/xg_preregistration.json | xG v1.2 against a Platt-calibrated challenger (fresh data) | 0113957acb33 | 31cd6b4 | 2026-11-17 | PENDING · run once, when at least 50 such matches are saved; never before, never again |
| config/xpass_v2_preregistration.json | xPass v1 against the path (b) challenger (fresh data), with amendments 1 and 2 | ee9d2cdcf36c | 5d73b0f | 2026-11-20 | PENDING · 2026-27 round 11 onwards, >= 100 new matches |
| config/system_fit_preregistration.json | System fit v1 and the mover test (amendment 1: screened features inside) | 4eaf7d2a6b85 | b0b1bc5 | 2026-11-24 | FAILURE |
| config/system_fit_v2_preregistration.json | System fit v2: IV control function and manager-change event study | c3511b0b4723 | 1c6e2b9 | 2026-11-29 | NOT TESTABLE |
| config/system_fit_v3_preregistration.json | System fit v3: H-A and H-B, confirmatory H-A/H-B/H-C/H-D on fresh data (amendments 2, 3) | bbe8be7b52b1 | 8b7ea79 | 2026-11-30 | SUCCESS |
| config/position_models_preregistration.json | xDuel and PSxG v1 | 7c6a413a1242 | e487390 | 2026-11-30 | False |
| config/position_models_v2_preregistration.json | xDuel and PSxG v2 (calibrated), test on fresh data | e4451bb58e61 | fc1d687 | 2026-11-30 | CV-validated, test pending |
| config/turnover_danger.json | Turnover danger: expected opponent danger after a turnover | 31d858496710 | b368e96 | 2026-12-02 | development out-of-fold; 2026-27 r1-10 predicted by the rule's choice fitted on all development data (descriptive only) |
| config/par_diamonds.json | PAR, club data and diamonds | c5d4d64dfbef | 92a2abc | 2026-12-02 | DESCRIPTIVE (validation results reported) |
| config/par_diamonds_amendment1.json | Amendment 1: k with an intercept | 5f9b4cfb22c3 | 5914c7a | 2026-12-02 | DESCRIPTIVE (labelled amendment) |
| config/par_v2_transitions.json | PAR v2 fixes, transitions and promising attacks ended | c22c44ba04b6 | bccfc47 | 2026-12-03 | DESCRIPTIVE |

Table 28 lists the registrations. System-fit amendments 2 and 3 are separate commits on the v3 registration (Appendix B).


# Appendix B. Commit log


**Table 29.** Repository commit log, oldest first (hash, date, subject).

| Commit | Date | Subject |
|---|---|---|
| d1e4240 | 2026-11-15 | Freeze data pl-2024-27-v1: 860 verified matches, QA clean |
| 19dee6b | 2026-11-15 | Player tables for pl-2024-27-v1 |
| 7dd7a50 | 2026-11-16 | xG model v1 on pl-2024-27-v1 |
| 453983f | 2026-11-16 | xG v1.1: per-fold selection, big-chance and context variants |
| 21426df | 2026-11-16 | xG v1.2: free-kick fix, model comparison on development data |
| 31cd6b4 | 2026-11-17 | xG: v1.2-A current, test pre-registered |
| 3f4fe60 | 2026-11-17 | Visuals toolkit, data and xG visuals |
| db1d47f | 2026-11-17 | xPass v1 on pl-2024-27-v1 (no team context) |
| bda300e | 2026-11-18 | xPass v1: test metrics recomputed once from frozen models after crash |
| cb308c2 | 2026-11-18 | Team context layer v1 |
| fea9669 | 2026-11-18 | Managers, phases v1.1, block and line measures |
| 4b14093 | 2026-11-18 | Managers fixed, phases v1.2, offside measures revised |
| 6f449c3 | 2026-11-18 | Phases v1.3 |
| cca45c3 | 2026-11-18 | Phases v1.4 |
| a3e17ca | 2026-11-18 | Phases v1.5 |
| aa64203 | 2026-11-18 | Style axes, archetypes and dynamic ratings v1 |
| 5d73b0f | 2026-11-20 | xPass v2 with team context |
| fd90013 | 2026-11-20 | xPass: pre-registration amended, line endings fixed, leftovers removed |
| e851ba4 | 2026-11-20 | xPass: noise limits at test-set size |
| cb20521 | 2026-11-20 | Possession value v1 |
| 6dc9e8b | 2026-11-24 | Roles v1 |
| 3dc091d | 2026-11-24 | Possession value v1.1: xG shots, restart baseline |
| b0b1bc5 | 2026-11-24 | System-fit pre-registration |
| b89a2fc | 2026-11-29 | System-fit pre-registration amendment 1: screened features |
| 5f4638b | 2026-11-29 | System fit v1 |
| 4b4ee64 | 2026-11-29 | Mover test (pre-registered) |
| 1c6e2b9 | 2026-11-29 | System-fit v2 pre-registration |
| 8996797 | 2026-11-29 | System fit v2 (IV + manager changes) |
| 8b7ea79 | 2026-11-30 | System-fit v3 pre-registration |
| e1f6200 | 2026-11-30 | System fit v3 (profile + mismatch) |
| 9027c8f | 2026-11-30 | System fit v3 robustness (exploratory) |
| 3abe3ca | 2026-11-30 | System-fit v3 confirmatory amendment 2 |
| dfb1454 | 2026-11-30 | Scouting cards (descriptive) |
| 8b8bbb9 | 2026-11-30 | System-fit v3 confirmatory amendment 3 |
| b860cce | 2026-11-30 | App v1 |
| e487390 | 2026-11-30 | Position models pre-registration (xDuel, PSxG) |
| ab05cd2 | 2026-11-30 | Position metrics + xDuel and PSxG models |
| fc1d687 | 2026-11-30 | Position models v2 pre-registration (calibrated xDuel and PSxG) |
| c900882 | 2026-11-30 | Positions v2: groups, quotas, calibrated duel and PSxG models (test pending) |
| 9bcc9ba | 2026-12-01 | App v2: position pages, fixes, highlights |
| 7a7f3c8 | 2026-12-01 | PV v1.2: penalty baseline + sensitivity checks |
| a545755 | 2026-12-01 | Fix player page syntax error; test that front-end JS parses |
| b368e96 | 2026-12-02 | Turnover danger pre-registration (written before any model was fitted) |
| 729ffab | 2026-12-02 | Turnover danger (actual vs expected) |
| 92a2abc | 2026-12-02 | PAR + diamonds settings |
| 5914c7a | 2026-12-02 | PAR + diamonds amendment 1: k with an intercept |
| b6058db | 2026-12-03 | PAR, diamonds, club data, plain language |
| bccfc47 | 2026-12-03 | PAR v2 + transitions settings |
| aaf9b58 | 2026-12-04 | PAR v2 fixes, npxG on card, transitions, promising attacks ended |
| bf8f61a | 2026-12-04 | App v3: Matchday front end |
| 3884bb9 | 2026-12-06 | Checkpoint: homepage at /, Hub at /hub (WIP) |
| ca04471 | 2026-12-06 | Checkpoint: technical report builder (WIP) |
| b3435b6 | 2026-12-06 | Homepage + technical report |
| d791910 | 2026-12-06 | Club value rules (config/club_value.json), written before any computation |
| dec1ca3 | 2026-12-06 | Club value amendment 1 (written after the registered run was seen) |
| 34a8999 | 2026-12-06 | Club-specific transfer value |
| 3998e6e | 2026-12-06 | Bargains rules (config/bargains.json), written before any market data |
| 206f0cc | 2026-12-06 | Market values, contracts and wages (template + rules) |

Table 29 is generated from the repository at build time.


# Appendix C. Full results tables


**Table 30.** xG (current model) calibration on development data, ten equal-width bins.

| Bin | Shots | Observed | Predicted |
|---|---|---|---|
| 0.0-0.1 | 13,356 | 0.048 | 0.050 |
| 0.1-0.2 | 3,550 | 0.144 | 0.140 |
| 0.2-0.3 | 1,168 | 0.273 | 0.244 |
| 0.3-0.4 | 538 | 0.336 | 0.345 |
| 0.4-0.5 | 268 | 0.388 | 0.445 |
| 0.5-0.6 | 133 | 0.519 | 0.546 |
| 0.6-0.7 | 78 | 0.590 | 0.649 |
| 0.7-0.8 | 47 | 0.617 | 0.750 |
| 0.8-0.9 | 27 | 0.852 | 0.860 |
| 0.9-1.0 | 13 | 0.923 | 0.929 |


**Table 31.** Style ratings, test season: one-step-ahead RMSE for every metric and baseline.

| Metric | Filter | No opponent | No game state | Season mean | Last five | League mean |
|---|---|---|---|---|---|---|
| axis1 | 0.721 | 0.847 | 0.813 | 0.990 | 0.939 | 1.068 |
| axis2 | 0.767 | 0.792 | 0.787 | 0.958 | 0.894 | 0.899 |
| axis3 | 0.847 | 0.900 | 0.858 | 1.004 | 1.015 | 0.931 |
| axis4 | 0.863 | 0.877 | 0.853 | 0.969 | 0.969 | 0.865 |
| axis5 | 0.906 | 0.912 | 0.908 | 0.994 | 0.987 | 0.943 |
| block_height_mix_m | 3.550 | 3.799 | 3.770 | 4.787 | 4.475 | 4.437 |
| crosses_per_entry | 0.148 | 0.149 | 0.159 | 0.166 | 0.163 | 0.165 |
| directness | 0.054 | 0.055 | 0.055 | 0.060 | 0.059 | 0.061 |
| field_tilt | 0.088 | 0.088 | 0.126 | 0.157 | 0.151 | 0.164 |
| log_ppda | 0.295 | 0.315 | 0.321 | 0.383 | 0.352 | 0.372 |
| long_ball_share | 0.040 | 0.048 | 0.047 | 0.055 | 0.054 | 0.066 |
| offside_trap_usage | 0.626 | 0.628 | 0.634 | 0.717 | 0.676 | 0.677 |
| passes_per_possession | 0.756 | 0.876 | 0.853 | 1.020 | 0.959 | 1.124 |
| possession_share | 0.069 | 0.069 | 0.095 | 0.127 | 0.119 | 0.130 |
| press_height_m | 4.950 | 5.089 | 5.229 | 5.956 | 5.739 | 5.774 |
| progression_speed_ms | 0.318 | 0.334 | 0.337 | 0.367 | 0.358 | 0.394 |
| recv_mean_x_m | 3.593 | 4.088 | 3.908 | 4.755 | 4.683 | 4.539 |
| recv_share_behind_block | 0.044 | 0.047 | 0.044 | 0.053 | 0.051 | 0.050 |


**Table 32.** Mover test, every secondary outcome and window: RMSE of the kept model and the baselines.

| Outcome | Window | n | M0 (kept) | B1 | B2 | B3 |
|---|---|---|---|---|---|---|
| y1_rating_p90 | 2024-25 -> 2025-26 | 30 | 0.0581 | 0.0743 | 0.0782 | 0.0665 |
| y1_rating_p90 | 2025-26 -> 2026-27 | 22 | 0.0720 | 0.0750 | 0.1004 | 0.0923 |
| y2_pass_p90 | pooled | 52 | 0.0402 | 0.0481 | 0.0437 | 0.0416 |
| y2_pass_p90 | 2024-25 -> 2025-26 | 30 | 0.0387 | 0.0488 | 0.0405 | 0.0336 |
| y2_pass_p90 | 2025-26 -> 2026-27 | 22 | 0.0450 | 0.0455 | 0.0534 | 0.0496 |
| y3_carry_p90 | pooled | 52 | 0.0303 | 0.0308 | 0.0424 | 0.0289 |
| y3_carry_p90 | 2024-25 -> 2025-26 | 30 | 0.0293 | 0.0303 | 0.0394 | 0.0258 |
| y3_carry_p90 | 2025-26 -> 2026-27 | 22 | 0.0336 | 0.0325 | 0.0515 | 0.0439 |
| y4_pcoe_p100 | pooled | 52 | 2.9174 | 3.1744 | 3.2702 | 3.0812 |
| y4_pcoe_p100 | 2024-25 -> 2025-26 | 30 | 3.0792 | 3.3005 | 3.3156 | 3.4496 |
| y4_pcoe_p100 | 2025-26 -> 2026-27 | 22 | 2.2620 | 2.6872 | 3.1063 | 2.3079 |
| y5_npxg_xa_p90 | pooled | 52 | 0.0876 | 0.0966 | 0.1130 | 0.0892 |
| y5_npxg_xa_p90 | 2024-25 -> 2025-26 | 30 | 0.0960 | 0.1054 | 0.1191 | 0.0987 |
| y5_npxg_xa_p90 | 2025-26 -> 2026-27 | 22 | 0.0479 | 0.0555 | 0.0885 | 0.0558 |
| y6_def_adj_p90 | pooled | 52 | 1.3228 | 1.4410 | 1.8583 | 1.3456 |
| y6_def_adj_p90 | 2024-25 -> 2025-26 | 30 | 1.2034 | 1.3557 | 1.8839 | 1.4621 |
| y6_def_adj_p90 | 2025-26 -> 2026-27 | 22 | 1.6747 | 1.7061 | 1.7659 | 1.9523 |

Table 30, Table 31 and Table 32 give the full versions of results summarised in the chapters.


# Appendix D. Reproducibility


**Table 33.** Software environment at build time (read from the running interpreter).

| Component | Version |
|---|---|
| Python | 3.12.3 |
| pandas | 2.3.3 |
| numpy | 1.26.4 |
| scikit-learn | 1.9.0 |
| statsmodels | 0.14.2 |
| scipy | 1.17.1 |
| pyarrow | 22.0.0 |
| fastapi | 0.115.14 |
| uvicorn | 0.52.4 |
| matplotlib | 3.8.4 |
| reportlab | 5.0.1 |
| playwright | 1.61.0 |
| Pillow | 10.4.0 |
| Operating system | Windows-11-10.0.26300-SP0 |

Table 33 lists the environment. Every output is rebuilt by the stage commands documented in each module's docstring, for example `python src/xg_model.py dev` then `final`, `python src/par.py`, `python src/par_v2.py par`, `python src/transitions.py build cv units variance` and `python src/promising.py build choose cv players`; the app data by `python app/build_data.py`, `app/build_data_v2.py` and `app/build_data_v3.py export`; this report by `python src/report/build_report.py`. Test-season stages refuse to run a second time, and fresh-data tests refuse to run before their gate. Settings hashes are verified before each stage, and frozen-file snapshots (data/*/prior_file_hashes.json) are checked by the test suite.


# Appendix E. Glossary

- **AUC**: area under the ROC curve; the probability that a random positive is ranked above a random negative.
- **Brier score**: mean squared difference between predicted probability and outcome.
- **ECE**: expected calibration error (Equation 1).
- **Keep rule**: a candidate model is kept only if it beats the incumbent in every fold and does not worsen calibration beyond a tolerance.
- **npxG**: non-penalty expected goals. **xGD**: expected goal difference.
- **PAR / PAA**: points above replacement / above average (Equation 10).
- **PCOE**: pass completion over expected, per 100 passes.
- **Possession value (VAEP)**: change in the probabilities of scoring and conceding caused by an action (Equation 4).
- **Replacement level**: the value per 90 of fringe players of a position group.
- **Role**: a cluster of player-seasons by zone profiles of on-ball and defensive actions.
- **Spearman-Brown**: step-up of a half-length reliability to full length (Equation 2).
- **Style axes**: factor scores summarising team style descriptors; **style ratings**: their filtered pre-match states (Equation 5).
- **Verdicts**: SUCCESS, FAILURE, NOT TESTABLE (registered tests); EXPLORATORY (not registered); DESCRIPTIVE (no test).


# Appendix F. Tools and assistance

[Describe the tools and assistance used, including AI coding assistants, as required by your institution]


# Appendix G. Number provenance

Every number in this report, with its identifier (the dotted underline in the HTML version shows the same source on hover), the text as printed, the source file and the field read. Kinds: read (a field of a saved file), regex (a number extracted from a text field), agg (an aggregate over a saved table's rows), derived (a stated expression of read numbers), sha (a file hash), git (repository or environment metadata). tests/test_report.py re-reads every entry and checks that it matches.


**Table 34.** Provenance of every number (generated by the build script).

| Id | Value | Kind | Source | Field |
|---|---|---|---|---|
| N1 | pl-2024-27-v1 | read | data_version.txt | version |
| N2 | 206f0cc | git | git | git rev-parse --short HEAD (commit the report was built from) |
| N3 | 860 | read | data_version.txt | matches_passing_total |
| N4 | 1,311,615 | read | data_version.txt | total_events |
| N5 | 0.0615 | read | app/data/results.json | movers/results/primary/rmse/M0 (kept) |
| N6 | 0.0687 | read | app/data/results.json | movers/results/primary/rmse/B3 |
| N7 | -0.0148 | read | app/data/results.json | movers/results/primary/diff_ci95/0 |
| N8 | 0.0007 | read | app/data/results.json | movers/results/primary/diff_ci95/1 |
| N9 | 52 | read | app/data/results.json | movers/results/primary/n |
| N10 | 8.1 | read | data/par_v2/par_v2.json | b_team_baseline/v2/mae |
| N11 | xG (xg-v1.2) | read | app/data/models.json | models/0/name |
| N12 | SUCCESS | read | app/data/models.json | models/0/verdict |
| N13 | beats both baselines on the held-out 2026-27 rounds 1-10 (scored once) | read | app/data/models.json | models/0/verdict_note |
| N14 | Possession value (pv-v1 / v1.1) | read | app/data/models.json | models/1/name |
| N15 | SUCCESS | read | app/data/models.json | models/1/verdict |
| N16 | beats the xT grid and location-only baselines on 2026-27 rounds 1-10 (scored … | read | app/data/models.json | models/1/verdict_note |
| N17 | xPass (xpass-v1) | read | app/data/models.json | models/2/name |
| N18 | SUCCESS | read | app/data/models.json | models/2/verdict |
| N19 | beats pass-type baselines on 2026-27 rounds 1-10; team context added nothing | read | app/data/models.json | models/2/verdict_note |
| N20 | Style ratings (style-ratings-v1) | read | app/data/models.json | models/3/name |
| N21 | SUCCESS | read | app/data/models.json | models/3/verdict |
| N22 | the filter beats season, last-5 and league means on every axis in 2026-27 rou… | read | app/data/models.json | models/3/verdict_note |
| N23 | Roles (roles-v1) | read | app/data/models.json | models/4/name |
| N24 | DESCRIPTIVE | read | app/data/models.json | models/4/verdict |
| N25 | unsupervised; validated by stability (bootstrap ARI), not a prediction test | read | app/data/models.json | models/4/verdict_note |
| N26 | System fit v1 (pre-registered) | read | app/data/models.json | models/5/name |
| N27 | FAILURE | read | app/data/models.json | models/5/verdict |
| N28 | own-team style terms (M1) never beat the no-system model (M0) in cross-valida… | read | app/data/models.json | models/5/verdict_note |
| N29 | Mover test (pre-registered) | read | app/data/models.json | models/6/name |
| N30 | FAILURE | read | app/data/models.json | models/6/verdict |
| N31 | M0 vs best baseline RMSE difference -0.0072, 95% interval [-0.0148, +0.0007] … | read | app/data/models.json | models/6/verdict_note |
| N32 | System fit v2: IV design (pre-registered) | read | app/data/models.json | models/7/name |
| N33 | NOT TESTABLE | read | app/data/models.json | models/7/verdict |
| N34 | both style axes had weak instruments | read | app/data/models.json | models/7/verdict_note |
| N35 | System fit v2: manager-change event study (pre-registered, secondary) | read | app/data/models.json | models/8/name |
| N36 | FAILURE | read | app/data/models.json | models/8/verdict |
| N37 | primary outcome inside the placebo range on both axes (1 of 12 outcome-axis c… | read | app/data/models.json | models/8/verdict_note |
| N38 | System fit v3 H-A: profile follows the new system | read | app/data/models.json | models/9/name |
| N39 | SUCCESS | read | app/data/models.json | models/9/verdict |
| N40 | pre-registered, previously used sample; exploratory robustness: the league-ro… | read | app/data/models.json | models/9/verdict_note |
| N41 | System fit v3 H-B: mismatch costs value | read | app/data/models.json | models/10/name |
| N42 | SUCCESS | read | app/data/models.json | models/10/verdict |
| N43 | pre-registered, previously used sample; exploratory robustness: not specific … | read | app/data/models.json | models/10/verdict_note |
| N44 | System fit v3 robustness | read | app/data/models.json | models/11/name |
| N45 | EXPLORATORY | read | app/data/models.json | models/11/verdict |
| N46 | shrinkage control, placebos and confounder checks; registered verdicts unchan… | read | app/data/models.json | models/11/verdict_note |
| N47 | pl-2024-27-v1 | read | data_version.txt | version |
| N48 | 860 | read | data_version.txt | matches_passing_total |
| N49 | 380 | regex | data_version.txt | matches (passing / quarantined / error)/2024-25 ~ /^(\d+)/ group 1 |
| N50 | 380 | regex | data_version.txt | matches (passing / quarantined / error)/2025-26 ~ /^(\d+)/ group 1 |
| N51 | 100 | regex | data_version.txt | matches (passing / quarantined / error)/2026-27 ~ /^(\d+)/ group 1 |
| N52 | 1,311,615 | read | data_version.txt | total_events |
| N53 | 860 | read | data_version.txt | raw_files |
| N54 | duplicate 5, superseded 1 | read | data_version.txt | pages_set_aside |
| N55 | 380 | regex | data/checks/qa_summary.csv | note@season=2024-25&check_id=27 ~ /(\d+) matches pass/ group 1 |
| N56 | 175,428 | regex | data/checks/qa_summary.csv | note@season=2024-25&check_id=27 ~ /([\d,]+) comparisons/ group 1 |
| N57 | 8,360 | regex | data/checks/qa_summary.csv | note@season=2024-25&check_id=27 ~ /comparisons \(([\d,]+) team/ group 1 |
| N58 | 167,068 | regex | data/checks/qa_summary.csv | note@season=2024-25&check_id=27 ~ /team, ([\d,]+) player/ group 1 |
| N59 | 0 | regex | data/checks/qa_summary.csv | note@season=2024-25&check_id=27 ~ /verified stats; (\d+) mismatches/ group 1 |
| N60 | 380 | regex | data/checks/qa_summary.csv | note@season=2025-26&check_id=27 ~ /(\d+) matches pass/ group 1 |
| N61 | 175,439 | regex | data/checks/qa_summary.csv | note@season=2025-26&check_id=27 ~ /([\d,]+) comparisons/ group 1 |
| N62 | 8,360 | regex | data/checks/qa_summary.csv | note@season=2025-26&check_id=27 ~ /comparisons \(([\d,]+) team/ group 1 |
| N63 | 167,079 | regex | data/checks/qa_summary.csv | note@season=2025-26&check_id=27 ~ /team, ([\d,]+) player/ group 1 |
| N64 | 0 | regex | data/checks/qa_summary.csv | note@season=2025-26&check_id=27 ~ /verified stats; (\d+) mismatches/ group 1 |
| N65 | 100 | regex | data/checks/qa_summary.csv | note@season=2026-27&check_id=27 ~ /(\d+) matches pass/ group 1 |
| N66 | 46,200 | regex | data/checks/qa_summary.csv | note@season=2026-27&check_id=27 ~ /([\d,]+) comparisons/ group 1 |
| N67 | 2,200 | regex | data/checks/qa_summary.csv | note@season=2026-27&check_id=27 ~ /comparisons \(([\d,]+) team/ group 1 |
| N68 | 44,000 | regex | data/checks/qa_summary.csv | note@season=2026-27&check_id=27 ~ /team, ([\d,]+) player/ group 1 |
| N69 | 0 | regex | data/checks/qa_summary.csv | note@season=2026-27&check_id=27 ~ /verified stats; (\d+) mismatches/ group 1 |
| N70 | 1,047 | regex | data/checks/qa_summary.csv | note@season=2024-25&check_id=28 ~ /Total points (\d+)/ group 1 |
| N71 | 287 | regex | data/checks/qa_summary.csv | note@season=2024-25&check_id=28 ~ /wins (\d+)/ group 1 |
| N72 | 93 | regex | data/checks/qa_summary.csv | note@season=2024-25&check_id=28 ~ /draws (\d+)/ group 1 |
| N73 | 1,036 | regex | data/checks/qa_summary.csv | note@season=2025-26&check_id=28 ~ /Total points (\d+)/ group 1 |
| N74 | 276 | regex | data/checks/qa_summary.csv | note@season=2025-26&check_id=28 ~ /wins (\d+)/ group 1 |
| N75 | 104 | regex | data/checks/qa_summary.csv | note@season=2025-26&check_id=28 ~ /draws (\d+)/ group 1 |
| N76 | 2026-11-15 | read | data_version.txt | date |
| N77 | 75a2e41d65d0 | read | data_version.txt | manifest_sha256 |
| N78 | 1b8fb95c4250 | read | data_version.txt | raw_hashes_sha256 |
| N79 | 1-10 | read | config/xg_preregistration.json | data_at_registration/rounds_saved |
| N80 | 0 | read | config/xg_preregistration.json | data_at_registration/matches_from_round_11_saved |
| N81 | 20241 | read | data/model/dev_results.json | seed |
| N82 | 19,178 | read | data/model/dev_results.json | n_dev_shots |
| N83 | 760 | read | data/model/dev_results.json | n_dev_matches |
| N84 | keep the model only if its log loss is lower than the baseline's in ALL 5 fol… | read | config/turnover_danger.json | registration/keep_rule/binary |
| N85 | 24,425 | read | data/system_fit/lpo_summary.json | n_player_matches |
| N86 | 0.101 | read | data/system_fit/lpo_summary.json | team_match_axis_mean_abs_change/axis1 |
| N87 | 0.991 | read | data/system_fit/lpo_summary.json | team_match_axis_sd/axis1 |
| N88 | 0.054 | read | data/system_fit/lpo_summary.json | prematch_rating_mean_abs_change/axis1 |
| N89 | 0.4 | read | config/app_v3.json | scout_view/hide_reliability_below |
| N90 | 0.11 | read | data/model/dev_results.json | comparison/gain_pct |
| N91 | 31 | read | data/model/xg_v1.2/dev_results.json | free_kick/n_odd_dev |
| N92 | No candidate met all three conditions; kept A. Failed: B: i, iii; C: i; D-iso… | read | data/model/xg_v1.2/dev_results.json | reason |
| N93 | xg-v1.2 | read | config/xg_model.json | current |
| N94 | v1.1 plus the free-kick fix; better than v1.1 in all 5 folds | read | config/xg_model.json | current_reason |
| N95 | 0.28388 | read | data/model/dev_results.json | dev_cv/main/log_loss |
| N96 | 0.08025 | read | data/model/dev_results.json | dev_cv/main/brier |
| N97 | 0.75421 | read | data/model/dev_results.json | dev_cv/main/auc |
| N98 | 0.01044 | read | data/model/dev_results.json | dev_cv/main/ece |
| N99 | 0.29769 | read | data/model/dev_results.json | dev_cv/distance_angle/log_loss |
| N100 | 0.08370 | read | data/model/dev_results.json | dev_cv/distance_angle/brier |
| N101 | 0.70952 | read | data/model/dev_results.json | dev_cv/distance_angle/auc |
| N102 | 0.00653 | read | data/model/dev_results.json | dev_cv/distance_angle/ece |
| N103 | 0.26601 | read | data/model/final_results.json | test/main/log_loss |
| N104 | 0.07406 | read | data/model/final_results.json | test/main/brier |
| N105 | 0.74690 | read | data/model/final_results.json | test/main/auc |
| N106 | 0.00708 | read | data/model/final_results.json | test/main/ece |
| N107 | 0.28028 | read | data/model/final_results.json | test/distance_angle/log_loss |
| N108 | 0.07703 | read | data/model/final_results.json | test/distance_angle/brier |
| N109 | 0.69074 | read | data/model/final_results.json | test/distance_angle/auc |
| N110 | 0.00896 | read | data/model/final_results.json | test/distance_angle/ece |
| N111 | 0.26127 | read | data/model/xg_v1.1/final_results.json | test/main/log_loss |
| N112 | 0.07277 | read | data/model/xg_v1.1/final_results.json | test/main/brier |
| N113 | 0.75838 | read | data/model/xg_v1.1/final_results.json | test/main/auc |
| N114 | 0.00916 | read | data/model/xg_v1.1/final_results.json | test/main/ece |
| N115 | 0.28102 | read | data/model/xg_v1.2/final_results.json | variants_dev/main/log_loss |
| N116 | 0.07976 | read | data/model/xg_v1.2/final_results.json | variants_dev/main/brier |
| N117 | 0.76329 | read | data/model/xg_v1.2/final_results.json | variants_dev/main/auc |
| N118 | 0.00520 | read | data/model/xg_v1.2/final_results.json | variants_dev/main/ece |
| N119 | 243 | read | data/model/final_results.json | test/goals |
| N120 | 257.7 | read | data/model/final_results.json | test/xg_sum |
| N121 | 146 | read | data/model/final_results.json | penalty/scored |
| N122 | 175 | read | data/model/final_results.json | penalty/taken |
| N123 | 0.834 | read | data/model/final_results.json | penalty/rate |
| N124 | 0.772 | read | data/model/final_results.json | penalty/ci95/0 |
| N125 | 0.882 | read | data/model/final_results.json | penalty/ci95/1 |
| N126 | 0.4-0.6 | read | data/model/xg_v1.2/dev_results.json | high_xg/A/0/bin |
| N127 | 401 | read | data/model/xg_v1.2/dev_results.json | high_xg/A/0/shots |
| N128 | 173 | read | data/model/xg_v1.2/dev_results.json | high_xg/A/0/goals |
| N129 | 191.9 | read | data/model/xg_v1.2/dev_results.json | high_xg/A/0/predicted |
| N130 | 175 | read | data/model/xg_v1.2/dev_results.json | high_xg/A/0/lo90 |
| N131 | 208 | read | data/model/xg_v1.2/dev_results.json | high_xg/A/0/hi90 |
| N132 | 0.6-0.8 | read | data/model/xg_v1.2/dev_results.json | high_xg/A/7/bin |
| N133 | 125 | read | data/model/xg_v1.2/dev_results.json | high_xg/A/7/shots |
| N134 | 75 | read | data/model/xg_v1.2/dev_results.json | high_xg/A/7/goals |
| N135 | 85.9 | read | data/model/xg_v1.2/dev_results.json | high_xg/A/7/predicted |
| N136 | 77 | read | data/model/xg_v1.2/dev_results.json | high_xg/A/7/lo90 |
| N137 | 94 | read | data/model/xg_v1.2/dev_results.json | high_xg/A/7/hi90 |
| N138 | 0.8-1.0 | read | data/model/xg_v1.2/dev_results.json | high_xg/A/14/bin |
| N139 | 40 | read | data/model/xg_v1.2/dev_results.json | high_xg/A/14/shots |
| N140 | 35 | read | data/model/xg_v1.2/dev_results.json | high_xg/A/14/goals |
| N141 | 35.3 | read | data/model/xg_v1.2/dev_results.json | high_xg/A/14/predicted |
| N142 | 32 | read | data/model/xg_v1.2/dev_results.json | high_xg/A/14/lo90 |
| N143 | 38 | read | data/model/xg_v1.2/dev_results.json | high_xg/A/14/hi90 |
| N144 | 0113957acb33 | sha | config/xg_preregistration.json | sha256(file) |
| N145 | 2026-27 matches from round 11 onwards (rounds inferred from dates as in src/q… | read | config/xg_preregistration.json | test_set |
| N146 | run once, when at least 50 such matches are saved; never before, never again | read | config/xg_preregistration.json | trigger |
| N147 | D-Platt's log loss is lower than A's in at least 4 of the 5 groups | read | config/xg_preregistration.json | rule/i |
| N148 | D-Platt's pooled ECE (10 equal-width bins) is no worse than A's | read | config/xg_preregistration.json | rule/ii |
| N149 | in the 0.4-0.6 and 0.6-0.8 xG bins (each model's own xG), D-Platt's goals are… | read | config/xg_preregistration.json | rule/iii |
| N150 | D-Platt becomes current only if it meets all three; otherwise A stays current… | read | config/xg_preregistration.json | rule/decision |
| N151 | 158,506 | read | data/model/xpass_v1/leakage.json | failed_passes |
| N152 | 41% | read | data/model/xpass_v1/leakage.json | within2_stop |
| N153 | 1.00 | read | data/model/xpass_v1/leakage.json | ratio_median |
| N154 | 0.0026 | read | data/model/xpass_v1/leakage.json | angle_diff |
| N155 | strong end-point leakage: START-ONLY is the main model | read | data/model/xpass_v1/leakage.json | verdict |
| N156 | 0.3038 | read | data/model/xpass_v1/final_results.json | test/main/log_loss |
| N157 | 0.0941 | read | data/model/xpass_v1/final_results.json | test/main/brier |
| N158 | 0.9004 | read | data/model/xpass_v1/final_results.json | test/main/auc |
| N159 | 0.0024 | read | data/model/xpass_v1/final_results.json | test/main/ece |
| N160 | 0.2528 | read | data/model/xpass_v1/final_results.json | test/FULL variant/log_loss |
| N161 | 0.0780 | read | data/model/xpass_v1/final_results.json | test/FULL variant/brier |
| N162 | 0.9333 | read | data/model/xpass_v1/final_results.json | test/FULL variant/auc |
| N163 | 0.0032 | read | data/model/xpass_v1/final_results.json | test/FULL variant/ece |
| N164 | 0.3959 | read | data/model/xpass_v1/final_results.json | test/baseline: start + pass type/log_loss |
| N165 | 0.1231 | read | data/model/xpass_v1/final_results.json | test/baseline: start + pass type/brier |
| N166 | 0.8028 | read | data/model/xpass_v1/final_results.json | test/baseline: start + pass type/auc |
| N167 | 0.0098 | read | data/model/xpass_v1/final_results.json | test/baseline: start + pass type/ece |
| N168 | 0.3033 | read | data/model/xpass_v2/test_scored.json | results/xpass-v2/log_loss |
| N169 | 0.0939 | read | data/model/xpass_v2/test_scored.json | results/xpass-v2/brier |
| N170 | 0.9006 | read | data/model/xpass_v2/test_scored.json | results/xpass-v2/auc |
| N171 | 0.0013 | read | data/model/xpass_v2/test_scored.json | results/xpass-v2/ece |
| N172 | 1 | read | data/model/xpass_v2/dev_results.json | folds_v2_better |
| N173 | 5 | read | data/model/xpass_v2/dev_results_clarified.json | folds_v2_better |
| N174 | 0.29788 | read | data/model/xpass_v2/dev_results_clarified.json | v2_pooled/log_loss |
| N175 | 0.30027 | read | data/model/xpass_v2/dev_results_clarified.json | v1_pooled/log_loss |
| N176 | False | read | data/model/xpass_v2/dev_results_clarified.json | replaces_v1 |
| N177 | the fixed 0.002 by-type tolerance failed even the no-context model (path a, v… | read | config/xpass_v2_preregistration.json | amendment/reason |
| N178 | 0.03243 | read | config/xpass_v2_preregistration.json | by_type_ece_check/p95_limits/through ball |
| N179 | +1.99 | read | data/model/xpass_v2/pcoe_by_position_v1_v2.csv | median_pcoe_per100@version=v1&position_group=centre-back |
| N180 | -1.08 | read | data/model/xpass_v2/pcoe_by_position_v1_v2.csv | median_pcoe_per100@version=v1&position_group=attacking midfield |
| N181 | 0.05820 | read | data/model/pv_v1/model_vs_baselines_dev.csv | log_loss@label=scores&model=pv-v1 (boosting) |
| N182 | 0.79555 | read | data/model/pv_v1/model_vs_baselines_dev.csv | auc@label=scores&model=pv-v1 (boosting) |
| N183 | 0.00020 | read | data/model/pv_v1/model_vs_baselines_dev.csv | ece@label=scores&model=pv-v1 (boosting) |
| N184 | 0.06031 | read | data/model/pv_v1/model_vs_baselines_dev.csv | log_loss@label=scores&model=logistic regression, same features |
| N185 | 0.78521 | read | data/model/pv_v1/model_vs_baselines_dev.csv | auc@label=scores&model=logistic regression, same features |
| N186 | 0.00114 | read | data/model/pv_v1/model_vs_baselines_dev.csv | ece@label=scores&model=logistic regression, same features |
| N187 | 0.06230 | read | data/model/pv_v1/model_vs_baselines_dev.csv | log_loss@label=scores&model=xT grid baseline |
| N188 | 0.73597 | read | data/model/pv_v1/model_vs_baselines_dev.csv | auc@label=scores&model=xT grid baseline |
| N189 | 0.00059 | read | data/model/pv_v1/model_vs_baselines_dev.csv | ece@label=scores&model=xT grid baseline |
| N190 | 0.06412 | read | data/model/pv_v1/model_vs_baselines_dev.csv | log_loss@label=scores&model=location-only (start/end x,y) |
| N191 | 0.76515 | read | data/model/pv_v1/model_vs_baselines_dev.csv | auc@label=scores&model=location-only (start/end x,y) |
| N192 | 0.00015 | read | data/model/pv_v1/model_vs_baselines_dev.csv | ece@label=scores&model=location-only (start/end x,y) |
| N193 | 0.01965 | read | data/model/pv_v1/model_vs_baselines_dev.csv | log_loss@label=concedes&model=pv-v1 (boosting) |
| N194 | 0.81140 | read | data/model/pv_v1/model_vs_baselines_dev.csv | auc@label=concedes&model=pv-v1 (boosting) |
| N195 | 0.00007 | read | data/model/pv_v1/model_vs_baselines_dev.csv | ece@label=concedes&model=pv-v1 (boosting) |
| N196 | 0.02023 | read | data/model/pv_v1/model_vs_baselines_dev.csv | log_loss@label=concedes&model=logistic regression, same features |
| N197 | 0.80645 | read | data/model/pv_v1/model_vs_baselines_dev.csv | auc@label=concedes&model=logistic regression, same features |
| N198 | 0.00012 | read | data/model/pv_v1/model_vs_baselines_dev.csv | ece@label=concedes&model=logistic regression, same features |
| N199 | 0.02343 | read | data/model/pv_v1/model_vs_baselines_dev.csv | log_loss@label=concedes&model=xT grid baseline |
| N200 | 0.55828 | read | data/model/pv_v1/model_vs_baselines_dev.csv | auc@label=concedes&model=xT grid baseline |
| N201 | 0.00001 | read | data/model/pv_v1/model_vs_baselines_dev.csv | ece@label=concedes&model=xT grid baseline |
| N202 | 0.02177 | read | data/model/pv_v1/model_vs_baselines_dev.csv | log_loss@label=concedes&model=location-only (start/end x,y) |
| N203 | 0.74344 | read | data/model/pv_v1/model_vs_baselines_dev.csv | auc@label=concedes&model=location-only (start/end x,y) |
| N204 | 0.00002 | read | data/model/pv_v1/model_vs_baselines_dev.csv | ece@label=concedes&model=location-only (start/end x,y) |
| N205 | 0.0558 | read | data/model/pv_v1/test_scored.json | results/scores/pv-v1/log_loss |
| N206 | 0.0599 | read | data/model/pv_v1/test_scored.json | results/scores/xT grid baseline/log_loss |
| N207 | 0.0193 | read | data/model/pv_v1/test_scored.json | results/concedes/pv-v1/log_loss |
| N208 | 22,086 | read | data/model/pv_v1_1/rule_counts.csv | actions@rule=shot: xG - P(scores) before |
| N209 | 12,883 | read | data/model/pv_v1_1/rule_counts.csv | actions@rule=restart baseline: goal_kick |
| N210 | 29,614 | read | data/model/pv_v1_1/rule_counts.csv | actions@rule=restart baseline: throw_in |
| N211 | 0.834 | read | data/model/pv_v1_2/penalty_baseline.json | penalty_xg |
| N212 | 0.839 | read | data/model/pv_v1_2/penalty_baseline.json | penalty_baseline_p_scores |
| N213 | 0.214 | read | data/model/pv_v1_2/penalty_baseline.json | penalty_rating_mean_v11 |
| N214 | -0.0051 | read | data/model/pv_v1_2/penalty_baseline.json | penalty_rating_mean_v12 |
| N215 | 0.6685 | read | data/positions/cv_results.json | results/xDuel_aerial/pooled/logloss_model |
| N216 | 0.6866 | read | data/positions/cv_results.json | results/xDuel_aerial/pooled/logloss_baseline |
| N217 | False | read | data/positions/cv_results.json | results/xDuel_aerial/ece_ok |
| N218 | 0.6706 | read | data/positions_v2/cv_results.json | results/xDuel_aerial_v2/pooled/logloss_model |
| N219 | True | read | data/positions_v2/cv_results.json | results/xDuel_aerial_v2/ece_ok |
| N220 | CV-validated, test pending | read | data/positions_v2/cv_results.json | results/xDuel_aerial_v2/status |
| N221 | 0.6786 | read | data/positions/cv_results.json | results/xDuel_ground/pooled/logloss_model |
| N222 | 0.6884 | read | data/positions/cv_results.json | results/xDuel_ground/pooled/logloss_baseline |
| N223 | False | read | data/positions/cv_results.json | results/xDuel_ground/ece_ok |
| N224 | 0.6763 | read | data/positions_v2/cv_results.json | results/xDuel_ground_v2/pooled/logloss_model |
| N225 | True | read | data/positions_v2/cv_results.json | results/xDuel_ground_v2/ece_ok |
| N226 | CV-validated, test pending | read | data/positions_v2/cv_results.json | results/xDuel_ground_v2/status |
| N227 | 0.5107 | read | data/positions/cv_results.json | results/PSxG/pooled/logloss_model |
| N228 | 0.5420 | read | data/positions/cv_results.json | results/PSxG/pooled/logloss_baseline |
| N229 | False | read | data/positions/cv_results.json | results/PSxG/ece_ok |
| N230 | 0.5019 | read | data/positions_v2/cv_results.json | results/PSxG_v2/pooled/logloss_model |
| N231 | True | read | data/positions_v2/cv_results.json | results/PSxG_v2/ece_ok |
| N232 | CV-validated, test pending | read | data/positions_v2/cv_results.json | results/PSxG_v2/status |
| N233 | 24 | agg | data/context/style_axes_meta.json | len(rows) in descriptors_used |
| N234 | 84 | agg | data/context/managers_validated.csv | count(rows) |
| N235 | 9.4% | read | data/context/phase_shares_v1_3_v1_4_v1_5.csv | share_possessions@version=v1.3&phase=counter |
| N236 | 21.2% | read | data/context/phase_shares_v1_3_v1_4_v1_5.csv | share_goals@version=v1.3&phase=counter |
| N237 | 7.6% | read | data/context/phase_shares_v1_3_v1_4_v1_5.csv | share_possessions@version=v1.4&phase=counter |
| N238 | 17.6% | read | data/context/phase_shares_v1_3_v1_4_v1_5.csv | share_goals@version=v1.4&phase=counter |
| N239 | 7.1% | read | data/context/phase_shares_v1_3_v1_4_v1_5.csv | share_possessions@version=v1.5&phase=counter |
| N240 | 17.3% | read | data/context/phase_shares_v1_3_v1_4_v1_5.csv | share_goals@version=v1.5&phase=counter |
| N241 | 5.0% | read | data/context/phase_shares_v1_3_v1_4_v1_5.csv | share_possessions@version=v1.3&phase=high regain |
| N242 | 12.6% | read | data/context/phase_shares_v1_3_v1_4_v1_5.csv | share_goals@version=v1.3&phase=high regain |
| N243 | 3.7% | read | data/context/phase_shares_v1_3_v1_4_v1_5.csv | share_possessions@version=v1.4&phase=high regain |
| N244 | 8.7% | read | data/context/phase_shares_v1_3_v1_4_v1_5.csv | share_goals@version=v1.4&phase=high regain |
| N245 | 3.7% | read | data/context/phase_shares_v1_3_v1_4_v1_5.csv | share_possessions@version=v1.5&phase=high regain |
| N246 | 8.8% | read | data/context/phase_shares_v1_3_v1_4_v1_5.csv | share_goals@version=v1.5&phase=high regain |
| N247 | 17.6% | read | data/context/phase_shares_v1_3_v1_4_v1_5.csv | share_possessions@version=v1.3&phase=settled attack |
| N248 | 23.4% | read | data/context/phase_shares_v1_3_v1_4_v1_5.csv | share_goals@version=v1.3&phase=settled attack |
| N249 | 18.2% | read | data/context/phase_shares_v1_3_v1_4_v1_5.csv | share_possessions@version=v1.4&phase=settled attack |
| N250 | 23.6% | read | data/context/phase_shares_v1_3_v1_4_v1_5.csv | share_goals@version=v1.4&phase=settled attack |
| N251 | 18.5% | read | data/context/phase_shares_v1_3_v1_4_v1_5.csv | share_possessions@version=v1.5&phase=settled attack |
| N252 | 23.9% | read | data/context/phase_shares_v1_3_v1_4_v1_5.csv | share_goals@version=v1.5&phase=settled attack |
| N253 | 60.2% | read | data/context/phase_shares_v1_3_v1_4_v1_5.csv | share_possessions@version=v1.3&phase=transition other |
| N254 | 13.5% | read | data/context/phase_shares_v1_3_v1_4_v1_5.csv | share_goals@version=v1.3&phase=transition other |
| N255 | 61.8% | read | data/context/phase_shares_v1_3_v1_4_v1_5.csv | share_possessions@version=v1.4&phase=transition other |
| N256 | 19.4% | read | data/context/phase_shares_v1_3_v1_4_v1_5.csv | share_goals@version=v1.4&phase=transition other |
| N257 | 61.9% | read | data/context/phase_shares_v1_3_v1_4_v1_5.csv | share_possessions@version=v1.5&phase=transition other |
| N258 | 19.4% | read | data/context/phase_shares_v1_3_v1_4_v1_5.csv | share_goals@version=v1.5&phase=transition other |
| N259 | 7.9% | read | data/context/phase_shares_v1_3_v1_4_v1_5.csv | share_possessions@version=v1.3&phase=set piece |
| N260 | 29.4% | read | data/context/phase_shares_v1_3_v1_4_v1_5.csv | share_goals@version=v1.3&phase=set piece |
| N261 | 8.8% | read | data/context/phase_shares_v1_3_v1_4_v1_5.csv | share_possessions@version=v1.4&phase=set piece |
| N262 | 30.6% | read | data/context/phase_shares_v1_3_v1_4_v1_5.csv | share_goals@version=v1.4&phase=set piece |
| N263 | 8.8% | read | data/context/phase_shares_v1_3_v1_4_v1_5.csv | share_possessions@version=v1.5&phase=set piece |
| N264 | 30.6% | read | data/context/phase_shares_v1_3_v1_4_v1_5.csv | share_goals@version=v1.5&phase=set piece |
| N265 | 5 | read | data/context/style_axes_meta.json | k |
| N266 | 9.66 | read | data/context/style_axes_meta.json | eigenvalues/0 |
| N267 | 2.92 | read | data/context/style_axes_meta.json | eigenvalues/1 |
| N268 | 1.78 | read | data/context/style_axes_meta.json | eigenvalues/2 |
| N269 | 1.62 | read | data/context/style_axes_meta.json | eigenvalues/3 |
| N270 | 1.26 | read | data/context/style_axes_meta.json | eigenvalues/4 |
| N271 | 23.9% | read | data/context/style_axes_meta.json | variance_explained/0 |
| N272 | 19.6% | read | data/context/style_axes_meta.json | variance_explained/1 |
| N273 | 10.9% | read | data/context/style_axes_meta.json | variance_explained/2 |
| N274 | 6.5% | read | data/context/style_axes_meta.json | variance_explained/3 |
| N275 | 5.9% | read | data/context/style_axes_meta.json | variance_explained/4 |
| N276 | 3 | read | data/context/style_axes_meta.json | n_archetypes |
| N277 | axis1 | read | app/data/results.json | style/test_rmse/0/metric |
| N278 | 0.721 | read | app/data/results.json | style/test_rmse/0/filter |
| N279 | 0.847 | read | app/data/results.json | style/test_rmse/0/no_opponent |
| N280 | 0.990 | read | app/data/results.json | style/test_rmse/0/season_mean |
| N281 | 0.939 | read | app/data/results.json | style/test_rmse/0/last5_mean |
| N282 | 1.068 | read | app/data/results.json | style/test_rmse/0/league_mean |
| N283 | axis2 | read | app/data/results.json | style/test_rmse/1/metric |
| N284 | 0.767 | read | app/data/results.json | style/test_rmse/1/filter |
| N285 | 0.792 | read | app/data/results.json | style/test_rmse/1/no_opponent |
| N286 | 0.958 | read | app/data/results.json | style/test_rmse/1/season_mean |
| N287 | 0.894 | read | app/data/results.json | style/test_rmse/1/last5_mean |
| N288 | 0.899 | read | app/data/results.json | style/test_rmse/1/league_mean |
| N289 | axis3 | read | app/data/results.json | style/test_rmse/2/metric |
| N290 | 0.847 | read | app/data/results.json | style/test_rmse/2/filter |
| N291 | 0.900 | read | app/data/results.json | style/test_rmse/2/no_opponent |
| N292 | 1.004 | read | app/data/results.json | style/test_rmse/2/season_mean |
| N293 | 1.015 | read | app/data/results.json | style/test_rmse/2/last5_mean |
| N294 | 0.931 | read | app/data/results.json | style/test_rmse/2/league_mean |
| N295 | axis4 | read | app/data/results.json | style/test_rmse/3/metric |
| N296 | 0.863 | read | app/data/results.json | style/test_rmse/3/filter |
| N297 | 0.877 | read | app/data/results.json | style/test_rmse/3/no_opponent |
| N298 | 0.969 | read | app/data/results.json | style/test_rmse/3/season_mean |
| N299 | 0.969 | read | app/data/results.json | style/test_rmse/3/last5_mean |
| N300 | 0.865 | read | app/data/results.json | style/test_rmse/3/league_mean |
| N301 | axis5 | read | app/data/results.json | style/test_rmse/4/metric |
| N302 | 0.906 | read | app/data/results.json | style/test_rmse/4/filter |
| N303 | 0.912 | read | app/data/results.json | style/test_rmse/4/no_opponent |
| N304 | 0.994 | read | app/data/results.json | style/test_rmse/4/season_mean |
| N305 | 0.987 | read | app/data/results.json | style/test_rmse/4/last5_mean |
| N306 | 0.943 | read | app/data/results.json | style/test_rmse/4/league_mean |
| N307 | block_height_mix_m | read | app/data/results.json | style/test_rmse/5/metric |
| N308 | 3.550 | read | app/data/results.json | style/test_rmse/5/filter |
| N309 | 3.799 | read | app/data/results.json | style/test_rmse/5/no_opponent |
| N310 | 4.787 | read | app/data/results.json | style/test_rmse/5/season_mean |
| N311 | 4.475 | read | app/data/results.json | style/test_rmse/5/last5_mean |
| N312 | 4.437 | read | app/data/results.json | style/test_rmse/5/league_mean |
| N313 | possession_share | read | app/data/results.json | style/test_rmse/13/metric |
| N314 | 0.069 | read | app/data/results.json | style/test_rmse/13/filter |
| N315 | 0.069 | read | app/data/results.json | style/test_rmse/13/no_opponent |
| N316 | 0.127 | read | app/data/results.json | style/test_rmse/13/season_mean |
| N317 | 0.119 | read | app/data/results.json | style/test_rmse/13/last5_mean |
| N318 | 0.130 | read | app/data/results.json | style/test_rmse/13/league_mean |
| N319 | log_ppda | read | app/data/results.json | style/test_rmse/9/metric |
| N320 | 0.295 | read | app/data/results.json | style/test_rmse/9/filter |
| N321 | 0.315 | read | app/data/results.json | style/test_rmse/9/no_opponent |
| N322 | 0.383 | read | app/data/results.json | style/test_rmse/9/season_mean |
| N323 | 0.352 | read | app/data/results.json | style/test_rmse/9/last5_mean |
| N324 | 0.372 | read | app/data/results.json | style/test_rmse/9/league_mean |
| N325 | axis1 | read | app/data/results.json | style/opponent_variance_share/0/metric |
| N326 | 0.391 | read | app/data/results.json | style/opponent_variance_share/0/var_own_a_share_of_y |
| N327 | 0.126 | read | app/data/results.json | style/opponent_variance_share/0/var_opponent_share_of_y |
| N328 | 0.244 | read | app/data/results.json | style/opponent_variance_share/0/opponent_share_of_a_plus_b |
| N329 | axis2 | read | app/data/results.json | style/opponent_variance_share/1/metric |
| N330 | 0.134 | read | app/data/results.json | style/opponent_variance_share/1/var_own_a_share_of_y |
| N331 | 0.144 | read | app/data/results.json | style/opponent_variance_share/1/var_opponent_share_of_y |
| N332 | 0.517 | read | app/data/results.json | style/opponent_variance_share/1/opponent_share_of_a_plus_b |
| N333 | axis3 | read | app/data/results.json | style/opponent_variance_share/2/metric |
| N334 | 0.110 | read | app/data/results.json | style/opponent_variance_share/2/var_own_a_share_of_y |
| N335 | 0.198 | read | app/data/results.json | style/opponent_variance_share/2/var_opponent_share_of_y |
| N336 | 0.643 | read | app/data/results.json | style/opponent_variance_share/2/opponent_share_of_a_plus_b |
| N337 | axis4 | read | app/data/results.json | style/opponent_variance_share/3/metric |
| N338 | 0.068 | read | app/data/results.json | style/opponent_variance_share/3/var_own_a_share_of_y |
| N339 | 0.041 | read | app/data/results.json | style/opponent_variance_share/3/var_opponent_share_of_y |
| N340 | 0.374 | read | app/data/results.json | style/opponent_variance_share/3/opponent_share_of_a_plus_b |
| N341 | axis5 | read | app/data/results.json | style/opponent_variance_share/4/metric |
| N342 | 0.124 | read | app/data/results.json | style/opponent_variance_share/4/var_own_a_share_of_y |
| N343 | 0.054 | read | app/data/results.json | style/opponent_variance_share/4/var_opponent_share_of_y |
| N344 | 0.303 | read | app/data/results.json | style/opponent_variance_share/4/opponent_share_of_a_plus_b |
| N345 | log_ppda | read | app/data/results.json | style/opponent_variance_share/11/metric |
| N346 | 0.142 | read | app/data/results.json | style/opponent_variance_share/11/var_own_a_share_of_y |
| N347 | 0.192 | read | app/data/results.json | style/opponent_variance_share/11/var_opponent_share_of_y |
| N348 | 0.575 | read | app/data/results.json | style/opponent_variance_share/11/opponent_share_of_a_plus_b |
| N349 | press_height_m | read | app/data/results.json | style/opponent_variance_share/12/metric |
| N350 | 0.160 | read | app/data/results.json | style/opponent_variance_share/12/var_own_a_share_of_y |
| N351 | 0.181 | read | app/data/results.json | style/opponent_variance_share/12/var_opponent_share_of_y |
| N352 | 0.530 | read | app/data/results.json | style/opponent_variance_share/12/opponent_share_of_a_plus_b |
| N353 | block_height_mix_m | read | app/data/results.json | style/opponent_variance_share/13/metric |
| N354 | 0.171 | read | app/data/results.json | style/opponent_variance_share/13/var_own_a_share_of_y |
| N355 | 0.208 | read | app/data/results.json | style/opponent_variance_share/13/var_opponent_share_of_y |
| N356 | 0.549 | read | app/data/results.json | style/opponent_variance_share/13/opponent_share_of_a_plus_b |
| N357 | smallest k with BIC within 1% of best and mean ARI >= 0.75 | read | data/roles/select.json | rule |
| N358 | {'by': 'project owner', 'date': '2026-11-24', 'k': 8, 'reason': 'no k met bot… | read | data/roles/settings.json | k_deviation |
| N359 | 6 | read | data/roles/k_table.csv | k@k=6 |
| N360 | 24,121 | read | data/roles/k_table.csv | bic@k=6 |
| N361 | 13.8 | read | data/roles/k_table.csv | bic_gap_pct@k=6 |
| N362 | 0.714 | read | data/roles/k_table.csv | ari_mean@k=6 |
| N363 | 55 | read | data/roles/k_table.csv | smallest_role@k=6 |
| N364 | 7 | read | data/roles/k_table.csv | k@k=7 |
| N365 | 23,278 | read | data/roles/k_table.csv | bic@k=7 |
| N366 | 9.8 | read | data/roles/k_table.csv | bic_gap_pct@k=7 |
| N367 | 0.649 | read | data/roles/k_table.csv | ari_mean@k=7 |
| N368 | 55 | read | data/roles/k_table.csv | smallest_role@k=7 |
| N369 | 8 | read | data/roles/k_table.csv | k@k=8 |
| N370 | 22,598 | read | data/roles/k_table.csv | bic@k=8 |
| N371 | 6.6 | read | data/roles/k_table.csv | bic_gap_pct@k=8 |
| N372 | 0.768 | read | data/roles/k_table.csv | ari_mean@k=8 |
| N373 | 55 | read | data/roles/k_table.csv | smallest_role@k=8 |
| N374 | 9 | read | data/roles/k_table.csv | k@k=9 |
| N375 | 22,136 | read | data/roles/k_table.csv | bic@k=9 |
| N376 | 4.4 | read | data/roles/k_table.csv | bic_gap_pct@k=9 |
| N377 | 0.674 | read | data/roles/k_table.csv | ari_mean@k=9 |
| N378 | 46 | read | data/roles/k_table.csv | smallest_role@k=9 |
| N379 | 10 | read | data/roles/k_table.csv | k@k=10 |
| N380 | 21,875 | read | data/roles/k_table.csv | bic@k=10 |
| N381 | 3.2 | read | data/roles/k_table.csv | bic_gap_pct@k=10 |
| N382 | 0.745 | read | data/roles/k_table.csv | ari_mean@k=10 |
| N383 | 38 | read | data/roles/k_table.csv | smallest_role@k=10 |
| N384 | 11 | read | data/roles/k_table.csv | k@k=11 |
| N385 | 21,627 | read | data/roles/k_table.csv | bic@k=11 |
| N386 | 2.0 | read | data/roles/k_table.csv | bic_gap_pct@k=11 |
| N387 | 0.671 | read | data/roles/k_table.csv | ari_mean@k=11 |
| N388 | 31 | read | data/roles/k_table.csv | smallest_role@k=11 |
| N389 | 12 | read | data/roles/k_table.csv | k@k=12 |
| N390 | 21,366 | read | data/roles/k_table.csv | bic@k=12 |
| N391 | 0.8 | read | data/roles/k_table.csv | bic_gap_pct@k=12 |
| N392 | 0.648 | read | data/roles/k_table.csv | ari_mean@k=12 |
| N393 | 28 | read | data/roles/k_table.csv | smallest_role@k=12 |
| N394 | 13 | read | data/roles/k_table.csv | k@k=13 |
| N395 | 21,277 | read | data/roles/k_table.csv | bic@k=13 |
| N396 | 0.4 | read | data/roles/k_table.csv | bic_gap_pct@k=13 |
| N397 | 0.594 | read | data/roles/k_table.csv | ari_mean@k=13 |
| N398 | 30 | read | data/roles/k_table.csv | smallest_role@k=13 |
| N399 | 14 | read | data/roles/k_table.csv | k@k=14 |
| N400 | 21,199 | read | data/roles/k_table.csv | bic@k=14 |
| N401 | 0.0 | read | data/roles/k_table.csv | bic_gap_pct@k=14 |
| N402 | 0.590 | read | data/roles/k_table.csv | ari_mean@k=14 |
| N403 | 23 | read | data/roles/k_table.csv | smallest_role@k=14 |
| N404 | 25 | read | data/positions_v2/groups.json | sizes/2025-26/GK |
| N405 | 70 | read | data/positions_v2/groups.json | sizes/2025-26/CB |
| N406 | 63 | read | data/positions_v2/groups.json | sizes/2025-26/FB |
| N407 | 77 | read | data/positions_v2/groups.json | sizes/2025-26/DM/CM |
| N408 | 29 | read | data/positions_v2/groups.json | sizes/2025-26/AM |
| N409 | 55 | read | data/positions_v2/groups.json | sizes/2025-26/W |
| N410 | 36 | read | data/positions_v2/groups.json | sizes/2025-26/ST |
| N411 | 900 | read | data/positions_v2/settings.json | min_peer_minutes |
| N412 | 567 | agg | data/positions_v2/reliability.csv | count(rows) |
| N413 | 193 | agg | data/positions_v2/reliability.csv | count(rows) where label=reliable |
| N414 | 178 | agg | data/positions_v2/reliability.csv | count(rows) where label=moderate |
| N415 | 196 | agg | data/positions_v2/reliability.csv | count(rows) where label=low |
| N416 | 5 | read | data/turnover_danger/cv_decision.json | decision/shot_a/folds_model_better |
| N417 | 3 | read | data/turnover_danger/cv_decision.json | decision/xg_a/folds_model_better |
| N418 | 0.051 | read | data/turnover_danger/reliability.json | above_xg_a_p90/r |
| N419 | 0.097 | read | data/turnover_danger/reliability.json | above_xg_a_p90/spearman_brown |
| N420 | 0.0000 | read | data/transitions/summary.json | variance/regain5/share_team_season |
| N421 | 0.0018 | read | data/transitions/summary.json | variance/regain5/share_player |
| N422 | 0.01 | read | data/transitions/summary.json | variance/regain5/team_share_of_between |
| N423 | 0.13 | read | data/transitions/summary.json | units/player_reliability/regain5/r |
| N424 | 0.07 | read | data/transitions/summary.json | units/team_reliability/regain5/r |
| N425 | 0.0000 | read | data/transitions/summary.json | variance/progression_m/share_team_season |
| N426 | 0.0027 | read | data/transitions/summary.json | variance/progression_m/share_player |
| N427 | 0.00 | read | data/transitions/summary.json | variance/progression_m/team_share_of_between |
| N428 | 0.17 | read | data/transitions/summary.json | units/player_reliability/progression_m/r |
| N429 | -0.14 | read | data/transitions/summary.json | units/team_reliability/progression_m/r |
| N430 | 0.0000 | read | data/transitions/summary.json | variance/final_third/share_team_season |
| N431 | 0.0070 | read | data/transitions/summary.json | variance/final_third/share_player |
| N432 | 0.00 | read | data/transitions/summary.json | variance/final_third/team_share_of_between |
| N433 | 0.41 | read | data/transitions/summary.json | units/player_reliability/final_third/r |
| N434 | 0.02 | read | data/transitions/summary.json | units/team_reliability/final_third/r |
| N435 | 0.0001 | read | data/transitions/summary.json | variance/box/share_team_season |
| N436 | 0.0016 | read | data/transitions/summary.json | variance/box/share_player |
| N437 | 0.05 | read | data/transitions/summary.json | variance/box/team_share_of_between |
| N438 | 0.07 | read | data/transitions/summary.json | units/player_reliability/box/r |
| N439 | -0.20 | read | data/transitions/summary.json | units/team_reliability/box/r |
| N440 | 0.0007 | read | data/transitions/summary.json | variance/foul10/share_team_season |
| N441 | 0.0006 | read | data/transitions/summary.json | variance/foul10/share_player |
| N442 | 0.54 | read | data/transitions/summary.json | variance/foul10/team_share_of_between |
| N443 | 0.15 | read | data/transitions/summary.json | units/player_reliability/foul10/r |
| N444 | 0.47 | read | data/transitions/summary.json | units/team_reliability/foul10/r |
| N445 | 0.0000 | read | data/transitions/summary.json | variance/scramble_x/share_team_season |
| N446 | 0.0075 | read | data/transitions/summary.json | variance/scramble_x/share_player |
| N447 | 0.00 | read | data/transitions/summary.json | variance/scramble_x/team_share_of_between |
| N448 | 0.06 | read | data/transitions/summary.json | units/player_reliability/scramble_x/r |
| N449 | -0.22 | read | data/transitions/summary.json | units/team_reliability/scramble_x/r |
| N450 | 0.0006 | read | data/transitions/summary.json | variance/shot_a/share_team_season |
| N451 | 0.0007 | read | data/transitions/summary.json | variance/shot_a/share_player |
| N452 | 0.50 | read | data/transitions/summary.json | variance/shot_a/team_share_of_between |
| N453 | 0.13 | read | data/transitions/summary.json | units/player_reliability/shot_a/r |
| N454 | 0.44 | read | data/transitions/summary.json | units/team_reliability/shot_a/r |
| N455 | 0.0013 | read | data/transitions/summary.json | variance/xg_a/share_team_season |
| N456 | 0.0000 | read | data/transitions/summary.json | variance/xg_a/share_player |
| N457 | 1.00 | read | data/transitions/summary.json | variance/xg_a/team_share_of_between |
| N458 | 0.07 | read | data/transitions/summary.json | units/player_reliability/xg_a/r |
| N459 | 0.44 | read | data/transitions/summary.json | units/team_reliability/xg_a/r |
| N460 | 0.7% | derived | derived | max(t0+p0, t1+p1, t2+p2, t3+p3, t4+p4, t5+p5, t6+p6, t7+p7) [t0=N420; p0=N421; t1=N425; p1=N426; t2=N430; p2=N431; t3=N435; p3=N436; t4=N… |
| N461 | Event data record on-ball actions only: the defending team's shape, distances… | read | data/transitions/summary.json | off_ball_note |
| N462 | 0.896 | read | data/promising/threshold.json | reliability/0.03/r |
| N463 | 0.879 | read | data/promising/threshold.json | reliability/0.03/r_90/0 |
| N464 | 0.913 | read | data/promising/threshold.json | reliability/0.03/r_90/1 |
| N465 | 0.781 | read | data/promising/threshold.json | reliability/0.05/r |
| N466 | 0.749 | read | data/promising/threshold.json | reliability/0.05/r_90/0 |
| N467 | 0.815 | read | data/promising/threshold.json | reliability/0.05/r_90/1 |
| N468 | 0.572 | read | data/promising/threshold.json | reliability/0.08/r |
| N469 | 0.527 | read | data/promising/threshold.json | reliability/0.08/r_90/0 |
| N470 | 0.616 | read | data/promising/threshold.json | reliability/0.08/r_90/1 |
| N471 | 0.328 | read | data/promising/threshold.json | reliability/0.12/r |
| N472 | 0.233 | read | data/promising/threshold.json | reliability/0.12/r_90/0 |
| N473 | 0.424 | read | data/promising/threshold.json | reliability/0.12/r_90/1 |
| N474 | 0.135 | read | data/promising/threshold.json | reliability/0.2/r |
| N475 | 0.040 | read | data/promising/threshold.json | reliability/0.2/r_90/0 |
| N476 | 0.242 | read | data/promising/threshold.json | reliability/0.2/r_90/1 |
| N477 | 0.03 | read | data/promising/threshold.json | chosen |
| N478 | 0.298 | read | data/promising/summary.json | reliability/above_p90/r |
| N479 | y1_rating_p90 | read | app/data/results.json | v1/keep_table/0/y |
| N480 | M0 | read | app/data/results.json | v1/keep_table/0/kept |
| N481 | False | read | app/data/results.json | v1/keep_table/0/M1_beats_M0_all_folds |
| N482 | 0.1964 | read | app/data/results.json | v1/keep_table/0/M0_fold0 |
| N483 | 0.1854 | read | app/data/results.json | v1/keep_table/0/M0_fold1 |
| N484 | 0.1907 | read | app/data/results.json | v1/keep_table/0/M0_fold2 |
| N485 | 0.1967 | read | app/data/results.json | v1/keep_table/0/M0_fold3 |
| N486 | 0.1913 | read | app/data/results.json | v1/keep_table/0/M0_fold4 |
| N487 | 0.1921 | derived | derived | (a+b+c+d+e)/5 [a=N482; b=N483; c=N484; d=N485; e=N486] |
| N488 | 0.1970 | read | app/data/results.json | v1/keep_table/0/M1_fold0 |
| N489 | 0.1854 | read | app/data/results.json | v1/keep_table/0/M1_fold1 |
| N490 | 0.1906 | read | app/data/results.json | v1/keep_table/0/M1_fold2 |
| N491 | 0.1966 | read | app/data/results.json | v1/keep_table/0/M1_fold3 |
| N492 | 0.1920 | read | app/data/results.json | v1/keep_table/0/M1_fold4 |
| N493 | 0.1923 | derived | derived | (a+b+c+d+e)/5 [a=N488; b=N489; c=N490; d=N491; e=N492] |
| N494 | y2_pass_p90 | read | app/data/results.json | v1/keep_table/1/y |
| N495 | M0 | read | app/data/results.json | v1/keep_table/1/kept |
| N496 | False | read | app/data/results.json | v1/keep_table/1/M1_beats_M0_all_folds |
| N497 | 0.1162 | read | app/data/results.json | v1/keep_table/1/M0_fold0 |
| N498 | 0.1046 | read | app/data/results.json | v1/keep_table/1/M0_fold1 |
| N499 | 0.1104 | read | app/data/results.json | v1/keep_table/1/M0_fold2 |
| N500 | 0.1147 | read | app/data/results.json | v1/keep_table/1/M0_fold3 |
| N501 | 0.1080 | read | app/data/results.json | v1/keep_table/1/M0_fold4 |
| N502 | 0.1108 | derived | derived | (a+b+c+d+e)/5 [a=N497; b=N498; c=N499; d=N500; e=N501] |
| N503 | 0.1164 | read | app/data/results.json | v1/keep_table/1/M1_fold0 |
| N504 | 0.1044 | read | app/data/results.json | v1/keep_table/1/M1_fold1 |
| N505 | 0.1103 | read | app/data/results.json | v1/keep_table/1/M1_fold2 |
| N506 | 0.1147 | read | app/data/results.json | v1/keep_table/1/M1_fold3 |
| N507 | 0.1083 | read | app/data/results.json | v1/keep_table/1/M1_fold4 |
| N508 | 0.1108 | derived | derived | (a+b+c+d+e)/5 [a=N503; b=N504; c=N505; d=N506; e=N507] |
| N509 | y3_carry_p90 | read | app/data/results.json | v1/keep_table/2/y |
| N510 | M0 | read | app/data/results.json | v1/keep_table/2/kept |
| N511 | False | read | app/data/results.json | v1/keep_table/2/M1_beats_M0_all_folds |
| N512 | 0.0684 | read | app/data/results.json | v1/keep_table/2/M0_fold0 |
| N513 | 0.0684 | read | app/data/results.json | v1/keep_table/2/M0_fold1 |
| N514 | 0.0656 | read | app/data/results.json | v1/keep_table/2/M0_fold2 |
| N515 | 0.0736 | read | app/data/results.json | v1/keep_table/2/M0_fold3 |
| N516 | 0.0633 | read | app/data/results.json | v1/keep_table/2/M0_fold4 |
| N517 | 0.0679 | derived | derived | (a+b+c+d+e)/5 [a=N512; b=N513; c=N514; d=N515; e=N516] |
| N518 | 0.0686 | read | app/data/results.json | v1/keep_table/2/M1_fold0 |
| N519 | 0.0686 | read | app/data/results.json | v1/keep_table/2/M1_fold1 |
| N520 | 0.0657 | read | app/data/results.json | v1/keep_table/2/M1_fold2 |
| N521 | 0.0736 | read | app/data/results.json | v1/keep_table/2/M1_fold3 |
| N522 | 0.0636 | read | app/data/results.json | v1/keep_table/2/M1_fold4 |
| N523 | 0.0680 | derived | derived | (a+b+c+d+e)/5 [a=N518; b=N519; c=N520; d=N521; e=N522] |
| N524 | y4_pcoe_p100 | read | app/data/results.json | v1/keep_table/3/y |
| N525 | M0 | read | app/data/results.json | v1/keep_table/3/kept |
| N526 | False | read | app/data/results.json | v1/keep_table/3/M1_beats_M0_all_folds |
| N527 | 6.8668 | read | app/data/results.json | v1/keep_table/3/M0_fold0 |
| N528 | 6.8082 | read | app/data/results.json | v1/keep_table/3/M0_fold1 |
| N529 | 6.7195 | read | app/data/results.json | v1/keep_table/3/M0_fold2 |
| N530 | 6.7133 | read | app/data/results.json | v1/keep_table/3/M0_fold3 |
| N531 | 6.8619 | read | app/data/results.json | v1/keep_table/3/M0_fold4 |
| N532 | 6.7939 | derived | derived | (a+b+c+d+e)/5 [a=N527; b=N528; c=N529; d=N530; e=N531] |
| N533 | 6.8600 | read | app/data/results.json | v1/keep_table/3/M1_fold0 |
| N534 | 6.8314 | read | app/data/results.json | v1/keep_table/3/M1_fold1 |
| N535 | 6.6967 | read | app/data/results.json | v1/keep_table/3/M1_fold2 |
| N536 | 6.7104 | read | app/data/results.json | v1/keep_table/3/M1_fold3 |
| N537 | 6.8478 | read | app/data/results.json | v1/keep_table/3/M1_fold4 |
| N538 | 6.7893 | derived | derived | (a+b+c+d+e)/5 [a=N533; b=N534; c=N535; d=N536; e=N537] |
| N539 | y5_npxg_xa_p90 | read | app/data/results.json | v1/keep_table/4/y |
| N540 | M0 | read | app/data/results.json | v1/keep_table/4/kept |
| N541 | False | read | app/data/results.json | v1/keep_table/4/M1_beats_M0_all_folds |
| N542 | 0.2316 | read | app/data/results.json | v1/keep_table/4/M0_fold0 |
| N543 | 0.2174 | read | app/data/results.json | v1/keep_table/4/M0_fold1 |
| N544 | 0.2295 | read | app/data/results.json | v1/keep_table/4/M0_fold2 |
| N545 | 0.2412 | read | app/data/results.json | v1/keep_table/4/M0_fold3 |
| N546 | 0.2261 | read | app/data/results.json | v1/keep_table/4/M0_fold4 |
| N547 | 0.2292 | derived | derived | (a+b+c+d+e)/5 [a=N542; b=N543; c=N544; d=N545; e=N546] |
| N548 | 0.2321 | read | app/data/results.json | v1/keep_table/4/M1_fold0 |
| N549 | 0.2175 | read | app/data/results.json | v1/keep_table/4/M1_fold1 |
| N550 | 0.2288 | read | app/data/results.json | v1/keep_table/4/M1_fold2 |
| N551 | 0.2409 | read | app/data/results.json | v1/keep_table/4/M1_fold3 |
| N552 | 0.2268 | read | app/data/results.json | v1/keep_table/4/M1_fold4 |
| N553 | 0.2292 | derived | derived | (a+b+c+d+e)/5 [a=N548; b=N549; c=N550; d=N551; e=N552] |
| N554 | y6_def_adj_p90 | read | app/data/results.json | v1/keep_table/5/y |
| N555 | M0 | read | app/data/results.json | v1/keep_table/5/kept |
| N556 | False | read | app/data/results.json | v1/keep_table/5/M1_beats_M0_all_folds |
| N557 | 3.6898 | read | app/data/results.json | v1/keep_table/5/M0_fold0 |
| N558 | 3.6328 | read | app/data/results.json | v1/keep_table/5/M0_fold1 |
| N559 | 3.6488 | read | app/data/results.json | v1/keep_table/5/M0_fold2 |
| N560 | 3.7175 | read | app/data/results.json | v1/keep_table/5/M0_fold3 |
| N561 | 3.6646 | read | app/data/results.json | v1/keep_table/5/M0_fold4 |
| N562 | 3.6707 | derived | derived | (a+b+c+d+e)/5 [a=N557; b=N558; c=N559; d=N560; e=N561] |
| N563 | 3.7008 | read | app/data/results.json | v1/keep_table/5/M1_fold0 |
| N564 | 3.6375 | read | app/data/results.json | v1/keep_table/5/M1_fold1 |
| N565 | 3.6542 | read | app/data/results.json | v1/keep_table/5/M1_fold2 |
| N566 | 3.7229 | read | app/data/results.json | v1/keep_table/5/M1_fold3 |
| N567 | 3.6652 | read | app/data/results.json | v1/keep_table/5/M1_fold4 |
| N568 | 3.6761 | derived | derived | (a+b+c+d+e)/5 [a=N563; b=N564; c=N565; d=N566; e=N567] |
| N569 | 45 | agg | data/system_fit/identification_check.csv | count(rows) |
| N570 | 21 | agg | data/system_fit/identification_check.csv | count(rows) where same_sign=True |
| N571 | 3 | agg | data/system_fit/identification_check.csv | count(rows) where q:lo95_main > 0 or hi95_main < 0 |
| N572 | 1 | agg | data/system_fit/identification_check.csv | count(rows) where q:lo95_oppinduced > 0 or hi95_oppinduced < 0 |
| N573 | 0.0615 | read | app/data/results.json | movers/results/primary/rmse/M0 (kept) |
| N574 | 0.0477 | read | app/data/results.json | movers/results/primary/rmse_ci95/M0 (kept)/0 |
| N575 | 0.0762 | read | app/data/results.json | movers/results/primary/rmse_ci95/M0 (kept)/1 |
| N576 | 0.0744 | read | app/data/results.json | movers/results/primary/rmse/B1 |
| N577 | 0.0577 | read | app/data/results.json | movers/results/primary/rmse_ci95/B1/0 |
| N578 | 0.0911 | read | app/data/results.json | movers/results/primary/rmse_ci95/B1/1 |
| N579 | 0.0836 | read | app/data/results.json | movers/results/primary/rmse/B2 |
| N580 | 0.0641 | read | app/data/results.json | movers/results/primary/rmse_ci95/B2/0 |
| N581 | 0.1046 | read | app/data/results.json | movers/results/primary/rmse_ci95/B2/1 |
| N582 | 0.0687 | read | app/data/results.json | movers/results/primary/rmse/B3 |
| N583 | 0.0540 | read | app/data/results.json | movers/results/primary/rmse_ci95/B3/0 |
| N584 | 0.0857 | read | app/data/results.json | movers/results/primary/rmse_ci95/B3/1 |
| N585 | -0.0072 | read | app/data/results.json | movers/results/primary/diff_vs_best |
| N586 | -0.0148 | read | app/data/results.json | movers/results/primary/diff_ci95/0 |
| N587 | 0.0007 | read | app/data/results.json | movers/results/primary/diff_ci95/1 |
| N588 | 52 | read | app/data/results.json | movers/results/primary/n |
| N589 | FAILURE | read | app/data/results.json | movers/results/primary/verdict |
| N590 | +0.0031 | read | app/data/results.json | movers/results/exploratory_M1/y1_rating_p90/M1_minus_M0/diff |
| N591 | -0.0002 | read | app/data/results.json | movers/results/exploratory_M1/y1_rating_p90/M1_minus_M0/ci95/0 |
| N592 | +0.0064 | read | app/data/results.json | movers/results/exploratory_M1/y1_rating_p90/M1_minus_M0/ci95/1 |
| N593 | 0.0799 | agg | data/system_fit/movers/per_mover.csv | std(actual) where y=y1_rating_p90 |
| N594 | 0.0475 | agg | data/system_fit/movers/per_mover.csv | std(M0 (kept)) where y=y1_rating_p90 |
| N595 | 59% | derived | derived | b/a [a=N593; b=N594] |
| N596 | Yoane Wissa | read | data/system_fit/movers/per_mover.csv | player_name@#29 |
| N597 | Brentford | read | data/system_fit/movers/per_mover.csv | old_team@#29 |
| N598 | Newcastle | read | data/system_fit/movers/per_mover.csv | new_team@#29 |
| N599 | 0.225 | read | data/system_fit/movers/per_mover.csv | pre_move@#29 |
| N600 | 0.181 | read | data/system_fit/movers/per_mover.csv | M0 (kept)@#29 |
| N601 | 0.377 | read | data/system_fit/movers/per_mover.csv | actual@#29 |
| N602 | Jan Paul van Hecke | read | data/system_fit/movers/per_mover.csv | player_name@#40 |
| N603 | Brighton | read | data/system_fit/movers/per_mover.csv | old_team@#40 |
| N604 | Tottenham | read | data/system_fit/movers/per_mover.csv | new_team@#40 |
| N605 | 0.228 | read | data/system_fit/movers/per_mover.csv | pre_move@#40 |
| N606 | 0.218 | read | data/system_fit/movers/per_mover.csv | M0 (kept)@#40 |
| N607 | 0.403 | read | data/system_fit/movers/per_mover.csv | actual@#40 |
| N608 | Noni Madueke | read | data/system_fit/movers/per_mover.csv | player_name@#23 |
| N609 | Chelsea | read | data/system_fit/movers/per_mover.csv | old_team@#23 |
| N610 | Arsenal | read | data/system_fit/movers/per_mover.csv | new_team@#23 |
| N611 | 0.274 | read | data/system_fit/movers/per_mover.csv | pre_move@#23 |
| N612 | 0.246 | read | data/system_fit/movers/per_mover.csv | M0 (kept)@#23 |
| N613 | 0.077 | read | data/system_fit/movers/per_mover.csv | actual@#23 |
| N614 | Youri Tielemans | read | data/system_fit/movers/per_mover.csv | player_name@#51 |
| N615 | Aston Villa | read | data/system_fit/movers/per_mover.csv | old_team@#51 |
| N616 | Man Utd | read | data/system_fit/movers/per_mover.csv | new_team@#51 |
| N617 | 0.222 | read | data/system_fit/movers/per_mover.csv | pre_move@#51 |
| N618 | 0.196 | read | data/system_fit/movers/per_mover.csv | M0 (kept)@#51 |
| N619 | 0.360 | read | data/system_fit/movers/per_mover.csv | actual@#51 |
| N620 | Alexander Isak | read | data/system_fit/movers/per_mover.csv | player_name@#2 |
| N621 | Newcastle | read | data/system_fit/movers/per_mover.csv | old_team@#2 |
| N622 | Liverpool | read | data/system_fit/movers/per_mover.csv | new_team@#2 |
| N623 | 0.246 | read | data/system_fit/movers/per_mover.csv | pre_move@#2 |
| N624 | 0.203 | read | data/system_fit/movers/per_mover.csv | M0 (kept)@#2 |
| N625 | 0.049 | read | data/system_fit/movers/per_mover.csv | actual@#2 |
| N626 | Brennan Johnson | read | data/system_fit/movers/per_mover.csv | player_name@#5 |
| N627 | Tottenham | read | data/system_fit/movers/per_mover.csv | old_team@#5 |
| N628 | Crystal Palace | read | data/system_fit/movers/per_mover.csv | new_team@#5 |
| N629 | 0.167 | read | data/system_fit/movers/per_mover.csv | pre_move@#5 |
| N630 | 0.182 | read | data/system_fit/movers/per_mover.csv | M0 (kept)@#5 |
| N631 | 0.041 | read | data/system_fit/movers/per_mover.csv | actual@#5 |
| N632 | 0.00396 | derived | derived | (hi-lo)/(2*1.959964) [hi=N587; lo=N586] (bootstrap standard error implied by the 95% interval) |
| N633 | 123 | derived | derived | n*((1.959964+0.841621)*se/abs(d))**2 [n=N588; se=N632; d=N585] (movers needed for 80% power at alpha 0.05, two-sided) |
| N634 | 7.96 | read | app/data/results.json | v2/first_stage_F/own1/axis1_instruments |
| N635 | 1.24 | read | app/data/results.json | v2/first_stage_F/own1/axis2_instruments |
| N636 | 0.59 | read | app/data/results.json | v2/first_stage_F/own2/axis1_instruments |
| N637 | 1.35 | read | app/data/results.json | v2/first_stage_F/own2/axis2_instruments |
| N638 | first stage of the pooled axis-k term (the axis-k main endogenous term, which… | read | config/system_fit_v2_preregistration.json | registration/A_iv_design_primary/instrument_strength_rule |
| N639 | NOT TESTABLE (both axes WEAK) | read | app/data/results.json | v2/primary_test/verdict |
| N640 | 15 | read | app/data/results.json | v2/event_study_counts/n_events |
| N641 | 159 | read | app/data/results.json | v2/event_study_counts/n_players |
| N642 | 0.0038 | read | app/data/results.json | v2/event_study_vs_placebo/y1_rating_p90\|ds1/estimate |
| N643 | -0.0095 | read | app/data/results.json | v2/event_study_vs_placebo/y1_rating_p90\|ds1/placebo_p2_5 |
| N644 | 0.0698 | read | app/data/results.json | v2/event_study_vs_placebo/y1_rating_p90\|ds1/placebo_p97_5 |
| N645 | 0.0146 | read | app/data/results.json | v2/event_study_vs_placebo/y1_rating_p90\|ds2/estimate |
| N646 | -0.0332 | read | app/data/results.json | v2/event_study_vs_placebo/y1_rating_p90\|ds2/placebo_p2_5 |
| N647 | 0.0465 | read | app/data/results.json | v2/event_study_vs_placebo/y1_rating_p90\|ds2/placebo_p97_5 |
| N648 | 0.0033 | read | app/data/results.json | v2/event_study_vs_placebo/y2_pass_p90\|ds1/estimate |
| N649 | -0.0216 | read | app/data/results.json | v2/event_study_vs_placebo/y2_pass_p90\|ds1/placebo_p2_5 |
| N650 | 0.0251 | read | app/data/results.json | v2/event_study_vs_placebo/y2_pass_p90\|ds1/placebo_p97_5 |
| N651 | -0.0005 | read | app/data/results.json | v2/event_study_vs_placebo/y2_pass_p90\|ds2/estimate |
| N652 | -0.0227 | read | app/data/results.json | v2/event_study_vs_placebo/y2_pass_p90\|ds2/placebo_p2_5 |
| N653 | 0.0351 | read | app/data/results.json | v2/event_study_vs_placebo/y2_pass_p90\|ds2/placebo_p97_5 |
| N654 | 0.0047 | read | app/data/results.json | v2/event_study_vs_placebo/y3_carry_p90\|ds1/estimate |
| N655 | -0.0018 | read | app/data/results.json | v2/event_study_vs_placebo/y3_carry_p90\|ds1/placebo_p2_5 |
| N656 | 0.0343 | read | app/data/results.json | v2/event_study_vs_placebo/y3_carry_p90\|ds1/placebo_p97_5 |
| N657 | 0.0037 | read | app/data/results.json | v2/event_study_vs_placebo/y3_carry_p90\|ds2/estimate |
| N658 | -0.0145 | read | app/data/results.json | v2/event_study_vs_placebo/y3_carry_p90\|ds2/placebo_p2_5 |
| N659 | 0.0204 | read | app/data/results.json | v2/event_study_vs_placebo/y3_carry_p90\|ds2/placebo_p97_5 |
| N660 | 0.6971 | read | app/data/results.json | v2/event_study_vs_placebo/y4_pcoe_p100\|ds1/estimate |
| N661 | -0.6768 | read | app/data/results.json | v2/event_study_vs_placebo/y4_pcoe_p100\|ds1/placebo_p2_5 |
| N662 | 2.5429 | read | app/data/results.json | v2/event_study_vs_placebo/y4_pcoe_p100\|ds1/placebo_p97_5 |
| N663 | 0.7680 | read | app/data/results.json | v2/event_study_vs_placebo/y4_pcoe_p100\|ds2/estimate |
| N664 | -1.0045 | read | app/data/results.json | v2/event_study_vs_placebo/y4_pcoe_p100\|ds2/placebo_p2_5 |
| N665 | 2.1645 | read | app/data/results.json | v2/event_study_vs_placebo/y4_pcoe_p100\|ds2/placebo_p97_5 |
| N666 | 0.0187 | read | app/data/results.json | v2/event_study_vs_placebo/y5_npxg_xa_p90\|ds1/estimate |
| N667 | -0.0297 | read | app/data/results.json | v2/event_study_vs_placebo/y5_npxg_xa_p90\|ds1/placebo_p2_5 |
| N668 | 0.1089 | read | app/data/results.json | v2/event_study_vs_placebo/y5_npxg_xa_p90\|ds1/placebo_p97_5 |
| N669 | 0.0038 | read | app/data/results.json | v2/event_study_vs_placebo/y5_npxg_xa_p90\|ds2/estimate |
| N670 | -0.0619 | read | app/data/results.json | v2/event_study_vs_placebo/y5_npxg_xa_p90\|ds2/placebo_p2_5 |
| N671 | 0.0680 | read | app/data/results.json | v2/event_study_vs_placebo/y5_npxg_xa_p90\|ds2/placebo_p97_5 |
| N672 | -0.3914 | read | app/data/results.json | v2/event_study_vs_placebo/y6_def_adj_p90\|ds1/estimate |
| N673 | -0.6504 | read | app/data/results.json | v2/event_study_vs_placebo/y6_def_adj_p90\|ds1/placebo_p2_5 |
| N674 | 1.2449 | read | app/data/results.json | v2/event_study_vs_placebo/y6_def_adj_p90\|ds1/placebo_p97_5 |
| N675 | 1.5138 | read | app/data/results.json | v2/event_study_vs_placebo/y6_def_adj_p90\|ds2/estimate |
| N676 | -0.8012 | read | app/data/results.json | v2/event_study_vs_placebo/y6_def_adj_p90\|ds2/placebo_p2_5 |
| N677 | 1.3009 | read | app/data/results.json | v2/event_study_vs_placebo/y6_def_adj_p90\|ds2/placebo_p97_5 |
| N678 | 1 | derived | derived | (e0 < l0 or e0 > h0) + (e1 < l1 or e1 > h1) + (e2 < l2 or e2 > h2) + (e3 < l3 or e3 > h3) + (e4 < l4 or e4 > h4) + (e5 < l5 or e5 > h5) +… |
| N679 | 12 | derived | derived | len([e0, e1, e2, e3, e4, e5, e6, e7, e8, e9, e10, e11]) [e0=N642; l0=N643; h0=N644; e1=N645; l1=N646; h1=N647; e2=N648; l2=N649; h2=N650;… |
| N680 | FAILURE | read | app/data/models.json | models/8/verdict |
| N681 | 0.881 | read | app/data/results.json | v3/h_a/full/mean_distance/P1 |
| N682 | 0.809 | read | app/data/results.json | v3/h_a/full/mean_distance/P3 |
| N683 | -0.0639 | read | app/data/results.json | v3/h_b/primary/slope |
| N684 | -0.1242 | read | app/data/results.json | v3/h_b/primary/slope_ci95/0 |
| N685 | -0.0070 | read | app/data/results.json | v3/h_b/primary/slope_ci95/1 |
| N686 | 0.791 | read | app/data/results.json | v3_robust/h_a/control/full/mean_d_P3_league |
| N687 | 0.809 | read | app/data/results.json | v3_robust/h_a/control/full/mean_d_P3 |
| N688 | 0.75 | read | app/data/results.json | v3_robust/h_b/correlations/mismatch~unusualness |
| N689 | -0.0928 | read | app/data/results.json | v3_robust/h_b/fits/d: combined/coef/unusualness/slope |
| N690 | -0.1983 | read | app/data/results.json | v3_robust/h_b/fits/d: combined/coef/unusualness/ci95/0 |
| N691 | -0.0015 | read | app/data/results.json | v3_robust/h_b/fits/d: combined/coef/unusualness/ci95/1 |
| N692 | -0.0334 | read | app/data/results.json | v3_robust/h_b/fits/d: combined/coef/relative_mismatch/slope |
| N693 | -0.2455 | read | app/data/results.json | v3_robust/h_b/fits/d: combined/coef/relative_mismatch/ci95/0 |
| N694 | 0.0576 | read | app/data/results.json | v3_robust/h_b/fits/d: combined/coef/relative_mismatch/ci95/1 |
| N695 | False | read | data/model/pv_v1_2/sensitivity/a_cv_keep.json | conclusion_changes |
| N696 | -0.0081 | read | data/model/pv_v1_2/sensitivity/b_movers.json | diff_vs_best |
| N697 | -0.0151 | read | data/model/pv_v1_2/sensitivity/b_movers.json | diff_ci95/0 |
| N698 | -0.0008 | read | data/model/pv_v1_2/sensitivity/b_movers.json | diff_ci95/1 |
| N699 | True | read | data/model/pv_v1_2/sensitivity/b_movers.json | success |
| N700 | System fit v1 (pre-registered) | read | app/data/models.json | models/5/name |
| N701 | FAILURE | read | app/data/models.json | models/5/verdict |
| N702 | Mover test (pre-registered) | read | app/data/models.json | models/6/name |
| N703 | FAILURE | read | app/data/models.json | models/6/verdict |
| N704 | System fit v2: IV design (pre-registered) | read | app/data/models.json | models/7/name |
| N705 | NOT TESTABLE | read | app/data/models.json | models/7/verdict |
| N706 | System fit v2: manager-change event study (pre-registered, secondary) | read | app/data/models.json | models/8/name |
| N707 | FAILURE | read | app/data/models.json | models/8/verdict |
| N708 | System fit v3 H-A: profile follows the new system | read | app/data/models.json | models/9/name |
| N709 | SUCCESS | read | app/data/models.json | models/9/verdict |
| N710 | System fit v3 H-B: mismatch costs value | read | app/data/models.json | models/10/name |
| N711 | SUCCESS | read | app/data/models.json | models/10/verdict |
| N712 | System fit v3 robustness | read | app/data/models.json | models/11/name |
| N713 | EXPLORATORY | read | app/data/models.json | models/11/verdict |
| N714 | 40 | read | data/par/step1.json | primary_ols/n |
| N715 | 0.6965 | read | data/par/step1.json | primary_ols/slope |
| N716 | 0.6383 | read | data/par/step1.json | primary_ols/ci95/0 |
| N717 | 0.7547 | read | data/par/step1.json | primary_ols/ci95/1 |
| N718 | 0.939 | read | data/par/step1.json | primary_ols/r2_centered |
| N719 | 0.627 | read | data/par/step1.json | sensitivity_poisson/mean |
| N720 | 0.458 | read | data/par/step1.json | sensitivity_poisson/min |
| N721 | 0.725 | read | data/par/step1.json | sensitivity_poisson/max |
| N722 | 0.964 | read | data/par/step1.json | rule_of_thumb/pooled/points_per_goal |
| N723 | 0.0361 | read | data/par/step2.json | no_intercept/slope |
| N724 | -0.0503 | read | data/par/step2.json | no_intercept/ci95/0 |
| N725 | 0.1225 | read | data/par/step2.json | no_intercept/ci95/1 |
| N726 | 0.018 | read | data/par/step2.json | no_intercept/r2_centered |
| N727 | 5f9b4cfb22c3 | sha | config/par_diamonds_amendment1.json | sha256(file) |
| N728 | 1.7293 | read | data/par/step2.json | with_intercept/slope |
| N729 | 1.5015 | read | data/par/step2.json | with_intercept/ci95/0 |
| N730 | 1.9571 | read | data/par/step2.json | with_intercept/ci95/1 |
| N731 | 0.861 | read | data/par/step2.json | with_intercept/r2_centered |
| N732 | 0.928 | read | data/par/step2.json | corr_pv_sum_vs_npxgd |
| N733 | 270 | regex | data/par_v2/par_v2.json | rule/a_replacement ~ /rows with (\d+)-(\d+) minutes/ group 1 |
| N734 | 899 | regex | data/par_v2/par_v2.json | rule/a_replacement ~ /rows with (\d+)-(\d+) minutes/ group 2 |
| N735 | 1,800 | regex | data/par_v2/par_v2.json | rule/a_replacement ~ /\+ (\d+) x G/ group 1 |
| N736 | 19 | read | data/par_v2/levels_v2.csv | fringe_n@group=GK |
| N737 | 0.1242 | read | data/par_v2/levels_v2.csv | replacement_raw_p90@group=GK |
| N738 | 0.1594 | read | data/par_v2/levels_v2.csv | group_mean_p90@group=GK |
| N739 | 0.1298 | read | data/par_v2/levels_v2.csv | replacement_v2_p90@group=GK |
| N740 | 31 | read | data/par_v2/levels_v2.csv | fringe_n@group=CB |
| N741 | 0.0925 | read | data/par_v2/levels_v2.csv | replacement_raw_p90@group=CB |
| N742 | 0.1242 | read | data/par_v2/levels_v2.csv | group_mean_p90@group=CB |
| N743 | 0.0954 | read | data/par_v2/levels_v2.csv | replacement_v2_p90@group=CB |
| N744 | 35 | read | data/par_v2/levels_v2.csv | fringe_n@group=FB |
| N745 | 0.1035 | read | data/par_v2/levels_v2.csv | replacement_raw_p90@group=FB |
| N746 | 0.1182 | read | data/par_v2/levels_v2.csv | group_mean_p90@group=FB |
| N747 | 0.1048 | read | data/par_v2/levels_v2.csv | replacement_v2_p90@group=FB |
| N748 | 27 | read | data/par_v2/levels_v2.csv | fringe_n@group=DM/CM |
| N749 | 0.1363 | read | data/par_v2/levels_v2.csv | replacement_raw_p90@group=DM/CM |
| N750 | 0.1601 | read | data/par_v2/levels_v2.csv | group_mean_p90@group=DM/CM |
| N751 | 0.1387 | read | data/par_v2/levels_v2.csv | replacement_v2_p90@group=DM/CM |
| N752 | 10 | read | data/par_v2/levels_v2.csv | fringe_n@group=AM |
| N753 | 0.1228 | read | data/par_v2/levels_v2.csv | replacement_raw_p90@group=AM |
| N754 | 0.1792 | read | data/par_v2/levels_v2.csv | group_mean_p90@group=AM |
| N755 | 0.1354 | read | data/par_v2/levels_v2.csv | replacement_v2_p90@group=AM |
| N756 | 45 | read | data/par_v2/levels_v2.csv | fringe_n@group=W |
| N757 | 0.1456 | read | data/par_v2/levels_v2.csv | replacement_raw_p90@group=W |
| N758 | 0.1778 | read | data/par_v2/levels_v2.csv | group_mean_p90@group=W |
| N759 | 0.1478 | read | data/par_v2/levels_v2.csv | replacement_v2_p90@group=W |
| N760 | 31 | read | data/par_v2/levels_v2.csv | fringe_n@group=ST |
| N761 | 0.1049 | read | data/par_v2/levels_v2.csv | replacement_raw_p90@group=ST |
| N762 | 0.0851 | read | data/par_v2/levels_v2.csv | group_mean_p90@group=ST |
| N763 | 0.1031 | read | data/par_v2/levels_v2.csv | replacement_v2_p90@group=ST |
| N764 | 20.5 | read | data/par_v2/par_v2.json | b_team_baseline/v1/mae |
| N765 | 40.0 | read | data/par_v2/par_v2.json | b_team_baseline/c |
| N766 | 36.8 | read | data/par_v2/par_v2.json | b_team_baseline/c_ci95/0 |
| N767 | 43.2 | read | data/par_v2/par_v2.json | b_team_baseline/c_ci95/1 |
| N768 | 8.1 | read | data/par_v2/par_v2.json | b_team_baseline/v2/mae |
| N769 | 0.829 | read | data/par_v2/par_v2.json | b_team_baseline/v2/r |
| N770 | 0.526 | read | data/par/step4.json | amended/validation_ii_stability/pearson_r |
| N771 | 219 | read | data/par/step4.json | amended/validation_ii_stability/n |
| N772 | Regular players (>= 900 minutes, development): mean PAR GK +1.16, CB +0.92, o… | read | data/par/step4.json | amended/position_note |
| N773 | 60 | read | data/par/step5.json | n_team_seasons |
| N774 | 3,397 | read | data/par/step4.json | departures_named/Bruno Fernandes 2025-26 Man Utd/amended/minutes |
| N775 | 10.5 | read | data/par/step4.json | departures_named/Bruno Fernandes 2025-26 Man Utd/amended/vs_replacement/points |
| N776 | 7.4 | read | data/par/step4.json | departures_named/Bruno Fernandes 2025-26 Man Utd/amended/vs_replacement/lo90 |
| N777 | 13.6 | read | data/par/step4.json | departures_named/Bruno Fernandes 2025-26 Man Utd/amended/vs_replacement/hi90 |
| N778 | 6 | read | data/par_v2/par_v2.json | d_diamonds/retro_check_v1/diamonds/top20 |
| N779 | 21 | read | data/par_v2/par_v2.json | d_diamonds/retro_check_v1/diamonds/n_900_next |
| N780 | 0 | read | data/par_v2/par_v2.json | d_diamonds/retro_check_v1/non_diamonds/top20 |
| N781 | 10 | read | data/par_v2/par_v2.json | d_diamonds/retro_check_v1/non_diamonds/n_900_next |
| N782 | +0.286 | read | data/par_v2/par_v2.json | d_diamonds/retro_check_v1/difference/value |
| N783 | -0.029 | read | data/par_v2/par_v2.json | d_diamonds/retro_check_v1/difference/ci95_newcombe/0 |
| N784 | +0.500 | read | data/par_v2/par_v2.json | d_diamonds/retro_check_v1/difference/ci95_newcombe/1 |
| N785 | 5 | read | data/par_v2/par_v2.json | d_diamonds/retro_check_v2/diamonds/top20 |
| N786 | 20 | read | data/par_v2/par_v2.json | d_diamonds/retro_check_v2/diamonds/n_900_next |
| N787 | 0 | read | data/par_v2/par_v2.json | d_diamonds/retro_check_v2/non_diamonds/top20 |
| N788 | 4 | read | data/par_v2/par_v2.json | d_diamonds/retro_check_v2/non_diamonds/n_900_next |
| N789 | +0.250 | read | data/par_v2/par_v2.json | d_diamonds/retro_check_v2/difference/value |
| N790 | -0.259 | read | data/par_v2/par_v2.json | d_diamonds/retro_check_v2/difference/ci95_newcombe/0 |
| N791 | +0.469 | read | data/par_v2/par_v2.json | d_diamonds/retro_check_v2/difference/ci95_newcombe/1 |
| N792 | 20 | regex | data/par/step6.json | rule/retro_check/outcome ~ /top (\d+)%/ group 1 |
| N793 | 900 | regex | data/par/step6.json | rule/eligible ~ />= (\d+) minutes/ group 1 |
| N794 | 24 | regex | data/par/step6.json | rule/eligible ~ /age <= (\d+)/ group 1 |
| N795 | 356 | read | data/par/step6.json | main/n_900 |
| N796 | 66 | read | data/par/step6.json | main/n_eligible |
| N797 | 900 | regex | config/club_value.json | rules/step1_1_minutes/b_model/features/rank ~ /\+ (\d+)/90/ group 1 |
| N798 | 814e26bc32c6 | sha | config/club_value.json | sha256(file) |
| N799 | 5747a1a3a1ab | sha | config/club_value_amendment1.json | sha256(file) |
| N800 | 1.00 | read | data/club_value/minutes.json | league_slots/GK |
| N801 | 2.24 | read | data/club_value/minutes.json | league_slots/CB |
| N802 | 1.98 | read | data/club_value/minutes.json | league_slots/FB |
| N803 | 2.28 | read | data/club_value/minutes.json | league_slots/DM/CM |
| N804 | 0.83 | read | data/club_value/minutes.json | league_slots/AM |
| N805 | 1.67 | read | data/club_value/minutes.json | league_slots/W |
| N806 | 1.00 | read | data/club_value/minutes.json | league_slots/ST |
| N807 | 11.0 | read | data/club_value/minutes.json | slots_sum |
| N808 | 38 | regex | config/club_value.json | rules/step1_1_minutes/a_slots/available_minutes ~ /x (\d+) x L/ group 1 |
| N809 | 99.9 | read | data/club_value/minutes.json | L_minutes_per_match |
| N810 | 1 | read | data/club_value/minutes_cv.csv | fold@#0 |
| N811 | 243 | read | data/club_value/minutes_cv.csv | n_train@#0 |
| N812 | 54 | read | data/club_value/minutes_cv.csv | n_test@#0 |
| N813 | 3 | read | data/club_value/minutes_cv.csv | clubs_test@#0 |
| N814 | 0.111 | read | data/club_value/minutes_cv.csv | mae_hgb@#0 |
| N815 | 0.117 | read | data/club_value/minutes_cv.csv | mae_baseline@#0 |
| N816 | True | read | data/club_value/minutes_cv.csv | hgb_better@#0 |
| N817 | 2 | read | data/club_value/minutes_cv.csv | fold@#1 |
| N818 | 229 | read | data/club_value/minutes_cv.csv | n_train@#1 |
| N819 | 68 | read | data/club_value/minutes_cv.csv | n_test@#1 |
| N820 | 4 | read | data/club_value/minutes_cv.csv | clubs_test@#1 |
| N821 | 0.142 | read | data/club_value/minutes_cv.csv | mae_hgb@#1 |
| N822 | 0.134 | read | data/club_value/minutes_cv.csv | mae_baseline@#1 |
| N823 | False | read | data/club_value/minutes_cv.csv | hgb_better@#1 |
| N824 | 3 | read | data/club_value/minutes_cv.csv | fold@#2 |
| N825 | 243 | read | data/club_value/minutes_cv.csv | n_train@#2 |
| N826 | 54 | read | data/club_value/minutes_cv.csv | n_test@#2 |
| N827 | 3 | read | data/club_value/minutes_cv.csv | clubs_test@#2 |
| N828 | 0.111 | read | data/club_value/minutes_cv.csv | mae_hgb@#2 |
| N829 | 0.102 | read | data/club_value/minutes_cv.csv | mae_baseline@#2 |
| N830 | False | read | data/club_value/minutes_cv.csv | hgb_better@#2 |
| N831 | 4 | read | data/club_value/minutes_cv.csv | fold@#3 |
| N832 | 229 | read | data/club_value/minutes_cv.csv | n_train@#3 |
| N833 | 68 | read | data/club_value/minutes_cv.csv | n_test@#3 |
| N834 | 4 | read | data/club_value/minutes_cv.csv | clubs_test@#3 |
| N835 | 0.108 | read | data/club_value/minutes_cv.csv | mae_hgb@#3 |
| N836 | 0.113 | read | data/club_value/minutes_cv.csv | mae_baseline@#3 |
| N837 | True | read | data/club_value/minutes_cv.csv | hgb_better@#3 |
| N838 | 5 | read | data/club_value/minutes_cv.csv | fold@#4 |
| N839 | 244 | read | data/club_value/minutes_cv.csv | n_train@#4 |
| N840 | 53 | read | data/club_value/minutes_cv.csv | n_test@#4 |
| N841 | 3 | read | data/club_value/minutes_cv.csv | clubs_test@#4 |
| N842 | 0.109 | read | data/club_value/minutes_cv.csv | mae_hgb@#4 |
| N843 | 0.104 | read | data/club_value/minutes_cv.csv | mae_baseline@#4 |
| N844 | False | read | data/club_value/minutes_cv.csv | hgb_better@#4 |
| N845 | 297 | read | data/club_value/minutes.json | training_rows |
| N846 | 17 | read | data/club_value/minutes.json | training_clubs |
| N847 | 2 | read | data/club_value/minutes.json | folds_hgb_better |
| N848 | 0.114 | read | data/club_value/minutes.json | cv_mean/mae_baseline |
| N849 | 0.116 | read | data/club_value/minutes.json | cv_mean/mae_hgb |
| N850 | -0.211 | read | data/club_value/minutes.json | residual_q05_q95/0 |
| N851 | +0.248 | read | data/club_value/minutes.json | residual_q05_q95/1 |
| N852 | 2,200 | read | config/club_value.json | rules/step1_1_minutes/d_hypothetical/labels/starter_from_minutes |
| N853 | 1,000 | read | config/club_value.json | rules/step1_1_minutes/d_hypothetical/labels/rotation_from_minutes |
| N854 | Arsenal | read | data/club_value/club_ppg.csv | team@#0 |
| N855 | 2025-26 | read | data/club_value/club_ppg.csv | season_used@#0 |
| N856 | 0.984 | read | data/club_value/club_ppg.csv | f@#0 |
| N857 | 0.47 | read | data/club_value/club_ppg.csv | w@#0 |
| N858 | 0.691 | read | data/club_value/club_ppg.csv | ppg@#0 |
| N859 | 0.641 | read | data/club_value/club_ppg.csv | ppg_lo90@#0 |
| N860 | 0.748 | read | data/club_value/club_ppg.csv | ppg_hi90@#0 |
| N861 | Aston Villa | read | data/club_value/club_ppg.csv | team@#1 |
| N862 | 2025-26 | read | data/club_value/club_ppg.csv | season_used@#1 |
| N863 | 1.052 | read | data/club_value/club_ppg.csv | f@#1 |
| N864 | 0.59 | read | data/club_value/club_ppg.csv | w@#1 |
| N865 | 0.718 | read | data/club_value/club_ppg.csv | ppg@#1 |
| N866 | 0.670 | read | data/club_value/club_ppg.csv | ppg_lo90@#1 |
| N867 | 0.784 | read | data/club_value/club_ppg.csv | ppg_hi90@#1 |
| N868 | Bournemouth | read | data/club_value/club_ppg.csv | team@#2 |
| N869 | 2025-26 | read | data/club_value/club_ppg.csv | season_used@#2 |
| N870 | 1.018 | read | data/club_value/club_ppg.csv | f@#2 |
| N871 | 0.59 | read | data/club_value/club_ppg.csv | w@#2 |
| N872 | 0.704 | read | data/club_value/club_ppg.csv | ppg@#2 |
| N873 | 0.656 | read | data/club_value/club_ppg.csv | ppg_lo90@#2 |
| N874 | 0.769 | read | data/club_value/club_ppg.csv | ppg_hi90@#2 |
| N875 | Brentford | read | data/club_value/club_ppg.csv | team@#3 |
| N876 | 2025-26 | read | data/club_value/club_ppg.csv | season_used@#3 |
| N877 | 1.041 | read | data/club_value/club_ppg.csv | f@#3 |
| N878 | 0.56 | read | data/club_value/club_ppg.csv | w@#3 |
| N879 | 0.712 | read | data/club_value/club_ppg.csv | ppg@#3 |
| N880 | 0.662 | read | data/club_value/club_ppg.csv | ppg_lo90@#3 |
| N881 | 0.776 | read | data/club_value/club_ppg.csv | ppg_hi90@#3 |
| N882 | Brighton | read | data/club_value/club_ppg.csv | team@#4 |
| N883 | 2025-26 | read | data/club_value/club_ppg.csv | season_used@#4 |
| N884 | 1.087 | read | data/club_value/club_ppg.csv | f@#4 |
| N885 | 0.67 | read | data/club_value/club_ppg.csv | w@#4 |
| N886 | 0.737 | read | data/club_value/club_ppg.csv | ppg@#4 |
| N887 | 0.686 | read | data/club_value/club_ppg.csv | ppg_lo90@#4 |
| N888 | 0.797 | read | data/club_value/club_ppg.csv | ppg_hi90@#4 |
| N889 | Chelsea | read | data/club_value/club_ppg.csv | team@#5 |
| N890 | 2025-26 | read | data/club_value/club_ppg.csv | season_used@#5 |
| N891 | 1.028 | read | data/club_value/club_ppg.csv | f@#5 |
| N892 | 0.71 | read | data/club_value/club_ppg.csv | w@#5 |
| N893 | 0.710 | read | data/club_value/club_ppg.csv | ppg@#5 |
| N894 | 0.662 | read | data/club_value/club_ppg.csv | ppg_lo90@#5 |
| N895 | 0.775 | read | data/club_value/club_ppg.csv | ppg_hi90@#5 |
| N896 | Coventry | read | data/club_value/club_ppg.csv | team@#6 |
| N897 | 0.696 | read | data/club_value/club_ppg.csv | ppg@#6 |
| N898 | 0.657 | read | data/club_value/club_ppg.csv | ppg_lo90@#6 |
| N899 | 0.742 | read | data/club_value/club_ppg.csv | ppg_hi90@#6 |
| N900 | Crystal Palace | read | data/club_value/club_ppg.csv | team@#7 |
| N901 | 2025-26 | read | data/club_value/club_ppg.csv | season_used@#7 |
| N902 | 1.092 | read | data/club_value/club_ppg.csv | f@#7 |
| N903 | 0.52 | read | data/club_value/club_ppg.csv | w@#7 |
| N904 | 0.730 | read | data/club_value/club_ppg.csv | ppg@#7 |
| N905 | 0.684 | read | data/club_value/club_ppg.csv | ppg_lo90@#7 |
| N906 | 0.798 | read | data/club_value/club_ppg.csv | ppg_hi90@#7 |
| N907 | Everton | read | data/club_value/club_ppg.csv | team@#8 |
| N908 | 2025-26 | read | data/club_value/club_ppg.csv | season_used@#8 |
| N909 | 1.083 | read | data/club_value/club_ppg.csv | f@#8 |
| N910 | 0.58 | read | data/club_value/club_ppg.csv | w@#8 |
| N911 | 0.730 | read | data/club_value/club_ppg.csv | ppg@#8 |
| N912 | 0.681 | read | data/club_value/club_ppg.csv | ppg_lo90@#8 |
| N913 | 0.793 | read | data/club_value/club_ppg.csv | ppg_hi90@#8 |
| N914 | Fulham | read | data/club_value/club_ppg.csv | team@#9 |
| N915 | 2025-26 | read | data/club_value/club_ppg.csv | season_used@#9 |
| N916 | 1.076 | read | data/club_value/club_ppg.csv | f@#9 |
| N917 | 0.61 | read | data/club_value/club_ppg.csv | w@#9 |
| N918 | 0.729 | read | data/club_value/club_ppg.csv | ppg@#9 |
| N919 | 0.679 | read | data/club_value/club_ppg.csv | ppg_lo90@#9 |
| N920 | 0.791 | read | data/club_value/club_ppg.csv | ppg_hi90@#9 |
| N921 | Hull | read | data/club_value/club_ppg.csv | team@#10 |
| N922 | 0.696 | read | data/club_value/club_ppg.csv | ppg@#10 |
| N923 | 0.657 | read | data/club_value/club_ppg.csv | ppg_lo90@#10 |
| N924 | 0.742 | read | data/club_value/club_ppg.csv | ppg_hi90@#10 |
| N925 | Ipswich | read | data/club_value/club_ppg.csv | team@#11 |
| N926 | 2024-25 | read | data/club_value/club_ppg.csv | season_used@#11 |
| N927 | 0.815 | read | data/club_value/club_ppg.csv | f@#11 |
| N928 | 0.46 | read | data/club_value/club_ppg.csv | w@#11 |
| N929 | 0.637 | read | data/club_value/club_ppg.csv | ppg@#11 |
| N930 | 0.576 | read | data/club_value/club_ppg.csv | ppg_lo90@#11 |
| N931 | 0.694 | read | data/club_value/club_ppg.csv | ppg_hi90@#11 |
| N932 | Leeds | read | data/club_value/club_ppg.csv | team@#12 |
| N933 | 2025-26 | read | data/club_value/club_ppg.csv | season_used@#12 |
| N934 | 1.036 | read | data/club_value/club_ppg.csv | f@#12 |
| N935 | 0.51 | read | data/club_value/club_ppg.csv | w@#12 |
| N936 | 0.709 | read | data/club_value/club_ppg.csv | ppg@#12 |
| N937 | 0.657 | read | data/club_value/club_ppg.csv | ppg_lo90@#12 |
| N938 | 0.767 | read | data/club_value/club_ppg.csv | ppg_hi90@#12 |
| N939 | Liverpool | read | data/club_value/club_ppg.csv | team@#13 |
| N940 | 2025-26 | read | data/club_value/club_ppg.csv | season_used@#13 |
| N941 | 1.001 | read | data/club_value/club_ppg.csv | f@#13 |
| N942 | 0.64 | read | data/club_value/club_ppg.csv | w@#13 |
| N943 | 0.697 | read | data/club_value/club_ppg.csv | ppg@#13 |
| N944 | 0.647 | read | data/club_value/club_ppg.csv | ppg_lo90@#13 |
| N945 | 0.759 | read | data/club_value/club_ppg.csv | ppg_hi90@#13 |
| N946 | Man City | read | data/club_value/club_ppg.csv | team@#14 |
| N947 | 2025-26 | read | data/club_value/club_ppg.csv | season_used@#14 |
| N948 | 0.940 | read | data/club_value/club_ppg.csv | f@#14 |
| N949 | 0.53 | read | data/club_value/club_ppg.csv | w@#14 |
| N950 | 0.674 | read | data/club_value/club_ppg.csv | ppg@#14 |
| N951 | 0.630 | read | data/club_value/club_ppg.csv | ppg_lo90@#14 |
| N952 | 0.739 | read | data/club_value/club_ppg.csv | ppg_hi90@#14 |
| N953 | Man Utd | read | data/club_value/club_ppg.csv | team@#15 |
| N954 | 2025-26 | read | data/club_value/club_ppg.csv | season_used@#15 |
| N955 | 0.980 | read | data/club_value/club_ppg.csv | f@#15 |
| N956 | 0.68 | read | data/club_value/club_ppg.csv | w@#15 |
| N957 | 0.687 | read | data/club_value/club_ppg.csv | ppg@#15 |
| N958 | 0.635 | read | data/club_value/club_ppg.csv | ppg_lo90@#15 |
| N959 | 0.743 | read | data/club_value/club_ppg.csv | ppg_hi90@#15 |
| N960 | Newcastle | read | data/club_value/club_ppg.csv | team@#16 |
| N961 | 2025-26 | read | data/club_value/club_ppg.csv | season_used@#16 |
| N962 | 1.031 | read | data/club_value/club_ppg.csv | f@#16 |
| N963 | 0.64 | read | data/club_value/club_ppg.csv | w@#16 |
| N964 | 0.710 | read | data/club_value/club_ppg.csv | ppg@#16 |
| N965 | 0.657 | read | data/club_value/club_ppg.csv | ppg_lo90@#16 |
| N966 | 0.769 | read | data/club_value/club_ppg.csv | ppg_hi90@#16 |
| N967 | Nottingham Forest | read | data/club_value/club_ppg.csv | team@#17 |
| N968 | 2025-26 | read | data/club_value/club_ppg.csv | season_used@#17 |
| N969 | 1.073 | read | data/club_value/club_ppg.csv | f@#17 |
| N970 | 0.67 | read | data/club_value/club_ppg.csv | w@#17 |
| N971 | 0.730 | read | data/club_value/club_ppg.csv | ppg@#17 |
| N972 | 0.680 | read | data/club_value/club_ppg.csv | ppg_lo90@#17 |
| N973 | 0.794 | read | data/club_value/club_ppg.csv | ppg_hi90@#17 |
| N974 | Sunderland | read | data/club_value/club_ppg.csv | team@#18 |
| N975 | 2025-26 | read | data/club_value/club_ppg.csv | season_used@#18 |
| N976 | 1.114 | read | data/club_value/club_ppg.csv | f@#18 |
| N977 | 0.55 | read | data/club_value/club_ppg.csv | w@#18 |
| N978 | 0.740 | read | data/club_value/club_ppg.csv | ppg@#18 |
| N979 | 0.689 | read | data/club_value/club_ppg.csv | ppg_lo90@#18 |
| N980 | 0.805 | read | data/club_value/club_ppg.csv | ppg_hi90@#18 |
| N981 | Tottenham | read | data/club_value/club_ppg.csv | team@#19 |
| N982 | 2025-26 | read | data/club_value/club_ppg.csv | season_used@#19 |
| N983 | 1.031 | read | data/club_value/club_ppg.csv | f@#19 |
| N984 | 0.61 | read | data/club_value/club_ppg.csv | w@#19 |
| N985 | 0.710 | read | data/club_value/club_ppg.csv | ppg@#19 |
| N986 | 0.660 | read | data/club_value/club_ppg.csv | ppg_lo90@#19 |
| N987 | 0.771 | read | data/club_value/club_ppg.csv | ppg_hi90@#19 |
| N988 | 0.627 | read | data/club_value/ppg.json | mean_marginal |
| N989 | 200 | read | data/club_value/ppg.json | n_boot |
| N990 | 0.0041 | read | data/club_value/ppg.json | tau2 |
| N991 | 0.0 | read | data/club_value/ppg.json | max_abs_diff_vs_step1b |
| N992 | 52 | read | data/club_value/minutes.json | mover_check/n |
| N993 | 0.261 | read | data/club_value/minutes.json | mover_check/registered/mae_pipeline |
| N994 | 0.186 | read | data/club_value/minutes.json | mover_check/mae_baseline_same_share |
| N995 | +0.075 | read | data/club_value/minutes.json | mover_check/registered/difference |
| N996 | +0.023 | read | data/club_value/minutes.json | mover_check/registered/difference_ci95/0 |
| N997 | +0.133 | read | data/club_value/minutes.json | mover_check/registered/difference_ci95/1 |
| N998 | 25 | read | data/club_value/minutes.json | mover_check/registered/capped_by_taking_rule |
| N999 | 0.270 | read | data/club_value/minutes.json | mover_check/mae_pipeline |
| N1000 | +0.084 | read | data/club_value/minutes.json | mover_check/difference |
| N1001 | +0.031 | read | data/club_value/minutes.json | mover_check/difference_ci95/0 |
| N1002 | +0.142 | read | data/club_value/minutes.json | mover_check/difference_ci95/1 |
| N1003 | 23 | read | data/club_value/minutes.json | mover_check/zero_predicted |
| N1004 | 0.175 | read | data/club_value/minutes.json | mover_check/mae_model_raw |
| N1005 | starter | read | data/club_value/club_value.parquet | label@player_id=123761&team_id=13 |
| N1006 | 2,621 | read | data/club_value/club_value.parquet | minutes@player_id=123761&team_id=13 |
| N1007 | 1.9 | read | data/club_value/club_value.parquet | club_points@player_id=123761&team_id=13 |
| N1008 | 0.6 | read | data/club_value/club_value.parquet | club_points_lo90@player_id=123761&team_id=13 |
| N1009 | 3.3 | read | data/club_value/club_value.parquet | club_points_hi90@player_id=123761&team_id=13 |
| N1010 | starter | read | data/club_value/club_value.parquet | label@player_id=332325&team_id=13 |
| N1011 | 2,777 | read | data/club_value/club_value.parquet | minutes@player_id=332325&team_id=13 |
| N1012 | 0.0 | read | data/club_value/club_value.parquet | club_points@player_id=332325&team_id=13 |
| N1013 | 0.0 | read | data/club_value/club_value.parquet | club_points_lo90@player_id=332325&team_id=13 |
| N1014 | 0.0 | read | data/club_value/club_value.parquet | club_points_hi90@player_id=332325&team_id=13 |
| N1015 | starter | read | data/club_value/club_value.parquet | label@player_id=430774&team_id=13 |
| N1016 | 2,682 | read | data/club_value/club_value.parquet | minutes@player_id=430774&team_id=13 |
| N1017 | 4.8 | read | data/club_value/club_value.parquet | club_points@player_id=430774&team_id=13 |
| N1018 | 1.8 | read | data/club_value/club_value.parquet | club_points_lo90@player_id=430774&team_id=13 |
| N1019 | 6.8 | read | data/club_value/club_value.parquet | club_points_hi90@player_id=430774&team_id=13 |
| N1020 | starter | read | data/club_value/club_value.parquet | label@player_id=123761&team_id=24 |
| N1021 | 2,635 | read | data/club_value/club_value.parquet | minutes@player_id=123761&team_id=24 |
| N1022 | 4.8 | read | data/club_value/club_value.parquet | club_points@player_id=123761&team_id=24 |
| N1023 | 3.0 | read | data/club_value/club_value.parquet | club_points_lo90@player_id=123761&team_id=24 |
| N1024 | 6.8 | read | data/club_value/club_value.parquet | club_points_hi90@player_id=123761&team_id=24 |
| N1025 | starter | read | data/club_value/club_value.parquet | label@player_id=332325&team_id=24 |
| N1026 | 3,049 | read | data/club_value/club_value.parquet | minutes@player_id=332325&team_id=24 |
| N1027 | 2.9 | read | data/club_value/club_value.parquet | club_points@player_id=332325&team_id=24 |
| N1028 | 1.0 | read | data/club_value/club_value.parquet | club_points_lo90@player_id=332325&team_id=24 |
| N1029 | 4.6 | read | data/club_value/club_value.parquet | club_points_hi90@player_id=332325&team_id=24 |
| N1030 | starter | read | data/club_value/club_value.parquet | label@player_id=430774&team_id=24 |
| N1031 | 2,630 | read | data/club_value/club_value.parquet | minutes@player_id=430774&team_id=24 |
| N1032 | 4.4 | read | data/club_value/club_value.parquet | club_points@player_id=430774&team_id=24 |
| N1033 | 1.8 | read | data/club_value/club_value.parquet | club_points_lo90@player_id=430774&team_id=24 |
| N1034 | 7.1 | read | data/club_value/club_value.parquet | club_points_hi90@player_id=430774&team_id=24 |
| N1035 | starter | read | data/club_value/club_value.parquet | label@player_id=123761&team_id=183 |
| N1036 | 2,482 | read | data/club_value/club_value.parquet | minutes@player_id=123761&team_id=183 |
| N1037 | 4.2 | read | data/club_value/club_value.parquet | club_points@player_id=123761&team_id=183 |
| N1038 | 2.8 | read | data/club_value/club_value.parquet | club_points_lo90@player_id=123761&team_id=183 |
| N1039 | 5.2 | read | data/club_value/club_value.parquet | club_points_hi90@player_id=123761&team_id=183 |
| N1040 | starter | read | data/club_value/club_value.parquet | label@player_id=332325&team_id=183 |
| N1041 | 3,093 | read | data/club_value/club_value.parquet | minutes@player_id=332325&team_id=183 |
| N1042 | 3.5 | read | data/club_value/club_value.parquet | club_points@player_id=332325&team_id=183 |
| N1043 | 1.5 | read | data/club_value/club_value.parquet | club_points_lo90@player_id=332325&team_id=183 |
| N1044 | 5.5 | read | data/club_value/club_value.parquet | club_points_hi90@player_id=332325&team_id=183 |
| N1045 | starter | read | data/club_value/club_value.parquet | label@player_id=430774&team_id=183 |
| N1046 | 2,674 | read | data/club_value/club_value.parquet | minutes@player_id=430774&team_id=183 |
| N1047 | 4.8 | read | data/club_value/club_value.parquet | club_points@player_id=430774&team_id=183 |
| N1048 | 1.7 | read | data/club_value/club_value.parquet | club_points_lo90@player_id=430774&team_id=183 |
| N1049 | 7.7 | read | data/club_value/club_value.parquet | club_points_hi90@player_id=430774&team_id=183 |
| N1050 | starter | read | data/club_value/club_value.parquet | label@player_id=123761&team_id=189 |
| N1051 | 2,579 | read | data/club_value/club_value.parquet | minutes@player_id=123761&team_id=189 |
| N1052 | 2.8 | read | data/club_value/club_value.parquet | club_points@player_id=123761&team_id=189 |
| N1053 | 1.5 | read | data/club_value/club_value.parquet | club_points_lo90@player_id=123761&team_id=189 |
| N1054 | 3.9 | read | data/club_value/club_value.parquet | club_points_hi90@player_id=123761&team_id=189 |
| N1055 | starter | read | data/club_value/club_value.parquet | label@player_id=332325&team_id=189 |
| N1056 | 3,035 | read | data/club_value/club_value.parquet | minutes@player_id=332325&team_id=189 |
| N1057 | 2.2 | read | data/club_value/club_value.parquet | club_points@player_id=332325&team_id=189 |
| N1058 | 0.7 | read | data/club_value/club_value.parquet | club_points_lo90@player_id=332325&team_id=189 |
| N1059 | 4.2 | read | data/club_value/club_value.parquet | club_points_hi90@player_id=332325&team_id=189 |
| N1060 | starter | read | data/club_value/club_value.parquet | label@player_id=430774&team_id=189 |
| N1061 | 2,616 | read | data/club_value/club_value.parquet | minutes@player_id=430774&team_id=189 |
| N1062 | 3.7 | read | data/club_value/club_value.parquet | club_points@player_id=430774&team_id=189 |
| N1063 | 1.3 | read | data/club_value/club_value.parquet | club_points_lo90@player_id=430774&team_id=189 |
| N1064 | 6.1 | read | data/club_value/club_value.parquet | club_points_hi90@player_id=430774&team_id=189 |
| N1065 | starter | read | data/club_value/club_value.parquet | label@player_id=123761&team_id=211 |
| N1066 | 2,818 | read | data/club_value/club_value.parquet | minutes@player_id=123761&team_id=211 |
| N1067 | 6.8 | read | data/club_value/club_value.parquet | club_points@player_id=123761&team_id=211 |
| N1068 | 3.9 | read | data/club_value/club_value.parquet | club_points_lo90@player_id=123761&team_id=211 |
| N1069 | 10.2 | read | data/club_value/club_value.parquet | club_points_hi90@player_id=123761&team_id=211 |
| N1070 | starter | read | data/club_value/club_value.parquet | label@player_id=332325&team_id=211 |
| N1071 | 2,842 | read | data/club_value/club_value.parquet | minutes@player_id=332325&team_id=211 |
| N1072 | 1.9 | read | data/club_value/club_value.parquet | club_points@player_id=332325&team_id=211 |
| N1073 | 0.6 | read | data/club_value/club_value.parquet | club_points_lo90@player_id=332325&team_id=211 |
| N1074 | 3.4 | read | data/club_value/club_value.parquet | club_points_hi90@player_id=332325&team_id=211 |
| N1075 | starter | read | data/club_value/club_value.parquet | label@player_id=430774&team_id=211 |
| N1076 | 2,423 | read | data/club_value/club_value.parquet | minutes@player_id=430774&team_id=211 |
| N1077 | 3.4 | read | data/club_value/club_value.parquet | club_points@player_id=430774&team_id=211 |
| N1078 | 1.4 | read | data/club_value/club_value.parquet | club_points_lo90@player_id=430774&team_id=211 |
| N1079 | 5.5 | read | data/club_value/club_value.parquet | club_points_hi90@player_id=430774&team_id=211 |
| N1080 | starter | read | data/club_value/club_value.parquet | label@player_id=123761&team_id=15 |
| N1081 | 2,996 | read | data/club_value/club_value.parquet | minutes@player_id=123761&team_id=15 |
| N1082 | 5.2 | read | data/club_value/club_value.parquet | club_points@player_id=123761&team_id=15 |
| N1083 | 2.0 | read | data/club_value/club_value.parquet | club_points_lo90@player_id=123761&team_id=15 |
| N1084 | 7.5 | read | data/club_value/club_value.parquet | club_points_hi90@player_id=123761&team_id=15 |
| N1085 | starter | read | data/club_value/club_value.parquet | label@player_id=332325&team_id=15 |
| N1086 | 3,029 | read | data/club_value/club_value.parquet | minutes@player_id=332325&team_id=15 |
| N1087 | 2.1 | read | data/club_value/club_value.parquet | club_points@player_id=332325&team_id=15 |
| N1088 | 0.3 | read | data/club_value/club_value.parquet | club_points_lo90@player_id=332325&team_id=15 |
| N1089 | 3.5 | read | data/club_value/club_value.parquet | club_points_hi90@player_id=332325&team_id=15 |
| N1090 | starter | read | data/club_value/club_value.parquet | label@player_id=430774&team_id=15 |
| N1091 | 2,610 | read | data/club_value/club_value.parquet | minutes@player_id=430774&team_id=15 |
| N1092 | 3.6 | read | data/club_value/club_value.parquet | club_points@player_id=430774&team_id=15 |
| N1093 | 1.2 | read | data/club_value/club_value.parquet | club_points_lo90@player_id=430774&team_id=15 |
| N1094 | 5.7 | read | data/club_value/club_value.parquet | club_points_hi90@player_id=430774&team_id=15 |
| N1095 | starter | read | data/club_value/club_value.parquet | label@player_id=123761&team_id=17 |
| N1096 | 2,721 | read | data/club_value/club_value.parquet | minutes@player_id=123761&team_id=17 |
| N1097 | 4.7 | read | data/club_value/club_value.parquet | club_points@player_id=123761&team_id=17 |
| N1098 | 3.1 | read | data/club_value/club_value.parquet | club_points_lo90@player_id=123761&team_id=17 |
| N1099 | 6.9 | read | data/club_value/club_value.parquet | club_points_hi90@player_id=123761&team_id=17 |
| N1100 | starter | read | data/club_value/club_value.parquet | label@player_id=332325&team_id=17 |
| N1101 | 3,101 | read | data/club_value/club_value.parquet | minutes@player_id=332325&team_id=17 |
| N1102 | 3.8 | read | data/club_value/club_value.parquet | club_points@player_id=332325&team_id=17 |
| N1103 | 1.3 | read | data/club_value/club_value.parquet | club_points_lo90@player_id=332325&team_id=17 |
| N1104 | 5.6 | read | data/club_value/club_value.parquet | club_points_hi90@player_id=332325&team_id=17 |
| N1105 | starter | read | data/club_value/club_value.parquet | label@player_id=430774&team_id=17 |
| N1106 | 2,682 | read | data/club_value/club_value.parquet | minutes@player_id=430774&team_id=17 |
| N1107 | 5.2 | read | data/club_value/club_value.parquet | club_points@player_id=430774&team_id=17 |
| N1108 | 1.6 | read | data/club_value/club_value.parquet | club_points_lo90@player_id=430774&team_id=17 |
| N1109 | 8.3 | read | data/club_value/club_value.parquet | club_points_hi90@player_id=430774&team_id=17 |
| N1110 | starter | read | data/club_value/club_value.parquet | label@player_id=123761&team_id=162 |
| N1111 | 3,235 | read | data/club_value/club_value.parquet | minutes@player_id=123761&team_id=162 |
| N1112 | 5.6 | read | data/club_value/club_value.parquet | club_points@player_id=123761&team_id=162 |
| N1113 | 2.5 | read | data/club_value/club_value.parquet | club_points_lo90@player_id=123761&team_id=162 |
| N1114 | 8.2 | read | data/club_value/club_value.parquet | club_points_hi90@player_id=123761&team_id=162 |
| N1115 | rotation | read | data/club_value/club_value.parquet | label@player_id=332325&team_id=162 |
| N1116 | 2,129 | read | data/club_value/club_value.parquet | minutes@player_id=332325&team_id=162 |
| N1117 | 1.6 | read | data/club_value/club_value.parquet | club_points@player_id=332325&team_id=162 |
| N1118 | 0.5 | read | data/club_value/club_value.parquet | club_points_lo90@player_id=332325&team_id=162 |
| N1119 | 2.4 | read | data/club_value/club_value.parquet | club_points_hi90@player_id=332325&team_id=162 |
| N1120 | rotation | read | data/club_value/club_value.parquet | label@player_id=430774&team_id=162 |
| N1121 | 1,850 | read | data/club_value/club_value.parquet | minutes@player_id=430774&team_id=162 |
| N1122 | 0.0 | read | data/club_value/club_value.parquet | club_points@player_id=430774&team_id=162 |
| N1123 | 0.0 | read | data/club_value/club_value.parquet | club_points_lo90@player_id=430774&team_id=162 |
| N1124 | 0.0 | read | data/club_value/club_value.parquet | club_points_hi90@player_id=430774&team_id=162 |
| N1125 | starter | read | data/club_value/club_value.parquet | label@player_id=123761&team_id=31 |
| N1126 | 2,670 | read | data/club_value/club_value.parquet | minutes@player_id=123761&team_id=31 |
| N1127 | 4.2 | read | data/club_value/club_value.parquet | club_points@player_id=123761&team_id=31 |
| N1128 | 2.3 | read | data/club_value/club_value.parquet | club_points_lo90@player_id=123761&team_id=31 |
| N1129 | 6.5 | read | data/club_value/club_value.parquet | club_points_hi90@player_id=123761&team_id=31 |
| N1130 | starter | read | data/club_value/club_value.parquet | label@player_id=332325&team_id=31 |
| N1131 | 3,047 | read | data/club_value/club_value.parquet | minutes@player_id=332325&team_id=31 |
| N1132 | 3.2 | read | data/club_value/club_value.parquet | club_points@player_id=332325&team_id=31 |
| N1133 | 1.1 | read | data/club_value/club_value.parquet | club_points_lo90@player_id=332325&team_id=31 |
| N1134 | 5.1 | read | data/club_value/club_value.parquet | club_points_hi90@player_id=332325&team_id=31 |
| N1135 | starter | read | data/club_value/club_value.parquet | label@player_id=430774&team_id=31 |
| N1136 | 2,628 | read | data/club_value/club_value.parquet | minutes@player_id=430774&team_id=31 |
| N1137 | 4.5 | read | data/club_value/club_value.parquet | club_points@player_id=430774&team_id=31 |
| N1138 | 1.7 | read | data/club_value/club_value.parquet | club_points_lo90@player_id=430774&team_id=31 |
| N1139 | 7.6 | read | data/club_value/club_value.parquet | club_points_hi90@player_id=430774&team_id=31 |
| N1140 | starter | read | data/club_value/club_value.parquet | label@player_id=123761&team_id=170 |
| N1141 | 2,616 | read | data/club_value/club_value.parquet | minutes@player_id=123761&team_id=170 |
| N1142 | 5.1 | read | data/club_value/club_value.parquet | club_points@player_id=123761&team_id=170 |
| N1143 | 3.3 | read | data/club_value/club_value.parquet | club_points_lo90@player_id=123761&team_id=170 |
| N1144 | 7.3 | read | data/club_value/club_value.parquet | club_points_hi90@player_id=123761&team_id=170 |
| N1145 | starter | read | data/club_value/club_value.parquet | label@player_id=332325&team_id=170 |
| N1146 | 2,956 | read | data/club_value/club_value.parquet | minutes@player_id=332325&team_id=170 |
| N1147 | 3.1 | read | data/club_value/club_value.parquet | club_points@player_id=332325&team_id=170 |
| N1148 | 0.8 | read | data/club_value/club_value.parquet | club_points_lo90@player_id=332325&team_id=170 |
| N1149 | 4.6 | read | data/club_value/club_value.parquet | club_points_hi90@player_id=332325&team_id=170 |
| N1150 | starter | read | data/club_value/club_value.parquet | label@player_id=430774&team_id=170 |
| N1151 | 2,537 | read | data/club_value/club_value.parquet | minutes@player_id=430774&team_id=170 |
| N1152 | 4.4 | read | data/club_value/club_value.parquet | club_points@player_id=430774&team_id=170 |
| N1153 | 2.3 | read | data/club_value/club_value.parquet | club_points_lo90@player_id=430774&team_id=170 |
| N1154 | 7.2 | read | data/club_value/club_value.parquet | club_points_hi90@player_id=430774&team_id=170 |
| N1155 | squad player | read | data/club_value/club_value.parquet | label@player_id=123761&team_id=214 |
| N1156 | 0 | read | data/club_value/club_value.parquet | minutes@player_id=123761&team_id=214 |
| N1157 | 0.0 | read | data/club_value/club_value.parquet | club_points@player_id=123761&team_id=214 |
| N1158 | 0.0 | read | data/club_value/club_value.parquet | club_points_lo90@player_id=123761&team_id=214 |
| N1159 | 0.0 | read | data/club_value/club_value.parquet | club_points_hi90@player_id=123761&team_id=214 |
| N1160 | starter | read | data/club_value/club_value.parquet | label@player_id=332325&team_id=214 |
| N1161 | 3,118 | read | data/club_value/club_value.parquet | minutes@player_id=332325&team_id=214 |
| N1162 | 3.5 | read | data/club_value/club_value.parquet | club_points@player_id=332325&team_id=214 |
| N1163 | 1.1 | read | data/club_value/club_value.parquet | club_points_lo90@player_id=332325&team_id=214 |
| N1164 | 5.5 | read | data/club_value/club_value.parquet | club_points_hi90@player_id=332325&team_id=214 |
| N1165 | starter | read | data/club_value/club_value.parquet | label@player_id=430774&team_id=214 |
| N1166 | 2,699 | read | data/club_value/club_value.parquet | minutes@player_id=430774&team_id=214 |
| N1167 | 4.8 | read | data/club_value/club_value.parquet | club_points@player_id=430774&team_id=214 |
| N1168 | 1.4 | read | data/club_value/club_value.parquet | club_points_lo90@player_id=430774&team_id=214 |
| N1169 | 8.1 | read | data/club_value/club_value.parquet | club_points_hi90@player_id=430774&team_id=214 |
| N1170 | starter | read | data/club_value/club_value.parquet | label@player_id=123761&team_id=165 |
| N1171 | 2,623 | read | data/club_value/club_value.parquet | minutes@player_id=123761&team_id=165 |
| N1172 | 1.8 | read | data/club_value/club_value.parquet | club_points@player_id=123761&team_id=165 |
| N1173 | 0.6 | read | data/club_value/club_value.parquet | club_points_lo90@player_id=123761&team_id=165 |
| N1174 | 2.9 | read | data/club_value/club_value.parquet | club_points_hi90@player_id=123761&team_id=165 |
| N1175 | starter | read | data/club_value/club_value.parquet | label@player_id=332325&team_id=165 |
| N1176 | 2,998 | read | data/club_value/club_value.parquet | minutes@player_id=332325&team_id=165 |
| N1177 | 3.8 | read | data/club_value/club_value.parquet | club_points@player_id=332325&team_id=165 |
| N1178 | 1.8 | read | data/club_value/club_value.parquet | club_points_lo90@player_id=332325&team_id=165 |
| N1179 | 5.5 | read | data/club_value/club_value.parquet | club_points_hi90@player_id=332325&team_id=165 |
| N1180 | starter | read | data/club_value/club_value.parquet | label@player_id=430774&team_id=165 |
| N1181 | 2,579 | read | data/club_value/club_value.parquet | minutes@player_id=430774&team_id=165 |
| N1182 | 5.0 | read | data/club_value/club_value.parquet | club_points@player_id=430774&team_id=165 |
| N1183 | 2.0 | read | data/club_value/club_value.parquet | club_points_lo90@player_id=430774&team_id=165 |
| N1184 | 7.5 | read | data/club_value/club_value.parquet | club_points_hi90@player_id=430774&team_id=165 |
| N1185 | starter | read | data/club_value/club_value.parquet | label@player_id=123761&team_id=19 |
| N1186 | 3,212 | read | data/club_value/club_value.parquet | minutes@player_id=123761&team_id=19 |
| N1187 | 7.8 | read | data/club_value/club_value.parquet | club_points@player_id=123761&team_id=19 |
| N1188 | 3.1 | read | data/club_value/club_value.parquet | club_points_lo90@player_id=123761&team_id=19 |
| N1189 | 10.1 | read | data/club_value/club_value.parquet | club_points_hi90@player_id=123761&team_id=19 |
| N1190 | starter | read | data/club_value/club_value.parquet | label@player_id=332325&team_id=19 |
| N1191 | 2,915 | read | data/club_value/club_value.parquet | minutes@player_id=332325&team_id=19 |
| N1192 | 2.4 | read | data/club_value/club_value.parquet | club_points@player_id=332325&team_id=19 |
| N1193 | 1.0 | read | data/club_value/club_value.parquet | club_points_lo90@player_id=332325&team_id=19 |
| N1194 | 4.1 | read | data/club_value/club_value.parquet | club_points_hi90@player_id=332325&team_id=19 |
| N1195 | starter | read | data/club_value/club_value.parquet | label@player_id=430774&team_id=19 |
| N1196 | 2,496 | read | data/club_value/club_value.parquet | minutes@player_id=430774&team_id=19 |
| N1197 | 3.8 | read | data/club_value/club_value.parquet | club_points@player_id=430774&team_id=19 |
| N1198 | 1.4 | read | data/club_value/club_value.parquet | club_points_lo90@player_id=430774&team_id=19 |
| N1199 | 5.8 | read | data/club_value/club_value.parquet | club_points_hi90@player_id=430774&team_id=19 |
| N1200 | starter | read | data/club_value/club_value.parquet | label@player_id=123761&team_id=26 |
| N1201 | 2,614 | read | data/club_value/club_value.parquet | minutes@player_id=123761&team_id=26 |
| N1202 | 3.6 | read | data/club_value/club_value.parquet | club_points@player_id=123761&team_id=26 |
| N1203 | 2.1 | read | data/club_value/club_value.parquet | club_points_lo90@player_id=123761&team_id=26 |
| N1204 | 5.4 | read | data/club_value/club_value.parquet | club_points_hi90@player_id=123761&team_id=26 |
| N1205 | starter | read | data/club_value/club_value.parquet | label@player_id=332325&team_id=26 |
| N1206 | 3,075 | read | data/club_value/club_value.parquet | minutes@player_id=332325&team_id=26 |
| N1207 | 2.7 | read | data/club_value/club_value.parquet | club_points@player_id=332325&team_id=26 |
| N1208 | 1.0 | read | data/club_value/club_value.parquet | club_points_lo90@player_id=332325&team_id=26 |
| N1209 | 4.2 | read | data/club_value/club_value.parquet | club_points_hi90@player_id=332325&team_id=26 |
| N1210 | starter | read | data/club_value/club_value.parquet | label@player_id=430774&team_id=26 |
| N1211 | 2,656 | read | data/club_value/club_value.parquet | minutes@player_id=430774&team_id=26 |
| N1212 | 4.1 | read | data/club_value/club_value.parquet | club_points@player_id=430774&team_id=26 |
| N1213 | 0.8 | read | data/club_value/club_value.parquet | club_points_lo90@player_id=430774&team_id=26 |
| N1214 | 6.6 | read | data/club_value/club_value.parquet | club_points_hi90@player_id=430774&team_id=26 |
| N1215 | starter | read | data/club_value/club_value.parquet | label@player_id=123761&team_id=167 |
| N1216 | 2,336 | read | data/club_value/club_value.parquet | minutes@player_id=123761&team_id=167 |
| N1217 | 2.1 | read | data/club_value/club_value.parquet | club_points@player_id=123761&team_id=167 |
| N1218 | 0.9 | read | data/club_value/club_value.parquet | club_points_lo90@player_id=123761&team_id=167 |
| N1219 | 3.1 | read | data/club_value/club_value.parquet | club_points_hi90@player_id=123761&team_id=167 |
| N1220 | starter | read | data/club_value/club_value.parquet | label@player_id=332325&team_id=167 |
| N1221 | 2,980 | read | data/club_value/club_value.parquet | minutes@player_id=332325&team_id=167 |
| N1222 | 0.7 | read | data/club_value/club_value.parquet | club_points@player_id=332325&team_id=167 |
| N1223 | 0.1 | read | data/club_value/club_value.parquet | club_points_lo90@player_id=332325&team_id=167 |
| N1224 | 2.1 | read | data/club_value/club_value.parquet | club_points_hi90@player_id=332325&team_id=167 |
| N1225 | starter | read | data/club_value/club_value.parquet | label@player_id=430774&team_id=167 |
| N1226 | 2,561 | read | data/club_value/club_value.parquet | minutes@player_id=430774&team_id=167 |
| N1227 | 2.3 | read | data/club_value/club_value.parquet | club_points@player_id=430774&team_id=167 |
| N1228 | 0.9 | read | data/club_value/club_value.parquet | club_points_lo90@player_id=430774&team_id=167 |
| N1229 | 4.1 | read | data/club_value/club_value.parquet | club_points_hi90@player_id=430774&team_id=167 |
| N1230 | rotation | read | data/club_value/club_value.parquet | label@player_id=123761&team_id=32 |
| N1231 | 1,377 | read | data/club_value/club_value.parquet | minutes@player_id=123761&team_id=32 |
| N1232 | 0.0 | read | data/club_value/club_value.parquet | club_points@player_id=123761&team_id=32 |
| N1233 | 0.0 | read | data/club_value/club_value.parquet | club_points_lo90@player_id=123761&team_id=32 |
| N1234 | 0.0 | read | data/club_value/club_value.parquet | club_points_hi90@player_id=123761&team_id=32 |
| N1235 | starter | read | data/club_value/club_value.parquet | label@player_id=332325&team_id=32 |
| N1236 | 3,051 | read | data/club_value/club_value.parquet | minutes@player_id=332325&team_id=32 |
| N1237 | 2.9 | read | data/club_value/club_value.parquet | club_points@player_id=332325&team_id=32 |
| N1238 | 1.1 | read | data/club_value/club_value.parquet | club_points_lo90@player_id=332325&team_id=32 |
| N1239 | 4.5 | read | data/club_value/club_value.parquet | club_points_hi90@player_id=332325&team_id=32 |
| N1240 | starter | read | data/club_value/club_value.parquet | label@player_id=430774&team_id=32 |
| N1241 | 2,632 | read | data/club_value/club_value.parquet | minutes@player_id=430774&team_id=32 |
| N1242 | 4.3 | read | data/club_value/club_value.parquet | club_points@player_id=430774&team_id=32 |
| N1243 | 2.0 | read | data/club_value/club_value.parquet | club_points_lo90@player_id=430774&team_id=32 |
| N1244 | 7.2 | read | data/club_value/club_value.parquet | club_points_hi90@player_id=430774&team_id=32 |
| N1245 | starter | read | data/club_value/club_value.parquet | label@player_id=123761&team_id=23 |
| N1246 | 2,815 | read | data/club_value/club_value.parquet | minutes@player_id=123761&team_id=23 |
| N1247 | 6.1 | read | data/club_value/club_value.parquet | club_points@player_id=123761&team_id=23 |
| N1248 | 3.5 | read | data/club_value/club_value.parquet | club_points_lo90@player_id=123761&team_id=23 |
| N1249 | 8.3 | read | data/club_value/club_value.parquet | club_points_hi90@player_id=123761&team_id=23 |
| N1250 | starter | read | data/club_value/club_value.parquet | label@player_id=332325&team_id=23 |
| N1251 | 3,057 | read | data/club_value/club_value.parquet | minutes@player_id=332325&team_id=23 |
| N1252 | 3.4 | read | data/club_value/club_value.parquet | club_points@player_id=332325&team_id=23 |
| N1253 | 1.1 | read | data/club_value/club_value.parquet | club_points_lo90@player_id=332325&team_id=23 |
| N1254 | 5.3 | read | data/club_value/club_value.parquet | club_points_hi90@player_id=332325&team_id=23 |
| N1255 | starter | read | data/club_value/club_value.parquet | label@player_id=430774&team_id=23 |
| N1256 | 2,638 | read | data/club_value/club_value.parquet | minutes@player_id=430774&team_id=23 |
| N1257 | 4.8 | read | data/club_value/club_value.parquet | club_points@player_id=430774&team_id=23 |
| N1258 | 1.7 | read | data/club_value/club_value.parquet | club_points_lo90@player_id=430774&team_id=23 |
| N1259 | 7.0 | read | data/club_value/club_value.parquet | club_points_hi90@player_id=430774&team_id=23 |
| N1260 | starter | read | data/club_value/club_value.parquet | label@player_id=123761&team_id=174 |
| N1261 | 2,943 | read | data/club_value/club_value.parquet | minutes@player_id=123761&team_id=174 |
| N1262 | 7.1 | read | data/club_value/club_value.parquet | club_points@player_id=123761&team_id=174 |
| N1263 | 3.1 | read | data/club_value/club_value.parquet | club_points_lo90@player_id=123761&team_id=174 |
| N1264 | 10.1 | read | data/club_value/club_value.parquet | club_points_hi90@player_id=123761&team_id=174 |
| N1265 | starter | read | data/club_value/club_value.parquet | label@player_id=332325&team_id=174 |
| N1266 | 3,056 | read | data/club_value/club_value.parquet | minutes@player_id=332325&team_id=174 |
| N1267 | 2.2 | read | data/club_value/club_value.parquet | club_points@player_id=332325&team_id=174 |
| N1268 | 0.8 | read | data/club_value/club_value.parquet | club_points_lo90@player_id=332325&team_id=174 |
| N1269 | 3.5 | read | data/club_value/club_value.parquet | club_points_hi90@player_id=332325&team_id=174 |
| N1270 | starter | read | data/club_value/club_value.parquet | label@player_id=430774&team_id=174 |
| N1271 | 2,637 | read | data/club_value/club_value.parquet | minutes@player_id=430774&team_id=174 |
| N1272 | 3.8 | read | data/club_value/club_value.parquet | club_points@player_id=430774&team_id=174 |
| N1273 | 1.5 | read | data/club_value/club_value.parquet | club_points_lo90@player_id=430774&team_id=174 |
| N1274 | 6.2 | read | data/club_value/club_value.parquet | club_points_hi90@player_id=430774&team_id=174 |
| N1275 | starter | read | data/club_value/club_value.parquet | label@player_id=123761&team_id=16 |
| N1276 | 2,652 | read | data/club_value/club_value.parquet | minutes@player_id=123761&team_id=16 |
| N1277 | 5.3 | read | data/club_value/club_value.parquet | club_points@player_id=123761&team_id=16 |
| N1278 | 3.4 | read | data/club_value/club_value.parquet | club_points_lo90@player_id=123761&team_id=16 |
| N1279 | 7.6 | read | data/club_value/club_value.parquet | club_points_hi90@player_id=123761&team_id=16 |
| N1280 | starter | read | data/club_value/club_value.parquet | label@player_id=332325&team_id=16 |
| N1281 | 3,019 | read | data/club_value/club_value.parquet | minutes@player_id=332325&team_id=16 |
| N1282 | 4.1 | read | data/club_value/club_value.parquet | club_points@player_id=332325&team_id=16 |
| N1283 | 0.6 | read | data/club_value/club_value.parquet | club_points_lo90@player_id=332325&team_id=16 |
| N1284 | 6.1 | read | data/club_value/club_value.parquet | club_points_hi90@player_id=332325&team_id=16 |
| N1285 | starter | read | data/club_value/club_value.parquet | label@player_id=430774&team_id=16 |
| N1286 | 2,600 | read | data/club_value/club_value.parquet | minutes@player_id=430774&team_id=16 |
| N1287 | 5.4 | read | data/club_value/club_value.parquet | club_points@player_id=430774&team_id=16 |
| N1288 | 1.6 | read | data/club_value/club_value.parquet | club_points_lo90@player_id=430774&team_id=16 |
| N1289 | 8.7 | read | data/club_value/club_value.parquet | club_points_hi90@player_id=430774&team_id=16 |
| N1290 | starter | read | data/club_value/club_value.parquet | label@player_id=123761&team_id=30 |
| N1291 | 2,726 | read | data/club_value/club_value.parquet | minutes@player_id=123761&team_id=30 |
| N1292 | 5.9 | read | data/club_value/club_value.parquet | club_points@player_id=123761&team_id=30 |
| N1293 | 4.4 | read | data/club_value/club_value.parquet | club_points_lo90@player_id=123761&team_id=30 |
| N1294 | 7.9 | read | data/club_value/club_value.parquet | club_points_hi90@player_id=123761&team_id=30 |
| N1295 | starter | read | data/club_value/club_value.parquet | label@player_id=332325&team_id=30 |
| N1296 | 2,877 | read | data/club_value/club_value.parquet | minutes@player_id=332325&team_id=30 |
| N1297 | 3.4 | read | data/club_value/club_value.parquet | club_points@player_id=332325&team_id=30 |
| N1298 | 1.6 | read | data/club_value/club_value.parquet | club_points_lo90@player_id=332325&team_id=30 |
| N1299 | 4.8 | read | data/club_value/club_value.parquet | club_points_hi90@player_id=332325&team_id=30 |
| N1300 | starter | read | data/club_value/club_value.parquet | label@player_id=430774&team_id=30 |
| N1301 | 2,458 | read | data/club_value/club_value.parquet | minutes@player_id=430774&team_id=30 |
| N1302 | 4.8 | read | data/club_value/club_value.parquet | club_points@player_id=430774&team_id=30 |
| N1303 | 2.4 | read | data/club_value/club_value.parquet | club_points_lo90@player_id=430774&team_id=30 |
| N1304 | 7.4 | read | data/club_value/club_value.parquet | club_points_hi90@player_id=430774&team_id=30 |
| N1305 | 291 | agg | data/market/market_values_template.csv | count(player_id) |
| N1306 | 61 | agg | data/market/market_values_template.csv | count(player_id) where priority=1 |
| N1307 | 43 | agg | data/market/market_values_template.csv | count(player_id) where priority=2 |
| N1308 | 187 | agg | data/market/market_values_template.csv | count(player_id) where priority=3 |
| N1309 | ee4ef613df97 | sha | config/bargains.json | sha256(file) |
| N1310 | 40 | regex | config/bargains.json | rules/tiers/Bargain ~ /GBP (\d+)m/ group 1 |
| N1311 | 80 | regex | config/bargains.json | rules/tiers/Premium ~ /GBP (\d+)m/ group 1 |
| N1312 | 18 | read | config/bargains.json | rules/contract/expiring_if_months_at_most |
| N1313 | 52 | read | app/data/results.json | movers/results/primary/n |
| N1314 | v3 confirmatory H-A (profile follows the new system) | read | app/data/models.json | pending/0/test |
| N1315 | v3 registration | read | app/data/models.json | pending/0/registered_in |
| N1316 | 2026-27 round 11 onwards; >= 30 movers with >= 450 post-move minutes | read | app/data/models.json | pending/0/gate |
| N1317 | 7f066c47f8b2 | read | app/data/models.json | pending/0/hash |
| N1318 | v3 confirmatory H-B (mismatch costs value) | read | app/data/models.json | pending/1/test |
| N1319 | v3 registration | read | app/data/models.json | pending/1/registered_in |
| N1320 | 2026-27 round 11 onwards; >= 30 movers with >= 450 post-move minutes | read | app/data/models.json | pending/1/gate |
| N1321 | 7f066c47f8b2 | read | app/data/models.json | pending/1/hash |
| N1322 | H-D competition for the ball (displacement slope > 0) | read | app/data/models.json | pending/2/test |
| N1323 | v3 amendment 2 | read | app/data/models.json | pending/2/registered_in |
| N1324 | 2026-27 round 11 onwards; >= 30 movers with >= 450 post-move minutes | read | app/data/models.json | pending/2/gate |
| N1325 | 4bb1a837a4f0 | read | app/data/models.json | pending/2/hash |
| N1326 | H-E age (age slope < 0) | read | app/data/models.json | pending/3/test |
| N1327 | v3 amendment 2 | read | app/data/models.json | pending/3/registered_in |
| N1328 | 2026-27 round 11 onwards; >= 30 movers with >= 450 post-move minutes | read | app/data/models.json | pending/3/gate |
| N1329 | 4bb1a837a4f0 | read | app/data/models.json | pending/3/hash |
| N1330 | H-A2 new-team blend beats league-template blend | read | app/data/models.json | pending/4/test |
| N1331 | v3 amendment 3 | read | app/data/models.json | pending/4/registered_in |
| N1332 | 2026-27 round 11 onwards; >= 30 movers with >= 450 post-move minutes | read | app/data/models.json | pending/4/gate |
| N1333 | d3a86d84af95 | read | app/data/models.json | pending/4/hash |
| N1334 | H-B2 relative-mismatch slope < 0 (with unusualness) | read | app/data/models.json | pending/5/test |
| N1335 | v3 amendment 3 | read | app/data/models.json | pending/5/registered_in |
| N1336 | 2026-27 round 11 onwards; >= 30 movers with >= 450 post-move minutes | read | app/data/models.json | pending/5/gate |
| N1337 | d3a86d84af95 | read | app/data/models.json | pending/5/hash |
| N1338 | H-C unusualness slope < 0 | read | app/data/models.json | pending/6/test |
| N1339 | v3 amendment 3 | read | app/data/models.json | pending/6/registered_in |
| N1340 | 2026-27 round 11 onwards; >= 30 movers with >= 450 post-move minutes | read | app/data/models.json | pending/6/gate |
| N1341 | d3a86d84af95 | read | app/data/models.json | pending/6/hash |
| N1342 | xPass v2 challenger vs v1 | read | app/data/models.json | pending/7/test |
| N1343 | config/xpass_v2_preregistration.json | read | app/data/models.json | pending/7/registered_in |
| N1344 | 2026-27 round 11 onwards, >= 100 new matches | read | app/data/models.json | pending/7/gate |
| N1345 | ee9d2cdcf36c | read | app/data/models.json | pending/7/hash |
| N1346 | xG D-Platt vs A | read | app/data/models.json | pending/8/test |
| N1347 | config/xg_preregistration.json | read | app/data/models.json | pending/8/registered_in |
| N1348 | run once, when at least 50 such matches are saved; never before, never again | read | app/data/models.json | pending/8/gate |
| N1349 | 0113957acb33 | read | app/data/models.json | pending/8/hash |
| N1350 | run once, when at least 50 such matches are saved; never before, never again | read | app/data/models.json | pending/8/gate |
| N1351 | 0113957acb33 | sha | config/xg_preregistration.json | sha256(file) |
| N1352 | 31cd6b4 | git | git | first commit of config/xg_preregistration.json |
| N1353 | 2026-11-17 | git | git | date of first commit of config/xg_preregistration.json |
| N1354 | 2026-27 round 11 onwards, >= 100 new matches | read | app/data/models.json | pending/7/gate |
| N1355 | ee9d2cdcf36c | sha | config/xpass_v2_preregistration.json | sha256(file) |
| N1356 | 5d73b0f | git | git | first commit of config/xpass_v2_preregistration.json |
| N1357 | 2026-11-20 | git | git | date of first commit of config/xpass_v2_preregistration.json |
| N1358 | FAILURE | read | app/data/models.json | models/5/verdict |
| N1359 | 4eaf7d2a6b85 | sha | config/system_fit_preregistration.json | sha256(file) |
| N1360 | b0b1bc5 | git | git | first commit of config/system_fit_preregistration.json |
| N1361 | 2026-11-24 | git | git | date of first commit of config/system_fit_preregistration.json |
| N1362 | NOT TESTABLE | read | app/data/models.json | models/7/verdict |
| N1363 | c3511b0b4723 | sha | config/system_fit_v2_preregistration.json | sha256(file) |
| N1364 | 1c6e2b9 | git | git | first commit of config/system_fit_v2_preregistration.json |
| N1365 | 2026-11-29 | git | git | date of first commit of config/system_fit_v2_preregistration.json |
| N1366 | SUCCESS | read | app/data/models.json | models/9/verdict |
| N1367 | bbe8be7b52b1 | sha | config/system_fit_v3_preregistration.json | sha256(file) |
| N1368 | 8b7ea79 | git | git | first commit of config/system_fit_v3_preregistration.json |
| N1369 | 2026-11-30 | git | git | date of first commit of config/system_fit_v3_preregistration.json |
| N1370 | False | read | data/positions/cv_results.json | results/PSxG/kept |
| N1371 | 7c6a413a1242 | sha | config/position_models_preregistration.json | sha256(file) |
| N1372 | e487390 | git | git | first commit of config/position_models_preregistration.json |
| N1373 | 2026-11-30 | git | git | date of first commit of config/position_models_preregistration.json |
| N1374 | CV-validated, test pending | read | data/positions_v2/cv_results.json | results/PSxG_v2/status |
| N1375 | e4451bb58e61 | sha | config/position_models_v2_preregistration.json | sha256(file) |
| N1376 | fc1d687 | git | git | first commit of config/position_models_v2_preregistration.json |
| N1377 | 2026-11-30 | git | git | date of first commit of config/position_models_v2_preregistration.json |
| N1378 | development out-of-fold; 2026-27 r1-10 predicted by the rule's choice fitted … | read | data/turnover_danger/cv_decision.json | note |
| N1379 | 31d858496710 | sha | config/turnover_danger.json | sha256(file) |
| N1380 | b368e96 | git | git | first commit of config/turnover_danger.json |
| N1381 | 2026-12-02 | git | git | date of first commit of config/turnover_danger.json |
| N1382 | c5d4d64dfbef | sha | config/par_diamonds.json | sha256(file) |
| N1383 | 92a2abc | git | git | first commit of config/par_diamonds.json |
| N1384 | 2026-12-02 | git | git | date of first commit of config/par_diamonds.json |
| N1385 | 5f9b4cfb22c3 | sha | config/par_diamonds_amendment1.json | sha256(file) |
| N1386 | 5914c7a | git | git | first commit of config/par_diamonds_amendment1.json |
| N1387 | 2026-12-02 | git | git | date of first commit of config/par_diamonds_amendment1.json |
| N1388 | c22c44ba04b6 | sha | config/par_v2_transitions.json | sha256(file) |
| N1389 | bccfc47 | git | git | first commit of config/par_v2_transitions.json |
| N1390 | 2026-12-03 | git | git | date of first commit of config/par_v2_transitions.json |
| N1391 | d1e4240 | git | git | commit 0 |
| N1392 | 2026-11-15 | git | git | date of commit 0 |
| N1393 | Freeze data pl-2024-27-v1: 860 verified matches, QA clean | git | git | subject of commit 0 |
| N1394 | 19dee6b | git | git | commit 1 |
| N1395 | 2026-11-15 | git | git | date of commit 1 |
| N1396 | Player tables for pl-2024-27-v1 | git | git | subject of commit 1 |
| N1397 | 7dd7a50 | git | git | commit 2 |
| N1398 | 2026-11-16 | git | git | date of commit 2 |
| N1399 | xG model v1 on pl-2024-27-v1 | git | git | subject of commit 2 |
| N1400 | 453983f | git | git | commit 3 |
| N1401 | 2026-11-16 | git | git | date of commit 3 |
| N1402 | xG v1.1: per-fold selection, big-chance and context variants | git | git | subject of commit 3 |
| N1403 | 21426df | git | git | commit 4 |
| N1404 | 2026-11-16 | git | git | date of commit 4 |
| N1405 | xG v1.2: free-kick fix, model comparison on development data | git | git | subject of commit 4 |
| N1406 | 31cd6b4 | git | git | commit 5 |
| N1407 | 2026-11-17 | git | git | date of commit 5 |
| N1408 | xG: v1.2-A current, test pre-registered | git | git | subject of commit 5 |
| N1409 | 3f4fe60 | git | git | commit 6 |
| N1410 | 2026-11-17 | git | git | date of commit 6 |
| N1411 | Visuals toolkit, data and xG visuals | git | git | subject of commit 6 |
| N1412 | db1d47f | git | git | commit 7 |
| N1413 | 2026-11-17 | git | git | date of commit 7 |
| N1414 | xPass v1 on pl-2024-27-v1 (no team context) | git | git | subject of commit 7 |
| N1415 | bda300e | git | git | commit 8 |
| N1416 | 2026-11-18 | git | git | date of commit 8 |
| N1417 | xPass v1: test metrics recomputed once from frozen models after crash | git | git | subject of commit 8 |
| N1418 | cb308c2 | git | git | commit 9 |
| N1419 | 2026-11-18 | git | git | date of commit 9 |
| N1420 | Team context layer v1 | git | git | subject of commit 9 |
| N1421 | fea9669 | git | git | commit 10 |
| N1422 | 2026-11-18 | git | git | date of commit 10 |
| N1423 | Managers, phases v1.1, block and line measures | git | git | subject of commit 10 |
| N1424 | 4b14093 | git | git | commit 11 |
| N1425 | 2026-11-18 | git | git | date of commit 11 |
| N1426 | Managers fixed, phases v1.2, offside measures revised | git | git | subject of commit 11 |
| N1427 | 6f449c3 | git | git | commit 12 |
| N1428 | 2026-11-18 | git | git | date of commit 12 |
| N1429 | Phases v1.3 | git | git | subject of commit 12 |
| N1430 | cca45c3 | git | git | commit 13 |
| N1431 | 2026-11-18 | git | git | date of commit 13 |
| N1432 | Phases v1.4 | git | git | subject of commit 13 |
| N1433 | a3e17ca | git | git | commit 14 |
| N1434 | 2026-11-18 | git | git | date of commit 14 |
| N1435 | Phases v1.5 | git | git | subject of commit 14 |
| N1436 | aa64203 | git | git | commit 15 |
| N1437 | 2026-11-18 | git | git | date of commit 15 |
| N1438 | Style axes, archetypes and dynamic ratings v1 | git | git | subject of commit 15 |
| N1439 | 5d73b0f | git | git | commit 16 |
| N1440 | 2026-11-20 | git | git | date of commit 16 |
| N1441 | xPass v2 with team context | git | git | subject of commit 16 |
| N1442 | fd90013 | git | git | commit 17 |
| N1443 | 2026-11-20 | git | git | date of commit 17 |
| N1444 | xPass: pre-registration amended, line endings fixed, leftovers removed | git | git | subject of commit 17 |
| N1445 | e851ba4 | git | git | commit 18 |
| N1446 | 2026-11-20 | git | git | date of commit 18 |
| N1447 | xPass: noise limits at test-set size | git | git | subject of commit 18 |
| N1448 | cb20521 | git | git | commit 19 |
| N1449 | 2026-11-20 | git | git | date of commit 19 |
| N1450 | Possession value v1 | git | git | subject of commit 19 |
| N1451 | 6dc9e8b | git | git | commit 20 |
| N1452 | 2026-11-24 | git | git | date of commit 20 |
| N1453 | Roles v1 | git | git | subject of commit 20 |
| N1454 | 3dc091d | git | git | commit 21 |
| N1455 | 2026-11-24 | git | git | date of commit 21 |
| N1456 | Possession value v1.1: xG shots, restart baseline | git | git | subject of commit 21 |
| N1457 | b0b1bc5 | git | git | commit 22 |
| N1458 | 2026-11-24 | git | git | date of commit 22 |
| N1459 | System-fit pre-registration | git | git | subject of commit 22 |
| N1460 | b89a2fc | git | git | commit 23 |
| N1461 | 2026-11-29 | git | git | date of commit 23 |
| N1462 | System-fit pre-registration amendment 1: screened features | git | git | subject of commit 23 |
| N1463 | 5f4638b | git | git | commit 24 |
| N1464 | 2026-11-29 | git | git | date of commit 24 |
| N1465 | System fit v1 | git | git | subject of commit 24 |
| N1466 | 4b4ee64 | git | git | commit 25 |
| N1467 | 2026-11-29 | git | git | date of commit 25 |
| N1468 | Mover test (pre-registered) | git | git | subject of commit 25 |
| N1469 | 1c6e2b9 | git | git | commit 26 |
| N1470 | 2026-11-29 | git | git | date of commit 26 |
| N1471 | System-fit v2 pre-registration | git | git | subject of commit 26 |
| N1472 | 8996797 | git | git | commit 27 |
| N1473 | 2026-11-29 | git | git | date of commit 27 |
| N1474 | System fit v2 (IV + manager changes) | git | git | subject of commit 27 |
| N1475 | 8b7ea79 | git | git | commit 28 |
| N1476 | 2026-11-30 | git | git | date of commit 28 |
| N1477 | System-fit v3 pre-registration | git | git | subject of commit 28 |
| N1478 | e1f6200 | git | git | commit 29 |
| N1479 | 2026-11-30 | git | git | date of commit 29 |
| N1480 | System fit v3 (profile + mismatch) | git | git | subject of commit 29 |
| N1481 | 9027c8f | git | git | commit 30 |
| N1482 | 2026-11-30 | git | git | date of commit 30 |
| N1483 | System fit v3 robustness (exploratory) | git | git | subject of commit 30 |
| N1484 | 3abe3ca | git | git | commit 31 |
| N1485 | 2026-11-30 | git | git | date of commit 31 |
| N1486 | System-fit v3 confirmatory amendment 2 | git | git | subject of commit 31 |
| N1487 | dfb1454 | git | git | commit 32 |
| N1488 | 2026-11-30 | git | git | date of commit 32 |
| N1489 | Scouting cards (descriptive) | git | git | subject of commit 32 |
| N1490 | 8b8bbb9 | git | git | commit 33 |
| N1491 | 2026-11-30 | git | git | date of commit 33 |
| N1492 | System-fit v3 confirmatory amendment 3 | git | git | subject of commit 33 |
| N1493 | b860cce | git | git | commit 34 |
| N1494 | 2026-11-30 | git | git | date of commit 34 |
| N1495 | App v1 | git | git | subject of commit 34 |
| N1496 | e487390 | git | git | commit 35 |
| N1497 | 2026-11-30 | git | git | date of commit 35 |
| N1498 | Position models pre-registration (xDuel, PSxG) | git | git | subject of commit 35 |
| N1499 | ab05cd2 | git | git | commit 36 |
| N1500 | 2026-11-30 | git | git | date of commit 36 |
| N1501 | Position metrics + xDuel and PSxG models | git | git | subject of commit 36 |
| N1502 | fc1d687 | git | git | commit 37 |
| N1503 | 2026-11-30 | git | git | date of commit 37 |
| N1504 | Position models v2 pre-registration (calibrated xDuel and PSxG) | git | git | subject of commit 37 |
| N1505 | c900882 | git | git | commit 38 |
| N1506 | 2026-11-30 | git | git | date of commit 38 |
| N1507 | Positions v2: groups, quotas, calibrated duel and PSxG models (test pending) | git | git | subject of commit 38 |
| N1508 | 9bcc9ba | git | git | commit 39 |
| N1509 | 2026-12-01 | git | git | date of commit 39 |
| N1510 | App v2: position pages, fixes, highlights | git | git | subject of commit 39 |
| N1511 | 7a7f3c8 | git | git | commit 40 |
| N1512 | 2026-12-01 | git | git | date of commit 40 |
| N1513 | PV v1.2: penalty baseline + sensitivity checks | git | git | subject of commit 40 |
| N1514 | a545755 | git | git | commit 41 |
| N1515 | 2026-12-01 | git | git | date of commit 41 |
| N1516 | Fix player page syntax error; test that front-end JS parses | git | git | subject of commit 41 |
| N1517 | b368e96 | git | git | commit 42 |
| N1518 | 2026-12-02 | git | git | date of commit 42 |
| N1519 | Turnover danger pre-registration (written before any model was fitted) | git | git | subject of commit 42 |
| N1520 | 729ffab | git | git | commit 43 |
| N1521 | 2026-12-02 | git | git | date of commit 43 |
| N1522 | Turnover danger (actual vs expected) | git | git | subject of commit 43 |
| N1523 | 92a2abc | git | git | commit 44 |
| N1524 | 2026-12-02 | git | git | date of commit 44 |
| N1525 | PAR + diamonds settings | git | git | subject of commit 44 |
| N1526 | 5914c7a | git | git | commit 45 |
| N1527 | 2026-12-02 | git | git | date of commit 45 |
| N1528 | PAR + diamonds amendment 1: k with an intercept | git | git | subject of commit 45 |
| N1529 | b6058db | git | git | commit 46 |
| N1530 | 2026-12-03 | git | git | date of commit 46 |
| N1531 | PAR, diamonds, club data, plain language | git | git | subject of commit 46 |
| N1532 | bccfc47 | git | git | commit 47 |
| N1533 | 2026-12-03 | git | git | date of commit 47 |
| N1534 | PAR v2 + transitions settings | git | git | subject of commit 47 |
| N1535 | aaf9b58 | git | git | commit 48 |
| N1536 | 2026-12-04 | git | git | date of commit 48 |
| N1537 | PAR v2 fixes, npxG on card, transitions, promising attacks ended | git | git | subject of commit 48 |
| N1538 | bf8f61a | git | git | commit 49 |
| N1539 | 2026-12-04 | git | git | date of commit 49 |
| N1540 | App v3: Matchday front end | git | git | subject of commit 49 |
| N1541 | 3884bb9 | git | git | commit 50 |
| N1542 | 2026-12-06 | git | git | date of commit 50 |
| N1543 | Checkpoint: homepage at /, Hub at /hub (WIP) | git | git | subject of commit 50 |
| N1544 | ca04471 | git | git | commit 51 |
| N1545 | 2026-12-06 | git | git | date of commit 51 |
| N1546 | Checkpoint: technical report builder (WIP) | git | git | subject of commit 51 |
| N1547 | b3435b6 | git | git | commit 52 |
| N1548 | 2026-12-06 | git | git | date of commit 52 |
| N1549 | Homepage + technical report | git | git | subject of commit 52 |
| N1550 | d791910 | git | git | commit 53 |
| N1551 | 2026-12-06 | git | git | date of commit 53 |
| N1552 | Club value rules (config/club_value.json), written before any computation | git | git | subject of commit 53 |
| N1553 | dec1ca3 | git | git | commit 54 |
| N1554 | 2026-12-06 | git | git | date of commit 54 |
| N1555 | Club value amendment 1 (written after the registered run was seen) | git | git | subject of commit 54 |
| N1556 | 34a8999 | git | git | commit 55 |
| N1557 | 2026-12-06 | git | git | date of commit 55 |
| N1558 | Club-specific transfer value | git | git | subject of commit 55 |
| N1559 | 3998e6e | git | git | commit 56 |
| N1560 | 2026-12-06 | git | git | date of commit 56 |
| N1561 | Bargains rules (config/bargains.json), written before any market data | git | git | subject of commit 56 |
| N1562 | 206f0cc | git | git | commit 57 |
| N1563 | 2026-12-06 | git | git | date of commit 57 |
| N1564 | Market values, contracts and wages (template + rules) | git | git | subject of commit 57 |
| N1565 | 0.0-0.1 | read | data/model/xg_v1.2/final_results.json | calibration_dev/0/index |
| N1566 | 13,356 | read | data/model/xg_v1.2/final_results.json | calibration_dev/0/n |
| N1567 | 0.048 | read | data/model/xg_v1.2/final_results.json | calibration_dev/0/observed |
| N1568 | 0.050 | read | data/model/xg_v1.2/final_results.json | calibration_dev/0/predicted |
| N1569 | 0.1-0.2 | read | data/model/xg_v1.2/final_results.json | calibration_dev/1/index |
| N1570 | 3,550 | read | data/model/xg_v1.2/final_results.json | calibration_dev/1/n |
| N1571 | 0.144 | read | data/model/xg_v1.2/final_results.json | calibration_dev/1/observed |
| N1572 | 0.140 | read | data/model/xg_v1.2/final_results.json | calibration_dev/1/predicted |
| N1573 | 0.2-0.3 | read | data/model/xg_v1.2/final_results.json | calibration_dev/2/index |
| N1574 | 1,168 | read | data/model/xg_v1.2/final_results.json | calibration_dev/2/n |
| N1575 | 0.273 | read | data/model/xg_v1.2/final_results.json | calibration_dev/2/observed |
| N1576 | 0.244 | read | data/model/xg_v1.2/final_results.json | calibration_dev/2/predicted |
| N1577 | 0.3-0.4 | read | data/model/xg_v1.2/final_results.json | calibration_dev/3/index |
| N1578 | 538 | read | data/model/xg_v1.2/final_results.json | calibration_dev/3/n |
| N1579 | 0.336 | read | data/model/xg_v1.2/final_results.json | calibration_dev/3/observed |
| N1580 | 0.345 | read | data/model/xg_v1.2/final_results.json | calibration_dev/3/predicted |
| N1581 | 0.4-0.5 | read | data/model/xg_v1.2/final_results.json | calibration_dev/4/index |
| N1582 | 268 | read | data/model/xg_v1.2/final_results.json | calibration_dev/4/n |
| N1583 | 0.388 | read | data/model/xg_v1.2/final_results.json | calibration_dev/4/observed |
| N1584 | 0.445 | read | data/model/xg_v1.2/final_results.json | calibration_dev/4/predicted |
| N1585 | 0.5-0.6 | read | data/model/xg_v1.2/final_results.json | calibration_dev/5/index |
| N1586 | 133 | read | data/model/xg_v1.2/final_results.json | calibration_dev/5/n |
| N1587 | 0.519 | read | data/model/xg_v1.2/final_results.json | calibration_dev/5/observed |
| N1588 | 0.546 | read | data/model/xg_v1.2/final_results.json | calibration_dev/5/predicted |
| N1589 | 0.6-0.7 | read | data/model/xg_v1.2/final_results.json | calibration_dev/6/index |
| N1590 | 78 | read | data/model/xg_v1.2/final_results.json | calibration_dev/6/n |
| N1591 | 0.590 | read | data/model/xg_v1.2/final_results.json | calibration_dev/6/observed |
| N1592 | 0.649 | read | data/model/xg_v1.2/final_results.json | calibration_dev/6/predicted |
| N1593 | 0.7-0.8 | read | data/model/xg_v1.2/final_results.json | calibration_dev/7/index |
| N1594 | 47 | read | data/model/xg_v1.2/final_results.json | calibration_dev/7/n |
| N1595 | 0.617 | read | data/model/xg_v1.2/final_results.json | calibration_dev/7/observed |
| N1596 | 0.750 | read | data/model/xg_v1.2/final_results.json | calibration_dev/7/predicted |
| N1597 | 0.8-0.9 | read | data/model/xg_v1.2/final_results.json | calibration_dev/8/index |
| N1598 | 27 | read | data/model/xg_v1.2/final_results.json | calibration_dev/8/n |
| N1599 | 0.852 | read | data/model/xg_v1.2/final_results.json | calibration_dev/8/observed |
| N1600 | 0.860 | read | data/model/xg_v1.2/final_results.json | calibration_dev/8/predicted |
| N1601 | 0.9-1.0 | read | data/model/xg_v1.2/final_results.json | calibration_dev/9/index |
| N1602 | 13 | read | data/model/xg_v1.2/final_results.json | calibration_dev/9/n |
| N1603 | 0.923 | read | data/model/xg_v1.2/final_results.json | calibration_dev/9/observed |
| N1604 | 0.929 | read | data/model/xg_v1.2/final_results.json | calibration_dev/9/predicted |
| N1605 | axis1 | read | app/data/results.json | style/test_rmse/0/metric |
| N1606 | 0.721 | read | app/data/results.json | style/test_rmse/0/filter |
| N1607 | 0.847 | read | app/data/results.json | style/test_rmse/0/no_opponent |
| N1608 | 0.813 | read | app/data/results.json | style/test_rmse/0/no_game_state |
| N1609 | 0.990 | read | app/data/results.json | style/test_rmse/0/season_mean |
| N1610 | 0.939 | read | app/data/results.json | style/test_rmse/0/last5_mean |
| N1611 | 1.068 | read | app/data/results.json | style/test_rmse/0/league_mean |
| N1612 | axis2 | read | app/data/results.json | style/test_rmse/1/metric |
| N1613 | 0.767 | read | app/data/results.json | style/test_rmse/1/filter |
| N1614 | 0.792 | read | app/data/results.json | style/test_rmse/1/no_opponent |
| N1615 | 0.787 | read | app/data/results.json | style/test_rmse/1/no_game_state |
| N1616 | 0.958 | read | app/data/results.json | style/test_rmse/1/season_mean |
| N1617 | 0.894 | read | app/data/results.json | style/test_rmse/1/last5_mean |
| N1618 | 0.899 | read | app/data/results.json | style/test_rmse/1/league_mean |
| N1619 | axis3 | read | app/data/results.json | style/test_rmse/2/metric |
| N1620 | 0.847 | read | app/data/results.json | style/test_rmse/2/filter |
| N1621 | 0.900 | read | app/data/results.json | style/test_rmse/2/no_opponent |
| N1622 | 0.858 | read | app/data/results.json | style/test_rmse/2/no_game_state |
| N1623 | 1.004 | read | app/data/results.json | style/test_rmse/2/season_mean |
| N1624 | 1.015 | read | app/data/results.json | style/test_rmse/2/last5_mean |
| N1625 | 0.931 | read | app/data/results.json | style/test_rmse/2/league_mean |
| N1626 | axis4 | read | app/data/results.json | style/test_rmse/3/metric |
| N1627 | 0.863 | read | app/data/results.json | style/test_rmse/3/filter |
| N1628 | 0.877 | read | app/data/results.json | style/test_rmse/3/no_opponent |
| N1629 | 0.853 | read | app/data/results.json | style/test_rmse/3/no_game_state |
| N1630 | 0.969 | read | app/data/results.json | style/test_rmse/3/season_mean |
| N1631 | 0.969 | read | app/data/results.json | style/test_rmse/3/last5_mean |
| N1632 | 0.865 | read | app/data/results.json | style/test_rmse/3/league_mean |
| N1633 | axis5 | read | app/data/results.json | style/test_rmse/4/metric |
| N1634 | 0.906 | read | app/data/results.json | style/test_rmse/4/filter |
| N1635 | 0.912 | read | app/data/results.json | style/test_rmse/4/no_opponent |
| N1636 | 0.908 | read | app/data/results.json | style/test_rmse/4/no_game_state |
| N1637 | 0.994 | read | app/data/results.json | style/test_rmse/4/season_mean |
| N1638 | 0.987 | read | app/data/results.json | style/test_rmse/4/last5_mean |
| N1639 | 0.943 | read | app/data/results.json | style/test_rmse/4/league_mean |
| N1640 | block_height_mix_m | read | app/data/results.json | style/test_rmse/5/metric |
| N1641 | 3.550 | read | app/data/results.json | style/test_rmse/5/filter |
| N1642 | 3.799 | read | app/data/results.json | style/test_rmse/5/no_opponent |
| N1643 | 3.770 | read | app/data/results.json | style/test_rmse/5/no_game_state |
| N1644 | 4.787 | read | app/data/results.json | style/test_rmse/5/season_mean |
| N1645 | 4.475 | read | app/data/results.json | style/test_rmse/5/last5_mean |
| N1646 | 4.437 | read | app/data/results.json | style/test_rmse/5/league_mean |
| N1647 | crosses_per_entry | read | app/data/results.json | style/test_rmse/6/metric |
| N1648 | 0.148 | read | app/data/results.json | style/test_rmse/6/filter |
| N1649 | 0.149 | read | app/data/results.json | style/test_rmse/6/no_opponent |
| N1650 | 0.159 | read | app/data/results.json | style/test_rmse/6/no_game_state |
| N1651 | 0.166 | read | app/data/results.json | style/test_rmse/6/season_mean |
| N1652 | 0.163 | read | app/data/results.json | style/test_rmse/6/last5_mean |
| N1653 | 0.165 | read | app/data/results.json | style/test_rmse/6/league_mean |
| N1654 | directness | read | app/data/results.json | style/test_rmse/7/metric |
| N1655 | 0.054 | read | app/data/results.json | style/test_rmse/7/filter |
| N1656 | 0.055 | read | app/data/results.json | style/test_rmse/7/no_opponent |
| N1657 | 0.055 | read | app/data/results.json | style/test_rmse/7/no_game_state |
| N1658 | 0.060 | read | app/data/results.json | style/test_rmse/7/season_mean |
| N1659 | 0.059 | read | app/data/results.json | style/test_rmse/7/last5_mean |
| N1660 | 0.061 | read | app/data/results.json | style/test_rmse/7/league_mean |
| N1661 | field_tilt | read | app/data/results.json | style/test_rmse/8/metric |
| N1662 | 0.088 | read | app/data/results.json | style/test_rmse/8/filter |
| N1663 | 0.088 | read | app/data/results.json | style/test_rmse/8/no_opponent |
| N1664 | 0.126 | read | app/data/results.json | style/test_rmse/8/no_game_state |
| N1665 | 0.157 | read | app/data/results.json | style/test_rmse/8/season_mean |
| N1666 | 0.151 | read | app/data/results.json | style/test_rmse/8/last5_mean |
| N1667 | 0.164 | read | app/data/results.json | style/test_rmse/8/league_mean |
| N1668 | log_ppda | read | app/data/results.json | style/test_rmse/9/metric |
| N1669 | 0.295 | read | app/data/results.json | style/test_rmse/9/filter |
| N1670 | 0.315 | read | app/data/results.json | style/test_rmse/9/no_opponent |
| N1671 | 0.321 | read | app/data/results.json | style/test_rmse/9/no_game_state |
| N1672 | 0.383 | read | app/data/results.json | style/test_rmse/9/season_mean |
| N1673 | 0.352 | read | app/data/results.json | style/test_rmse/9/last5_mean |
| N1674 | 0.372 | read | app/data/results.json | style/test_rmse/9/league_mean |
| N1675 | long_ball_share | read | app/data/results.json | style/test_rmse/10/metric |
| N1676 | 0.040 | read | app/data/results.json | style/test_rmse/10/filter |
| N1677 | 0.048 | read | app/data/results.json | style/test_rmse/10/no_opponent |
| N1678 | 0.047 | read | app/data/results.json | style/test_rmse/10/no_game_state |
| N1679 | 0.055 | read | app/data/results.json | style/test_rmse/10/season_mean |
| N1680 | 0.054 | read | app/data/results.json | style/test_rmse/10/last5_mean |
| N1681 | 0.066 | read | app/data/results.json | style/test_rmse/10/league_mean |
| N1682 | offside_trap_usage | read | app/data/results.json | style/test_rmse/11/metric |
| N1683 | 0.626 | read | app/data/results.json | style/test_rmse/11/filter |
| N1684 | 0.628 | read | app/data/results.json | style/test_rmse/11/no_opponent |
| N1685 | 0.634 | read | app/data/results.json | style/test_rmse/11/no_game_state |
| N1686 | 0.717 | read | app/data/results.json | style/test_rmse/11/season_mean |
| N1687 | 0.676 | read | app/data/results.json | style/test_rmse/11/last5_mean |
| N1688 | 0.677 | read | app/data/results.json | style/test_rmse/11/league_mean |
| N1689 | passes_per_possession | read | app/data/results.json | style/test_rmse/12/metric |
| N1690 | 0.756 | read | app/data/results.json | style/test_rmse/12/filter |
| N1691 | 0.876 | read | app/data/results.json | style/test_rmse/12/no_opponent |
| N1692 | 0.853 | read | app/data/results.json | style/test_rmse/12/no_game_state |
| N1693 | 1.020 | read | app/data/results.json | style/test_rmse/12/season_mean |
| N1694 | 0.959 | read | app/data/results.json | style/test_rmse/12/last5_mean |
| N1695 | 1.124 | read | app/data/results.json | style/test_rmse/12/league_mean |
| N1696 | possession_share | read | app/data/results.json | style/test_rmse/13/metric |
| N1697 | 0.069 | read | app/data/results.json | style/test_rmse/13/filter |
| N1698 | 0.069 | read | app/data/results.json | style/test_rmse/13/no_opponent |
| N1699 | 0.095 | read | app/data/results.json | style/test_rmse/13/no_game_state |
| N1700 | 0.127 | read | app/data/results.json | style/test_rmse/13/season_mean |
| N1701 | 0.119 | read | app/data/results.json | style/test_rmse/13/last5_mean |
| N1702 | 0.130 | read | app/data/results.json | style/test_rmse/13/league_mean |
| N1703 | press_height_m | read | app/data/results.json | style/test_rmse/14/metric |
| N1704 | 4.950 | read | app/data/results.json | style/test_rmse/14/filter |
| N1705 | 5.089 | read | app/data/results.json | style/test_rmse/14/no_opponent |
| N1706 | 5.229 | read | app/data/results.json | style/test_rmse/14/no_game_state |
| N1707 | 5.956 | read | app/data/results.json | style/test_rmse/14/season_mean |
| N1708 | 5.739 | read | app/data/results.json | style/test_rmse/14/last5_mean |
| N1709 | 5.774 | read | app/data/results.json | style/test_rmse/14/league_mean |
| N1710 | progression_speed_ms | read | app/data/results.json | style/test_rmse/15/metric |
| N1711 | 0.318 | read | app/data/results.json | style/test_rmse/15/filter |
| N1712 | 0.334 | read | app/data/results.json | style/test_rmse/15/no_opponent |
| N1713 | 0.337 | read | app/data/results.json | style/test_rmse/15/no_game_state |
| N1714 | 0.367 | read | app/data/results.json | style/test_rmse/15/season_mean |
| N1715 | 0.358 | read | app/data/results.json | style/test_rmse/15/last5_mean |
| N1716 | 0.394 | read | app/data/results.json | style/test_rmse/15/league_mean |
| N1717 | recv_mean_x_m | read | app/data/results.json | style/test_rmse/16/metric |
| N1718 | 3.593 | read | app/data/results.json | style/test_rmse/16/filter |
| N1719 | 4.088 | read | app/data/results.json | style/test_rmse/16/no_opponent |
| N1720 | 3.908 | read | app/data/results.json | style/test_rmse/16/no_game_state |
| N1721 | 4.755 | read | app/data/results.json | style/test_rmse/16/season_mean |
| N1722 | 4.683 | read | app/data/results.json | style/test_rmse/16/last5_mean |
| N1723 | 4.539 | read | app/data/results.json | style/test_rmse/16/league_mean |
| N1724 | recv_share_behind_block | read | app/data/results.json | style/test_rmse/17/metric |
| N1725 | 0.044 | read | app/data/results.json | style/test_rmse/17/filter |
| N1726 | 0.047 | read | app/data/results.json | style/test_rmse/17/no_opponent |
| N1727 | 0.044 | read | app/data/results.json | style/test_rmse/17/no_game_state |
| N1728 | 0.053 | read | app/data/results.json | style/test_rmse/17/season_mean |
| N1729 | 0.051 | read | app/data/results.json | style/test_rmse/17/last5_mean |
| N1730 | 0.050 | read | app/data/results.json | style/test_rmse/17/league_mean |
| N1731 | 30 | read | app/data/results.json | movers/results/secondary/y1_rating_p90/2024-25 -> 2025-26/n |
| N1732 | 0.0581 | read | app/data/results.json | movers/results/secondary/y1_rating_p90/2024-25 -> 2025-26/rmse/M0 (kept) |
| N1733 | 0.0743 | read | app/data/results.json | movers/results/secondary/y1_rating_p90/2024-25 -> 2025-26/rmse/B1 |
| N1734 | 0.0782 | read | app/data/results.json | movers/results/secondary/y1_rating_p90/2024-25 -> 2025-26/rmse/B2 |
| N1735 | 0.0665 | read | app/data/results.json | movers/results/secondary/y1_rating_p90/2024-25 -> 2025-26/rmse/B3 |
| N1736 | 22 | read | app/data/results.json | movers/results/secondary/y1_rating_p90/2025-26 -> 2026-27/n |
| N1737 | 0.0720 | read | app/data/results.json | movers/results/secondary/y1_rating_p90/2025-26 -> 2026-27/rmse/M0 (kept) |
| N1738 | 0.0750 | read | app/data/results.json | movers/results/secondary/y1_rating_p90/2025-26 -> 2026-27/rmse/B1 |
| N1739 | 0.1004 | read | app/data/results.json | movers/results/secondary/y1_rating_p90/2025-26 -> 2026-27/rmse/B2 |
| N1740 | 0.0923 | read | app/data/results.json | movers/results/secondary/y1_rating_p90/2025-26 -> 2026-27/rmse/B3 |
| N1741 | 52 | read | app/data/results.json | movers/results/secondary/y2_pass_p90/pooled/n |
| N1742 | 0.0402 | read | app/data/results.json | movers/results/secondary/y2_pass_p90/pooled/rmse/M0 (kept) |
| N1743 | 0.0481 | read | app/data/results.json | movers/results/secondary/y2_pass_p90/pooled/rmse/B1 |
| N1744 | 0.0437 | read | app/data/results.json | movers/results/secondary/y2_pass_p90/pooled/rmse/B2 |
| N1745 | 0.0416 | read | app/data/results.json | movers/results/secondary/y2_pass_p90/pooled/rmse/B3 |
| N1746 | 30 | read | app/data/results.json | movers/results/secondary/y2_pass_p90/2024-25 -> 2025-26/n |
| N1747 | 0.0387 | read | app/data/results.json | movers/results/secondary/y2_pass_p90/2024-25 -> 2025-26/rmse/M0 (kept) |
| N1748 | 0.0488 | read | app/data/results.json | movers/results/secondary/y2_pass_p90/2024-25 -> 2025-26/rmse/B1 |
| N1749 | 0.0405 | read | app/data/results.json | movers/results/secondary/y2_pass_p90/2024-25 -> 2025-26/rmse/B2 |
| N1750 | 0.0336 | read | app/data/results.json | movers/results/secondary/y2_pass_p90/2024-25 -> 2025-26/rmse/B3 |
| N1751 | 22 | read | app/data/results.json | movers/results/secondary/y2_pass_p90/2025-26 -> 2026-27/n |
| N1752 | 0.0450 | read | app/data/results.json | movers/results/secondary/y2_pass_p90/2025-26 -> 2026-27/rmse/M0 (kept) |
| N1753 | 0.0455 | read | app/data/results.json | movers/results/secondary/y2_pass_p90/2025-26 -> 2026-27/rmse/B1 |
| N1754 | 0.0534 | read | app/data/results.json | movers/results/secondary/y2_pass_p90/2025-26 -> 2026-27/rmse/B2 |
| N1755 | 0.0496 | read | app/data/results.json | movers/results/secondary/y2_pass_p90/2025-26 -> 2026-27/rmse/B3 |
| N1756 | 52 | read | app/data/results.json | movers/results/secondary/y3_carry_p90/pooled/n |
| N1757 | 0.0303 | read | app/data/results.json | movers/results/secondary/y3_carry_p90/pooled/rmse/M0 (kept) |
| N1758 | 0.0308 | read | app/data/results.json | movers/results/secondary/y3_carry_p90/pooled/rmse/B1 |
| N1759 | 0.0424 | read | app/data/results.json | movers/results/secondary/y3_carry_p90/pooled/rmse/B2 |
| N1760 | 0.0289 | read | app/data/results.json | movers/results/secondary/y3_carry_p90/pooled/rmse/B3 |
| N1761 | 30 | read | app/data/results.json | movers/results/secondary/y3_carry_p90/2024-25 -> 2025-26/n |
| N1762 | 0.0293 | read | app/data/results.json | movers/results/secondary/y3_carry_p90/2024-25 -> 2025-26/rmse/M0 (kept) |
| N1763 | 0.0303 | read | app/data/results.json | movers/results/secondary/y3_carry_p90/2024-25 -> 2025-26/rmse/B1 |
| N1764 | 0.0394 | read | app/data/results.json | movers/results/secondary/y3_carry_p90/2024-25 -> 2025-26/rmse/B2 |
| N1765 | 0.0258 | read | app/data/results.json | movers/results/secondary/y3_carry_p90/2024-25 -> 2025-26/rmse/B3 |
| N1766 | 22 | read | app/data/results.json | movers/results/secondary/y3_carry_p90/2025-26 -> 2026-27/n |
| N1767 | 0.0336 | read | app/data/results.json | movers/results/secondary/y3_carry_p90/2025-26 -> 2026-27/rmse/M0 (kept) |
| N1768 | 0.0325 | read | app/data/results.json | movers/results/secondary/y3_carry_p90/2025-26 -> 2026-27/rmse/B1 |
| N1769 | 0.0515 | read | app/data/results.json | movers/results/secondary/y3_carry_p90/2025-26 -> 2026-27/rmse/B2 |
| N1770 | 0.0439 | read | app/data/results.json | movers/results/secondary/y3_carry_p90/2025-26 -> 2026-27/rmse/B3 |
| N1771 | 52 | read | app/data/results.json | movers/results/secondary/y4_pcoe_p100/pooled/n |
| N1772 | 2.9174 | read | app/data/results.json | movers/results/secondary/y4_pcoe_p100/pooled/rmse/M0 (kept) |
| N1773 | 3.1744 | read | app/data/results.json | movers/results/secondary/y4_pcoe_p100/pooled/rmse/B1 |
| N1774 | 3.2702 | read | app/data/results.json | movers/results/secondary/y4_pcoe_p100/pooled/rmse/B2 |
| N1775 | 3.0812 | read | app/data/results.json | movers/results/secondary/y4_pcoe_p100/pooled/rmse/B3 |
| N1776 | 30 | read | app/data/results.json | movers/results/secondary/y4_pcoe_p100/2024-25 -> 2025-26/n |
| N1777 | 3.0792 | read | app/data/results.json | movers/results/secondary/y4_pcoe_p100/2024-25 -> 2025-26/rmse/M0 (kept) |
| N1778 | 3.3005 | read | app/data/results.json | movers/results/secondary/y4_pcoe_p100/2024-25 -> 2025-26/rmse/B1 |
| N1779 | 3.3156 | read | app/data/results.json | movers/results/secondary/y4_pcoe_p100/2024-25 -> 2025-26/rmse/B2 |
| N1780 | 3.4496 | read | app/data/results.json | movers/results/secondary/y4_pcoe_p100/2024-25 -> 2025-26/rmse/B3 |
| N1781 | 22 | read | app/data/results.json | movers/results/secondary/y4_pcoe_p100/2025-26 -> 2026-27/n |
| N1782 | 2.2620 | read | app/data/results.json | movers/results/secondary/y4_pcoe_p100/2025-26 -> 2026-27/rmse/M0 (kept) |
| N1783 | 2.6872 | read | app/data/results.json | movers/results/secondary/y4_pcoe_p100/2025-26 -> 2026-27/rmse/B1 |
| N1784 | 3.1063 | read | app/data/results.json | movers/results/secondary/y4_pcoe_p100/2025-26 -> 2026-27/rmse/B2 |
| N1785 | 2.3079 | read | app/data/results.json | movers/results/secondary/y4_pcoe_p100/2025-26 -> 2026-27/rmse/B3 |
| N1786 | 52 | read | app/data/results.json | movers/results/secondary/y5_npxg_xa_p90/pooled/n |
| N1787 | 0.0876 | read | app/data/results.json | movers/results/secondary/y5_npxg_xa_p90/pooled/rmse/M0 (kept) |
| N1788 | 0.0966 | read | app/data/results.json | movers/results/secondary/y5_npxg_xa_p90/pooled/rmse/B1 |
| N1789 | 0.1130 | read | app/data/results.json | movers/results/secondary/y5_npxg_xa_p90/pooled/rmse/B2 |
| N1790 | 0.0892 | read | app/data/results.json | movers/results/secondary/y5_npxg_xa_p90/pooled/rmse/B3 |
| N1791 | 30 | read | app/data/results.json | movers/results/secondary/y5_npxg_xa_p90/2024-25 -> 2025-26/n |
| N1792 | 0.0960 | read | app/data/results.json | movers/results/secondary/y5_npxg_xa_p90/2024-25 -> 2025-26/rmse/M0 (kept) |
| N1793 | 0.1054 | read | app/data/results.json | movers/results/secondary/y5_npxg_xa_p90/2024-25 -> 2025-26/rmse/B1 |
| N1794 | 0.1191 | read | app/data/results.json | movers/results/secondary/y5_npxg_xa_p90/2024-25 -> 2025-26/rmse/B2 |
| N1795 | 0.0987 | read | app/data/results.json | movers/results/secondary/y5_npxg_xa_p90/2024-25 -> 2025-26/rmse/B3 |
| N1796 | 22 | read | app/data/results.json | movers/results/secondary/y5_npxg_xa_p90/2025-26 -> 2026-27/n |
| N1797 | 0.0479 | read | app/data/results.json | movers/results/secondary/y5_npxg_xa_p90/2025-26 -> 2026-27/rmse/M0 (kept) |
| N1798 | 0.0555 | read | app/data/results.json | movers/results/secondary/y5_npxg_xa_p90/2025-26 -> 2026-27/rmse/B1 |
| N1799 | 0.0885 | read | app/data/results.json | movers/results/secondary/y5_npxg_xa_p90/2025-26 -> 2026-27/rmse/B2 |
| N1800 | 0.0558 | read | app/data/results.json | movers/results/secondary/y5_npxg_xa_p90/2025-26 -> 2026-27/rmse/B3 |
| N1801 | 52 | read | app/data/results.json | movers/results/secondary/y6_def_adj_p90/pooled/n |
| N1802 | 1.3228 | read | app/data/results.json | movers/results/secondary/y6_def_adj_p90/pooled/rmse/M0 (kept) |
| N1803 | 1.4410 | read | app/data/results.json | movers/results/secondary/y6_def_adj_p90/pooled/rmse/B1 |
| N1804 | 1.8583 | read | app/data/results.json | movers/results/secondary/y6_def_adj_p90/pooled/rmse/B2 |
| N1805 | 1.3456 | read | app/data/results.json | movers/results/secondary/y6_def_adj_p90/pooled/rmse/B3 |
| N1806 | 30 | read | app/data/results.json | movers/results/secondary/y6_def_adj_p90/2024-25 -> 2025-26/n |
| N1807 | 1.2034 | read | app/data/results.json | movers/results/secondary/y6_def_adj_p90/2024-25 -> 2025-26/rmse/M0 (kept) |
| N1808 | 1.3557 | read | app/data/results.json | movers/results/secondary/y6_def_adj_p90/2024-25 -> 2025-26/rmse/B1 |
| N1809 | 1.8839 | read | app/data/results.json | movers/results/secondary/y6_def_adj_p90/2024-25 -> 2025-26/rmse/B2 |
| N1810 | 1.4621 | read | app/data/results.json | movers/results/secondary/y6_def_adj_p90/2024-25 -> 2025-26/rmse/B3 |
| N1811 | 22 | read | app/data/results.json | movers/results/secondary/y6_def_adj_p90/2025-26 -> 2026-27/n |
| N1812 | 1.6747 | read | app/data/results.json | movers/results/secondary/y6_def_adj_p90/2025-26 -> 2026-27/rmse/M0 (kept) |
| N1813 | 1.7061 | read | app/data/results.json | movers/results/secondary/y6_def_adj_p90/2025-26 -> 2026-27/rmse/B1 |
| N1814 | 1.7659 | read | app/data/results.json | movers/results/secondary/y6_def_adj_p90/2025-26 -> 2026-27/rmse/B2 |
| N1815 | 1.9523 | read | app/data/results.json | movers/results/secondary/y6_def_adj_p90/2025-26 -> 2026-27/rmse/B3 |
| N1816 | 3.12.3 | git | git | python version (platform.python_version) |
| N1817 | 2.3.3 | git | git | version of pandas (importlib.metadata) |
| N1818 | 1.26.4 | git | git | version of numpy (importlib.metadata) |
| N1819 | 1.9.0 | git | git | version of scikit-learn (importlib.metadata) |
| N1820 | 0.14.2 | git | git | version of statsmodels (importlib.metadata) |
| N1821 | 1.17.1 | git | git | version of scipy (importlib.metadata) |
| N1822 | 22.0.0 | git | git | version of pyarrow (importlib.metadata) |
| N1823 | 0.115.14 | git | git | version of fastapi (importlib.metadata) |
| N1824 | 0.52.4 | git | git | version of uvicorn (importlib.metadata) |
| N1825 | 3.8.4 | git | git | version of matplotlib (importlib.metadata) |
| N1826 | 5.0.1 | git | git | version of reportlab (importlib.metadata) |
| N1827 | 1.61.0 | git | git | version of playwright (importlib.metadata) |
| N1828 | 10.4.0 | git | git | version of Pillow (importlib.metadata) |
| N1829 | Windows-11-10.0.26300-SP0 | git | git | platform.platform() |

Table 34 is regenerated on every build.
