# Technical Report

*Matchday: Player Value and System Fit in the Premier League*

**Ashwin Ramaseshan**

[LinkedIn](https://www.linkedin.com/in/ashwin-ramaseshan-a63188201/) · [Sports analytics site](https://sports-analytics-site-wine.vercel.app/) · Contact: [ashwin.ramases@gmail.com](mailto:ashwin.ramases@gmail.com)

Data: match event data from WhoScored (Opta). Estimated values: FootballTransfers. Estimated wages: Salary Sport (value date 2026-12-07). Independent analysis, not affiliated with or endorsed by any club, league or data provider.


# Abstract

Does the tactical system of a football team change how much value a player adds, and can a player's performance at another club be predicted? This report studies both questions on 860 verified English Premier League matches (1,311,615 events) from the 2024-25 and 2025-26 seasons and the first rounds of 2026-27, using event data only. We build and validate action models (expected goals, expected pass completion and a VAEP-style possession-value model), a team-context layer (possession phases, style descriptors and a Kalman-filtered dynamic style rating with opponent effects), position-specific player measures with split-half reliability, and a points-above-replacement (PAR) conversion that expresses possession value in league points. Every confirmatory claim was pre-registered with a settings hash and scored once on held-out data; exploratory and post-hoc analyses are labelled as such. The models beat their baselines on unseen matches, and the style ratings forecast a team's next match better than averages, but four system-fit designs (a mixed model with role-by-style interactions, a mover test, an instrumental-variable control function and a manager-change event study) found no detectable effect of a team's system on player value. In the pre-registered mover test (n = 52) the no-system shrinkage forecast had the lowest error (RMSE 0.0615 against 0.0687 for the best baseline), but the 95% interval of the difference [-0.0148, 0.0007] included zero, so the registered verdict is FAILURE. A player's playing profile after a move drifts toward the norm of his role rather than toward the new team. Squad PAR tracks the league table: with a fringe-squad floor estimated from the data, it misses actual points by 8.1 on average. We conclude that, within the precision available from two and a half seasons of event data, quality travels and system fit is not measurable; several confirmatory tests are registered and await fresh matches.


# 1 Introduction

Clubs pay for players on the assumption that what a player did at one club predicts what he will do at the next, and coaches argue that this transfer of performance depends on whether the player fits the new team's system. Action-value frameworks rate players by summing the value of each on-ball action in context (Decroos et al., 2019); whether such ratings carry over when a player changes club has been tested far less often (Dinsdale & Gallagher, 2022). This report asks two questions. **RQ1:** does a player's output, measured as possession value per 90 minutes and related on-ball measures, depend on the tactical system of the team he plays for? **RQ2:** can a player's performance at another club be predicted, and if so, does knowledge of the new club's system improve the prediction?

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

Chapter 2 reviews related work. Chapter 3 describes the data and Chapter 4 the general methodology. Chapters 5 to 7 present the action models, the team-context layer and the player measures. Chapter 8 reports the system-fit designs and Chapter 9 the conversion to league points. Chapter 10 reports game state and team style. Chapter 11 covers finishing, pressure, set pieces and tactic fit. Chapter 12 discusses validity and limitations and Chapter 13 concludes. The appendices list every pre-registration, the commit history, full tables, reproduction steps, a glossary and the provenance of every number.


# 2 Related work


## 2.1 Possession value and action valuation

Valuing individual actions by their effect on the probability of scoring and conceding was formalised in the VAEP framework (Decroos et al., 2019), which labels each action by whether its team scores or concedes within the next actions and values the action as the change in these probabilities. Expected possession value models extend the idea with spatio-temporal tracking data and a decomposition of the possession into pass, drive and shot options (Fernández et al., 2021). Without tracking data, as here, only the VAEP family is available; our possession-value model follows it closely (Section 5.3).


## 2.2 Expected goals and expected threat

Expected-goals (xG) models estimate the probability that a shot is scored from features known before the shot. Expected threat (xT) values ball locations by the probability that possession from there leads to a goal, computed on a grid by value iteration over observed moves and shots (Singh, 2018). We use xG as an input to possession value and xT as a baseline for it. Modern xG models are probabilistic classifiers of shot outcomes trained on features such as shot location, body part and game situation (Robberechts & Davis, 2020; Decroos et al., 2019).


## 2.3 Team style and dynamic ratings

Dynamic models of team strength treat a team's attacking and defensive abilities as latent states that evolve over time. Dixon and Coles (Dixon and Coles, 1997) model scores with team-specific parameters down-weighted by age; Koopman and Lit (Koopman and Lit, 2015) use a dynamic bivariate Poisson model whose states follow random walks and are estimated by Kalman-type filtering (Kalman, 1960). Our style ratings transfer this state-space machinery from strength to style: each team has a latent own-style state and a latent state for the effect it induces on opponents (Section 6.2).


## 2.4 Player value above replacement

Expressing a player's contribution as wins or points above a replacement-level player is established in other sports: nflWAR estimates wins above replacement for American football from play-level expected points (Yurko et al., 2019). In football, expected goals above replacement has been proposed (Altman, n.d.), positional value has been quantified with a Skellam regression of goal difference on positional ratings (Pelechrinis and Winston, 2018), and a factor model separates player skill from team effects (Andorra and Göbel, 2024). Our PAR conversion (Chapter 9) follows the replacement-level logic of these works but estimates the goal-to-points and value-to-goals exchange rates from the league table.


## 2.5 Transfer and performance prediction

Predicting how a player performs after a transfer is a natural use of player ratings, and the claim that team context changes player output motivates factor models that separate the two (Andorra and Göbel, 2024). Published forecasts of how a player will perform after a transfer are few; Dinsdale & Gallagher (2022) is the closest earlier work, using a personalised neural network to simulate a player's output at any chosen club. Our mover test (Section 8.2) is a pre-registered out-of-sample evaluation of exactly this task.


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

The data were frozen on 2026-11-15 with a manifest hash (75a2e41d65d0…) and a hash of the raw files (1b8fb95c4250…); src/data_version.py refuses to regenerate the record if the manifest changes. Three splits are used throughout. The **development** seasons are 2024-25 and 2025-26: every choice of features, models, thresholds and rules is made on them, with cross-validation. The **test** season is 2026-27 rounds 1-10, saved before any model existed and scored once per model with a guard against rescoring. **Fresh data** are 2026-27 matches from the next round onwards: none had been saved when the confirmatory tests were registered (0 at registration), and the registered tests run once when enough such matches exist (Chapter 13).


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


## 7.3 Overall rating (OVR v2)

The overall rating on the game card was, until v4.2, the percentile of a player's pv-v1.2 value per 90 within his position group. That rating measures on-ball value only. For centre-backs it mostly rewarded passing value, because centre-backs' defending value is not reliable over a season, and raw defensive counts penalise players whose teams rarely defend. It is kept, renamed the on-ball value rating, and shown next to the new rating.

OVR v2 combines, for each position, areas built only from the measures used for that position (strengths and risks that are relevant and repeat reliably; never noisy or context measures), with the version adjusted for opponent touches where both are used. An area's score is the mean percentile of its measures among same-group, same-season players with at least 900 minutes (risk measures flipped so that higher is better). The composite is the weighted mean of the area scores, and OVR v2 is its percentile in the same pool, rounded and capped. The 90% range comes from 200 bootstrap resamples of each player's matches. Goalkeepers' goals prevented is shrunk toward zero by its noise. The areas, measures and weights (Table 12) were written in config/ovr_v2.json and committed before any value was computed (descriptive rating; weights are a design choice set before results); nothing was tuned after the checks below.


**Table 12.** OVR v2 areas and weights per position (per cent); the last column lists the risk measures (flipped). Full measure lists: config/ovr_v2.json.

| Position | Areas and weights | Risk measures |
|---|---|---|
| Goalkeepers | Shot-stopping 40; Distribution 25; Claiming and sweeping 25; Errors 10 | errors shot p90 |
| Centre-backs | Ball-winning 25; Aerial and box defending 30; Passing and progression 25; On-ball value 10; Risks 10 | dribbled past p90, turnover cost own third p90 |
| Full-backs | Defending 30; Progression 25; Creation 25; On-ball value 10; Risks 10 | dribbled past p90, turnover cost own half p90 |
| Central midfielders | Ball-winning 30; Progression 30; Creation 15; On-ball value 15; Risks 10 | dribbled past p90, turnover cost own third p90, turnover cost mid third p90 |
| Attacking midfielders | Creation 30; Shooting 20; Progression and dribbling 20; Pressing 10; On-ball value 10; Risks 10 | turnover cost p90, turnover cost per100 |
| Wingers | Creation 25; Shooting 25; Dribbling and carrying 25; Pressing 5; On-ball value 10; Risks 10 | turnover cost p90, turnover cost per100, promising above exp p90 |
| Strikers | Shooting 40; Link-up and aerial 20; Creation 15; Pressing 15; Risks 10 | promising above exp p90 |


**Table 13.** On-ball value rating (the earlier OVR) and OVR v2 for named players, 2025-26, with the 90% range of OVR v2.

| Player | Group | On-ball value rating | OVR v2 | 90% range |
|---|---|---|---|---|
| William Saliba | CB | 61 | 35 | 24–57 |
| Gabriel Magalhães | CB | 49 | 59 | 26–74 |
| Virgil van Dijk | CB | 78 | 85 | 73–99 |
| Marcos Senesi | CB | 99 | 98 | 84–99 |
| Bashir Humphreys | CB | 79 | 26 | 7–57 |
| Declan Rice | DM/CM | 93 | 98 | 92–99 |
| Adam Wharton | DM/CM | 99 | 89 | 75–94 |
| Bruno Fernandes | AM | 98 | 88 | 86–93 |
| Bukayo Saka | W | 95 | 99 | 95–99 |
| Erling Haaland | ST | 96 | 99 | 89–99 |
| David Raya | GK | 66 | 82 | 52–96 |


**Table 14.** Split-half reliability (Spearman–Brown) of OVR v2 and of the on-ball value rating per position (development seasons, players with enough minutes in both halves), with the 90% interval for OVR v2, and the rank correlation of OVR v2 with PAR per 90 (2025-26).

| Position | Players | OVR v2 | 90% interval | On-ball value rating | OVR v2 vs PAR per 90 |
|---|---|---|---|---|---|
| Goalkeepers | 39 | 0.44 | 0.05 to 0.68 | 0.52 | 0.67 |
| Centre-backs | 88 | 0.83 | 0.76 to 0.89 | 0.74 | 0.74 |
| Full-backs | 81 | 0.61 | 0.41 to 0.74 | 0.50 | 0.70 |
| Central midfielders | 93 | 0.83 | 0.77 to 0.88 | 0.73 | 0.81 |
| Attacking midfielders | 38 | 0.73 | 0.52 to 0.85 | 0.39 | 0.87 |
| Wingers | 65 | 0.82 | 0.73 to 0.88 | 0.40 | 0.83 |
| Strikers | 36 | 0.50 | 0.14 to 0.74 | 0.53 | 0.32 |

OVR v2 repeats better than the on-ball value rating for centre-backs (0.83 against 0.74), full-backs, central midfielders, attacking midfielders and wingers, and about as well or slightly worse for goalkeepers and strikers (Table 14). Its rank correlation with PAR per 90 ranges from 0.32 (strikers) to 0.87 (attacking midfielders); the on-ball value rating is PAR per 90 re-ranked within the group, so its correlation is one by construction. Table 13 shows the named players and Table 15 the top ten per position.


**Table 15.** Top ten per position by OVR v2, 2025-26 (players with enough minutes), with its 90% range and the on-ball value rating.

| Position | Player | Club | OVR v2 | 90% range | On-ball value rating |
|---|---|---|---|---|---|
| Goalkeepers | Sam Johnstone | Wolves | 98 | 96–99 | 98 |
|  | Emiliano Martínez | Aston Villa | 94 | 52–96 | 74 |
|  | Jordan Pickford | Everton | 90 | 80–96 | 86 |
|  | José Sá | Wolves | 86 | 62–96 | 78 |
|  | David Raya | Arsenal | 82 | 52–96 | 66 |
|  | Karl Darlow | Leeds | 78 | 48–96 | 82 |
|  | Martin Dúbravka | Burnley | 74 | 48–96 | 54 |
|  | Caoimhín Kelleher | Brentford | 70 | 24–88 | 34 |
|  | Robin Roefs | Sunderland | 66 | 28–92 | 94 |
|  | Senne Lammens | Man Utd | 62 | 24–92 | 38 |
| Centre-backs | Marc Guéhi | Man City | 99 | 77–99 | 91 |
|  | Marcos Senesi | Bournemouth | 98 | 84–99 | 99 |
|  | Wesley Fofana | Chelsea | 96 | 73–99 | 59 |
|  | Fabian Schär | Newcastle | 95 | 74–99 | 92 |
|  | Cristian Romero | Tottenham | 94 | 71–99 | 82 |
|  | Emmanuel Agbadou | Wolves | 92 | 61–99 | 95 |
|  | Jan Paul van Hecke | Brighton | 91 | 74–99 | 96 |
|  | Lisandro Martínez | Man Utd | 89 | 71–99 | 98 |
|  | Joachim Andersen | Fulham | 88 | 74–96 | 89 |
|  | Ibrahima Konaté | Liverpool | 86 | 73–99 | 76 |
| Full-backs | Reece James | Chelsea | 99 | 79–99 | 85 |
|  | Rayan Aït-Nouri | Man City | 98 | 67–99 | 91 |
|  | Antonee Robinson | Fulham | 96 | 70–99 | 80 |
|  | Andy Robertson | Liverpool | 94 | 60–97 | 94 |
|  | Diogo Dalot | Man Utd | 93 | 65–98 | 90 |
|  | Pedro Porro | Tottenham | 91 | 70–95 | 98 |
|  | Noussair Mazraoui | Man Utd | 90 | 44–95 | 93 |
|  | Álex Jiménez | Bournemouth | 88 | 56–95 | 88 |
|  | Jurriën Timber | Arsenal | 87 | 57–95 | 66 |
|  | Patrick Dorgu | Man Utd | 85 | 67–95 | 17 |
| Central midfielders | Rodri | Man City | 99 | 84–99 | 94 |
|  | Declan Rice | Arsenal | 98 | 92–99 | 93 |
|  | Elliot Anderson | Nottingham Forest | 97 | 88–99 | 90 |
|  | Martin Ødegaard | Arsenal | 95 | 88–99 | 98 |
|  | Curtis Jones | Liverpool | 94 | 87–99 | 97 |
|  | Bruno Guimarães | Newcastle | 93 | 73–94 | 92 |
|  | Youri Tielemans | Aston Villa | 92 | 69–95 | 88 |
|  | Lewis Cook | Bournemouth | 90 | 32–99 | 54 |
|  | Adam Wharton | Crystal Palace | 89 | 75–94 | 99 |
|  | Mateus Fernandes | West Ham | 88 | 69–94 | 85 |
| Attacking midfielders | Rayan Cherki | Man City | 98 | 93–99 | 95 |
|  | Florian Wirtz | Liverpool | 95 | 86–99 | 81 |
|  | Cole Palmer | Chelsea | 91 | 58–97 | 84 |
|  | Bruno Fernandes | Man Utd | 88 | 86–93 | 98 |
|  | Xavi Simons | Tottenham | 84 | 31–93 | 53 |
|  | Mikkel Damsgaard | Brentford | 81 | 38–90 | 91 |
|  | Yéremy Pino | Crystal Palace | 78 | 38–86 | 74 |
|  | Bryan Mbeumo | Man Utd | 74 | 38–86 | 60 |
|  | Justin Kluivert | Bournemouth | 71 | 31–93 | 50 |
|  | Dominik Szoboszlai | Liverpool | 67 | 38–86 | 78 |
| Wingers | Bukayo Saka | Arsenal | 99 | 95–99 | 95 |
|  | Estêvão | Chelsea | 97 | 73–98 | 94 |
|  | Jérémy Doku | Man City | 95 | 91–98 | 99 |
|  | Alejandro Garnacho | Chelsea | 94 | 65–98 | 79 |
|  | Mohamed Salah | Liverpool | 92 | 76–98 | 77 |
|  | David Brooks | Bournemouth | 90 | 63–98 | 90 |
|  | Jack Grealish | Everton | 88 | 54–98 | 88 |
|  | Anthony Gordon | Newcastle | 86 | 49–95 | 81 |
|  | Cody Gakpo | Liverpool | 85 | 49–91 | 55 |
|  | Callum Hudson-Odoi | Nottingham Forest | 83 | 47–96 | 74 |
| Strikers | Erling Haaland | Man City | 99 | 89–99 | 96 |
|  | Hugo Ekitiké | Liverpool | 96 | 69–99 | 68 |
|  | João Pedro | Chelsea | 93 | 53–99 | 60 |
|  | Ollie Watkins | Aston Villa | 90 | 61–99 | 82 |
|  | Valentín Castellanos | West Ham | 88 | 14–99 | 46 |
|  | Benjamin Sesko | Man Utd | 85 | 39–94 | 79 |
|  | Igor Jesus | Nottingham Forest | 82 | 39–94 | 21 |
|  | Callum Wilson | West Ham | 79 | 22–97 | 93 |
|  | Richarlison | Tottenham | 76 | 25–97 | 35 |
|  | Raúl Jiménez | Fulham | 74 | 44–94 | 4 |

Limits. OVR v2 is a descriptive rating; the weights are a design choice set before results, not estimates. Goalkeepers' goals prevented is shrunk all the way to zero in both full seasons, because its match-to-match noise is larger than the spread between keepers, so shot-stopping does not separate keepers and goalkeeper OVR rests on distribution, claiming and errors. Aerial and box defending counts actions per 90, which favours centre-backs who have more defending to do: centre-backs in dominant teams score low there (William Saliba: 24 on that area, OVR v2 35). Pools of fewer players than the small-pool rule allows (most groups in the partial 2026-27 season) get no rating.


### 7.3.1 Amendment 1 (post-hoc): context-free defending measures

Amendment 1 is post-hoc: it was written after the OVR v2 results were seen. Its reason: in OVR v2, raw per 90 volume counts in defending, aerial and pressing areas reward players whose teams spend more time defending (for example aerials and clearances for centre-backs in deep teams), the same team-context problem the change to OVR was meant to remove. One rule applies to every position group: in ball-winning, defending, aerial and box-defending, claiming and sweeping, and pressing areas, only context-free measures are used (success rates, above-expected measures per duel, and versions per thousand opponent touches), and a raw count per 90 with no context-free version used for the group is dropped. Attacking areas and all weights are unchanged. No measure is added: every context-free measure used for a group was already in OVR v2 (Table 16). The rule and its acceptance test were committed in config/ovr_v2_amendment_1.json before any amendment value was computed.


**Table 16.** Amendment 1: the measures kept and removed in each covered area (no measure added; weights unchanged).

| Position | Area | Measures used | Removed (raw per-90 counts) |
|---|---|---|---|
| Goalkeepers | claiming and sweeping | gk cross claim rate | gk claims punches p90, gk sweeper outside p90 |
| Centre-backs | ball-winning | tackles won padj, interceptions padj | recoveries p90, interceptions own half p90 |
| Centre-backs | aerial and box defending | aerial win pct, aerial above exp per duel, clearances padj, def actions own box padj | aerials won p90, aerial above exp p90, clearances own box p90, aerials own box won p90, shots blocked p90, xg blocked p90 |
| Full-backs | defending | recoveries padj | tackles won p90, interceptions p90, aerials won p90, aerial above exp p90 |
| Central midfielders | ball-winning | tackles won padj, interceptions padj, recoveries padj | recoveries mid p90, high regains p90, ball winning value p90 |
| Attacking midfielders | pressing | high regains padj | recoveries final p90 |
| Wingers | pressing | high regains padj | ball winning value p90 |
| Strikers | pressing | high regains padj | recoveries final p90 |

Acceptance rule, set before computing: a group adopts amendment 1 only if its split-half reliability is at least 0.60 and not more than 0.05 below OVR v2's for that group; otherwise the group keeps OVR v2. The decision is mechanical and per group (Table 17). OVR v2 was recomputed in the same run and matches its saved values exactly. Table 18 compares the named players and Table 19 lists the top ten of each adopting position.


**Table 17.** Amendment 1 against OVR v2 per position: split-half reliability (development seasons) and rank correlation with PAR per 90 (2025-26), with the mechanical decision.

| Position | Reliability OVR v2 | Reliability amendment 1 | PAR per 90: OVR v2 | PAR per 90: amendment 1 | Decision |
|---|---|---|---|---|---|
| Goalkeepers | 0.44 | not estimable (halves correlate -0.11) | 0.67 | 0.55 | keeps OVR v2 |
| Centre-backs | 0.83 | 0.82 | 0.74 | 0.72 | adopts amendment 1 |
| Full-backs | 0.61 | 0.79 | 0.70 | 0.61 | adopts amendment 1 |
| Central midfielders | 0.83 | 0.82 | 0.81 | 0.81 | adopts amendment 1 |
| Attacking midfielders | 0.73 | 0.74 | 0.87 | 0.87 | adopts amendment 1 |
| Wingers | 0.82 | 0.82 | 0.83 | 0.82 | adopts amendment 1 |
| Strikers | 0.50 | 0.56 | 0.32 | 0.33 | keeps OVR v2 |


**Table 18.** Named players, 2025-26: on-ball value rating (the earlier OVR), OVR v2 and amendment 1 (with its 90% range); the last column is the version the app uses for his group. Players with two clubs in the season have one row per club.

| Player | Club | Group | On-ball value rating | OVR v2 | Amendment 1 | Used |
|---|---|---|---|---|---|---|
| Saliba | Arsenal | CB | 61 | 35 | 35 (20–60) | amendment 1 |
| Gabriel | Arsenal | CB | 49 | 59 | 66 (30–86) | amendment 1 |
| van Dijk | Liverpool | CB | 78 | 85 | 91 (79–99) | amendment 1 |
| Senesi | Bournemouth | CB | 99 | 98 | 86 (77–99) | amendment 1 |
| Humphreys | Burnley | CB | 79 | 26 | 16 (3–36) | amendment 1 |
| Guéhi | Crystal Palace | CB | 94 | 84 | 82 (59–96) | amendment 1 |
| Guéhi | Man City | CB | 91 | 99 | 96 (78–99) | amendment 1 |
| Fofana | Chelsea | CB | 59 | 96 | 89 (66–99) | amendment 1 |
| Rice | Arsenal | DM/CM | 93 | 98 | 99 (95–99) | amendment 1 |
| Wharton | Crystal Palace | DM/CM | 99 | 89 | 85 (71–95) | amendment 1 |
| Haaland | Man City | ST | 96 | 99 | 99 (89–99) | OVR v2 |
| R. Jiménez | Fulham | ST | 4 | 74 | 85 (44–92) | OVR v2 |
| Igor Jesus | Nottingham Forest | ST | 21 | 82 | 79 (39–89) | OVR v2 |
| Raya | Arsenal | GK | 66 | 82 | 86 (40–99) | OVR v2 |


**Table 19.** Top ten per adopting position by amendment 1, 2025-26, with its 90% range and the player's OVR v2.

| Position | Player | Club | Amendment 1 | 90% range | OVR v2 |
|---|---|---|---|---|---|
| Centre-backs | Joachim Andersen | Fulham | 99 | 83–99 | 88 |
|  | Tosin Adarabioyo | Chelsea | 98 | 64–99 | 82 |
|  | Marc Guéhi | Man City | 96 | 78–99 | 99 |
|  | Cristian Romero | Tottenham | 95 | 67–99 | 94 |
|  | Ibrahima Konaté | Liverpool | 94 | 77–99 | 86 |
|  | Fabian Schär | Newcastle | 92 | 71–99 | 95 |
|  | Virgil van Dijk | Liverpool | 91 | 79–99 | 85 |
|  | Wesley Fofana | Chelsea | 89 | 66–99 | 96 |
|  | Emmanuel Agbadou | Wolves | 88 | 60–99 | 92 |
|  | Marcos Senesi | Bournemouth | 86 | 77–99 | 98 |
| Full-backs | Antonee Robinson | Fulham | 99 | 76–99 | 96 |
|  | Reece James | Chelsea | 98 | 63–99 | 99 |
|  | Rayan Aït-Nouri | Man City | 96 | 52–99 | 98 |
|  | Álex Jiménez | Bournemouth | 94 | 71–99 | 88 |
|  | Lewis Hall | Newcastle | 93 | 76–99 | 83 |
|  | Maxim De Cuyper | Brighton | 91 | 59–99 | 80 |
|  | Jeremie Frimpong | Liverpool | 90 | 51–99 | 63 |
|  | Pedro Porro | Tottenham | 88 | 70–98 | 91 |
|  | Diogo Dalot | Man Utd | 87 | 56–99 | 93 |
|  | Tino Livramento | Newcastle | 85 | 56–95 | 56 |
| Central midfielders | Declan Rice | Arsenal | 99 | 95–99 | 98 |
|  | Rodri | Man City | 98 | 81–99 | 99 |
|  | Curtis Jones | Liverpool | 97 | 88–99 | 94 |
|  | Elliot Anderson | Nottingham Forest | 95 | 87–99 | 97 |
|  | Youri Tielemans | Aston Villa | 94 | 73–99 | 92 |
|  | Martin Ødegaard | Arsenal | 93 | 83–95 | 95 |
|  | Lewis Cook | Bournemouth | 92 | 35–99 | 90 |
|  | Moisés Caicedo | Chelsea | 90 | 73–95 | 86 |
|  | Bruno Guimarães | Newcastle | 89 | 73–95 | 93 |
|  | Mateus Fernandes | West Ham | 88 | 70–95 | 88 |
| Attacking midfielders | Rayan Cherki | Man City | 98 | 93–99 | 98 |
|  | Florian Wirtz | Liverpool | 95 | 86–99 | 95 |
|  | Bruno Fernandes | Man Utd | 91 | 86–93 | 88 |
|  | Cole Palmer | Chelsea | 88 | 58–93 | 91 |
|  | Mikkel Damsgaard | Brentford | 84 | 41–90 | 81 |
|  | Xavi Simons | Tottenham | 81 | 31–93 | 84 |
|  | Bryan Mbeumo | Man Utd | 78 | 38–86 | 74 |
|  | Justin Kluivert | Bournemouth | 74 | 31–90 | 71 |
|  | Yéremy Pino | Crystal Palace | 71 | 31–86 | 78 |
|  | Dominik Szoboszlai | Liverpool | 67 | 38–86 | 67 |
| Wingers | Bukayo Saka | Arsenal | 99 | 98–99 | 99 |
|  | Jérémy Doku | Man City | 97 | 91–98 | 95 |
|  | Estêvão | Chelsea | 95 | 67–98 | 97 |
|  | Alejandro Garnacho | Chelsea | 94 | 67–98 | 94 |
|  | Mohamed Salah | Liverpool | 92 | 78–98 | 92 |
|  | David Brooks | Bournemouth | 90 | 63–98 | 90 |
|  | Jack Grealish | Everton | 88 | 55–98 | 88 |
|  | Anthony Gordon | Newcastle | 86 | 49–95 | 86 |
|  | Cody Gakpo | Liverpool | 85 | 51–91 | 85 |
|  | Rayan | Bournemouth | 83 | 45–95 | 81 |

Limits. Goalkeepers keep OVR v2: shot-stopping isn't included, because over one season differences between keepers are smaller than the noise; the rating covers distribution, claiming and errors, and goals prevented is shown separately with its 90% range and the label 'noisy over one season'. Strikers keep OVR v2, and the striker rating tracks overall value only loosely (rank correlation with PAR per 90 0.32); use it alongside npxG and points above replacement. With context-free defending measures William Saliba still rates 35, so his low rating is not only a volume effect. Amendment 1 is post-hoc, and its adoption was decided by a rule fixed before the amendment was computed, not by these tables.


## 7.4 Overall rating (OVR v3)

From v5 the overall rating on every page is OVR v3. OVR v2 and its amendment (above) ranked players by percentile, so half of every group sat in the bottom half of the scale and good regulars looked poor. OVR v3 is on a game scale centred on the average regular of the player's position and is built only from a short list of key measures per position (config/key_measures_v1.json). The key measures and every rule below were committed in config/ovr_v3.json before any OVR v3 value was computed, and nothing was tuned on the tables that follow (Table 20).


**Table 20.** Key measures per position (config/key_measures_v1.json); measures marked risk are flipped so that higher is better.

| Position | Key measures |
|---|---|
| Goalkeepers | goals prevented per 90, crosses claimed or punched %, sweeper actions outside the box per 90, long-pass completion above expected per 100, errors leading to a shot per 90 (risk) |
| Centre-backs | aerial win %, aerials won above expected per duel (xDuel), tackles won per 1,000 opponent touches, interceptions per 1,000 opponent touches, progressive passes per 90, times dribbled past per 90 (risk) |
| Full-backs | ball recoveries per 1,000 opponent touches, times dribbled past per 90 (risk), progressive carries per 90, crosses per 90, xA per 90, shot-creating actions per 90 |
| Central midfielders | ball recoveries per 1,000 opponent touches, tackles won per 1,000 opponent touches, progressive passes per 90, pass completion above expected per 100 (PCOE), value gained per 90, turnover cost in middle third per 90 (risk) |
| Attacking midfielders | xA per 90, shot-creating actions per 90, passes into the box per 90, npxG per 90, dribbling value per 90, turnover cost per 100 (risk) |
| Wingers | npxG per 90, xA per 90, progressive carries per 90, take-ons attempted per 90, shot-creating actions per 90, turnover cost per 100 (risk) |
| Strikers | npxG per 90, non-penalty shots per 90, touches in the opponent box per 90, aerials won above expected per duel (xDuel), high regains per 1,000 opponent touches, shot-creating actions per 90 |

The reference group is the regulars (at least 900 minutes) of the same position group and season; the partial 2026-27 season is compared with the 2025-26 regulars. For each key measure a player's z-score is his value minus the regulars' mean, divided by their standard deviation, with risk measures flipped. Each z is shrunk toward zero: z × r × m / (m + k), where r is the measure's split-half reliability, m his minutes and k = 900. Goalkeepers' goals prevented uses its own reliability pooled over seasons. The composite is the mean of the shrunk z-scores (equal weights; a missing measure is left out under amendment 1, below), rescaled so the regulars have mean zero and standard deviation one. OVR = 75 + 8 × composite, rounded and kept between 55 and 97, so 75 is the average regular of the position. A 90% range comes from resampling the player's matches. The goals line for strikers (and attacking midfielders and wingers in Analyst view) is npxG per 90 scaled to a season of 34 full matches, compared with the average regular striker.

Goalkeepers' goals prevented: pooled over 17 keepers with enough minutes in both halves, its halves correlate -0.19, so its reliability is 0.00 and it is shrunk to the average for every keeper: it is listed as a key measure but adds nothing to OVR. Table 21 checks the scale, Table 22 gives reliability and agreement with PAR per 90, Table 23 and Table 24 list the top and bottom of each position, and Table 25 compares named players with OVR v2.


**Table 21.** OVR v3 among regulars per position and season: mean and standard deviation (by construction close to the centre and the points per standard deviation in the full seasons; the partial 2026-27 season is scored against 2025-26 regulars), and the range.

| Season | Position | Regulars | Mean | SD | Lowest–highest |
|---|---|---|---|---|---|
| 2024-25 | Attacking midfielders | 26 | 75.0 | 7.9 | 61–92 |
| 2024-25 | Centre-backs | 71 | 75.0 | 8.0 | 58–93 |
| 2024-25 | Central midfielders | 72 | 75.0 | 8.0 | 55–93 |
| 2024-25 | Full-backs | 60 | 75.0 | 8.0 | 59–91 |
| 2024-25 | Goalkeepers | 26 | 75.1 | 7.9 | 61–89 |
| 2024-25 | Strikers | 29 | 75.0 | 8.0 | 62–89 |
| 2024-25 | Wingers | 57 | 75.0 | 7.9 | 60–97 |
| 2025-26 | Attacking midfielders | 29 | 75.0 | 8.0 | 64–97 |
| 2025-26 | Centre-backs | 70 | 75.0 | 8.0 | 57–95 |
| 2025-26 | Central midfielders | 77 | 75.0 | 8.0 | 58–95 |
| 2025-26 | Full-backs | 63 | 75.0 | 7.9 | 59–93 |
| 2025-26 | Goalkeepers | 25 | 75.0 | 8.1 | 64–92 |
| 2025-26 | Strikers | 36 | 74.9 | 8.0 | 59–97 |
| 2025-26 | Wingers | 55 | 74.9 | 7.5 | 61–97 |
| 2026-27 | Attacking midfielders | 5 | 75.0 | 5.5 | 69–83 |
| 2026-27 | Centre-backs | 21 | 78.6 | 8.5 | 63–94 |
| 2026-27 | Central midfielders | 9 | 71.2 | 6.3 | 62–79 |
| 2026-27 | Full-backs | 7 | 72.7 | 7.2 | 61–80 |
| 2026-27 | Goalkeepers | 17 | 74.7 | 8.6 | 60–97 |
| 2026-27 | Strikers | 5 | 76.8 | 8.5 | 66–86 |
| 2026-27 | Wingers | 4 | 73.2 | 3.2 | 71–78 |


**Table 22.** OVR v3 split-half reliability (two halves of each season's matches, stepped up) and rank correlation with PAR per 90 among 2025-26 regulars.

| Position | Units | Halves correlate | Reliability | Regulars | Spearman with PAR per 90 |
|---|---|---|---|---|---|
| Goalkeepers | 39 | 0.48 | 0.64 | 25 | 0.39 |
| Centre-backs | 88 | 0.60 | 0.75 | 70 | 0.54 |
| Full-backs | 81 | 0.67 | 0.80 | 63 | 0.36 |
| Central midfielders | 93 | 0.72 | 0.84 | 77 | 0.72 |
| Attacking midfielders | 38 | 0.75 | 0.86 | 29 | 0.59 |
| Wingers | 65 | 0.82 | 0.90 | 55 | 0.62 |
| Strikers | 36 | 0.57 | 0.72 | 36 | 0.35 |


**Table 23.** Top ten per position by OVR v3, 2025-26, with its 90% range.

| Position | Player | Club | OVR v3 | 90% range |
|---|---|---|---|---|
| Goalkeepers | Sam Johnstone | Wolves | 92 | 79–97 |
|  | José Sá | Wolves | 88 | 73–97 |
|  | David Raya | Arsenal | 86 | 76–97 |
|  | Jordan Pickford | Everton | 85 | 78–93 |
|  | Nick Pope | Newcastle | 85 | 71–97 |
|  | Guglielmo Vicario | Tottenham | 81 | 72–90 |
|  | Emiliano Martínez | Aston Villa | 81 | 70–91 |
|  | Martin Dúbravka | Burnley | 80 | 72–89 |
|  | Gianluigi Donnarumma | Man City | 78 | 66–88 |
|  | Caoimhín Kelleher | Brentford | 78 | 73–84 |
| Centre-backs | Cristian Romero | Tottenham | 95 | 84–97 |
|  | Joachim Andersen | Fulham | 90 | 84–97 |
|  | Virgil van Dijk | Liverpool | 89 | 83–95 |
|  | Ibrahima Konaté | Liverpool | 88 | 83–94 |
|  | Marc Guéhi | Man City | 87 | 80–93 |
|  | Fabian Schär | Newcastle | 86 | 78–94 |
|  | Wesley Fofana | Chelsea | 86 | 77–95 |
|  | Jan Paul van Hecke | Brighton | 85 | 79–92 |
|  | Harry Maguire | Man Utd | 85 | 79–92 |
|  | Konstantinos Mavropanos | West Ham | 85 | 78–90 |
| Full-backs | Jeremie Frimpong | Liverpool | 93 | 86–97 |
|  | Hugo Bueno | Wolves | 90 | 82–97 |
|  | Pedro Porro | Tottenham | 90 | 83–97 |
|  | Patrick Dorgu | Man Utd | 89 | 81–97 |
|  | Maxim De Cuyper | Brighton | 89 | 82–97 |
|  | Reece James | Chelsea | 87 | 80–94 |
|  | Lewis Hall | Newcastle | 85 | 79–91 |
|  | Rayan Aït-Nouri | Man City | 84 | 76–91 |
|  | Ian Maatsen | Aston Villa | 83 | 74–94 |
|  | Antonee Robinson | Fulham | 83 | 76–89 |
| Central midfielders | Curtis Jones | Liverpool | 95 | 89–97 |
|  | Elliot Anderson | Nottingham Forest | 94 | 89–97 |
|  | Rodri | Man City | 94 | 86–97 |
|  | Bruno Guimarães | Newcastle | 89 | 82–95 |
|  | Moisés Caicedo | Chelsea | 88 | 82–94 |
|  | Declan Rice | Arsenal | 87 | 82–93 |
|  | Vitaly Janelt | Brentford | 86 | 79–93 |
|  | Martin Ødegaard | Arsenal | 85 | 79–90 |
|  | Mateus Fernandes | West Ham | 85 | 80–91 |
|  | Youri Tielemans | Aston Villa | 84 | 76–93 |
| Attacking midfielders | Bruno Fernandes | Man Utd | 97 | 91–97 |
|  | Rayan Cherki | Man City | 96 | 87–97 |
|  | Florian Wirtz | Liverpool | 89 | 84–95 |
|  | Dominik Szoboszlai | Liverpool | 82 | 78–86 |
|  | Yéremy Pino | Crystal Palace | 79 | 74–84 |
|  | Eberechi Eze | Arsenal | 78 | 74–83 |
|  | Bryan Mbeumo | Man Utd | 77 | 71–83 |
|  | Morgan Gibbs-White | Nottingham Forest | 77 | 73–81 |
|  | Emile Smith Rowe | Fulham | 77 | 73–80 |
|  | Jack Hinshelwood | Brighton | 76 | 72–81 |
| Wingers | Jérémy Doku | Man City | 97 | 97–97 |
|  | Bukayo Saka | Arsenal | 91 | 85–97 |
|  | Estêvão | Chelsea | 89 | 84–94 |
|  | Alejandro Garnacho | Chelsea | 87 | 81–94 |
|  | Sávio | Man City | 84 | 79–90 |
|  | Pedro Neto | Chelsea | 83 | 80–87 |
|  | Amad Diallo | Man Utd | 83 | 78–87 |
|  | Mohamed Salah | Liverpool | 82 | 77–88 |
|  | David Brooks | Bournemouth | 82 | 75–89 |
|  | Noni Madueke | Arsenal | 82 | 76–87 |
| Strikers | Erling Haaland | Man City | 97 | 90–97 |
|  | Hugo Ekitiké | Liverpool | 92 | 83–97 |
|  | Ollie Watkins | Aston Villa | 87 | 79–95 |
|  | João Pedro | Chelsea | 83 | 75–90 |
|  | Benjamin Sesko | Man Utd | 83 | 75–93 |
|  | Georginio Rutter | Brighton | 81 | 75–91 |
|  | Tolu Arokodare | Wolves | 80 | 73–87 |
|  | Valentín Castellanos | West Ham | 80 | 69–91 |
|  | Richarlison | Tottenham | 79 | 73–87 |
|  | Viktor Gyökeres | Arsenal | 78 | 70–87 |


**Table 24.** Lowest five regulars per position by OVR v3, 2025-26, with its 90% range.

| Position | Player | Club | OVR v3 | 90% range |
|---|---|---|---|---|
| Goalkeepers | Lucas Perri | Leeds | 64 | 56–72 |
|  | Matz Sels | Nottingham Forest | 66 | 59–74 |
|  | Robin Roefs | Sunderland | 66 | 55–75 |
|  | Alphonse Areola | West Ham | 66 | 59–73 |
|  | Robert Sánchez | Chelsea | 66 | 55–78 |
| Centre-backs | Bashir Humphreys | Burnley | 57 | 55–66 |
|  | Micky van de Ven | Tottenham | 59 | 55–65 |
|  | Axel Tuanzebe | Burnley | 61 | 55–73 |
|  | Jean-Clair Todibo | West Ham | 63 | 55–72 |
|  | Josh Laurent | Burnley | 63 | 55–74 |
| Full-backs | Adam Smith | Bournemouth | 59 | 55–63 |
|  | Jake O'Brien | Everton | 61 | 58–63 |
|  | Nicolò Savona | Nottingham Forest | 63 | 56–68 |
|  | Reinildo Mandava | Sunderland | 63 | 59–67 |
|  | Vitalii Mykolenko | Everton | 63 | 59–68 |
| Central midfielders | Tomás Soucek | West Ham | 58 | 55–63 |
|  | Lesley Ugochukwu | Burnley | 59 | 55–62 |
|  | Marshall Munetsi | Wolves | 59 | 55–66 |
|  | Jordan Henderson | Brentford | 61 | 55–66 |
|  | Noah Sadiki | Sunderland | 62 | 58–67 |
| Attacking midfielders | Mateus Mané | Wolves | 64 | 60–70 |
|  | Justin Devenny | Crystal Palace | 65 | 61–69 |
|  | Josh King | Fulham | 67 | 62–71 |
|  | Brennan Johnson | Crystal Palace | 67 | 64–72 |
|  | Lucas Bergvall | Tottenham | 68 | 62–74 |
| Wingers | Kevin Schade | Brentford | 61 | 57–67 |
|  | Loum Tchaouna | Burnley | 62 | 58–65 |
|  | Randal Kolo Muani | Tottenham | 63 | 60–66 |
|  | Diego Gómez | Brighton | 64 | 60–68 |
|  | Chemsdine Talbi | Sunderland | 65 | 62–68 |
| Strikers | Hwang Hee-Chan | Wolves | 59 | 55–64 |
|  | Jørgen Strand Larsen | Wolves | 59 | 55–63 |
|  | Adam Armstrong | Wolves | 62 | 56–68 |
|  | Lyle Foster | Burnley | 63 | 56–68 |
|  | Armando Broja | Burnley | 68 | 63–73 |


**Table 25.** Named players, 2025-26: OVR v2 (the rating adopted in v4.3) and OVR v3, each with its 90% range. Players with two clubs in the season have one row per club.

| Player | Club | Group | OVR v2 (90% range) | OVR v3 (90% range) |
|---|---|---|---|---|
| Saliba | Arsenal | CB | 35 (20–60) | 69 (64–75) |
| Gabriel | Arsenal | CB | 66 (30–86) | 76 (69–83) |
| van Dijk | Liverpool | CB | 91 (79–99) | 89 (83–95) |
| Senesi | Bournemouth | CB | 86 (77–99) | 84 (76–93) |
| Guéhi | Crystal Palace | CB | 82 (59–96) | 84 (76–94) |
| Guéhi | Man City | CB | 96 (78–99) | 87 (80–93) |
| Humphreys | Burnley | CB | 16 (3–36) | 57 (55–66) |
| Rice | Arsenal | DM/CM | 99 (95–99) | 87 (82–93) |
| Wharton | Crystal Palace | DM/CM | 85 (71–95) | 83 (77–89) |
| Bruno | Man Utd | AM | 91 (86–93) | 97 (91–97) |
| Saka | Arsenal | W | 99 (98–99) | 91 (85–97) |
| Haaland | Man City | ST | 99 (89–99) | 97 (90–97) |
| Brobbey | Sunderland | ST | 18 (8–67) | 69 (62–76) |
| R. Jiménez | Fulham | ST | 74 (44–94) | 78 (70–84) |
| Raya | Arsenal | GK | 82 (52–96) | 86 (76–97) |
| Pickford | Everton | GK | 90 (80–96) | 85 (78–93) |
| Roefs | Sunderland | GK | 66 (28–92) | 66 (55–75) |


### 7.4.1 Amendment 1 (post-hoc): missing key measures are left out

Amendment 1 is post-hoc: it was written after the OVR v3 results were seen and committed in config/ovr_v3_amendment_1.json before the ratings were recomputed. OVR v3 counted a key measure with no value as the position average (a shrunk z of zero). Some regulars have no value for the aerial measures because they had fewer aerial duels than the measure's minimum denominator; the player_id join to the duel model's outputs was checked first and the duel counts equal the event data's, so the gaps are genuine. Under the amendment a missing key measure is left out: the composite is the mean over the key measures the player has, the card and the Analyst view say 'based on N of M key measures', and at least 4 key measures are needed for a rating (otherwise 'Not enough data for an overall rating'). 10 units, all with very few minutes, have no rating; 230 units are rated on fewer than all their key measures. Everything else is unchanged. Table 26 lists the regulars affected, with their OVR v3 before and after the amendment.


**Table 26.** Regulars with a missing key measure (fewer aerial duels than the minimum): key measures used, and OVR v3 before and after amendment 1, each with its 90% range.

| Player | Club | Season | Group | Key measures | Before (90% range) | After (90% range) |
|---|---|---|---|---|---|---|
| Aaron Cresswell | West Ham | 2024-25 | CB | 4 of 6 | 76 (71–81) | 76 (70–83) |
| Jack Stephens | Southampton | 2024-25 | CB | 4 of 6 | 73 (57–78) | 73 (58–80) |
| Adam Armstrong | Southampton | 2024-25 | ST | 5 of 6 | 64 (59–68) | 62 (58–67) |
| James Bree | Southampton | 2024-25 | CB | 4 of 6 | 66 (60–79) | 62 (55–79) |
| Igor Julio | Brighton | 2024-25 | CB | 4 of 6 | 69 (64–75) | 66 (60–75) |
| Victor Lindelöf | Aston Villa | 2025-26 | CB | 4 of 6 | 70 (66–84) | 68 (63–84) |
| Hwang Hee-Chan | Wolves | 2025-26 | ST | 5 of 6 | 61 (55–65) | 59 (55–64) |

Limits. OVR v3 is descriptive: the key measures, equal weights and the scale are design choices, not estimates. It is not a comparison across positions. Goalkeepers: shot-stopping isn't included in effect, because goals prevented is shrunk to the average; the rating covers distribution, claiming and errors. Strikers: the striker rating tracks overall value only loosely (rank correlation with PAR per 90 0.35); use it alongside npxG and points above replacement. The on-ball value rating (the earlier OVR) is still shown in Analyst view. Event data cannot see a defender's positioning, recovery pace or the danger he prevents before it becomes an action, so centre-backs on dominant teams (e.g. Saliba, van de Ven) can rate lower than their reputation; the 90% range and the All measures tab show the detail.


## 7.5 Risk profiles and turnover danger

Risk profiles describe gains, losses, turnovers and counters conceded per 90 against group peers (Figure 14). Turnover danger asks whether a player's turnovers lead to more opponent danger than their locations and types predict: expected danger comes from a model of the turnover's location, type, phase, game state and both teams' styles, kept only if it beats a zone-by-type baseline in every fold. For opponent shots in the rest of the possession the model won 5 of five folds and was kept; for npxG it won 3 and the baseline was used. Player-level actual-minus-expected danger is not reliable: the split-half correlation of npxG above expected per 90 is 0.051 (Spearman-Brown 0.097). It is reported as DESCRIPTIVE only.


![Figure 14](../reports/visuals/system_fit/risk_gains_vs_losses.png)

**Figure 14.** Risk profile: possession value gained against value lost per 90, outfield player-seasons. Data: pv-v1.1 rating values, development seasons.


## 7.6 Transitions after turnovers


**Table 27.** Outcomes in the ten seconds (or the opponent's possession) after a turnover: share of turnover-level variance (actual minus expected) explained by team-season and player random intercepts in a crossed mixed model, the team's share of the between-unit variance, and split-half reliability of player and team measures.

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

Table 27 shows that team and player together explain almost none of the variation after a turnover: the largest combined share for any outcome is 0.7%. Only the final-third outcome reaches moderate player reliability. Event data record on-ball actions only, so off-ball rest-defence positioning is not observed: “Event data record on-ball actions only: the defending team's shape, distances and runs without the ball (rest-defence positioning) are not observed; these measures describe what happened next on the ball.”. A plain-language sentence written before these results claimed that the team matters more than the player; it contradicted the shares and was replaced by a generated sentence (Section 4.8).


## 7.7 Promising attacks ended


**Table 28.** Promising attacks ended: split-half reliability of attacks ended per 90 for each candidate threshold of the possession's maximum P(scores), with 90% bootstrap intervals.

| Threshold | Split-half r | Lower 90% | Upper 90% |
|---|---|---|---|
| 0.03 | 0.896 | 0.879 | 0.913 |
| 0.05 | 0.781 | 0.749 | 0.815 |
| 0.08 | 0.572 | 0.527 | 0.616 |
| 0.12 | 0.328 | 0.233 | 0.424 |
| 0.2 | 0.135 | 0.040 | 0.242 |

A possession is promising when its maximum P(scores) reaches a threshold and it ends without a shot; the player whose failed action or turnover ended it is credited. The rule chose the threshold with the highest reliability (Table 28), 0.03. The count per 90 is stable, but the count above expectation is not (r 0.298), so only the former is shown in the plain view.


## 7.8 What matters for each position

Earlier versions judged every player on every metric in his group's catalogue, so a centre-back could be flagged for failed take-ons and a goalkeeper for turnovers. A table of what matters for each position was written first, from football reasoning alone (596ea9ad7727…, committed before any data were read): for every group and metric it says whether the metric is a strength, a risk, context or not relevant, and why. A data check then kept a relevant metric only if it repeats: split-half reliability (alternate matches, Spearman-Brown corrected, development seasons, players with at least 1,800 minutes) of at least 0.4. Relevant metrics below the floor are labelled noisy and shown only in the Analyst view. Goalkeepers' goals prevented is always used, as the one direct measure of shot-stopping. The spread of each metric and its rank correlation with points above replacement per 90 are reported but do not enter the rule (Table 29). Table 30 lists the risk metrics that survive the check.


**Table 29.** What matters for each position: metrics used (by role), relevant but too noisy (reliability below the floor), and not relevant, per position group.

| Group | Used | Strengths | Risks | Context | Noisy | Not relevant |
|---|---|---|---|---|---|---|
| GK | 12 | 8 | 1 | 3 | 6 | 79 |
| CB | 33 | 23 | 2 | 8 | 9 | 55 |
| FB | 31 | 18 | 2 | 11 | 4 | 62 |
| DM/CM | 31 | 20 | 3 | 8 | 6 | 60 |
| AM | 27 | 19 | 2 | 6 | 3 | 67 |
| W | 26 | 16 | 3 | 7 | 7 | 64 |
| ST | 19 | 12 | 1 | 6 | 7 | 71 |


**Table 30.** Risk metrics used per position group, with split-half reliability. Turnover cost replaces the raw turnover count.

| Group | Risk metric | Direction | Reliability |
|---|---|---|---|
| GK | Errors leading to a shot per 90 | higher is bad | 0.48 |
| CB | Times dribbled past per 90 | higher is bad | 0.51 |
| CB | Turnover cost in own third per 90 | higher is bad | 0.46 |
| FB | Times dribbled past per 90 | higher is bad | 0.71 |
| FB | Turnover cost in own half per 90 | higher is bad | 0.67 |
| DM/CM | Times dribbled past per 90 | higher is bad | 0.68 |
| DM/CM | Turnover cost in own third per 90 | higher is bad | 0.52 |
| DM/CM | Turnover cost in middle third per 90 | higher is bad | 0.82 |
| AM | Turnover cost per 90 | higher is bad | 0.87 |
| AM | Turnover cost per 100 touches | higher is bad | 0.94 |
| W | Turnover cost per 90 | higher is bad | 0.84 |
| W | Turnover cost per 100 touches | higher is bad | 0.88 |
| W | Promising attacks ended vs expected per 90 | higher is bad | 0.56 |
| ST | Promising attacks ended vs expected per 90 | higher is bad | 0.51 |

Centre-back defending value (possession value from defensive actions) has split-half reliability 0.23: at season level it is mostly noise, so it is not used to rank centre-backs; their passing value repeats (0.82).


### 7.8.1 Turnover cost

Turnover cost is the danger a player's lost balls hand the opponent: the sum over his turnovers of the expected non-penalty xG the opponent creates in the following possession, taken from the kept turnover-danger expectation (Section 7.5), per 90 and per 100 touches, and split by zone (own third, middle third, own half). It ranks players differently from the raw count: the Spearman correlation between turnover cost per 90 and turnovers per 90 is 0.754 over 696 development player-seasons (within groups from 0.71 for wingers to 0.91 for strikers). The turnover table covers outfield players only, so goalkeepers have no turnover cost.


### 7.8.2 Where the matrix is used

Panels, risk profiles, the plain-language summaries, the 'Watch out for' line, game-card attributes, stories and Transfer Room tags use only the used metrics of a player's group. Game-card attributes are the four used strengths with the highest reliability (Table 31). 545 of 764 plain-language summaries changed; a typical change replaces 'loses the ball often' with where his lost balls are costly.


**Table 31.** Game-card attributes per position group (four used strengths, highest reliability first).

| Group | Attributes |
|---|---|
| GK | Passes into the final third per 90; Progressive passes per 90; Crosses claimed or punched per 90; Long-pass PCOE per 100 long passes |
| CB | pv-v1.1 passing value per 90; Passes into the final third per 90; Progressive passes per 90; Ball recoveries per 90 |
| FB | pv-v1.1 passing value per 90; Value gained per 90; Progressive passes per 90; Shot-creating actions per 90 |
| DM/CM | Value gained per 90; Progressive passes per 90; pv-v1.1 passing value per 90; Passes into the final third per 90 |
| AM | Value gained per 90; Passes into the box per 90; pv-v1.1 passing value per 90; xA per 90 (xg-v1.2, non-penalty) |
| W | Value gained per 90; pv-v1.1 carrying value per 90; xA per 90 (xg-v1.2, non-penalty); Shot-creating actions per 90 |
| ST | Value gained per 90; Aerials won per 90; npxG per 90; Shot-creating actions per 90 |


# 8 System fit


## 8.1 System fit v1: role-by-style interactions

Let y_pm be the outcome of player p in match m (rating value per 90 and five secondary outcomes), r(p) his role, d_p his depth (distance from the role centroid), s_km the leave-player-out in-match value of his team's style axis k, and x_pm the covariates (home, opponent's pre-match style, game state). Three nested mixed models with player random intercepts u_p were registered (Equation 7):


$$ M_0: y_{pm}=\alpha_{r(p)}+\delta d_p+\beta^\top\mathbf{x}_{pm}+u_p+\varepsilon_{pm};\; M_1: +\sum_k\theta_{r(p)k}s_{km};\; M_2: +\sum_k v_{pk}s_{km} \qquad (7) $$

M1 adds role-specific slopes θ on own-team style; M2 adds player-specific random slopes v. By the keep rule M1 must beat M0, and M2 must beat M1, in every fold.


**Table 32.** System fit v1: model kept by the keep rule for each outcome, whether M1 beat M0 in all folds, and the mean fold RMSE of M0 and M1.

| Outcome | Kept | M1 beats M0 in all folds | M0 mean RMSE | M1 mean RMSE |
|---|---|---|---|---|
| y1_rating_p90 | M0 | False | 0.1921 | 0.1923 |
| y2_pass_p90 | M0 | False | 0.1108 | 0.1108 |
| y3_carry_p90 | M0 | False | 0.0679 | 0.0680 |
| y4_pcoe_p100 | M0 | False | 6.7939 | 6.7893 |
| y5_npxg_xa_p90 | M0 | False | 0.2292 | 0.2292 |
| y6_def_adj_p90 | M0 | False | 3.6707 | 3.6761 |

M0 was kept for every outcome (Table 32), so the registered verdict is FAILURE. An identification check refitted M1 with own-team style replaced by its opponent-induced component: of 45 role-by-axis terms, 21 kept their sign; 3 intervals in the main fit and 1 in the opponent-induced fit excluded zero, about what chance produces across this many terms, so the check gives no consistent role-by-style pattern.


## 8.2 The mover test


**Table 33.** Pre-registered mover test (primary outcome: rating value per 90 after the move): RMSE of each forecast with 95% bootstrap intervals. B1 = pre-move value, B2 = new team's role average, B3 = the best of the registered shrinkage baselines.

| Method | RMSE | Lower 95% | Upper 95% |
|---|---|---|---|
| M0 (kept) | 0.0615 | 0.0477 | 0.0762 |
| B1 | 0.0744 | 0.0577 | 0.0911 |
| B2 | 0.0836 | 0.0641 | 0.1046 |
| B3 | 0.0687 | 0.0540 | 0.0857 |

Players who changed club between consecutive seasons with enough minutes on both sides (n = 52) were forecast from their pre-move data by the kept model M0, which has no team terms, and by three baselines (Table 33, Figure 15). M0 had the lowest RMSE of every method; the registered success condition required the 95% interval of its difference to the best baseline to lie below zero. The difference was -0.0072 with interval [-0.0148, 0.0007], so the verdict is FAILURE. For the secondary outcomes M0 also had the lowest pooled RMSE except for carries, where the B3 baseline was lower (Appendix C). The exploratory M1 forecast was worse than M0 (difference +0.0031, interval [-0.0002, +0.0064]).


![Figure 15](../reports/visuals/movers/mover_rmse_by_method.png)

**Figure 15.** Mover test: RMSE of post-move value forecasts by method with bootstrap intervals. Data: per-mover forecasts and outcomes (pre-registered test).

**Variance diagnostic.** Across movers the actual post-move values have a standard deviation of 0.0799, the M0 forecasts 0.0475: shrinkage compresses the forecasts to 59% of the actual spread, so errors are dominated by the movers whose value changed most. Table 34 lists the largest misses.


**Table 34.** Largest absolute M0 forecast errors in the mover test (rating value per 90).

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


**Table 35.** First-stage strength of the instruments (cluster-robust Wald statistic divided by the number of instruments) for the pooled axis terms. own1 / own2 = the team's in-match axis 1 / axis 2.

| Endogenous term | Axis-1 instruments F | Axis-2 instruments F |
|---|---|---|
| own1 | 7.96 | 1.24 |
| own2 | 0.59 | 1.35 |

The registered strength rule was “first stage of the pooled axis-k term (the axis-k main endogenous term, which is the role-1 slope's regressor): cluster-robust (by match) Wald statistic of the 8 axis-k instruments (b_k and b_k x role) divided by 8 = F. F >= 10 = STRONG; otherwise the axis is reported as WEAK and no causal claim is made for it. The same F is reported for every first stage (descriptive)”. Neither pooled axis term reached it with its own instruments (Table 35, Figure 16), so the verdict is NOT TESTABLE (both axes WEAK) (Staiger and Stock, 1997). **Design B** (event study): around 15 mid-season manager changes (159 players), the change in player output was compared with a placebo distribution of breakpoints in teams without a change (Table 36).


![Figure 16](../reports/visuals/system_fit_v2/first_stage_strength.png)

**Figure 16.** First stage: team in-match style against the opponent's pre-match induced effect on that axis, with the strength statistic. Data: development player-matches.


**Table 36.** Manager-change event study: estimated change in each outcome per unit change of the team's style on axis 1 or on axis 2 (ds1, ds2) against the 2.5th and 97.5th percentiles of placebo estimates.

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


**Table 37.** System-fit designs, the question each answers and its recorded verdict.

| Design | Verdict | Question |
|---|---|---|
| System fit v1 (pre-registered) | FAILURE | Do role-by-style terms improve forecasts of player output? |
| Mover test (pre-registered) | FAILURE | Does the no-system forecast beat baselines for movers? |
| System fit v2: IV design (pre-registered) | NOT TESTABLE | Does instrumented team style change player output? |
| System fit v2: manager-change event study (pre-registered, secondary) | FAILURE | Do manager changes shift player output beyond placebo? |
| System fit v3 H-A: profile follows the new system | SUCCESS | Does a profile move toward the new team? |
| System fit v3 H-B: mismatch costs value | SUCCESS | Does mismatch with the new team cost value? |
| System fit v3 robustness | EXPLORATORY | Are H-A and H-B about the new team? |

Table 37 brings the designs together. Four designs aimed at a system effect on value found none; the two that succeeded on profiles were explained, in exploratory checks, by the role norm and by unusualness rather than by the new team. Within the precision available, quality travels and the system does not measurably change it.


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

Table 38 gives the replacement levels per group.


**Table 38.** Replacement levels (PAR v2): fringe players per group, their raw rate, the group mean and the shrunk replacement level, value per 90.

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


**Table 39.** Retro check of the 2024-25 diamonds list (built with 2024-25 data only): share of players in the top 20% of their position by value per 90 in 2025-26 among those with at least 900 minutes, diamonds against other eligible players, with the Newcombe 95% interval of the difference.

| List rule | Diamonds in top group | Diamonds n | Others in top group | Others n | Difference | Lower 95% | Upper 95% |
|---|---|---|---|---|---|---|---|
| v1 rule (outside the season's top six) | 6 | 21 | 0 | 10 | +0.286 | -0.029 | +0.500 |
| v2 rule (outside the big six) | 5 | 20 | 0 | 4 | +0.250 | -0.259 | +0.469 |

Diamonds are players aged 24 or under outside the leading clubs, ranked by forecast PAR per 38 from the mover-test M0 model (356 players with at least 900 minutes in 2025-26; 66 eligible under the v1 rule). The retro check (Table 39) is positive under both rules but its interval includes zero: an early sign, not proven (EXPLORATORY). Figure 22 shows the 2025-26 list.


![Figure 22](../reports/visuals/par/diamonds_cards_2025-26.png)

**Figure 22.** Diamonds 2025-26 as game-style cards: on-ball value rating (the earlier OVR), forecast PAR per 38, risk tags and the role they play like. Data: PAR v1 diamonds list.


## 9.7 Club-specific transfer value

The simulator's forecast per 90 is the same at every club, because no system-fit design found that a player's value depends on the team. What can differ between clubs is how much he would play, whose minutes he would take, and how many points a goal is worth to that club. The rules (814e26bc32c6…) were committed before anything was computed; one labelled amendment (5747a1a3a1ab…) followed the first run (Section 9.7.4). The value is DESCRIPTIVE: derived from the models, not yet checked as a forecast of points.


### 9.7.1 Squad depth and expected minutes

A group's slot count is the minutes-weighted average number of its players on the pitch: eleven times its share of all minutes, over the development seasons (Table 40; the seven add up to 11.0). One club's slots are computed the same way from that club's own minutes. A player's minutes share is his minutes divided by the club's minutes in his group, so the shares within one club-season group add up to one. Available minutes over a season are the club's slots times 38 matches times L = 99.9 on-pitch minutes per match (stoppage time included) (Equation 12).


**Table 40.** Slots per position group: the minutes-weighted average number of players of the group on the pitch, development seasons.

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

The minutes model was trained on the 297 players who stayed at the same club (17 clubs) from 2024-25 to 2025-26. It predicts the next-season share from his rank in the club's group (by value per 90 shrunk toward the group-season mean with 900 pseudo-minutes), the club's slot count for the group, the number of players in it, his age and his prior share. A gradient-boosted model was compared with a baseline (a linear fit on the prior share alone) in club-grouped five-fold cross-validation. The keep rule required it to beat the baseline in every fold; it did so in 2 (Table 41), so the baseline is used (mean absolute error 0.114 against 0.116). Intervals come from the out-of-fold residuals (the lower and upper twentieth: -0.211 and +0.248 of the group's minutes).


**Table 41.** Minutes model: club-grouped five-fold cross-validation, mean absolute error of the next-season minutes share. The candidate (HistGradientBoosting) had to beat the baseline (prior share alone) in all folds to be kept.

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

The match-level Poisson model of Section 9.1 gives each team-season's expected points over its fixtures and how much one more goal of expected difference adds. Each club's factor f is its marginal value divided by the league mean (0.627). A bootstrap of matches (200 refits) gives its standard error, and the factor is shrunk toward one with weight τ²/(τ² + se²), τ² = 0.0041 (Equation 14). Club points per goal = b × f* (Table 42, Figure 23). The marginal values reproduce the PAR sensitivity model exactly (largest difference 0.0). Clubs with no development season use b.


$$ f^{*}_c=1+w_c(f_c-1),\quad w_c=\frac{\tau^2}{\tau^2+se_c^2} \qquad (14) $$


**Table 42.** Club points per goal of difference (2026-27 clubs): the development season used, the Poisson factor f, the shrinkage weight w and the shrunk points per goal with its 90% interval (bootstrap of matches and the sampling error of b).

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

Table 43 and Figure 25 show the club value of Bruno Fernandes, Declan Rice and Adam Wharton at every 2026-27 club: role label, expected minutes and points added a season with the 90% interval. At a player's current club the value is zero by definition.


**Table 43.** Club value at every 2026-27 club: role label, expected minutes a season and extra league points with the 90% interval (amendment 1). Zero at the current club, or where he would outrank nobody in his group.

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


### 9.7.6 Post-hoc amendment 2: primary-group depth charts and rotation minutes

This amendment was written after the results above were seen (cde740f2bcce…) and is labelled post-hoc amendment throughout. Three problems motivated it. First, depth charts placed a squad member in every group he had a row in, so a player could block minutes in a position he rarely plays; each player now sits only in his primary group (the group of his most-minutes row in his latest season with at least 900 minutes, otherwise his latest season). This removed 59 squad entries; for example Martin Ødegaard moved from AM to DM/CM. The full list is in data/club_value/amendment2/depth_chart_removals.csv. Crystal Palace's Timber is Quinten Timber, a central midfielder; the Arsenal defender is a different player and is not in Palace's squad. Second, a player who outranked nobody was given no minutes; he now takes minutes from lower-ranked players first and the remainder in rotation from those above him, in proportion to their minutes, so no evaluated player gets zero (0 such rows). Third, a club that has no player in a group (a formation gap) cannot be valued for that group: those rows are labelled, excluded from rankings and from 'Where to strengthen'. The results of the registered rule and of amendment 1 are kept unchanged alongside. Table 45, Table 46 and Table 47 show the amended club values of Bruno Fernandes, Declan Rice and Adam Wharton.


**Table 44.** Mover minutes check (post-hoc amendment, previously used sample, 52 movers): mean absolute error of the predicted share of the group's minutes, difference from 'same share as before' (0.186) and paired bootstrap 95% interval.

| Rule | MAE | Difference | 95% interval |
|---|---|---|---|
| Registered | 0.261 | +0.075 | +0.023 to +0.133 |
| Amendment 1 | 0.270 | +0.084 | +0.031 to +0.142 |
| Amendment 2 (post-hoc) | 0.169 | -0.017 | -0.048 to +0.015 |

With amendment 2 the minutes rule is no longer worse than assuming no change, but the improvement is not distinguishable from zero (Table 44); the sample was used to design the amendment, so this is not a test. Formation gaps in the 2026-27 squads: Crystal Palace (W); Hull (AM); Ipswich (AM); Leeds (W); Newcastle (AM); Nottingham Forest (W) (250 player-club rows).


**Table 45.** Bruno Fernandes: club value at every 2026-27 club under post-hoc amendment 2: label, expected minutes a season (actual pace at his current club), extra league points with the 90% interval, and whose minutes he takes.

| Club | Label | Minutes | Points (90% interval) | Takes minutes from |
|---|---|---|---|---|
| Arsenal | starter | 2,621 | 6.9 (4.5 to 9.5) | Eberechi Eze |
| Aston Villa | starter | 2,635 | 4.5 (2.8 to 6.5) | Ross Barkley, Ibrahim Mbaye |
| Bournemouth | starter | 2,482 | 4.2 (2.8 to 5.2) | Justin Kluivert, Junior Kroupi, Alex Tóth |
| Brentford | starter | 2,579 | 1.8 (0.5 to 2.8) | Mikkel Damsgaard, Fábio Carvalho |
| Brighton | starter | 2,818 | 6.0 (3.6 to 8.8) | Jack Hinshelwood, Malick Yalcouyé, Ibrahim Osman, Matt O'Riley |
| Chelsea | starter | 2,996 | 5.2 (2.0 to 7.5) | Morgan Rogers |
| Coventry | starter | 2,721 | 4.7 (3.1 to 6.9) | Ephron Mason-Clark, Jack Rudoni, Kaine Kesler-Hayden |
| Crystal Palace | starter | 3,235 | 5.4 (2.3 to 8.0) | Daichi Kamada, Zavier Gozo |
| Everton | starter | 2,670 | 5.1 (3.1 to 7.3) | Kiernan Dewsbury-Hall, Brennan Johnson, Charly Alcaraz |
| Fulham | starter | 2,616 | 5.1 (3.4 to 7.4) | Josh King, Emile Smith Rowe |
| Hull | formation gap | – | – | – |
| Ipswich | formation gap | – | – | – |
| Leeds | starter | 3,212 | 6.8 (2.6 to 9.0) | Daniel James |
| Liverpool | starter | 2,614 | 3.6 (2.2 to 5.4) | Dominik Szoboszlai, Florian Wirtz |
| Man City | starter | 2,336 | 2.1 (0.9 to 3.1) | Rayan Cherki |
| Man Utd | current club | 3,397 | – | – |
| Newcastle | formation gap | – | – | – |
| Nottingham Forest | starter | 2,943 | 7.1 (3.1 to 10.2) | Morgan Gibbs-White |
| Sunderland | starter | 2,652 | 5.3 (3.5 to 7.6) | Enzo Le Fée, Habib Diarra |
| Tottenham | starter | 2,726 | 5.8 (4.0 to 8.2) | Lucas Bergvall |


**Table 46.** Declan Rice: club value at every 2026-27 club under post-hoc amendment 2: label, expected minutes a season (actual pace at his current club), extra league points with the 90% interval, and whose minutes he takes.

| Club | Label | Minutes | Points (90% interval) | Takes minutes from |
|---|---|---|---|---|
| Arsenal | current club | 3,437 | – | – |
| Aston Villa | starter | 3,049 | 3.2 (1.2 to 4.9) | João Gomes, Boubacar Kamara, Lamare Bogarde |
| Bournemouth | starter | 3,093 | 3.5 (1.5 to 5.5) | Tyler Adams, Alex Scott |
| Brentford | starter | 3,035 | 2.2 (0.7 to 4.1) | Vitaly Janelt, Yehor Yarmoliuk |
| Brighton | starter | 2,842 | 3.1 (1.4 to 4.6) | Yasin Ayari, Chema Andrés |
| Chelsea | starter | 3,029 | 1.8 (0.2 to 3.2) | Moisés Caicedo, Jordan Henderson, Emmanuel Emegha |
| Coventry | starter | 3,101 | 3.8 (1.3 to 5.6) | Caleb Yirenkyi, Matt Grimes |
| Crystal Palace | starter | 2,868 | 1.8 (-0.1 to 2.7) | Quinten Timber, Jefferson Lerma, Will Hughes, Adam Wharton |
| Everton | starter | 3,047 | 3.2 (1.1 to 5.1) | Harrison Armstrong |
| Fulham | starter | 2,956 | 2.6 (0.7 to 4.0) | Sander Berge, Shea Charles, Hugo Larsson, Tom Cairney, Manuel Ángel |
| Hull | starter | 3,118 | 3.5 (1.1 to 5.5) | Regan Slater |
| Ipswich | starter | 2,998 | 3.8 (1.8 to 5.5) | Florentino, Sasa Lukic |
| Leeds | starter | 2,915 | 2.8 (1.2 to 4.7) | Anton Stach, Ao Tanaka, Sean Longstaff, Ilia Gruev |
| Liverpool | starter | 3,075 | 2.7 (1.1 to 4.2) | Alexis Mac Allister |
| Man City | starter | 2,980 | 1.3 (-0.1 to 2.6) | Phil Foden, Elliot Anderson, Ayyoub Bouaddi, Kaden Braithwaite |
| Man Utd | starter | 3,051 | 2.6 (0.8 to 4.2) | Andrey Santos, Carlos Baleba, Kobbie Mainoo |
| Newcastle | starter | 3,057 | 3.5 (1.1 to 5.4) | Joe Willock, Joelinton, Jacob Ramsey |
| Nottingham Forest | starter | 3,056 | 2.3 (0.9 to 3.6) | James McAtee, Ibrahim Sangaré, Ryan Yates, Nicolás Domínguez |
| Sunderland | starter | 3,019 | 4.1 (0.6 to 6.1) | Noah Sadiki |
| Tottenham | starter | 2,877 | 3.8 (1.6 to 5.4) | Archie Gray, Rodrigo Bentancur, James Maddison, Conor Gallagher |


**Table 47.** Adam Wharton: club value at every 2026-27 club under post-hoc amendment 2: label, expected minutes a season (actual pace at his current club), extra league points with the 90% interval, and whose minutes he takes.

| Club | Label | Minutes | Points (90% interval) | Takes minutes from |
|---|---|---|---|---|
| Arsenal | starter | 2,682 | 2.7 (0.8 to 4.1) | Declan Rice, Mikel Merino, Martín Zubimendi |
| Aston Villa | starter | 2,630 | 4.7 (1.8 to 7.3) | João Gomes, Boubacar Kamara, Lamare Bogarde |
| Bournemouth | starter | 2,674 | 4.8 (1.7 to 7.7) | Tyler Adams |
| Brentford | starter | 2,616 | 3.7 (1.3 to 6.0) | Yehor Yarmoliuk, Vitaly Janelt |
| Brighton | starter | 2,423 | 4.5 (2.2 to 6.7) | Yasin Ayari, Chema Andrés |
| Chelsea | starter | 2,610 | 3.3 (1.0 to 5.4) | Moisés Caicedo, Jordan Henderson, Emmanuel Emegha |
| Coventry | starter | 2,682 | 5.2 (1.6 to 8.3) | Caleb Yirenkyi |
| Crystal Palace | current club | 2,799 | – | – |
| Everton | starter | 2,628 | 4.5 (1.7 to 7.6) | Harrison Armstrong |
| Fulham | starter | 2,537 | 4.2 (2.2 to 6.4) | Sander Berge, Hugo Larsson, Tom Cairney, Manuel Ángel |
| Hull | starter | 2,699 | 4.8 (1.4 to 8.1) | Regan Slater |
| Ipswich | starter | 2,579 | 5.0 (2.0 to 7.5) | Florentino, Sasa Lukic |
| Leeds | starter | 2,496 | 4.1 (1.7 to 6.4) | Anton Stach, Sean Longstaff, Ao Tanaka, Ilia Gruev |
| Liverpool | starter | 2,656 | 4.1 (0.8 to 6.8) | Alexis Mac Allister |
| Man City | starter | 2,561 | 2.9 (1.2 to 4.6) | Phil Foden, Ayyoub Bouaddi, Elliot Anderson, Kaden Braithwaite |
| Man Utd | starter | 2,632 | 4.0 (1.7 to 6.8) | Andrey Santos, Carlos Baleba, Kobbie Mainoo |
| Newcastle | starter | 2,638 | 4.8 (1.7 to 7.2) | Joe Willock, Joelinton, Jacob Ramsey |
| Nottingham Forest | starter | 2,637 | 3.9 (1.5 to 6.3) | James McAtee, Ibrahim Sangaré, Ryan Yates, Nicolás Domínguez |
| Sunderland | starter | 2,600 | 5.4 (1.6 to 8.7) | Noah Sadiki |
| Tottenham | starter | 2,458 | 4.9 (2.3 to 7.9) | Archie Gray, Rodrigo Bentancur, James Maddison |


### 9.7.7 Limitations

- Injuries and availability enter only through the prior minutes share.
- Managers' choices are not modelled; the depth chart is a ranking by forecast value.
- Formation and position changes are not modelled: every player is slotted into his primary group; a club with no player in a group (a formation gap) is not valued for it. Six clubs are excluded for formation gaps (Crystal Palace, Leeds, Nottingham Forest: no winger; Hull, Ipswich, Newcastle: no attacking midfielder).
- Incumbents' values are fixed point estimates; the 2026-27 squads cover the first ten rounds only.
- The registered rule did worse than 'same share as before' for past movers (Section 9.7.4); post-hoc amendment 2 was designed on the same movers (Section 9.7.6), and club value has not been checked against points.


### 9.7.8 Market data: values, contracts and wages

Hidden gems are chosen on performance only. Prices, contracts and wages are entered by hand into a template of 291 players (Table 48); nothing is downloaded. The template lists every hidden-gem-eligible player of 2025-26, the leading players by PAR v2 and the top two of every position group at every club. A checker (src/market_check.py) validates a filled copy without changing it: identifiers, positive numbers, currencies, valid dates, no value date in the future, contract expiry after the value date, and a source for every value. The bargain rules (402856845837…) were committed before any market data existed. Value for money is forecast PAR per 38 matches per £10m of market value (at a given club, club value per £10m). Players in the top quarter for value for money and valued at no more than £40m are Bargains. Players in the bottom quarter, or valued above £80m, are Premium. Players with a forecast at or below zero are 'not recommended on performance'. Contracts with at most 18 months left are flagged as expiring. Under the registered rule wages were cost context only. A later user setting (App v3.3, outside the rules hash) makes the default ranking points per £10m of total cost: estimated value plus a full year of the estimated gross weekly wage, with the same quartile tiers on that figure and the price limits still on the fee; a missing wage ranks on the fee alone, and an 'Include wages' switch returns to the registered fee-only ranking. Euro values are converted at a fixed rate the user sets with its date; scoring refuses to run until it is set. The list is DESCRIPTIVE.


**Table 48.** Market-value template: players per priority (one: hidden-gem-eligible in 2025-26; two: leading players by PAR v2 not already listed; three: the current top two per position group at every club, not already listed).

| Priority | Players |
|---|---|
| 1 | 61 |
| 2 | 43 |
| 3 | 187 |
| All | 291 |

Limitations and terms of use. Market values are estimates published by third parties at a date; they lag transfers and differ between sources, and wages are rarely public, so they are labelled estimates. Values are entered manually, each one shown with its source and date and quoted individually with credit; the table is not republished in bulk. Until values are entered the app shows 'price not entered'.


# 10 Game state and team style

Teams do not play the same way at every score. A side that is losing pushes up and shoots more; a side that is winning drops off and lets the opponent have the ball. Season averages mix these phases in different proportions for different teams, so part of what looks like style, or strength, is simply where the scoreline put a team. This chapter reconstructs the score for every event, measures how teams change by game state, groups teams into style clusters, describes the manager changes, and tests (once, as registered) whether score-adjusted team ratings predict better than raw ones. Nothing here changes PAR, OVR, club value, bargains, cards, summaries or any frozen output; all outputs are new files under data/game_state/ and data/teams_v4/. The rules (13c20a40a3d9…) and the test (91deab3bab6e…) were committed before any result was computed. v4.1 adds three robustness rules written after the v4 results and labelled post-hoc (828bb4ce4673…): a finding is stated only if a second, simpler method agrees; the player list is corrected for the number of players tested; and manager-change ranges are recomputed with a block bootstrap that includes the ratings' own uncertainty.


## 10.1 Method

For every event the score before it, each side's players on the pitch and the minute bucket are recorded from both teams' points of view. Goals change the score at the event that scores them; own goals are credited to the other side (86 own goals). Straight reds and second yellows reduce a side by one player, counted once per player (115 counted; 6 cards with no player recorded, where the team's players all keep appearing, are treated as staff or bench dismissals and not counted). Each match's elapsed time is cut into segments at goals, counted dismissals and the minute-bucket edges (three per half, the last of each including stoppage time). Five states are kept: leading by two or more, leading by one, drawing, trailing by one and trailing by two or more; displays use three (leading, drawing, trailing). Team behaviour is then summed per team, match and cell (state × minute bucket × man advantage) from the existing event components: shots and non-penalty xG (xg-v1.2), possession and passing shares, pressing (PPDA, press height), block height, directness, pass length, crosses and possession value (pv-v1.2). Penalties carry a fixed xG of 0.834 and are shown only in the xG-including-penalties rows. 888 cells with zero elapsed time were dropped after checking that they hold no activity.


## 10.2 Validation

The reconstructed final score matches the recorded result in 860 of 860 matches. Five matches were checked by hand minute by minute against their goal and card events (an own goal, a straight red, a second yellow, two stoppage-time goals, and a 2026-27 match from rounds one to ten); `tests/test_v4.py` repeats the check at the midpoint of every elapsed minute. Minutes are symmetric by construction: the league spends 18.6% of team-minutes leading by one and the same share trailing by one, 8.7% two or more ahead (and behind) and 45.3% level (171,885 team-minutes in all). No 2026-27 match after round ten is used.


## 10.3 How the league plays by state


**Table 49.** League behaviour by display state, all seasons (per 90 minutes of team time in the state). npxG excludes penalties; block height is metres from the team's own goal.

| State | Share of minutes | Shots | npxG | npxG per shot | npxG conceded | Possession | Block height (m) | Directness | PPDA |
|---|---|---|---|---|---|---|---|---|---|
| Leading | 27.4% | 10.46 | 1.166 | 0.111 | 1.153 | 45.7% | 28.9 | 0.146 | 14.7 |
| Drawing | 45.3% | 11.73 | 1.162 | 0.099 | 1.162 | 50.0% | 30.9 | 0.135 | 14.2 |
| Trailing | 27.4% | 12.06 | 1.153 | 0.096 | 1.166 | 54.3% | 32.8 | 0.139 | 12.6 |

Table 49 shows the raw picture. A trailing side shoots more (12.06 against 11.73 per 90 when level) but from worse positions (0.096 npxG per shot against 0.099), so its npxG barely moves. Raw state averages are confounded, though: the teams that spend most time trailing are the weaker ones.


## 10.4 Within-team change by state

To compare each team with itself, every metric is regressed on state with team-season fixed effects, minute bucket, home, man advantage and opponent strength, weighted by minutes (per-shot metrics by shots), on 13,880 team × match × cell rows from 60 team-seasons. Intervals come from 1,000 resamples of whole matches. Table 50 puts shots and npxG side by side, as percentages of the team's own drawing level.


**Table 50.** Within-team change relative to drawing (% of the team's drawing level, 90% range from a match bootstrap), with the v4.1 label from the robust-only rule (Table 51). Controls: minute bucket, home, man advantage, opponent strength; team-season fixed effects.

| Metric | Trailing | Label | Leading | Label |
|---|---|---|---|---|
| Shots per 90 | +8.2% (+4.9 to +11.5) | depends on method | -31.5% (-35.3 to -28.7) | robust |
| npxG per 90 | +5.6% (+0.8 to +10.6) | depends on method | -21.5% (-26.9 to -17.3) | robust |
| npxG per shot | -2.2% (-5.5 to +0.8) | no clear effect | +11.6% (+7.6 to +14.7) | robust |
| npxG conceded per 90 | -21.5% (-27.2 to -17.4) | robust | +5.9% (+1.1 to +11.0) | depends on method |
| Possession share | +17.3% (+16.3 to +18.5) | robust | -19.4% (-20.4 to -18.4) | robust |
| Block height | +13.9% (+12.5 to +15.4) | robust | -8.2% (-9.6 to -6.7) | robust |
| PPDA | -10.6% (-13.8 to -7.5) | depends on method | +19.9% (+16.6 to +23.0) | robust |
| Directness | -30.2% (-33.7 to -26.8) | robust | +8.5% (+4.3 to +12.4) | depends on method |
| Crosses per 90 | +28.2% (+25.0 to +31.4) | robust | -53.3% (-56.2 to -50.4) | robust |

Only effects that two methods agree on are stated as findings (the robust-only rule below). When leading, a team's shots fall by 31.5% and its npxG by 21.5%, but each shot is better (+11.6%): leading teams shoot less, from better positions. They have less of the ball (-19.4%), their block drops (-2.7 m) and they cross far less (-53.3%). When trailing, a team has more of the ball (+17.3%), holds a higher block (+13.9%) and concedes fewer shots (-31.3%) and less npxG (-21.5%). The rise in a trailing team's shots (+8.2%) and npxG (+5.6%) appears in the regression but not in the simple check, so it depends on method and is not stated as a finding; the same holds for the rise in npxG conceded when leading.

**Robust-only rule (post-hoc, v4.1).** Every effect is also estimated by a simpler method: each team is compared with itself within the same minute bucket, with no other controls (state minus drawing, ratio of pooled sums, weighted by the smaller of the two minute totals), with its own 90% range from 1,000 resamples of whole matches. An effect is **robust** if both 90% intervals exclude zero with the same sign, **depends on method** if only one does or they disagree in sign, and **no clear effect** if neither does. Of 38 effects (19 measures, leading and trailing), 23 are robust, 12 depend on method and 3 show no clear effect (Table 51). The leading effects on shots, npxG, chance quality, possession and block height are robust; the trailing effects on shots and npxG depend on method. Removing the opponent-strength, home and man-advantage terms from the regression brings the trailing shot effect close to the simple check: teams tend to trail against stronger opponents, who allow fewer shots, so the rise exists only after adjusting for who the opponent is.


**Table 51.** Robust-only rule (v4.1, post-hoc): each effect (change vs drawing, in the measure's own unit per 90 or as a share) by the within-team regression and by the simple same-team, same-minute check, each with a 90% bootstrap range, and the resulting label.

| Measure | State | Regression (90% range) | Simple check (90% range) | Label |
|---|---|---|---|---|
| Shots per 90 (excl. penalties) | Leading | -3.680 (-4.121 to -3.354) | -2.773 (-3.307 to -2.402) | robust |
| Shots per 90 (excl. penalties) | Trailing | +0.960 (+0.571 to +1.342) | -0.105 (-0.509 to +0.399) | depends on method |
| npxG per 90 | Leading | -0.247 (-0.310 to -0.199) | -0.167 (-0.249 to -0.122) | robust |
| npxG per 90 | Trailing | +0.065 (+0.009 to +0.122) | -0.043 (-0.103 to +0.027) | depends on method |
| npxG per shot (chance quality) | Leading | +0.011 (+0.008 to +0.014) | +0.010 (+0.006 to +0.014) | robust |
| npxG per shot (chance quality) | Trailing | -0.002 (-0.005 to +0.001) | -0.002 (-0.005 to +0.002) | no clear effect |
| npxG conceded per 90 | Leading | +0.068 (+0.012 to +0.127) | -0.045 (-0.107 to +0.020) | depends on method |
| npxG conceded per 90 | Trailing | -0.247 (-0.313 to -0.200) | -0.152 (-0.233 to -0.108) | robust |
| Shots conceded per 90 | Leading | +0.997 (+0.595 to +1.386) | +0.022 (-0.448 to +0.481) | depends on method |
| Shots conceded per 90 | Trailing | -3.649 (-4.085 to -3.316) | -2.732 (-3.255 to -2.401) | robust |
| npxG share | Leading | -0.077 (-0.090 to -0.066) | -0.022 (-0.042 to -0.009) | robust |
| npxG share | Trailing | +0.074 (+0.064 to +0.087) | +0.019 (+0.009 to +0.040) | robust |
| Big chances per 90 (xG >= 0.3) | Leading | -0.109 (-0.204 to -0.029) | -0.067 (-0.176 to +0.018) | depends on method |
| Big chances per 90 (xG >= 0.3) | Trailing | +0.007 (-0.073 to +0.091) | -0.057 (-0.143 to +0.039) | no clear effect |
| Big chances conceded per 90 | Leading | +0.010 (-0.068 to +0.091) | -0.074 (-0.157 to +0.016) | no clear effect |
| Big chances conceded per 90 | Trailing | -0.106 (-0.200 to -0.029) | -0.046 (-0.149 to +0.033) | depends on method |
| Possession share | Leading | -0.097 (-0.102 to -0.092) | -0.066 (-0.074 to -0.059) | robust |
| Possession share | Trailing | +0.087 (+0.082 to +0.092) | +0.055 (+0.048 to +0.063) | robust |
| Field tilt | Leading | -0.127 (-0.134 to -0.120) | -0.092 (-0.102 to -0.080) | robust |
| Field tilt | Trailing | +0.119 (+0.112 to +0.127) | +0.083 (+0.072 to +0.095) | robust |
| Pressing intensity (PPDA; lower = more intense) | Leading | +3.581 (+2.977 to +4.131) | +2.499 (+2.125 to +3.285) | robust |
| Pressing intensity (PPDA; lower = more intense) | Trailing | -1.912 (-2.480 to -1.355) | -0.469 (-0.946 to +0.180) | depends on method |
| Pressing height (m from own goal) | Leading | -3.030 (-3.512 to -2.525) | -1.604 (-2.170 to -1.077) | robust |
| Pressing height (m from own goal) | Trailing | +2.921 (+2.452 to +3.432) | +1.605 (+1.147 to +2.153) | robust |
| Block height (m from own goal) | Leading | -2.699 (-3.167 to -2.207) | -1.245 (-1.736 to -0.744) | robust |
| Block height (m from own goal) | Trailing | +4.557 (+4.094 to +5.051) | +3.440 (+3.000 to +3.996) | robust |
| Directness | Leading | +0.013 (+0.007 to +0.019) | -0.003 (-0.007 to +0.004) | depends on method |
| Directness | Trailing | -0.048 (-0.053 to -0.042) | -0.031 (-0.037 to -0.028) | robust |
| Average pass length (m, open play) | Leading | +0.376 (+0.245 to +0.503) | +0.069 (-0.035 to +0.185) | depends on method |
| Average pass length (m, open play) | Trailing | -0.464 (-0.576 to -0.360) | -0.263 (-0.361 to -0.160) | robust |
| Crosses per 90 | Leading | -8.922 (-9.403 to -8.437) | -7.167 (-7.708 to -6.666) | robust |
| Crosses per 90 | Trailing | +4.714 (+4.179 to +5.244) | +3.030 (+2.379 to +3.713) | robust |
| Value gained per possession (pv-v1.2) | Leading | -0.002 (-0.002 to -0.001) | -0.001 (-0.002 to -0.000) | robust |
| Value gained per possession (pv-v1.2) | Trailing | -0.000 (-0.001 to +0.001) | -0.001 (-0.002 to -0.000) | depends on method |
| xG per 90 incl. penalties (0.834 each) | Leading | -0.287 (-0.361 to -0.234) | -0.204 (-0.297 to -0.153) | robust |
| xG per 90 incl. penalties (0.834 each) | Trailing | +0.080 (+0.023 to +0.143) | -0.037 (-0.100 to +0.039) | depends on method |
| xG conceded per 90 incl. penalties (0.834 each) | Leading | +0.083 (+0.024 to +0.147) | -0.039 (-0.105 to +0.032) | depends on method |
| xG conceded per 90 incl. penalties (0.834 each) | Trailing | -0.289 (-0.363 to -0.235) | -0.183 (-0.275 to -0.133) | robust |


## 10.5 Which teams change most


**Table 52.** The five team-seasons (full seasons) whose npxG per 90 rises most when trailing, relative to their own drawing level (team-specific contrast from the same regression; at least the minimum minutes trailing and drawing set in `v4_rankings.json`).

| Team | Season | Change in npxG per 90 | 90% range | Minutes trailing |
|---|---|---|---|---|
| Aston Villa | 2025-26 | +0.528 | +0.025 to +1.074 | 981 |
| Liverpool | 2025-26 | +0.468 | +0.126 to +0.813 | 806 |
| Wolves | 2024-25 | +0.413 | +0.094 to +0.688 | 1,452 |
| Crystal Palace | 2025-26 | +0.364 | +0.058 to +0.648 | 993 |
| Nottingham Forest | 2024-25 | +0.354 | +0.049 to +0.674 | 726 |

Team-level contrasts are noisy (Table 52). Including the partial 2026-27 season, the top of the list is Liverpool 2026-27 (+0.862), from only 284 minutes trailing and with a range that includes zero (-0.348 to +1.744). The minimum-minutes rules for these rankings were chosen after seeing the data and are display choices, not tests. At league level the trailing npxG effect depends on method (Table 51), so these team contrasts describe the regression only.


## 10.6 Game management

Game management is measured as npxG conceded per 90 while leading by exactly one, against the expectation for the same opponents and minute buckets (league rate for teams leading by one in that bucket, times the opponent's attacking factor). Negative is better. Table 53 lists the five best and five worst team-seasons with enough minutes a goal up.


**Table 53.** Game management: npxG conceded per 90 while leading by one vs expected (team-seasons with at least 450 minutes leading by one; 33 eligible).

|  | Team-season | Minutes leading by one | Conceded per 90 | Expected per 90 | vs expected |
|---|---|---|---|---|---|
| Best | Arsenal 2025-26 | 1,149 | 0.63 | 1.09 | -0.45 |
| Best | Liverpool 2024-25 | 1,056 | 0.90 | 1.19 | -0.29 |
| Best | Arsenal 2024-25 | 1,054 | 1.01 | 1.23 | -0.22 |
| Best | Brighton 2025-26 | 729 | 0.87 | 1.07 | -0.19 |
| Best | Man City 2024-25 | 985 | 0.96 | 1.14 | -0.18 |
| Worst | West Ham 2024-25 | 493 | 1.76 | 1.13 | +0.63 |
| Worst | Ipswich 2024-25 | 536 | 1.72 | 1.22 | +0.49 |
| Worst | Newcastle 2025-26 | 808 | 1.45 | 1.07 | +0.37 |
| Worst | West Ham 2025-26 | 550 | 1.43 | 1.08 | +0.34 |
| Worst | Tottenham 2024-25 | 620 | 1.43 | 1.10 | +0.32 |


## 10.7 Style clusters and axes

The style map uses the frozen style-ratings-v1 factors and archetypes. Axis names come from the loadings through a theme dictionary written before results: Possession ↔ direct, High block ↔ deep block, Left-sided ↔ right-sided. Where both poles share a theme or one pole has no strong descriptor, the name falls back to “more ↔ less <theme>” (More ↔ less space conceded deep; More ↔ less direct (directness, progression speed)); this fallback was added after the registered rule produced duplicate names and is post-hoc. Cluster names follow the cluster centres by fixed thresholds of 0.25 standard deviations on the possession, block and directness axes (Table 54).


**Table 54.** Style clusters (style-ratings-v1 archetypes), with points per game and npxG difference per 90 of their members, and members by season.

| Cluster | Points per game | npxG diff per 90 | Members |
|---|---|---|---|
| Possession, high side | 1.65 | +0.27 | 2024-25: Arsenal, Brentford, Brighton, Chelsea, Liverpool, Man City, Newcastle, Tottenham; 2025-26: Arsenal, Brighton, Chelsea, Liverpool, Man City, Man Utd, Newcastle, Tottenham; 2026-27: Arsenal, Brighton, Chelsea, Ipswich, Leeds, Man City, Man Utd, Tottenham |
| Direct side | 1.17 | -0.16 | 2024-25: Bournemouth, Crystal Palace, Everton, Ipswich, Nottingham Forest; 2025-26: Bournemouth, Brentford, Burnley, Crystal Palace, Everton, Leeds, Nottingham Forest, Sunderland, West Ham, Wolves; 2026-27: Bournemouth, Brentford, Coventry, Crystal Palace, Hull, Liverpool, Nottingham Forest, Sunderland |
| Deep, patient side | 1.20 | -0.20 | 2024-25: Aston Villa, Fulham, Leicester, Man Utd, Southampton, West Ham, Wolves; 2025-26: Aston Villa, Fulham; 2026-27: Aston Villa, Everton, Fulham, Newcastle |


## 10.8 Manager changes

All 15 in-season manager changes are shown with style ratings averaged over up to 10 matches either side and plain-language shifts where a metric moves by at least a quarter of its development standard deviation. Style jumps more around a change than around random dates: the mean change in axis 1 after a manager change is 1.41 times the mean over 1,212 random windows. The registered event study of these changes tested players' output, not team points: 1 of 12 estimates fell outside the placebo range, about what chance gives. Points and team npxG around a change are descriptive only.

**Ranges (post-hoc, v4.1).** Each window mean of the pre-match Kalman ratings gets a 90% range from a block bootstrap by match (3 consecutive matches per block, 2,000 resamples), plus one draw of the ratings' own uncertainty (the window's mean posterior standard deviation, treated as shared by all its matches). Before and after are resampled separately. A side with fewer than 8 matches gets no range: too few matches to judge (4 of the 15 changes). Of the 132 style changes that can be judged, 0 have a range that excludes zero. With match blocks alone, ignoring the ratings' uncertainty, 78 would: whether a single change looks clear depends on that uncertainty, which the v4 ranges left out. Small samples: points per game swings a lot over a few matches. Three examples (axis 1, possession ↔ direct, and points per game):

- 2024-25 Southampton, Russell Martin → Ivan Jurić (10 matches before, 10 after): axis 1 +0.93 (+0.45 to +1.40) before, +0.49 (+0.04 to +0.94) after; change -0.44 (-1.09 to +0.22; match blocks only -0.59 to -0.27); points per game 0.40 (10 matches) → 0.40 (10 matches).
- 2025-26 West Ham, Graham Potter → Nuno Espírito Santo (5 matches before, 10 after): too few matches to judge (v4 showed axis 1 +0.15 → -0.30 with a range that ignored the small sample); points per game 0.60 (5 matches) → 1.00 (10 matches).
- 2025-26 Man Utd, Ruben Amorim → Michael Carrick (10 matches before, 10 after): axis 1 -0.34 (-0.77 to +0.08) before, -0.01 (-0.41 to +0.42) after; change +0.32 (-0.24 to +0.93; match blocks only +0.23 to +0.45); points per game 1.40 (10 matches) → 2.30 (10 matches).


## 10.9 Score-adjusted ratings: the registered test

A score-adjusted rating reweights each team's per-cell behaviour (three display states × six minute buckets) to the league-average share of minutes in each cell, with a registered fallback for thin cells (team cell value with at least 45 minutes, else its state value plus the league offset, else its overall value plus the league offset). The registered test asked whether adjusted ratings from a team's earlier matches predict its next-match npxG share better than raw ratings, in all five match-grouped cross-validation folds of the development seasons (seed 20261208). It was scored once.


**Table 55.** Registered CV of score-adjusted vs raw team ratings: next-match npxG share RMSE per fold (lower is better).

| Fold | RMSE raw | RMSE adjusted | Test rows | Adjusted better |
|---|---|---|---|---|
| 0 | 0.16706 | 0.16784 | 236 | False |
| 1 | 0.17274 | 0.17268 | 244 | True |
| 2 | 0.17104 | 0.17228 | 244 | False |
| 3 | 0.17147 | 0.17216 | 242 | False |
| 4 | 0.17017 | 0.17145 | 258 | False |

Verdict: **Failed** (FAILURE): adjusted was better in 1 of five folds (Table 55). As registered, adjusted ratings are shown only as exploratory and raw stays the default everywhere. On the secondary targets adjusted was better on axis 1 in 4 folds, axis 2 in 4, axis 3 in 2, axis 4 in 0 and axis 5 in 1; these do not change the verdict. The held-out test on 2026-27 matches after round ten is registered and has not been run.


**Table 56.** Exploratory: the team-season that moves most on each measure when score-adjusted (shift = adjusted minus raw; 90% range from a match bootstrap).

| Team | Season | Measure | Shift | 90% range |
|---|---|---|---|---|
| Southampton | 2024-25 | Possession ↔ direct | -0.288 | -0.452 to -0.148 |
| Tottenham | 2026-27 | High ↔ deep block | +0.323 | -0.051 to +0.798 |
| Brighton | 2026-27 | npxG share | -0.083 | -0.159 to -0.003 |

Table 56 lists the biggest movers. A side that spent much of its season behind (or ahead) moves most, as expected, but the registered test shows that this correction does not make the ratings more predictive.


## 10.10 Players by game state (exploratory)

For 761 player-seasons with at least 900 minutes for one team, output per 90 is split by the team's state while the player was on the pitch and reweighted to league-average state minutes in the same way (Analyst view only; changes no PAR, OVR, card, summary or bargain). Bruno Fernandes (Man Utd, 2025-26, 3,379 minutes) barely moves: shots per 90 2.10 raw against 2.13 adjusted, npxG per 90 0.161 against 0.159; his risky passes rise from 6.34 to 6.86 and value gained from 0.663 to 0.714. Adjusting for Man Utd's game state barely changes his numbers, so his risk-and-reward profile is his own.

**False-discovery-rate correction (post-hoc, v4.1).** With 761 player-seasons (489 players), a 90% range excludes zero about one time in ten by chance. Before any correction, 47 of 761 shot shifts excluded zero, fewer than the 76 chance alone would give (npxG 43, xA 42, turnover cost 48, risky passes 55, value gained 19). The v4 bootstrap was reproduced draw for draw, each shift got a two-sided bootstrap p-value, and the Benjamini–Hochberg procedure was applied at a false discovery rate of 10% across players, separately for each of the seven measures. 0 shifts survive: No player's numbers change clearly once game state is accounted for.

The p-value uses the standard plus-one correction (amendment 1, written after the first output, 28f3e6e9b3a5…). The formula first written allowed a p-value of zero, and with it 15 shifts passed, 11 of them goalkeepers with no shots, chances or counted turnovers, whose 'shift' is the fallback rule's league offset rather than a change in the player. A normal approximation (bootstrap mean over bootstrap standard deviation) passes 3, all of the same goalkeeper kind. With 1,000 resamples the smallest possible p is 0.002, so the test cannot resolve very small effects; no outfield player's numbers change clearly under any of the three versions.


**Table 57.** Uncorrected, likely noise: the ten player-seasons that move most when adjusted (largest shift in standard deviations of the metric across players, among shifts whose 90% range excludes zero before any correction). Not one survives the false-discovery-rate correction.

| Player | Team-season | Metric | Raw | Adjusted | Shift (SD) |
|---|---|---|---|---|---|
| Luis Díaz | Liverpool 2024-25 | Value gained per 90 | 0.589 | 0.682 | 0.91 |
| Marcus Rashford | Man Utd 2024-25 | Value gained per 90 | 0.345 | 0.433 | 0.86 |
| Tolu Arokodare | Wolves 2025-26 | Shots per 90 (excl. penalties) | 2.526 | 1.818 | 0.85 |
| Gabriel Martinelli | Arsenal 2025-26 | xA per 90 | 0.137 | 0.082 | 0.82 |
| Paul Onuachu | Southampton 2024-25 | Turnover cost per 90 | 0.109 | 0.127 | 0.79 |
| Marcus Edwards | Burnley 2025-26 | Shots per 90 (excl. penalties) | 1.749 | 1.118 | 0.76 |
| Sávio | Man City 2025-26 | Risky passes per 90 | 7.091 | 8.486 | 0.76 |
| Jérémy Doku | Man City 2025-26 | Risky passes per 90 | 10.053 | 11.444 | 0.76 |
| Toti Gomes | Wolves 2025-26 | Turnover cost per 90 | 0.073 | 0.057 | 0.68 |
| Martin Ødegaard | Arsenal 2025-26 | xA per 90 | 0.254 | 0.209 | 0.68 |

Ranked without the interval filter, the list is led by xA and npxG-per-shot shifts resting on a handful of chances (Igor Thiago, xA per 90, range -0.030 to +0.295), which is noise; Table 57 keeps the shifts whose uncorrected range excludes zero, none of which survives the correction.


## 10.11 Limitations

- Cells two or more goals apart are thin: they are pooled into the display states, and their team-level values rest on few minutes.
- The score is not assigned at random. Within-team comparisons remove fixed team quality but not what happens within a match (fatigue, tactical substitutions, the opponent's response); substitutions are not modelled.
- Back-three share is a team-match value and is not split by cell; offside-trap usage is a per-match rate scaled by the mean match length, so its adjusted value is approximate.
- The axis-name fallback and the ranking minimums were chosen after seeing results and are display choices.
- Manager-change ranges (v4.1) treat the ratings' own uncertainty as shared across a window; whether a single change looks clear depends on that choice. The registered test behind the headline was of players' output, not team results.
- Score adjustment did not improve prediction: the pre-registered test failed, so raw ratings stay the default.
- Trailing-team shot and xG effects depend on method: they appear in the regression but not in the simple within-team check.
- No player clearly changes once game state is accounted for: no shift survives the false-discovery-rate correction.
- 43 player event rows fall outside the player's computed on-pitch interval and are dropped from the player view.


# 11 Finishing, pressure, set pieces and tactic fit

This chapter adds six analyses: whether finishing is a repeatable skill, a win-probability model and the clutch value built on it, whether players change their output under pressure, set pieces, three style profiles for midfielders in a low block, and how closely a player's style fits three named tactics. Definitions (6b51cf6bea1a…) and the pre-registration (f737a3a92f23…) were committed before any result was computed; one amendment, also written before the results it concerns, replaced the planned statsmodels fit of the Gaussian mixed models with an own implementation because statsmodels fails to import with the installed scipy. A second, post-hoc amendment, written after the results and committed before recomputing (805c4b7dd4a8…), adds a proportional check of the pressure verdicts and redesigns tactic fit; both the registered and the amended results are reported. Every test pools the two full seasons, 2024-25 and 2025-26; 2026-27 rounds one to ten are shown only as description. Nothing here changes OVR v3, the key measures, PAR or club value.


## 11.1 Method

Multilevel models give each player an effect that is pulled toward the average by how much evidence he has. Logistic random-intercept models are fitted by maximum likelihood with Gauss–Hermite quadrature; Gaussian mixed models by the profiled likelihood. The spread between players is tested with a likelihood-ratio test corrected for the variance lying on the boundary of its range. Reliability is the odd/even-match split-half correlation of the shrunk estimates (each half refitted), Spearman–Brown corrected. A skill is called real only if the variance test gives p below 0.05 and the reliability is at least 0.4. Both checks were run on synthetic data with and without a true player variance before use (`tests/test_v6.py`).


## 11.2 Finishing

The models use 19,178 non-penalty shots (6,276 on target). Table 58 gives the variance test, the reliability and the verdict for each layer. Shot execution and shot selection are real and repeatable; whether a shot goes in given its xG (finishing in the usual sense) is not distinguishable from chance over two seasons, so no 'clinical finisher' label is given and raw conversion and goals minus npxG are shown as context only. Players whose whole execution range is above zero are labelled 'strong striker of the ball' (36 players), with PSxG labelled 'model test pending'.


**Table 58.** Finishing layers (non-penalty shots, 2024-25 and 2025-26 pooled): boundary-corrected likelihood-ratio p for the player variance, split-half reliability of the shrunk estimates, players in the reliability check, verdict.

| Layer | p | Reliability | Players | Verdict |
|---|---|---|---|---|
| Finishing: goal vs xG | 0.283 | 0.00 | 224 | not shown to be a real skill: variance not supported; reliability below 0.4 |
| Shot execution: PSxG − xG | 8.24e-60 | 0.72 | 136 | real skill (variance supported and reliable) |
| On target vs xG | 0.00928 | 0.04 | 224 | not shown to be a real skill: reliability below 0.4 |
| Shot selection: npxG per shot | – | 0.80 | 224 | used |


## 11.3 Win probability and clutch value

The model predicts win, draw or loss from score difference, minute, man advantage and a pre-match Elo rating built from earlier results only, one row per match-minute (760 matches). Table 59 compares it with a score-and-minute baseline by match-grouped cross-validation: verdict, full model kept: better log loss in all 5 folds and calibration within baseline + 0.002. Leverage is the change in a team's expected points if it scored at that moment; its league mean is 0.623 points per team-minute. Clutch value, a player's leverage-weighted npxG plus xA per 90 minus his usual rate, shrunk toward the average, repeats poorly (split-half reliability 0.19) and is shown as description.


**Table 59.** Win-probability model by fold: multinomial log loss and calibration error (full model and score-and-minute baseline).

| Fold | Log loss, full | Log loss, baseline | Calibration, full | Calibration, baseline |
|---|---|---|---|---|
| 1 | 0.7794 | 0.7961 | 0.0387 | 0.0379 |
| 2 | 0.7879 | 0.8332 | 0.0432 | 0.0497 |
| 3 | 0.7759 | 0.7907 | 0.0477 | 0.0501 |
| 4 | 0.7463 | 0.7762 | 0.0324 | 0.0396 |
| 5 | 0.8234 | 0.8495 | 0.0380 | 0.0441 |


## 11.4 Pressure

For 274 wingers, attacking midfielders, strikers and central midfielders, 83,321 spells of constant score within each match were modelled with a player intercept and a player slope on pressure (his team's standardised leverage), controlling for minute, opponent strength and home advantage. Table 60 reports the league-wide change per standard deviation of pressure, the slope-variance test, the slope reliability and the correlation between players' intercepts and slopes. Output rises league-wide when the stakes are high. By the registered rule, players differ in that rise for box touches, shot-creating actions and progressive actions, but not for npxG, xA or shots. For shot-creating actions the fitted intercept–slope correlation is +1.00, at its bound: the players whose rise is larger are the players who create more shots anyway, so that verdict reflects volume rather than a separate response to pressure. For box touches (+0.37) and progressive actions (+0.45) the correlation is moderate, and the few players whose whole slope range is above the league's would have been labelled 'performs under pressure'; amendment 2 below decides what the site shows.


**Table 60.** Pressure: league-wide change per SD of pressure (per 90, 90% interval), slope-variance p, slope reliability, intercept–slope correlation and verdict.

| Measure | League change | 90% interval | p | Reliability | Correlation | Verdict |
|---|---|---|---|---|---|---|
| npxG | +0.006 | +0.001 to +0.010 | 0.126 | 0.91 | -1.00 | does not pass |
| xA | +0.003 | 0.000 to +0.006 | 0.198 | 0.81 | -1.00 | does not pass |
| Box touches | +0.214 | +0.173 to +0.255 | 3.45e-05 | 0.43 | 0.37 | passes |
| Shots | +0.113 | +0.090 to +0.137 | 0.258 | 0.51 | 1.00 | does not pass |
| Shot-creating actions | +0.149 | +0.116 to +0.181 | 0.04 | 0.88 | 1.00 | passes |
| Progressive actions | +0.144 | +0.099 to +0.188 | 2.79e-06 | 0.57 | 0.45 | passes |


## 11.5 Amendment 2: a proportional check of the pressure verdicts (post-hoc)

On the additive rate scale of the registered model, a player who does more of an action can add more of it when pressure rises simply because he does more of it; the fitted intercept–slope correlations show this. The amendment refits the three measures that passed with a Poisson mixed model on counts with an offset for minutes, so a rise in proportion to a player's usual output is part of the league-wide effect, not a difference between players. The model uses the same cells, controls and split halves, fitted by the Laplace approximation in an own implementation that recovers a known slope variance on synthetic data and finds none when there is only a proportional volume effect. A performers list is shown only if the proportional slope variance is supported, the slopes repeat (reliability at least 0.4) and the correlation lies within ±0.7. Table 61 gives both fits. A list is shown for Progressive actions. For box touches the slope variance is supported and the correlation small, but the slopes do not repeat (reliability 0.06), so no list is shown. For shot-creating actions the slope variance is supported and the correlation small, but the slopes do not repeat (reliability 0.17), so no list is shown.In the app the progressive actions list carries the label: Borderline: reliability 0.43, just above the 0.4 threshold; a confirmatory test is pending. For npxG, xA and shots the registered slope reliability was high while the variance test failed; their fitted correlations were -1.00, -1.00 and +1.00: the slopes were a fixed multiple of the intercepts, so the halves agreed on volume, not on a separate response to pressure.


**Table 61.** Pressure, registered and amendment 2: registered verdict and intercept–slope correlation; proportional (Poisson) fit slope-variance p, split-half reliability of the slopes and correlation; final verdict and number of players listed.

| Measure | Registered | Reg. correlation | Prop. p | Prop. reliability | Prop. correlation | Final | Listed |
|---|---|---|---|---|---|---|---|
| Box touches | differs under pressure (supported and reliable) | +0.37 | 3.32e-07 | 0.06 | -0.08 | no performers list | 0 |
| Shot-creating actions | differs under pressure (supported and reliable) | +1.00 | 2.79e-06 | 0.17 | +0.05 | no performers list | 0 |
| Progressive actions | differs under pressure (supported and reliable) | +0.45 | 7.89e-06 | 0.43 | +0.35 | performers list shown (proportional rise differs between players) | 7 |


## 11.6 Set pieces

Deliveries are identified from event qualifiers (8,622 corners, 20,739 free kicks and 2,542 throw-ins into the box over all seasons; the provider logs 17,324 corner-awarded events, one for each team per corner); penalties are excluded. Table 62 lists the reliability of each player measure. The team hypothesis was that bottom-half sides get a larger share of their goals and xG from set pieces. For xG the share is 26.9% against 23.5% (90% interval of the difference 1.7% to 5.2%): supported (interval above 0). For goals it is 26.5% against 23.9% (interval -0.8% to 6.0%): descriptive (interval includes 0).


**Table 62.** Set-piece player measures: split-half reliability (two seasons pooled), players, status.

| Measure | Reliability | Players | Status |
|---|---|---|---|
| Set pieces taken per 90 | 0.97 | 459 | used |
| Corners taken per 90 | 0.97 | 459 | used |
| Set-piece xA per 90 | 0.66 | 459 | used |
| Set-piece xA per delivery | 0.52 | 272 | used |
| Set-piece chances created per 90 | 0.84 | 459 | used |
| Direct free-kick shots per 90 | 0.77 | 459 | used |
| Direct free-kick xG per 90 | 0.77 | 459 | used |
| Set-piece shots per 90 | 0.65 | 459 | used |
| Set-piece xG per 90 | 0.62 | 459 | used |
| Headers won in the opponent box per 90 | 0.82 | 459 | used |
| Set-piece goals per 90 (shrunk) | 0.32 | 459 | noisy |
| Aerials won in own box per 90 | 0.64 | 238 | used |
| Set-piece clearances per 90 | 0.85 | 238 | used |
| Goalkeeper claims per 90 | 0.49 | 37 | used |


## 11.7 Low-block profiles and tactic fit

Three descriptive scores for central and attacking midfielders (technical retainer, counter launcher, defensive base) use the OVR v3 method on measures listed in the definitions before computing; where a named measure is not in the position's used list a listed substitute is used. Tactic fit compares a player's measures with the average of players who started in the same role in team-matches that meet the tactic's formation and style rules. Table 63 gives the qualifying team-matches: the counter tactic has too few matches in a two-striker shape, so it falls back to the style conditions alone, as registered. Fit describes style only; the earlier system-fit tests found no reliable evidence that a player's output changes with the system he plays in.


**Table 63.** Qualifying team-matches per tactic and season: formation and style, style alone, and the rule used.

| Tactic | Season | Formation and style | Style only | Used |
|---|---|---|---|---|
| High press 4-3-3 | 2024-25 | 121 | 150 | full |
| High press 4-3-3 | 2025-26 | 121 | 144 | full |
| Low block 5-4-1 | 2024-25 | 47 | 146 | full |
| Low block 5-4-1 | 2025-26 | 56 | 145 | full |
| Counter-attacking (style only) | 2024-25 | 5 | 139 | style-only |
| Counter-attacking (style only) | 2025-26 | 8 | 138 | style-only |


## 11.8 Amendment 2: tactic fit by style shape (post-hoc)

The registered fit measured the distance from a role template over key and style measures, so it mixed quality with style: strong players far above the template's average scored low. Amendment 2 uses style measures only (defensive height, share of defending in the attacking third, pass length, share of long passes, directness, crosses, carries, aerial duels, time on the ball and the share of actions by zone), standardised against the regulars of the position, and scores the correlation between a player's profile and the template's profile: fit is fifty times one plus the correlation, so a profile with the template's shape scores the maximum whatever its size, an unrelated one scores the midpoint and the opposite style scores zero. Ranges come from resampling the player's matches. The counter-attacking tactic is defined by style alone because few teams played it in that formation. Table 64 shows the named players' best-slot fit in 2025-26 before and after, without tuning. Fit describes style, not quality or future performance.


**Table 64.** Best-slot tactic fit in the latest full season, registered distance score → amendment style-shape score (high press, low block, counter-attacking style only); 'too few' = too few template players in his slot.

| Player | High press 4-3-3 | Low block 5-4-1 | Counter-attacking (style only) |
|---|---|---|---|
| Haaland | 17 → 63 | – → too few | 8 → 21 |
| Saka | 53 → 94 | – → too few | 15 → 10 |
| Rice | 74 → 64 | 27 → 59 | 39 → 53 |
| Wharton | 30 → 31 | 34 → 87 | 24 → 86 |
| Bruno Fernandes | 44 → 37 | – → too few | 12 → 70 |
| Saliba | 77 → 65 | 80 → 30 | 82 → 35 |
| Senesi | 17 → 57 | 6 → 58 | 9 → 76 |
| Xhaka | 72 → 20 | 75 → 93 | 67 → 93 |
| Andersen | 60 → 51 | 39 → 73 | 43 → 84 |


## 11.9 Where these results appear in the app

Every player page has a Set pieces tab and every club page a set-piece section. The Set Pieces page in the main menu, between the Transfer Room and Results, brings them together for one season at a time. Its Teams view is a league table of set-piece npxG and goals for and against, per match and over the season, npxG per corner and per free kick in attack and defence, and the share of goals and npxG from set pieces, each with a league rank, beside a chart of each team's set-piece share against its league position with the averages of the two halves and the five best set-piece attacks and defences. Its header carries the league test: bottom-half teams 26.9% against top-half teams 23.5%, pooled over the two development seasons, as the header states. Its Players view has four leaderboards (takers, targets, defenders and goalkeepers, the last with claims and punches at set pieces) filtered by position, club, age and minutes; each column shows whether the measure is reliable or noisy, and a player is shown only the measures relevant to his position, as on his own page. The page uses the saved set-piece outputs only; no model was added.

Every player-season in these sections carries the club he played for that season, taken from the match lineups: a player who moved during a season is shown under the club where he played most minutes, with a note naming the other club. The saved player set-piece file keeps each player's latest club, so the app does not take the club from it. Team totals use the team each match was played for. Every chart in the app names its season or sample and shows each value, its range and a link to the player or team on hover, tap or keyboard focus.

Tactic fit is not shown for goalkeepers: their four passing measures are too closely related to give a reliable style profile, so their fits bunch at the ends of the scale; the values stay in the data files. The "Fits tactic" filter keeps players whose best-slot fit is 70 or more, a style correlation of 0.4 with the role template; this is a user setting recorded in its own configuration file with its reason (on the amended scale the midpoint means an unrelated style), not a model rule.


## 11.10 Budget-aware recommendations

The club pages' "Where to strengthen" lists, a Full shortlist per club and a "Why he's recommended" section on the player page are limited to players a club could realistically afford. A club's spending band is a fee ceiling of 1.5 times the 90th percentile of its current squad's estimated values and a wage ceiling of 1.25 times the 90th percentile of its weekly wages (squad players with at least nine hundred minutes in 2025-26; promoted clubs use their whole current squad). A player is within budget if both his fee and wage are under the ceilings, and a stretch up to 125% of either; the 7 biggest spenders are only shown players costing at least 10% of their fee ceiling or who would start. Ceilings range from £27.6m (Hull) to £143.1m (Man City).

The Signing Score ranks the affordable candidates for one club and position: impact (points added there) 40%, style fit for the club's most played tactic 25%, value for money (points per £10m of fee plus a year's wages) 20% and risk (age, contract, sample and current minutes) 15%, each as a percentile among those candidates; goalkeepers have no style fit and the other three are re-weighted. The rules were written and committed before any band, list or score was computed and the weights were not tuned. It is a recommendation tool, not a model with a test: it reuses club value, tactic fit, the key measures and the market file unchanged, and it does not predict how a signing will perform.


## 11.11 Shot maps and shot zones

Every player page with at least one non-penalty shot, and every team page and club page, now has a Shots section: each shot on a pitch (circle area = its xG from xg-v1.2, read and never changed), seven zones coloured by npxG per shot against the league average for the zone, a zone table, a situation split and a shot-by-shot list. Teams have a tab for shots for and one for shots against. Zones are drawn from the shot's location on a 105 × 68 m pitch: six-yard box, central box (the rest of the box within the six-yard box's width), left and right box, edge central (outside the box, within its width, up to twenty-five metres out), outside central and outside wide. Situations are open play, counter (the source's fast-break tag), set piece (the v6 set-piece identification) and direct free kick. Penalties (196) are counted separately. The rules, including those for the summary lines, were committed before any table was computed.

The 21,890 non-penalty shots add up exactly to the saved totals: per player-season against xg-v1.2 (1,267 player-seasons), per player against v6 finishing, per team-season against v6 finishing and xg-v1.2 (60 team-seasons) and per team-match for and against (1,720 team-matches); summed over all teams, shots against equal shots for. In 2025-26 the league averaged 0.102 npxG per shot, 0.251 from the six-yard box and 0.135 from the central box; 28% of npxG came from set pieces and direct free kicks.

Conversion is shown raw and shrunk toward the league zone rate with 30 shots of prior weight, and labelled noisy. Team values carry a 90% range from resampling the team's matches (2,000 resamples, league held fixed). Up to four summary lines per team-season (most dangerous zone, main source of goals, defence by zone, set-piece reliance) appear only when that range excludes zero: 111 lines over 60 team-seasons, 2 with none. Applied as written, the defence rule can pick a zone where a team faces almost no shots (for example, few shots from the outside wide area), because a team with no such shots has a range that excludes zero; Amendment 1 (next section) adds thresholds for this. This is a description, not a model test; zones come from event locations only, without defender or keeper positions.


## 11.12 Summary-line thresholds and outside-wide goals (amendment 1)

The v6.5 summary rules produced trivial lines, so Amendment 1 (`config/shot_zones_amendment_1.json`) adds two conditions. It is post-hoc: it was written after the v6.5 lines had been seen and published, and committed before the amended lines were computed. Both rule versions are kept: the v6.5 lines stay in the v6.5 outputs and in `reports/v6_6/summary_lines_v65.json`, and the pages show the amended lines. A line now needs at least 30 shots behind it: the team's shots in the zone, or in the zone and situation for the goals-source line. For a line saying a team concedes few shots, the count is the shots the league rate would give over the team's matches; for set pieces, each part is checked on its own set-piece shots. The difference from the league must also be meaningful: at least 20% relative, and at least 0.02 npxG per shot, 0.3 shots per match or 5 percentage points, depending on the line. The conditions are added to each candidate's eligibility, and the v6.5 pick then chooses among the candidates that remain. Tables, ranges and xG are unchanged.

Applied to the same tables, the v6.5 rules reproduce all 111 v6.5 lines. The amended rules keep 71 lines over 60 team-seasons: 40 lines are removed, 11 keep their rule but pick a different zone or set-piece part, and none is added. Most-dangerous-zone lines fall from 19 to 2 and goals-source lines from 15 to 6. Team-seasons with no line rise from 2 to 9. Table 65 gives four teams in 2025-26 under both rule versions.


**Table 65.** Summary lines in 2025-26 under the v6.5 rules and under Amendment 1.

| Team | v6.5 rules | Amendment 1 |
|---|---|---|
| Arsenal | Concedes few shots from the outside wide area: 0.0 per match vs league 0.1; Set pieces: 18% of the npxG it concedes comes from set pieces vs league 28% | Concedes few shots from the six-yard box: 0.7 per match vs league 1.3; Set pieces: 18% of the npxG it concedes comes from set pieces vs league 28% |
| Man City | Most dangerous zone: central box, 0.15 npxG per shot vs league 0.14; Scores 49% of its non-penalty goals from central box open play, vs league 34%; Concedes few shots from the outside central area: 0.8 per match vs league 1.3; Set pieces: 19% of its npxG comes from set pieces vs league 28%; 22% of the npxG it concedes comes from set pieces vs league 28% | Scores 49% of its non-penalty goals from central box open play, vs league 34%; Concedes few shots from the outside central area: 0.8 per match vs league 1.3; Set pieces: 19% of its npxG comes from set pieces vs league 28% |
| West Ham | Scores 7% of its non-penalty goals from outside central area open play, vs league 2%; Concedes many shots from the six-yard box: 1.9 per match vs league 1.3 | Concedes many shots from the six-yard box: 1.9 per match vs league 1.3 |
| Burnley | Scores 52% of its non-penalty goals from central box open play, vs league 34%; Concedes many shots from the six-yard box: 1.9 per match vs league 1.3 | Scores 52% of its non-penalty goals from central box open play, vs league 34%; Concedes many shots from the six-yard box: 1.9 per match vs league 1.3 |

Outside-wide goals: 16 goals came from 127 outside-wide shots (12.6%), against 0.033 npxG per shot. 4 went in straight from a corner (a cross that went in), and 4 more were struck from deep near the byline, where a cross can go in, though the data cannot confirm it. The other 8 were shots from the wide channel. 9 were assisted, and 0 of the assisting passes carry the cross tag. The source has no deflection tag on shots, so deflections cannot be counted. xG is unchanged, and the zone table now carries the note: “Goals from wide areas outside the box are rare and include crosses or deflections that went in; their conversion is not a reliable skill signal.”


## 11.13 At another club: what he would add, how the club plays, club role fit

On the player page's 'At another club' tab, each club row now opens in place into a panel: what he would add there (points, role, whose minutes), the Signing Score or the reason he is not on that club's shortlist, how the club plays and uses his position, whether his style would suit it, the key measures where he improves on the players he would replace, cost and risks. The records cover every player with a club value and every club: 7,120 player × club records (356 players × 20 clubs). Points, Signing Scores, affordability, tactic fit and key-measure comparisons reuse the v6.4 code and rules unchanged; the copied per-player facts match the 2,840 saved v6.4 candidates exactly.

Club role fit (`config/club_role_fit_v1.json`, committed before any result) compares a player's style with the club's role profile: the minutes-weighted average of the v6.1 style z-scores of the club's current squad players in his position group, each from his most recent full season with at least 450 minutes. The score uses the v6.1 tactic-fit formula, `50 × (1 + r)`, where r is the correlation between the two profiles, and the 90% range comes from resampling his matches. Verdicts: 70 or more is a strong style match, 55 to 69 a partial match, lower a different style. A measure 'matches' when both z-scores have the same sign and differ by less than 0.75. It describes style, not quality or future performance, and no score or list uses it.

Over all pairs where it can be shown (5,391 of 7,120), 1,221 are strong style matches (22.6%), 1,124 partial matches (20.8%) and 3,046 different styles (56.5%). It is not shown for goalkeepers, formation gaps, clubs with too few players behind a role profile, or players without a style unit. Table 66 lists the named checks, reported as they came out and not tuned.


**Table 66.** Club role fit for the named checks (style vs the club's current players in the role).

| Player → club | Fit | 90% range | Suits | Different |
|---|---|---|---|---|
| Saka → Tottenham | 58 (Partial match) | 45 to 72 | Suits: carries the ball, takes his time on the ball and crosses like their current wingers. | Different: presses high more, defends higher up and plays more in the final third. |
| Saka → Chelsea | 73 (Strong style match) | 62 to 82 | Suits: takes his time on the ball, keeps the ball rather than passing forward and rarely goes up for headers like their current wingers. | Different: presses high more, gets into the box more and carries the ball less. |
| Saka → Brentford | 28 (Different style) | 18 to 39 | Suits: attacks the box and plays short passes like their current wingers. | Different: presses high more, defends higher up and plays more in the final third. |
| Rice → Sunderland | 84 (Strong style match) | 77 to 88 | Suits: plays long passes, rarely gets into the box and contests aerial duels like their current central midfielders. | Different: takes longer on the ball, carries the ball more and goes long less often. |
| Rice → Man City | 46 (Different style) | 39 to 55 | Suits: rarely plays in his own third, goes long often and passes forward and direct like their current central midfielders. | Different: takes longer on the ball, goes up for more headers and carries the ball more. |
| Wharton → Arsenal | 45 (Different style) | 39 to 50 | Suits: defends high up the pitch, rarely plays in his own third and presses high like their current central midfielders. | Different: plays quicker, plays more direct and plays longer passes. |
| Haaland → Brentford | 56 (Partial match) | 44 to 71 | Suits: rarely carries the ball, contests aerial duels and passes forward and direct like their current strikers. | Different: gets into the box more, plays more in the final third and defends higher up. |


## 11.14 Limitations

- The finishing and pressure tests are rerun unchanged once fresh matches exist (`src/v6_confirmatory_guard.py`, registered and not run).
- PSxG v2's own model test is pending, so shot execution carries that label.
- Pressure spells are short and rates within them are noisy; where slopes and intercepts are correlated, a positive slope partly reflects volume.
- Formations come from the provider's lineup shape; a back three is treated as a back five without the ball.
- Set-piece phases end after a fixed window; later second balls are open play.


# 12 Discussion


## 12.1 What can and cannot be claimed

The measurement models (xG, xPass, possession value, style ratings) were tested once on matches they had not seen and beat their baselines; claims that rest on them, such as player values, PAR and the description of team styles, are supported within the stated intervals. The central substantive claim is negative: four designs with different identifying assumptions found no detectable effect of a team's system on how much value a player adds. This is evidence of absence only to the extent of the designs' power. The mover test in particular had n = 52 and, by the post-hoc calculation of Section 8.2, would have needed considerably more movers to detect the difference it observed. What can be claimed is that any system effect on value is small relative to player quality and to the noise of a season's data; what cannot be claimed is that it is zero.


## 12.2 Threats to validity

- **No off-ball information.** Event data record on-ball actions; positioning, runs and pressing without the ball are invisible. Style axes and possession value capture only their on-ball consequences, which biases any system effect that works through off-ball behaviour toward zero.
- **Sample sizes.** Movers, manager changes and team-seasons are few; intervals are correspondingly wide, and the instrumental-variable design was not testable because its instruments were weak.
- **Multiple testing.** Many outcomes, axes and roles were examined. Registered primary outcomes limit the problem for confirmatory claims; secondary and exploratory results (for example the single event-study estimate outside its placebo range) are not corrected and should be read as such.
- **Post-hoc analyses.** The robustness checks of v3, the pv-v1.2 sensitivity re-runs, the PAR amendment and the power analysis were defined after outcomes were known. Each is labelled EXPLORATORY or as an amendment, the registered results are reported unchanged, and the hypotheses they suggest are registered for fresh data.
- **Reused test season.** 2026-27's first rounds were scored for more than one version of some models; later results on them are labelled as second looks, and clean tests are registered on later rounds.
- **Measurement choices.** Possession value assigns large defensive credit to restarts and penalties; the rating variants remove the most visible artefacts, and the system-fit conclusions were re-checked on the latest variant (Section 8.5).
- **Overall rating (OVR).** OVR is a descriptive rating whose weights are a design choice; amendment 1 (context-free defending measures) is post-hoc and was adopted per position by a rule fixed before it was computed. Goalkeepers: shot-stopping isn't included, because over one season differences between keepers are smaller than the noise; the rating covers distribution, claiming and errors. Strikers: the striker rating tracks overall value only loosely (rank correlation with PAR per 90 0.32); use it alongside npxG and points above replacement.


## 12.3 Ethics and data rights

The data concern identifiable professional players' public on-field actions. Results are presented as estimates with uncertainty, and low-reliability measures are hidden from the plain-language view, to reduce the risk of over-interpreting noise about individuals. The data were collected without bypassing any protection and are not redistributed; publication of player-level outputs requires the data owner's permission. The event data are subject to WhoScored's Terms of Use (WhoScored's Terms of Use, available on whoscored.com, checked 10 December 2026); value and wage estimates are subject to the terms of FootballTransfers and Salary Sport.


# 13 Conclusion and future work

Within two and a half seasons of verified event data, player quality, measured as possession value, travels between clubs, and no design detected an effect of the team's system on it. The best forecast for a signing is his own record shrunk toward his role's norm; his playing profile drifts toward that norm too. These conclusions are provisional in a precise sense: several confirmatory tests are registered and will run once on matches that did not exist when they were written (Table 67).


**Table 67.** Tests awaiting fresh data: what each tests, where it is registered, when it runs, and the first twelve hexadecimal digits of its registration hash.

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

1. Decroos, T., Bransen, L., Van Haaren, J., & Davis, J. (2019). Actions speak louder than goals: Valuing player actions in soccer. Proceedings of KDD '19, 1851–1861. https://doi.org/10.1145/3292500.3330758
2. Dinsdale, D., & Gallagher, J. (2022). Transfer Portal: Accurately forecasting the impact of a player transfer in soccer. arXiv:2201.11533.
3. Fernández, J., Bornn, L. and Cervone, D. (2021). A framework for the fine-grained evaluation of the instantaneous expected value of soccer possessions. Machine Learning.
4. Singh, K. (2018). Introducing Expected Threat (xT). Blog post.
5. Robberechts, P., & Davis, J. (2020). How data availability affects the ability to learn good xG models. Machine Learning and Data Mining for Sports Analytics (MLSA 2020), Springer. https://doi.org/10.1007/978-3-030-64912-8_2
6. Dixon, M. J. and Coles, S. G. (1997). Modelling association football scores and inefficiencies in the football betting market. Journal of the Royal Statistical Society: Series C (Applied Statistics).
7. Koopman, S. J. and Lit, R. (2015). A dynamic bivariate Poisson model for analysing and forecasting match results in the English Premier League. Journal of the Royal Statistical Society: Series A (Statistics in Society).
8. Kalman, R. E. (1960). A New Approach to Linear Filtering and Prediction Problems. Journal of Basic Engineering.
9. Yurko, R., Ventura, S. and Horowitz, M. (2019). nflWAR: a reproducible method for offensive player evaluation in football. Journal of Quantitative Analysis in Sports.
10. Altman, D. (n.d.). Introducing xGAR: expected goals above replacement. smarterscout (web article).
11. Pelechrinis, K. and Winston, W. (2018). A Skellam Regression Model for Quantifying Positional Value in Soccer. arXiv:1807.07536.
12. Andorra, A. and Göbel, M. (2024). Unveiling True Talent: The Soccer Factor Model for Skill Evaluation. arXiv:2412.05911.
13. Guo, C., Pleiss, G., Sun, Y. and Weinberger, K. Q. (2017). On Calibration of Modern Neural Networks. In Proceedings of the 34th International Conference on Machine Learning (ICML).
14. Efron, B. (1979). Bootstrap Methods: Another Look at the Jackknife. The Annals of Statistics.
15. Staiger, D. and Stock, J. H. (1997). Instrumental Variables Regression with Weak Instruments. Econometrica.
16. Nosek, B. A., Ebersole, C. R., DeHaven, A. C. and Mellor, D. T. (2018). The preregistration revolution. Proceedings of the National Academy of Sciences (PNAS).
17. Spearman, C. (1910). Correlation calculated from faulty data. British Journal of Psychology.
18. Brown, W. (1910). Some experimental results in the correlation of mental abilities. British Journal of Psychology.
19. Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python. Journal of Machine Learning Research.
20. Seabold, S. and Perktold, J. (2010). statsmodels: Econometric and statistical modeling with Python. In Proceedings of the 9th Python in Science Conference.


# Appendix A. Pre-registrations and amendments


**Table 68.** Every registration and amendment file: what it registers, its current sha256 (first twelve digits), the commit that first added it and that commit's date, and the recorded verdict or status. Amendments inside a file are dated in the file.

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

Table 68 lists the registrations. System-fit amendments 2 and 3 are separate commits on the v3 registration (Appendix B).


# Appendix B. Commit log


**Table 69.** Repository commit log, oldest first (hash, date, subject).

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
| a58ab20 | 2026-12-07 | Game cards for every player |
| acc05f9 | 2026-12-07 | Position relevance rules (config/position_relevance.json), written before any data check |
| f3002b7 | 2026-12-07 | Club value amendment 2 rules (post-hoc), written before re-running |
| 028d5de | 2026-12-07 | Position relevance data check, turnover cost, club value amendment 2 (post-hoc) |
| 08bdbd0 | 2026-12-07 | App v3.1: homepage routing, report fixes, Model Results, About, position relevance, club-value fixes |
| a121b2e | 2026-12-07 | App v3.2: /models and /about pages fixed (API under /api), technical Model Results, market data (FootballTransfers ETV + Salary Sport, 2026-12-07), moved-player flags, bargains, citations |
| e5837c6 | 2026-12-07 | App v3.3: full position profiles, position-based compare and players table, PAR panels follow selector, club-specific values, bargains with wages, age filter and current club |
| 9351459 | 2026-12-07 | Technical report rebuilt after App v3.3 (shows commit e5837c6) |
| 03dd798 | 2026-12-07 | v3.4: retire v2 ratings, small-pool rule, final audit |
| a52688d | 2026-12-07 | v3.4: PV card wording (pv-v1 passed; v1.1/v1.2 pending), final test run |
| 82c8c2c | 2026-12-07 | Report rebuilt at final commit |
| 8dda9d9 | 2026-12-07 | Final audit: correct the wording-fix count in the summary (document only) |
| f35ae6a | 2026-12-08 | v4 pre-registration: game state config and score-adjustment test (before results) |
| 74bf63f | 2026-12-08 | v4: game state, team behaviour by state (shots + xG), Teams & styles (clusters, manager changes), score-adjusted ratings (CV test), exploratory player game-state view |
| 1d5f5ba | 2026-12-08 | Report rebuilt at final commit |
| 1b1c953 | 2026-12-08 | v4.1 post-hoc rules: robust-only rule, FDR for player movers, block-bootstrap manager ranges (written before computing) |
| 741a491 | 2026-12-08 | v4.1: robust-only game-state findings, FDR-corrected player movers, block-bootstrap manager ranges, committed hash-update record |
| 1358981 | 2026-12-08 | Report rebuilt at final commit |
| 4734103 | 2026-12-08 | OVR v2 config (before results) |
| 5a31a35 | 2026-12-08 | v4.2: position-specific OVR v2, Contract tab, proven-only Results, remove 'too close to call', About links |
| 57c5ced | 2026-12-08 | Report rebuilt at final commit |
| c537d16 | 2026-12-08 | OVR v2 amendment 1 config (post-hoc, before results) |
| 5548580 | 2026-12-08 | v4.3: OVR v2 amendment 1 (context-free defending measures, per-group acceptance), GK and ST labels |
| 019b166 | 2026-12-08 | Report rebuilt at final commit |
| 0de3cca | 2026-12-10 | Key measures + OVR v3 config (before results) |
| 149acca | 2026-12-10 | OVR v3 amendment 1 config (post-hoc, before recomputing) |
| 2a66803 | 2026-12-10 | v5: OVR v3 (key measures, game scale vs position average), key measures across the app, bargains contract filter, About and source footer |
| 4b2514d | 2026-12-10 | Report rebuilt at final commit |
| 4fd531a | 2026-12-10 | Fill WhoScored terms reference |
| c09a21e | 2026-12-10 | Static export for public deploy |
| 5d44aba | 2026-12-10 | Public README; project notes moved to docs/ |
| 6f05c87 | 2026-12-10 | Add live URL |
| fe9c395 | 2026-12-14 | v6 definitions and pre-registration (before results) |
| 15877f4 | 2026-12-14 | v6 prereg amendment 1: own Gaussian LMM (statsmodels fails to import), before those results |
| 3175d58 | 2026-12-14 | v6: finishing and pressure (multilevel), win probability and clutch value, set pieces tab, low-block profiles, tactic fit |
| aab8f15 | 2026-12-14 | Report rebuilt at final commit |
| ec7eff9 | 2026-12-14 | Static export: v6 endpoints and pages |
| 7d70d58 | 2026-12-14 | v6 amendment 2 config (post-hoc, before recomputing) |
| 52f6e61 | 2026-12-14 | v6.1: pressure proportional check, style-shape tactic fit, labels |
| aced93d | 2026-12-14 | Report rebuilt at final commit |
| 7fec261 | 2026-12-14 | v6.2: Set Pieces section (teams and players), hide GK tactic fit, record filter threshold, borderline label |
| 12738d0 | 2026-12-14 | Report rebuilt at final commit |
| 601d4f0 | 2026-12-14 | v6.3: season-club fix, goalkeeper set-piece board, chart labelling, interactive charts across the app |
| 5278104 | 2026-12-14 | Report rebuilt at final commit |
| bbb9195 | 2026-12-15 | Club budgets and signing score configs (before results) |
| 5b1f285 | 2026-12-15 | v6.4: budget-aware recommendations, full shortlist with signing score, why-recommended section |
| d12df65 | 2026-12-15 | Report rebuilt at final commit |
| baba954 | 2026-12-15 | v6.4 static export checked: shortlists and why sections in dist, static pass recorded |
| 7d180e2 | 2026-12-17 | Shot zones config (before results) |
| 774e88a | 2026-12-17 | v6.5: shot maps and shot zones for players and teams (for and against) |
| 2fd2911 | 2026-12-17 | Report rebuilt at final commit (v6.5 section 11.11) |
| cb2801a | 2026-12-17 | v6.5 static export checked: shot maps in dist, static passes recorded |
| 69d5806 | 2026-12-17 | Shot zones amendment 1: summary-line thresholds (post-hoc, before recomputing) |
| 5d1e89f | 2026-12-17 | v6.6: summary-line thresholds, outside-wide note |
| f30a831 | 2026-12-17 | Report rebuilt at final commit (v6.6 section 11.12) |
| 61f8e8e | 2026-12-17 | v6.6 static export checked: amended lines and note in dist, static passes recorded |
| c9c14de | 2026-12-17 | Club role fit config (before results) |
| 9035040 | 2026-12-17 | v6.7: what he would add at each club, how the club plays, club role fit (every player x club) |
| f8ab599 | 2026-12-17 | Report rebuilt at final commit (v6.7 section 11.13) |
| 3aca2c0 | 2026-12-18 | v6.7 static export checked: club panels in dist, static passes recorded |
| bcc08b9 | 2026-12-18 | v6.8: panel clarity (tactic vs club fit, score context), mobile header fix |

Table 69 is generated from the repository at build time.


# Appendix C. Full results tables


**Table 70.** xG (current model) calibration on development data, ten equal-width bins.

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


**Table 71.** Style ratings, test season: one-step-ahead RMSE for every metric and baseline.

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


**Table 72.** Mover test, every secondary outcome and window: RMSE of the kept model and the baselines.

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

Table 70, Table 71 and Table 72 give the full versions of results summarised in the chapters.


# Appendix D. Reproducibility


**Table 73.** Software environment at build time (read from the running interpreter).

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

Table 73 lists the environment. Every output is rebuilt by the stage commands documented in each module's docstring, for example `python src/xg_model.py dev` then `final`, `python src/par.py`, `python src/par_v2.py par`, `python src/transitions.py build cv units variance` and `python src/promising.py build choose cv players`; the app data by `python app/build_data.py`, `app/build_data_v2.py` and `app/build_data_v3.py export`; this report by `python src/report/build_report.py`. Test-season stages refuse to run a second time, and fresh-data tests refuse to run before their gate. Settings hashes are verified before each stage, and frozen-file snapshots (data/*/prior_file_hashes.json) are checked by the test suite.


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


# Appendix F. Number provenance

Numbers in this report are not typed by hand. src/report/build_report.py reads each one from a saved output, a configuration, a model card or a pre-registration (a field of a file, a number extracted from a text field, an aggregate over a table, a stated expression of read numbers, a file hash or repository metadata) and formats it in place. The build stops on an unresolved reference, a missing value, an unreferenced figure or table, or a bare number in the prose that has no source. tests/test_report.py re-reads every number from its source and checks that it matches the printed text. Table 74 lists the sources used by each chapter (outputs by folder; configurations, model cards and pre-registrations by file). The full list, one row per number with its identifier, printed text, kind, source file and field, is written to reports/technical_report/provenance_full.csv on every build.


**Table 74.** Sources of the numbers, per chapter (generated by the build script).

| Chapter | Numbers | Sources |
|---|---|---|
| Title page and abstract | 8 | app/data/, data/par_v2/, data_version.txt |
| 1 Introduction | 36 | app/data/ |
| 3 Data | 34 | config/xg_preregistration.json, data/checks/, data_version.txt |
| 4 General methodology | 9 | config/app_v3.json, config/turnover_danger.json, data/model/, data/system_fit/ |
| 5 Action models | 143 | config/xg_model.json, config/xg_preregistration.json, config/xpass_v2_preregistration.json, data/model/, data/model/pv_v1/, data/model/pv_v1_1/, data/model/pv_v1_2/, data/model/xg_v1.1/, data/model/xg_v1.2/, data/model/xpass_v1/, data/model/xpass_v2/, data/positions/, data/positions_v2/ |
| 6 Team context | 124 | app/data/, data/context/ |
| 7 Player measurement | 1,529 | config/ovr_v2.json, config/ovr_v2_amendment_1.json, config/ovr_v3.json, config/ovr_v3_amendment_1.json, config/position_relevance.json, data/ovr_v2/, data/ovr_v2_amend1/, data/ovr_v3/, data/ovr_v3/pre_amendment_1/, data/positions/, data/positions_v2/, data/promising/, data/roles/, data/transitions/, data/turnover_danger/, derived |
| 8 System fit | 235 | app/data/, config/system_fit_v2_preregistration.json, data/model/pv_v1_2/sensitivity/, data/system_fit/, data/system_fit/movers/, derived |
| 9 Value to the club | 900 | config/bargains.json, config/club_value.json, config/club_value_amendment1.json, config/club_value_amendment2.json, config/par_diamonds_amendment1.json, data/club_value/, data/club_value/amendment2/, data/market/, data/par/, data/par_v2/ |
| 10 Game state and team style | 776 | config/game_state_prereg_v1.json, config/game_state_v1.json, config/game_state_v41_posthoc.json, data/game_state/, data/teams_v4/, data/teams_v4_1/, derived |
| 11 Finishing, pressure, set pieces and tactic fit | 373 | app/data/v64/, app/data/v65/, app/data/v66/, app/data/v67/, config/club_budgets_v1.json, config/club_role_fit_v1.json, config/shot_zones_amendment_1.json, config/shot_zones_v1.json, config/signing_score_v1.json, config/v6_amendment_2.json, config/v6_amendment_2_settings.json, config/v6_definitions.json, config/v6_prereg.json, data/v6/, reports/v6_7/ |
| 12 Discussion | 3 | app/data/, data/ovr_v2_amend1/, docs/data_terms.json |
| 13 Conclusion and future work | 36 | app/data/ |
| Appendices A-F | 663 | app/data/, config/par_diamonds.json, config/par_diamonds_amendment1.json, config/par_v2_transitions.json, config/position_models_preregistration.json, config/position_models_v2_preregistration.json, config/system_fit_preregistration.json, config/system_fit_v2_preregistration.json, config/system_fit_v3_preregistration.json, config/turnover_danger.json, config/xg_preregistration.json, config/xpass_v2_preregistration.json, data/model/xg_v1.2/, data/positions/, data/positions_v2/, data/turnover_danger/, git |
