# Model card: xG v1

- **Model version:** xg-v1
- **Data version:** pl-2024-27-v1 (from data_version.txt)
- **Training data:** 2024-25 and 2025-26: 19,178 non-penalty shots in 760 matches
- **Test data:** 2026-27: 2,712 non-penalty shots, scored once after every choice was fixed
- **Code:** src/xg_features.py (dataset), src/xg_model.py (`dev` then `final`); seed 20241

## What it predicts

The probability that a shot becomes a goal, from what is known before the ball is struck. Own goals are not
shots. Player, team and opponent identity are never features, and neither is anything that describes the
outcome (goal-mouth y/z, blocked and block location, deflection, on target, saved, the outcome itself).

## Penalties

Penalties are not modelled. Every penalty gets the conversion rate of the training seasons: 146 of
175 = **0.834** (95% Wilson interval 0.772–0.882). In the predictions
file, a penalty's xg_lo/xg_hi is the 90% bootstrap interval of that rate (development matches resampled), to match
the 90% intervals of the other shots. Penalties are excluded from training and from npxG.

## Possession definition

Used for every possession feature and unit-tested (tests/test_xg.py):

```
  Events are taken in source order within a match; meta events (cards, substitutions, formation,
  period start/end, offside-provoked, corner-awarded and other bookkeeping, see META) are skipped.
  A new possession starts at an event when
    1. it is the first in-play event of a period, or
    2. it is a restart: a pass taken as a corner, free kick, throw-in or goal kick, or a shot
       taken directly from a free kick or a penalty, or
    3. it is the first event after a goal, or
    4. a team other than the team in possession makes a controlling action (CONTROL: pass,
       ball recovery, interception, keeper pickup, claim, take-on, shot).
  Defensive touches without control (clearance, aerial, tackle, challenge, block, foul, save,
  ball touch) do not end a possession: a team that wins the second ball keeps its possession.
  How it was won: "set piece" (rule 1, 2 or 3 other than a throw-in), "throw-in", "high regain"
  (rule 4 where the start event is an interception, or the gaining team's tackle or interception
  just before it, at x >= 52.5 in the gaining team's frame), otherwise "other regain".
```

## Features kept and why

Groups kept: **BASE**. The rule: start from BASE and add G1, G2 and G3 in that order, keeping a group only
if the mean 5-fold grouped cross-validated log loss falls by at least 0.5% and the expected calibration error
(10 equal-width bins) does not rise.

Features in the main model:

- natural cubic splines (5 knots at training quantiles): distance_m, angle_rad
- categorical: body_part, situation, assist_type

Definitions: distance from the shot to the goal centre (m); visible goal angle = angle the goal mouth subtends
at the shot (radians); assist type from the assisting event (cutback = a pass from within 6 m of the byline,
inside the box width, played backwards and not chipped; then cross, through ball, other pass, other event,
none); rebound = the same team had a saved shot or a shot off the post in the previous 5 s; shot zone from the
source zone qualifier, else from coordinates. Group G2: assist start x, assist distance from the centre line,
pass length, from the byline, chipped, direct vs short corner. Group G3: log(1 + seconds since the possession
started), passes in the possession, metres progressed toward goal in the 10 s before the shot, how possession
was won, the event just before the shot, opponent defensive actions within 10 m in the 3 s before.

## Ablation (development folds only; mean ± SD across 5 folds)

| step | log loss | Brier | AUC | ECE | gain | kept | why |
|---|---|---|---|---|---|---|---|
| BASE | 0.28388 ± 0.00453 | 0.08025 ± 0.00146 | 0.7542 ± 0.0179 | 0.0104 ± 0.0034 |  | yes | starting set |
| +G1 | 0.28289 ± 0.00435 | 0.08010 ± 0.00157 | 0.7568 ± 0.0170 | 0.0085 ± 0.0019 | +0.35% | no | log loss -0.35% (< 0.5%); ECE 0.0104 -> 0.0085 (not worse) |
| +G2 | 0.28353 ± 0.00438 | 0.08014 ± 0.00133 | 0.7550 ± 0.0189 | 0.0099 ± 0.0039 | +0.12% | no | log loss -0.12% (< 0.5%); ECE 0.0104 -> 0.0099 (not worse) |
| +G3 | 0.28253 ± 0.00423 | 0.07999 ± 0.00145 | 0.7599 ± 0.0170 | 0.0091 ± 0.0014 | +0.47% | no | log loss -0.47% (< 0.5%); ECE 0.0104 -> 0.0091 (not worse) |

## Big chance

Big chance is a human label (the data provider's analyst marks the chance as big) and was tested as a separate
variant only; it is **not** in the main model. 17.6% of development shots carry it; they
convert at 0.348 vs 0.049 for the rest.

- distance + angle alone: log loss 0.29769; adding big chance: 0.26917 (9.58% better)
- selected features: log loss 0.28388; adding big chance: 0.26586 (6.35% better), AUC 0.7542 -> 0.7868, ECE 0.0104 -> 0.0079
- odds ratio of big chance with the selected features held fixed: 6.41

## Model choice

Candidates on the selected features: (a) the logistic regression above (L2, C = 1, standardised design);
(b) gradient boosting with xG constrained to be non-increasing in distance, tuned on a small grid inside the
same 5 folds. LightGBM is not installed and could not be installed without network access, so (b) is
scikit-learn's HistGradientBoostingClassifier, the same histogram-based gradient boosting algorithm, with a
monotonic constraint on distance, native categorical splits, l2_regularization 1, learning rate 0.05, no early
stopping. Rule: choose (b) only if its log loss is at least 1% better and its ECE is no worse.

| max_iter | max_leaf_nodes | min_samples_leaf | log_loss | ece |
|---|---|---|---|---|
| 150 | 8 | 50 | 0.28358 | 0.00803 |
| 150 | 8 | 200 | 0.28377 | 0.00972 |
| 150 | 16 | 50 | 0.28459 | 0.00819 |
| 150 | 16 | 200 | 0.28486 | 0.00932 |
| 300 | 8 | 50 | 0.28494 | 0.00929 |
| 300 | 8 | 200 | 0.28498 | 0.00934 |
| 300 | 16 | 50 | 0.28694 | 0.00976 |
| 300 | 16 | 200 | 0.28697 | 0.01122 |

**Chosen: logistic regression.** gradient boosting log loss 0.28358 vs logistic 0.28388 (+0.11% better; rule needs >= 1%); ECE 0.0080 vs 0.0104 (no worse). Chose the logistic regression.

The context variant is the chosen model plus CONTEXT (score state for the shooting team, minute, home/away,
players on the pitch for each team). It is reported, never used as the main xG.

## Development cross-validation (out-of-fold, development seasons)

| model | log loss | Brier | AUC | ECE |
|---|---|---|---|---|
| chosen main model | 0.28388 | 0.08025 | 0.75421 | 0.01044 |
| context variant | 0.28415 | 0.08029 | 0.75327 | 0.00968 |
| baseline: distance + angle | 0.29769 | 0.08370 | 0.70952 | 0.00653 |
| baseline: training mean rate | 0.32784 | 0.09100 | 0.50000 | 0.00400 |

## Test season 2026-27 (scored once)

| model | log loss | Brier | AUC | ECE |
|---|---|---|---|---|
| chosen main model | 0.26601 | 0.07406 | 0.74690 | 0.00708 |
| context variant | 0.26581 | 0.07404 | 0.74786 | 0.00913 |
| baseline: distance + angle | 0.28028 | 0.07703 | 0.69074 | 0.00896 |
| baseline: training mean rate | 0.30238 | 0.08171 | 0.50000 | 0.01161 |

Test season: 243 non-penalty goals vs 257.7 npxG.

## Calibration (10 equal-width bins)

Plots with bin counts: data/model/plots/calibration_dev_oof.png and calibration_test.png.

Development, out-of-fold:

| bin | n | observed | predicted |
|---|---|---|---|
| 0.0-0.1 | 13305 | 0.049 | 0.052 |
| 0.1-0.2 | 3692 | 0.152 | 0.138 |
| 0.2-0.3 | 1164 | 0.252 | 0.242 |
| 0.3-0.4 | 479 | 0.347 | 0.346 |
| 0.4-0.5 | 254 | 0.390 | 0.446 |
| 0.5-0.6 | 142 | 0.486 | 0.545 |
| 0.6-0.7 | 67 | 0.672 | 0.643 |
| 0.7-0.8 | 45 | 0.689 | 0.741 |
| 0.8-0.9 | 23 | 0.870 | 0.849 |
| 0.9-1.0 | 7 | 0.857 | 0.919 |

Test season:

| bin | n | observed | predicted |
|---|---|---|---|
| 0.0-0.1 | 1969 | 0.049 | 0.051 |
| 0.1-0.2 | 469 | 0.139 | 0.138 |
| 0.2-0.3 | 144 | 0.215 | 0.244 |
| 0.3-0.4 | 67 | 0.358 | 0.338 |
| 0.4-0.5 | 28 | 0.286 | 0.450 |
| 0.5-0.6 | 14 | 0.357 | 0.552 |
| 0.6-0.7 | 12 | 0.500 | 0.646 |
| 0.7-0.8 | 2 | 1.000 | 0.763 |
| 0.8-0.9 | 7 | 0.714 | 0.839 |

Notes:

- ECE in the ablation and comparison tables is the mean of the five per-fold ECEs; pooled over all
  out-of-fold predictions it is 0.0068 (the plot's figure). Per-fold ECE is noisier
  because each fold has about 3,800 shots.
- Below xG 0.4 (about 98% of test shots) observed and predicted rates agree to within 0.03 in both
  development and test. Above 0.4 the test season has 63 shots and the model over-predicts there
  (26 goals vs 35.5 expected); the bins are small and their
  intervals in the plot are wide.
- The rule was applied as written: G3 (+0.47%) and G1 (+0.35%) both improved log loss and ECE but missed the
  0.5% threshold, so neither is in v1. Adding groups one at a time means they were not tested together.

## Uncertainty

200 refits of the main model on development matches drawn with replacement (seed 20242).
- Per shot: xg_lo/xg_hi are the 5th and 95th percentiles of that shot's bootstrap predictions. For a
  development shot only the refits whose sample did not contain its match are used (out-of-bag), so no
  shot's interval comes from a model that saw it.
- Player-season and team-season: each bootstrap refit gives a set of shot probabilities (its spread on the
  logit scale, centred on the reported xG); npxg_lo/npxg_hi is the 90% interval of the total over refits
  (model uncertainty only). For goals, 10 Bernoulli outcomes are drawn per refit (2,000
  draws), combining model uncertainty and outcome randomness; np_goals_pred_lo/hi is the 90% interval of
  simulated goals, and gmx_lo/gmx_hi = actual non-penalty goals minus that interval. If gmx_lo..gmx_hi
  contains 0, the goals-minus-xG gap is within what noise produces (gap_beyond_noise = False).

## Outputs

- data/model/xg_shots.parquet: the shot dataset (features, penalties flagged)
- data/model/xg_shot_predictions.parquet: every shot of every season; development seasons out-of-fold
- data/model/player_season_xg.parquet: npxG, npxG per 90, xA, goals minus xG with interval; joins
  player_tables/player_season on season x player_id x team (ALL rows for mid-season movers)
- data/model/team_match_xg.parquet, team_season_xg.parquet

## Known limits

- No defender or goalkeeper positions: the event data has no freeze frame, so pressure is a proxy (opponent
  defensive actions near the shot) and the keeper's position is unknown.
- Big chance is a human label made with hindsight of the whole move; it is kept out of the main model.
- Assist type and possession features depend on the provider's event coding; cutback and possession are our
  own definitions (above).
- Three seasons of one league; the test season is a part-season (100 matches).
- Shots are assumed independent within a match when simulating outcomes.

---

# xG v1.1

- **Model version:** xg-v1.1 (v1 above is kept unchanged; v1.1 outputs are in data/model/xg_v1.1/)
- **Data version:** pl-2024-27-v1
- **Current model:** config/xg_model.json names the model the app and later work should read.
- **Code:** src/xg_v11.py (`select`, then `final`), reusing src/xg_model.py and src/xg_features.py

## Why the selection rule changed

v1 kept a group only if it cut mean log loss by at least 0.5%. G1 (0.35%) and G3 (0.47%) improved log loss and
calibration but missed that size threshold, so v1 used BASE only. The threshold rewards the size of an
average gain, not its reliability. v1.1 asks for consistency instead: a group is kept if it lowers log loss
in **all 5** folds and does not raise the pooled out-of-fold ECE by more than 0.002. Groups are added by
forward selection: at each step every remaining group is tried and the one with the largest mean gain that
meets the rule is added, until none does. Same 5 grouped folds and seed as v1; development seasons only.

## Forward selection (change in log loss per fold; negative = better)

| step | base | + group | fold 1 Δ | fold 2 Δ | fold 3 Δ | fold 4 Δ | fold 5 Δ | folds better | mean gain | pooled ECE Δ | meets rule | added |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | BASE | G1 | -0.00079 | -0.00150 | -0.00128 | -0.00048 | -0.00091 | 5/5 | +0.35% | -0.0019 | yes | no |
| 1 | BASE | G2 | -0.00085 | -0.00020 | +0.00052 | -0.00003 | -0.00116 | 4/5 | +0.12% | +0.0001 | no | no |
| 1 | BASE | G3 | -0.00233 | -0.00137 | -0.00121 | -0.00001 | -0.00182 | 5/5 | +0.47% | -0.0013 | yes | **yes** |
| 2 | BASE+G3 | G1 | -0.00083 | -0.00139 | -0.00096 | -0.00031 | -0.00089 | 5/5 | +0.31% | -0.0006 | yes | **yes** |
| 2 | BASE+G3 | G2 | -0.00041 | -0.00020 | +0.00067 | +0.00005 | -0.00136 | 3/5 | +0.09% | -0.0004 | no | no |
| 3 | BASE+G3+G1 | G2 | -0.00056 | +0.00008 | +0.00064 | +0.00034 | -0.00093 | 2/5 | +0.03% | -0.0000 | no | no |

**Groups kept: BASE, G3, G1.**

Fixed combinations, for reference (against BASE):

| combination | fold 1 Δ | fold 2 Δ | fold 3 Δ | fold 4 Δ | fold 5 Δ | mean gain vs BASE | log loss | AUC | pooled ECE | meets rule vs BASE |
|---|---|---|---|---|---|---|---|---|---|---|
| BASE+G1+G3 | -0.00316 | -0.00276 | -0.00216 | -0.00032 | -0.00271 | +0.78% | 0.28166 ± 0.00400 | 0.7621 | 0.0050 | yes |
| BASE+G1+G2+G3 | -0.00373 | -0.00268 | -0.00152 | +0.00002 | -0.00364 | +0.81% | 0.28157 ± 0.00396 | 0.7621 | 0.0049 | no |

## Feature level

Coefficients on the raw scale (log-odds per unit, or vs the reference level), fitted in each of the 5
training folds. Spline terms for distance and angle are not shown.

| group | column | mean | std | min | max | odds_ratio | same_sign_all_folds |
|---|---|---|---|---|---|---|---|
| BASE | assist_type=cross | -0.812 | 0.074 | -0.889 | -0.712 | 0.444 | True |
| BASE | assist_type=cutback | -0.430 | 0.046 | -0.471 | -0.379 | 0.651 | True |
| BASE | assist_type=none | -0.192 | 0.103 | -0.338 | -0.081 | 0.825 | True |
| BASE | assist_type=other | -0.424 | 0.085 | -0.542 | -0.309 | 0.655 | True |
| BASE | assist_type=through ball | 0.801 | 0.031 | 0.772 | 0.838 | 2.228 | True |
| BASE | body_part=head | -0.745 | 0.025 | -0.779 | -0.713 | 0.475 | True |
| BASE | body_part=left foot | -0.039 | 0.039 | -0.099 | -0.002 | 0.961 | True |
| BASE | body_part=other | -0.724 | 0.181 | -0.955 | -0.566 | 0.485 | True |
| BASE | situation=corner | -0.146 | 0.057 | -0.230 | -0.077 | 0.864 | True |
| BASE | situation=direct free kick | 0.672 | 1.445 | -1.895 | 1.508 | 1.958 | False |
| BASE | situation=fast break | 0.290 | 0.057 | 0.210 | 0.364 | 1.337 | True |
| BASE | situation=other set piece | -0.111 | 0.020 | -0.131 | -0.078 | 0.895 | True |
| G1 | first_time | 0.116 | 0.030 | 0.068 | 0.150 | 1.123 | True |
| G1 | individual_play | 0.131 | 0.029 | 0.103 | 0.170 | 1.140 | True |
| G1 | rebound | -0.044 | 0.146 | -0.249 | 0.134 | 0.957 | False |
| G1 | shot_zone=box wide | -0.418 | 0.065 | -0.529 | -0.374 | 0.658 | True |
| G1 | shot_zone=outside box | 0.012 | 0.070 | -0.071 | 0.094 | 1.012 | False |
| G1 | shot_zone=six-yard box | -0.428 | 0.071 | -0.508 | -0.350 | 0.652 | True |
| G1 | volley | -0.482 | 0.037 | -0.527 | -0.426 | 0.617 | True |
| G3 | poss_passes | 0.002 | 0.004 | -0.002 | 0.009 | 1.002 | False |
| G3 | poss_seconds_log | 0.055 | 0.034 | 0.007 | 0.103 | 1.057 | True |
| G3 | pressure_3s | -0.357 | 0.041 | -0.400 | -0.300 | 0.700 | True |
| G3 | prev_event=cross | 0.379 | 0.062 | 0.271 | 0.430 | 1.461 | True |
| G3 | prev_event=foul won | 0.274 | 1.397 | -0.592 | 2.725 | 1.315 | False |
| G3 | prev_event=opp clearance/duel | 0.035 | 0.091 | -0.103 | 0.135 | 1.036 | False |
| G3 | prev_event=opp keeper | 0.088 | 0.189 | -0.147 | 0.301 | 1.092 | False |
| G3 | prev_event=own shot | -0.055 | 0.122 | -0.241 | 0.076 | 0.946 | False |
| G3 | prev_event=own touch/aerial | 0.308 | 0.130 | 0.194 | 0.456 | 1.361 | True |
| G3 | prev_event=regain | 0.723 | 0.134 | 0.564 | 0.898 | 2.060 | True |
| G3 | prev_event=set piece pass | -0.032 | 0.148 | -0.260 | 0.132 | 0.969 | False |
| G3 | prev_event=take-on | 0.312 | 0.051 | 0.232 | 0.369 | 1.366 | True |
| G3 | progress_10s | 0.004 | 0.001 | 0.003 | 0.005 | 1.004 | True |
| G3 | won_by=high regain | 0.136 | 0.083 | 0.049 | 0.238 | 1.146 | True |
| G3 | won_by=set piece | -0.032 | 0.024 | -0.054 | 0.009 | 0.969 | False |
| G3 | won_by=throw-in | -0.325 | 0.046 | -0.362 | -0.259 | 0.723 | True |

Single-feature drops (only features in the added groups; a feature is dropped only if removing it lowers
log loss in all 5 folds):

| feature | group | folds better without it | mean gain if dropped | dropped |
|---|---|---|---|---|
| won_by | G3 | 1/5 | -0.086% | no |
| prev_event | G3 | 3/5 | +0.083% | no |
| shot_zone | G1 | 0/5 | -0.135% | no |
| poss_seconds_log | G3 | 1/5 | +0.018% | no |
| poss_passes | G3 | 3/5 | +0.021% | no |
| progress_10s | G3 | 1/5 | -0.044% | no |
| pressure_3s | G3 | 1/5 | -0.172% | no |
| first_time | G1 | 1/5 | -0.014% | no |
| volley | G1 | 0/5 | -0.241% | no |
| individual_play | G1 | 2/5 | -0.011% | no |
| rebound | G1 | 5/5 | +0.065% | yes |
| won_by | G3 | 1/5 | -0.086% | no |
| prev_event | G3 | 3/5 | +0.053% | no |
| shot_zone | G1 | 0/5 | -0.137% | no |
| poss_seconds_log | G3 | 1/5 | +0.022% | no |
| poss_passes | G3 | 2/5 | +0.023% | no |
| progress_10s | G3 | 1/5 | -0.044% | no |
| pressure_3s | G3 | 1/5 | -0.180% | no |
| first_time | G1 | 1/5 | -0.013% | no |
| volley | G1 | 0/5 | -0.240% | no |
| individual_play | G1 | 2/5 | -0.013% | no |

Features in the v1.1 main model:

- natural cubic splines: distance_m, angle_rad
- numeric: poss_seconds_log, poss_passes, progress_10s, pressure_3s
- binary: first_time, volley, individual_play
- categorical: body_part, situation, assist_type, won_by, prev_event, shot_zone

Overlap (on the design with raw distance and angle, dummies for categories; reported, nothing dropped for it):

Pairs with |r| > 0.8:

| a | b | r |
|---|---|---|
| situation=direct free kick | prev_event=foul won | 0.969 |

VIF above 10:

| column | vif |
|---|---|
| situation=direct free kick | 17.8 |
| prev_event=foul won | 17.8 |

## Model comparison

Logistic regression vs gradient boosting (scikit-learn HistGradientBoosting, as in v1; xG non-increasing in
distance), grid extended to smaller models (4 and 6 leaves, 100 trees):

| max_iter | max_leaf_nodes | min_samples_leaf | log_loss | pooled_ece |
|---|---|---|---|---|
| 100 | 4 | 50 | 0.28209 | 0.01104 |
| 100 | 4 | 200 | 0.28202 | 0.01000 |
| 100 | 6 | 50 | 0.28015 | 0.00793 |
| 100 | 6 | 200 | 0.28024 | 0.00739 |
| 100 | 8 | 50 | 0.27960 | 0.00592 |
| 100 | 8 | 200 | 0.27982 | 0.00540 |
| 100 | 16 | 50 | 0.27961 | 0.00284 |
| 100 | 16 | 200 | 0.27986 | 0.00354 |
| 150 | 4 | 50 | 0.28071 | 0.00830 |
| 150 | 4 | 200 | 0.28060 | 0.00809 |
| 150 | 6 | 50 | 0.27930 | 0.00555 |
| 150 | 6 | 200 | 0.27967 | 0.00477 |
| 150 | 8 | 50 | 0.27934 | 0.00535 |
| 150 | 8 | 200 | 0.27941 | 0.00417 |
| 150 | 16 | 50 | 0.27978 | 0.00386 |
| 150 | 16 | 200 | 0.28015 | 0.00507 |
| 300 | 4 | 50 | 0.27944 | 0.00596 |
| 300 | 4 | 200 | 0.27948 | 0.00419 |
| 300 | 6 | 50 | 0.27899 | 0.00307 |
| 300 | 6 | 200 | 0.27934 | 0.00310 |
| 300 | 8 | 50 | 0.27991 | 0.00377 |
| 300 | 8 | 200 | 0.27958 | 0.00394 |
| 300 | 16 | 50 | 0.28219 | 0.00754 |
| 300 | 16 | 200 | 0.28232 | 0.00734 |

best boosting (max_iter 300, 6 leaves, min leaf 50) log loss 0.27899 vs logistic 0.28147 (+0.88%; needs >= 1%); pooled ECE 0.0031 vs 0.0052. Chose the logistic regression.

## Variants (all on the chosen features)

- **xg** (main): the chosen model. Used for npxG, xA and finishing (goals minus xG).
- **xg_bigchance**: main + the big-chance label. **Analysis only; never used for finishing ratings.** The
  label is a human judgment made by the data provider's analyst, and it may be influenced by how the chance
  ended (a shot that goes in is easier to call a big chance in hindsight), so a model that uses it partly
  sees the outcome.
- **xg_context**: main + CONTEXT (score state, minute, home/away, players on the pitch for each team).

Development cross-validation (out-of-fold):

| model | log loss | Brier | AUC | ECE (fold mean) | ECE (pooled) |
|---|---|---|---|---|---|
| main (xg) | 0.28147 | 0.07980 | 0.76243 | 0.00929 | 0.00515 |
| xg_bigchance (analysis only) | 0.26533 | 0.07516 | 0.78987 | 0.00703 | 0.00358 |
| xg_context | 0.28174 | 0.07985 | 0.76133 | 0.00924 | 0.00525 |
| baseline: distance + angle | 0.29769 | 0.08370 | 0.70952 | 0.00653 | 0.00374 |
| baseline: training mean rate | 0.32784 | 0.09100 | 0.50000 | 0.00400 | 0.00269 |

## High-xG check (development data, out-of-fold, before the test season was scored)

90% interval = 5th to 95th percentile of goals simulated from the predicted probabilities (outcome
randomness only).

| bin | split | shots | goals | predicted | lo90 | hi90 | verdict |
|---|---|---|---|---|---|---|---|
| 0.4-0.6 | all | 399 | 171 | 190.91 | 175.00 | 207.00 | over-predicts beyond interval |
| 0.4-0.6 | body: head | 45 | 27 | 21.66 | 16.00 | 27.00 | within interval |
| 0.4-0.6 | body: left foot | 127 | 53 | 60.86 | 52.00 | 70.00 | within interval |
| 0.4-0.6 | body: other | 7 | 4 | 3.73 | 2.00 | 6.00 | within interval |
| 0.4-0.6 | body: right foot | 220 | 87 | 104.65 | 93.00 | 117.00 | over-predicts beyond interval |
| 0.4-0.6 | rebound | 75 | 36 | 35.92 | 29.00 | 43.00 | within interval |
| 0.4-0.6 | not rebound | 324 | 135 | 154.99 | 140.00 | 170.00 | over-predicts beyond interval |
| 0.6-0.8 | all | 126 | 76 | 86.45 | 78.00 | 95.00 | over-predicts beyond interval |
| 0.6-0.8 | body: head | 14 | 8 | 9.90 | 7.00 | 13.00 | within interval |
| 0.6-0.8 | body: left foot | 40 | 24 | 27.09 | 22.00 | 32.00 | within interval |
| 0.6-0.8 | body: other | 1 | 0 | 0.65 | 0.00 | 1.00 | within interval |
| 0.6-0.8 | body: right foot | 71 | 44 | 48.80 | 42.00 | 55.00 | within interval |
| 0.6-0.8 | rebound | 44 | 29 | 30.22 | 25.00 | 35.00 | within interval |
| 0.6-0.8 | not rebound | 82 | 47 | 56.22 | 49.00 | 63.00 | over-predicts beyond interval |
| 0.8-1.0 | all | 40 | 35 | 35.30 | 32.00 | 38.00 | within interval |
| 0.8-1.0 | body: head | 4 | 3 | 3.57 | 2.00 | 4.00 | within interval |
| 0.8-1.0 | body: left foot | 15 | 12 | 13.11 | 11.00 | 15.00 | within interval |
| 0.8-1.0 | body: other | 1 | 1 | 0.91 | 0.00 | 1.00 | within interval |
| 0.8-1.0 | body: right foot | 20 | 19 | 17.71 | 15.00 | 20.00 | within interval |
| 0.8-1.0 | rebound | 14 | 12 | 12.52 | 10.00 | 14.00 | within interval |
| 0.8-1.0 | not rebound | 26 | 23 | 22.79 | 20.00 | 25.00 | within interval |

The main model over-predicts beyond the interval in at least one bin, so an isotonic-calibrated
alternative was fitted (isotonic regression on inner out-of-fold predictions of each training fold,
bounded to 0.001-0.999). Pooled out-of-fold log loss 0.28189 vs 0.28145, ECE 0.0053 vs 0.0052: **not kept** (it must improve both).

## Test season: 2026-27, second look (the season was used once for v1)

Every choice above was fixed and its settings hashed (data/model/xg_v1.1/test_scored.json) before 2026-27
was scored, once, by models refitted once on all development data. 2026-27 was already scored once for v1,
so these are not untouched test results: the v1 result was known when v1.1's rule was revised.

| model | log loss v1.1 | log loss v1 | Brier v1.1 | Brier v1 | AUC v1.1 | AUC v1 | ECE v1.1 | ECE v1 |
|---|---|---|---|---|---|---|---|---|
| main (xg) | 0.26127 | 0.26601 | 0.07277 | 0.07406 | 0.75838 | 0.74690 | 0.00916 | 0.00708 |
| xg_bigchance (analysis only) | 0.24607 |  | 0.06921 |  | 0.79749 |  | 0.01156 |  |
| xg_context | 0.26111 | 0.26581 | 0.07274 | 0.07404 | 0.75903 | 0.74786 | 0.01271 | 0.00913 |
| baseline: distance + angle | 0.28028 | 0.28028 | 0.07703 | 0.07703 | 0.69074 | 0.69074 | 0.00896 | 0.00896 |
| baseline: training mean rate | 0.30238 | 0.30238 | 0.08171 | 0.08171 | 0.50000 | 0.50000 | 0.01161 | 0.01161 |

2026-27, second look (the season was used once for v1): 243 non-penalty goals vs 257.9 npxG (v1: 257.7).

Calibration, main model (10 equal-width bins); plots in data/model/xg_v1.1/plots/:

Development, out-of-fold:

| bin | n | observed | predicted |
|---|---|---|---|
| 0.0-0.1 | 13345 | 0.049 | 0.050 |
| 0.1-0.2 | 3561 | 0.143 | 0.140 |
| 0.2-0.3 | 1165 | 0.275 | 0.244 |
| 0.3-0.4 | 542 | 0.334 | 0.344 |
| 0.4-0.5 | 267 | 0.386 | 0.445 |
| 0.5-0.6 | 132 | 0.515 | 0.545 |
| 0.6-0.7 | 79 | 0.595 | 0.648 |
| 0.7-0.8 | 47 | 0.617 | 0.750 |
| 0.8-0.9 | 27 | 0.852 | 0.860 |
| 0.9-1.0 | 13 | 0.923 | 0.929 |

2026-27, second look (the season was used once for v1):

| bin | n | observed | predicted |
|---|---|---|---|
| 0.0-0.1 | 1961 | 0.044 | 0.048 |
| 0.1-0.2 | 469 | 0.143 | 0.139 |
| 0.2-0.3 | 140 | 0.207 | 0.247 |
| 0.3-0.4 | 73 | 0.384 | 0.342 |
| 0.4-0.5 | 32 | 0.344 | 0.444 |
| 0.5-0.6 | 14 | 0.429 | 0.558 |
| 0.6-0.7 | 10 | 0.500 | 0.621 |
| 0.7-0.8 | 7 | 0.714 | 0.734 |
| 0.8-0.9 | 4 | 0.750 | 0.863 |
| 0.9-1.0 | 2 | 1.000 | 0.920 |

## Outputs

- data/model/xg_v1.1/xg_shot_predictions.parquet: event_uid, season, xg, xg_lo, xg_hi, xg_bigchance, xg_context,
  model_version, data_version; all seasons, development seasons out-of-fold; penalties as in v1
- data/model/xg_v1.1/player_season_xg.parquet, team_match_xg.parquet, team_season_xg.parquet: v1's columns plus
  big-chance xG totals; finishing columns use the main xg only
- intervals: 200 bootstrap refits of the main model, as in v1

---

# xG v1.2

- **Model version:** xg-v1.2; v1 and v1.1 above and their outputs are unchanged.
- **Data version:** pl-2024-27-v1
- **Test status:** pending: clean test on 2026-27 matches from round 11 onwards, not yet saved. 2026-27 was scored for v1 and again for v1.1, so it is not used here.
  src/xg_v12.py refuses to score any 2026-27 match from rounds 1-10 for xg-v1.2. 2026-27 predictions are stored for the app and marked "not evaluated".
- **Every choice below was made on development data** (2024-25 and 2025-26), same 5 grouped folds and seed.

## Free-kick fix

- A direct free kick is defined only by the DirectFreekick qualifier on the shot. (The situation feature already matched the qualifier exactly; the definition is now explicit in code and tested.)
- "foul won" is no longer a level of the previous-event feature: it is merged into "other" (with the single
  "none" case), because a foul just before the shot duplicates the free-kick flag (v1.1: r = 0.97, VIF 17.8).
  Merging alone did not help: "other" then held 99.8% fouls before free kicks and kept its own column, so the
  pair stayed at r = 0.97 / VIF 17.8 and the free-kick coefficient still swung between folds (-1.9 to +1.5,
  offset by +2.7 to -0.6 on "other"). Making "other" alone the reference level was tried next: it is only 3% of
  shots, so the remaining indicators sum to "not a free kick" and their VIFs reach 177. So "other" is merged
  into the reference level together with "pass": the previous event is coded as one indicator per level
  except pass/other (v1's design code is not changed). A free kick after a foul now carries only the
  free-kick flag; its coefficient is +0.72 to +1.17 across the 5 training folds.
- 31 development shots (32 in all seasons) are direct free kicks that follow a pass or touch, not a foul. They stay direct free kicks; their previous event keeps its own level. In
  v1.1 the unstable free-kick coefficient, offset by "foul won", gave some of them xG near zero:

| season | minute | player_name | team | prev_event | prev_event_v12 | distance_m | goal | xg_v1.1 | xg_v1.2_A |
|---|---|---|---|---|---|---|---|---|---|
| 2024-25 | 31.000 | Trent Alexander-Arnold | Liverpool | set piece pass | set piece pass | 24.180 | 0 | 0.121 | 0.093 |
| 2024-25 | 17.000 | Emmanuel Agbadou | Wolves | set piece pass | set piece pass | 31.450 | 0 | 0.085 | 0.091 |
| 2024-25 | 62.000 | Ilkay Gündogan | Man City | set piece pass | set piece pass | 19.180 | 0 | 0.209 | 0.143 |
| 2024-25 | 14.000 | Dominik Szoboszlai | Liverpool | opp clearance/duel | opp clearance/duel | 22.890 | 0 | 0.005 | 0.065 |
| 2024-25 | 35.000 | Marco Asensio | Aston Villa | pass | pass | 26.990 | 0 | 0.097 | 0.072 |
| 2024-25 | 76.000 | James Maddison | Tottenham | own touch/aerial | own touch/aerial | 22.250 | 0 | 0.137 | 0.093 |
| 2024-25 | 65.000 | Enzo Fernández | Chelsea | pass | pass | 21.510 | 0 | 0.007 | 0.089 |
| 2024-25 | 59.000 | Kevin De Bruyne | Man City | pass | pass | 26.130 | 0 | 0.112 | 0.074 |
| 2024-25 | 16.000 | Matheus Cunha | Wolves | own touch/aerial | own touch/aerial | 27.560 | 0 | 0.106 | 0.066 |
| 2024-25 | 60.000 | Andreas Pereira | Fulham | set piece pass | set piece pass | 19.950 | 0 | 0.190 | 0.137 |
| 2024-25 | 65.000 | Harvey Elliott | Liverpool | set piece pass | set piece pass | 24.300 | 0 | 0.122 | 0.080 |
| 2024-25 | 94.000 | Anthony Elanga | Nottingham Forest | own touch/aerial | own touch/aerial | 28.920 | 0 | 0.097 | 0.064 |
| 2024-25 | 59.000 | Omari Hutchinson | Ipswich | own touch/aerial | own touch/aerial | 25.030 | 0 | 0.117 | 0.074 |
| 2024-25 | 29.000 | Phil Foden | Man City | own touch/aerial | own touch/aerial | 29.420 | 0 | 0.004 | 0.052 |
| 2024-25 | 72.000 | Jordan Ayew | Leicester | pass | pass | 27.440 | 0 | 0.110 | 0.073 |
| 2024-25 | 41.000 | John McGinn | Aston Villa | pass | pass | 19.000 | 0 | 0.188 | 0.144 |
| 2024-25 | 67.000 | Lucas Paquetá | West Ham | set piece pass | set piece pass | 24.160 | 0 | 0.110 | 0.085 |
| 2025-26 | 50.000 | Marcus Tavernier | Bournemouth | set piece pass | set piece pass | 20.420 | 0 | 0.202 | 0.138 |
| 2025-26 | 64.000 | Reece James | Chelsea | pass | pass | 22.960 | 0 | 0.005 | 0.059 |
| 2025-26 | 51.000 | Pedro Neto | Chelsea | set piece pass | set piece pass | 21.270 | 1 | 0.005 | 0.056 |
| 2025-26 | 64.000 | Raúl Jiménez | Fulham | own touch/aerial | own touch/aerial | 24.900 | 0 | 0.121 | 0.077 |
| 2025-26 | 7.000 | James Garner | Everton | own touch/aerial | own touch/aerial | 25.900 | 0 | 0.078 | 0.052 |
| 2025-26 | 22.000 | Enzo Fernández | Chelsea | pass | pass | 25.700 | 0 | 0.101 | 0.109 |
| 2025-26 | 79.000 | Dominik Szoboszlai | Liverpool | set piece pass | set piece pass | 26.510 | 1 | 0.004 | 0.054 |
| 2025-26 | 33.000 | Tijjani Reijnders | Man City | set piece pass | set piece pass | 28.230 | 0 | 0.094 | 0.072 |
| 2025-26 | 33.000 | Morgan Gibbs-White | Nottingham Forest | set piece pass | set piece pass | 24.190 | 1 | 0.005 | 0.055 |
| 2025-26 | 76.000 | Yéremy Pino | Crystal Palace | opp clearance/duel | opp clearance/duel | 23.910 | 0 | 0.101 | 0.067 |
| 2025-26 | 18.000 | Murillo | Nottingham Forest | set piece pass | set piece pass | 23.760 | 0 | 0.131 | 0.092 |
| 2025-26 | 32.000 | Morgan Gibbs-White | Nottingham Forest | set piece pass | set piece pass | 25.490 | 0 | 0.120 | 0.079 |
| 2025-26 | 46.000 | Lewis Hall | Newcastle | set piece pass | set piece pass | 26.820 | 0 | 0.100 | 0.077 |
| 2025-26 | 28.000 | Phil Foden | Man City | own touch/aerial | own touch/aerial | 28.990 | 0 | 0.004 | 0.053 |

VIF after the fix (design with raw distance and angle; top 8):

| column | vif |
|---|---|
| assist_type=cross | 7.53 |
| distance_m | 6.78 |
| prev_opp_clearance_duel | 6.65 |
| assist_type=none | 6.05 |
| prev_cross | 5.36 |
| poss_seconds_log | 4.55 |
| shot_zone=outside box | 4.54 |
| assist_type=other | 4.23 |

No pair of columns has |r| > 0.8.

## Candidates (development, out-of-fold)

- **A**: v1.1's logistic regression, refitted after the fix (BASE + G3 + G1 without rebound).
- **B**: A plus interactions, each added only if it lowers log loss in all 5 folds:

| interaction | fold 1 Δ | fold 2 Δ | fold 3 Δ | fold 4 Δ | fold 5 Δ | folds better | kept |
|---|---|---|---|---|---|---|---|
| distance x body part | -0.00115 | -0.00122 | +0.00094 | -0.00126 | -0.00048 | 4/5 | no |
| distance x previous event | +0.00019 | +0.00075 | -0.00035 | -0.00039 | +0.00021 | 2/5 | no |
| distance x volley | -0.00010 | -0.00008 | +0.00028 | +0.00011 | -0.00014 | 3/5 | no |
| six-yard box x pressure | +0.00012 | -0.00004 | -0.00005 | +0.00005 | +0.00003 | 2/5 | no |

- **C**: HistGradientBoosting (xG non-increasing in distance), settings tuned inside each outer training fold on
  an inner split (20% of the training matches held out), over 36 settings: 200/400/800 trees,
  4/8/12 leaves, minimum leaf 30/100, learning rate 0.03/0.1. The outer fold is never seen by tuning.

| fold | max_iter | max_leaf_nodes | min_samples_leaf | learning_rate | inner LL |
|---|---|---|---|---|---|
| 1 | 200 | 8 | 30 | 0.0300 | 0.2884 |
| 2 | 200 | 12 | 100 | 0.0300 | 0.2962 |
| 3 | 200 | 12 | 100 | 0.0300 | 0.2892 |
| 4 | 800 | 8 | 100 | 0.0300 | 0.2973 |
| 5 | 200 | 12 | 100 | 0.0300 | 0.2634 |

- **D**: C with calibration fitted inside each training fold: the tuned model is fitted on the inner
  training part, the calibrator (isotonic, or Platt on the logit) on its inner validation part, then the
  model is refitted on the whole training fold and the calibrator applied.

| candidate | fold 1 LL | fold 2 LL | fold 3 LL | fold 4 LL | fold 5 LL | pooled LL | Brier | AUC | pooled ECE |
|---|---|---|---|---|---|---|---|---|---|
| A | 0.28298 | 0.28770 | 0.27697 | 0.27841 | 0.27921 | 0.28102 | 0.07976 | 0.76329 | 0.00520 |
| B | 0.28298 | 0.28770 | 0.27697 | 0.27841 | 0.27921 | 0.28102 | 0.07976 | 0.76329 | 0.00520 |
| C | 0.27912 | 0.28473 | 0.27637 | 0.28006 | 0.28045 | 0.28012 | 0.07952 | 0.76563 | 0.00324 |
| D-isotonic | 0.27942 | 0.28482 | 0.27840 | 0.28642 | 0.28409 | 0.28262 | 0.07994 | 0.76156 | 0.00479 |
| D-Platt | 0.27984 | 0.28505 | 0.27659 | 0.28056 | 0.28053 | 0.28049 | 0.07962 | 0.76463 | 0.00384 |

## High-xG check per candidate (90% interval of goals from the predicted probabilities)

**A**

| bin | split | shots | goals | predicted | lo90 | hi90 | verdict |
|---|---|---|---|---|---|---|---|
| 0.4-0.6 | all | 401 | 173 | 191.89 | 175.00 | 208.00 | over-predicts beyond interval |
| 0.4-0.6 | body: head | 45 | 27 | 21.66 | 16.00 | 27.00 | within interval |
| 0.4-0.6 | body: left foot | 128 | 54 | 61.25 | 52.00 | 71.00 | within interval |
| 0.4-0.6 | body: other | 7 | 4 | 3.73 | 2.00 | 6.00 | within interval |
| 0.4-0.6 | body: right foot | 221 | 88 | 105.25 | 93.00 | 118.00 | over-predicts beyond interval |
| 0.4-0.6 | rebound | 77 | 38 | 36.92 | 30.00 | 44.00 | within interval |
| 0.4-0.6 | not rebound | 324 | 135 | 154.97 | 140.00 | 170.00 | over-predicts beyond interval |
| 0.6-0.8 | all | 125 | 75 | 85.86 | 77.00 | 94.00 | over-predicts beyond interval |
| 0.6-0.8 | body: head | 14 | 8 | 9.90 | 7.00 | 12.00 | within interval |
| 0.6-0.8 | body: left foot | 40 | 24 | 27.10 | 22.00 | 32.00 | within interval |
| 0.6-0.8 | body: other | 1 | 0 | 0.65 | 0.00 | 1.00 | within interval |
| 0.6-0.8 | body: right foot | 70 | 43 | 48.20 | 42.00 | 54.00 | within interval |
| 0.6-0.8 | rebound | 43 | 28 | 29.63 | 25.00 | 34.00 | within interval |
| 0.6-0.8 | not rebound | 82 | 47 | 56.23 | 49.00 | 63.00 | over-predicts beyond interval |
| 0.8-1.0 | all | 40 | 35 | 35.30 | 32.00 | 38.00 | within interval |
| 0.8-1.0 | body: head | 4 | 3 | 3.57 | 2.00 | 4.00 | within interval |
| 0.8-1.0 | body: left foot | 15 | 12 | 13.11 | 11.00 | 15.00 | within interval |
| 0.8-1.0 | body: other | 1 | 1 | 0.91 | 0.00 | 1.00 | within interval |
| 0.8-1.0 | body: right foot | 20 | 19 | 17.71 | 15.00 | 20.00 | within interval |
| 0.8-1.0 | rebound | 14 | 12 | 12.52 | 11.00 | 14.00 | within interval |
| 0.8-1.0 | not rebound | 26 | 23 | 22.79 | 20.00 | 25.00 | within interval |

**B**

| bin | split | shots | goals | predicted | lo90 | hi90 | verdict |
|---|---|---|---|---|---|---|---|
| 0.4-0.6 | all | 401 | 173 | 191.89 | 175.00 | 208.00 | over-predicts beyond interval |
| 0.4-0.6 | body: head | 45 | 27 | 21.66 | 16.00 | 27.00 | within interval |
| 0.4-0.6 | body: left foot | 128 | 54 | 61.25 | 52.00 | 71.00 | within interval |
| 0.4-0.6 | body: other | 7 | 4 | 3.73 | 2.00 | 6.00 | within interval |
| 0.4-0.6 | body: right foot | 221 | 88 | 105.25 | 93.00 | 118.00 | over-predicts beyond interval |
| 0.4-0.6 | rebound | 77 | 38 | 36.92 | 30.00 | 44.00 | within interval |
| 0.4-0.6 | not rebound | 324 | 135 | 154.97 | 140.00 | 170.00 | over-predicts beyond interval |
| 0.6-0.8 | all | 125 | 75 | 85.86 | 77.00 | 94.00 | over-predicts beyond interval |
| 0.6-0.8 | body: head | 14 | 8 | 9.90 | 7.00 | 12.00 | within interval |
| 0.6-0.8 | body: left foot | 40 | 24 | 27.10 | 22.00 | 32.00 | within interval |
| 0.6-0.8 | body: other | 1 | 0 | 0.65 | 0.00 | 1.00 | within interval |
| 0.6-0.8 | body: right foot | 70 | 43 | 48.20 | 42.00 | 54.00 | within interval |
| 0.6-0.8 | rebound | 43 | 28 | 29.63 | 25.00 | 34.00 | within interval |
| 0.6-0.8 | not rebound | 82 | 47 | 56.23 | 49.00 | 63.00 | over-predicts beyond interval |
| 0.8-1.0 | all | 40 | 35 | 35.30 | 32.00 | 38.00 | within interval |
| 0.8-1.0 | body: head | 4 | 3 | 3.57 | 2.00 | 4.00 | within interval |
| 0.8-1.0 | body: left foot | 15 | 12 | 13.11 | 11.00 | 15.00 | within interval |
| 0.8-1.0 | body: other | 1 | 1 | 0.91 | 0.00 | 1.00 | within interval |
| 0.8-1.0 | body: right foot | 20 | 19 | 17.71 | 15.00 | 20.00 | within interval |
| 0.8-1.0 | rebound | 14 | 12 | 12.52 | 11.00 | 14.00 | within interval |
| 0.8-1.0 | not rebound | 26 | 23 | 22.79 | 20.00 | 25.00 | within interval |

**C**

| bin | split | shots | goals | predicted | lo90 | hi90 | verdict |
|---|---|---|---|---|---|---|---|
| 0.4-0.6 | all | 365 | 164 | 171.84 | 156.00 | 187.00 | within interval |
| 0.4-0.6 | body: head | 83 | 39 | 40.39 | 33.00 | 48.00 | within interval |
| 0.4-0.6 | body: left foot | 99 | 44 | 45.96 | 38.00 | 54.00 | within interval |
| 0.4-0.6 | body: other | 10 | 2 | 4.86 | 2.00 | 7.00 | within interval |
| 0.4-0.6 | body: right foot | 173 | 79 | 80.63 | 70.00 | 91.00 | within interval |
| 0.4-0.6 | rebound | 70 | 37 | 33.10 | 26.00 | 40.00 | within interval |
| 0.4-0.6 | not rebound | 295 | 127 | 138.74 | 125.00 | 153.00 | within interval |
| 0.6-0.8 | all | 149 | 104 | 100.50 | 91.00 | 110.00 | within interval |
| 0.6-0.8 | body: head | 25 | 18 | 16.48 | 13.00 | 20.00 | within interval |
| 0.6-0.8 | body: left foot | 41 | 28 | 27.58 | 23.00 | 32.00 | within interval |
| 0.6-0.8 | body: other | 4 | 3 | 2.69 | 1.00 | 4.00 | within interval |
| 0.6-0.8 | body: right foot | 79 | 55 | 53.76 | 47.00 | 60.00 | within interval |
| 0.6-0.8 | rebound | 60 | 43 | 41.08 | 35.00 | 47.00 | within interval |
| 0.6-0.8 | not rebound | 89 | 61 | 59.42 | 52.00 | 67.00 | within interval |
| 0.8-1.0 | all | 9 | 6 | 7.52 | 6.00 | 9.00 | within interval |
| 0.8-1.0 | body: head | 2 | 1 | 1.73 | 1.00 | 2.00 | within interval |
| 0.8-1.0 | body: left foot | 4 | 3 | 3.35 | 2.00 | 4.00 | within interval |
| 0.8-1.0 | body: other | 0 | 0 | 0.00 | 0.00 | 0.00 |  |
| 0.8-1.0 | body: right foot | 3 | 2 | 2.45 | 1.00 | 3.00 | within interval |
| 0.8-1.0 | rebound | 2 | 1 | 1.62 | 1.00 | 2.00 | within interval |
| 0.8-1.0 | not rebound | 7 | 5 | 5.90 | 4.00 | 7.00 | within interval |

**D-isotonic**

| bin | split | shots | goals | predicted | lo90 | hi90 | verdict |
|---|---|---|---|---|---|---|---|
| 0.4-0.6 | all | 498 | 223 | 229.72 | 212.00 | 248.00 | within interval |
| 0.4-0.6 | body: head | 111 | 50 | 51.62 | 43.00 | 60.00 | within interval |
| 0.4-0.6 | body: left foot | 132 | 61 | 61.41 | 52.00 | 71.00 | within interval |
| 0.4-0.6 | body: other | 15 | 5 | 7.11 | 4.00 | 10.00 | within interval |
| 0.4-0.6 | body: right foot | 240 | 107 | 109.57 | 97.00 | 122.00 | within interval |
| 0.4-0.6 | rebound | 89 | 54 | 42.07 | 34.00 | 50.00 | under-predicts beyond interval |
| 0.4-0.6 | not rebound | 409 | 169 | 187.65 | 171.00 | 204.00 | over-predicts beyond interval |
| 0.6-0.8 | all | 55 | 40 | 36.85 | 31.00 | 42.00 | within interval |
| 0.6-0.8 | body: head | 9 | 7 | 6.09 | 4.00 | 8.00 | within interval |
| 0.6-0.8 | body: left foot | 19 | 13 | 12.75 | 9.00 | 16.00 | within interval |
| 0.6-0.8 | body: other | 0 | 0 | 0.00 | 0.00 | 0.00 |  |
| 0.6-0.8 | body: right foot | 27 | 20 | 18.00 | 14.00 | 22.00 | within interval |
| 0.6-0.8 | rebound | 14 | 11 | 9.32 | 6.00 | 12.00 | within interval |
| 0.6-0.8 | not rebound | 41 | 29 | 27.53 | 22.95 | 32.00 | within interval |
| 0.8-1.0 | all | 47 | 33 | 40.45 | 36.00 | 44.00 | over-predicts beyond interval |
| 0.8-1.0 | body: head | 5 | 3 | 4.50 | 3.00 | 5.00 | within interval |
| 0.8-1.0 | body: left foot | 13 | 9 | 11.36 | 9.00 | 13.00 | within interval |
| 0.8-1.0 | body: other | 1 | 1 | 0.82 | 0.00 | 1.00 | within interval |
| 0.8-1.0 | body: right foot | 28 | 20 | 23.78 | 21.00 | 27.00 | over-predicts beyond interval |
| 0.8-1.0 | rebound | 27 | 16 | 23.05 | 20.00 | 26.00 | over-predicts beyond interval |
| 0.8-1.0 | not rebound | 20 | 17 | 17.40 | 15.00 | 20.00 | within interval |

**D-Platt**

| bin | split | shots | goals | predicted | lo90 | hi90 | verdict |
|---|---|---|---|---|---|---|---|
| 0.4-0.6 | all | 349 | 163 | 165.98 | 151.00 | 181.00 | within interval |
| 0.4-0.6 | body: head | 85 | 40 | 41.37 | 34.00 | 49.00 | within interval |
| 0.4-0.6 | body: left foot | 94 | 43 | 44.15 | 36.00 | 52.00 | within interval |
| 0.4-0.6 | body: other | 10 | 2 | 4.83 | 2.00 | 7.00 | within interval |
| 0.4-0.6 | body: right foot | 160 | 78 | 75.64 | 65.00 | 86.00 | within interval |
| 0.4-0.6 | rebound | 62 | 36 | 29.66 | 23.00 | 36.00 | within interval |
| 0.4-0.6 | not rebound | 287 | 127 | 136.32 | 122.00 | 150.00 | within interval |
| 0.6-0.8 | all | 137 | 93 | 92.25 | 83.00 | 101.00 | within interval |
| 0.6-0.8 | body: head | 21 | 14 | 13.86 | 10.00 | 17.00 | within interval |
| 0.6-0.8 | body: left foot | 40 | 29 | 27.00 | 22.00 | 32.00 | within interval |
| 0.6-0.8 | body: other | 4 | 3 | 2.62 | 1.00 | 4.00 | within interval |
| 0.6-0.8 | body: right foot | 72 | 47 | 48.76 | 42.00 | 55.00 | within interval |
| 0.6-0.8 | rebound | 59 | 41 | 40.19 | 34.00 | 46.00 | within interval |
| 0.6-0.8 | not rebound | 78 | 52 | 52.06 | 45.00 | 59.00 | within interval |
| 0.8-1.0 | all | 6 | 4 | 5.00 | 3.00 | 6.00 | within interval |
| 0.8-1.0 | body: head | 2 | 1 | 1.69 | 1.00 | 2.00 | within interval |
| 0.8-1.0 | body: left foot | 2 | 1 | 1.70 | 1.00 | 2.00 | within interval |
| 0.8-1.0 | body: other | 0 | 0 | 0.00 | 0.00 | 0.00 |  |
| 0.8-1.0 | body: right foot | 2 | 2 | 1.61 | 1.00 | 2.00 | within interval |
| 0.8-1.0 | rebound | 1 | 1 | 0.80 | 0.00 | 1.00 | within interval |
| 0.8-1.0 | not rebound | 5 | 3 | 4.19 | 3.00 | 5.00 | within interval |

## Decision

Rule: the best pooled log loss among candidates that (i) beat A in at least 4 of 5 folds, (ii) have pooled
ECE no worse than A's, and (iii) have goals inside the 90% interval in the 0.4-0.6 and 0.6-0.8 bins, or at
most 50% of A's distance from it ("clearly closer"). Otherwise A.

| candidate | folds_better_than_A | i | ii | iii | pooled_ll | meets_all |
|---|---|---|---|---|---|---|
| B | 0 | no | yes | no | 0.28102 | no |
| C | 3 | no | yes | yes | 0.28012 | no |
| D-isotonic | 2 | no | yes | yes | 0.28262 | no |
| D-Platt | 3 | no | yes | yes | 0.28049 | no |

**Decision: A.** No candidate met all three conditions; kept A. Failed: B: i, iii; C: i; D-isotonic: i; D-Platt: i.

Note: with the first free-kick coding ("other" as its own column, VIF 17.8), C beat A in 4 of 5 folds and
met all three conditions (pooled log loss 0.27992 vs 0.28145). After the fix, A improves in every fold and
C beats it in only 3 of 5, so the decision changed to A. Part of C's earlier advantage was the collinear
free-kick pair, which trees are not hurt by.

config/xg_model.json: current = xg-v1.2 (candidate A, since 2026-11-17). Reason: v1.1 plus the free-kick fix; better than v1.1 in all 5 folds. The step 3 rule alone kept A without switching (A is not a new candidate); the switch was decided afterwards on this reason.

## Variants (development, out-of-fold)

- xg (main); xg_bigchance: main + the big-chance label, analysis only and never used for finishing ratings (a
  human judgment that may be influenced by how the chance ended); xg_context: main + CONTEXT.

| variant | log_loss | brier | auc | ece |
|---|---|---|---|---|
| main | 0.28102 | 0.07976 | 0.76329 | 0.00520 |
| bigchance | 0.26487 | 0.07512 | 0.79078 | 0.00333 |
| context | 0.28130 | 0.07981 | 0.76228 | 0.00525 |

Intervals: 200 bootstrap refits by match with the chosen settings (no re-tuning per refit).

Development calibration (pooled out-of-fold):

| bin | n | observed | predicted |
|---|---|---|---|
| 0.0-0.1 | 13356 | 0.048 | 0.050 |
| 0.1-0.2 | 3550 | 0.144 | 0.140 |
| 0.2-0.3 | 1168 | 0.273 | 0.244 |
| 0.3-0.4 | 538 | 0.336 | 0.345 |
| 0.4-0.5 | 268 | 0.388 | 0.445 |
| 0.5-0.6 | 133 | 0.519 | 0.546 |
| 0.6-0.7 | 78 | 0.590 | 0.649 |
| 0.7-0.8 | 47 | 0.617 | 0.750 |
| 0.8-0.9 | 27 | 0.852 | 0.860 |
| 0.9-1.0 | 13 | 0.923 | 0.929 |

## Outputs

- data/model/xg_v1.2/xg_shot_predictions.parquet: development seasons out-of-fold; 2026-27 from the final model
  fitted on all development data, eval_status "not evaluated" (stored for the app, not compared with goals)
- player_season_xg, team_match_xg, team_season_xg as in v1.1; for 2026-27 the goals-minus-xG columns are blank
- sense checks (development seasons only): data/model/xg_v1.2/sense_checks.md

## Known limits (v1.2)

- Shots rated 0.4-0.8 are over-predicted by about 10% in development (out-of-fold, candidate A): 0.4-0.6: 173 goals vs 191.9 predicted; 0.6-0.8: 75 goals vs 85.9 predicted;
  together 248 goals vs 277.7 predicted, 12% more than scored (11% of the
  predicted total). Both bins are outside their 90% intervals; the 0.8-1.0 bin is within. Mostly right-foot and
  non-rebound shots. Calibrated boosting (D-Platt) fixes these bins but beat A in only 3 of 5 folds.
- Unchanged from v1 and v1.1: no defender or goalkeeper positions; big chance is a human label (analysis only).

## Pre-registered test

**Registered 2026-11-17**, before any 2026-27 match from round 11 onwards existed in this project: the
data (pl-2024-27-v1) then held 100 matches of 2026-27, rounds 1-10, the last on 2026-11-08. The machine-readable record is config/xg_preregistration.json.

- **Test set:** 2026-27 matches from round 11 onwards (rounds inferred from dates as in the QA report;
  rearranged matches dated after the end of round 10 included), saved and passing verification; non-penalty
  shots, own goals excluded. The xg-v1.2 guard refuses rounds 1-10.
- **When:** once, as soon as at least 50 such matches are saved. Not before, and never again.
- **Candidates**, each fitted once on all development data (2024-25 and 2025-26), settings fixed now:
  - A: xg-v1.2 as in data/model/xg_v1.2/settings.json (SHA-256 d1941f092e5d129c...).
  - D-Platt: the same features; HistGradientBoosting with xG non-increasing in distance, 200 trees, 4 leaves, minimum leaf 30, learning rate 0.1 (tuned on
    an inner split of the development data, 20% of matches, seed 20252); Platt calibration fitted on that inner
    validation split; the model then refitted on all development data.
- **Rule** (step 3's three conditions, on one test set): the test matches are split into 5 groups by match
  (seeded as the development folds, seed 20241). D-Platt becomes current only if (i) its log loss is lower than
  A's in at least 4 of the 5 groups, (ii) its pooled ECE (10 equal-width bins) is no worse than A's, and (iii) in
  the 0.4-0.6 and 0.6-0.8 bins its goals are inside the 90% interval, or at most half as far from it as A's.
  Otherwise A stays current. The result is reported whichever way it goes.
- **Frozen:** no change to features, settings, code paths or this rule before the test; any change voids the
  registration and it must be made again before new data is seen.
