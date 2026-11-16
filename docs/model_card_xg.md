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
