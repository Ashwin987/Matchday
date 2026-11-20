# Model card: possession value (pv-v1, VAEP-style)

- **Model version:** pv-v1 · **Data version:** pl-2024-27-v1 · **Settings sha256:** `d774fb0b900096fc98cbada0cbb7ffe5382f069f4a4821345f18d3c72a90cf6d`
- **Code:** src/pv_actions.py, src/pv_features.py, src/pv_model.py, src/pv_outputs.py; visuals src/viz/build_pv_visuals.py
- **What it is:** every on-ball action valued by how much it changes the acting team's chance of scoring and of conceding within the next 10 actions (VAEP: Decroos et al., 2019).
- **Test:** 2026-27 rounds 1-10 had never been used for possession value; scored once (2026-11-20 15:03:41), guarded against re-scoring.

## 1. Actions

Built from the verified event data (src/pv_actions.py documents the full mapping). Carries are INFERRED: between two consecutive actions of the same team, match and period with no in-play event between them, a carry is added when the ball moved more than 3 m from the first action's end to the second's start; never across a dead ball (after a shot, own goal, foul or offside pass, or into a set-piece restart).

| type | actions |
|---|---|
| pass | 730343 |
| carry | 307335 |
| ball_recovery | 70239 |
| clearance | 44639 |
| tackle | 41843 |
| take_on | 31640 |
| throw_in | 29614 |
| shot | 22086 |
| cross | 21432 |
| free_kick | 20739 |
| foul | 18952 |
| block | 18897 |
| interception | 14108 |
| goal_kick | 12883 |
| keeper_pickup | 10131 |
| corner | 8622 |
| keeper_throw | 7475 |
| keeper_save | 5080 |
| keeper_claim | 1584 |
| keeper_sweeper | 1107 |
| keeper_punch | 1011 |
| keeper_smother | 253 |
| own_goal | 86 |

**Verification (per team-match):** action counts equal the verified player tables (summed per team) and every action type equals its source events. Inferred carries are not verifiable and are reported separately.

| check | team_matches | mismatches | actions | reference |
|---|---|---|---|---|
| source events: ball_recovery | 1720 | 0 | 70239 | 70239 |
| source events: block | 1720 | 0 | 18897 | 18897 |
| source events: clearance | 1720 | 0 | 44639 | 44639 |
| source events: corner | 1682 | 0 | 8622 | 8622 |
| source events: cross | 1719 | 0 | 21432 | 21432 |
| source events: foul | 1720 | 0 | 18952 | 18952 |
| source events: free_kick | 1720 | 0 | 20739 | 20739 |
| source events: goal_kick | 1718 | 0 | 12883 | 12883 |
| source events: interception | 1718 | 0 | 14108 | 14108 |
| source events: keeper_claim | 978 | 0 | 1584 | 1584 |
| source events: keeper_pickup | 1716 | 0 | 10131 | 10131 |
| source events: keeper_punch | 719 | 0 | 1011 | 1011 |
| source events: keeper_save | 1607 | 0 | 5080 | 5080 |
| source events: keeper_smother | 230 | 0 | 253 | 253 |
| source events: keeper_sweeper | 751 | 0 | 1107 | 1107 |
| source events: keeper_throw | 1684 | 0 | 7475 | 7475 |
| source events: own_goal | 83 | 0 | 86 | 86 |
| source events: pass | 1720 | 0 | 730343 | 730343 |
| source events: shot | 1720 | 0 | 22086 | 22086 |
| source events: tackle | 1720 | 0 | 41843 | 41843 |
| source events: take_on | 1720 | 0 | 31640 | 31640 |
| source events: throw_in | 1720 | 0 | 29614 | 29614 |
| verified table: ball_recoveries | 1720 | 0 | 70239 | 70239 |
| verified table: blocks | 1720 | 0 | 18897 | 18897 |
| verified table: clearances | 1720 | 0 | 43153 | 43153 |
| verified table: crosses | 1720 | 0 | 30638 | 30638 |
| verified table: dribbles_attempted | 1720 | 0 | 29874 | 29874 |
| verified table: dribbles_won | 1720 | 0 | 12611 | 12611 |
| verified table: fouls_committed | 1720 | 0 | 18952 | 18952 |
| verified table: goals | 1720 | 0 | 2347 | 2347 |
| verified table: interceptions | 1720 | 0 | 14108 | 14108 |
| verified table: own_goals | 1720 | 0 | 86 | 86 |
| verified table: passes | 1720 | 0 | 760557 | 760557 |
| verified table: shots | 1720 | 0 | 22086 | 22086 |
| verified table: tackles_attempted | 1720 | 0 | 41843 | 41843 |
| verified table: tackles_won | 1720 | 0 | 29232 | 29232 |

## 2. Labels and features

scores / concedes = the acting team scores / concedes within the action and the next 9 actions of the same match and period (own goals count for the team that benefits; the window never crosses a period end).

| season | scores rate | scores positives | scores actions | concedes rate | concedes positives | concedes actions |
|---|---|---|---|---|---|---|
| 2024-25 | 0.01398 | 8869 | 634233 | 0.00358 | 2271 | 634233 |
| 2025-26 | 0.01338 | 8292 | 619877 | 0.00347 | 2151 | 619877 |
| 2026-27 | 0.01292 | 2144 | 165989 | 0.00351 | 582 | 165989 |

Feature groups: BASE (a0 and the two previous actions: type, result, body part, start/end x,y, distance and angle to goal, movement, time gaps, same team), SHOT (xg-v1.2 for shots: out-of-fold on development, frozen model on 2026-27), STATE (score difference, minute, home, players on the pitch), START (how the possession began), OPP and OWN (pre-match style ratings, as in xPass v2). Never: player or team identity, phase labels.

## 3. Models and selection (development seasons, 5 match-grouped folds, seeds as before)

HistGradientBoosting per label. **Tuning (deviation from the requested full grid, decided before any result, for run time):** the full 2 x 3 x 3 grid of learning rate {0.03, 0.1} x leaves {15, 63, 255} x minimum leaf {50, 200, 400} costs ~52 min per tuning at this size (measured), ~35 h for the selection. A balanced 6-point design (every level of every factor twice; each fitted to 600 trees and scored every 50 trees, 50-600) was used instead, tuned inside each training fold on an inner 20% match split, once per label and fold on the starting set; the added groups were compared at those fold settings.

Per-fold settings (starting set): {"scores": {"0": {"learning_rate": 0.1, "max_leaf_nodes": 15, "min_samples_leaf": 50, "max_iter": 50}, "1": {"learning_rate": 0.03, "max_leaf_nodes": 15, "min_samples_leaf": 400, "max_iter": 400}, "2": {"learning_rate": 0.1, "max_leaf_nodes": 15, "min_samples_leaf": 50, "max_iter": 50}, "3": {"learning_rate": 0.03, "max_leaf_nodes": 63, "min_samples_leaf": 50, "max_iter": 150}, "4": {"learning_rate": 0.03, "max_leaf_nodes": 15, "min_samples_leaf": 400, "max_iter": 550}}, "concedes": {"0": {"learning_rate": 0.03, "max_leaf_nodes": 15, "min_samples_leaf": 400, "max_iter": 300}, "1": {"learning_rate": 0.03, "max_leaf_nodes": 15, "min_samples_leaf": 400, "max_iter": 200}, "2": {"learning_rate": 0.03, "max_leaf_nodes": 15, "min_samples_leaf": 400, "max_iter": 150}, "3": {"learning_rate": 0.03, "max_leaf_nodes": 15, "min_samples_leaf": 400, "max_iter": 150}, "4": {"learning_rate": 0.03, "max_leaf_nodes": 63, "min_samples_leaf": 50, "max_iter": 100}}}

Selection: start from BASE + SHOT + STATE; add START, OPP, OWN in turn; keep a group only if log loss improves in all 5 folds for both labels and each label's pooled ECE rises by no more than 0.002.

| candidate | group | scores_fold1_delta_ll | scores_fold2_delta_ll | scores_fold3_delta_ll | scores_fold4_delta_ll | scores_fold5_delta_ll | scores_folds_better | scores_pooled_ll | scores_pooled_ece | scores_ece_change | concedes_fold1_delta_ll | concedes_fold2_delta_ll | concedes_fold3_delta_ll | concedes_fold4_delta_ll | concedes_fold5_delta_ll | concedes_folds_better | concedes_pooled_ll | concedes_pooled_ece | concedes_ece_change | kept |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| BASE+SHOT+STATE+START | START | 0.00003 | 0.00013 | -0.00001 | 0.00008 | 0.00001 | 1 | 0.05825 | 0.00019 | -0.00001 | 0.00001 | 0.00000 | -0.00001 | 0.00003 | -0.00001 | 2 | 0.01966 | 0.00008 | 0.00001 | False |
| BASE+SHOT+STATE+OPP | OPP | 0.00039 | 0.00050 | 0.00035 | 0.00034 | 0.00015 | 0 | 0.05855 | 0.00038 | 0.00018 | 0.00016 | 0.00018 | -0.00001 | -0.00005 | -0.00001 | 3 | 0.01970 | 0.00008 | 0.00001 | False |
| BASE+SHOT+STATE+OWN | OWN | 0.00013 | 0.00017 | 0.00023 | 0.00014 | 0.00026 | 0 | 0.05839 | 0.00028 | 0.00008 | 0.00007 | 0.00012 | 0.00006 | 0.00007 | -0.00001 | 1 | 0.01971 | 0.00008 | 0.00000 | False |

**Groups kept:** none. **Final settings (tuned on all development data):** {"concedes": {"learning_rate": 0.03, "max_iter": 250, "max_leaf_nodes": 15, "min_samples_leaf": 400}, "scores": {"learning_rate": 0.03, "max_iter": 300, "max_leaf_nodes": 15, "min_samples_leaf": 400}}.

## 4. Against baselines (development, out-of-fold, same folds)

xT baseline: a 16 x 12 expected-threat grid (Singh) built from each training fold (moves, shots, goals per zone, value iteration), turned into probabilities by a logistic calibration on the acting team's xT after the action, the opponent's xT if the action failed, and goal / own goal now. Location-only: boosting on the action's start and end x, y only (fixed settings). Logistic regression: the chosen feature set (one-hot categories, standardised numbers, missing indicators).

| label | model | log_loss | brier | auc | ece | fold1_ll | fold2_ll | fold3_ll | fold4_ll | fold5_ll |
|---|---|---|---|---|---|---|---|---|---|---|
| scores | pv-v1 (boosting) | 0.05820 | 0.01152 | 0.79555 | 0.00020 | 0.05997 | 0.05764 | 0.05631 | 0.05682 | 0.06031 |
| scores | logistic regression, same features | 0.06031 | 0.01196 | 0.78521 | 0.00114 | 0.06222 | 0.05985 | 0.05812 | 0.05891 | 0.06249 |
| scores | xT grid baseline | 0.06230 | 0.01180 | 0.73597 | 0.00059 | 0.06394 | 0.06187 | 0.06013 | 0.06101 | 0.06457 |
| scores | location-only (start/end x,y) | 0.06412 | 0.01297 | 0.76515 | 0.00015 | 0.06585 | 0.06353 | 0.06217 | 0.06270 | 0.06641 |
| concedes | pv-v1 (boosting) | 0.01965 | 0.00332 | 0.81140 | 0.00007 | 0.01969 | 0.01926 | 0.01799 | 0.01967 | 0.02164 |
| concedes | logistic regression, same features | 0.02023 | 0.00344 | 0.80645 | 0.00012 | 0.02026 | 0.01989 | 0.01858 | 0.02023 | 0.02218 |
| concedes | xT grid baseline | 0.02343 | 0.00351 | 0.55828 | 0.00001 | 0.02340 | 0.02322 | 0.02156 | 0.02341 | 0.02556 |
| concedes | location-only (start/end x,y) | 0.02177 | 0.00349 | 0.74344 | 0.00002 | 0.02185 | 0.02150 | 0.01993 | 0.02171 | 0.02387 |

## 5. Values

value = (change in P(scores)) - (change in P(concedes)) from the previous state, taken from the acting team's point of view, reset to 0 at a period start and after a goal; offensive and defensive parts reported. Player-season totals and per 90 (verified minutes), by action family, with 90% intervals from 50 refits on resampled development matches; small_sample = under 900 minutes.

## 6. Sense checks

Match level (team-match summed value):

| scope | team-matches | corr(value, goal difference) | corr(value, xG difference) | corr(offensive, goals for) | corr(value excl. shots & own goals, goal difference) |
|---|---|---|---|---|---|
| development | 1520 | 0.736 | 0.400 | 0.941 | 0.360 |
| 2026-27 (test) | 200 | 0.687 | 0.269 | 0.933 | 0.323 |

A team's summed value includes its goals (a scored shot's value) by construction, so the correlation with goal difference is partly mechanical; the column without shots and own goals shows how much the build-up values alone track results.

Top 15 by value per 90 (900+ minutes), per season:

| season | player_name | team | position_group | minutes | value | value_per90 | value_lo_per90 | value_hi_per90 |
|---|---|---|---|---|---|---|---|---|
| 2025-26 | William Osula | Newcastle | forward | 975.850 | 6.365 | 0.587 | 0.567 | 0.609 |
| 2026-27 | Konstantinos Tzolakis | Hull | goalkeeper | 976.580 | 6.188 | 0.570 | 0.523 | 0.609 |
| 2024-25 | James Maddison | Tottenham | central midfield | 1973.110 | 11.572 | 0.528 | 0.499 | 0.560 |
| 2024-25 | Mohamed Salah | Liverpool | winger | 3696.040 | 20.939 | 0.510 | 0.472 | 0.542 |
| 2024-25 | Matheus Cunha | Wolves | attacking midfield | 2879.180 | 16.199 | 0.506 | 0.487 | 0.533 |
| 2025-26 | Rayan | Bournemouth | winger | 1187.000 | 6.643 | 0.504 | 0.480 | 0.534 |
| 2025-26 | Jérémy Doku | Man City | wide midfield | 1950.790 | 10.714 | 0.494 | 0.461 | 0.533 |
| 2026-27 | Jan Paul van Hecke | Tottenham | centre-back | 982.600 | 5.287 | 0.484 | 0.459 | 0.514 |
| 2026-27 | Erling Haaland | Man City | forward | 961.660 | 5.125 | 0.480 | 0.439 | 0.524 |
| 2025-26 | Noah Okafor | Leeds | winger | 1702.870 | 9.046 | 0.478 | 0.460 | 0.500 |
| 2024-25 | Harvey Barnes | Newcastle | winger | 1974.730 | 10.437 | 0.476 | 0.456 | 0.495 |
| 2024-25 | Mateo Kovacic | Man City | defensive midfield | 2376.700 | 12.458 | 0.472 | 0.455 | 0.492 |
| 2026-27 | Morgan Rogers | Chelsea | attacking midfield | 962.410 | 4.996 | 0.467 | 0.436 | 0.497 |
| 2024-25 | Bryan Mbeumo | Brentford | winger | 3749.780 | 19.356 | 0.465 | 0.440 | 0.487 |
| 2024-25 | Alexander Isak | Newcastle | forward | 3001.230 | 15.397 | 0.462 | 0.441 | 0.483 |
| 2026-27 | Carl Rushworth | Coventry | goalkeeper | 978.320 | 4.974 | 0.458 | 0.428 | 0.488 |
| 2024-25 | Dwight McNeil | Everton | attacking midfield | 1518.110 | 7.644 | 0.453 | 0.422 | 0.480 |
| 2024-25 | Bukayo Saka | Arsenal | winger | 1886.120 | 9.447 | 0.451 | 0.416 | 0.485 |
| 2024-25 | Amad Diallo | Man Utd | attacking midfield | 2085.980 | 10.220 | 0.441 | 0.405 | 0.468 |
| 2025-26 | Martin Dúbravka | Burnley | goalkeeper | 3505.790 | 17.109 | 0.439 | 0.402 | 0.469 |
| 2025-26 | Antoine Semenyo | Bournemouth | winger | 2013.130 | 9.719 | 0.435 | 0.417 | 0.453 |
| 2026-27 | Kiernan Dewsbury-Hall | Everton | attacking midfield | 973.680 | 4.683 | 0.433 | 0.410 | 0.452 |
| 2025-26 | Ross Barkley | Aston Villa | attacking midfield | 955.670 | 4.552 | 0.429 | 0.408 | 0.452 |
| 2024-25 | Trent Alexander-Arnold | Liverpool | full-back | 2572.370 | 12.229 | 0.428 | 0.406 | 0.449 |
| 2025-26 | Casemiro | Man Utd | defensive midfield | 2766.720 | 12.737 | 0.414 | 0.398 | 0.431 |
| 2024-25 | Jarrod Bowen | West Ham | forward | 3255.120 | 14.937 | 0.413 | 0.396 | 0.431 |
| 2025-26 | Bruno Fernandes | Man Utd | attacking midfield | 3397.370 | 15.568 | 0.412 | 0.389 | 0.441 |
| 2025-26 | Junior Kroupi | Bournemouth | attacking midfield | 1826.880 | 8.367 | 0.412 | 0.388 | 0.432 |
| 2026-27 | James Trafford | Leeds | goalkeeper | 970.650 | 4.437 | 0.411 | 0.373 | 0.446 |
| 2025-26 | Bruno Guimarães | Newcastle | central midfield | 2756.690 | 12.596 | 0.411 | 0.388 | 0.438 |
| 2024-25 | Alex Iwobi | Fulham | winger | 3202.470 | 14.563 | 0.409 | 0.387 | 0.431 |
| 2024-25 | Jordan Pickford | Everton | goalkeeper | 3771.060 | 17.094 | 0.408 | 0.383 | 0.431 |
| 2025-26 | Erling Haaland | Man City | forward | 3253.650 | 14.640 | 0.405 | 0.382 | 0.424 |
| 2024-25 | Omar Marmoush | Man City | attacking midfield | 1238.720 | 5.552 | 0.403 | 0.378 | 0.428 |
| 2025-26 | Bukayo Saka | Arsenal | winger | 2474.520 | 10.907 | 0.397 | 0.368 | 0.424 |
| 2025-26 | José Sá | Wolves | goalkeeper | 2302.740 | 9.982 | 0.390 | 0.358 | 0.416 |
| 2025-26 | Samuel Chukwueze | Fulham | winger | 1202.810 | 5.139 | 0.385 | 0.356 | 0.410 |
| 2026-27 | Caoimhín Kelleher | Brentford | goalkeeper | 993.620 | 4.181 | 0.379 | 0.354 | 0.407 |
| 2026-27 | Bryan Mbeumo | Man Utd | winger | 972.520 | 4.005 | 0.371 | 0.345 | 0.395 |
| 2026-27 | Matz Sels | Nottingham Forest | goalkeeper | 983.060 | 3.999 | 0.366 | 0.341 | 0.401 |
| 2026-27 | David Raya | Arsenal | goalkeeper | 987.600 | 3.821 | 0.348 | 0.316 | 0.381 |
| 2026-27 | Robin Roefs | Sunderland | goalkeeper | 998.730 | 3.433 | 0.309 | 0.282 | 0.331 |
| 2026-27 | Pascal Groß | Brighton | defensive midfield | 955.310 | 3.265 | 0.308 | 0.270 | 0.349 |
| 2026-27 | Jordan Pickford | Everton | goalkeeper | 997.460 | 3.391 | 0.306 | 0.272 | 0.333 |
| 2026-27 | Bernd Leno | Fulham | goalkeeper | 970.320 | 3.225 | 0.299 | 0.276 | 0.319 |

Most valuable single actions:

| season | match | minute | player | type | result | x | y | end_x | end_y | offensive | defensive | value |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2025-26 | Newcastle 1-2 Bournemouth | 67 | William Osula | shot | success | 93.770 | 36.990 | 93.770 | 36.990 | 0.987 | 0.005 | 0.992 |
| 2024-25 | Wolves 1-0 West Ham | 20 | Jørgen Strand Larsen | shot | success | 83.580 | 39.780 | 83.580 | 39.780 | 0.988 | 0.003 | 0.991 |
| 2024-25 | Wolves 2-0 Aston Villa | 96 | Matheus Cunha | shot | success | 93.240 | 23.660 | 93.240 | 23.660 | 0.981 | 0.008 | 0.989 |
| 2025-26 | Brentford 3-1 Newcastle | 94 | Igor Thiago | shot | success | 90.510 | 34.140 | 90.510 | 34.140 | 0.986 | 0.002 | 0.989 |
| 2024-25 | Liverpool 2-0 Aston Villa | 83 | Mohamed Salah | shot | success | 99.860 | 30.330 | 99.860 | 30.330 | 0.984 | 0.002 | 0.987 |
| 2024-25 | Everton 2-0 Southampton | 5 | Iliman Ndiaye | shot | success | 87.890 | 32.100 | 87.890 | 32.100 | 0.984 | 0.003 | 0.986 |
| 2024-25 | Nottingham Forest 1-0 Crystal Palace | 64 | Chris Wood | shot | success | 81.580 | 43.790 | 81.580 | 43.790 | 0.984 | 0.002 | 0.986 |
| 2024-25 | Leicester 0-3 Newcastle | 10 | Jacob Murphy | shot | success | 99.640 | 35.900 | 99.640 | 35.900 | 0.982 | 0.002 | 0.984 |
| 2025-26 | Wolves 0-4 Man City | 80 | Rayan Cherki | shot | success | 82.740 | 31.420 | 82.740 | 31.420 | 0.981 | 0.002 | 0.983 |
| 2026-27 | Brighton 4-0 Aston Villa | 30 | Jack Hinshelwood | shot | success | 93.140 | 38.150 | 93.140 | 38.150 | 0.980 | 0.002 | 0.982 |

Most negative single actions:

| season | match | minute | player | type | result | x | y | end_x | end_y | offensive | defensive | value |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2026-27 | Fulham 1-1 Man Utd | 62 | Lisandro Martínez | own_goal | fail | 7.670 | 33.460 | 7.670 | 33.460 | 0.001 | -0.908 | -0.907 |
| 2026-27 | Ipswich 1-2 Bournemouth | 45 | Leif Davis | own_goal | fail | 2.100 | 35.770 | 2.100 | 35.770 | -0.000 | -0.901 | -0.901 |
| 2024-25 | Wolves 1-2 Ipswich | 14 | Matt Doherty | own_goal | fail | 7.460 | 35.220 | 7.460 | 35.220 | -0.000 | -0.898 | -0.898 |
| 2026-27 | Leeds 4-1 Newcastle | 31 | Lewis Miley | own_goal | fail | 15.440 | 31.690 | 15.440 | 31.690 | -0.001 | -0.892 | -0.892 |
| 2026-27 | Brighton 5-0 Crystal Palace | 3 | Jaydee Canvot | own_goal | fail | 3.150 | 32.100 | 3.150 | 32.100 | 0.001 | -0.890 | -0.889 |
| 2025-26 | Arsenal 2-1 Brighton | 51 | Georginio Rutter | own_goal | fail | 3.040 | 27.680 | 3.040 | 27.680 | 0.000 | -0.888 | -0.888 |
| 2024-25 | Nottingham Forest 7-0 Brighton | 11 | Lewis Dunk | own_goal | fail | 5.250 | 36.860 | 5.250 | 36.860 | 0.002 | -0.889 | -0.887 |
| 2024-25 | Bournemouth 1-2 Brentford | 16 | Vitaly Janelt | own_goal | fail | 7.460 | 32.910 | 7.460 | 32.910 | 0.002 | -0.888 | -0.887 |
| 2026-27 | Chelsea 0-2 Tottenham | 76 | Mike Penders | own_goal | fail | 5.780 | 32.910 | 5.780 | 32.910 | 0.001 | -0.886 | -0.884 |
| 2025-26 | Arsenal 2-1 Chelsea | 46 | Piero Hincapié | own_goal | fail | 2.620 | 28.080 | 2.620 | 28.080 | 0.000 | -0.880 | -0.880 |

Value by action type (development):

| type | actions | mean_value | total | mean_offensive | mean_defensive | success_rate |
|---|---|---|---|---|---|---|
| carry | 271708 | 0.0044 | 1206.3006 | 0.0037 | 0.0007 | 1.0000 |
| shot | 19353 | 0.0423 | 819.4150 | 0.0426 | -0.0002 | 0.1078 |
| ball_recovery | 62172 | 0.0087 | 539.9517 | 0.0044 | 0.0043 | 1.0000 |
| pass | 645100 | 0.0007 | 453.0088 | 0.0007 | -0.0000 | 0.8315 |
| goal_kick | 11312 | 0.0239 | 269.9926 | 0.0020 | 0.0219 | 0.6857 |
| cross | 18901 | 0.0093 | 176.3994 | 0.0099 | -0.0006 | 0.2162 |
| keeper_pickup | 8859 | 0.0193 | 170.9777 | 0.0004 | 0.0189 | 1.0000 |
| corner | 7674 | 0.0135 | 103.5630 | 0.0131 | 0.0004 | 0.4055 |
| throw_in | 26116 | 0.0039 | 100.8627 | 0.0010 | 0.0029 | 0.8044 |
| tackle | 37208 | 0.0026 | 96.5029 | 0.0018 | 0.0008 | 0.6999 |
| clearance | 39291 | 0.0019 | 76.1350 | 0.0004 | 0.0015 | 1.0000 |
| free_kick | 18174 | 0.0015 | 26.6047 | 0.0003 | 0.0012 | 0.7297 |
| keeper_claim | 1401 | 0.0186 | 25.9929 | 0.0015 | 0.0170 | 0.8915 |
| interception | 12322 | 0.0014 | 17.5006 | 0.0016 | -0.0002 | 1.0000 |
| keeper_throw | 6552 | 0.0010 | 6.4229 | 0.0003 | 0.0007 | 0.9730 |
| keeper_smother | 208 | 0.0222 | 4.6198 | 0.0011 | 0.0211 | 1.0000 |
| keeper_punch | 875 | -0.0028 | -2.4635 | 0.0010 | -0.0038 | 0.3669 |
| keeper_sweeper | 948 | -0.0073 | -6.8732 | 0.0005 | -0.0077 | 0.9599 |
| keeper_save | 4488 | -0.0043 | -19.1060 | 0.0006 | -0.0048 | 1.0000 |
| block | 16663 | -0.0015 | -24.5933 | 0.0001 | -0.0016 | 1.0000 |
| own_goal | 73 | -0.7825 | -57.1223 | 0.0010 | -0.7835 | 0.0000 |
| take_on | 28088 | -0.0037 | -103.1425 | -0.0035 | -0.0002 | 0.3975 |
| foul | 16624 | -0.0172 | -285.1096 | -0.0046 | -0.0125 | 0.0000 |

Mean value by type and third (start location; development):

| type | defensive third | final third | middle third |
|---|---|---|---|
| ball_recovery | 0.0093 | 0.0169 | 0.0063 |
| block | -0.0023 | 0.0000 | -0.0008 |
| carry | 0.0030 | 0.0081 | 0.0038 |
| clearance | 0.0021 | -0.0050 | -0.0011 |
| cross |  | 0.0093 | 0.0160 |
| interception | 0.0010 | 0.0070 | 0.0007 |
| pass | 0.0011 | -0.0006 | 0.0010 |
| tackle | 0.0011 | 0.0052 | 0.0034 |
| take_on | -0.0009 | -0.0059 | -0.0019 |

## 7. Test: 2026-27 rounds 1-10 (scored once)

| label | model | log_loss | brier | auc | ece |
|---|---|---|---|---|---|
| scores | pv-v1 | 0.0558 | 0.0109 | 0.7941 | 0.0009 |
| scores | xT grid baseline | 0.0599 | 0.0112 | 0.7332 | 0.0007 |
| scores | location-only | 0.0613 | 0.0123 | 0.7674 | 0.0009 |
| concedes | pv-v1 | 0.0193 | 0.0033 | 0.8167 | 0.0001 |
| concedes | xT grid baseline | 0.0233 | 0.0035 | 0.7481 | 0.0000 |
| concedes | location-only | 0.0216 | 0.0035 | 0.7454 | 0.0000 |

## Limitations

- Carries are inferred from gaps between events; take-ons and carries are not distinguished by the provider beyond the TakeOn event.
- The 10-action window and the reset after goals follow VAEP; values for shots are dominated by goals scored.
- Aerial duels, ball touches and dispossessions are not actions (not in the requested list); they still separate actions in time but do not appear in the previous-action features.
- Tuning used a 6-point design and fold settings fixed from the starting set (section 3).
- Restarts that follow the end of an opponent's attack (goal kicks, keeper pickups and claims) receive large DEFENSIVE value: the previous state is the opponent's attack, so the restart collects the credit for the danger ending (a known VAEP property). Goalkeepers' and goal-kick takers' totals are inflated by it; compare them within position.
- Team-match totals average above zero (the first action after a period start or a goal is valued against 0, and the restart credit above), so summed value is best compared between teams, not read as goals.
