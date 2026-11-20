# Model card: xPass v1 (expected pass completion, no team context)

- **Model version:** xpass-v1
- **Data version:** pl-2024-27-v1
- **Development:** 2024-25 and 2025-26, 733,829 passes in 760 matches, 5 folds grouped by match (seed 20241)
- **Test:** 2026-27 rounds 1-10 (100 matches, 97,279 passes), never used by xPass before, scored once; a marker (data/model/xpass_v1/test_scored.json) makes any re-scoring raise.
- **Code:** src/xpass_features.py (dataset), src/xpass_model.py (`select`, then `final`)

## What it predicts

The probability that a pass is completed, from what is known when the ball is played. Every pass is in the
dataset (open play, set pieces, keeper distribution); an offside pass counts as not completed. **No team
context yet**: the opponent's style and pressing are not features; a later version adds them and is compared
against this one.

## The end-point leakage test, and why START-ONLY is the main model

For failed passes followed by an opponent event, the pass end point lies **exactly** on the opponent's
stopping event in most cases: Interception 63% within 2 m (n=13,821); BlockedPass 63% within 2 m (n=12,139); Aerial 79% within 2 m (n=13,313); BallRecovery 17% within 2 m (n=18,724); Clearance 37% within 2 m (n=27,386). Over interceptions, blocked passes, ball recoveries and
clearances, 41% of failed passes end within 2 m of that event; the opponent event sits at
the recorded end point (median distance ratio 1.00). Failed passes are shorter than
completed ones of the same type (open play 14.0 m completed vs 9.1 m failed; cross 29.3 m completed vs 22.7 m failed; head pass 11.3 m completed vs 11.8 m failed; lay-off 10.0 m completed vs 7.9 m failed). So for a failed pass the end point is mostly where the
ball was stopped, not where it was aimed: end point, length, end zone and progression partly encode the
outcome. **START-ONLY is the main model; FULL is a variant** (its scores are optimistic for that reason).

The Angle qualifier equals the start-to-end direction (median difference 0.003 rad). A ball
stopped on its path keeps its direction, so the direction is known when the ball is played; START-ONLY keeps
it (cosine, |sine| and forward / sideways / backward), and nothing that depends on how far the ball went.

## Features

- START-ONLY (main): x, y, dir_cos, dir_sin_abs, poss_seconds_log, poss_passes, pressure_3s, cross, long_ball, through_ball, chipped, head_pass, lay_off, keeper, set_piece, body, start_zone, direction, prev_event, won_by
- FULL (variant): START-ONLY + length, end x/y, progression, end zone
- CONTEXT (separate variant): minute, players_for, players_against, home, score_state
- Never features: player, team or opponent identity; outcome; KeyPass, ShotAssist, IntentionalAssist,
  BigChanceCreated, OppositeRelatedEvent and anything else that exists because of what happened after.
- Possession, previous event and pressure use the xG model's code and definitions.

## Candidates and choice (development, out-of-fold)

(a) logistic regression with natural splines (start x/y; and length in FULL); (b) HistGradientBoosting tuned
inside each training fold on an inner split (20% of the training matches), grid 200/800 trees, 15/63 leaves,
minimum leaf 50/200, learning rate 0.1. Rule: (b) only if better than (a) in at least 4 of 5 folds AND its pooled
ECE is no worse.

| model | fold 1 LL | fold 2 LL | fold 3 LL | fold 4 LL | fold 5 LL | pooled LL | Brier | AUC | pooled ECE |
|---|---|---|---|---|---|---|---|---|---|
| START-ONLY LR | 0.33138 | 0.32599 | 0.33065 | 0.32963 | 0.33067 | 0.32966 | 0.10208 | 0.87700 | 0.01761 |
| START-ONLY GBM | 0.30253 | 0.29726 | 0.30073 | 0.30001 | 0.30083 | 0.30027 | 0.09273 | 0.89854 | 0.00089 |
| FULL LR | 0.29768 | 0.28975 | 0.29556 | 0.29239 | 0.29370 | 0.29381 | 0.09090 | 0.90616 | 0.01840 |
| FULL GBM | 0.25149 | 0.24374 | 0.25062 | 0.24609 | 0.24755 | 0.24789 | 0.07612 | 0.93328 | 0.00169 |
| context | 0.30241 | 0.29771 | 0.30077 | 0.30021 | 0.30075 | 0.30036 | 0.09277 | 0.89853 | 0.00119 |
| baseline type | 0.39731 | 0.39239 | 0.39775 | 0.39637 | 0.40017 | 0.39679 | 0.12197 | 0.76367 | 0.00000 |
| baseline start+type | 0.38865 | 0.38354 | 0.38905 | 0.38734 | 0.39078 | 0.38786 | 0.11984 | 0.80206 | 0.00797 |

START-ONLY: boosting better in 5/5 folds, pooled ECE no worse: yes -> **GBM** is the main model.

Boosting settings chosen inside each fold (START-ONLY):

| fold | max_iter | max_leaf_nodes | min_samples_leaf | learning_rate |
|---|---|---|---|---|
| 1 | 200 | 63 | 50 | 0.1000 |
| 2 | 200 | 63 | 50 | 0.1000 |
| 3 | 200 | 63 | 200 | 0.1000 |
| 4 | 200 | 63 | 200 | 0.1000 |
| 5 | 200 | 63 | 50 | 0.1000 |

## Calibration by pass type (development, out-of-fold)

Main model:

| group | passes | observed | predicted | difference | ece | flag |
|---|---|---|---|---|---|---|
| cross | 18948 | 0.216 | 0.216 | 0.000 | 0.016 | False |
| keeper passes | 43676 | 0.753 | 0.754 | 0.000 | 0.004 | False |
| long ball | 46541 | 0.468 | 0.471 | 0.002 | 0.008 | False |
| open play | 558687 | 0.872 | 0.872 | -0.000 | 0.001 | False |
| set pieces | 63433 | 0.712 | 0.711 | -0.001 | 0.003 | False |
| through ball | 2544 | 0.417 | 0.422 | 0.005 | 0.046 | False |

FULL variant:

| group | passes | observed | predicted | difference | ece | flag |
|---|---|---|---|---|---|---|
| cross | 18948 | 0.216 | 0.216 | 0.000 | 0.013 | False |
| keeper passes | 43676 | 0.753 | 0.752 | -0.001 | 0.006 | False |
| long ball | 46541 | 0.468 | 0.474 | 0.005 | 0.007 | False |
| open play | 558687 | 0.872 | 0.872 | -0.000 | 0.001 | False |
| set pieces | 63433 | 0.712 | 0.711 | -0.001 | 0.005 | False |
| through ball | 2544 | 0.417 | 0.415 | -0.002 | 0.037 | False |

Types with 1,000+ passes off by more than 0.03: none.

## Test: 2026-27 rounds 1-10 (scored once)

**Note:** scored once on 2026-11-17 19:16:04; the final stage then crashed (in the sense checks)
before saving the metrics. With the user's explicit one-off approval they were **recomputed on
2026-11-18 from the unchanged frozen models** (settings hash 9a42ee33... verified;
main, FULL and context predictions are the per-pass outputs saved by the original run; the two
baselines are deterministic refits on the development data). Nothing was re-tuned or refitted
for xPass.

| model | log_loss | brier | auc | ece |
|---|---|---|---|---|
| main | 0.30382 | 0.09414 | 0.90036 | 0.00239 |
| FULL variant | 0.25278 | 0.07798 | 0.93327 | 0.00316 |
| context | 0.30378 | 0.09416 | 0.90044 | 0.00270 |
| baseline: pass-type rate | 0.40388 | 0.12506 | 0.76943 | 0.00525 |
| baseline: start + pass type | 0.39595 | 0.12309 | 0.80282 | 0.00976 |

Main model by type:

| group | passes | observed | predicted | difference | ece | flag |
|---|---|---|---|---|---|---|
| cross | 2541 | 0.216 | 0.215 | -0.001 | 0.020 | False |
| keeper passes | 6142 | 0.729 | 0.736 | 0.007 | 0.011 | False |
| long ball | 6158 | 0.464 | 0.469 | 0.005 | 0.019 | False |
| open play | 73462 | 0.869 | 0.869 | 0.001 | 0.002 | False |
| set pieces | 8611 | 0.686 | 0.688 | 0.002 | 0.006 | False |
| through ball | 365 | 0.414 | 0.432 | 0.018 | 0.076 | False |

## Player outputs

- PCOE = completed minus expected completed passes; per 100 passes; difficulty = mean (1 - xPass). Split by open
  play, crosses, long balls, progressive passes (>= 10 m closer to goal). Keeper distribution (goal kicks, keeper
  throws, keeper passes) has its own table.
- 90% interval: 200 bootstrap refits by match (match-count weights) x 5 outcome draws, centred on the
  out-of-fold expected total. small_sample: fewer than 300 passes.
- PCOE is for development seasons only (out-of-fold). 2026-27 passes have predictions but no PCOE.

## Known limits

- **No team context yet**: opponent style, pressing intensity and block height are missing; players on
  possession-heavy teams face different passes (see sense checks). A later version adds this.
- No receiver or defender positions (no tracking data); pressure is a proxy.
- The end point is unusable for failed passes (see above), so START-ONLY knows the direction but not the
  intended distance; long and short passes in the same direction are separated only through the pass-type
  qualifiers.
- Pass-type qualifiers (cross, long ball, through ball) are the provider's labels, partly judged after the pass.

# xPass v2 (xpass-v2): xPass v1 plus pre-match team context

- **Model version:** xpass-v2 · **Data version:** pl-2024-27-v1 · **Context:** style-ratings-v1 (settings 760f30fc...)
- **Settings sha256:** `95ef510915802211bed742723bd6217d16eac09edd8bdf281cbecd77be5d5f98` · **Code:** src/xpass_v2_features.py, src/xpass_v2_model.py, src/xpass_v2_outputs.py
- xpass-v1 is unchanged (file hashes tested); v2 writes only new files under data/model/xpass_v2/.

## Context features (all known before the pass)

- **START** (how the possession began, known at its start): open-play change vs restart, restart type, x where the possession began, seconds since an open-play regain (missing for restarts).
- **OPP** (defending team's pre-match ratings, mean and sd): log PPDA, pressing height, mix-adjusted block height, defensive height axis, space conceded deep axis, reception depth.
- **OWN** (passing team's pre-match ratings, mean and sd): possession vs direct axis, passes per possession, verticality axis.
- Never used: phase labels (they look 10 s ahead), smoothed full-season ratings, any post-pass field or identity. Low-confidence ratings (first 5 matches) are kept with their larger sd.

## Selection (development, out-of-fold, same 5 folds and seeds as v1)

Groups added in the order START, OPP, OWN; kept only if log loss improves in all 5 folds and pooled ECE is no worse. Change in log loss per fold vs the current set.

**Clarification of the ECE rule (made after results were seen).** Under the rule as first written (pooled ECE may not rise at all), +START improved log loss in all 5 folds but its pooled ECE was 0.001029 against the base's 0.000987 (both 0.0010 to four decimals), so it was rejected. The project owner then clarified "no worse" as "pooled ECE may rise by at most 0.002", the tolerance used for xG v1.1 and for the by-type check. Because this was decided after seeing the tie, both paths are reported; the final model is taken from path (b) only if it also beats v1 by the replacement rule.

**Path (a), strict (as first run):**

| candidate | group | fold1_delta_ll | fold2_delta_ll | fold3_delta_ll | fold4_delta_ll | fold5_delta_ll | folds_better | pooled_ll | pooled_ll_current | pooled_ece | pooled_ece_current | kept |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| START-ONLY+START | START | -0.00255 | -0.00229 | -0.00220 | -0.00269 | -0.00237 | 5 | 0.29788 | 0.30029 | 0.00103 | 0.00099 | False |
| START-ONLY+OPP | OPP | 0.00067 | 0.00090 | 0.00071 | 0.00059 | 0.00076 | 0 | 0.30102 | 0.30029 | 0.00115 | 0.00099 | False |
| START-ONLY+OWN | OWN | 0.00023 | 0.00049 | 0.00104 | 0.00006 | 0.00011 | 0 | 0.30068 | 0.30029 | 0.00124 | 0.00099 | False |

**Path (b), clarified (START kept; OPP and OWN re-tested on top of base+START; base and +START runs reused from (a)):**

| candidate | group | fold1_delta_ll | fold2_delta_ll | fold3_delta_ll | fold4_delta_ll | fold5_delta_ll | folds_better | pooled_ll | pooled_ll_current | pooled_ece | pooled_ece_current | kept | reused_from_a |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| START-ONLY+START | START | -0.00255 | -0.00229 | -0.00220 | -0.00269 | -0.00237 | 5 | 0.29788 | 0.30029 | 0.00103 | 0.00099 | True | True |
| START-ONLY+START+OPP | OPP | 0.00065 | 0.00055 | 0.00051 | 0.00071 | 0.00067 | 0 | 0.29849 | 0.29788 | 0.00137 | 0.00103 | False | False |
| START-ONLY+START+OWN | OWN | 0.00019 | 0.00067 | 0.00065 | 0.00042 | 0.00045 | 0 | 0.29835 | 0.29788 | 0.00124 | 0.00103 | False | False |

**Both paths against v1:**

| path | groups kept | folds better than v1 | pooled LL | pooled ECE | v1 pooled ECE | by-type rule | replaces v1 |
|---|---|---|---|---|---|---|---|
| (a) strict | none | 1 | 0.30029 | 0.00099 | 0.00089 | False | False |
| (b) clarified | START | 5 | 0.29788 | 0.00103 | 0.00089 | False | False |

Path (b) against v1 with no ECE tolerance would NOT pass (v2 pooled ECE 0.001029 vs v1 0.000888).

**Chosen path:** (a). **Groups kept:** none. **Tuned settings (all development data):** {'learning_rate': 0.1, 'max_iter': 200, 'max_leaf_nodes': 127, 'min_samples_leaf': 50}. Per fold: {'0': {'learning_rate': 0.1, 'max_iter': 200, 'max_leaf_nodes': 63, 'min_samples_leaf': 50}, '1': {'learning_rate': 0.1, 'max_iter': 200, 'max_leaf_nodes': 127, 'min_samples_leaf': 400}, '2': {'learning_rate': 0.1, 'max_iter': 200, 'max_leaf_nodes': 63, 'min_samples_leaf': 400}, '3': {'learning_rate': 0.1, 'max_iter': 200, 'max_leaf_nodes': 63, 'min_samples_leaf': 400}, '4': {'learning_rate': 0.1, 'max_iter': 200, 'max_leaf_nodes': 127, 'min_samples_leaf': 200}}.

## v1 vs v2 on development data

| fold | v1 log loss | v2 log loss | v2 - v1 |
|---|---|---|---|
| 1 | 0.30253 | 0.30253 | 0.00000 |
| 2 | 0.29726 | 0.29705 | -0.00021 |
| 3 | 0.30073 | 0.30073 | 0.00000 |
| 4 | 0.30001 | 0.30009 | 0.00008 |
| 5 | 0.30083 | 0.30112 | 0.00028 |

| model | log_loss | brier | auc | ece |
|---|---|---|---|---|
| xpass-v1 | 0.3003 | 0.0927 | 0.8985 | 0.0009 |
| xpass-v2 | 0.3003 | 0.0927 | 0.8985 | 0.0010 |

By pass type (ECE):

| group | passes | ece_v1 | ece_v2 | diff_v1 | diff_v2 | ok |
|---|---|---|---|---|---|---|
| cross | 18948 | 0.0164 | 0.0147 | 0.0003 | -0.0003 | True |
| keeper passes | 43676 | 0.0035 | 0.0034 | 0.0005 | 0.0001 | True |
| long ball | 46541 | 0.0082 | 0.0083 | 0.0023 | 0.0023 | True |
| open play | 558687 | 0.0008 | 0.0012 | -0.0001 | -0.0001 | True |
| set pieces | 63433 | 0.0030 | 0.0044 | -0.0009 | -0.0005 | True |
| through ball | 2544 | 0.0464 | 0.0514 | 0.0053 | 0.0045 | False |

**Decision:** v1 STAYS current (v2 does not meet the rule). v2 better in 1/5 folds; pooled ECE 0.000987 vs 0.000888 (tolerance 0.0); pass-type rule not met.

## PCOE by team style (team-level per 100 passes; style = v1's tertiles of passes-so-far)

| version | style | team_pcoe_per100 | team_difficulty | player_pcoe_per100_open_play | players |
|---|---|---|---|---|---|
| v1 | possession | 0.493 | 0.167 | 1.202 | 99 |
| v1 | middle | -0.238 | 0.196 | 0.834 | 63 |
| v1 | direct | -0.478 | 0.226 | 0.566 | 78 |
| v2 | possession | 0.487 | 0.167 | 1.193 | 99 |
| v2 | middle | -0.237 | 0.196 | 0.830 | 63 |
| v2 | direct | -0.478 | 0.226 | 0.560 | 78 |

## PCOE by position (open play, players with 1,000+ open-play passes)

| position_group | v1 | v2 |
|---|---|---|
| attacking midfield | -1.08 | -1.04 |
| central midfield | 0.42 | 0.44 |
| centre-back | 1.99 | 1.95 |
| defensive midfield | 0.39 | 0.39 |
| full-back | 1.10 | 1.14 |
| goalkeeper | 0.58 | 0.62 |
| winger | -2.76 | -2.71 |

## Short forward ground pass: high press (top 20%, pressing height >= +2.24 m) vs low block (bottom 20%, <= -1.58 m)

| zone | high_press | low_block | difference |
|---|---|---|---|
| own third (x < 35) | 0.6576 | 0.6576 | 0.0000 |
| middle third | 0.6976 | 0.6976 | 0.0000 |
| final third (x >= 70) | 0.4822 | 0.4822 | 0.0000 |
| whole pitch | 0.6120 | 0.6120 | 0.0000 |

**The two surfaces are identical by construction:** no OPP feature passed selection in either path, so the chosen v2 model has no input that describes the opponent's press or block; the difference of 0 is not evidence that pressing does not matter.

## Descriptive: PCOE with path (b)'s model (base + START; not chosen)

Point estimates from out-of-fold predictions (no intervals), v1's definitions. The v1 column is v1's out-of-fold predictions through the same code and reproduces v1's published numbers.

Team PCOE per 100 passes by team style:

| style | v1 | v2 (chosen) | path (b) START, not chosen |
|---|---|---|---|
| possession | 0.493 | 0.487 | 0.442 |
| middle | -0.238 | -0.237 | -0.231 |
| direct | -0.478 | -0.478 | -0.416 |

Median open-play PCOE per 100 passes by position:

| position_group | v1 | v2 (chosen) | path (b) START, not chosen |
|---|---|---|---|
| attacking midfield | -1.08 | -1.04 | -0.74 |
| central midfield | 0.42 | 0.44 | 0.35 |
| centre-back | 1.99 | 1.95 | 1.60 |
| defensive midfield | 0.39 | 0.39 | 0.31 |
| full-back | 1.10 | 1.14 | 0.97 |
| goalkeeper | 0.58 | 0.62 | 0.60 |
| winger | -2.76 | -2.71 | -2.32 |

## The 10 biggest PCOE changes from v1 to v2 (player-seasons with 1,000+ passes)

| season | player | team | position | passes | pcoe_per100_v1 | pcoe_per100_v2 | change | reason |
|---|---|---|---|---|---|---|---|---|
| 2025-26 | Morgan Rogers | Aston Villa | attacking midfield | 1138 | -7.77 | -7.52 | 0.26 | retuning only (v2 has no team-context feature; max leaf nodes 63 -> 127): v2 expects 0.3 fewer completions per 100 passes, mostly on open play (-0.2) |
| 2024-25 | Jacob Murphy | Newcastle | winger | 1004 | -4.30 | -4.13 | 0.17 | retuning only (v2 has no team-context feature; max leaf nodes 63 -> 127): v2 expects 0.2 fewer completions per 100 passes, mostly on open play (-0.1) |
| 2025-26 | Djed Spence | Tottenham | full-back | 1103 | -1.66 | -1.81 | -0.15 | retuning only (v2 has no team-context feature; max leaf nodes 63 -> 127): v2 expects 0.1 more completions per 100 passes, mostly on open play (+0.1) |
| 2024-25 | Ethan Pinnock | Brentford | centre-back | 1080 | 2.53 | 2.38 | -0.15 | retuning only (v2 has no team-context feature; max leaf nodes 63 -> 127): v2 expects 0.1 more completions per 100 passes, mostly on long ball (+0.1) |
| 2024-25 | Jefferson Lerma | Crystal Palace | central midfield | 1121 | -2.20 | -2.06 | 0.14 | retuning only (v2 has no team-context feature; max leaf nodes 63 -> 127): v2 expects 0.1 fewer completions per 100 passes, mostly on long ball (-0.1) |
| 2025-26 | Jaidon Anthony | Burnley | wide midfield | 1004 | -4.79 | -4.93 | -0.14 | retuning only (v2 has no team-context feature; max leaf nodes 63 -> 127): v2 expects 0.1 more completions per 100 passes, mostly on open play (+0.1) |
| 2024-25 | Ben Davies | Tottenham | centre-back | 1023 | 1.96 | 1.83 | -0.14 | retuning only (v2 has no team-context feature; max leaf nodes 63 -> 127): v2 expects 0.1 more completions per 100 passes, mostly on open play (+0.1) |
| 2024-25 | Bilal El Khannouss | Leicester | attacking midfield | 1063 | -3.53 | -3.40 | 0.14 | retuning only (v2 has no team-context feature; max leaf nodes 63 -> 127): v2 expects 0.1 fewer completions per 100 passes, mostly on open play (-0.1) |
| 2025-26 | Robin Roefs | Sunderland | goalkeeper | 1467 | -1.26 | -1.14 | 0.13 | retuning only (v2 has no team-context feature; max leaf nodes 63 -> 127): v2 expects 0.1 fewer completions per 100 passes, mostly on keeper passes (-0.1) |
| 2024-25 | Gabriel Magalhães | Arsenal | centre-back | 1641 | 2.96 | 2.83 | -0.13 | retuning only (v2 has no team-context feature; max leaf nodes 63 -> 127): v2 expects 0.1 more completions per 100 passes, mostly on open play (+0.1) |

## Test: 2026-27 rounds 1-10 (scored once on 2026-11-20 06:46:58)

**Same test matches as v1; v2 chosen on development data only.** v1's numbers are those it recorded when it was scored; these matches are not a clean test of the v1-vs-v2 choice.

| model | log_loss | brier | auc | ece |
|---|---|---|---|---|
| xpass-v1 (recorded) | 0.3038 | 0.0941 | 0.9004 | 0.0024 |
| xpass-v2 | 0.3033 | 0.0939 | 0.9006 | 0.0013 |

## Pre-registered comparison

The clean v1 vs v2 comparison runs ONCE on 2026-27 matches from round 11 onwards, when at least 100 such matches are saved, with the same rule as above: v2 replaces v1 only if it beats v1 in >= 4 of 5 match-grouped folds, with pooled ECE no more than 0.002 above v1's (the clarified "no worse") and, by pass type (>= 1,000 passes), ECE no more than 0.002 above v1's and no group off by more than 0.03. Recorded in config/xpass_v2_preregistration.json.

### Amendment (2026-11-20, before any 2026-27 round 11+ match existed locally)

- **Challenger:** path (b), base + START, not the chosen path (a). Frozen separately: settings sha256 `cc36e482003a21d4e35cecc7bdb3a1922fec0cc803ad274d40139c7d0580f308`, boosting {'max_iter': 200, 'max_leaf_nodes': 127, 'min_samples_leaf': 400, 'learning_rate': 0.1}.
- **By-type check made noise-aware:** a pass type (>= 1,000 passes) fails only if the challenger's ECE minus v1's exceeds the 95th percentile of that difference across 200 bootstrap resamples of development matches. Everything else in the rule is unchanged.
- **Reason:** the fixed 0.002 by-type tolerance failed even the no-context model (path a, v1's features retuned) on through balls (ECE 0.05140 vs v1 0.04641, 2,544 development passes), so it measures noise in small pass types rather than an effect of team context.

### Amendment 2 (2026-11-20, before any 2026-27 round 11+ match existed locally)

- **Limits recomputed at the test-set size:** 200 bootstrap sets of 100 development matches each replace resamples of the full development set. These are the limits in force; the full-development limits are kept for the record. Everything else in the registration is unchanged.
- **Reason:** limits must match the test-set size.

| pass type | dev passes | dev ECE diff (b - v1) | limit, full dev (superseded) | passes per 100-match set (median) | limit, 100-match sets (in force) |
|---|---|---|---|---|---|
| cross | 18948 | -0.00292 | 0.00047 | 2498 | 0.00713 |
| keeper passes | 43676 | -0.00012 | 0.00179 | 5746 | 0.00365 |
| long ball | 46541 | -0.00235 | 0.00024 | 6107 | 0.00404 |
| open play | 558687 | 0.00016 | 0.00073 | 73662 | 0.00112 |
| set pieces | 63433 | 0.00020 | 0.00133 | 8345 | 0.00356 |
| through ball | 2544 | 0.00520 | 0.01606 | 335 | 0.03243 |
