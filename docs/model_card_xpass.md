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
