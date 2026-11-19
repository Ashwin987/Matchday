# Model card: style ratings v1 (style-ratings-v1)

- **Version:** style-ratings-v1 · **Data version:** pl-2024-27-v1
- **Code:** src/style_axes.py (axes, archetypes), src/style_ratings.py (state-space model, selection, test),
  src/style_outputs.py (outputs, this card), src/context_lpo.py (leave-player-out descriptors)
- **Inputs:** team_match_style_v1_2 (v1 descriptors, v1.1 block and reception measures, v1.2 offside trap
  usage), possession_phases_v1_5 (phase shares), manager_by_match (validated, no double-covered matches).
- **Development:** 2024-25 and 2025-26. **Test:** 2026-27 rounds 1-10, never used by any context model,
  scored once (marker data/context/style_ratings_v1/test_scored.json, metrics stored with it).

## Style axes (development seasons)

Descriptors with split-half reliability >= 0.6 in both development seasons (24): press_height_m, press_share_att_third, block_height_m, block_share_own_third, possession_share, passes_per_possession, seconds_per_possession, directness, progression_speed_ms, long_ball_share, field_tilt, attacks_left_share, attacks_right_share, crosses_per_entry, back_three_share, clearance_height_m, block_height_mix_m, recv_mean_x_m, recv_share_def_third, recv_share_behind_block, offside_trap_usage, counter_share, settled_share, transition_share. offside_line_m is deprecated and never used.
Transforms: log PPDA, logit for shares, square root for counts; standardised on development data.
Maximum-likelihood factor analysis, varimax rotation; parallel analysis kept 5 factors (used 5). Variance explained: axis1 23.9%, axis2 19.6%, axis3 10.9%, axis4 6.5%, axis5 5.9%.

| descriptor | axis1 | axis2 | axis3 | axis4 | axis5 |
|---|---|---|---|---|---|
| press_height_m | 0.29 | 0.76 | -0.31 | -0.04 | 0.04 |
| press_share_att_third | 0.29 | 0.59 | -0.17 | -0.04 | 0.1 |
| block_height_m | 0.27 | 0.79 | -0.38 | 0.01 | -0.11 |
| block_share_own_third | -0.25 | -0.74 | 0.41 | -0.01 | 0.13 |
| possession_share | 0.71 | 0.42 | -0.1 | -0.01 | -0.1 |
| passes_per_possession | 0.94 | 0.14 | -0.13 | 0.01 | -0.16 |
| seconds_per_possession | 0.94 | 0.16 | -0.11 | 0.01 | -0.12 |
| directness | -0.46 | -0.02 | 0.12 | -0.01 | 0.78 |
| progression_speed_ms | -0.59 | -0.12 | 0.17 | 0.02 | 0.7 |
| long_ball_share | -0.83 | -0.21 | 0.16 | -0.02 | 0.16 |
| field_tilt | 0.54 | 0.57 | -0.42 | -0.01 | 0.02 |
| attacks_left_share | 0.03 | -0.02 | 0.01 | 0.9 | -0.0 |
| attacks_right_share | 0.03 | 0.03 | -0.02 | -0.86 | -0.0 |
| crosses_per_entry | -0.19 | 0.08 | -0.0 | 0.0 | 0.04 |
| back_three_share | -0.2 | -0.15 | 0.07 | -0.07 | -0.1 |
| clearance_height_m | 0.09 | 0.48 | -0.19 | -0.02 | -0.06 |
| block_height_mix_m | 0.22 | 0.88 | -0.33 | -0.02 | -0.04 |
| recv_mean_x_m | 0.26 | 0.34 | -0.81 | -0.01 | -0.1 |
| recv_share_def_third | -0.2 | -0.25 | 0.94 | 0.01 | 0.09 |
| recv_share_behind_block | 0.09 | 0.81 | 0.4 | -0.01 | 0.04 |
| offside_trap_usage | 0.09 | 0.01 | -0.05 | 0.03 | -0.03 |
| counter_share | 0.1 | 0.08 | -0.01 | -0.01 | 0.35 |
| settled_share | 0.83 | 0.13 | -0.1 | -0.0 | -0.19 |
| transition_share | -0.82 | -0.31 | 0.18 | 0.0 | 0.01 |

- **axis1: possession vs direct**: passes and seconds per possession, settled-attack share and possession share load positively; long-ball share and transition share negatively.
- **axis2: defensive height**: mix-adjusted block height, block height, pressing height and receptions conceded behind the block load positively; the share of defending in the own third negatively.
- **axis3: space conceded deep**: the share of opponent receptions in the own third loads positively, the mean depth of opponent receptions negatively.
- **axis4: flank bias (left vs right)**: share of final-third entries down the left (+) vs the right (-).
- **axis5: verticality**: directness and progression speed load positively (counter share weakly).

## Archetypes

Gaussian mixture on standardised development team-season axis scores, diagonal covariance with a 0.1 floor, 3-6 components by BIC with every component holding >= 3 team-seasons -> 3 archetypes. Without the floor, BIC preferred components holding one team-season (Nottingham Forest 2024-25); the floor and the minimum size were set after seeing that. 2026-27 team-seasons (10 matches) are assigned with the fitted model, not refitted.

- **Archetype 0** (development centre: axis1 +0.39, axis2 +0.27, axis3 +0.01, axis4 -0.07, axis5 -0.04): Arsenal 2024-25, Brentford 2024-25, Brighton 2024-25, Chelsea 2024-25, Liverpool 2024-25, Man City 2024-25, Newcastle 2024-25, Tottenham 2024-25, Arsenal 2025-26, Brighton 2025-26, Chelsea 2025-26, Liverpool 2025-26, Man City 2025-26, Man Utd 2025-26, Newcastle 2025-26, Tottenham 2025-26, Arsenal 2026-27, Brighton 2026-27, Chelsea 2026-27, Ipswich 2026-27, Leeds 2026-27, Man City 2026-27, Man Utd 2026-27, Tottenham 2026-27
- **Archetype 1** (development centre: axis1 -0.59, axis2 -0.09, axis3 -0.07, axis4 +0.00, axis5 +0.23): Bournemouth 2024-25, Crystal Palace 2024-25, Everton 2024-25, Ipswich 2024-25, Nottingham Forest 2024-25, Bournemouth 2025-26, Brentford 2025-26, Burnley 2025-26, Crystal Palace 2025-26, Everton 2025-26, Leeds 2025-26, Nottingham Forest 2025-26, Sunderland 2025-26, West Ham 2025-26, Wolves 2025-26, Bournemouth 2026-27, Brentford 2026-27, Coventry 2026-27, Crystal Palace 2026-27, Hull 2026-27, Liverpool 2026-27, Nottingham Forest 2026-27, Sunderland 2026-27
- **Archetype 2** (development centre: axis1 +0.21, axis2 -0.36, axis3 +0.10, axis4 +0.12, axis5 -0.30): Aston Villa 2024-25, Fulham 2024-25, Leicester 2024-25, Man Utd 2024-25, Southampton 2024-25, West Ham 2024-25, Wolves 2024-25, Aston Villa 2025-26, Fulham 2025-26, Aston Villa 2026-27, Everton 2026-27, Fulham 2026-27, Newcastle 2026-27

## Model

For team i against j in match m (metric standardised with its development mean and SD):

    y = mu + h*home + a_i(t) + b_j(t) + g'z + e,   e ~ N(0, r)

z = shares of the match's minutes leading, trailing, with a man more and with a man fewer (team i's side).
a_i (own style) and b_j (the effect j induces on its opponents) follow random walks between matches
(variance q_a, q_b per match). At a new season a and b shrink toward 0 by (1 - s) with the marginal prior kept
at v0; a promoted team (not in the previous season) restarts at a ~ N(m_p, v_p). mu, h, g are static states
with a diffuse prior. **Zero-sum metrics** (possession share, field tilt): one observation per match, the
home value minus 0.5 = h + a_home - a_away + g'z + e (no mu, no b). **Counts** (offside_trap_usage): square
root. The filter runs forward in kickoff order; both teams' observations of a match are predicted jointly
before either updates the state, so a pre-match rating uses earlier matches only. An RTS smoother gives
full-season ratings (reporting_only = true, never model input). Ratings in each team's first 5 matches are
flagged low_confidence.

## Hyperparameters (chosen on 2024-25 + 2025-26 only, frozen)

Maximum one-step-ahead predictive log-likelihood (Nelder-Mead) on development matches only. settings sha256 `760f30fcbf55cc70764e078480544390741e222dc81855367b3a3b0b4e26fe31`. Values in standardised units (scale_sd = the metric's development SD). The promoted-team prior is learned from the three teams promoted into 2025-26 only, so it is weakly identified.

| metric | q_a | q_b | r | s | v0_a | v0_b | m_p | v_p | scale_sd |
|---|---|---|---|---|---|---|---|---|---|
| axis1 | 0.004 | 0.0034 | 0.407 | 0.0945 | 0.5222 | 0.1147 | -0.3938 | 0.3858 | 0.982 |
| axis2 | 0.0008 | 0.0001 | 0.6707 | 0.0225 | 0.1591 | 0.1507 | 0.0569 | 0.0291 | 0.979 |
| axis3 | 0.0023 | 0.0037 | 0.6257 | 0.4898 | 0.1383 | 0.2025 | 0.0953 | 0.1009 | 0.993 |
| axis4 | 0.0 | 0.0024 | 0.8528 | 0.338 | 0.0928 | 0.0043 | 0.0106 | 0.0019 | 0.9352 |
| axis5 | 0.0058 | 0.0013 | 0.7388 | 0.4802 | 0.0749 | 0.0414 | 0.0738 | 0.192 | 0.9276 |
| possession_share | 0.0055 | 0.0 | 0.2424 | 0.0478 | 0.5205 | 0.0 | -0.3106 | 0.3107 | 0.1102 |
| passes_per_possession | 0.0043 | 0.0033 | 0.3755 | 0.0635 | 0.5833 | 0.1378 | -0.2776 | 0.0025 | 1.0284 |
| directness | 0.0056 | 0.0015 | 0.6121 | 0.2262 | 0.2412 | 0.0573 | 0.1531 | 0.1403 | 0.0594 |
| progression_speed_ms | 0.0048 | 0.0018 | 0.5398 | 0.2406 | 0.2793 | 0.0465 | 0.5767 | 0.3089 | 0.3564 |
| long_ball_share | 0.0071 | 0.004 | 0.3314 | 0.1076 | 0.5221 | 0.136 | -0.0055 | 0.4443 | 0.055 |
| field_tilt | 0.0029 | 0.0 | 0.2916 | 0.0002 | 0.3761 | 0.0 | -0.4704 | 0.0876 | 0.162 |
| log_ppda | 0.0021 | 0.0022 | 0.6154 | 0.0 | 0.1462 | 0.2047 | 0.4124 | 0.0005 | 0.3595 |
| press_height_m | 0.0007 | 0.0003 | 0.5989 | 0.0164 | 0.208 | 0.2299 | 0.0398 | 0.0713 | 5.9656 |
| block_height_mix_m | 0.0005 | 0.0008 | 0.5636 | 0.0002 | 0.2165 | 0.2374 | -0.0386 | 0.0434 | 4.8606 |
| offside_trap_usage | 0.0024 | 0.0002 | 0.8505 | 0.008 | 0.0768 | 0.0075 | -0.0868 | 0.0272 | 0.6872 |
| recv_mean_x_m | 0.0026 | 0.0065 | 0.4694 | 0.2677 | 0.1849 | 0.2371 | -0.1684 | 0.0707 | 4.9527 |
| recv_share_behind_block | 0.0018 | 0.0001 | 0.7428 | 0.081 | 0.1351 | 0.0976 | -0.0479 | 0.0301 | 0.0479 |
| crosses_per_entry | 0.0028 | 0.0008 | 0.7433 | 0.0524 | 0.0442 | 0.0069 | 0.1569 | 0.0586 | 0.173 |

## Development validation (one-step-ahead, out of sample by construction)

RMSE (metric units):

| metric | filter | no_opponent | no_game_state | season_mean | last5_mean | league_mean |
|---|---|---|---|---|---|---|
| axis1 | 0.719 | 0.782 | 0.768 | 0.832 | 0.856 | 0.984 |
| axis2 | 0.853 | 0.923 | 0.877 | 0.973 | 1.024 | 0.98 |
| axis3 | 0.87 | 0.957 | 0.872 | 0.989 | 1.03 | 0.995 |
| axis4 | 0.907 | 0.92 | 0.899 | 0.942 | 0.975 | 0.938 |
| axis5 | 0.865 | 0.887 | 0.866 | 0.919 | 0.947 | 0.93 |
| block_height_mix_m | 3.946 | 4.469 | 4.129 | 4.76 | 4.998 | 4.865 |
| crosses_per_entry | 0.158 | 0.16 | 0.163 | 0.172 | 0.175 | 0.173 |
| directness | 0.051 | 0.053 | 0.052 | 0.055 | 0.056 | 0.06 |
| field_tilt | 0.105 | 0.105 | 0.123 | 0.152 | 0.159 | 0.162 |
| log_ppda | 0.308 | 0.343 | 0.319 | 0.358 | 0.373 | 0.36 |
| long_ball_share | 0.038 | 0.043 | 0.043 | 0.047 | 0.048 | 0.055 |
| offside_trap_usage | 0.665 | 0.665 | 0.658 | 0.685 | 0.704 | 0.689 |
| passes_per_possession | 0.731 | 0.813 | 0.789 | 0.867 | 0.893 | 1.03 |
| possession_share | 0.068 | 0.068 | 0.082 | 0.105 | 0.107 | 0.11 |
| press_height_m | 4.984 | 5.532 | 5.157 | 5.833 | 6.113 | 5.972 |
| progression_speed_ms | 0.293 | 0.306 | 0.305 | 0.323 | 0.331 | 0.357 |
| recv_mean_x_m | 3.919 | 4.546 | 4.095 | 4.767 | 4.963 | 4.962 |
| recv_share_behind_block | 0.044 | 0.046 | 0.044 | 0.048 | 0.05 | 0.048 |

Predictive log-likelihood per observation (standardised units; higher is better):

| metric | filter | no_opponent | no_game_state | season_mean | last5_mean | league_mean |
|---|---|---|---|---|---|---|
| axis1 | -1.101 | -1.188 | -1.17 | -1.254 | -1.282 | -1.423 |
| axis2 | -1.282 | -1.363 | -1.31 | -1.416 | -1.467 | -1.423 |
| axis3 | -1.284 | -1.381 | -1.29 | -1.417 | -1.458 | -1.423 |
| axis4 | -1.391 | -1.404 | -1.381 | -1.428 | -1.462 | -1.423 |
| axis5 | -1.35 | -1.375 | -1.352 | -1.412 | -1.442 | -1.423 |
| block_height_mix_m | -1.206 | -1.335 | -1.256 | -1.4 | -1.449 | -1.422 |
| crosses_per_entry | -1.336 | -1.345 | -1.363 | -1.418 | -1.435 | -1.425 |
| directness | -1.272 | -1.309 | -1.286 | -1.353 | -1.37 | -1.423 |
| field_tilt | -0.954 | -0.954 | -1.136 | -1.355 | -1.402 | -1.42 |
| log_ppda | -1.262 | -1.37 | -1.299 | -1.415 | -1.457 | -1.422 |
| long_ball_share | -1.033 | -1.166 | -1.168 | -1.264 | -1.287 | -1.422 |
| offside_trap_usage | -1.385 | -1.386 | -1.377 | -1.417 | -1.444 | -1.422 |
| passes_per_possession | -1.066 | -1.179 | -1.149 | -1.249 | -1.279 | -1.423 |
| possession_share | -0.906 | -0.906 | -1.112 | -1.371 | -1.389 | -1.421 |
| press_height_m | -1.235 | -1.341 | -1.273 | -1.398 | -1.445 | -1.422 |
| progression_speed_ms | -1.216 | -1.26 | -1.261 | -1.322 | -1.347 | -1.423 |
| recv_mean_x_m | -1.171 | -1.326 | -1.227 | -1.383 | -1.424 | -1.423 |
| recv_share_behind_block | -1.333 | -1.382 | -1.345 | -1.416 | -1.461 | -1.423 |

Coverage of the 80% / 90% predictive intervals:

| metric | filter | no_opponent | no_game_state | season_mean | last5_mean | league_mean |
|---|---|---|---|---|---|---|
| axis1 | 0.81 / 0.901 | 0.82 / 0.911 | 0.811 / 0.9 | 0.838 / 0.913 | 0.834 / 0.911 | 0.82 / 0.928 |
| axis2 | 0.811 / 0.901 | 0.796 / 0.901 | 0.8 / 0.906 | 0.818 / 0.916 | 0.798 / 0.907 | 0.811 / 0.914 |
| axis3 | 0.809 / 0.901 | 0.805 / 0.911 | 0.809 / 0.904 | 0.838 / 0.92 | 0.832 / 0.918 | 0.845 / 0.923 |
| axis4 | 0.81 / 0.911 | 0.818 / 0.911 | 0.807 / 0.907 | 0.833 / 0.921 | 0.827 / 0.909 | 0.815 / 0.905 |
| axis5 | 0.811 / 0.907 | 0.812 / 0.899 | 0.816 / 0.906 | 0.811 / 0.899 | 0.805 / 0.894 | 0.822 / 0.908 |
| block_height_mix_m | 0.81 / 0.896 | 0.805 / 0.9 | 0.811 / 0.902 | 0.814 / 0.912 | 0.809 / 0.908 | 0.811 / 0.916 |
| crosses_per_entry | 0.841 / 0.918 | 0.844 / 0.92 | 0.841 / 0.918 | 0.834 / 0.912 | 0.824 / 0.903 | 0.813 / 0.899 |
| directness | 0.824 / 0.911 | 0.826 / 0.91 | 0.829 / 0.912 | 0.837 / 0.912 | 0.823 / 0.911 | 0.844 / 0.925 |
| field_tilt | 0.796 / 0.911 | 0.796 / 0.911 | 0.799 / 0.901 | 0.817 / 0.924 | 0.808 / 0.918 | 0.796 / 0.904 |
| log_ppda | 0.809 / 0.905 | 0.812 / 0.908 | 0.81 / 0.906 | 0.831 / 0.918 | 0.819 / 0.909 | 0.813 / 0.901 |
| long_ball_share | 0.822 / 0.901 | 0.819 / 0.909 | 0.816 / 0.908 | 0.815 / 0.909 | 0.817 / 0.905 | 0.83 / 0.921 |
| offside_trap_usage | 0.747 / 0.9 | 0.741 / 0.899 | 0.739 / 0.901 | 0.787 / 0.924 | 0.802 / 0.907 | 0.688 / 0.932 |
| passes_per_possession | 0.813 / 0.906 | 0.815 / 0.909 | 0.824 / 0.905 | 0.843 / 0.925 | 0.828 / 0.92 | 0.841 / 0.934 |
| possession_share | 0.816 / 0.908 | 0.816 / 0.908 | 0.807 / 0.9 | 0.833 / 0.929 | 0.825 / 0.93 | 0.792 / 0.922 |
| press_height_m | 0.8 / 0.904 | 0.812 / 0.9 | 0.812 / 0.903 | 0.824 / 0.915 | 0.816 / 0.911 | 0.829 / 0.911 |
| progression_speed_ms | 0.824 / 0.912 | 0.825 / 0.912 | 0.83 / 0.914 | 0.825 / 0.907 | 0.818 / 0.903 | 0.83 / 0.915 |
| recv_mean_x_m | 0.816 / 0.911 | 0.801 / 0.899 | 0.807 / 0.899 | 0.837 / 0.925 | 0.824 / 0.922 | 0.83 / 0.925 |
| recv_share_behind_block | 0.828 / 0.916 | 0.819 / 0.914 | 0.827 / 0.918 | 0.828 / 0.913 | 0.809 / 0.902 | 0.826 / 0.926 |

## How much opponents matter (smoothed states, development observations)

| metric | var_own_a_share_of_y | var_opponent_share_of_y | opponent_share_of_a_plus_b | note |
|---|---|---|---|---|
| axis1 | 0.391 | 0.126 | 0.244 |  |
| axis2 | 0.134 | 0.144 | 0.517 |  |
| axis3 | 0.11 | 0.198 | 0.643 |  |
| axis4 | 0.068 | 0.041 | 0.374 |  |
| axis5 | 0.124 | 0.054 | 0.303 |  |
| possession_share | 0.345 | 0.345 | 0.5 | zero-sum: opponent enters as -a_j |
| passes_per_possession | 0.406 | 0.149 | 0.269 |  |
| directness | 0.239 | 0.067 | 0.218 |  |
| progression_speed_ms | 0.295 | 0.076 | 0.204 |  |
| long_ball_share | 0.396 | 0.166 | 0.295 |  |
| field_tilt | 0.32 | 0.32 | 0.5 | zero-sum: opponent enters as -a_j |
| log_ppda | 0.142 | 0.192 | 0.575 |  |
| press_height_m | 0.16 | 0.181 | 0.53 |  |
| block_height_mix_m | 0.171 | 0.208 | 0.549 |  |
| offside_trap_usage | 0.107 | 0.006 | 0.052 |  |
| recv_mean_x_m | 0.197 | 0.261 | 0.57 |  |
| recv_share_behind_block | 0.121 | 0.097 | 0.444 |  |
| crosses_per_entry | 0.092 | 0.02 | 0.181 |  |

## Manager changes (development; descriptive only, no claim about results)

Mean |change in pre-match a| over the 5 matches after a change vs all 5-match windows without one (share_random_means_below = share of 2,000 random draws of the same size with a smaller mean).

| metric | changes | random_windows | mean_jump_change | mean_jump_random | ratio | share_random_means_below |
|---|---|---|---|---|---|---|
| axis1 | 22 | 1212 | 0.2 | 0.142 | 1.407 | 0.96 |
| axis2 | 22 | 1212 | 0.071 | 0.078 | 0.913 | 0.37 |
| axis3 | 22 | 1212 | 0.072 | 0.113 | 0.634 | 0.014 |
| axis4 | 22 | 1212 | 0.047 | 0.056 | 0.838 | 0.223 |
| axis5 | 22 | 1212 | 0.163 | 0.134 | 1.222 | 0.899 |
| block_height_mix_m | 22 | 1212 | 0.308 | 0.38 | 0.811 | 0.264 |
| crosses_per_entry | 22 | 1212 | 0.017 | 0.016 | 1.074 | 0.685 |
| directness | 22 | 1212 | 0.013 | 0.01 | 1.358 | 0.963 |
| field_tilt | 22 | 1212 | 0.017 | 0.02 | 0.859 | 0.315 |
| log_ppda | 22 | 1212 | 0.029 | 0.034 | 0.857 | 0.229 |
| long_ball_share | 22 | 1212 | 0.014 | 0.01 | 1.478 | 0.983 |
| offside_trap_usage | 22 | 1212 | 0.051 | 0.066 | 0.773 | 0.081 |
| passes_per_possession | 22 | 1212 | 0.253 | 0.151 | 1.676 | 0.994 |
| possession_share | 22 | 1212 | 0.019 | 0.017 | 1.112 | 0.722 |
| press_height_m | 22 | 1212 | 0.362 | 0.497 | 0.729 | 0.112 |
| progression_speed_ms | 22 | 1212 | 0.065 | 0.056 | 1.163 | 0.798 |
| recv_mean_x_m | 22 | 1212 | 0.404 | 0.578 | 0.699 | 0.04 |
| recv_share_behind_block | 22 | 1212 | 0.003 | 0.005 | 0.728 | 0.064 |

## Sense check: Chelsea 2025-26

| metric | spell | matches | raw_mean | adjusted_a_fullseason | adjusted_a_prematch_end | opponent_effect_faced |
|---|---|---|---|---|---|---|
| block_height_mix_m | 0: Enzo Maresca | 19 | 33.525 | 2.569 | 2.747 | -0.094 |
| block_height_mix_m | 1: Calum McFarlane | 2 | 29.643 | 2.552 | 2.624 | -1.86 |
| block_height_mix_m | 2: Liam Rosenior | 13 | 32.072 | 2.529 | 2.239 | -0.31 |
| block_height_mix_m | 3: Calum McFarlane | 4 | 33.052 | 2.542 | 2.436 | -0.337 |
| block_height_mix_m | season rank among 20 (1 = highest) | 38 | 4.0 | 4.0 |  |  |
| recv_mean_x_m | 0: Enzo Maresca | 19 | 54.912 | 2.876 | 3.015 | -0.439 |
| recv_mean_x_m | 1: Calum McFarlane | 2 | 51.153 | 2.716 | 2.724 | -1.215 |
| recv_mean_x_m | 2: Liam Rosenior | 13 | 55.726 | 2.771 | 2.615 | -0.643 |
| recv_mean_x_m | 3: Calum McFarlane | 4 | 56.039 | 2.739 | 2.914 | -1.088 |
| recv_mean_x_m | season rank among 20 (1 = highest) | 38 | 3.0 | 3.0 |  |  |
| recv_share_behind_block | 0: Enzo Maresca | 19 | 0.152 | 0.02 | 0.021 | 0.002 |
| recv_share_behind_block | 1: Calum McFarlane | 2 | 0.141 | 0.022 | 0.022 | -0.012 |
| recv_share_behind_block | 2: Liam Rosenior | 13 | 0.138 | 0.021 | 0.02 | -0.003 |
| recv_share_behind_block | 3: Calum McFarlane | 4 | 0.129 | 0.02 | 0.019 | 0.006 |
| recv_share_behind_block | season rank among 20 (1 = highest) | 38 | 3.0 | 5.0 |  |  |

## Test: 2026-27 rounds 1-10 (scored once on 2026-11-18 18:26:49)

RMSE:

| metric | filter | no_opponent | no_game_state | season_mean | last5_mean | league_mean |
|---|---|---|---|---|---|---|
| axis1 | 0.721 | 0.847 | 0.813 | 0.99 | 0.939 | 1.068 |
| axis2 | 0.767 | 0.792 | 0.787 | 0.958 | 0.894 | 0.899 |
| axis3 | 0.847 | 0.9 | 0.858 | 1.004 | 1.015 | 0.931 |
| axis4 | 0.863 | 0.877 | 0.853 | 0.969 | 0.969 | 0.865 |
| axis5 | 0.906 | 0.912 | 0.908 | 0.994 | 0.987 | 0.943 |
| block_height_mix_m | 3.55 | 3.799 | 3.77 | 4.787 | 4.475 | 4.437 |
| crosses_per_entry | 0.148 | 0.149 | 0.159 | 0.166 | 0.163 | 0.165 |
| directness | 0.054 | 0.055 | 0.055 | 0.06 | 0.059 | 0.061 |
| field_tilt | 0.088 | 0.088 | 0.126 | 0.157 | 0.151 | 0.164 |
| log_ppda | 0.295 | 0.315 | 0.321 | 0.383 | 0.352 | 0.372 |
| long_ball_share | 0.04 | 0.048 | 0.047 | 0.055 | 0.054 | 0.066 |
| offside_trap_usage | 0.626 | 0.628 | 0.634 | 0.717 | 0.676 | 0.677 |
| passes_per_possession | 0.756 | 0.876 | 0.853 | 1.02 | 0.959 | 1.124 |
| possession_share | 0.069 | 0.069 | 0.095 | 0.127 | 0.119 | 0.13 |
| press_height_m | 4.95 | 5.089 | 5.229 | 5.956 | 5.739 | 5.774 |
| progression_speed_ms | 0.318 | 0.334 | 0.337 | 0.367 | 0.358 | 0.394 |
| recv_mean_x_m | 3.593 | 4.088 | 3.908 | 4.755 | 4.683 | 4.539 |
| recv_share_behind_block | 0.044 | 0.047 | 0.044 | 0.053 | 0.051 | 0.05 |

Log-likelihood per observation:

| metric | filter | no_opponent | no_game_state | season_mean | last5_mean | league_mean |
|---|---|---|---|---|---|---|
| axis1 | -1.105 | -1.274 | -1.228 | -1.456 | -1.383 | -1.51 |
| axis2 | -1.185 | -1.225 | -1.212 | -1.398 | -1.344 | -1.34 |
| axis3 | -1.265 | -1.324 | -1.277 | -1.431 | -1.441 | -1.359 |
| axis4 | -1.341 | -1.358 | -1.329 | -1.455 | -1.455 | -1.347 |
| axis5 | -1.396 | -1.403 | -1.398 | -1.494 | -1.483 | -1.436 |
| block_height_mix_m | -1.115 | -1.19 | -1.173 | -1.404 | -1.347 | -1.335 |
| crosses_per_entry | -1.266 | -1.277 | -1.334 | -1.378 | -1.364 | -1.372 |
| directness | -1.329 | -1.344 | -1.348 | -1.431 | -1.413 | -1.451 |
| field_tilt | -0.818 | -0.818 | -1.168 | -1.393 | -1.348 | -1.431 |
| log_ppda | -1.225 | -1.291 | -1.309 | -1.487 | -1.402 | -1.453 |
| long_ball_share | -1.07 | -1.262 | -1.245 | -1.44 | -1.409 | -1.645 |
| offside_trap_usage | -1.328 | -1.333 | -1.341 | -1.463 | -1.404 | -1.404 |
| passes_per_possession | -1.104 | -1.26 | -1.235 | -1.437 | -1.354 | -1.516 |
| possession_share | -0.945 | -0.945 | -1.311 | -1.597 | -1.507 | -1.614 |
| press_height_m | -1.234 | -1.262 | -1.289 | -1.418 | -1.384 | -1.388 |
| progression_speed_ms | -1.305 | -1.358 | -1.369 | -1.466 | -1.429 | -1.528 |
| recv_mean_x_m | -1.105 | -1.233 | -1.186 | -1.379 | -1.366 | -1.339 |
| recv_share_behind_block | -1.334 | -1.39 | -1.34 | -1.54 | -1.475 | -1.462 |

Coverage 80% / 90%:

| metric | filter | no_opponent | no_game_state | season_mean | last5_mean | league_mean |
|---|---|---|---|---|---|---|
| axis1 | 0.81 / 0.915 | 0.765 / 0.865 | 0.79 / 0.87 | 0.74 / 0.84 | 0.78 / 0.86 | 0.74 / 0.865 |
| axis2 | 0.825 / 0.905 | 0.825 / 0.945 | 0.845 / 0.89 | 0.805 / 0.905 | 0.855 / 0.955 | 0.825 / 0.93 |
| axis3 | 0.855 / 0.915 | 0.82 / 0.915 | 0.855 / 0.92 | 0.825 / 0.895 | 0.84 / 0.905 | 0.84 / 0.905 |
| axis4 | 0.815 / 0.925 | 0.79 / 0.93 | 0.8 / 0.915 | 0.775 / 0.885 | 0.825 / 0.885 | 0.81 / 0.94 |
| axis5 | 0.82 / 0.9 | 0.83 / 0.9 | 0.81 / 0.895 | 0.79 / 0.89 | 0.8 / 0.91 | 0.81 / 0.91 |
| block_height_mix_m | 0.84 / 0.91 | 0.88 / 0.925 | 0.83 / 0.91 | 0.805 / 0.895 | 0.84 / 0.935 | 0.835 / 0.93 |
| crosses_per_entry | 0.855 / 0.93 | 0.845 / 0.94 | 0.86 / 0.92 | 0.85 / 0.935 | 0.855 / 0.945 | 0.86 / 0.935 |
| directness | 0.8 / 0.915 | 0.81 / 0.92 | 0.81 / 0.915 | 0.795 / 0.89 | 0.82 / 0.895 | 0.82 / 0.905 |
| field_tilt | 0.85 / 0.94 | 0.85 / 0.94 | 0.77 / 0.9 | 0.76 / 0.85 | 0.82 / 0.9 | 0.76 / 0.9 |
| log_ppda | 0.805 / 0.905 | 0.85 / 0.94 | 0.785 / 0.905 | 0.765 / 0.865 | 0.825 / 0.915 | 0.795 / 0.9 |
| long_ball_share | 0.835 / 0.91 | 0.825 / 0.89 | 0.82 / 0.875 | 0.755 / 0.84 | 0.805 / 0.88 | 0.745 / 0.86 |
| offside_trap_usage | 0.81 / 0.92 | 0.795 / 0.905 | 0.77 / 0.905 | 0.78 / 0.865 | 0.79 / 0.885 | 0.695 / 0.935 |
| passes_per_possession | 0.77 / 0.895 | 0.78 / 0.88 | 0.765 / 0.88 | 0.765 / 0.875 | 0.805 / 0.865 | 0.77 / 0.895 |
| possession_share | 0.8 / 0.87 | 0.8 / 0.87 | 0.71 / 0.79 | 0.76 / 0.84 | 0.78 / 0.86 | 0.72 / 0.82 |
| press_height_m | 0.775 / 0.9 | 0.825 / 0.925 | 0.8 / 0.885 | 0.79 / 0.88 | 0.81 / 0.925 | 0.81 / 0.925 |
| progression_speed_ms | 0.81 / 0.9 | 0.79 / 0.88 | 0.79 / 0.89 | 0.775 / 0.875 | 0.77 / 0.91 | 0.82 / 0.9 |
| recv_mean_x_m | 0.855 / 0.92 | 0.835 / 0.935 | 0.825 / 0.93 | 0.775 / 0.885 | 0.8 / 0.925 | 0.83 / 0.925 |
| recv_share_behind_block | 0.785 / 0.93 | 0.79 / 0.9 | 0.815 / 0.93 | 0.76 / 0.84 | 0.785 / 0.885 | 0.775 / 0.9 |

## Known limits

- Event data only: no tracking, so lines, pressing and space are inferred from on-ball events.
- Several descriptors have low reliability and were left out of the axes (e.g. PPDA 0.54 in 2024-25, counter-press measures, interception and tackle heights).
- Formation labels are dominated by 4-2-3-1 (959 of 1,720 starting formations), so shape carries little signal.
- The offside line was rejected as a measure (it records where offside passes were aimed); provoked_line_height failed the reliability rule; only offside_trap_usage (a count) is used.
- The promoted-team prior rests on three teams; 2024-25 starts every team from the same prior.
- Hyperparameters are per metric; opponent effects are additive and constant within a match.
