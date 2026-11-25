# Player roles (roles-v1)

- **Model version:** roles-v1 · **Data version:** pl-2024-27-v1 · **Settings sha256:** `62226f8a6d1cfc8aa6e72090c51130d560764376054c389983a2fa73c81217d0`
- **Code:** src/roles.py (`counts`, `select`, `final`, `report`), visuals src/viz/build_roles_visuals.py
- **What it is:** a description of what each outfield player does and where (zones, action mix, pass profile), with NO value or outcome columns (no possession value, xG, xPass/PCOE, goals or results).
- **Units:** player x season x team with >= 900 outfield minutes; fitted on 2024-25, 2025-26 (645 units); 2026-27 rounds 1-10 projected (51 units). Goalkeepers are their own fixed role (68 goalkeeper units, not clustered).
- **Space:** on-ball grid NMF 6 components, defensive grid NMF 6, action mix + pass profile PCA 7 components (90% of variance); 19 standardised dimensions; Gaussian mixture, diagonal covariance.
- **Role names are drafts for review** (data/roles/role_names_draft.json).

## Choosing k (development units; 50 match-bootstrap resamples)

Rule: smallest k with BIC within 1% of best and mean ARI >= 0.75.

| k | bic | bic_gap_pct | bic_ok | ari_mean | ari_p05 | ari_p95 | stable | smallest_role |
|---|---|---|---|---|---|---|---|---|
| 6 | 24120.765 | 13.780 | False | 0.714 | 0.588 | 0.868 | False | 55 |
| 7 | 23277.676 | 9.803 | False | 0.649 | 0.577 | 0.772 | False | 55 |
| 8 | 22598.250 | 6.598 | False | 0.768 | 0.668 | 0.851 | True | 55 |
| 9 | 22136.372 | 4.420 | False | 0.674 | 0.596 | 0.790 | False | 46 |
| 10 | 21874.859 | 3.186 | False | 0.745 | 0.655 | 0.810 | False | 38 |
| 11 | 21627.259 | 2.018 | False | 0.671 | 0.573 | 0.776 | False | 31 |
| 12 | 21365.509 | 0.783 | True | 0.648 | 0.588 | 0.695 | False | 28 |
| 13 | 21277.174 | 0.367 | True | 0.594 | 0.537 | 0.666 | False | 30 |
| 14 | 21199.452 | 0.000 | True | 0.590 | 0.531 | 0.664 | False | 23 |

**No k met the rule.** BIC was still falling at k = 14 (the edge of the range) and stability falls as k grows; only k = 8 is stable (mean ARI >= 0.75), and only k = 12-14 are within 1% of the best BIC.

**Deviation (recorded):** k = 8, chosen by the project owner on 2026-11-24 after seeing this table. Reason: no k met both conditions; k = 8 is the only k with mean bootstrap ARI >= 0.75 (0.768); its BIC is 6.6% above the best, which sits at the edge of the range (k = 14).

## Roles

Top features = the largest membership-weighted mean z-scores across development units (raw value in brackets). Coordinates: attacking left to right; 'left' = the team's left touchline.

### Role 1: right-sided centre-back (draft)

- **Size:** 77 development player-seasons (12%), 12 projected 2026-27; mean membership 1.00
- **Top features:** on-ball share, x 0-18 m, right +1.9 SD (0.07); on-ball share, x 18-35 m, centre +1.7 SD (0.14); on-ball share, x 18-35 m, right +1.6 SD (0.15); share completed into final third -1.5 SD (0.09); on-ball share, x 0-18 m, centre +1.5 SD (0.03); defensive share, x 0-18 m, centre +1.4 SD (0.32)
- **On-ball actions by pitch sixth (own goal to opponent goal):** 11% / 34% / 33% / 17% / 3% / 2%; by side (right / centre / left): 47% / 41% / 12%
- **Examples (top 5 by membership):** Fabian Schär (Newcastle, 2024-25, 1.00), Ezri Konsa (Aston Villa, 2025-26, 1.00), Illia Zabarnyi (Bournemouth, 2024-25, 1.00), Radu Dragusin (Tottenham, 2024-25, 1.00), Maxence Lacroix (Crystal Palace, 2024-25, 1.00)

### Role 2: left-sided centre-back (draft)

- **Size:** 59 development player-seasons (9%), 7 projected 2026-27; mean membership 1.00
- **Top features:** on-ball share, x 0-18 m, left +2.4 SD (0.08); on-ball share, x 18-35 m, left +2.2 SD (0.20); on-ball share, x 35-52 m, left +1.7 SD (0.18); defensive share, x 0-18 m, centre +1.5 SD (0.33); forward progression per completed pass (m) +1.4 SD (7.19); on-ball share, x 0-18 m, centre +1.4 SD (0.02)
- **On-ball actions by pitch sixth (own goal to opponent goal):** 11% / 32% / 31% / 19% / 5% / 2%; by side (right / centre / left): 5% / 32% / 63%
- **Examples (top 5 by membership):** Toti Gomes (Wolves, 2025-26, 1.00), Marcos Senesi (Bournemouth, 2024-25, 1.00), Toti Gomes (Wolves, 2024-25, 1.00), Micky van de Ven (Tottenham, 2024-25, 1.00), Lewis Dunk (Brighton, 2025-26, 1.00)

### Role 3: right full-back (draft)

- **Size:** 55 development player-seasons (9%), 2 projected 2026-27; mean membership 1.00
- **Top features:** defensive share, x 0-18 m, right +2.4 SD (0.22); on-ball share, x 35-52 m, right +2.0 SD (0.20); on-ball share, x 52-70 m, right +1.9 SD (0.21); defensive share, x 18-35 m, right +1.9 SD (0.21); on-ball share, x 18-35 m, right +1.9 SD (0.17); defensive share, x 35-52 m, right +1.3 SD (0.13)
- **On-ball actions by pitch sixth (own goal to opponent goal):** 6% / 20% / 23% / 24% / 19% / 8%; by side (right / centre / left): 85% / 9% / 6%
- **Examples (top 5 by membership):** Ashley Young (Everton, 2024-25, 1.00), Ben Johnson (Ipswich, 2024-25, 1.00), Kyle Walker (Burnley, 2025-26, 1.00), Adam Smith (Bournemouth, 2025-26, 1.00), Kieran Trippier (Newcastle, 2025-26, 1.00)

### Role 4: central midfielder (draft)

- **Size:** 185 development player-seasons (29%), 12 projected 2026-27; mean membership 0.99
- **Top features:** on-ball share, x 52-70 m, centre +0.9 SD (0.10); defensive share, x 35-52 m, centre +0.7 SD (0.07); defensive share, x 52-70 m, centre +0.6 SD (0.05); on-ball share, x 35-52 m, centre +0.5 SD (0.11); defensive share, x 18-35 m, centre +0.5 SD (0.11); short passes / 90 +0.4 SD (37.87)
- **On-ball actions by pitch sixth (own goal to opponent goal):** 3% / 16% / 26% / 29% / 19% / 6%; by side (right / centre / left): 32% / 35% / 32%
- **Examples (top 5 by membership):** Tom Cairney (Fulham, 2025-26, 1.00), Casemiro (Man Utd, 2025-26, 1.00), Rodrigo Bentancur (Tottenham, 2025-26, 1.00), Rodri (Man City, 2025-26, 1.00), Vitaly Janelt (Brentford, 2025-26, 1.00)

### Role 5: left full-back (draft)

- **Size:** 55 development player-seasons (9%), 6 projected 2026-27; mean membership 1.00
- **Top features:** defensive share, x 0-18 m, left +2.5 SD (0.22); defensive share, x 18-35 m, left +2.1 SD (0.23); on-ball share, x 52-70 m, left +1.9 SD (0.21); on-ball share, x 35-52 m, left +1.8 SD (0.19); on-ball share, x 18-35 m, left +1.6 SD (0.17); defensive share, x 35-52 m, left +1.5 SD (0.14)
- **On-ball actions by pitch sixth (own goal to opponent goal):** 6% / 19% / 21% / 24% / 20% / 10%; by side (right / centre / left): 5% / 8% / 88%
- **Examples (top 5 by membership):** Lucas Digne (Aston Villa, 2024-25, 1.00), Victor Kristiansen (Leicester, 2024-25, 1.00), El Hadji Malick Diouf (West Ham, 2025-26, 1.00), Andy Robertson (Liverpool, 2025-26, 1.00), Emerson (West Ham, 2024-25, 1.00)

### Role 6: left winger / inside forward (draft)

- **Size:** 77 development player-seasons (12%), 3 projected 2026-27; mean membership 0.98
- **Top features:** on-ball share, x 70-88 m, left +1.8 SD (0.22); on-ball share, x 88-105 m, left +1.8 SD (0.12); defensive share, x 70-88 m, left +1.7 SD (0.09); defensive share, x 52-70 m, left +1.3 SD (0.11); defensive share, x 88-105 m, left +1.3 SD (0.03); take-ons / 90 +1.3 SD (3.61)
- **On-ball actions by pitch sixth (own goal to opponent goal):** 2% / 8% / 15% / 23% / 34% / 18%; by side (right / centre / left): 18% / 19% / 63%
- **Examples (top 5 by membership):** Son Heung-Min (Tottenham, 2024-25, 1.00), Anthony Gordon (Newcastle, 2025-26, 1.00), Luis Díaz (Liverpool, 2024-25, 1.00), Jérémy Doku (Man City, 2024-25, 1.00), Kamaldeen Sulemana (Southampton, 2024-25, 1.00)

### Role 7: right winger / inside forward (draft)

- **Size:** 75 development player-seasons (12%), 4 projected 2026-27; mean membership 0.99
- **Top features:** on-ball share, x 88-105 m, right +2.0 SD (0.13); on-ball share, x 70-88 m, right +2.0 SD (0.23); defensive share, x 70-88 m, right +1.9 SD (0.10); defensive share, x 52-70 m, right +1.5 SD (0.12); defensive share, x 88-105 m, right +1.4 SD (0.03); defensive share, x 35-52 m, right +1.3 SD (0.13)
- **On-ball actions by pitch sixth (own goal to opponent goal):** 2% / 7% / 15% / 23% / 34% / 19%; by side (right / centre / left): 66% / 19% / 15%
- **Examples (top 5 by membership):** Yankuba Minteh (Brighton, 2024-25, 1.00), Bryan Mbeumo (Brentford, 2024-25, 1.00), Rayan (Bournemouth, 2025-26, 1.00), Omari Hutchinson (Nottingham Forest, 2025-26, 1.00), Mohammed Kudus (Tottenham, 2025-26, 1.00)

### Role 8: target centre-forward (draft)

- **Size:** 62 development player-seasons (10%), 5 projected 2026-27; mean membership 1.00
- **Top features:** on-ball share, x 88-105 m, centre +2.5 SD (0.10); on-ball share, x 70-88 m, centre +1.8 SD (0.11); defensive actions / 1,000 opp. touches -1.8 SD (8.23); defensive share, x 70-88 m, centre +1.7 SD (0.06); aerial duels / 90 +1.6 SD (5.50); carries / 90 -1.6 SD (6.24)
- **On-ball actions by pitch sixth (own goal to opponent goal):** 1% / 5% / 19% / 26% / 29% / 20%; by side (right / centre / left): 28% / 41% / 32%
- **Examples (top 5 by membership):** Dominic Calvert-Lewin (Leeds, 2025-26, 1.00), Beto (Everton, 2024-25, 1.00), Niclas Füllkrug (West Ham, 2024-25, 1.00), Rodrigo Muniz (Fulham, 2025-26, 1.00), Tolu Arokodare (Wolves, 2025-26, 1.00)

## Roles vs listed position (development player-seasons; listed = most minutes in a starting position)

| role (draft name) | centre-back | full-back | wing-back / wide DM | defensive midfield | central midfield | wide midfield | attacking midfield | winger | forward |
|---|---|---|---|---|---|---|---|---|---|
| 1. right-sided centre-back | 77 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 2. left-sided centre-back | 58 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 3. right full-back | 4 | 47 | 4 | 0 | 0 | 0 | 0 | 0 | 0 |
| 4. central midfielder | 4 | 10 | 1 | 76 | 65 | 0 | 24 | 3 | 2 |
| 5. left full-back | 0 | 47 | 8 | 0 | 0 | 0 | 0 | 0 | 0 |
| 6. left winger / inside forward | 0 | 1 | 1 | 0 | 2 | 2 | 15 | 34 | 22 |
| 7. right winger / inside forward | 0 | 2 | 1 | 0 | 5 | 3 | 20 | 31 | 13 |
| 8. target centre-forward | 0 | 0 | 0 | 0 | 0 | 0 | 4 | 0 | 58 |

## Action mix and pass profile per role (membership-weighted means)

| role | short passes / 90 | long passes / 90 | crosses / 90 | through balls / 90 | carries / 90 | take-ons / 90 | shots / 90 | aerial duels / 90 | defensive actions / 1,000 opp. touches | share of passes forward | forward progression per completed pass (m) | share completed into final third | share completed into box |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 42.34 | 5.33 | 0.19 | 0.06 | 18.17 | 0.30 | 0.48 | 3.64 | 20.47 | 0.35 | 6.62 | 0.09 | 0.01 |
| 2 | 42.93 | 5.72 | 0.27 | 0.07 | 18.39 | 0.39 | 0.47 | 3.28 | 20.14 | 0.38 | 7.19 | 0.11 | 0.01 |
| 3 | 33.10 | 6.10 | 1.80 | 0.09 | 12.92 | 1.26 | 0.50 | 2.07 | 19.52 | 0.36 | 5.70 | 0.23 | 0.02 |
| 4 | 37.87 | 3.82 | 0.78 | 0.22 | 15.35 | 1.37 | 0.99 | 1.98 | 18.88 | 0.28 | 4.91 | 0.23 | 0.02 |
| 5 | 33.06 | 5.48 | 2.22 | 0.06 | 13.88 | 1.58 | 0.63 | 1.94 | 19.73 | 0.33 | 5.10 | 0.23 | 0.03 |
| 6 | 25.53 | 2.19 | 1.87 | 0.21 | 15.30 | 3.61 | 1.87 | 1.76 | 13.44 | 0.22 | 3.76 | 0.35 | 0.06 |
| 7 | 26.33 | 2.76 | 2.19 | 0.25 | 15.27 | 3.29 | 1.85 | 1.62 | 13.65 | 0.23 | 3.84 | 0.34 | 0.06 |
| 8 | 15.01 | 0.63 | 0.30 | 0.11 | 6.24 | 1.61 | 2.26 | 5.50 | 8.23 | 0.22 | 3.21 | 0.28 | 0.04 |

## Match-level roles

Every outfield player-match with >= 45 minutes (17,710) projected into the same space; 15,099 belong to a player-season unit with a season role.

- **Match role differs from season role:** 33.2% of player-matches (2024-25 33.0%, 2025-26 33.8%, 2026-27 27.8%).
- Single-match vectors are noisy (fewer actions), so part of this is measurement noise rather than a tactical change; the target centre-forward, with the fewest actions, switches most.

| season_role | player_matches | switch_rate | mean_membership |
|---|---|---|---|
| 1. right-sided centre-back | 1934 | 0.344 | 0.655 |
| 2. left-sided centre-back | 1381 | 0.235 | 0.764 |
| 3. right full-back | 1296 | 0.332 | 0.669 |
| 4. central midfielder | 4348 | 0.297 | 0.702 |
| 5. left full-back | 1426 | 0.319 | 0.680 |
| 6. left winger / inside forward | 1628 | 0.334 | 0.666 |
| 7. right winger / inside forward | 1678 | 0.288 | 0.711 |
| 8. target centre-forward | 1408 | 0.585 | 0.414 |

Where match roles go (row = season role, share of its player-matches):

| season role | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| 1. right-sided centre-back | 0.66 | 0.11 | 0.05 | 0.18 | 0.00 | 0.00 | 0.00 | 0.00 |
| 2. left-sided centre-back | 0.09 | 0.76 | 0.00 | 0.10 | 0.03 | 0.01 | 0.00 | 0.00 |
| 3. right full-back | 0.05 | 0.01 | 0.67 | 0.07 | 0.02 | 0.01 | 0.17 | 0.00 |
| 4. central midfielder | 0.03 | 0.02 | 0.03 | 0.70 | 0.01 | 0.09 | 0.09 | 0.01 |
| 5. left full-back | 0.00 | 0.09 | 0.02 | 0.05 | 0.68 | 0.15 | 0.01 | 0.00 |
| 6. left winger / inside forward | 0.00 | 0.01 | 0.00 | 0.12 | 0.04 | 0.67 | 0.14 | 0.02 |
| 7. right winger / inside forward | 0.00 | 0.00 | 0.05 | 0.10 | 0.00 | 0.10 | 0.71 | 0.03 |
| 8. target centre-forward | 0.00 | 0.00 | 0.00 | 0.23 | 0.00 | 0.18 | 0.17 | 0.41 |

## Do match-level shifts follow the opponent's pre-match style?

Correlation of each shift measure with the opponent's pre-match style rating (own-style a, 5 axes) across player-matches; 95% intervals from 200 bootstrap resamples of matches. x_shift_m = the player's mean on-ball x in the match minus their season mean (negative = deeper).

| outcome | axis_name | r | ci_lo | ci_hi | n | excludes_0 |
|---|---|---|---|---|---|---|
| switched | possession vs direct | -0.002 | -0.017 | 0.016 | 15099 | False |
| switched | defensive height | -0.004 | -0.017 | 0.011 | 15099 | False |
| switched | space conceded deep | -0.000 | -0.017 | 0.018 | 15099 | False |
| switched | flank bias (left vs right) | -0.022 | -0.035 | -0.003 | 15099 | True |
| switched | verticality | -0.008 | -0.024 | 0.007 | 15099 | False |
| away_from_season_role | possession vs direct | -0.002 | -0.019 | 0.014 | 15099 | False |
| away_from_season_role | defensive height | -0.004 | -0.017 | 0.011 | 15099 | False |
| away_from_season_role | space conceded deep | -0.000 | -0.018 | 0.018 | 15099 | False |
| away_from_season_role | flank bias (left vs right) | -0.022 | -0.035 | -0.004 | 15099 | True |
| away_from_season_role | verticality | -0.008 | -0.023 | 0.007 | 15099 | False |
| x_shift_m | possession vs direct | -0.199 | -0.228 | -0.168 | 15099 | True |
| x_shift_m | defensive height | -0.171 | -0.200 | -0.142 | 15099 | True |
| x_shift_m | space conceded deep | 0.131 | 0.097 | 0.157 | 15099 | True |
| x_shift_m | flank bias (left vs right) | -0.019 | -0.045 | 0.017 | 15099 | False |
| x_shift_m | verticality | 0.041 | 0.012 | 0.068 | 15099 | True |

- **Role switches are not explained by opponent style:** every |r| < 0.03.
- **Where players act does shift:** against possession-heavy opponents (axis 1) and high-defending opponents (axis 2) players' on-ball actions sit deeper; against opponents that concede space deep (axis 3), higher. These are descriptive correlations, not effects (the player's own team's style and game state are not held fixed).

## Outputs

- data/roles/season_memberships.parquet: soft memberships p_role_1..k, role, listed position, projected flag
- data/roles/match_memberships.parquet: per player-match memberships, season role, switched, shift measures, opponent pre-match axes
- data/roles/centroids_raw.parquet (raw means and z means per role), centroids_reduced.parquet, goalkeepers.parquet
- data/roles/k_table.csv, boot/ (one file per resample), select.json, settings.json + settings.sha256, model.pkl

## Limits

- Event data only: no off-ball positions, so 'where' is where a player's on-ball and defensive actions happen.
- Carries are inferred (pv-v1 rule). Roles reflect the team's system as well as the player.
- k = 8 separates mostly by line and side; central midfielders form one large role (DM / CM / AM). Finer splits (k >= 9) were not stable under resampling.
- A player-season-team needs 900 outfield minutes; 2026-27 units are projected from 10 rounds.
