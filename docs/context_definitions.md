# Team context layer v1: definitions

- **Context version:** context-v1
- **Data version:** pl-2024-27-v1 (every output row carries both)
- **Code:**
  - [src/context_layer.py](../src/context_layer.py) (descriptors, phases, adjustment)
  - [src/context_managers.py](../src/context_managers.py) (manager table)
  - [src/viz/build_context_visuals.py](../src/viz/build_context_visuals.py) (visuals)
- **Not a model:** nothing here predicts anything. These are descriptions of what teams did, built from events.

## Conventions

**Frame.** Every event is in its own team's attacking frame: metres on a 105 × 68 pitch, attacking toward x = 105, with y = 0 on the attacking team's right. When one team's descriptor uses an opponent event, that event is rotated to (105 − x, 68 − y).

**Thirds.** By the event's start x in the team's frame:
- own third: x < 35
- middle third: 35 ≤ x < 70
- final (attacking) third: x ≥ 70

**Flank lanes.** By y in the team's frame:
- right: y < 22.67
- centre: 22.67 ≤ y < 45.33
- left: y ≥ 45.33

**Counts.** Counts use the verified player-table definitions (`build_player_tables.event_masks`), so a team's count is the sum over its players:

| Count | Definition |
|---|---|
| passes | Pass events not tagged Cross, ThrowIn or KeeperThrow (the page's passesTotal) |
| completed passes | those passes with outcome Successful |
| tackles attempted | Tackle and Challenge events |
| interceptions | Interception events |
| clearances | Clearance events not tagged BlockedCross, plus Punch events |
| blocks | BlockedPass events, plus Save events by an outfield player |
| fouls committed | Foul events with outcome Unsuccessful |
| ball recoveries | BallRecovery events |
| crosses | Pass events tagged Cross |
| long balls | Pass events tagged Longball |
| touches | events flagged as a touch that have a player; the source has a few player-less Foul events marked as touches, and these are excluded as they are in the player tables |

**Defensive actions.** The player tables define these as tackles attempted + interceptions + clearances + blocks. They are used for the block descriptors.

**Pressing actions.** Tackles attempted + interceptions + fouls committed. This is the usual PPDA set, and it is used for the pressing descriptors.

**Possession.** The xG / xPass definition (`xg_features.possessions`):
- Meta events are skipped.
- A new possession starts at:
  - a period start;
  - a restart: a corner, free kick, throw-in or goal kick pass, or a direct free kick or penalty shot;
  - the first event after a goal;
  - a controlling action (pass, recovery, interception, keeper pickup, claim, take-on, shot) by the other team.
- `won_by` takes one of four values:
  - "set piece": a period start, a goal or a restart other than a throw-in
  - "throw-in"
  - "high regain": a regain in the opponent's half
  - "other regain"
- A **regain** is a possession whose `won_by` is "high regain" or "other regain". That means the ball was won in open play, not from a restart.

**Time.** Elapsed playing time, the same as the player tables:
- First half: the clock time, so first-half added time counts.
- Second half: first-half length + (clock − 45).

**Game state.** The team's score difference before the event: leading, level or trailing. A goal belongs to the state before it, and an own goal counts for the other team.
- **Events** take the state at the moment they happen.
- **Possessions** take the state at their first event.
- **Minutes in each state** come from cutting the elapsed timeline [0, match length] at each goal.

## Step 1: style descriptors

**File:** `data/context/team_match_style.parquet`, one row per team per match: 1,720 rows.

**Columns:**
- Every descriptor `d` appears as `d` (whole match), plus `d_leading`, `d_level` and `d_trailing`.
- Minutes in each state: `minutes`, `minutes_leading` and so on.
- The underlying components, the sums every descriptor is built from: `passes`, `passes_leading`, and so on.

**How descriptors are computed:**
- Each descriptor is a ratio of component sums, numerator over denominator. It is computed separately for the whole match and for each state.
- A descriptor is empty (NaN) when its denominator is 0.
- Every component's three state values sum to its match total. This is tested.

### Pressing

| Descriptor | Definition |
|---|---|
| `ppda` | Opponent passes in their own 60% of the pitch (x < 63 in their frame) / our pressing actions in that zone (x ≥ 42 in our frame). Lower = more intense press. |
| `press_height_m` | Mean x of our pressing actions (our frame). |
| `press_share_att_third` | Share of our pressing actions at x ≥ 70. |
| `high_turnovers` | Count of our regains that start within 40 m of the opponent's goal centre (105, 34). The location is the first event of the regained possession. |
| `counterpress_regains` | Count of our regains that come within 5 s of losing the ball: the previous possession was the opponent's, they had won it from us by a regain, and our regain starts ≤ 5 s after theirs began. |
| `counterpress_rate` | `counterpress_regains` / our possessions lost in open play (lost = the next possession is the opponent's and won by a regain). |

### Block

| Descriptor | Definition |
|---|---|
| `block_height_m` | Mean x of our defensive actions (tackles attempted, interceptions, clearances, blocks). |
| `block_share_own_third` | Share of those actions at x < 35. |

### Possession and tempo

| Descriptor | Definition |
|---|---|
| `possession_share` | Our passes / (our passes + opponent passes). |
| `passes_per_possession` | Our passes / our possessions. Passes are counted inside possessions, by the state at possession start. |
| `seconds_per_possession` | Total duration of our possessions / number of them. Duration runs from the first to the last event of the possession, including opponent touches without control. |
| `directness` | Over our completed passes (any pass type): Σ(end x − start x) / Σ pass length. This is net forward distance per metre passed, from −1 to 1. Failed passes are excluded because their end point is where the ball was stopped (see the xPass leakage test). |
| `progression_speed_ms` | Over our possessions with at least two own events and positive duration: Σ(x of our last event − x of our first event) / Σ time between them, in metres per second toward goal. |
| `long_ball_share` | Long balls / passes. |

### Territory and width

| Descriptor | Definition |
|---|---|
| `field_tilt` | Our touches at x ≥ 70 / (ours + the opponent's touches at x ≥ 70, each in its own frame). |
| `attacks_left_share`, `attacks_centre_share`, `attacks_right_share` | Share of our final-third entries in each lane. An entry is a completed pass (any type) from x < 70 to end x ≥ 70; its lane is set by the end y. |
| `crosses_per_entry` | Open-play crosses (crosses not taken as a corner or free kick) / final-third entries. |

### Shape

**Source:** the formations table, one row per formation snapshot.
- Clock minutes are mapped to elapsed time: clock m > 45 maps to first-half length + (m − 45). A change made in first-half added time is therefore placed at the start of the second half.
- The last segment runs to the final whistle.

| Column | Definition |
|---|---|
| `formations` | The formations used, in order, for example "4231 > 3421". |
| `formation_minutes` | JSON of minutes in each formation. |
| `formation_main` | The formation with the most minutes. |
| `n_formation_changes` | Number of times the formation string changes. |
| `back_line_main` | "back three" or "back four" for the main formation. Formations starting with 3 or 5 count as a back three: the source's 5-at-the-back shapes (541, 532) are three centre-backs plus wing-backs. Every other formation starts with 4. |
| `back_three_share` | Minutes in a back three / minutes, with splits by state. |
| `formation_main_<state>` | The formation with the most minutes in that state. |

### Verification

Team totals rebuilt from events are compared with the sums of the verified player tables, for every team-match:
- passes, completed passes, tackles attempted, interceptions, clearances, blocks, fouls committed, ball recoveries, crosses, long balls and touches;
- passes by third and defensive actions by third.

The required result is 0 mismatches; the results are in `data/context/verification.csv`.

Two further checks:
- Goals in possessions plus own goals reproduce every final score.
- State splits sum to the match totals.

### Reliability

For each season and descriptor:
1. Order each team's matches by date.
2. Average the descriptor over its odd-numbered matches and over its even-numbered matches.
3. Correlate the two averages across the 20 teams. This is the split-half r.
4. Apply Spearman–Brown, 2r / (1 + r), to estimate the reliability of a full-season mean.

The results are in `data/context/reliability_split_half.csv`. 2026-27 has only 10 matches per team.

## Step 2: phase labels

**File:** `data/context/possession_phases.parquet`, one row per possession, using the possession definition above.

Rules are checked in this order, and the first one that matches wins:

1. **set piece:** the possession starts with a corner, free kick, throw-in or goal kick pass, or a direct free kick or penalty shot (penalties are listed as a free-kick type of restart). A long move that starts from a throw-in is therefore still a set-piece possession.
2. **counter:** a regain, and within 10 s of the possession start one of our events reaches at least 30 m further toward goal than the start. "Reaches" is the event's x or, for a completed pass, its end x.
3. **high regain:** a regain that starts in the attacking third (start x ≥ 70).
4. **settled attack:** lasts at least 20 s or has at least 8 passes (all of our Pass events).
5. **transition other:** everything else. This covers kick-offs, short possessions after a regain, and loose balls won in midfield and lost again.

**Other columns:** start type, game state, shots and goals.
- Goals are non-own goals scored in the possession; own goals are listed separately under the conceding team's possession.
- `xg` comes from the current xG model (xg-v1.2): out-of-fold for 2024-25 and 2025-26, and empty for 2026-27.

**Summary files:**
- `phase_counts_team_season.csv`
- `phase_shares.csv`

## Step 3: possession-adjusted defensive stats

**Stats:** tackles (attempted), interceptions, clearances, blocks and ball recoveries, per player-match from the player tables. The raw counts are never changed.

**Inputs:**
- **Opponent possession share** = 1 − `possession_share` of the player's team in that match.
- **Position group:** from the lineup position, mapped as in xPass. The position of a substitute is the position of the player replaced.

**Correlations:**
- Per position group, per-90 counts are correlated with opponent possession share (Pearson and Spearman).
- Only player-matches with at least 45 minutes are used.

**Adjustment:** for each position group and stat, a Poisson model of the rate per minute, exp(a + b × opponent possession share), is fitted by maximum likelihood.
- Minutes are the exposure.
- The fit uses **development seasons only** (2024-25 and 2025-26).
- adjusted count = raw × exp(−b × (opponent possession share − 0.5)). This is the count expected had the opponent had half the ball.
- The adjusted columns (`<stat>_adj`) and factors (`<stat>_factor`) sit next to the raw ones.

**Files:**
- `player_match_def_adjusted.parquet`
- `player_season_def_adjusted.parquet`
- `def_adjustment_factors.csv`
- `def_possession_correlations.csv`
- `def_ranking_changes.csv`

**Ranking changes:** within each development season and position group, for player-seasons with 900+ minutes, raw per-90 ranks are compared with adjusted per-90 ranks, reporting:
- mean and maximum absolute rank change;
- the share of players moving 5 or more places;
- top-10 overlap;
- the Spearman correlation between raw and adjusted ranks.

## Step 4: manager table

`data/context/managers_template.csv` has one row per team and season, holding:
- the team's first and last match dates in the data;
- empty `manager`, `start_date`, `end_date` and `notes` columns.

**Rules:**
- Names are never filled in by code.
- `context_managers.load_managers(path)` validates a filled copy and raises `ManagerTableError` listing every problem. The rules are in the module docstring:
  - all fields are filled;
  - dates fall inside 1 July – 30 June;
  - no overlapping spells;
  - every match is covered by exactly one spell.
