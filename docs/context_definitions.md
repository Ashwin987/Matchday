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

# context-v1.1

**What changed:** managers, the phase fix, and block and line measures.

**The v1 files are not modified.** v1.1 writes new files that carry every v1 column unchanged; this is tested against both column values and file hashes:
- `team_match_style_v1_1.parquet`
- `possession_phases_v1_1.parquet`

**Code:**
- [src/context_v11.py](../src/context_v11.py)
- [src/context_managers.py](../src/context_managers.py)

## Managers

### The filled file

`data/context/managers_filled.csv` holds one row per manager spell, and a team-season may have several. It is read by `context_managers.load_managers` and is never modified.

**Dates:**
- A blank `start_date` means the team's first match of that season.
- A blank `end_date` means the team's last match of that season.

**Team names:** these are mapped to the data's names, either exactly or through `TEAM_ALIASES`. The full mapping is in `manager_team_mapping.csv`.

**Validation fails, listing every problem, unless:**
- every team name maps to a team in the data;
- every team-season in the data has at least one spell;
- every spell has a manager;
- dates fall inside 1 July – 30 June;
- each spell starts on or before it ends;
- no spells overlap;
- every league match is covered by exactly one spell.

**Same-day handovers:** if one spell ends and the next starts on the same date, and the team has no match that day, this is not an overlap. It is recorded in the `handover_day` column.

### Cross-check

The manager of both teams is read from every saved match page: `managerName` in the `matchCentreData` object. This is read-only and goes to `page_managers.parquet`.

**When names agree:** they are compared without accents or case. They agree when every word of the shorter name appears in the longer one; pages often give full names, e.g. "Marco Alexandre Saraiva da Silva" for "Marco Silva".

**Output:** `manager_by_match.parquet`, one row per team per league match, with these columns:
- `manager`: the value to use;
- `source`: "both agree", "page" or "table";
- `disagreement`;
- `table_ambiguous`;
- both raw values.

**Which value is used:**
- Where the page and table disagree, the page value is used and the row is flagged.
- A match that a table failing validation covers with two spells is marked `table_ambiguous`, and the page value is used.

**Disagreements** are listed in `manager_disagreements.csv`; the validation result is in `managers_validation.txt`.

## Phases v1.1

**Set piece** is now only a possession that starts from:
- a corner;
- a free kick in the attacking half (start x ≥ 52.5; direct free-kick shots included);
- a penalty.

**Other restarts:** possessions starting from a throw-in, a goal kick or an own-half free kick take the phase of what follows. The v1 rules (counter, high regain, settled attack, transition other) apply with the restart in place of the regain. For example:
- a goal kick followed by 30 m toward goal within 10 s is a counter;
- a throw-in taken at x ≥ 70 is a high regain.

**Kick-offs** keep their v1 label.

**Restart type:** `restart_type` records how each possession started, with one of these values: corner, free kick (attacking half), free kick (own half), penalty, throw-in, goal kick, kick-off, none.

## Block and line measures

**Frame:** every x is in the defending team's frame, measured in metres from its own goal line. Opponent events are rotated with x → 105 − x.

**Game state:** each measure is split by the defending team's game state (leading, level, trailing). The components are stored as well, so season values pool sums.

| Measure | Definition |
|---|---|
| `tackle_height_m`, `interception_height_m`, `clearance_height_m`, `block_action_height_m` | Mean x of each verified action type: tackles attempted, interceptions, clearances, blocks. |
| `block_height_mix_m` | Σ w_k × height_k, with fixed weights w_k equal to each type's league share among the four types over the development seasons (`mix_weights_v1_1.json`). A type with no action in that match or state is left out, and the remaining weights are rescaled. |
| `offsides_against` | Count of the opponent's `OffsideGiven` events: the player caught offside, which is the event the verified tables count as offsides. |
| `offside_line_m` | Mean of 105 − x over those events. |
| `recv_mean_x_m` | Mean x of the opponent's completed open-play passes, where they were received (105 − end x). |
| `recv_share_def_third` | Share of those passes received at x < 35. |
| `recv_share_behind_block` | Share received more than 5 m behind that match's `block_height_mix_m`. |

**Offside coordinate:** `OffsideGiven.x` (attacker frame) equals the end point of the linked `OffsidePass` in 99.9% of cases. It is where the offside pass was aimed, not where the attacker stood when the ball was played, so it is a noisy proxy for the line. Balls played to the byline give "lines" near the goal line, and 11 of 2,824 positions lie in the attacker's own half. See `offside_coordinate_check.csv`.

**Receptions** are the opponent's completed passes under the verified pass definition (not Cross, ThrowIn or KeeperThrow), minus restarts (corner, free kick, goal kick), plus completed open-play crosses.

**Verification** (`verification_v1_1.csv`) requires 0 mismatches against the verified tables on:
- the counts behind (a);
- offsides against equal to the opponent's offsides;
- the opponent's completed passes and crosses;
- receptions equal to completed passes − restarts + completed open-play crosses.

# context-v1.2

**What changed:** phases v1.2 and the offside measures.

**Earlier files are not modified.** v1.2 writes new files that carry every earlier column unchanged:
- `possession_phases_v1_2.parquet`
- `team_match_style_v1_2.parquet`

**Code:** [src/context_v12.py](../src/context_v12.py)

## Phases v1.2

**Turnover requirement:** counter and high regain need a real open-play turnover. A possession counts as one when both of these hold:
- it was won in open play (`won_by` is "high regain" or "other regain");
- the gaining team made a tackle (a Tackle event, i.e. a won tackle), an interception, a ball recovery or a won aerial duel, either as the possession's first event or among the three in-play events before it (same period).

**A restart never starts a turnover.** The phase is the first rule that matches:

| Phase | Rule |
|---|---|
| Set piece | Corner, free kick in the attacking half, or penalty (as in v1.1) |
| Counter | Turnover, then ≥ 30 m toward goal within 10 s |
| High regain | Turnover starting at x ≥ 70 |
| Settled attack | ≥ 20 s or ≥ 8 passes |
| Transition other | Everything else |

Possessions from throw-ins, goal kicks and own-half free kicks are therefore either settled attack or transition other. The `restart_type` and `turnover_event` columns are kept.

## Offside measures

**`offside_trap_usage`:** offsides against per match, meaning the opponent's `OffsideGiven` events. It equals the v1.1 column `offsides_against` and is split by game state.

**`provoked_line_height_m`:** the mean x of the defending team's `OffsideProvoked` events, i.e. the position of the defender who played the attacker offside, in that team's own frame.
- **Rule:** kept only if its split-half reliability is ≥ 0.6 in both development seasons.
- **Result: rejected.** Split-half was 0.40 in 2024-25 and 0.44 in 2025-26.
- Its values are kept for diagnosis only, in `provoked_line_rejected_v1_2.parquet`.

**`offside_line_m` (v1.1) is deprecated.** It is where offside passes were aimed, not where the line was, and its split-half is 0.31–0.41.
- The column stays in the tables.
- Nothing downstream uses it, and a test checks this.
- `measure_registry_v1_2.json` records the decision.

**Visuals:**
- The block visuals now show offside-trap usage against block height.
- The heatmaps pick teams by mix-adjusted block height.

# context-v1.3: phases

**Code:** [src/context_v13.py](../src/context_v13.py). It writes `possession_phases_v1_3.parquet`, which carries every v1.2 column unchanged.

**What can start a counter or high regain:** any open-play change of possession. That means the possession was won in open play (`won_by` is "high regain" or "other regain") and it did not start from a restart. It does not matter how the ball changed hands:
- the opponent's failed or intercepted pass;
- a dispossession;
- a lost duel or take-on;
- a loose ball collected;
- one of our defensive actions.

**Restarts never start one:** throw-ins, goal kicks, kick-offs, free kicks, corners and penalties.

**Rules kept from earlier versions:**
- Counter: at least 30 m toward goal within 10 s.
- High regain: starts at x ≥ 70.
- Set piece: as in v1.1.
- Restarts: as in v1.2, so a throw-in, goal kick or own-half free kick possession is either a settled attack or transition other.

**`began_how`** describes how each possession began, as a check; it does not affect the phase. It is worked out from the start event and the three in-play events before it, and the first matching category wins:
1. failed or intercepted pass;
2. dispossession;
3. lost duel or take-on;
4. our defensive action, including keeper sweeps, pickups, claims and punches;
5. loose ball collected.

`began_events` lists the events it was worked out from.

**Output files:**
- `phase_v1_3_examples.csv`: 5 example possessions per phase, development seasons.
- `phase_v1_3_by_began_how.csv`: phase counts by how the possession began.

# context-v1.4: phases (labels only)

**Code:** [src/context_v14.py](../src/context_v14.py). It writes `possession_phases_v1_4.parquet`, which carries every v1.3 column unchanged.

**The possession definition is unchanged:** `xg_features.possessions` is still the one used by xG and xPass. v1.4 changes labels only.

## Rule 1: brief loss

Our possession counts as a **continuation** of our previous possession when all of these hold:
- it began with an open-play change of possession;
- the opponent's possession just before it, in the same period, was brief: one event of the opponent's own, or under 2 s;
- that opponent possession contained no completed opponent pass;
- the possession before that one, also in the same period, was ours.

**What happens to a continuation:**
- It takes that earlier possession's v1.4 phase. Phases are resolved in order, so a chain of continuations carries the first phase through.
- It is flagged `recovered_after_brief_loss`, and `continues_poss_seq` records which possession it continues.
- It is never a new counter or high regain on its own.

## Rule 2: counter progression

**What counts toward the 30 m in 10 s:** only ground gained while we keep the ball. That is the furthest x reached by our events: the event's x, plus the end x of a completed pass. WhoScored has no carry events, so a carry shows up as our next event further upfield and is counted that way.

**Where the count stops:** at the first lost ball.
- Our failed pass or offside pass: its start counts, its end does not.
- Our failed take-on, dispossession or failed touch: it counts at its own x.
- An opponent's tackle: nothing after it counts.

**Outputs:**
- `kept_advance_10s_m` replaces `advance_10s_m` in the counter rule.
- `kept_stop` says what ended the count.

# context-v1.5: phases (labels only)

**Code:** [src/context_v15.py](../src/context_v15.py). It writes `possession_phases_v1_5.parquet`, which carries every v1.4 column unchanged. The possession definition is unchanged.

## Counter progression

`progress_10s_m` replaces v1.4 rule 2. It is the **net** metres gained toward goal by our kept-ball actions that start within the first 10 s of the possession, counted through the whole possession.

**How each action counts:**

| Action | Contribution |
|---|---|
| Completed pass | end x − start x (negative for a backward pass) |
| Carry | x of our next event − where our previous action left the ball (a completed pass's end x, otherwise the previous event's x) |
| Successful take-on | 0 itself; its gain comes through the carry that follows |
| Failed pass, failed take-on, other failed action | 0, and the count carries on |

**Two conditions on carries:**
- no opponent event may come between the two actions;
- the previous action must have kept the ball.

So the movement after a failed action, once the opponent has touched the ball, is never counted as a carry.

**Counter:** an open-play change of possession and `progress_10s_m` ≥ 30.

**Everything else is unchanged:**
- all other rules are as in v1.3;
- v1.4's brief-loss rule, including set-piece continuations, still applies on top;
- the continuation flags are identical to v1.4, which is tested.

## Diagnosis

`counter_goals_lost_in_v1_4.csv` lists the development-season goals that were counters in v1.3 but not in v1.4, with:
- the reason (rule 1 or rule 2);
- for rule 2, the event that stopped the count;
- the goal's v1.5 phase.
