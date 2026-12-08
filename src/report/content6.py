"""Technical report, v4: game state and team style (Chapter 10). Every number via Prov from data/game_state/ and data/teams_v4/."""
import json

import pandas as pd

from content1 import J
from core import ROOT

GS = "data/game_state"
TV = "data/teams_v4"
NUM = f"{TV}/v4_numbers.json"
RK = f"{TV}/v4_rankings.json"
REG = f"{TV}/regression_league.csv"
STRAT = f"{TV}/robustness_stratified.csv"
CFG = "config/game_state_v1.json"
PRE = "config/game_state_prereg_v1.json"
MGR = f"{TV}/manager_changes.json"
STY = f"{TV}/styles.json"
TS = f"{TV}/score_adjust_team_season.parquet"
PL = f"{TV}/player_game_state.parquet"
V41 = "data/teams_v4_1/v41.json"                       # v4.1 (post-hoc): robust-only rule, player FDR, manager ranges
R41 = "data/teams_v4_1/robust_labels.csv"
CFG41 = "config/game_state_v41_posthoc.json"
BRUNO = 123761
STATES = [("leading", "Leading"), ("drawing", "Drawing"), ("trailing", "Trailing")]
MGR_SHOWN = [("Southampton", "Ivan Jurić"), ("West Ham", "Nuno Espírito Santo"), ("Man Utd", "Michael Carrick")]


def _j(rel):
    return json.loads((ROOT / rel).read_text(encoding="utf-8"))


def ch_gamestate(doc, P):
    n = J(P, NUM)
    b = J(P, f"{GS}/build_summary.json")
    c = J(P, f"{GS}/cells_summary.json")
    pb = J(P, f"{TV}/partB_summary.json")
    rk = J(P, RK)
    cfg = J(P, CFG)
    doc.ch("Game state and team style", "ch-gamestate")
    doc.p("Teams do not play the same way at every score. A side that is losing pushes up and shoots more; a side that is winning drops off and "
          "lets the opponent have the ball. Season averages mix these phases in different proportions for different teams, so part of what looks like "
          "style, or strength, is simply where the scoreline put a team. This chapter reconstructs the score for every event, measures how teams change "
          "by game state, groups teams into style clusters, describes the manager changes, and tests (once, as registered) whether score-adjusted team "
          "ratings predict better than raw ones. Nothing here changes PAR, OVR, club value, bargains, cards, summaries or any frozen output; all "
          f"outputs are new files under data/game_state/ and data/teams_v4/. The rules ({P.sha(CFG)}…) and the test ({P.sha(PRE)}…) were committed "
          "before any result was computed. v4.1 adds three robustness rules written after the v4 results and labelled post-hoc "
          f"({P.sha(CFG41)}…): a finding is stated only if a second, simpler method agrees; the player list is corrected for the number of players "
          "tested; and manager-change ranges are recomputed with a block bootstrap that includes the ratings' own uncertainty.")

    doc.sec("Method", "gs-method")
    doc.p(f"For every event the score before it, each side's players on the pitch and the minute bucket are recorded from both teams' points of view. "
          f"Goals change the score at the event that scores them; own goals are credited to the other side ({b('own_goals', 'int')} own goals). "
          f"Straight reds and second yellows reduce a side by one player, counted once per player ({b('dismissals_counted', 'int')} counted; "
          f"{b('dismissals_not_counted', 'int')} cards with no player recorded, where the team's players all keep appearing, are treated as staff or bench "
          f"dismissals and not counted). Each match's elapsed time is cut into segments at goals, counted dismissals and the minute-bucket edges "
          f"(three per half, the last of each including stoppage time). Five states are kept: leading by two or more, leading by one, "
          f"drawing, trailing by one and trailing by two or more; displays use three (leading, drawing, trailing). Team behaviour is then summed per team, "
          f"match and cell (state × minute bucket × man advantage) from the existing event components: shots and non-penalty xG (xg-v1.2), "
          f"possession and passing shares, pressing (PPDA, press height), block height, directness, pass length, crosses and possession value (pv-v1.2). "
          f"Penalties carry a fixed xG of {P.rx(f'{TV}/partB_summary.json', 'labels/xg_incl_pen_for_p90', r'([0-9.]+) each', fmt='.3f')} and are shown only "
          f"in the xG-including-penalties rows. {c('rows_zero_time_dropped', 'int')} cells with zero elapsed time were dropped after checking that "
          "they hold no activity.")

    doc.sec("Validation", "gs-validation")
    doc.p(f"The reconstructed final score matches the recorded result in {b('score_matches', 'int')} of {b('matches', 'int')} matches. Five matches were "
          f"checked by hand minute by minute against their goal and card events (an own goal, a straight red, a second yellow, two stoppage-time goals, "
          f"and a 2026-27 match from rounds one to ten); `tests/test_v4.py` repeats the check at the midpoint of every elapsed minute. Minutes are "
          f"symmetric by construction: the league spends {n('share/leading_1', 'pct1')} of team-minutes leading by one and the same share trailing by one, "
          f"{n('share/leading_2plus', 'pct1')} two or more ahead (and behind) and {n('share/drawing', 'pct1')} level ({b('team_minutes', 'int')} team-minutes "
          f"in all). No 2026-27 match after round ten is used.")

    doc.sec("How the league plays by state", "gs-league")
    rows = []
    for k, lab in STATES:
        rows.append([lab, n(f"league/{k}/share_of_minutes", "pct1"), n(f"league/{k}/shots_p90", ".2f"), n(f"league/{k}/npxg_for_p90", ".3f"),
                     n(f"league/{k}/npxg_per_shot", ".3f"), n(f"league/{k}/npxg_against_p90", ".3f"), n(f"league/{k}/possession_share", "pct1"),
                     n(f"league/{k}/block_height_m", ".1f"), n(f"league/{k}/directness", ".3f"), n(f"league/{k}/ppda", ".1f")])
    doc.table("gsleague", "League behaviour by display state, all seasons (per 90 minutes of team time in the state). npxG excludes penalties; "
              "block height is metres from the team's own goal.", ["State", "Share of minutes", "Shots", "npxG", "npxG per shot", "npxG conceded",
                                                                  "Possession", "Block height (m)", "Directness", "PPDA"], rows)
    doc.p(f"[[tab:gsleague]] shows the raw picture. A trailing side shoots more ({n('league/trailing/shots_p90', '.2f')} against "
          f"{n('league/drawing/shots_p90', '.2f')} per 90 when level) but from worse positions ({n('league/trailing/npxg_per_shot', '.3f')} npxG per shot "
          f"against {n('league/drawing/npxg_per_shot', '.3f')}), so its npxG barely moves. Raw state averages are confounded, though: the teams that "
          f"spend most time trailing are the weaker ones.")

    doc.sec("Within-team change by state", "gs-within")
    rg = lambda m, s, f="sign1": P.v(REG, f"pct_of_drawing@metric={m}&term=state:{s}", f)  # noqa: E731
    lo = lambda m, s: P.v(REG, f"pct_lo90@metric={m}&term=state:{s}", "sign1")  # noqa: E731
    hi = lambda m, s: P.v(REG, f"pct_hi90@metric={m}&term=state:{s}", "sign1")  # noqa: E731
    doc.p(f"To compare each team with itself, every metric is regressed on state with team-season fixed effects, minute bucket, home, man advantage "
          f"and opponent strength, weighted by minutes (per-shot metrics by shots), on {pb('regression_rows', 'int')} team × match × cell rows from "
          f"{pb('team_seasons', 'int')} team-seasons. Intervals come from {pb('bootstrap', 'int')} resamples of whole matches. [[tab:gswithin]] puts "
          f"shots and npxG side by side, as percentages of the team's own drawing level.")
    rows = []
    for m, lab in (("shots_p90", "Shots per 90"), ("npxg_for_p90", "npxG per 90"), ("npxg_per_shot", "npxG per shot"), ("npxg_against_p90", "npxG conceded per 90"),
                   ("possession_share", "Possession share"), ("block_height_m", "Block height"), ("ppda", "PPDA"), ("directness", "Directness"),
                   ("crosses_p90", "Crosses per 90")):
        lab41 = lambda m_, s_: P.v(R41, f"label@metric={m_}&state={s_}", "s")  # noqa: E731
        rows.append([lab] + [x for s in ("trailing", "leading") for x in (f"{rg(m, s)}% ({lo(m, s)} to {hi(m, s)})", lab41(m, s))])
    doc.table("gswithin", "Within-team change relative to drawing (% of the team's drawing level, 90% range from a match bootstrap), with the v4.1 "
              "label from the robust-only rule ([[tab:gsrobust]]). Controls: minute bucket, home, man advantage, opponent strength; team-season fixed effects.",
              ["Metric", "Trailing", "Label", "Leading", "Label"], rows)
    c41 = lambda k: P.v(V41, f"robust/counts/{k}", "int")  # noqa: E731
    n38 = P.agg(V41, None, "len", path="robust/rows", fmt="int")
    doc.p(f"Only effects that two methods agree on are stated as findings (the robust-only rule below). When leading, a team's shots fall by "
          f"{P.v(REG, 'pct_of_drawing@metric=shots_p90&term=state:leading', '.1f', scale=-1.0)}% and its npxG by "
          f"{P.v(REG, 'pct_of_drawing@metric=npxg_for_p90&term=state:leading', '.1f', scale=-1.0)}%, but each shot is better "
          f"({rg('npxg_per_shot', 'leading')}%): leading teams shoot less, from better positions. They have less of the ball "
          f"({rg('possession_share', 'leading')}%), their block drops ({n('regression/block_height_m|leading/coef', '.1f')} m) and they cross far less "
          f"({rg('crosses_p90', 'leading')}%). When trailing, a team has more of the ball ({rg('possession_share', 'trailing')}%), holds a higher block "
          f"({rg('block_height_m', 'trailing')}%) and concedes fewer shots ({rg('shots_against_p90', 'trailing')}%) and less npxG "
          f"({rg('npxg_against_p90', 'trailing')}%). The rise in a trailing team's shots ({rg('shots_p90', 'trailing')}%) and npxG "
          f"({rg('npxg_for_p90', 'trailing')}%) appears in the regression but not in the simple check, so it depends on method and is not stated as a "
          f"finding; the same holds for the rise in npxG conceded when leading.")
    doc.p(f"**Robust-only rule (post-hoc, v4.1).** Every effect is also estimated by a simpler method: each team is compared with itself within the "
          f"same minute bucket, with no other controls (state minus drawing, ratio of pooled sums, weighted by the smaller of the two minute totals), "
          f"with its own 90% range from {P.v(V41, 'robust/bootstrap', 'int')} resamples of whole matches. An effect is **robust** if both 90% intervals exclude zero "
          f"with the same sign, **depends on method** if only one does or they disagree in sign, and **no clear effect** if neither does. Of {n38} effects "
          f"({P.d('n / 2', {'n': n38}, fmt='int')} measures, leading and trailing), {c41('robust')} are robust, {c41('depends on method')} depend on method and {c41('no clear effect')} show no "
          f"clear effect ([[tab:gsrobust]]). The leading effects on shots, npxG, chance quality, possession and block height are robust; the trailing "
          f"effects on shots and npxG depend on method. Removing the opponent-strength, home and man-advantage terms from the regression brings the "
          f"trailing shot effect close to the simple check: teams tend to trail against stronger opponents, who allow fewer shots, so the rise exists "
          f"only after adjusting for who the opponent is.")
    rows41 = _j(V41)["robust"]["rows"]
    rows = []
    for i, r_ in enumerate(rows41):
        g_ = lambda f_, fm="sign3": P.v(V41, f"robust/rows/{i}/{f_}", fm)  # noqa: E731
        rows.append([P.v(V41, f"robust/rows/{i}/label_metric", "s"), {"leading": "Leading", "trailing": "Trailing"}[r_["state"]],
                     f"{g_('regression')} ({g_('regression_lo90')} to {g_('regression_hi90')})", f"{g_('check')} ({g_('check_lo90')} to {g_('check_hi90')})",
                     P.v(V41, f"robust/rows/{i}/label", "s")])
    doc.table("gsrobust", "Robust-only rule (v4.1, post-hoc): each effect (change vs drawing, in the measure's own unit per 90 or as a share) by the "
              "within-team regression and by the simple same-team, same-minute check, each with a 90% bootstrap range, and the resulting label.",
              ["Measure", "State", "Regression (90% range)", "Simple check (90% range)", "Label"], rows)

    doc.sec("Which teams change most", "gs-teams")
    rows = [[P.v(RK, f"npxg_up_when_trailing_full_seasons/{i}/team", "s"), P.v(RK, f"npxg_up_when_trailing_full_seasons/{i}/season", "s"),
             P.v(RK, f"npxg_up_when_trailing_full_seasons/{i}/diff", "sign3"),
             f"{P.v(RK, f'npxg_up_when_trailing_full_seasons/{i}/lo90', 'sign3')} to {P.v(RK, f'npxg_up_when_trailing_full_seasons/{i}/hi90', 'sign3')}",
             P.v(RK, f"npxg_up_when_trailing_full_seasons/{i}/minutes_state", "int")] for i in range(5)]
    doc.table("gsup", "The five team-seasons (full seasons) whose npxG per 90 rises most when trailing, relative to their own drawing level "
              "(team-specific contrast from the same regression; at least the minimum minutes trailing and drawing set in `v4_rankings.json`).",
              ["Team", "Season", "Change in npxG per 90", "90% range", "Minutes trailing"], rows)
    doc.p(f"Team-level contrasts are noisy ([[tab:gsup]]). Including the partial 2026-27 season, the top of the list is "
          f"{rk('npxg_up_when_trailing/0/team', 's')} {rk('npxg_up_when_trailing/0/season', 's')} "
          f"({rk('npxg_up_when_trailing/0/diff', 'sign3')}), from only {rk('npxg_up_when_trailing/0/minutes_state', 'int')} minutes trailing and with a "
          f"range that includes zero ({rk('npxg_up_when_trailing/0/lo90', 'sign3')} to {rk('npxg_up_when_trailing/0/hi90', 'sign3')}). The minimum-minutes "
          f"rules for these rankings were chosen after seeing the data and are display choices, not tests. At league level the trailing npxG "
          f"effect depends on method ([[tab:gsrobust]]), so these team contrasts describe the regression only.")

    doc.sec("Game management", "gs-management")
    doc.p("Game management is measured as npxG conceded per 90 while leading by exactly one, against the expectation for the same opponents and minute "
          "buckets (league rate for teams leading by one in that bucket, times the opponent's attacking factor). Negative is better. [[tab:gsgm]] lists "
          "the five best and five worst team-seasons with enough minutes a goal up.")
    rows = []
    for key, lab in (("game_management_best", "Best"), ("game_management_worst", "Worst")):
        for i in range(5):
            f = lambda x, fmt: P.v(RK, f"{key}/{i}/{x}", fmt)  # noqa: E731
            rows.append([lab, f"{f('team', 's')} {f('season', 's')}", f("minutes_leading_by_1", "int"), f("npxg_conceded_p90_leading_by_1", ".2f"),
                         f("expected_p90", ".2f"), f("vs_expected_p90", "sign2")])
    doc.table("gsgm", f"Game management: npxG conceded per 90 while leading by one vs expected (team-seasons with at least "
              f"{rk('rules/gm_min_minutes_leading_by_1', 'int')} minutes leading by one; {rk('n_gm_eligible', 'int')} eligible).",
              ["", "Team-season", "Minutes leading by one", "Conceded per 90", "Expected per 90", "vs expected"], rows)

    doc.sec("Style clusters and axes", "gs-clusters")
    S = _j(STY)
    doc.p(f"The style map uses the frozen style-ratings-v1 factors and archetypes. Axis names come from the loadings through a theme dictionary written "
          f"before results: {', '.join(P.v(STY, f'axis_names/{a}/name', 's').text for a in ('axis1', 'axis2', 'axis4'))}. Where both poles share a theme or one "
          f"pole has no strong descriptor, the name falls back to “more ↔ less <theme>” ({P.v(STY, 'axis_names/axis3/name', 's')}; "
          f"{P.v(STY, 'axis_names/axis5/name', 's')}); this fallback was added after the registered rule produced duplicate names and is post-hoc. "
          f"Cluster names follow the cluster centres by fixed thresholds of {P.rx(CFG, 'rules/style_display/clusters/naming_rule', r'axis1 >= \+([0-9.]+)', fmt='.2f')} standard deviations "
          f"on the possession, block and directness axes ([[tab:gsclusters]]).")
    rows = []
    for i, cl in enumerate(S["clusters"]):
        mem = "; ".join(f"{s}: {', '.join(v)}" for s, v in cl["members"].items())
        rows.append([P.v(STY, f"clusters/{i}/name", "s"), P.v(STY, f"clusters/{i}/ppg", ".2f"), P.v(STY, f"clusters/{i}/npxg_diff_p90", "sign2"), mem])
    doc.table("gsclusters", "Style clusters (style-ratings-v1 archetypes), with points per game and npxG difference per 90 of their members, and members by season.",
              ["Cluster", "Points per game", "npxG diff per 90", "Members"], rows)

    doc.sec("Manager changes", "gs-managers")
    M = _j(MGR)
    doc.p(f"All {P.agg(MGR, None, 'len', path='changes', fmt='int')} in-season manager changes are shown with style ratings averaged over up to "
          f"{P.v(MGR, 'window', 'int')} matches either side and plain-language shifts where a metric moves by at least a quarter of its development "
          f"standard deviation. Style jumps more around a change than around random dates: the mean change in axis 1 after a manager change is "
          f"{P.v(MGR, 'style_jumps/0/ratio', '.2f')} times the mean over {P.v(MGR, 'style_jumps/0/random_windows', 'int')} random windows. The registered "
          f"event study of these changes tested players' output, not team points: {P.v(MGR, 'event_study/n_outside_placebo', 'int')} of "
          f"{P.v(MGR, 'event_study/n_estimates', 'int')} estimates fell outside the placebo range, about what chance gives. Points and team npxG around a "
          f"change are descriptive only.")
    MR = _j(V41)["managers"]
    mv = lambda path, fm="sign2": P.v(V41, f"managers/{path}", fm)  # noqa: E731
    doc.p(f"**Ranges (post-hoc, v4.1).** Each window mean of the pre-match Kalman ratings gets a 90% range from a block bootstrap by match "
          f"({mv('block_length', 'int')} consecutive matches per block, {mv('bootstrap', 'int')} resamples), plus one draw of the ratings' own uncertainty "
          f"(the window's mean posterior standard deviation, treated as shared by all its matches). Before and after are resampled separately. A side "
          f"with fewer than {P.v(CFG41, 'rules/manager_ranges/min_matches', 'int')} matches gets no range: too few matches to judge "
          f"({mv('n_too_few', 'int')} of the {P.agg(MGR, None, 'len', path='changes', fmt='int')} changes). Of the {mv('n_style_ranges', 'int')} style "
          f"changes that can be judged, {mv('n_clear', 'int')} have a range that excludes zero. With match blocks alone, ignoring the ratings' "
          f"uncertainty, {mv('n_clear_blocks_only', 'int')} would: whether a single change looks clear depends on that uncertainty, which the v4 "
          f"ranges left out. Small samples: points per game swings a lot over a few matches. Three examples (axis 1, possession ↔ direct, and "
          f"points per game):")
    items = []
    for team, after in MGR_SHOWN:
        i = next(k for k, c_ in enumerate(MR["changes"]) if c_["team"] == team and c_["after_manager"] == after)
        c_ = MR["changes"][i]
        head = (f"{mv(f'changes/{i}/season', 's')} {mv(f'changes/{i}/team', 's')}, {mv(f'changes/{i}/before_manager', 's')} → "
                f"{mv(f'changes/{i}/after_manager', 's')} ({mv(f'changes/{i}/n_before', 'int')} matches before, {mv(f'changes/{i}/n_after', 'int')} after): ")
        ppg = (f"points per game {mv(f'changes/{i}/ppg_before', '.2f')} ({mv(f'changes/{i}/n_before', 'int')} matches) → "
               f"{mv(f'changes/{i}/ppg_after', '.2f')} ({mv(f'changes/{i}/n_after', 'int')} matches)")
        if c_["enough"]:
            ax = lambda f_: mv(f"changes/{i}/style/axis1/{f_}")  # noqa: E731
            items.append(f"{head}axis 1 {ax('before')} ({ax('before_lo90')} to {ax('before_hi90')}) before, {ax('after')} ({ax('after_lo90')} to "
                         f"{ax('after_hi90')}) after; change {ax('change')} ({ax('change_lo90')} to {ax('change_hi90')}; match blocks only "
                         f"{ax('change_lo90_blocks_only')} to {ax('change_hi90_blocks_only')}); {ppg}.")
        else:
            items.append(f"{head}{mv(f'changes/{i}/too_few_text', 's')} (v4 showed axis 1 {P.v(MGR, f'changes/{i}/style/axis1/before', 'sign2')} → "
                         f"{P.v(MGR, f'changes/{i}/style/axis1/after', 'sign2')} with a range that ignored the small sample); {ppg}.")
    doc.ul(items)

    doc.sec("Score-adjusted ratings: the registered test", "gs-adjusted")
    cv = f"{TV}/score_adjust_cv_scored.json"
    doc.p(f"A score-adjusted rating reweights each team's per-cell behaviour (three display states × six minute buckets) to the league-average share "
          f"of minutes in each cell, with a registered fallback for thin cells (team cell value with at least "
          f"{P.rx(PRE, 'registration/adjustment_method/fallback', r'>= ([\d.]+) minutes', fmt='int')} minutes, else its state value plus the league "
          f"offset, else its overall value plus the league offset). The registered test asked whether adjusted ratings from a team's earlier matches "
          f"predict its next-match npxG share better than raw ratings, in all five match-grouped cross-validation folds of the development seasons "
          f"(seed {P.v(PRE, 'registration/cv_design/seed', 's')}). It was scored once.")
    rows = [[P.v(cv, f"primary/{k}/fold", "int"), P.v(cv, f"primary/{k}/rmse_raw", ".5f"), P.v(cv, f"primary/{k}/rmse_adjusted", ".5f"),
             P.v(cv, f"primary/{k}/n_test_raw", "int"), P.v(cv, f"primary/{k}/adjusted_better", "s")] for k in range(5)]
    doc.table("gscv", "Registered CV of score-adjusted vs raw team ratings: next-match npxG share RMSE per fold (lower is better).",
              ["Fold", "RMSE raw", "RMSE adjusted", "Test rows", "Adjusted better"], rows)
    doc.p(f"Verdict: **{P.v(cv, 'verdict', 's')}** (FAILURE): adjusted was better in {P.v(cv, 'folds_adjusted_better_primary', 'int')} of five folds "
          f"([[tab:gscv]]). As registered, adjusted ratings are shown only as exploratory and raw stays the default everywhere. On the secondary "
          f"targets adjusted was better on axis 1 in {n('cv/secondary/axis1/folds_adjusted_better', 'int')} folds, axis 2 in "
          f"{n('cv/secondary/axis2/folds_adjusted_better', 'int')}, axis 3 in {n('cv/secondary/axis3/folds_adjusted_better', 'int')}, axis 4 in "
          f"{n('cv/secondary/axis4/folds_adjusted_better', 'int')} and axis 5 in {n('cv/secondary/axis5/folds_adjusted_better', 'int')}; these do not change "
          f"the verdict. The held-out test on 2026-27 matches after round ten is registered and has not been run.")
    ts = pd.read_parquet(ROOT / TS)
    pick = []
    for m in ("axis1_shift", "axis2_shift", "npxg_share_shift"):
        r = ts.reindex(ts[m].abs().sort_values(ascending=False).index).iloc[0]
        pick.append((m, r.season, int(r.team_id)))
    rows = [[P.v(TS, f"team@season={s}&team_id={t}", "s"), s, {"axis1_shift": "Possession ↔ direct", "axis2_shift": "High ↔ deep block",
             "npxg_share_shift": "npxG share"}[m], P.v(TS, f"{m}@season={s}&team_id={t}", "sign3"),
             f"{P.v(TS, f'{m}_lo90@season={s}&team_id={t}', 'sign3')} to {P.v(TS, f'{m}_hi90@season={s}&team_id={t}', 'sign3')}"] for m, s, t in pick]
    doc.table("gsmovers", "Exploratory: the team-season that moves most on each measure when score-adjusted (shift = adjusted minus raw; 90% range "
              "from a match bootstrap).", ["Team", "Season", "Measure", "Shift", "90% range"], rows)
    doc.p("[[tab:gsmovers]] lists the biggest movers. A side that spent much of its season behind (or ahead) moves most, as expected, but the "
          "registered test shows that this correction does not make the ratings more predictive.")

    doc.sec("Players by game state (exploratory)", "gs-players")
    ps = J(P, f"{TV}/player_game_state_summary.json")
    bq = lambda col, fmt=".3f": P.v(PL, f"{col}@player_id={BRUNO}&season=2025-26", fmt)  # noqa: E731
    doc.p(f"For {ps('units_900', 'int')} player-seasons with at least {P.v(CFG, 'rules/player_view_f/min_minutes', 'int')} minutes for one team, "
          f"output per 90 is split by the team's state while the player was on the pitch and reweighted to league-average state minutes in the same "
          f"way (Analyst view only; changes no PAR, OVR, card, summary or bargain). Bruno Fernandes (Man Utd, 2025-26, {bq('minutes', 'int')} minutes) "
          f"barely moves: shots per 90 {bq('shots_p90_raw', '.2f')} raw against {bq('shots_p90_adj', '.2f')} adjusted, npxG per 90 "
          f"{bq('npxg_p90_raw')} against {bq('npxg_p90_adj')}; his risky passes rise from {bq('risky_passes_p90_raw', '.2f')} to "
          f"{bq('risky_passes_p90_adj', '.2f')} and value gained from {bq('value_gained_p90_raw')} to {bq('value_gained_p90_adj')}. "
          f"{P.v(V41, 'players/bruno/text', 's')}")
    pf = lambda path, fm="int": P.v(V41, f"players/{path}", fm)  # noqa: E731
    doc.p(f"**False-discovery-rate correction (post-hoc, v4.1).** With {pf('units')} player-seasons ({pf('players')} players), a 90% range excludes "
          f"zero about one time in ten by chance. Before any correction, {pf('metrics/shots_p90/range_excludes_zero_uncorrected')} of "
          f"{pf('metrics/shots_p90/tests')} shot shifts excluded zero, fewer than the {pf('metrics/shots_p90/expected_by_chance_uncorrected', '.0f')} chance "
          f"alone would give (npxG {pf('metrics/npxg_p90/range_excludes_zero_uncorrected')}, xA {pf('metrics/xa_p90/range_excludes_zero_uncorrected')}, "
          f"turnover cost {pf('metrics/turnover_cost_p90/range_excludes_zero_uncorrected')}, risky passes "
          f"{pf('metrics/risky_passes_p90/range_excludes_zero_uncorrected')}, value gained {pf('metrics/value_gained_p90/range_excludes_zero_uncorrected')}). "
          f"The v4 bootstrap was reproduced draw for draw, each shift got a two-sided bootstrap p-value, and the Benjamini–Hochberg procedure was "
          f"applied at a false discovery rate of {pf('q', 'pct0')} across players, separately for each of the seven measures. {pf('n_survivors')} shifts survive: "
          f"{pf('headline', 's')}")
    sens = _j(f"data/teams_v4_1/player_fdr.json")["sensitivity"]
    doc.p(f"The p-value uses the standard plus-one correction (amendment 1, written after the first output, {P.v(CFG41, 'amendment_1_sha256', 'sha12')}…). "
          f"The formula first written allowed a p-value of zero, and with it {P.v('data/teams_v4_1/player_fdr.json', 'sensitivity/first_formula/n_survivors', 'int')} "
          f"shifts passed, {P.v('data/teams_v4_1/player_fdr.json', 'sensitivity/first_formula/n_raw_zero', 'int')} of them goalkeepers with no shots, "
          f"chances or counted turnovers, whose 'shift' is the fallback rule's league offset rather than a change in the player. A normal "
          f"approximation (bootstrap mean over bootstrap standard deviation) passes "
          f"{P.v('data/teams_v4_1/player_fdr.json', 'sensitivity/normal_approximation/n_survivors', 'int')}, all of the same goalkeeper kind. With {P.v(f'{TV}/player_game_state_summary.json', 'bootstrap', 'int')} "
          f"resamples the smallest possible p is {pf('metrics/shots_p90/smallest_possible_p', '.3f')}, so the test cannot resolve very small effects; no "
          f"outfield player's numbers change clearly under any of the three versions.")
    rows = [[P.v(RK, f"player_movers_range_excludes_zero/{i}/player", "s"), f"{P.v(RK, f'player_movers_range_excludes_zero/{i}/team', 's')} "
             f"{P.v(RK, f'player_movers_range_excludes_zero/{i}/season', 's')}",
             P.v(f"{TV}/player_game_state_summary.json", "labels/" + _j(RK)["player_movers_range_excludes_zero"][i]["metric"], "s"),
             P.v(RK, f"player_movers_range_excludes_zero/{i}/raw", ".3f"), P.v(RK, f"player_movers_range_excludes_zero/{i}/adj", ".3f"),
             P.v(RK, f"player_movers_range_excludes_zero/{i}/shift_sd", ".2f")] for i in range(10)]
    doc.table("gsplayers", f"Uncorrected, likely noise: the ten player-seasons that move most when adjusted (largest shift in standard deviations of the "
              f"metric across players, among shifts whose 90% range excludes zero before any correction). Not one survives the false-discovery-rate correction.",
              ["Player", "Team-season", "Metric", "Raw", "Adjusted", "Shift (SD)"], rows)
    doc.p(f"Ranked without the interval filter, the list is led by xA and npxG-per-shot shifts resting on a handful of chances "
          f"({rk('player_movers/0/player', 's')}, {P.v(f"{TV}/player_game_state_summary.json", "labels/" + _j(RK)["player_movers"][0]["metric"], "s")}, range {rk('player_movers/0/shift_lo90', 'sign3')} to "
          f"{rk('player_movers/0/shift_hi90', 'sign3')}), which is noise; [[tab:gsplayers]] keeps the shifts whose uncorrected range excludes zero, "
          f"none of which survives the correction.")

    doc.sec("Limitations", "gs-limits")
    doc.ul(["Cells two or more goals apart are thin: they are pooled into the display states, and their team-level values rest on few minutes.",
            "The score is not assigned at random. Within-team comparisons remove fixed team quality but not what happens within a match (fatigue, "
            "tactical substitutions, the opponent's response); substitutions are not modelled.",
            "Back-three share is a team-match value and is not split by cell; offside-trap usage is a per-match rate scaled by the mean match length, "
            "so its adjusted value is approximate.",
            "The axis-name fallback and the ranking minimums were chosen after seeing results and are display choices.",
            "Manager-change ranges (v4.1) treat the ratings' own uncertainty as shared across a window; whether a single change looks clear depends "
            "on that choice. The registered test behind the headline was of players' output, not team results.",
            "Score adjustment did not improve prediction: the pre-registered test failed, so raw ratings stay the default.",
            "Trailing-team shot and xG effects depend on method: they appear in the regression but not in the simple within-team check.",
            "No player clearly changes once game state is accounted for: no shift survives the false-discovery-rate correction.",
            f"{ps('player_event_rows_without_minutes', 'int')} player event rows fall outside the player's computed on-pitch interval and are dropped from "
            "the player view."])

