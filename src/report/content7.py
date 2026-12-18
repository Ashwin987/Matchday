"""Technical report, v6: finishing, win probability and clutch value, pressure, set pieces, low-block profiles and tactic fit.
Every number via Prov from data/v6/ and config/v6_*.json."""
from content1 import J

V6 = "data/v6"
DEF = "config/v6_definitions.json"
PRE = "config/v6_prereg.json"
FIN = f"{V6}/finishing_summary.json"
WP = f"{V6}/wp_cv.json"
CL = f"{V6}/clutch_summary.json"
PT = f"{V6}/pressure_tests.json"
SP = f"{V6}/setpiece_summary.json"
PS = f"{V6}/profiles_summary.json"
A2 = "config/v6_amendment_2.json"
PP = f"{V6}/pressure_proportional.json"
PA = f"{V6}/profiles_a2_summary.json"
SET2 = "config/v6_amendment_2_settings.json"
TAC_LAB = {"HIGH_PRESS_433": "High press 4-3-3", "LOW_BLOCK_541": "Low block 5-4-1", "COUNTER_442": "Counter-attacking (style only)"}
PRESS_LAB = {"npxg": "npxG", "xa": "xA", "box_touches": "Box touches", "shots": "Shots", "sca": "Shot-creating actions", "prog_actions": "Progressive actions"}
SP_LAB = {"set_pieces_taken_p90": "Set pieces taken per 90", "corners_taken_p90": "Corners taken per 90", "sp_xa_p90": "Set-piece xA per 90",
          "sp_xa_per_delivery": "Set-piece xA per delivery", "sp_chances_p90": "Set-piece chances created per 90", "dfk_shots_p90": "Direct free-kick shots per 90",
          "dfk_xg_p90": "Direct free-kick xG per 90", "sp_shots_p90": "Set-piece shots per 90", "sp_npxg_p90": "Set-piece xG per 90",
          "sp_headers_won_opp_box_p90": "Headers won in the opponent box per 90", "sp_goals_p90_shrunk": "Set-piece goals per 90 (shrunk)",
          "sp_aerials_won_own_box_p90": "Aerials won in own box per 90", "sp_clearances_p90": "Set-piece clearances per 90", "sp_gk_claims_p90": "Goalkeeper claims per 90"}


def ch_v6(doc, P):
    f, w, cl, pt, sp, ps = J(P, FIN), J(P, WP), J(P, CL), J(P, PT), J(P, SP), J(P, PS)
    d = J(P, DEF)
    thr = d("rules/reliability/threshold_used", ".1f")
    doc.ch("Finishing, pressure, set pieces and tactic fit", "v6")
    doc.p("This chapter adds six analyses: whether finishing is a repeatable skill, a win-probability model and the clutch value built on it, whether "
          "players change their output under pressure, set pieces, three style profiles for midfielders in a low block, and how closely a player's style "
          f"fits three named tactics. Definitions ({P.sha(DEF)}…) and the pre-registration ({P.sha(PRE)}…) were committed before any result was "
          "computed; one amendment, also written before the results it concerns, replaced the planned statsmodels fit of the Gaussian mixed models with an "
          "own implementation because statsmodels fails to import with the installed scipy. A second, post-hoc amendment, written after the results and "
          f"committed before recomputing ({P.sha(A2)}…), adds a proportional check of the pressure verdicts and redesigns tactic fit; both the registered "
          "and the amended results are reported. Every test pools the two full seasons, 2024-25 and 2025-26; "
          "2026-27 rounds one to ten are shown only as description. Nothing here changes OVR v3, the key measures, PAR or club value.")

    doc.sec("Method", "v6-method")
    doc.p("Multilevel models give each player an effect that is pulled toward the average by how much evidence he has. Logistic random-intercept models "
          "are fitted by maximum likelihood with Gauss–Hermite quadrature; Gaussian mixed models by the profiled likelihood. The spread between players "
          "is tested with a likelihood-ratio test corrected for the variance lying on the boundary of its range. Reliability is the odd/even-match split-half "
          f"correlation of the shrunk estimates (each half refitted), Spearman–Brown corrected. A skill is called real only if the variance test gives p below "
          f"{P.rx(PRE, 'registration/FINISHING/real_skill_rule', r'p < ([0-9.]+)', fmt='.2f')} and the reliability is at least {thr}. Both checks were "
          "run on synthetic data with and without a true player variance before use (`tests/test_v6.py`).")

    doc.sec("Finishing", "v6-finishing")
    rows = []
    for k, lab in (("OUTCOME", "Finishing: goal vs xG"), ("EXECUTION", "Shot execution: PSxG − xG"), ("ON_TARGET", "On target vs xG")):
        rows.append([lab, f(f"models/{k}/p", ".3g"), f(f"models/{k}/reliability/reliability", ".2f"), f(f"models/{k}/reliability/n", "int"),
                     f(f"models/{k}/verdict", "s")])
    rows.append(["Shot selection: npxG per shot", "–", f("models/SHOT_SELECTION/reliability/reliability", ".2f"), f("models/SHOT_SELECTION/reliability/n", "int"),
                 "used" if P.raw(FIN, "models/SHOT_SELECTION/used") else "noisy"])
    doc.p(f"The models use {f('n_shots', 'int')} non-penalty shots ({f('n_on_target', 'int')} on target). [[tab:v6fin]] gives the variance test, the "
          "reliability and the verdict for each layer. Shot execution and shot selection are real and repeatable; whether a shot goes in given its xG "
          "(finishing in the usual sense) is not distinguishable from chance over two seasons, so no 'clinical finisher' label is given and raw conversion "
          f"and goals minus npxG are shown as context only. Players whose whole execution range is above zero are labelled 'strong striker of the ball' "
          f"({f('labels/n_strong_striker', 'int')} players), with PSxG labelled 'model test pending'.")
    doc.table("v6fin", "Finishing layers (non-penalty shots, 2024-25 and 2025-26 pooled): boundary-corrected likelihood-ratio p for the player variance, "
              "split-half reliability of the shrunk estimates, players in the reliability check, verdict.", ["Layer", "p", "Reliability", "Players", "Verdict"], rows)

    doc.sec("Win probability and clutch value", "v6-wp")
    frows = [[str(i + 1), w(f"folds/{i}/logloss_full", ".4f"), w(f"folds/{i}/logloss_baseline", ".4f"), w(f"folds/{i}/calibration_full", ".4f"),
              w(f"folds/{i}/calibration_baseline", ".4f")] for i in range(5)]
    doc.p(f"The model predicts win, draw or loss from score difference, minute, man advantage and a pre-match Elo rating built from earlier results only, "
          f"one row per match-minute ({w('n_matches', 'int')} matches). [[tab:v6wp]] compares it with a score-and-minute baseline by match-grouped "
          f"cross-validation: verdict, {w('verdict', 's')}. Leverage is the change in a team's expected points if it scored at that moment; its league mean is "
          f"{w('mean_leverage_dev', '.3f')} points per team-minute. Clutch value, a player's leverage-weighted npxG plus xA per 90 minus his usual rate, "
          f"shrunk toward the average, repeats poorly (split-half reliability {cl('reliability_raw/reliability', '.2f')}) and is shown as description.")
    doc.table("v6wp", "Win-probability model by fold: multinomial log loss and calibration error (full model and score-and-minute baseline).",
              ["Fold", "Log loss, full", "Log loss, baseline", "Calibration, full", "Calibration, baseline"], frows)

    doc.sec("Pressure", "v6-pressure")
    prow = []
    for k, lab in PRESS_LAB.items():
        prow.append([lab, pt(f"tests/{k}/league_effect_per_sd_pressure", "+.3f"), f"{pt(f'tests/{k}/league_effect_lo90', '+.3f')} to {pt(f'tests/{k}/league_effect_hi90', '+.3f')}",
                     pt(f"tests/{k}/p", ".3g"), pt(f"tests/{k}/slope_reliability/reliability", ".2f"), pt(f"tests/{k}/intercept_slope_correlation", ".2f"),
                     "passes" if P.raw(PT, f"tests/{k}/passes") else "does not pass"])
    doc.p(f"For {pt('n_players', 'int')} wingers, attacking midfielders, strikers and central midfielders, {pt('n_cells', 'int')} spells of constant score "
          "within each match were modelled with a player intercept and a player slope on pressure (his team's standardised leverage), controlling for "
          "minute, opponent strength and home advantage. [[tab:v6pres]] reports the league-wide change per standard deviation of pressure, the slope-variance "
          "test, the slope reliability and the correlation between players' intercepts and slopes. Output rises league-wide when the stakes are high. By the "
          "registered rule, players differ in that rise for box touches, shot-creating actions and progressive actions, but not for npxG, xA or shots. "
          f"For shot-creating actions the fitted intercept–slope correlation is {pt('tests/sca/intercept_slope_correlation', '+.2f')}, at its bound: the players "
          "whose rise is larger are the players who create more shots anyway, so that verdict reflects volume rather than a separate response to pressure. "
          f"For box touches ({pt('tests/box_touches/intercept_slope_correlation', '+.2f')}) and progressive actions "
          f"({pt('tests/prog_actions/intercept_slope_correlation', '+.2f')}) the correlation is moderate, and the few players whose whole slope range is "
          "above the league's would have been labelled 'performs under pressure'; amendment 2 below decides what the site shows.")
    doc.table("v6pres", "Pressure: league-wide change per SD of pressure (per 90, 90% interval), slope-variance p, slope reliability, intercept–slope "
              "correlation and verdict.", ["Measure", "League change", "90% interval", "p", "Reliability", "Correlation", "Verdict"], prow)
    pp = J(P, PP)
    arow = []
    for k in ("box_touches", "sca", "prog_actions"):
        arow.append([PRESS_LAB[k], pp(f"measures/{k}/registered/verdict", "s"), pp(f"measures/{k}/registered/intercept_slope_correlation", "+.2f"),
                     pp(f"measures/{k}/proportional/p", ".3g"), pp(f"measures/{k}/proportional/slope_reliability/reliability", ".2f"),
                     pp(f"measures/{k}/proportional/intercept_slope_correlation", "+.2f"), pp(f"measures/{k}/final_verdict", "s"), pp(f"measures/{k}/n_performers", "int")])
    shown = P.raw(PP, "lists_shown")
    doc.sec("Amendment 2: a proportional check of the pressure verdicts (post-hoc)", "v6-a2-pressure")
    doc.p("On the additive rate scale of the registered model, a player who does more of an action can add more of it when pressure rises simply because he "
          "does more of it; the fitted intercept–slope correlations show this. The amendment refits the three measures that passed with a Poisson mixed "
          "model on counts with an offset for minutes, so a rise in proportion to a player's usual output is part of the league-wide effect, not a "
          "difference between players. The model uses the same cells, controls and split halves, fitted by the Laplace approximation in an own "
          "implementation that recovers a known slope variance on synthetic data and finds none when there is only a proportional volume effect. A "
          "performers list is shown only if the proportional slope variance is supported, the slopes repeat (reliability at least "
          f"{thr}) and the correlation lies within ±{P.rx(A2, 'amendment/PRESSURE_PROPORTIONAL/rule', r'and ([0-9.]+) [(]inclusive[)]', fmt='.1f')}. [[tab:v6a2pres]] gives both fits. "
          + ("A list is shown for " + ", ".join(PRESS_LAB[k] for k in shown) + ". " +
             " ".join(f"For {PRESS_LAB[k].lower()} the slope variance is supported and the correlation small, but the slopes do not repeat (reliability "
                      f"{pp(f'measures/{k}/proportional/slope_reliability/reliability', '.2f')}), so no list is shown." for k in ("box_touches", "sca", "prog_actions") if k not in shown)
             if shown else
             "On the proportional scale the slope variance is still supported, and the correlations are small, but the players' slopes do not repeat "
             "across odd and even matches, so no list is shown: " + pp("no_list_statement", "s"))
          + (" ".join(f"In the app the {PRESS_LAB[k].lower()} list carries the label: Borderline: reliability "
                      f"{pp(f'measures/{k}/proportional/slope_reliability/reliability', '.2f')}, just above the {thr} threshold; a confirmatory test is pending."
                      for k in shown if P.raw(PP, f"measures/{k}/proportional/slope_reliability/reliability") < P.raw(DEF, "rules/reliability/threshold_used") + 0.1) + " " if shown else "")
          + "For npxG, xA and shots the registered slope reliability was high while the variance test failed; their fitted correlations were "
          f"{pp('not_refitted/npxg/registered_intercept_slope_correlation', '+.2f')}, {pp('not_refitted/xa/registered_intercept_slope_correlation', '+.2f')} "
          f"and {pp('not_refitted/shots/registered_intercept_slope_correlation', '+.2f')}: the slopes were a fixed multiple of the intercepts, so the halves "
          "agreed on volume, not on a separate response to pressure.")
    doc.table("v6a2pres", "Pressure, registered and amendment 2: registered verdict and intercept–slope correlation; proportional (Poisson) fit slope-variance p, "
              "split-half reliability of the slopes and correlation; final verdict and number of players listed.",
              ["Measure", "Registered", "Reg. correlation", "Prop. p", "Prop. reliability", "Prop. correlation", "Final", "Listed"], arow)

    doc.sec("Set pieces", "v6-setpieces")
    srows = [[lab, sp(f"reliability/{k}/reliability", ".2f"), sp(f"reliability/{k}/n", "int"), sp(f"reliability/{k}/status", "s")] for k, lab in SP_LAB.items()]
    doc.p(f"Deliveries are identified from event qualifiers ({sp('gaps/qualifier_counts/CornerTaken', 'int')} corners, "
          f"{sp('gaps/qualifier_counts/FreekickTaken/IndirectFreekickTaken', 'int')} free kicks and {sp('gaps/qualifier_counts/ThrowIn into the box', 'int')} throw-ins "
          f"into the box over all seasons; the provider logs {sp('gaps/qualifier_counts/CornerAwarded events', 'int')} corner-awarded events, one for each team per corner); "
          "penalties are excluded. [[tab:v6sp]] lists the reliability of each player measure. The team hypothesis was that bottom-half sides "
          f"get a larger share of their goals and xG from set pieces. For xG the share is {sp('hypothesis/xg/bottom_half_share', 'pct1')} against "
          f"{sp('hypothesis/xg/top_half_share', 'pct1')} (90% interval of the difference {sp('hypothesis/xg/lo90', 'pct1')} to {sp('hypothesis/xg/hi90', 'pct1')}): "
          f"{sp('hypothesis/xg/verdict', 's')}. For goals it is {sp('hypothesis/goals/bottom_half_share', 'pct1')} against {sp('hypothesis/goals/top_half_share', 'pct1')} "
          f"(interval {sp('hypothesis/goals/lo90', 'pct1')} to {sp('hypothesis/goals/hi90', 'pct1')}): {sp('hypothesis/goals/verdict', 's')}.")
    doc.table("v6sp", "Set-piece player measures: split-half reliability (two seasons pooled), players, status.", ["Measure", "Reliability", "Players", "Status"], srows)

    doc.sec("Low-block profiles and tactic fit", "v6-fit")
    q = lambda t, s_, k: ps(f"qualification/{t}/{s_}/{k}", "int" if k != "used" else "s")  # noqa: E731
    qrows = [[TAC_LAB[t], s_, q(t, s_, "formation_and_style"), q(t, s_, "style_only"), q(t, s_, "used")]
             for t in ("HIGH_PRESS_433", "LOW_BLOCK_541", "COUNTER_442") for s_ in ("2024-25", "2025-26")]
    doc.p("Three descriptive scores for central and attacking midfielders (technical retainer, counter launcher, defensive base) use the OVR v3 method on "
          "measures listed in the definitions before computing; where a named measure is not in the position's used list a listed substitute is used. "
          "Tactic fit compares a player's measures with the average of players who started in the same role in team-matches that meet the tactic's formation "
          "and style rules. [[tab:v6tac]] gives the qualifying team-matches: the counter tactic has too few matches in a two-striker shape, so it falls back "
          "to the style conditions alone, as registered. Fit describes style only; the earlier system-fit tests found no reliable evidence that a player's "
          "output changes with the system he plays in.")
    doc.table("v6tac", "Qualifying team-matches per tactic and season: formation and style, style alone, and the rule used.",
              ["Tactic", "Season", "Formation and style", "Style only", "Used"], qrows)
    pa = J(P, PA)
    names = ["Haaland", "Saka", "Rice", "Wharton", "Bruno Fernandes", "Saliba", "Senesi", "Xhaka", "Andersen"]
    nrows = []
    for nm in names:
        row = [nm]
        for i in range(3):
            b, a = P.raw(PA, f"sanity/named/{nm}/{i}/before"), P.raw(PA, f"sanity/named/{nm}/{i}/after")
            row.append((f"{pa(f'sanity/named/{nm}/{i}/before/fit', '.0f')}" if b else "–") + " → " +
                       (f"{pa(f'sanity/named/{nm}/{i}/after/fit', '.0f')}" if a else "too few"))
        nrows.append(row)
    doc.sec("Amendment 2: tactic fit by style shape (post-hoc)", "v6-a2-fit")
    doc.p("The registered fit measured the distance from a role template over key and style measures, so it mixed quality with style: strong players far "
          "above the template's average scored low. Amendment 2 uses style measures only (defensive height, share of defending in the attacking third, pass "
          "length, share of long passes, directness, crosses, carries, aerial duels, time on the ball and the share of actions by zone), standardised "
          "against the regulars of the position, and scores the correlation between a player's profile and the template's profile: fit is fifty times one "
          "plus the correlation, so a profile with the template's shape scores the maximum whatever its size, an unrelated one scores the midpoint and the "
          "opposite style scores zero. Ranges come from resampling the player's matches. The counter-attacking tactic is defined by style alone because few "
          "teams played it in that formation. [[tab:v6a2fit]] shows the named players' best-slot fit in 2025-26 before and after, without tuning. Fit describes "
          "style, not quality or future performance.")
    doc.table("v6a2fit", "Best-slot tactic fit in the latest full season, registered distance score → amendment style-shape score (high press, low block, "
              "counter-attacking style only); 'too few' = too few template players in his slot.",
              ["Player", TAC_LAB["HIGH_PRESS_433"], TAC_LAB["LOW_BLOCK_541"], TAC_LAB["COUNTER_442"]], nrows)

    st2 = J(P, SET2)
    sph = J(P, SP)
    doc.sec("Where these results appear in the app", "v6-app")
    doc.p("Every player page has a Set pieces tab and every club page a set-piece section. The Set Pieces page in the main menu, between the Transfer Room "
          "and Results, brings them together for one season at a time. Its Teams view is a league table of set-piece npxG and goals for and against, per "
          "match and over the season, npxG per corner and per free kick in attack and defence, and the share of goals and npxG from set pieces, each with "
          "a league rank, beside a chart of each team's set-piece share against its league position with the averages of the two halves and the five best "
          f"set-piece attacks and defences. Its header carries the league test: bottom-half teams {sph('hypothesis/xg/bottom_half_share', 'pct1')} against "
          f"top-half teams {sph('hypothesis/xg/top_half_share', 'pct1')}, pooled over the two development seasons, as the header states. Its Players view has "
          "four leaderboards (takers, targets, defenders and goalkeepers, the last with claims and punches at set pieces) filtered by "
          "position, club, age and minutes; each column shows whether the measure is reliable or noisy, and a player is shown only the measures relevant to "
          "his position, as on his own page. The page uses the saved set-piece outputs only; no model was added.")
    doc.p("Every player-season in these sections carries the club he played for that season, taken from the match lineups: a player who moved during "
          "a season is shown under the club where he played most minutes, with a note naming the other club. The saved player set-piece file keeps "
          "each player's latest club, so the app does not take the club from it. Team totals use the team each match was played for. Every chart in "
          "the app names its season or sample and shows each value, its range and a link to the player or team on hover, tap or keyboard focus.")
    doc.p("Tactic fit is not shown for goalkeepers: their four passing measures are too closely related to give a reliable style profile, so their fits "
          "bunch at the ends of the scale; the values stay in the data files. The \"Fits tactic\" filter keeps players whose best-slot fit is "
          f"{st2('rules/fits_tactic_threshold/value', 'int')} or more, a style correlation of {st2('rules/fits_tactic_threshold/style_correlation', '.1f')} "
          "with the role template; this is a user setting recorded in its own configuration file with its reason (on the amended scale the midpoint "
          "means an unrelated style), not a model rule.")

    doc.sec("Budget-aware recommendations", "v64")
    bu, sg_, b64 = J(P, "config/club_budgets_v1.json"), J(P, "config/signing_score_v1.json"), J(P, "app/data/v64/budgets.json")
    doc.p("The club pages' \"Where to strengthen\" lists, a Full shortlist per club and a \"Why he's recommended\" section on the player page are limited "
          "to players a club could realistically afford. A club's spending band is a fee ceiling of "
          f"{bu('fee_ceiling/multiplier', '.1f')} times the {bu('fee_ceiling/percentile', 'int')}th percentile of its current squad's estimated values and a "
          f"wage ceiling of {bu('wage_ceiling/multiplier', '.2f')} times the {bu('wage_ceiling/percentile', 'int')}th percentile of its weekly wages "
          "(squad players with at least nine hundred minutes in 2025-26; promoted clubs use their whole current squad). A player is within budget if both "
          f"his fee and wage are under the ceilings, and a stretch up to {bu('affordability/stretch_multiplier', 'pct0')} of either; the "
          f"{bu('fee_floor/top_third_ranks', 'int')} biggest spenders are only shown players costing at least "
          f"{bu('fee_floor/share_of_fee_ceiling', 'pct0')} of their fee ceiling or who would start. Ceilings range from "
          f"£{b64('clubs/214/fee_ceiling_gbp_m', '.1f')}m (Hull) to £{b64('clubs/167/fee_ceiling_gbp_m', '.1f')}m (Man City).")
    doc.p(f"The Signing Score ranks the affordable candidates for one club and position: impact (points added there) {sg_('weights/impact', 'pct0')}, "
          f"style fit for the club's most played tactic {sg_('weights/style_fit', 'pct0')}, value for money (points per £10m of fee plus a year's wages) "
          f"{sg_('weights/value_for_money', 'pct0')} and risk (age, contract, sample and current minutes) {sg_('weights/risk', 'pct0')}, each as a "
          "percentile among those candidates; goalkeepers have no style fit and the other three are re-weighted. The rules were written and committed "
          "before any band, list or score was computed and the weights were not tuned. It is a recommendation tool, not a model with a test: it reuses "
          "club value, tactic fit, the key measures and the market file unchanged, and it does not predict how a signing will perform.")

    doc.sec("Shot maps and shot zones", "v65")
    sz, tc, lg = J(P, "config/shot_zones_v1.json"), J(P, "app/data/v65/totals_check.json"), J(P, "app/data/v65/league.json")
    doc.p("Every player page with at least one non-penalty shot, and every team page and club page, now has a Shots section: each shot on a pitch "
          "(circle area = its xG from xg-v1.2, read and never changed), seven zones coloured by npxG per shot against the league average for the zone, "
          "a zone table, a situation split and a shot-by-shot list. Teams have a tab for shots for and one for shots against. Zones are drawn from the shot's "
          f"location on a {sz('coordinates/pitch_m/0', 'int')} × {sz('coordinates/pitch_m/1', 'int')} m pitch: six-yard box, central box (the rest of the "
          "box within the six-yard box's width), left and right box, edge central (outside the box, within its width, up to twenty-five metres out), "
          "outside central and outside wide. Situations are open play, counter (the source's fast-break tag), set piece (the v6 set-piece identification) and "
          f"direct free kick. Penalties ({tc('n_penalties', 'int')}) are counted separately. The rules, including those for the summary lines, were "
          "committed before any table was computed.")
    doc.p(f"The {tc('n_shots', 'int')} non-penalty shots add up exactly to the saved totals: per player-season against xg-v1.2 "
          f"({tc('players_vs_xg_v12_player_season/matched', 'int')} player-seasons), per player against v6 finishing, per team-season against v6 finishing "
          f"and xg-v1.2 ({tc('teams_vs_v6_finishing/team_seasons', 'int')} team-seasons) and per team-match for and against "
          f"({tc('team_matches_vs_xg_v12/team_matches', 'int')} team-matches); summed over all teams, shots against equal shots for. In 2025-26 the league "
          f"averaged {lg('league/2025-26/teams/total/npxg_per_shot', '.3f')} npxG per shot, {lg('league/2025-26/teams/zones/six_yard/npxg_per_shot', '.3f')} "
          f"from the six-yard box and {lg('league/2025-26/teams/zones/central_box/npxg_per_shot', '.3f')} from the central box; "
          f"{lg('league/2025-26/teams/set_piece/npxg_share', '.0f')}% of npxG came from set pieces and direct free kicks.")
    doc.p(f"Conversion is shown raw and shrunk toward the league zone rate with {sz('shrinkage_k_shots', 'int')} shots of prior weight, and labelled noisy. "
          f"Team values carry a 90% range from resampling the team's matches ({lg('meta/bootstrap/B', 'int')} resamples, league held fixed). Up to four summary lines per team-season "
          "(most dangerous zone, main source of goals, defence by zone, set-piece reliance) appear only when that range excludes zero: "
          f"{tc('summary_lines/lines_total', 'int')} lines over {tc('summary_lines/team_seasons', 'int')} team-seasons, "
          f"{tc('summary_lines/with_no_line', 'int')} with none. Applied as written, the defence rule can pick a zone where a team faces almost no shots "
          "(for example, few shots from the outside wide area), because a team with no such shots has a range that excludes zero; Amendment 1 (next section) "
          "adds thresholds for this. This is a description, not a "
          "model test; zones come from event locations only, without defender or keeper positions.")

    doc.sec("Summary-line thresholds and outside-wide goals (amendment 1)", "v66")
    ck, am = J(P, "app/data/v66/check.json"), J(P, "config/shot_zones_amendment_1.json")
    doc.p("The v6.5 summary rules produced trivial lines, so Amendment 1 (`config/shot_zones_amendment_1.json`) adds two conditions. It is post-hoc: "
          "it was written after the v6.5 lines had been seen and published, and committed before the amended lines were computed. Both rule versions are kept: "
          "the v6.5 lines stay in the v6.5 outputs and in `reports/v6_6/summary_lines_v65.json`, and the pages show the amended lines. "
          f"A line now needs at least {ck('thresholds/min_shots_behind', 'int')} shots behind it: the team's shots in the zone, or in the zone and situation "
          "for the goals-source line. For a line saying a team concedes few shots, the count is the shots the league rate would give over the team's matches; "
          "for set pieces, each part is checked on its own set-piece shots. The difference from the league must also be meaningful: at least "
          f"{ck('thresholds/relative_pct', 'int')}% relative, and at least {ck('thresholds/npxg_per_shot', '.2f')} npxG per shot, "
          f"{ck('thresholds/shots_per_match', '.1f')} shots per match or {ck('thresholds/share_points', 'int')} percentage points, depending on the line. "
          "The conditions are added to each candidate's eligibility, and the v6.5 pick then chooses among the candidates that remain. "
          "Tables, ranges and xG are unchanged.")
    doc.p(f"Applied to the same tables, the v6.5 rules reproduce all {ck('lines_v65', 'int')} v6.5 lines. The amended rules keep "
          f"{ck('lines_v66', 'int')} lines over {ck('team_seasons', 'int')} team-seasons: {ck('lines_removed', 'int')} lines are removed, "
          f"{ck('lines_changed', 'int')} keep their rule but pick a different zone or set-piece part, and none is added. Most-dangerous-zone lines fall from "
          f"{ck('by_rule_v65/attack_zone', 'int')} to {ck('by_rule_v66/attack_zone', 'int')} and goals-source lines from "
          f"{ck('by_rule_v65/goals_source', 'int')} to {ck('by_rule_v66/goals_source', 'int')}. Team-seasons with no line rise from "
          f"{ck('with_no_line_v65', 'int')} to {ck('with_no_line_v66', 'int')}. [[tab:v66lines]] gives four teams in 2025-26 under both rule versions.")
    rows = []
    for team in ("Arsenal", "Man City", "West Ham", "Burnley"):
        rows.append([team, "; ".join(str(ck(f"four_teams_2025_26/{team}/v65/{i}", "s")) for i in range(int(P.raw("app/data/v66/check.json", f"four_teams_2025_26/{team}/v65_n")) or 1)),
                     "; ".join(str(ck(f"four_teams_2025_26/{team}/v66/{i}", "s")) for i in range(int(P.raw("app/data/v66/check.json", f"four_teams_2025_26/{team}/v66_n")) or 1))])
    doc.table("v66lines", "Summary lines in 2025-26 under the v6.5 rules and under Amendment 1.", ["Team", "v6.5 rules", "Amendment 1"], rows)
    doc.p(f"Outside-wide goals: {ck('outside_wide/goals', 'int')} goals came from {ck('outside_wide/shots', 'int')} outside-wide shots "
          f"({ck('outside_wide/conversion', '.1f')}%), against {ck('outside_wide/npxg_per_shot', '.3f')} npxG per shot. "
          f"{ck('outside_wide/look_like_crosses_or_deflections/confirmed_cross_direct_corner', 'int')} went in straight from a corner (a cross that went in), and "
          f"{ck('outside_wide/look_like_crosses_or_deflections/possible_cross_deep_wide', 'int')} more were struck from deep near the byline, where a cross can "
          f"go in, though the data cannot confirm it. The other {ck('outside_wide/look_like_crosses_or_deflections/other', 'int')} were shots from the wide "
          f"channel. {ck('outside_wide/assisted', 'int')} were assisted, and {ck('outside_wide/assisted_by_cross', 'int')} of the assisting passes carry the cross tag. The source has no deflection tag on shots, so "
          "deflections cannot be counted. xG is unchanged, and the zone table now carries the note: "
          f"“{am('amendment/outside_wide_check/note_under_zone_table', 's')}”")

    doc.sec("At another club: what he would add, how the club plays, club role fit", "v67")
    rf, k7, s7 = J(P, "config/club_role_fit_v1.json"), J(P, "app/data/v67/check.json"), J(P, "reports/v6_7/checks.json")
    doc.p("On the player page's 'At another club' tab, each club row now opens in place into a panel: what he would add there (points, role, whose "
          "minutes), the Signing Score or the reason he is not on that club's shortlist, how the club plays and uses his position, whether his style "
          "would suit it, the key measures where he improves on the players he would replace, cost and risks. The records cover every player with a club "
          f"value and every club: {k7('records', 'int')} player × club records ({k7('players', 'int')} players × {k7('clubs', 'int')} clubs). Points, "
          "Signing Scores, affordability, tactic fit and key-measure comparisons reuse the v6.4 code and rules unchanged; the copied per-player facts "
          f"match the {k7('facts_checked_against_v64', 'int')} saved v6.4 candidates exactly.")
    doc.p("Club role fit (`config/club_role_fit_v1.json`, committed before any result) compares a player's style with the club's role profile: the "
          "minutes-weighted average of the v6.1 style z-scores of the club's current squad players in his position group, each from his most recent "
          f"full season with at least {rf('rules/club_role_profile/min_minutes', 'int')} minutes. The score uses the v6.1 tactic-fit formula, "
          "`50 × (1 + r)`, where r is the correlation between the two profiles, and the 90% range comes from resampling his matches. Verdicts: "
          f"{rf('rules/club_role_fit/verdict_bands/0/min', 'int')} or more is a strong style match, "
          f"{rf('rules/club_role_fit/verdict_bands/1/min', 'int')} to {rf('rules/club_role_fit/verdict_bands/1/max', 'int')} a partial match, "
          "lower a different style. A measure 'matches' when both z-scores have the same sign and differ by less than "
          f"{rf('rules/measure_comparison/threshold_z', '.2f')}. It describes style, not quality or future performance, and no score or list uses it.")
    doc.p(f"Over all pairs where it can be shown ({s7('distribution/shown', 'int')} of {s7('distribution/records', 'int')}), "
          f"{s7('distribution/counts/Strong style match', 'int')} are strong style matches ({s7('distribution/share_pct/Strong style match', '.1f')}%), "
          f"{s7('distribution/counts/Partial match', 'int')} partial matches ({s7('distribution/share_pct/Partial match', '.1f')}%) and "
          f"{s7('distribution/counts/Different style', 'int')} different styles ({s7('distribution/share_pct/Different style', '.1f')}%). It is not shown "
          "for goalkeepers, formation gaps, clubs with too few players behind a role profile, or players without a style unit. "
          "[[tab:v67panels]] lists the named checks, reported as they came out and not tuned.")
    rows = []
    for k in ("Saka -> Tottenham", "Saka -> Chelsea", "Saka -> Brentford", "Rice -> Sunderland", "Rice -> Man City", "Wharton -> Arsenal", "Haaland -> Brentford"):
        rows.append([k.replace(" -> ", " → "), f"{s7(f'panels/{k}/fit', 'int')} ({s7(f'panels/{k}/verdict', 's')})",
                     f"{s7(f'panels/{k}/lo90', 'int')} to {s7(f'panels/{k}/hi90', 'int')}", str(s7(f"panels/{k}/suits", "s")),
                     str(s7(f"panels/{k}/different", "s"))])
    doc.table("v67panels", "Club role fit for the named checks (style vs the club's current players in the role).", ["Player → club", "Fit", "90% range", "Suits",
                                                                                                                   "Different"], rows)

    doc.sec("Limitations", "v6-limits")
    doc.ul(["The finishing and pressure tests are rerun unchanged once fresh matches exist (`src/v6_confirmatory_guard.py`, registered and not run).",
            "PSxG v2's own model test is pending, so shot execution carries that label.",
            "Pressure spells are short and rates within them are noisy; where slopes and intercepts are correlated, a positive slope partly reflects volume.",
            "Formations come from the provider's lineup shape; a back three is treated as a back five without the ball.",
            "Set-piece phases end after a fixed window; later second balls are open play."])
