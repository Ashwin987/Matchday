"""Technical report, Chapter 9 additions: club-specific transfer value (Part 1) and market data (Part 2). Every number via Prov."""
from content1 import CN, J, M  # noqa: F401

PLAYERS = [(123761, "Bruno Fernandes"), (332325, "Declan Rice"), (430774, "Adam Wharton")]
GROUPS = ["GK", "CB", "FB", "DM/CM", "AM", "W", "ST"]


def club_value(doc, P):
    mj = J(P, "data/club_value/minutes.json")
    pj = J(P, "data/club_value/ppg.json")
    C = "config/club_value.json"
    A1 = "config/club_value_amendment1.json"
    cv = "data/club_value/club_value.parquet"
    ppg = "data/club_value/club_ppg.csv"
    doc.sec("Club-specific transfer value", "clubvalue")
    pseudo = P.rx(C, "rules/step1_1_minutes/b_model/features/rank", r"\+ (\d+)/90")
    doc.p(f"The simulator's forecast per 90 is the same at every club, because no system-fit design found that a player's value depends on the "
          f"team. What can differ between clubs is how much he would play, whose minutes he would take, and how many points a goal is worth to that "
          f"club. The rules ({P.sha(C)}…) were committed before anything was computed; one labelled amendment ({P.sha(A1)}…) followed the first run "
          f"([[sec:cv-mover]]). The value is DESCRIPTIVE: derived from the models, not yet checked as a forecast of points.")
    doc.sub("Squad depth and expected minutes", "cv-minutes")
    rows = [[g, P.v("data/club_value/minutes.json", f"league_slots/{g}", ".2f")] for g in GROUPS]
    doc.p(f"A group's slot count is the minutes-weighted average number of its players on the pitch: eleven times its share of all minutes, over "
          f"the development seasons ([[tab:slots]]; the seven add up to {mj('slots_sum', '.1f')}). One club's slots are computed the same way from "
          f"that club's own minutes. A player's minutes share is his minutes divided by the club's minutes in his group, so the shares within one "
          f"club-season group add up to one. Available minutes over a season are the club's slots times "
          f"{P.rx(C, 'rules/step1_1_minutes/a_slots/available_minutes', r'x (\d+) x L')} matches times L = {mj('L_minutes_per_match', '.1f')} on-pitch "
          f"minutes per match (stoppage time included) ([[eq:avail]]).")
    doc.table("slots", "Slots per position group: the minutes-weighted average number of players of the group on the pitch, development seasons.",
              ["Group", "Slots"], rows)
    doc.eq("avail", M('<msub><mi>A</mi><mrow><mi>c</mi><mi>g</mi></mrow></msub><mo>=</mo><msub><mi>s</mi><mrow><mi>c</mi><mi>g</mi></mrow></msub><mo>⋅</mo>'
                      '<mn>38</mn><mo>⋅</mo><mi>L</mi><mo>,</mo><mspace width="0.6em"/><msub><mi>σ</mi><mi>i</mi></msub><mo>=</mo>'
                      '<mfrac><msub><mi>m</mi><mi>i</mi></msub><mrow><msub><mo>∑</mo><mrow><mi>j</mi><mo>∈</mo><mi>c</mi><mi>g</mi></mrow></msub><msub><mi>m</mi><mi>j</mi></msub></mrow></mfrac>'),
           r"A_{cg}=s_{cg}\cdot 38\cdot L,\quad \sigma_i=\frac{m_i}{\sum_{j\in cg} m_j}", "A_cg = s_cg * 38 * L;  sigma_i = m_i / sum_{j in cg} m_j")
    cvf = "data/club_value/minutes_cv.csv"
    rows = [[P.v(cvf, f"fold@#{i}", "d"), P.v(cvf, f"n_train@#{i}", "d"), P.v(cvf, f"n_test@#{i}", "d"), P.v(cvf, f"clubs_test@#{i}", "d"),
             P.v(cvf, f"mae_hgb@#{i}", ".3f"), P.v(cvf, f"mae_baseline@#{i}", ".3f"), P.v(cvf, f"hgb_better@#{i}", "s")] for i in range(5)]
    doc.p(f"The minutes model was trained on the {mj('training_rows', 'd')} players who stayed at the same club ({mj('training_clubs', 'd')} clubs) "
          f"from 2024-25 to 2025-26. It predicts the next-season share from his rank in the club's group (by value per 90 shrunk toward the "
          f"group-season mean with {pseudo} pseudo-minutes), the club's slot count for the group, the number of players in it, his age and his prior "
          f"share. A gradient-boosted model was compared with a baseline (a linear fit on the prior share alone) in club-grouped five-fold "
          f"cross-validation. The keep rule required it to beat the baseline in every fold; it did so in {mj('folds_hgb_better', 'd')} "
          f"([[tab:mincv]]), so the baseline is used (mean absolute error {mj('cv_mean/mae_baseline', '.3f')} against {mj('cv_mean/mae_hgb', '.3f')}). "
          f"Intervals come from the out-of-fold residuals (the lower and upper twentieth: {mj('residual_q05_q95/0', '+.3f')} and "
          f"{mj('residual_q05_q95/1', '+.3f')} of the group's minutes).")
    doc.table("mincv", "Minutes model: club-grouped five-fold cross-validation, mean absolute error of the next-season minutes share. The candidate "
              "(HistGradientBoosting) had to beat the baseline (prior share alone) in all folds to be kept.",
              ["Fold", "Train rows", "Test rows", "Test clubs", "MAE candidate", "MAE baseline", "Candidate better"], rows)
    doc.sub("Who he replaces and what he adds", "cv-upgrade")
    doc.p(f"A hypothetical signing is put into the club's current group: the 2026-27 squad (the first ten rounds). He always plays his primary "
          f"position group, the one with most minutes in his latest season, and no position change is modelled. He is ranked by his M0 forecast "
          f"against the group's players; incumbents are valued by their own M0 forecast where one exists, otherwise by their shrunk value per 90. "
          f"His minutes come from the players he outranks, lowest-ranked first, and never exceed what they would have played. The upgrade in goals "
          f"sums, over the minutes he takes, his value per 90 minus theirs, times the minutes divided by ninety, times k ([[eq:upgrade]]). If he outranks no "
          f"one, the upgrade is zero. Labels: starter from "
          f"{P.v(C, 'rules/step1_1_minutes/d_hypothetical/labels/starter_from_minutes', 'int')} expected minutes a season, rotation from "
          f"{P.v(C, 'rules/step1_1_minutes/d_hypothetical/labels/rotation_from_minutes', 'int')}, otherwise squad player.")
    doc.eq("upgrade", M('<mi>U</mi><mo>=</mo><munder><mo>∑</mo><mrow><mi>i</mi><mo>:</mo><msub><mi>v</mi><mi>i</mi></msub><mo>&lt;</mo><mi>v</mi></mrow></munder>'
                        '<mo>(</mo><mi>v</mi><mo>−</mo><msub><mi>v</mi><mi>i</mi></msub><mo>)</mo><mo>⋅</mo><mfrac><msub><mi>t</mi><mi>i</mi></msub><mn>90</mn></mfrac>'
                        '<mo>⋅</mo><mi>k</mi><mo>,</mo><mspace width="0.6em"/><msub><mtext>CV</mtext><mi>c</mi></msub><mo>=</mo><mi>U</mi><mo>⋅</mo><mi>b</mi><mo>⋅</mo>'
                        '<msubsup><mi>f</mi><mi>c</mi><mo>*</mo></msubsup>'),
           r"U=\sum_{i:\,v_i<v}(v-v_i)\cdot\frac{t_i}{90}\cdot k,\quad \mathrm{CV}_c=U\cdot b\cdot f^{*}_c",
           "U = sum_{i: v_i < v} (v - v_i) * t_i/90 * k;  CV_c = U * b * f*_c")
    doc.sub("Points per goal by club", "cv-ppg")
    rows = [[P.v(ppg, f"team@#{i}", "s"), P.v(ppg, f"season_used@#{i}", "s") if i not in _no_dev(P, ppg) else "none (league slope)",
             P.v(ppg, f"f@#{i}", ".3f") if i not in _no_dev(P, ppg) else "–", P.v(ppg, f"w@#{i}", ".2f") if i not in _no_dev(P, ppg) else "–",
             P.v(ppg, f"ppg@#{i}", ".3f"), P.v(ppg, f"ppg_lo90@#{i}", ".3f"), P.v(ppg, f"ppg_hi90@#{i}", ".3f")] for i in range(20)]
    doc.p(f"The match-level Poisson model of [[sec:ppg]] gives each team-season's expected points over its fixtures and how much one more goal of "
          f"expected difference adds. Each club's factor f is its marginal value divided by the league mean ({pj('mean_marginal', '.3f')}). "
          f"A bootstrap of matches ({pj('n_boot', 'd')} refits) gives its standard error, and the factor is shrunk toward one with weight "
          f"τ²/(τ² + se²), τ² = {pj('tau2', '.4f')} ([[eq:fshrink]]). Club points per goal = b × f* ([[tab:clubppg]], [[fig:clubppg]]). The marginal values "
          f"reproduce the PAR sensitivity model exactly (largest difference {pj('max_abs_diff_vs_step1b', '.1f')}). Clubs with no development season use b.")
    doc.eq("fshrink", M('<msubsup><mi>f</mi><mi>c</mi><mo>*</mo></msubsup><mo>=</mo><mn>1</mn><mo>+</mo><msub><mi>w</mi><mi>c</mi></msub><mo>(</mo><msub><mi>f</mi><mi>c</mi></msub>'
                        '<mo>−</mo><mn>1</mn><mo>)</mo><mo>,</mo><mspace width="0.6em"/><msub><mi>w</mi><mi>c</mi></msub><mo>=</mo><mfrac><msup><mi>τ</mi><mn>2</mn></msup>'
                        '<mrow><msup><mi>τ</mi><mn>2</mn></msup><mo>+</mo><msubsup><mi>se</mi><mi>c</mi><mn>2</mn></msubsup></mrow></mfrac>'),
           r"f^{*}_c=1+w_c(f_c-1),\quad w_c=\frac{\tau^2}{\tau^2+se_c^2}", "f*_c = 1 + w_c (f_c - 1);  w_c = tau^2 / (tau^2 + se_c^2)")
    doc.table("clubppg", "Club points per goal of difference (2026-27 clubs): the development season used, the Poisson factor f, the shrinkage weight w "
              "and the shrunk points per goal with its 90% interval (bootstrap of matches and the sampling error of b).",
              ["Club", "Season used", "f", "w", "Points per goal", "Lower 90%", "Upper 90%"], rows)
    doc.fig("clubppg", "reports/visuals/club_value/club_points_per_goal.png",
            "Points a goal is worth by club, shrunk toward the league slope b (dashed), with 90% intervals. Data: verified match results, the PAR Poisson sensitivity model.")
    doc.sub("The mover check and the amendment", "cv-mover")
    mc = "mover_check"
    doc.p(f"The {mj(f'{mc}/n', 'd')} evaluated movers of the mover test give a check of the minutes rule. This is a previously used sample: their value "
          f"outcomes were seen in that test, but their minutes were not modelled. Each mover was put into his new club's group from the season before "
          f"the move and given the full rule. Under the registered rule the mean absolute error was {mj(f'{mc}/registered/mae_pipeline', '.3f')} against "
          f"{mj(f'{mc}/mae_baseline_same_share', '.3f')} for 'same share as before' (difference {mj(f'{mc}/registered/difference', '+.3f')}, paired "
          f"bootstrap 95% interval {mj(f'{mc}/registered/difference_ci95/0', '+.3f')} to {mj(f'{mc}/registered/difference_ci95/1', '+.3f')}). The rule "
          f"capped {mj(f'{mc}/registered/capped_by_taking_rule', 'd')} movers, most of them at zero, because they outranked no one or the new club had no "
          f"player in the group that season. Amendment 1, written after this run, carries a player's playing time across clubs and caps his minutes "
          f"at one full-time slot: the first run had predicted more minutes than one player can play. It leaves stayers, the cross-validation and "
          f"the kept model unchanged. With it the error is {mj(f'{mc}/mae_pipeline', '.3f')} (difference {mj(f'{mc}/difference', '+.3f')}, 95% "
          f"interval {mj(f'{mc}/difference_ci95/0', '+.3f')} to {mj(f'{mc}/difference_ci95/1', '+.3f')}; {mj(f'{mc}/zero_predicted', 'd')} movers "
          f"predicted at zero). The model share alone, before the taking rule, did better than the baseline ({mj(f'{mc}/mae_model_raw', '.3f')}). So for "
          f"past movers the minutes rule was less accurate than assuming no change ([[fig:moverminutes]]). The app says so next to every minutes "
          f"estimate.")
    doc.fig("moverminutes", "reports/visuals/club_value/mover_minutes_check.png",
            "Mover minutes check: predicted against actual share of the group's minutes after the move, for the minutes rule (squares) and for 'same share as before' (circles). Data: mover test sample, positions v2 minutes.")
    doc.sub("Three examples", "cv-examples")
    rows = []
    teams = [P.raw(ppg, f"team@#{i}") for i in range(20)]
    tids = [int(P.raw(ppg, f"team_id@#{i}")) for i in range(20)]
    for t, tid in zip(teams, tids):
        row = [t]
        for pid, _ in PLAYERS:
            sel = f"@player_id={pid}&team_id={tid}"
            row.append(f"{P.v(cv, 'label' + sel, 's')}, {P.v(cv, 'minutes' + sel, 'int')} min, {P.v(cv, 'club_points' + sel, '.1f')} "
                       f"[{P.v(cv, 'club_points_lo90' + sel, '.1f')}, {P.v(cv, 'club_points_hi90' + sel, '.1f')}]")
        rows.append(row)
    doc.p("[[tab:three]] and [[fig:threeplayers]] show the club value of Bruno Fernandes, Declan Rice and Adam Wharton at every 2026-27 club: role label, "
          "expected minutes and points added a season with the 90% interval. At a player's current club the value is zero by definition.")
    doc.table("three", "Club value at every 2026-27 club: role label, expected minutes a season and extra league points with the 90% interval (amendment 1). "
              "Zero at the current club, or where he would outrank nobody in his group.", ["Club"] + [n for _, n in PLAYERS], rows)
    doc.fig("threeplayers", "reports/visuals/club_value/three_players_club_value.png",
            "Club value of three players at each 2026-27 club with 90% intervals. Data: club-value v1 (amendment 1), M0 forecasts, positions v2 squads.")
    import content5
    content5.amendment2(doc, P)
    doc.sub("Limitations", "cv-limits")
    doc.ul(["Injuries and availability enter only through the prior minutes share.", "Managers' choices are not modelled; the depth chart is a ranking by forecast value.",
            "Formation and position changes are not modelled: every player is slotted into his primary group; a club with no player in a group (a formation gap) is not valued for it. Six clubs are excluded for formation gaps (Crystal Palace, Leeds, Nottingham Forest: no winger; Hull, Ipswich, Newcastle: no attacking midfielder).",
            "Incumbents' values are fixed point estimates; the 2026-27 squads cover the first ten rounds only.",
            "The registered rule did worse than 'same share as before' for past movers ([[sec:cv-mover]]); post-hoc amendment 2 was designed on the same movers ([[sec:cv-a2]]), and club value has not been checked against points."])
    market(doc, P)


def _no_dev(P, ppg):
    D = P.load(ppg)
    bad = D.season_used.isna() | D.season_used.astype(str).isin(["", "nan", "None"])
    return set(D.index[bad].tolist())


def market(doc, P):
    T = "data/market/market_values_template.csv"
    B = "config/bargains.json"
    doc.sub("Market data: values, contracts and wages", "market")
    n = P.agg(T, "player_id", "count", fmt="d")
    p1, p2, p3 = (P.agg(T, "player_id", "count", where=f"priority={k}", fmt="d") for k in (1, 2, 3))
    doc.p(f"Hidden gems are chosen on performance only. Prices, contracts and wages are entered by hand into a template of {n} players "
          f"([[tab:template]]); nothing is downloaded. The template lists every hidden-gem-eligible player of 2025-26, the leading players by "
          f"PAR v2 and the top two of every position group at every club. A checker (src/market_check.py) validates a filled copy without changing "
          f"it: identifiers, positive numbers, currencies, valid dates, no value date in the future, contract expiry after the value date, and a "
          f"source for every value. The bargain rules ({P.sha(B)}…) were committed before any market data existed. Value for money is forecast "
          f"PAR per 38 matches per £10m of market value (at a given club, club value per £10m). Players in the top quarter for value for money "
          f"and valued at no more than £{P.rx(B, 'rules/tiers/Bargain', r'GBP (\d+)m')}m are Bargains. Players in the bottom quarter, or valued "
          f"above £{P.rx(B, 'rules/tiers/Premium', r'GBP (\d+)m')}m, are Premium. Players with a forecast at or below zero are 'not recommended on "
          f"performance'. Contracts with at most {P.v(B, 'rules/contract/expiring_if_months_at_most', 'd')} months left are flagged as expiring. "
          f"Under the registered rule wages were cost context only. A later user setting (App v3.3, outside the rules hash) makes the default "
          f"ranking points per £10m of total cost: estimated value plus a full year of the estimated gross weekly wage, with the same quartile tiers on "
          f"that figure and the price limits still on the fee; a missing wage ranks on the fee alone, and an 'Include wages' switch returns to "
          f"the registered fee-only ranking. Euro values are converted at a fixed rate the user sets with its date; "
          f"scoring refuses to run until it is set. The list is DESCRIPTIVE.")
    doc.table("template", "Market-value template: players per priority (one: hidden-gem-eligible in 2025-26; two: leading players by PAR v2 not already "
              "listed; three: the current top two per position group at every club, not already listed).", ["Priority", "Players"],
              [["1", p1], ["2", p2], ["3", p3], ["All", n]])
    doc.p("Limitations and terms of use. Market values are estimates published by third parties at a date; they lag transfers and differ between "
          "sources, and wages are rarely public, so they are labelled estimates. Values are entered manually, each one shown with its source and "
          "date and quoted individually with credit; the table is not republished in bulk. Until values are entered the app shows 'price not "
          "entered'.")
