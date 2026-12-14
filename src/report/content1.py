"""Report content, part 1: title page, abstract, chapters 1-4. Every number goes through P.v / P.d / P.rx / P.sha (provenance)."""
REFS = {
    "decroos2019": {"short": "Decroos et al.", "year": "2019", "full": "Decroos, T., Bransen, L., Van Haaren, J., & Davis, J. (2019). Actions speak louder than goals: Valuing player actions in soccer. Proceedings of KDD '19, 1851–1861. https://doi.org/10.1145/3292500.3330758"},
    "robberechts2020": {"short": "Robberechts & Davis", "year": "2020", "full": "Robberechts, P., & Davis, J. (2020). How data availability affects the ability to learn good xG models. Machine Learning and Data Mining for Sports Analytics (MLSA 2020), Springer. https://doi.org/10.1007/978-3-030-64912-8_2"},
    "dinsdale2022": {"short": "Dinsdale & Gallagher", "year": "2022", "full": "Dinsdale, D., & Gallagher, J. (2022). Transfer Portal: Accurately forecasting the impact of a player transfer in soccer. arXiv:2201.11533."},
    "fernandez2021": {"short": "Fernández et al.", "year": "2021", "full": "Fernández, J., Bornn, L. and Cervone, D. (2021). A framework for the fine-grained evaluation of the instantaneous expected value of soccer possessions. Machine Learning."},
    "singh2018": {"short": "Singh", "year": "2018", "full": "Singh, K. (2018). Introducing Expected Threat (xT). Blog post."},
    "dixon1997": {"short": "Dixon and Coles", "year": "1997", "full": "Dixon, M. J. and Coles, S. G. (1997). Modelling association football scores and inefficiencies in the football betting market. Journal of the Royal Statistical Society: Series C (Applied Statistics)."},
    "koopman2015": {"short": "Koopman and Lit", "year": "2015", "full": "Koopman, S. J. and Lit, R. (2015). A dynamic bivariate Poisson model for analysing and forecasting match results in the English Premier League. Journal of the Royal Statistical Society: Series A (Statistics in Society)."},
    "kalman1960": {"short": "Kalman", "year": "1960", "full": "Kalman, R. E. (1960). A New Approach to Linear Filtering and Prediction Problems. Journal of Basic Engineering."},
    "pelechrinis2018": {"short": "Pelechrinis and Winston", "year": "2018", "full": "Pelechrinis, K. and Winston, W. (2018). A Skellam Regression Model for Quantifying Positional Value in Soccer. arXiv:1807.07536."},
    "andorra2024": {"short": "Andorra and Göbel", "year": "2024", "full": "Andorra, A. and Göbel, M. (2024). Unveiling True Talent: The Soccer Factor Model for Skill Evaluation. arXiv:2412.05911."},
    "yurko2019": {"short": "Yurko et al.", "year": "2019", "full": "Yurko, R., Ventura, S. and Horowitz, M. (2019). nflWAR: a reproducible method for offensive player evaluation in football. Journal of Quantitative Analysis in Sports."},
    "altman": {"short": "Altman", "year": "n.d.", "full": "Altman, D. (n.d.). Introducing xGAR: expected goals above replacement. smarterscout (web article)."},
    "guo2017": {"short": "Guo et al.", "year": "2017", "full": "Guo, C., Pleiss, G., Sun, Y. and Weinberger, K. Q. (2017). On Calibration of Modern Neural Networks. In Proceedings of the 34th International Conference on Machine Learning (ICML)."},
    "efron1979": {"short": "Efron", "year": "1979", "full": "Efron, B. (1979). Bootstrap Methods: Another Look at the Jackknife. The Annals of Statistics."},
    "staiger1997": {"short": "Staiger and Stock", "year": "1997", "full": "Staiger, D. and Stock, J. H. (1997). Instrumental Variables Regression with Weak Instruments. Econometrica."},
    "nosek2018": {"short": "Nosek et al.", "year": "2018", "full": "Nosek, B. A., Ebersole, C. R., DeHaven, A. C. and Mellor, D. T. (2018). The preregistration revolution. Proceedings of the National Academy of Sciences (PNAS)."},
    "spearman1910": {"short": "Spearman", "year": "1910", "full": "Spearman, C. (1910). Correlation calculated from faulty data. British Journal of Psychology."},
    "brown1910": {"short": "Brown", "year": "1910", "full": "Brown, W. (1910). Some experimental results in the correlation of mental abilities. British Journal of Psychology."},
    "pedregosa2011": {"short": "Pedregosa et al.", "year": "2011", "full": "Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python. Journal of Machine Learning Research."},
    "seabold2010": {"short": "Seabold and Perktold", "year": "2010", "full": "Seabold, S. and Perktold, J. (2010). statsmodels: Econometric and statistical modeling with Python. In Proceedings of the 9th Python in Science Conference."},
}
CN = "[CITATION NEEDED]"

M = lambda body: f'<math display="block" xmlns="http://www.w3.org/1998/Math/MathML">{body}</math>'  # noqa: E731


def J(P, rel):
    return lambda field, fmt=".3f", scale=1.0: P.v(rel, field, fmt, scale)


AUTHOR_LINKS = [("LinkedIn", "https://www.linkedin.com/in/ashwin-ramaseshan-a63188201/"),
                ("Sports analytics site", "https://sports-analytics-site-wine.vercel.app/")]   # v4.2: plain links; nothing is loaded from them
PROJECT_TITLE = "Matchday: Player Value and System Fit in the Premier League"          # v5
CONTACT = ("ashwin.ramases@gmail.com", "mailto:ashwin.ramases@gmail.com")              # v5: title-page contact (mailto; nothing is loaded)
SOURCE_FOOTER = ("Data: match event data from WhoScored (Opta). Estimated values: FootballTransfers. Estimated wages: Salary Sport (value date "
                 "2026-12-07). Independent analysis, not affiliated with or endorsed by any club, league or data provider.")


def front(doc, P, meta):
    """Title page: title and author, and a footer with the author's two links (provenance stays internal: build script, provenance.json,
    provenance_full.csv and its test)."""
    links_html = " · ".join(f'<a href="{u}" target="_blank" rel="noopener noreferrer">{lab}</a>' for lab, u in AUTHOR_LINKS)
    links_html += f' · Contact: <a href="{CONTACT[1]}">{CONTACT[0]}</a>'
    doc.add(t="front", html=f"""<section class="titlepage" id="front"><h1>{meta['title']}</h1>
<div class="meta subtitle">{PROJECT_TITLE}</div>
<div class="meta">{meta['author']}</div><div class="meta links">{links_html}</div><div class="meta small">{SOURCE_FOOTER}</div></section>""",
            md=(f"# {meta['title']}\n\n*{PROJECT_TITLE}*\n\n**{meta['author']}**\n\n" + " · ".join(f"[{lab}]({u})" for lab, u in AUTHOR_LINKS)
                + f" · Contact: [{CONTACT[0]}]({CONTACT[1]})\n\n{SOURCE_FOOTER}\n"),
            pdf=[meta["title"], PROJECT_TITLE, meta["author"]], pdf_links=AUTHOR_LINKS + [CONTACT], pdf_foot=SOURCE_FOOTER)


def doc_inline(doc, text):
    from core import inline
    return inline(doc, text, "html")


def abstract(doc, P):
    dv = J(P, "data_version.txt")
    R = J(P, "app/data/results.json")
    par = J(P, "data/par_v2/par_v2.json")
    n_m = dv("matches_passing_total", "int")
    ev = dv("total_events", "int")
    rm = R("movers/results/primary/rmse/M0 (kept)", ".4f")
    rb = R("movers/results/primary/rmse/B3", ".4f")
    lo = R("movers/results/primary/diff_ci95/0", ".4f")
    hi = R("movers/results/primary/diff_ci95/1", ".4f")
    nmv = R("movers/results/primary/n", "int")
    mae = par("b_team_baseline/v2/mae", ".1f")
    doc.ch("Abstract", "abstract")
    doc.add(t="p", abstract=True, text=(
        f"Does the tactical system of a football team change how much value a player adds, and can a player's performance at another club be "
        f"predicted? This report studies both questions on {n_m} verified English Premier League matches ({ev} events) from the 2024-25 and 2025-26 "
        f"seasons and the first rounds of 2026-27, using event data only. We build and validate action models (expected goals, expected pass completion "
        f"and a VAEP-style possession-value model), a team-context layer (possession phases, style descriptors and a Kalman-filtered dynamic style rating "
        f"with opponent effects), position-specific player measures with split-half reliability, and a points-above-replacement (PAR) conversion that "
        f"expresses possession value in league points. Every confirmatory claim was pre-registered with a settings hash and scored once on held-out data; "
        f"exploratory and post-hoc analyses are labelled as such. The models beat their baselines on unseen matches, and the style ratings forecast a team's "
        f"next match better than averages, but four system-fit designs (a mixed model with role-by-style interactions, a mover test, an instrumental-variable "
        f"control function and a manager-change event study) found no detectable effect of a team's system on player value. In the pre-registered mover "
        f"test (n = {nmv}) the no-system shrinkage forecast had the lowest error (RMSE {rm} against {rb} for the best baseline), but the 95% interval of the "
        f"difference [{lo}, {hi}] included zero, so the registered verdict is FAILURE. A player's playing profile after a move drifts toward the norm of "
        f"his role rather than toward the new team. Squad PAR tracks the league table: with a fringe-squad floor estimated from the data, it misses actual "
        f"points by {mae} on average. We conclude that, within the precision available from two and a half seasons of event data, quality travels and system "
        f"fit is not measurable; several confirmatory tests are registered and await fresh matches."))


def ch1(doc, P):
    Mo = J(P, "app/data/models.json")
    doc.ch("Introduction", "ch-1")
    doc.p("Clubs pay for players on the assumption that what a player did at one club predicts what he will do at the next, and coaches argue that "
          "this transfer of performance depends on whether the player fits the new team's system. "
          "Action-value frameworks rate players by summing the value of each on-ball action in context [@decroos2019]; whether such ratings "
          "carry over when a player changes club has been tested far less often [@dinsdale2022]. This report asks two questions. **RQ1:** does a player's output, measured "
          "as possession value per 90 minutes and related on-ball measures, depend on the tactical system of the team he plays for? **RQ2:** can a "
          "player's performance at another club be predicted, and if so, does knowledge of the new club's system improve the prediction?")
    doc.p("Answering either question requires three things that are not standard: an action-valuation model whose outputs are trustworthy on matches it "
          "has not seen; a quantitative, opponent-adjusted description of each team's style that is available before a match; and a testing protocol that "
          "prevents the analyst from finding the effect he is looking for by trying enough specifications. The work reported here builds all three on "
          "event data collected and verified for this project, and then confronts the two questions with four independent designs.")
    doc.sec("Contributions")
    doc.ul([
        "A verified, frozen event-data set of the Premier League with every parsed team and player statistic compared against the source page (Chapter 3).",
        "Validated action models: expected goals (xG), expected pass completion (xPass) with an explicit treatment of end-point leakage, and a VAEP-style "
        "possession-value model with rating variants that remove outcome noise from shots, restarts and penalties (Chapter 5).",
        "A team-context layer with documented possession-phase rules and a dynamic state-space style rating that separates a team's own style from the "
        "effect it induces on opponents (Chapter 6).",
        "Position-specific player measures with split-half reliability, and descriptive measures of risk, turnover danger, transitions and promising attacks "
        "ended, each with its reliability stated (Chapter 7).",
        "Four pre-registered system-fit designs, with their robustness checks and sensitivity analyses (Chapter 8).",
        "A points-above-replacement conversion with uncertainty intervals, validated against the league table, and its use for departures and "
        "shortlists (Chapter 9).",
        "A reproducible pipeline in which every number of this report is read from a saved output, with a provenance table (Appendix G)."])
    doc.sec("Summary of findings")
    rows = []
    for i, m in enumerate(P.load("app/data/models.json")["models"]):
        rows.append([Mo(f"models/{i}/name", "s"), Mo(f"models/{i}/verdict", "s"), Mo(f"models/{i}/verdict_note", "s")])
    doc.table("findings", "Recorded verdicts of every model and test, as written to app/data/models.json by the pipeline. Verdict wording is the "
              "registered one: SUCCESS, FAILURE, NOT TESTABLE, EXPLORATORY or DESCRIPTIVE.", ["Model or test", "Verdict", "Note"], rows)
    doc.p("[[tab:findings]] lists the verdicts. In short, the measurement models pass their tests (xG, xPass, possession value and the style ratings are "
          "SUCCESS); every design aimed at RQ1 returns FAILURE or NOT TESTABLE; and for RQ2 the best forecast of a mover's value is his own record shrunk "
          "toward the norm of his role, which had the lowest error of every method but not by a margin the registered test could distinguish from zero. "
          "The two system-fit v3 hypotheses were SUCCESS on a previously used sample, but exploratory robustness checks attribute both to effects that do "
          "not involve the new team (Section 8.4).")
    doc.sec("Structure of the report")
    doc.p("Chapter 2 reviews related work. Chapter 3 describes the data and Chapter 4 the general methodology. Chapters 5 to 7 present the action models, "
          "the team-context layer and the player measures. Chapter 8 reports the system-fit designs and Chapter 9 the conversion to league points. "
          "Chapter 10 reports game state and team style. Chapter 11 covers finishing, pressure, set pieces and tactic fit. Chapter 12 discusses validity and limitations and Chapter 13 concludes. The appendices list every pre-registration, the commit history, "
          "full tables, reproduction steps, a glossary and the provenance of every number.")


def ch2(doc, P):
    doc.ch("Related work", "ch-2")
    doc.sec("Possession value and action valuation")
    doc.p("Valuing individual actions by their effect on the probability of scoring and conceding was formalised in the VAEP framework [@decroos2019], "
          "which labels each action by whether its team scores or concedes within the next actions and values the action as the change in these "
          "probabilities. Expected possession value models extend the idea with spatio-temporal tracking data and a decomposition of the possession into "
          "pass, drive and shot options [@fernandez2021]. Without tracking data, as here, only the VAEP family is available; our possession-value model "
          "follows it closely (Section 5.3).")
    doc.sec("Expected goals and expected threat")
    doc.p("Expected-goals (xG) models estimate the probability that a shot is scored from features known before the shot. Expected threat (xT) values "
          "ball locations by the probability that possession from there leads to a goal, computed on a grid by value iteration over observed moves and "
          "shots [@singh2018]. We use xG as an input to possession value and xT as a baseline for it. Modern xG models are probabilistic classifiers "
          "of shot outcomes trained on features such as shot location, body part and game situation [@robberechts2020; @decroos2019].")
    doc.sec("Team style and dynamic ratings")
    doc.p("Dynamic models of team strength treat a team's attacking and defensive abilities as latent states that evolve over time. Dixon and Coles "
          "[@dixon1997] model scores with team-specific parameters down-weighted by age; Koopman and Lit [@koopman2015] use a dynamic bivariate Poisson "
          "model whose states follow random walks and are estimated by Kalman-type filtering [@kalman1960]. Our style ratings transfer this state-space "
          "machinery from strength to style: each team has a latent own-style state and a latent state for the effect it induces on opponents (Section 6.2).")
    doc.sec("Player value above replacement")
    doc.p("Expressing a player's contribution as wins or points above a replacement-level player is established in other sports: nflWAR estimates "
          "wins above replacement for American football from play-level expected points [@yurko2019]. In football, expected goals above replacement has "
          "been proposed [@altman], positional value has been quantified with a Skellam regression of goal difference on positional ratings "
          "[@pelechrinis2018], and a factor model separates player skill from team effects [@andorra2024]. Our PAR conversion (Chapter 9) follows the "
          "replacement-level logic of these works but estimates the goal-to-points and value-to-goals exchange rates from the league table.")
    doc.sec("Transfer and performance prediction")
    doc.p("Predicting how a player performs after a transfer is a natural use of player ratings, and the claim that team context changes player "
          "output motivates factor models that separate the two [@andorra2024]. Published forecasts of how a player will perform after a transfer "
          "are few; [@@dinsdale2022] is the closest earlier work, using a personalised neural network to simulate a player's output at any chosen "
          "club. Our mover test (Section 8.2) is a pre-registered out-of-sample evaluation of exactly this task.")
    doc.sec("Calibration, resampling and instruments")
    doc.p("We report expected calibration error (ECE) alongside log loss because modern classifiers can rank well while being miscalibrated "
          "[@guo2017]. Uncertainty is quantified with the bootstrap [@efron1979], resampling matches rather than events to respect within-match "
          "dependence. The instrumental-variable design of Section 8.3 is judged by first-stage strength because weak instruments bias two-stage estimates "
          "toward ordinary least squares and invalidate conventional inference [@staiger1997].")
    doc.sec("Pre-registration and reliability")
    doc.p("Pre-registration, writing down hypotheses, data and analysis before seeing outcomes, separates confirmatory from exploratory research "
          "[@nosek2018]. We register every confirmatory test with a hash of its settings file, run it once and record the result even when it fails. "
          "Reliability of player measures is estimated by split-half correlation between odd and even matches, stepped up to the full season with the "
          "Spearman-Brown formula [@spearman1910; @brown1910]. The models are fitted with scikit-learn [@pedregosa2011] and statsmodels [@seabold2010].")


def ch3(doc, P):
    dv = J(P, "data_version.txt")
    Q = "data/checks/qa_summary.csv"
    doc.ch("Data", "ch-3")
    doc.sec("Source and collection")
    doc.p("The data are the match-centre pages of a public football statistics website (WhoScored), which embed each match's event stream with "
          "coordinates and qualifiers. Pages were saved manually by the project owner from a normal browser session and parsed offline; no access "
          "control, rate limit or other protection was bypassed, and the collection tool's rules (one request at a time, cache every response, stop on "
          "any block) are recorded in the repository README. The project owner reports holding written research permission from the data owner for "
          "private research; the pages, and any derived data that would substitute for them, are not redistributed (Section 3.6).")
    doc.p(f"The frozen data version {dv('version', 's')} contains {dv('matches_passing_total', 'int')} matches that passed every check: "
          f"{P.rx('data_version.txt', 'matches (passing / quarantined / error)/2024-25', r'^(\d+)')} in 2024-25, "
          f"{P.rx('data_version.txt', 'matches (passing / quarantined / error)/2025-26', r'^(\d+)')} in 2025-26 and "
          f"{P.rx('data_version.txt', 'matches (passing / quarantined / error)/2026-27', r'^(\d+)')} in 2026-27, with {dv('total_events', 'int')} events "
          f"from {dv('raw_files', 'int')} raw files. Pages saved twice or superseded were set aside, not deleted ({dv('pages_set_aside', 's')}).")
    doc.sec("Parsing")
    doc.p("Each page is parsed into an events table (one row per event, with team, player, minute and second, period, type, outcome, qualifiers and "
          "start and end coordinates), a lineups table and a match table. Coordinates are converted from the source's percentage scale to metres on a "
          "standard pitch, with each team attacking left to right. Event identifiers are made unique by match, team and team event number.")
    doc.sec("Verification")
    rows = []
    for s in ("2024-25", "2025-26", "2026-27"):
        rows.append([s, P.rx(Q, f"note@season={s}&check_id=27", r"(\d+) matches pass"), P.rx(Q, f"note@season={s}&check_id=27", r"([\d,]+) comparisons"),
                     P.rx(Q, f"note@season={s}&check_id=27", r"comparisons \(([\d,]+) team"), P.rx(Q, f"note@season={s}&check_id=27", r"team, ([\d,]+) player"),
                     P.rx(Q, f"note@season={s}&check_id=27", r"verified stats; (\d+) mismatches")])
    doc.table("verification", "Verification of parsed statistics against the totals printed on each match page (QA check 27). Every team and "
              "player statistic of the verified list (passes, shots, tackles attempted, touches, interceptions, clearances, fouls, offsides, dribbles "
              "attempted, aerial duels and aerial duels won) is recomputed from the events and compared with the page.",
              ["Season", "Matches passing", "Comparisons", "Team", "Player", "Mismatches"], rows)
    doc.p("[[tab:verification]] summarises the comparison. A match is quarantined if any verified statistic disagrees; none did. A further thirty "
          "checks cover file integrity, competition and season labels, fixtures per team and round, scores against goal events, line-ups, cards, "
          "periods, coordinates, pass lengths, shot locations and player identities; their results are in data/checks/qa_summary.csv and the accepted "
          "exceptions (for example cards without a recipient in the source) in data/checks/accepted_issues.csv. [[fig:verif]] shows the comparison "
          "counts by statistic.")
    doc.fig("verif", "reports/visuals/data/verification_summary.png",
            "Verification: comparisons and mismatches per season and statistic, at team and player level. Data: QA check outputs for the frozen data version.")
    doc.sec("League-table check")
    doc.p(f"The final tables of the two completed seasons were recomputed from the verified match scores (three points for a win, one for a draw). "
          f"In 2024-25 the table sums to {P.rx(Q, 'note@season=2024-25&check_id=28', r'Total points (\d+)')} points from "
          f"{P.rx(Q, 'note@season=2024-25&check_id=28', r'wins (\d+)')} wins and {P.rx(Q, 'note@season=2024-25&check_id=28', r'draws (\d+)')} draws; in "
          f"2025-26 to {P.rx(Q, 'note@season=2025-26&check_id=28', r'Total points (\d+)')} points from "
          f"{P.rx(Q, 'note@season=2025-26&check_id=28', r'wins (\d+)')} wins and {P.rx(Q, 'note@season=2025-26&check_id=28', r'draws (\d+)')} draws. "
          f"Every team plays every other twice and the fixture checks pass ([[fig:table]]). The tables were not compared with an outside source.")
    doc.fig("table", "reports/visuals/data/league_table_2025-26.png",
            "League table 2025-26 computed from the verified match results (points, goal difference, goals). Data: match table of the frozen data version.")
    doc.sec("The freeze, seasons and splits")
    xp = J(P, "config/xg_preregistration.json")
    doc.p(f"The data were frozen on {dv('date', 's')} with a manifest hash ({dv('manifest_sha256', 'sha12')}…) and a hash of the raw files "
          f"({dv('raw_hashes_sha256', 'sha12')}…); src/data_version.py refuses to regenerate the record if the manifest changes. Three splits are used "
          f"throughout. The **development** seasons are 2024-25 and 2025-26: every choice of features, models, thresholds and rules is made on them, "
          f"with cross-validation. The **test** season is 2026-27 rounds {xp('data_at_registration/rounds_saved', 's')}, saved before any model existed "
          f"and scored once per model with a guard against rescoring. **Fresh data** are 2026-27 matches from the next round onwards: none had been saved "
          f"when the confirmatory tests were registered ({xp('data_at_registration/matches_from_round_11_saved', 'int')} at registration), and the "
          f"registered tests run once when enough such matches exist (Chapter 13).")
    doc.sec("Data rights and publication")
    doc.p("The source's terms restrict reuse of its data. The repository therefore ignores data/ in version control, the app binds to the local "
          "machine only, and this report publishes aggregate model results, not the event data. A public version of this work would need either a "
          "licence for the event data or a re-run on an openly licensed data set; the methods do not depend on the source.")


def ch4(doc, P):
    xd = J(P, "data/model/dev_results.json")
    td = J(P, "config/turnover_danger.json")
    lpo = J(P, "data/system_fit/lpo_summary.json")
    doc.ch("General methodology", "ch-4")
    doc.sec("Match-grouped cross-validation and fixed seeds")
    doc.p(f"All model selection uses five-fold cross-validation on the development seasons with folds formed by match, so that no match contributes "
          f"to both training and validation. The folds are generated once by xg_model.make_folds with seed {xd('seed', 'd')} and reused by every later "
          f"model, so comparisons between models are paired by fold. For xG, the development set has {xd('n_dev_shots', 'int')} non-penalty shots in "
          f"{xd('n_dev_matches', 'int')} matches. Seeds for inner splits, boosting and bootstraps are fixed per model and stored in its settings file.")
    doc.sec("The keep rule and the ECE tolerance")
    doc.p("Probabilistic models are compared by log loss and expected calibration error. For a binary outcome with predictions p and outcomes o, the "
          "log loss is the mean negative log-likelihood and the ECE uses ten equal-width probability bins:")
    doc.eq("ece", M('<mi>ECE</mi><mo>=</mo><munderover><mo>∑</mo><mrow><mi>b</mi><mo>=</mo><mn>1</mn></mrow><mi>B</mi></munderover>'
                    '<mfrac><msub><mi>n</mi><mi>b</mi></msub><mi>n</mi></mfrac><mo>|</mo><msub><mover><mi>o</mi><mo>¯</mo></mover><mi>b</mi></msub>'
                    '<mo>−</mo><msub><mover><mi>p</mi><mo>¯</mo></mover><mi>b</mi></msub><mo>|</mo>'),
           r"\mathrm{ECE}=\sum_{b=1}^{B}\frac{n_b}{n}\,\lvert \bar o_b-\bar p_b\rvert",
           "ECE = sum_b (n_b / n) |mean outcome_b - mean prediction_b|")
    doc.p(f"where n_b is the number of predictions in bin b, and ō_b and p̄_b are the mean outcome and mean prediction in that bin ([[eq:ece]]). After "
          f"xG v1 kept a feature group only if it reduced the mean log loss by a fixed percentage, a rule that rewards the size of an average gain rather "
          f"than its consistency, every later model used the **keep rule**: a candidate is kept only if it beats the incumbent in all five folds and its "
          f"pooled ECE is no more than a tolerance above the incumbent's. The rule as registered for turnover danger reads: "
          f"“{td('registration/keep_rule/binary', 's')}”. Where a rule is ambiguous about “no worse” calibration, the clarification that was applied is "
          f"stated with the result (Section 5.2).")
    doc.sec("One-time test guards")
    doc.p("Test-season scoring is performed by a dedicated stage that writes a file containing the settings hash and the time of scoring, and refuses "
          "to run if that file exists. When a stage crashed after scoring but before saving metrics (xPass v1), the metrics were recomputed once from "
          "the saved predictions, and the recomputation is recorded with the original hash (Section 5.2). Where a season had already been scored for an "
          "earlier version, later results on it are labelled as a second look rather than a clean test.")
    doc.sec("Pre-registration, settings hashes and amendments")
    doc.p("Every confirmatory test is written to a configuration file before the data it uses are touched, committed on its own, and identified by the "
          "sha256 of that file. The analysis code verifies the hash before running. Amendments are new files or new commits that state what changed, why, "
          "and that no outcome had been seen; Appendix A lists every registration and amendment with its hash, commit, date and verdict. A test's verdict "
          "is one of SUCCESS, FAILURE or NOT TESTABLE; analyses that were not registered are labelled EXPLORATORY, and summaries that test nothing are "
          "DESCRIPTIVE [@nosek2018].")
    doc.sec("Bootstrap intervals")
    doc.p("Intervals are percentile intervals from a non-parametric bootstrap [@efron1979] in which matches, not events or actions, are resampled, so "
          "that dependence within a match is preserved. Model-based intervals for player values refit the model on resampled development matches. For "
          "differences between methods evaluated on the same units (for example forecast errors of movers) the bootstrap resamples units and recomputes "
          "the difference, giving a paired interval.")
    doc.sec("Leave-player-out context")
    doc.p(f"When team style is used to explain a player's output, the team's style in that match includes the player's own actions. To avoid this "
          f"mechanical dependence, style axes are recomputed with the player's own events removed (leave-player-out). Across "
          f"{lpo('n_player_matches', 'int')} player-matches the in-match axis values changed by a mean absolute "
          f"{lpo('team_match_axis_mean_abs_change/axis1', '.3f')} on axis 1 (standard deviation {lpo('team_match_axis_sd/axis1', '.3f')}), and pre-match "
          f"ratings by {lpo('prematch_rating_mean_abs_change/axis1', '.3f')}.")
    doc.sec("Split-half reliability")
    doc.p("Reliability of a player measure is estimated by splitting each player-season's matches into odd and even halves in date order, computing the "
          "measure on each half, and correlating the halves across players; the bootstrap gives a 90% interval. The half-season correlation r is stepped "
          "up to the full season with the Spearman-Brown formula [@spearman1910; @brown1910]:")
    doc.eq("sb", M('<msub><mi>ρ</mi><mi>SB</mi></msub><mo>=</mo><mfrac><mrow><mn>2</mn><mi>r</mi></mrow><mrow><mn>1</mn><mo>+</mo><mi>r</mi></mrow></mfrac>'),
           r"\rho_{SB}=\frac{2r}{1+r}", "rho_SB = 2 r / (1 + r)")
    doc.p(f"Measures with a reliability below {P.v('config/app_v3.json', 'scout_view/hide_reliability_below', '.1f')} are labelled low and hidden "
          f"from the plain-language view of the app ([[eq:sb]]).")
    doc.sec("The Scout/Analyst consistency test")
    doc.p("The app presents every result twice: as a plain sentence for scouts and as exact numbers for analysts. Each plain sentence is generated "
          "from numbers with written rules (config/app_v3.json), and returned together with those numbers; an automated test re-derives every word "
          "that depends on a number (for example “clearly worth it”, “very different”, “likely between X and Y”) and fails if a sentence contradicts its "
          "numbers. The test found one such contradiction in an earlier finding sentence, which was corrected (Section 7.5).")
