"""Report content, part 3: chapters 10-11, references, appendices A-F (G, the provenance table, is added by build_report.py)."""
import importlib.metadata as md
import platform
import subprocess

from content1 import CN, J

REG_FILES = [  # (file, what it registers, verdict source: (models.json id) or fixed source field)
    ("config/xg_preregistration.json", "xG v1.2 against a Platt-calibrated challenger (fresh data)", ("pending", "xG")),
    ("config/xpass_v2_preregistration.json", "xPass v1 against the path (b) challenger (fresh data), with amendments 1 and 2", ("pending", "xPass")),
    ("config/system_fit_preregistration.json", "System fit v1 and the mover test (amendment 1: screened features inside)", ("model", "sf_v1")),
    ("config/system_fit_v2_preregistration.json", "System fit v2: IV control function and manager-change event study", ("model", "sf_v2_iv")),
    ("config/system_fit_v3_preregistration.json", "System fit v3: H-A and H-B, confirmatory H-A/H-B/H-C/H-D on fresh data (amendments 2, 3)", ("model", "sf_v3_a")),
    ("config/position_models_preregistration.json", "xDuel and PSxG v1", ("file", "data/positions/cv_results.json", "results/PSxG/kept")),
    ("config/position_models_v2_preregistration.json", "xDuel and PSxG v2 (calibrated), test on fresh data", ("file", "data/positions_v2/cv_results.json", "results/PSxG_v2/status")),
    ("config/turnover_danger.json", "Turnover danger: expected opponent danger after a turnover", ("file", "data/turnover_danger/cv_decision.json", "note")),
    ("config/par_diamonds.json", "PAR, club data and diamonds", ("fixed", "DESCRIPTIVE (validation results reported)")),
    ("config/par_diamonds_amendment1.json", "Amendment 1: k with an intercept", ("fixed", "DESCRIPTIVE (labelled amendment)")),
    ("config/par_v2_transitions.json", "PAR v2 fixes, transitions and promising attacks ended", ("fixed", "DESCRIPTIVE")),
]


def git(*args):
    return subprocess.run(["git", *args], capture_output=True, text=True, encoding="utf-8").stdout.strip()


def ch10(doc, P):
    R = J(P, "app/data/results.json")
    doc.ch("Discussion", "ch-10")
    doc.sec("What can and cannot be claimed")
    doc.p("The measurement models (xG, xPass, possession value, style ratings) were tested once on matches they had not seen and beat their baselines; "
          "claims that rest on them, such as player values, PAR and the description of team styles, are supported within the stated intervals. "
          "The central substantive claim is negative: four designs with different identifying assumptions found no detectable effect of a team's "
          "system on how much value a player adds. This is evidence of absence only to the extent of the designs' power. The mover test in particular "
          f"had n = {R('movers/results/primary/n', 'd')} and, by the post-hoc calculation of Section 8.2, would have needed considerably more movers to "
          "detect the difference it observed. What can be claimed is that any system effect on value is small relative to player quality and to the "
          "noise of a season's data; what cannot be claimed is that it is zero.")
    doc.sec("Threats to validity")
    doc.ul([
        "**No off-ball information.** Event data record on-ball actions; positioning, runs and pressing without the ball are invisible. Style axes and "
        "possession value capture only their on-ball consequences, which biases any system effect that works through off-ball behaviour toward zero.",
        "**Sample sizes.** Movers, manager changes and team-seasons are few; intervals are correspondingly wide, and the instrumental-variable design "
        "was not testable because its instruments were weak.",
        "**Multiple testing.** Many outcomes, axes and roles were examined. Registered primary outcomes limit the problem for confirmatory claims; "
        "secondary and exploratory results (for example the single event-study estimate outside its placebo range) are not corrected and should be "
        "read as such.",
        "**Post-hoc analyses.** The robustness checks of v3, the pv-v1.2 sensitivity re-runs, the PAR amendment and the power analysis were defined "
        "after outcomes were known. Each is labelled EXPLORATORY or as an amendment, the registered results are reported unchanged, and the hypotheses "
        "they suggest are registered for fresh data.",
        "**Reused test season.** 2026-27's first rounds were scored for more than one version of some models; later results on them are labelled as "
        "second looks, and clean tests are registered on later rounds.",
        "**Measurement choices.** Possession value assigns large defensive credit to restarts and penalties; the rating variants remove the most "
        "visible artefacts, and the system-fit conclusions were re-checked on the latest variant (Section 8.5).",
        "**Overall rating (OVR).** OVR is a descriptive rating whose weights are a design choice; amendment 1 (context-free defending measures) "
        "is post-hoc and was adopted per position by a rule fixed before it was computed. Goalkeepers: shot-stopping isn't included, because "
        "over one season differences between keepers are smaller than the noise; the rating covers distribution, claiming and errors. Strikers: "
        f"the striker rating tracks overall value only loosely (rank correlation with PAR per 90 "
        f"{P.v('data/ovr_v2_amend1/checks.json', 'decision/6/par_corr_final', '.2f')}); use it alongside npxG and points above replacement."])
    doc.sec("Ethics and data rights")
    day = P.rx("docs/data_terms.json", "whoscored_terms/checked", r"^(\d+) ", fmt="d")   # v5: the terms check date (docs/data_terms.json)
    doc.p("The data concern identifiable professional players' public on-field actions. Results are presented as estimates with uncertainty, and "
          "low-reliability measures are hidden from the plain-language view, to reduce the risk of over-interpreting noise about individuals. The data "
          "were collected without bypassing any protection and are not redistributed; publication of player-level outputs requires the data owner's "
          f"permission. The event data are subject to WhoScored's Terms of Use (WhoScored's Terms of Use, available on whoscored.com, checked {day} "
          "December 2026); value and wage estimates are subject to the "
          "terms of FootballTransfers and Salary Sport.")


def ch11(doc, P):
    Mo = J(P, "app/data/models.json")
    doc.ch("Conclusion and future work", "ch-11")
    doc.p("Within two and a half seasons of verified event data, player quality, measured as possession value, travels between clubs, and no design "
          "detected an effect of the team's system on it. The best forecast for a signing is his own record shrunk toward his role's norm; his playing "
          "profile drifts toward that norm too. These conclusions are provisional in a precise sense: several confirmatory tests are registered and "
          "will run once on matches that did not exist when they were written ([[tab:pending]]).")
    rows = []
    for i, _ in enumerate(P.load("app/data/models.json")["pending"]):
        rows.append([Mo(f"pending/{i}/test", "s"), Mo(f"pending/{i}/registered_in", "s"), Mo(f"pending/{i}/gate", "s"), Mo(f"pending/{i}/hash", "sha12")])
    doc.table("pending", "Tests awaiting fresh data: what each tests, where it is registered, when it runs, and the first twelve hexadecimal digits of "
              "its registration hash.", ["Test", "Registered in", "Gate", "Hash"], rows)
    doc.p("Future work follows from the limitations. More seasons would raise the number of movers and manager changes, the binding constraint on "
          "power. Tracking data would make off-ball behaviour, and therefore most of what coaches mean by a system, observable. Finer roles, estimated "
          "within position groups, would sharpen both the forecasts and the mismatch measures. Goalkeeper credit needs a dedicated treatment: possession "
          "value rewards restarts, and shot-stopping is noisy over a single season.")


def references(doc):
    doc.ch("References", "references")
    doc.add(t="refs")


def appendices(doc, P, meta):
    Mo = J(P, "app/data/models.json")
    mods = {m["id"]: i for i, m in enumerate(P.load("app/data/models.json")["models"])}
    pend = P.load("app/data/models.json")["pending"]
    # A
    doc.ch("Pre-registrations and amendments", "app-a", appendix=True)
    rows = []
    for f, what, vs in REG_FILES:
        first = git("log", "--diff-filter=A", "--format=%h %ad", "--date=short", "--", f).splitlines()
        h, dte = (first[-1].split() if first else ["(uncommitted)", ""])
        if vs[0] == "model":
            verdict = Mo(f"models/{mods[vs[1]]}/verdict", "s")
        elif vs[0] == "pending":
            i = next(i for i, p in enumerate(pend) if vs[1] in p["test"] or vs[1] in p["registered_in"])
            verdict = "PENDING · " + str(Mo(f"pending/{i}/gate", "s"))
        elif vs[0] == "file":
            verdict = P.v(vs[1], vs[2], "s")
        else:
            verdict = vs[1]
        rows.append([f, what, P.sha(f), P.git(f"first commit of {f}", h), P.git(f"date of first commit of {f}", dte), verdict])
    doc.table("prereg", "Every registration and amendment file: what it registers, its current sha256 (first twelve digits), the commit that first "
              "added it and that commit's date, and the recorded verdict or status. Amendments inside a file are dated in the file.",
              ["File", "Registers", "sha256", "Commit", "Date", "Verdict / status"], rows)
    doc.p("[[tab:prereg]] lists the registrations. System-fit amendments 2 and 3 are separate commits on the v3 registration (Appendix B).")
    # B
    doc.ch("Commit log", "app-b", appendix=True)
    log = git("log", "--reverse", "--format=%h|%ad|%s", "--date=short").splitlines()
    rows = [[P.git(f"commit {i}", c.split("|")[0]), P.git(f"date of commit {i}", c.split("|")[1]), P.git(f"subject of commit {i}", c.split("|", 2)[2])]
            for i, c in enumerate(log)]
    doc.table("commits", "Repository commit log, oldest first (hash, date, subject).", ["Commit", "Date", "Subject"], rows)
    doc.p("[[tab:commits]] is generated from the repository at build time.")
    # C
    doc.ch("Full results tables", "app-c", appendix=True)
    cal = P.load("data/model/xg_v1.2/final_results.json")["calibration_dev"]
    C = J(P, "data/model/xg_v1.2/final_results.json")
    rows = [[C(f"calibration_dev/{i}/index", "s"), C(f"calibration_dev/{i}/n", "int"), C(f"calibration_dev/{i}/observed", ".3f"), C(f"calibration_dev/{i}/predicted", ".3f")]
            for i in range(len(cal))]
    doc.table("cal_full", "xG (current model) calibration on development data, ten equal-width bins.", ["Bin", "Shots", "Observed", "Predicted"], rows)
    R = J(P, "app/data/results.json")
    tr = P.load("app/data/results.json")["style"]["test_rmse"]
    rows = [[R(f"style/test_rmse/{i}/metric", "s")] + [R(f"style/test_rmse/{i}/{c}", ".3f") for c in ("filter", "no_opponent", "no_game_state", "season_mean", "last5_mean", "league_mean")]
            for i in range(len(tr))]
    doc.table("style_full", "Style ratings, test season: one-step-ahead RMSE for every metric and baseline.",
              ["Metric", "Filter", "No opponent", "No game state", "Season mean", "Last five", "League mean"], rows)
    sec = P.load("app/data/results.json")["movers"]["results"]["secondary"]
    rows = []
    for y, d in sec.items():
        for w in d:
            rows.append([y, w, R(f"movers/results/secondary/{y}/{w}/n", "d")] + [R(f"movers/results/secondary/{y}/{w}/rmse/{m}", ".4f")
                                                                                   if m in d[w]["rmse"] else "" for m in ("M0 (kept)", "B1", "B2", "B3")])
    doc.table("movers_full", "Mover test, every secondary outcome and window: RMSE of the kept model and the baselines.", ["Outcome", "Window", "n", "M0 (kept)", "B1", "B2", "B3"], rows)
    doc.p("[[tab:cal_full]], [[tab:style_full]] and [[tab:movers_full]] give the full versions of results summarised in the chapters.")
    # D
    doc.ch("Reproducibility", "app-d", appendix=True)
    pk = ["pandas", "numpy", "scikit-learn", "statsmodels", "scipy", "pyarrow", "fastapi", "uvicorn", "matplotlib", "reportlab", "playwright", "Pillow"]
    rows = [["Python", P.git("python version (platform.python_version)", platform.python_version())]]
    for p in pk:
        try:
            rows.append([p, P.git(f"version of {p} (importlib.metadata)", md.version(p))])
        except md.PackageNotFoundError:
            pass
    rows.append(["Operating system", P.git("platform.platform()", platform.platform())])
    doc.table("env", "Software environment at build time (read from the running interpreter).", ["Component", "Version"], rows)
    doc.p("[[tab:env]] lists the environment. Every output is rebuilt by the stage commands documented in each module's docstring, for example "
          "`python src/xg_model.py dev` then `final`, `python src/par.py`, `python src/par_v2.py par`, `python src/transitions.py build cv units variance` "
          "and `python src/promising.py build choose cv players`; the app data by `python app/build_data.py`, `app/build_data_v2.py` and "
          "`app/build_data_v3.py export`; this report by `python src/report/build_report.py`. Test-season stages refuse to run a second time, and "
          "fresh-data tests refuse to run before their gate. Settings hashes are verified before each stage, and frozen-file snapshots "
          "(data/*/prior_file_hashes.json) are checked by the test suite.")
    # E
    doc.ch("Glossary", "app-e", appendix=True)
    doc.ul(["**AUC**: area under the ROC curve; the probability that a random positive is ranked above a random negative.",
            "**Brier score**: mean squared difference between predicted probability and outcome.",
            "**ECE**: expected calibration error ([[eq:ece]]).",
            "**Keep rule**: a candidate model is kept only if it beats the incumbent in every fold and does not worsen calibration beyond a tolerance.",
            "**npxG**: non-penalty expected goals. **xGD**: expected goal difference.",
            "**PAR / PAA**: points above replacement / above average ([[eq:par]]).",
            "**PCOE**: pass completion over expected, per 100 passes.",
            "**Possession value (VAEP)**: change in the probabilities of scoring and conceding caused by an action ([[eq:vaep]]).",
            "**Replacement level**: the value per 90 of fringe players of a position group.",
            "**Role**: a cluster of player-seasons by zone profiles of on-ball and defensive actions.",
            "**Spearman-Brown**: step-up of a half-length reliability to full length ([[eq:sb]]).",
            "**Style axes**: factor scores summarising team style descriptors; **style ratings**: their filtered pre-match states ([[eq:state]]).",
            "**Verdicts**: SUCCESS, FAILURE, NOT TESTABLE (registered tests); EXPLORATORY (not registered); DESCRIPTIVE (no test)."])
    # v5: the "Tools and assistance" appendix is removed
