"""Model Results page v3.2 (/models): summary table, one technical card per model, "How we test" and a glossary
-> app/content/model_results_v32.json.

    python src/model_results_v32.py

Same rule as v3.1: every number is read from a saved output through the report's provenance reader (src/report/core.py Prov);
the file stores each number's source, field and format, and tests/test_app_v32.py re-reads them. No result is typed here.
Analyst text is small HTML (sub/sup, em, strong, code) written by this script; names read from data are escaped.
"""
import html
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "report"))
sys.path.insert(0, str(ROOT / "src"))
from core import Prov  # noqa: E402
from model_results import NOUN, UM, example  # noqa: E402  (v3.1 helpers)

OUT = ROOT / "app" / "content" / "model_results_v32.json"
VERDICTS = ("Passed", "Failed", "Not testable", "Exploratory", "Pending")
HELD = "Held-out 2026-27 rounds 1–10 (scored once)"
CV5 = "Match-grouped 5-fold cross-validation"
EXPL = "Exploratory (no pre-registered pass mark)"
REL = "data/positions/relevance_reliability.csv"
FORMATION_GAPS = ("Six clubs are excluded for formation gaps (Crystal Palace, Leeds, Nottingham Forest: no winger; Hull, Ipswich, Newcastle: "
                  "no attacking midfielder).")


STATE_W = {"leading": "winning", "trailing": "losing"}


def t(n):
    return html.escape(str(n.text), quote=False)


def bar(label, n, model=False):
    return {"label": label, "value": float(n.value), "text": n.text, "model": model, "id": n.id}


class Card:
    def __init__(self, cid, title, report, verdict, verdict_line):
        assert verdict in VERDICTS, verdict
        self.d = {"id": cid, "title": title, "report_href": f"/report#{report}", "card_href": f"/models#m-{cid}", "verdict": verdict,
                  "verdict_line": verdict_line, "summary": {}, "what": {}, "how": "", "why": "", "results": {}, "players": {}, "limits": {}}

    def summary(self, measures, method, data, metric, validation):
        self.d["summary"] = {"measures": measures, "method": method, "data": data, "metric": metric, "validation": validation,
                             "verdict": self.d["verdict"]}
        return self

    def what(self, scout, analyst):
        self.d["what"] = {"scout": scout, "analyst": analyst}
        return self

    def how(self, text, formula=None):
        self.d["how"] = text
        self.d["formula"] = formula
        return self

    def why(self, text):
        self.d["why"] = text
        return self

    def results(self, text, metrics, chart=None):
        self.d["results"] = {"text": text, "metrics": metrics, "chart": chart}
        return self

    def players(self, scout, analyst, read, not_say):
        self.d["players"] = {"scout": scout, "analyst": analyst, "read": read, "not_say": not_say}
        return self

    def limits(self, text, pending=(), amendments=()):
        self.d["limits"] = {"text": text, "pending": list(pending), "amendments": list(amendments)}
        return self


METRIC_DEFS = {
    "log loss": "how wrong the predicted chances were, punishing confident mistakes; lower is better",
    "AUC": "how well events are ranked above non-events; 0.5 = guessing, 1 = perfect",
    "ECE": "expected calibration error: the average gap between predicted and observed rates; close to 0 is good",
    "RMSE": "root mean squared error: typical error size, big errors count more; lower is better",
    "MAE": "mean absolute error: typical error size; lower is better",
    "Spearman": "rank correlation: do two measures order players the same way; 1 = identical order",
    "reliability": "split-half reliability stepped up by Spearman–Brown: does a measure repeat; 0.4+ usable, 0.7+ reliable",
    "ARI": "adjusted Rand index: how similar two clusterings are; 1 = identical, 0 = chance",
    "first-stage F": "strength of an instrument; below about 10 the instrument is weak",
    "r": "Pearson correlation between two sets of numbers; 1 = perfect straight-line agreement",
}


def m(*keys):
    return [{"name": k, "definition": METRIC_DEFS[k]} for k in keys]


def build():
    P = Prov()
    v = P.v
    M = "app/data/models.json"
    mods = {x["id"]: i for i, x in enumerate(P.load(M)["models"])}
    mv = lambda mid, f, fmt=".3f": v(M, f"models/{mods[mid]}/{f}", fmt)  # noqa: E731
    FR, XR, PT = "data/model/final_results.json", "data/model/xpass_v1/final_results.json", "data/model/pv_v1/test_scored.json"
    CVR, A2, MJ = "data/positions_v2/cv_results.json", "app/data/club_value/amendment2/value.json", "app/data/club_value/minutes.json"
    PV2, SP, TD = "data/par_v2/par_v2.json", "data/positions/story_picks.json", "data/turnover_danger/cv_decision.json"
    PC, TS, RS = "data/promising/cv_decision.json", "data/transitions/summary.json", "data/positions/summary.json"
    CV, BG, K = "app/data/club_value/amendment2/club_value.parquet", "app/data/market/bargains.json", "data/roles/k_table.csv"
    nmov = v(A2, "mover_check/n", "int")
    cards = []
    POSTHOC = "post-hoc (made after seeing results; labelled in the report)"

    # ------------------------------------------------------------------------------------------ 1 xG
    c = Card("xg", "Expected goals (xG)", "xg", "Passed", "")
    ll, bl, auc = v(FR, "test/main/log_loss", ".3f"), v(FR, "test/distance_angle/log_loss", ".3f"), v(FR, "test/main/auc", ".2f")
    ece, mean_ll = v(FR, "test/main/ece", ".4f"), v(FR, "test/mean/log_loss", ".3f")
    nshot, goals, xs = v(FR, "test/n_shots", ",.0f"), v(FR, "test/goals", "int"), v(FR, "test/xg_sum", ".1f")
    ndev = v("data/model/xg_v1.2/dev_results.json", "n_dev_shots", ",.0f")
    c.d["verdict_line"] = "Passed: on matches it never saw it predicted goals better than a distance-and-angle model."
    xcur = v("config/xg_model.json", "current", "s")
    c.summary("Chance a non-penalty shot is scored", f"Logistic regression with splines (tested: xg-v1; current: {t(xcur)}, its own test pending)",
              f"{t(ndev)} development shots (2024-25, 2025-26); {t(nshot)} test shots", f"Log loss {t(ll)} vs {t(bl)} (distance + angle)", HELD)
    e1, e2 = example(P, "npxg_p90", "ST"), example(P, "npxg_p90", "W")
    c.what("The chance that a shot is scored, judged from where and how it was taken, before anyone sees whether it went in. Units: goals "
           "(0 to 1 per shot); a player's xG is the sum over his shots.",
           "Target: goal (1) or not (0) for every non-penalty shot. Output: P(goal | shot features) in [0, 1]; summed per player, team or match. "
           "Penalties get a flat rate instead.")
    c.how(f"Logistic regression. Distance and visible angle enter through natural cubic splines; body part, situation, assist type, how the ball "
          f"was won and the shot zone are categories; possession length, passes, progress in the last 10 seconds and recent pressure are numbers; "
          f"eleven flags describe the previous action (cross, regain, set-piece pass, take-on and so on). Training data: {t(ndev)} shots from "
          f"2024-25 and 2025-26. Leakage prevention: features only describe the moment of the shot and before it (never who shot, the outcome or "
          f"anything after); folds and the test split are whole matches, so two shots of one attack never sit on both sides; the 2026-27 test "
          f"matches were scored once, after the model was frozen.",
          "P(goal | x) = σ(β<sub>0</sub> + Σ<sub>j</sub> f<sub>j</sub>(x<sub>j</sub>) + Σ<sub>k</sub> β<sub>k</sub> z<sub>k</sub>), "
          "σ(u) = 1 / (1 + e<sup>−u</sup>); f<sub>j</sub> = natural cubic spline of distance or angle; z<sub>k</sub> = category and flag indicators.")
    c.why(f"Alternatives: gradient boosting, interaction terms, isotonic and Platt calibration, and a context variant with team style. The keep rule "
          f"was written first: a more complex model replaces the simple one only if it has lower log loss in all 5 development folds and its "
          f"calibration error is no worse than the baseline's + 0.002. On the test matches the context variant scored "
          f"{t(v(FR, 'test/context/log_loss', '.4f'))} against {t(v(FR, 'test/main/log_loss', '.4f'))} for the main model, too small a gain to "
          f"justify the extra inputs, so the main model stayed. A logistic model is also easy to check: every coefficient can be read.")
    calib = []
    for i in range(len(P.load(FR)["calibration"]["test"])):
        nn = v(FR, f"calibration/test/{i}/n", "int")
        calib.append({"pred": float(v(FR, f"calibration/test/{i}/predicted", ".3f").value), "obs": float(v(FR, f"calibration/test/{i}/observed", ".3f").value),
                      "n": int(nn.value)})
    c.results(f"On {t(nshot)} shots it never saw, log loss {t(ll)} against {t(bl)} for a distance-and-angle model and {t(mean_ll)} for the "
              f"league average (lower is better). AUC {t(auc)}; calibration error (ECE) {t(ece)}. {t(goals)} goals were scored against "
              f"{t(xs)} expected. The chart compares predicted and observed scoring rates by band: points on the diagonal are perfectly calibrated; "
              f"bands above 0.4 hold few shots, and there the model predicts more goals than were scored.",
              m("log loss", "AUC", "ECE"),
              {"type": "calib", "title": "Calibration on the test shots (predicted vs observed scoring rate)", "points": calib})
    c.players([f"{t(e1['name'])} ({t(e1['team'])}) had the most expected goals per 90 among strikers in 2025-26 ({t(e1['value'])}).",
               f"Among wingers it was {t(e2['name'])} ({t(e2['team'])}), {t(e2['value'])} per 90."],
              [f"{t(e1['name'])}: npxG per 90 {t(e1['value'])}, percentile {t(e1['pct'])} among 2025-26 strikers with 900+ minutes.",
               f"{t(e2['name'])}: npxG per 90 {t(e2['value'])}, percentile {t(e2['pct'])} among wingers."],
              "High xG per 90 means he gets into good scoring positions often. Compare goals with xG over a season or more: a gap over a few "
              "matches is mostly luck.",
              "It does not say how well he finishes, and it does not see defenders or the goalkeeper's position, so a blocked or crowded shot "
              "counts the same as an open one from the same spot.")
    c.limits("No defender or goalkeeper positions are recorded; the model over-predicts the best chances (bands above 0.4); penalties get a flat rate.",
             ["xG v1.2 is the challenger: its clean test runs once, on at least 50 saved matches from 2026-27 round 11 onwards (not yet reached)."],
             ["xG v1.1 and v1.2: corrections to free-kick and situation coding, documented before any new test."])
    cards.append(c)

    # ------------------------------------------------------------------------------------------ 2 xPass
    c = Card("xpass", "Expected pass completion (xPass) and passing vs expected (PCOE)", "xpass", "Passed",
             "Passed: on unseen matches it predicted pass completion far better than pass-type averages.")
    xl, xb, xb2 = v(XR, "test/main/log_loss", ".3f"), v(XR, "test/baseline: start + pass type/log_loss", ".3f"), v(XR, "test/baseline: pass-type rate/log_loss", ".3f")
    np_, nm_ = v(XR, "n_test_passes", ",.0f"), v(XR, "n_test_matches", "int")
    ndp = v("data/model/xpass_v1/dev_results.json", "n_dev_passes", ",.0f")
    c.summary("Chance a pass is completed; completions above expected", "Gradient-boosted classifier, calibrated",
              f"{t(ndp)} development passes; {t(np_)} test passes ({t(nm_)} matches)", f"Log loss {t(xl)} vs {t(xb)} (start zone + pass type)", HELD)
    e1, e2 = example(P, "pcoe_per100", "DM/CM"), example(P, "pcoe_per100", "CB")
    c.what("How likely a pass is to reach a team-mate, from where it starts and how it is played. Passing vs expected (PCOE) counts the "
           "completed passes above that expectation per 100 passes.",
           "Target: completed (1) or not (0). Output: xPass in [0, 1] per pass; PCOE per 100 passes in completions.")
    c.how(f"Gradient-boosted trees (histogram based) on start location, length, angle, direction, pass type and body part, then calibrated. "
          f"Training data: {t(ndp)} passes from 2024-25 and 2025-26. Leakage prevention: the end point is the intended target recorded at the moment "
          f"of the pass, the receiver and the outcome are never inputs, folds are whole matches, and the test matches were scored once.",
          "PCOE<sub>per 100</sub> = 100 × (completed − Σ<sub>i</sub> xPass<sub>i</sub>) / passes")
    c.why(f"Pass-type averages ignore how hard the pass was. Two baselines were registered: the pass-type rate ({t(xb2)} test log loss) and start "
          f"zone + pass type ({t(xb)}); the model scored {t(xl)}. A team-context variant scored {t(v(XR, 'test/context/log_loss', '.4f'))} against "
          f"{t(v(XR, 'test/main/log_loss', '.4f'))}, no real gain, so the simpler main model was kept.")
    c.results(f"On {t(np_)} test passes: log loss {t(xl)} vs {t(xb)} (best baseline), AUC {t(v(XR, 'test/main/auc', '.2f'))} vs "
              f"{t(v(XR, 'test/baseline: start + pass type/auc', '.2f'))}; ECE {t(v(XR, 'test/main/ece', '.4f'))}.",
              m("log loss", "AUC", "ECE"),
              {"type": "bars", "title": "Test log loss (lower is better)", "lower_better": True,
               "items": [bar("xPass v1", xl, True), bar("Start zone + pass type", xb), bar("Pass-type rate", xb2)]})
    c.players([f"{t(e1['name'])} ({t(e1['team'])}) completed the most passes above expectation among central midfielders in 2025-26 "
               f"({t(e1['value'])} per 100 passes).",
               f"Among centre-backs: {t(e2['name'])} ({t(e2['team'])}), {t(e2['value'])} per 100."],
              [f"{t(e1['name'])}: PCOE {t(e1['value'])} per 100 (percentile {t(e1['pct'])}).",
               f"{t(e2['name'])}: PCOE {t(e2['value'])} per 100 (percentile {t(e2['pct'])})."],
              "Positive PCOE means he completes passes that players usually miss. Read it together with how many passes he attempts and "
              "how forward they are.",
              "It does not say whether a pass was a good idea: a safe sideways pass and a line-breaking one can both be completed.")
    c.limits("Event data have no pressure or receiver positions; PCOE rewards risky passes that arrive but not the danger of the ones that fail.",
             ["xPass v2 challenger vs v1: runs once, on at least 100 new matches from 2026-27 round 11 onwards."], [])
    cards.append(c)

    # ------------------------------------------------------------------------------------------ 3 possession value
    c = Card("pv", "Possession value (v1 → v1.1 → v1.2)", "pv", "Passed",
             "Passed: on unseen matches it predicted goals better than the grid and location-only baselines.")
    sc = "results/scores/"
    pl, px, plo = v(PT, sc + "pv-v1/log_loss", ".4f"), v(PT, sc + "xT grid baseline/log_loss", ".4f"), v(PT, sc + "location-only/log_loss", ".4f")
    na = v(PT, sc + "actions", ",.0f")
    c.summary("Change in the chance of scoring minus conceding, per action", "Two gradient-boosted classifiers (VAEP-style)",
              f"{t(na)} test actions ({t(v(PT, 'n_matches', 'int'))} matches)", f"Log loss (scores) {t(pl)} vs {t(px)} (xT grid)", HELD)
    R = P.load("data/model/pv_v1_2/report.json")["named"]
    ip = next(i for i, x in enumerate(R) if x["player_name"] == "Cole Palmer" and x["season"] == "2025-26")
    p11, p12 = v("data/model/pv_v1_2/report.json", f"named/{ip}/v11_per90", ".3f"), v("data/model/pv_v1_2/report.json", f"named/{ip}/v12_per90", ".3f")
    pen = v("data/model/pv_v1_2/report.json", f"named/{ip}/penalties", "int")
    e1 = example(P, "pv_passing_p90", "AM")
    c.what("How much each on-ball action changes the team's chance of scoring soon, minus its chance of conceding soon. Summed per 90 minutes it "
           "is a player's value; points above replacement are built on it.",
           "Target: a goal for (scores) or against (concedes) within the next 10 actions. Units: probability points per action, summed per 90.")
    c.how("Two gradient-boosted classifiers estimate P(scores) and P(concedes) from the game state of the last three actions (location, type, "
          "result, body part, time and goal difference). An action's value is the change in the two chances it causes. Leakage prevention: the "
          "label looks forward, the features only backward; folds and the test split are whole matches.",
          "V(a<sub>i</sub>) = [P<sub>scores</sub>(S<sub>i</sub>) − P<sub>scores</sub>(S<sub>i−1</sub>)] − "
          "[P<sub>concedes</sub>(S<sub>i</sub>) − P<sub>concedes</sub>(S<sub>i−1</sub>)]; value per 90 = 90 × Σ V / minutes")
    c.why(f"Counting passes or tackles misses what an action did. Two registered baselines: an expected-threat (xT) grid and a location-only "
          f"model. On the test matches pv-v1 scored {t(pl)} against {t(px)} and {t(plo)} (scores). Later versions only fixed documented errors: "
          f"v1.1 restarts and dead balls; v1.2 the penalty baseline, so a penalty taker is no longer credited for the penalty's full value.")
    c.results(f"Test log loss for 'scores': {t(pl)} (pv-v1), {t(px)} (xT grid), {t(plo)} (location only); AUC "
              f"{t(v(PT, sc + 'pv-v1/auc', '.2f'))} vs {t(v(PT, sc + 'xT grid baseline/auc', '.2f'))}. For 'concedes': "
              f"{t(v(PT, 'results/concedes/pv-v1/log_loss', '.4f'))} vs {t(v(PT, 'results/concedes/xT grid baseline/log_loss', '.4f'))}.",
              m("log loss", "AUC"),
              {"type": "bars", "title": "Test log loss, 'scores' model (lower is better)", "lower_better": True,
               "items": [bar("pv-v1", pl, True), bar("xT grid", px), bar("Location only", plo)]})
    c.players([f"Cole Palmer (Chelsea, 2025-26): value per 90 fell from {t(p11)} to {t(p12)} when v1.2 stopped crediting penalty takers "
               f"for the whole penalty ({t(pen)} penalties).",
               f"{t(e1['name'])} ({t(e1['team'])}) added the most passing value per 90 among attacking midfielders in 2025-26."],
              [f"Palmer 2025-26: pv v1.1 {t(p11)} → v1.2 {t(p12)} per 90; {t(v('data/model/pv_v1_2/report.json', 'n_player_seasons_changed', 'int'))} "
               f"player-seasons changed.",
               f"{t(e1['name'])}: passing value per 90 {t(e1['value'])} (percentile {t(e1['pct'])})."],
              "Value per 90 is the best single summary of on-ball contribution. Compare players within a position: strikers and centre-backs "
              "earn value in different ways.",
              "It sees only on-ball actions: runs that drag defenders, pressing without winning the ball and positioning are invisible.")
    c.limits("On-ball actions only; one league; the 10-action window can credit an action for a goal it did little to create.",
             ["v1.1 and v1.2 have not been tested on new matches; that test waits for 2026-27 round 11 onwards."],
             ["v1.1: restarts and dead balls fixed.", "v1.2: penalty baseline changed. Both documented before any new test."])
    cards.append(c)

    # ------------------------------------------------------------------------------------------ 4 PSxG / xDuel
    c = Card("psxg_xduel", "Post-shot xG (PSxG) and duel model (xDuel)", "xduel", "Pending",
             "Pending: better than the baselines in every cross-validation fold; the test on new matches has not run.")
    r = "results/"
    ps, psb = v(CVR, r + "PSxG_v2/pooled/logloss_model", ".3f"), v(CVR, r + "PSxG_v2/pooled/logloss_baseline", ".3f")
    xa, xab = v(CVR, r + "xDuel_aerial_v2/pooled/logloss_model", ".3f"), v(CVR, r + "xDuel_aerial_v2/pooled/logloss_baseline", ".3f")
    xg_, xgb = v(CVR, r + "xDuel_ground_v2/pooled/logloss_model", ".3f"), v(CVR, r + "xDuel_ground_v2/pooled/logloss_baseline", ".3f")
    nps, nxa, nxg = v(CVR, r + "PSxG_v2/n", ",.0f"), v(CVR, r + "xDuel_aerial_v2/n", ",.0f"), v(CVR, r + "xDuel_ground_v2/n", ",.0f")
    c.summary("Chance a shot on target goes in; chance a duel is won", "Gradient-boosted classifiers, calibrated",
              f"{t(nps)} shots on target; {t(nxa)} aerial and {t(nxg)} ground duels", f"PSxG log loss {t(ps)} vs {t(psb)} (baseline)", CV5)
    e1 = example(P, "gk_goals_prevented_p90", "GK")
    c.what("PSxG: how likely a shot on target is to go in, given where it was placed. It judges goalkeepers: goals prevented = PSxG faced − goals "
           "conceded. xDuel: the chance a duel is won, used for headers and tackles above expected.",
           "Targets: goal | on target; duel won. Units: goals (PSxG), duels (xDuel); per 90.")
    c.how("Gradient-boosted classifiers with calibration; PSxG uses shot placement, type and the pre-shot xG features; xDuel uses location and duel "
          "type. Leakage prevention: 5 folds grouped by match, so no match is in training and validation at once.",
          "Goals prevented = Σ PSxG<sub>faced</sub> − goals conceded")
    c.why(f"Save percentage and aerial win share ignore how hard the shots and duels were. Keep rule: lower log loss than the baseline in all 5 folds "
          f"and calibration within tolerance. All three models passed (PSxG {t(ps)} vs {t(psb)}; aerial {t(xa)} vs {t(xab)}; ground {t(xg_)} vs {t(xgb)}).")
    c.results(f"Pooled out-of-fold log loss (lower is better): PSxG {t(ps)} vs {t(psb)}, AUC {t(v(CVR, r + 'PSxG_v2/pooled/auc_model', '.2f'))} vs "
              f"{t(v(CVR, r + 'PSxG_v2/pooled/auc_baseline', '.2f'))}; ECE {t(v(CVR, r + 'PSxG_v2/pooled/ece_model', '.3f'))} vs "
              f"{t(v(CVR, r + 'PSxG_v2/pooled/ece_baseline', '.3f'))}.",
              m("log loss", "AUC", "ECE"),
              {"type": "pairs", "title": "Cross-validated log loss: model vs baseline (lower is better)", "lower_better": True,
               "items": [{"label": "PSxG", "model": bar("model", ps, True), "base": bar("baseline", psb)},
                         {"label": "Aerial duels", "model": bar("model", xa, True), "base": bar("baseline", xab)},
                         {"label": "Ground duels", "model": bar("model", xg_, True), "base": bar("baseline", xgb)}]})
    c.players([f"{t(e1['name'])} ({t(e1['team'])}) prevented the most goals per 90 among 2025-26 goalkeepers ({t(e1['value'])})."],
              [f"{t(e1['name'])}: goals prevented per 90 {t(e1['value'])} (percentile {t(e1['pct'])})."],
              "Positive goals prevented means he saved more than an average keeper would from the same shots. Over one season the number "
              "swings a lot.",
              "It does not see the keeper's starting position, so good positioning that makes shots easier to save is not credited.")
    c.limits("No goalkeeper or defender positions; goals prevented is noisy within a season.",
             ["PSxG v2 test on new matches: pending (2026-27 round 11 onwards); until then the panels use the baselines."], [])
    cards.append(c)

    # ------------------------------------------------------------------------------------------ 5 style ratings
    c = Card("style", "Team style ratings", "style", "Passed", "Passed: on unseen matches it predicted every style axis better than averages.")
    ax = "summary/axis_rmse/"
    st = [(f"Axis {i}", mv("style", f"{ax}axis{i}/filter", ".3f"), mv("style", f"{ax}axis{i}/season_mean", ".3f"), mv("style", f"{ax}axis{i}/last5_mean", ".3f"),
           mv("style", f"{ax}axis{i}/league_mean", ".3f")) for i in range(1, 6)]
    c.summary("Five axes of how a team plays, match by match", "Factor analysis + state-space (Kalman-type) filter",
              f"Every team-match 2024-25 to 2026-27; test {t(v(PT, 'n_matches', 'int'))} matches", f"Axis 1 RMSE {t(st[0][1])} vs {t(st[0][3])} (last-5 mean)", HELD)
    C = P.load("app/data/par/clubs.parquet")
    cp = C[(C.season == "2025-26") & (C.team == "Crystal Palace")].iloc[0]
    sel = f"@season=2025-26&team_id={int(cp.team_id)}"
    c.what("Five scores that describe how a team plays (for example how directly it attacks and how high it presses), updated after every match.",
           "Five factor axes of team style descriptors; standardised (mean 0, SD 1 across team-matches); pre-match rating per team.")
    c.how("Style descriptors per team-match are reduced to five axes by factor analysis. A Kalman-type filter carries each team's rating from "
          "match to match, adjusting for the opponent and the game state. Leakage prevention: a pre-match rating uses only earlier matches.",
          "x<sub>t|t</sub> = x<sub>t|t−1</sub> + K<sub>t</sub> (y<sub>t</sub> − x<sub>t|t−1</sub> − γ·opponent<sub>t</sub> − δ·game state<sub>t</sub>)")
    c.why(f"A season average reacts slowly; a last-5 average overreacts. Registered comparisons: season mean, last-5 mean, league mean, and the "
          f"filter without the opponent or the game-state terms. Without the opponent term axis 1 RMSE rose to "
          f"{t(mv('style', ax + 'axis1/no_opponent', '.3f'))} (filter {t(st[0][1])}).")
    c.results(f"Test RMSE per axis (lower is better), filter vs season / last-5 / league mean: "
              + "; ".join(f"{a} {t(f)} vs {t(s)} / {t(l5)} / {t(lg)}" for a, f, s, l5, lg in st) + ".",
              m("RMSE"),
              {"type": "pairs", "title": "Test RMSE by axis: filter vs last-5 mean (lower is better)", "lower_better": True,
               "items": [{"label": a, "model": bar("filter", f, True), "base": bar("last-5 mean", l5)} for a, f, s, l5, lg in st]})
    c.players([f"Crystal Palace 2025-26 (Wharton's club): {t(v('app/data/par/clubs.parquet', 'style_plain' + sel, 's'))}."],
              [f"Crystal Palace 2025-26 axis 1 z-score {t(v('app/data/par/clubs.parquet', 'axis1_z' + sel, '.2f'))}, axis 2 "
               f"{t(v('app/data/par/clubs.parquet', 'axis2_z' + sel, '.2f'))}."],
              "Use it to describe the system a player would join. It is about teams, not players.",
              "It does not show that a style suits a player: the system-fit tests found no proven effect.")
    c.limits("Style is measured from on-ball events; shape off the ball and pressing distances are not recorded.", [], [])
    cards.append(c)

    # ------------------------------------------------------------------------------------------ 6 roles
    c = Card("roles", "Roles", "roles", "Exploratory", "Exploratory: a description of player jobs, checked for stability, not a prediction.")
    ari, alo, ahi = v(K, "ari_mean@k=8", ".2f"), v(K, "ari_p05@k=8", ".2f"), v(K, "ari_p95@k=8", ".2f")
    units = v("data/roles/select.json", "units_dev", "int")
    c.summary("Groups of players who do similar jobs", "NMF + PCA, Gaussian mixture (8 roles)", f"{t(units)} development player-seasons",
              f"Bootstrap ARI {t(ari)} (90% likely range {t(alo)}–{t(ahi)}); no baseline", "Exploratory (bootstrap stability)")
    SM = "data/roles/season_memberships.parquet"
    c.what("Groups of players who do similar jobs: where they receive, carry and defend, regardless of the position on the team sheet.",
           "Unsupervised clusters of zone-share profiles; output: role membership probabilities per player-season.")
    c.how(f"Zone shares of on-ball and defensive actions are reduced by non-negative matrix factorisation ({t(v('data/roles/select.json', 'n_nmf_onball', 'int'))} + "
          f"{t(v('data/roles/select.json', 'n_nmf_defensive', 'int'))} components) and PCA, then clustered with a Gaussian mixture on {t(units)} "
          f"development player-seasons.",
          "p(z) = Σ<sub>k</sub> π<sub>k</sub> N(z | μ<sub>k</sub>, Σ<sub>k</sub>); role = argmax<sub>k</sub> P(k | z)")
    c.why(f"Registered rule: “{t(v('data/roles/select.json', 'rule', 's'))}”. No k met both conditions; k = 8 was the only k with mean ARI ≥ 0.75 "
          f"({t(ari)}), with BIC {t(v(K, 'bic_gap_pct@k=8', '.1f'))}% above the best (deviation recorded, by the project owner). For comparison, "
          f"k = 12 had ARI {t(v(K, 'ari_mean@k=12', '.2f'))}.")
    ks = [str(k) for k in range(6, 15)]
    c.results(f"Mean bootstrap ARI for 8 roles {t(ari)} (90% likely range {t(alo)}–{t(ahi)}). The chart shows stability for each number of roles.",
              m("ARI"),
              {"type": "bars", "title": "Stability (mean bootstrap ARI) by number of roles; higher is better", "lower_better": False, "ref": 0.75,
               "items": [bar(f"k = {k}", v(K, f"ari_mean@k={k}", ".2f"), k == "8") for k in ks]})
    sw, sb, ss = "@season=2025-26&player_id=430774", "@season=2025-26&player_id=123761", "@season=2025-26&player_id=328330"
    c.players(["Bruno Fernandes is listed as an attacking midfielder, but in 2025-26 he did the same job as Adam Wharton: the central-midfielder role.",
               "Marcos Senesi (Bournemouth, 2025-26) fits the left-sided centre-back role."],
              [f"Bruno Fernandes 2025-26: role {t(v(SM, 'role' + sb, 'int'))} (membership {t(v(SM, 'role_membership' + sb, '.2f'))}); Wharton: role "
               f"{t(v(SM, 'role' + sw, 'int'))}; Senesi: role {t(v(SM, 'role' + ss, 'int'))}. Role names are drafts."],
              "A role tells you what a player does; use it to compare players across listed positions.",
              "It does not say how well he does the job, and a new manager can change it.")
    c.limits("Built from on-ball and defensive actions only; role names are drafts written after looking at the clusters.", [],
             ["k = 8 chosen by a recorded deviation from the registered rule (no k met both conditions)."])
    cards.append(c)

    # ------------------------------------------------------------------------------------------ 7 positions / OVR
    c = Card("positions", "Positions and the 0-99 rating (OVR)", "ovr-v2", "Exploratory",
             "Descriptive rating; weights are a design choice set before results. Amendment 1 is post-hoc.")
    OV = "data/ovr_v2/ovr_v2.parquet"                                   # v4.2: OVR v2 (config/ovr_v2.json, committed before results)
    CK = "data/ovr_v2/checks.json"
    A1 = "data/ovr_v2_amend1/ovr_amend1.parquet"                        # v4.3: amendment 1 (config/ovr_v2_amendment_1.json, post-hoc)
    AK = "data/ovr_v2_amend1/checks.json"
    AC = "config/ovr_v2_amendment_1.json"
    mm = v("data/positions_v2/settings.json", "min_peer_minutes", ",.0f")
    ri = {g: i for i, g in enumerate(["GK", "CB", "FB", "DM/CM", "AM", "W", "ST"])}
    rel = lambda g, w: t(v(CK, f"reliability/{ri[g]}/{w}_reliability", ".2f"))  # noqa: E731
    dec = lambda g, f, fmt=".2f": t(v(AK, f"decision/{ri[g]}/{f}", fmt))  # noqa: E731
    ci = {g: i for i, g in enumerate(["AM", "CB", "DM/CM", "FB", "GK", "ST", "W"])}
    i_st, i_am = ci["ST"], ci["AM"]
    sal, sen = "@season=2025-26&player_id=361822&team_id=13", "@season=2025-26&player_id=328330&team_id=183"
    amin, adrop = t(v(AC, "rules/acceptance/min_reliability", ".2f")), t(v(AC, "rules/acceptance/max_drop_vs_v2", ".2f"))
    c.summary("Position group and a 0–99 overall rating (OVR) within it",
              "Weighted mean of area scores built from the measures that matter for the position; percentile within group and season",
              f"Peers with ≥ {t(mm)} minutes per season and group",
              f"Split-half reliability, centre-backs {dec('CB', 'reliability_a1')} (amendment 1, used), OVR v2 {rel('CB', 'ovr_v2')}, "
              f"on-ball value rating {rel('CB', 'old_ovr')}",
              EXPL)
    c.what("Each player's position group and a 0–99 overall rating: his position's areas (for a centre-back: ball-winning, aerial and box defending, "
           "passing, on-ball value and risks), each scored from the measures that matter for the position, weighted and ranked against regulars "
           f"of his group (≥ {t(mm)} minutes) in the same season, with a 90% likely range. Centre-backs, full-backs, central and attacking "
           "midfielders and wingers use amendment 1 (defending measures that do not depend on how much the team defends); goalkeepers and "
           "strikers keep OVR v2.",
           "OVR v2 = percentile of Σ w<sub>a</sub> · area<sub>a</sub> among same-season group peers; area = mean measure percentile (risk measures flipped); "
           "only USED strength and risk measures, opponent-touch-adjusted versions where both are used; range from a bootstrap by match. "
           "Amendment 1 (post-hoc): in ball-winning, defending, aerial/box-defending, claiming/sweeping and pressing areas, only success rates, "
           "above-expected per duel and per-1,000-opponent-touch measures; raw per-90 counts there are dropped; weights unchanged. "
           "The earlier OVR (percentile of pv-v1.2 value per 90) is kept as the On-ball value rating.")
    c.how("Areas, measures and weights per position were fixed in config/ovr_v2.json and committed before any value was computed; goalkeepers' "
          "goals prevented is shrunk toward zero by its noise. Amendment 1 was written after the OVR v2 results (post-hoc), because raw per-90 "
          "counts in defending areas reward players whose teams defend more; it and its acceptance rule were committed before any amendment "
          f"value was computed. A group adopts it only if its split-half reliability is ≥ {amin} and not more than {adrop} below OVR v2's; "
          "otherwise the group keeps OVR v2. Nothing was tuned after the checks.",
          "OVR = 100 × (peers below + ½ peers equal) / peers, applied to the weighted composite")
    c.why("The earlier rating ranked only on-ball value: for centre-backs it mostly rewarded passing, while defending value is noise. OVR v2 "
          "combines the measures that matter for each position, as the card's bars do; amendment 1 removes the team-context bias of raw "
          "defending counts where that does not cost reliability.")
    c.results(f"Split-half reliability (two halves of each season's matches), OVR v2 vs amendment 1: goalkeepers {dec('GK', 'reliability_v2')} vs "
              f"not estimable (halves correlate {dec('GK', 'r_a1')}): keeps OVR v2; centre-backs {dec('CB', 'reliability_v2')} vs {dec('CB', 'reliability_a1')}: adopts; "
              f"full-backs {dec('FB', 'reliability_v2')} vs {dec('FB', 'reliability_a1')}: adopts; central midfielders {dec('DM/CM', 'reliability_v2')} vs "
              f"{dec('DM/CM', 'reliability_a1')}: adopts; attacking midfielders {dec('AM', 'reliability_v2')} vs {dec('AM', 'reliability_a1')}: adopts; "
              f"wingers {dec('W', 'reliability_v2')} vs {dec('W', 'reliability_a1')}: adopts; strikers {dec('ST', 'reliability_v2')} vs "
              f"{dec('ST', 'reliability_a1')}: keeps OVR v2. The on-ball value rating's reliability: goalkeepers {rel('GK', 'old_ovr')}, centre-backs "
              f"{rel('CB', 'old_ovr')}, full-backs {rel('FB', 'old_ovr')}, central midfielders {rel('DM/CM', 'old_ovr')}, attacking midfielders "
              f"{rel('AM', 'old_ovr')}, wingers {rel('W', 'old_ovr')}, strikers {rel('ST', 'old_ovr')}. Rank correlation with PAR per 90 (2025-26) of "
              f"the rating used: centre-backs {dec('CB', 'par_corr_final')} (OVR v2 {dec('CB', 'par_corr_v2')}), full-backs {dec('FB', 'par_corr_final')} "
              f"(OVR v2 {dec('FB', 'par_corr_v2')}), strikers {dec('ST', 'par_corr_final')}, attacking midfielders {dec('AM', 'par_corr_final')}; the on-ball "
              "value rating is PAR per 90 re-ranked, so its correlation is about 1 by construction.",
              m("reliability", "Spearman"))
    c.players([f"William Saliba 2025-26: OVR {t(v(A1, 'ovr_final' + sal, 'int'))} (OVR v2 {t(v(OV, 'ovr_v2' + sal, 'int'))}; on-ball value rating "
               f"{t(v(OV, 'onball_ovr' + sal, 'int'))}).",
               f"Marcos Senesi 2025-26: OVR {t(v(A1, 'ovr_final' + sen, 'int'))} (OVR v2 {t(v(OV, 'ovr_v2' + sen, 'int'))}; on-ball value rating "
               f"{t(v(OV, 'onball_ovr' + sen, 'int'))})."],
              [f"Saliba: OVR {t(v(A1, 'ovr_final' + sal, 'int'))} (90% likely range {t(v(A1, 'ovr_final_lo90' + sal, 'int'))}–"
               f"{t(v(A1, 'ovr_final_hi90' + sal, 'int'))}); aerial and box defending {t(v(A1, 'area_a1::aerial_box' + sal, '.0f'))}, ball-winning "
               f"{t(v(A1, 'area_a1::ball_winning' + sal, '.0f'))}, passing and progression {t(v(A1, 'area_a1::passing_progression' + sal, '.0f'))}.",
               f"Senesi: OVR {t(v(A1, 'ovr_final' + sen, 'int'))} (90% likely range {t(v(A1, 'ovr_final_lo90' + sen, 'int'))}–"
               f"{t(v(A1, 'ovr_final_hi90' + sen, 'int'))}); OVR v2 {t(v(OV, 'ovr_v2' + sen, 'int'))}."],
              "90 means his weighted areas beat about 90% of regulars in his group. A wide range means fewer minutes or an uneven season.",
              "It is not a comparison across positions; the weights are a design choice, not an estimate. Goalkeepers: shot-stopping isn't "
              "included: over one season, differences between keepers are smaller than the noise; the rating covers distribution, claiming and "
              "errors. Strikers: the striker rating tracks overall value only loosely; use it alongside npxG and points above replacement.")
    c.limits("Goalkeepers: shot-stopping isn't included: over one season, differences between keepers are smaller than the noise, so goals "
             "prevented is shrunk to zero and every keeper scores the same there; the rating covers distribution, claiming and errors. Goals "
             "prevented is shown separately with its 90% range. Strikers: the rating tracks overall value only loosely (rank correlation with "
             f"PAR per 90 {dec('ST', 'par_corr_final')}); use it alongside npxG and points above replacement. Centre-backs: with context-free "
             f"defending measures Saliba still rates {t(v(A1, 'ovr_final' + sal, 'int'))}, so his low rating is not only a volume effect. Amendment 1 is "
             "post-hoc: written after seeing OVR v2's results. Pools under 20 players get no rating.", [], [])
    cards.append(c)

    # ------------------------------------------------------------------------------------------ 8 relevance
    c = Card("relevance", "What matters for each position", "relevance", "Exploratory",
             "Exploratory: a rule (football reasons + a reliability floor), checked on the data, not a prediction.")
    floor = P.rx("config/position_relevance.json", "rules/final_rule/used", r"reliability >= ([0-9.]+)", fmt=".1f")
    cbd, cbp = v(REL, "reliability@metric=pv_defending_p90&group=CB", ".2f"), v(REL, "reliability@metric=pv_passing_p90&group=CB", ".2f")
    ncb = v(REL, "n@metric=pv_defending_p90&group=CB", "int")
    c.summary("Which measures are strengths, risks or context per position", "Football table written first × split-half reliability",
              f"Long-minute player-seasons per group (e.g. {t(ncb)} centre-backs)", f"Reliability floor {t(floor)}; e.g. CB passing value {t(cbp)} vs defending value {t(cbd)}",
              "Exploratory (data check of a written rule)")
    c.what("For each position, which measures count as strengths, which as risks and which only as context. A player is judged only on measures "
           "that matter for his position and repeat reliably.",
           f"used = relevant (config/position_relevance.json, written before the data check) AND reliability ≥ {t(floor)}; relevant but below the floor = "
           f"noisy (Analyst view only).")
    c.how("Reliability: each player's season is split into alternate matches; the correlation between the halves is stepped up to a full season.",
          "ρ<sub>SB</sub> = 2r / (1 + r), r = Pearson correlation between alternate-match halves")
    c.why("The alternative was every measure for every player (the earlier app) or a purely data-driven pick. Football reasons decide what is "
          "relevant; the reliability floor removes numbers that would mislead.")
    grp = ["GK", "CB", "FB", "DM/CM", "AM", "W", "ST"]
    Rdf = pd.read_csv(ROOT / REL)
    items = []
    for g in grp:
        it = {"label": g}
        for key, met in (("a", "pv_passing_p90"), ("b", "pv_defending_p90")):
            rr = Rdf[(Rdf.metric == met) & (Rdf.group == g)]
            it[key] = bar(met, v(REL, f"reliability@metric={met}&group={g}", ".2f")) if len(rr) == 1 and pd.notna(rr.reliability.iloc[0]) else None
        items.append(it)
    c.results(f"Centre-back defending value has reliability {t(cbd)} ({t(ncb)} centre-backs): mostly noise over one season, so it is not used to "
              f"rank centre-backs. Their passing value repeats ({t(cbp)}). Scout summaries that changed under the rule: "
              f"{t(v(RS, 'scout_summaries/changed', 'int'))} of {t(v(RS, 'scout_summaries/n', 'int'))}.",
              m("reliability"),
              {"type": "groups", "title": "Reliability by position: passing value vs defending value (0.4 = usable)", "ref": 0.4,
               "series": ["Passing value", "Defending value"], "items": items})
    c.players([f"Marcos Senesi (centre-back) is judged on passing and carrying, not on defending value, which repeats too little "
               f"({t(cbd)}) to rank centre-backs."],
              [f"Centre-backs: defending value reliability {t(cbd)} (n {t(ncb)}) vs passing value {t(cbp)}."],
              "A measure marked noisy is shown only in Analyst view; do not rank players on it.",
              "Not relevant does not mean unimportant in football; it means this data cannot measure it well for that position.")
    c.limits("Reliability is measured on two seasons; rare events (errors) cannot be estimated and stay noisy.", [], [])
    c.d["matrix"] = True
    cards.append(c)

    # ------------------------------------------------------------------------------------------ 9 risk / turnover cost
    c = Card("risk", "Risk profile and turnover cost", "risk", "Exploratory", "Exploratory: a description of where and how a player loses the ball.")
    sp, nsp = v(RS, "rank_correlation_turnover_cost_vs_count/all_peers", ".2f"), v(RS, "rank_correlation_turnover_cost_vs_count/n", "int")
    c.summary("Danger handed to the opponent by a player's lost balls", "Zone × turnover-type expectation, summed per 90",
              f"{t(nsp)} development player-seasons", f"Spearman vs raw turnover count {t(sp)} (different ranking)", EXPL)
    sb_ = "@season=2025-26&player_id=123761&team_id=32"
    c.what("Turnover cost: how much danger a player's lost balls hand the opponent, by where and how he loses the ball. It replaces the raw "
           "turnover count in risk flags.",
           "Units: expected non-penalty goals conceded per 90 (and per 100 touches).")
    c.how("Each turnover gets the average danger (expected npxG in the opponent's next possession) of turnovers of that type in that zone; the "
          "player's total is scaled to 90 minutes.",
          "Turnover cost<sub>90</sub> = 90 / minutes × Σ<sub>turnovers</sub> E[npxG conceded | zone, type]")
    c.why("Players who see a lot of the ball lose it more often; what matters is where and how. Alternatives: raw turnovers per 90 (kept as "
          "Analyst context) and value lost on failed actions.")
    c.results(f"Turnover cost orders players differently from the raw count (Spearman {t(sp)}, {t(nsp)} player-seasons).", m("Spearman"))
    c.players([f"Bruno Fernandes (2025-26): risk vs reward. His lost balls cost more than {t(v(UM, 'turnover_cost_p90_pct' + sb_, '.0f'))}% of "
               f"attacking midfielders, but he gains more value than {t(v(UM, 'gains_p90_pct' + sb_, '.0f'))}% of them.",
               f"Adam Wharton (2025-26): turnover cost above {t(v(SP, 'risk_reward/turnover_cost_p90_pct', '.0f'))}% of central midfielders, value "
               f"gained above {t(v(SP, 'risk_reward/gains_p90_pct', '.0f'))}%."],
              [f"Bruno: turnover cost {t(v(UM, 'turnover_cost_p90' + sb_, '.3f'))} per 90 (pct {t(v(UM, 'turnover_cost_p90_pct' + sb_, '.0f'))}), "
               f"gains {t(v(UM, 'gains_p90' + sb_, '.2f'))} per 90 (pct {t(v(UM, 'gains_p90_pct' + sb_, '.0f'))}).",
               f"Wharton: turnover cost {t(v(SP, 'risk_reward/turnover_cost_p90', '.3f'))} per 90; gains {t(v(SP, 'risk_reward/gains_p90', '.2f'))}."],
              "Read cost and reward together: a creator who loses the ball in dangerous places can still be worth it.",
              "It uses the average danger of a zone and type, not what actually happened after each of his turnovers.")
    c.limits("Average danger, not actual outcomes; goalkeepers' long kicks are not counted.", [], [])
    cards.append(c)

    # ------------------------------------------------------------------------------------------ 10 turnover danger
    c = Card("turnover_danger", "Turnover danger", "risk", "Exploratory",
             "Exploratory: the shot model beat its baseline in every fold; for expected goals the simple baseline was kept.")
    tm, tb = v(TD, "decision/shot_a/pooled_model", ".4f"), v(TD, "decision/shot_a/pooled_baseline", ".4f")
    c.summary("Chance a turnover leads to an opponent shot, and its xG", "Calibrated gradient boosting vs 18-zone × type baseline",
              "Every turnover, 2024-25 and 2025-26", f"Shot log loss {t(tm)} vs {t(tb)} (baseline)", CV5)
    c.what("After a team loses the ball: the chance the opponent gets a shot in that possession, and how good the shot is likely to be.",
           "Targets: opponent shot (0/1) and npxG in the opponent's possession, per turnover.")
    c.how("Calibrated histogram gradient boosting on location, turnover type, phase, game state and both teams' style ratings. Leakage prevention: "
          "5 folds grouped by match.",
          "P(shot<sub>opp</sub> | turnover features); E[npxG<sub>opp</sub>] = baseline mean over 18 zones × type")
    c.why(f"Keep rule: better in all 5 folds and calibration within tolerance. Shots: model better in "
          f"{t(v(TD, 'decision/shot_a/folds_model_better', 'int'))} of 5 folds (kept). Expected goals: model better in "
          f"{t(v(TD, 'decision/xg_a/folds_model_better', 'int'))} of 5 (not kept; the 18-zone × type baseline is used).")
    c.results(f"Pooled log loss for opponent shots {t(tm)} vs {t(tb)}; calibration {t(v(TD, 'decision/shot_a/calibration_model', '.4f'))} vs "
              f"{t(v(TD, 'decision/shot_a/calibration_baseline', '.4f'))}.",
              m("log loss", "ECE"),
              {"type": "bars", "title": "Pooled log loss, opponent shot (lower is better)", "lower_better": True,
               "items": [bar("Model", tm, True), bar("18 zones × type", tb)]})
    c.players(["It feeds turnover cost on every player card (see Risk profile): Wharton's and Bruno's costs use this expectation."],
              ["Turnover cost uses the kept xG expectation (the baseline)."],
              "Use it through turnover cost, never as a player's own number.",
              "Player-level actual-minus-expected danger is not reliable, so it is not shown as a skill.")
    c.limits("Off-ball positions at the moment of the turnover are unknown.", [], [])
    cards.append(c)

    # ------------------------------------------------------------------------------------------ 11 transitions
    c = Card("transitions", "Transitions after turnovers", "transitions", "Exploratory",
             "Exploratory: team rest-defence numbers are fairly stable; player numbers mostly are not.")
    pr = "units/player_reliability/"
    ft, flo, fhi = v(TS, pr + "final_third/r", ".2f"), v(TS, pr + "final_third/r_90/0", ".2f"), v(TS, pr + "final_third/r_90/1", ".2f")
    nu = v(TS, pr + "final_third/n_units", "int")
    c.summary("What happens in the seconds after a team loses the ball", "Calibrated classifiers per outcome; actual − expected",
              f"{t(nu)} player-seasons for reliability", f"Player split-half r (final third) {t(ft)} (90% likely range {t(flo)}–{t(fhi)})", CV5)
    c.what("After a turnover: does the team win the ball back within 5 seconds, does the opponent reach the final third or the box?",
           "Outcome rates after turnovers minus the rates expected from the turnover's spot and type, per player and per team.")
    c.how("One calibrated classifier per outcome predicts its chance from the turnover; a player's or team's number is actual minus expected.",
          "Above expected = Σ<sub>i</sub> (y<sub>i</sub> − p̂<sub>i</sub>) / n")
    c.why("Shape after losing the ball matters but is mostly invisible in event data; the model is kept per outcome only if it beats the baseline in every fold.")
    outs = [("regain5", "Regain within 5 s"), ("progression_m", "Opponent progression"), ("final_third", "Opponent reaches final third"),
            ("box", "Opponent reaches box"), ("foul10", "Foul within 10 s")]
    c.results(f"Player split-half correlations are low: final third {t(ft)}, regains within 5 s {t(v(TS, pr + 'regain5/r', '.2f'))}; below 0.4 these "
              f"are shown in Analyst view only.",
              m("r", "reliability"),
              {"type": "bars", "title": "Player split-half r by outcome (0.4 = usable)", "lower_better": False, "ref": 0.4,
               "items": [bar(lab, v(TS, pr + f"{k}/r", ".2f")) for k, lab in outs]})
    c.players(["Player transition numbers are mostly not shown in Scout view because most of them do not repeat from one half-season to the next."], [f"{t(nu)} player-seasons; only reaching the final third repeats at r {t(ft)}; the other outcomes are lower."],
              "Read team numbers on the Club pages; treat player numbers as context.",
              t(v(TS, "off_ball_note", "s")))
    c.limits(t(v(TS, "off_ball_note", "s")), [], [])
    cards.append(c)

    # ------------------------------------------------------------------------------------------ 12 promising
    c = Card("promising", "Promising attacks ended", "promising", "Exploratory",
             "Exploratory: the model beat its baseline in every fold; used only where the position table allows.")
    pm, pb, pn = v(PC, "decision/pooled_model", ".3f"), v(PC, "decision/pooled_baseline", ".3f"), v(PC, "decision/n", ",.0f")
    thr = v(PC, "decision/threshold", ".2f")
    e1, e2 = example(P, "promising_above_exp_p90", "W"), example(P, "promising_above_exp_p90", "ST")
    c.summary("Dangerous attacks ended by this player, vs expected", "Calibrated gradient boosting vs baseline", f"{t(pn)} involvements",
              f"Log loss {t(pm)} vs {t(pb)} (baseline)", CV5)
    c.what("Attacks that reached a dangerous moment and then ended on this player's lost ball or failed action, compared with what his situations predict.",
           f"Possessions with P(scores) ≥ {t(thr)} ended by him without a shot, minus expectation, per 90.")
    c.how("A calibrated classifier predicts how often an attack in this situation ends without a shot; the player is compared with it.",
          "Ended above expected<sub>90</sub> = 90 / minutes × Σ<sub>i</sub> (ended<sub>i</sub> − p̂<sub>i</sub>)")
    c.why(f"Attackers in dangerous areas lose the ball more; the expectation makes it fair. Model better in "
          f"{t(v(PC, 'decision/folds_model_better', 'int'))} of 5 folds; kept: {t(v(PC, 'decision/used', 's'))}.")
    c.results(f"Pooled log loss {t(pm)} vs {t(pb)}; calibration {t(v(PC, 'decision/calibration_model', '.4f'))} vs "
              f"{t(v(PC, 'decision/calibration_baseline', '.4f'))}.",
              m("log loss", "ECE"),
              {"type": "bars", "title": "Pooled log loss (lower is better)", "lower_better": True, "items": [bar("Model", pm, True), bar("Baseline", pb)]})
    c.players([f"{t(e1['name'])} ({t(e1['team'])}) ended the most promising attacks above expectation among 2025-26 wingers.",
               f"Among strikers: {t(e2['name'])} ({t(e2['team'])})."],
              [f"{t(e1['name'])}: {t(e1['value'])} per 90 (pct {t(e1['pct'])}); {t(e2['name'])}: {t(e2['value'])} (pct {t(e2['pct'])})."],
              "A high number is a risk flag for wingers and strikers, to be weighed against the value they create.",
              "A failed final pass can still be the right choice; team-mates' runs are not recorded.")
    c.limits("Team-mates' runs and defenders' positions are not recorded.", [], [])
    cards.append(c)

    # ------------------------------------------------------------------------------------------ 13 M0
    c = Card("m0", "The transfer forecast (M0)", "movers", "Failed",
             "Failed (as registered): the most accurate forecast for movers, but not by a proven margin over the best baseline.")
    rm0, rb1, rb2, rb3 = (mv("movers", f"summary/rmse/{k}", ".4f") for k in ("M0 (kept)", "B1", "B2", "B3"))
    dlt = P.rx(M, f"models/{mods['movers']}/verdict_note", r"difference (-?[0-9.]+)", fmt=".4f")
    dlo = P.rx(M, f"models/{mods['movers']}/verdict_note", r"interval \[(-?[0-9.]+),", fmt=".4f")
    dhi = P.rx(M, f"models/{mods['movers']}/verdict_note", r", \+?(-?[0-9.]+)\]", fmt=".4f")
    c.summary("A player's value per 90 next season", "Mixed model with a player random intercept (shrinkage)", f"{t(nmov)} movers (test)",
              f"RMSE {t(rm0)} vs {t(rb3)} (B3); difference {t(dlt)} (95% interval {t(dlo)} to {t(dhi)})", f"Pre-registered test on {t(nmov)} movers")
    c.what("What a player's value per 90 will be next season, pulled toward his role's average when he has played little. The same at every club.",
           "Target: next-season pv value per 90 (outfield). Units: value per 90, with a 90% likely range.")
    c.how("A mixed model of player-match value per 90 with role, depth, home, opponent style and game-state terms and a random intercept per "
          "player; the forecast is the fixed part at his usual role plus his (shrunk) intercept. Players with few minutes are pulled toward the "
          "average. Leakage prevention: only seasons up to S forecast S + 1.",
          "v̂<sub>90</sub> = x<sup>T</sup>β̂ + û<sub>i</sub>, û<sub>i</sub> = τ<sup>2</sup> / (τ<sup>2</sup> + σ<sup>2</sup>/n<sub>i</sub>) × (mean residual<sub>i</sub>)")
    c.why(f"Baselines registered first: B1 pre-move value ({t(rb1)}), B2 new team's role average ({t(rb2)}), B3 the best shrinkage baseline "
          f"({t(rb3)}). Every system-fit design that tried to add the new team's style failed to beat M0, so M0 is used.")
    c.results(f"RMSE on {t(nmov)} movers: M0 {t(rm0)}, B3 {t(rb3)}, B1 {t(rb1)}, B2 {t(rb2)}. The registered pass mark needed the 95% interval "
              f"of the difference to exclude 0; it was {t(dlo)} to {t(dhi)}, so the verdict is Failed although M0 was most accurate.",
              m("RMSE"),
              {"type": "bars", "title": f"RMSE on {nmov.text} movers (lower is better)", "lower_better": True,
               "items": [bar("M0", rm0, True), bar("B3 shrinkage", rb3), bar("B1 pre-move", rb1), bar("B2 role average", rb2)]})
    c.players([f"Adam Wharton: forecast to be worth {t(v(SP, 'transfer_room/score_par38', '.1f'))} points a season over a fringe central "
               f"midfielder (90% likely range {t(v(SP, 'transfer_room/score_lo90', '.1f'))} to {t(v(SP, 'transfer_room/score_hi90', '.1f'))})."],
              [f"Wharton PAR per 38 from M0: {t(v(SP, 'transfer_room/score_par38', '.2f'))} ({t(v(SP, 'transfer_room/score_lo90', '.2f'))}–"
               f"{t(v(SP, 'transfer_room/score_hi90', '.2f'))})."],
              "The forecast is his level per game. The range is wide for players with few minutes.",
              "It does not say he will play the same minutes, or that a system will suit him; goalkeepers have no forecast.")
    c.limits(f"Goalkeepers have no forecast; one league; {t(nmov)} movers.", [], [])
    cards.append(c)

    # ------------------------------------------------------------------------------------------ 14 system fit
    c = Card("system_fit", "System-fit models (v1, mover test, v2, v3 and robustness)", "sf1", "Failed",
             "Failed: no design proved that a team's system changes how much value a player adds.")
    fsF = v("data/system_fit_v2/point.json", "first_stage_F/own2/axis2_instruments", ".1f")
    fs1 = v("data/system_fit_v2/point.json", "first_stage_F/own1/axis1_instruments", ".1f")
    ha, halo, hahi = mv("sf_v3_a", "summary/P3_minus_P1", ".3f"), mv("sf_v3_a", "summary/ci95/0", ".3f"), mv("sf_v3_a", "summary/ci95/1", ".3f")
    hb, hblo, hbhi = mv("sf_v3_b", "summary/slope", ".3f"), mv("sf_v3_b", "summary/ci95/0", ".3f"), mv("sf_v3_b", "summary/ci95/1", ".3f")
    c.summary("Does the team's system change a player's value?", "Interactions, mover test, IV, event study, profile and mismatch tests",
              f"{t(v('data/system_fit_v2/point.json', 'n_units', ',.0f'))} player-match units; {t(nmov)} movers",
              f"v3 H-B mismatch slope {t(hb)} (95% interval {t(hblo)} to {t(hbhi)}); not specific to the new team",
              "Pre-registered tests (v1 cross-validation, movers, v2, v3)")
    c.what("Whether the team's system changes how much value a player adds. Four designs said no; v3 found that a player's profile moves toward "
           "his new team's and that mismatch costs a little value, but placebo checks showed this is not specific to the new team.",
           f"Verdicts: v1 {t(mv('sf_v1', 'verdict', 's'))}; movers {t(mv('movers', 'verdict', 's'))}; v2 IV {t(mv('sf_v2_iv', 'verdict', 's'))}; "
           f"v2 event study {t(mv('sf_v2_es', 'verdict', 's'))}; v3 H-A {t(mv('sf_v3_a', 'verdict', 's'))}; v3 H-B {t(mv('sf_v3_b', 'verdict', 's'))}.")
    c.how("v1: role × style interactions in mixed models; mover test: the same on players who changed club; v2: instruments (other teams' styles) "
          "and manager changes; v3: profile convergence (H-A) and mismatch (H-B).",
          "H-B: Δv<sub>90</sub> = α + β · mismatch + controls + ε; IV first stage: style = π · Z + controls, F-test on π")
    c.why(f"Each design fixes a weakness of the one before; all were registered before results. v2's instruments were weak: first-stage F "
          f"{t(fs1)} (axis 1) and {t(fsF)} (axis 2, own-team term) against the usual threshold of 10, so v2 IV is Not testable.")
    c.results(f"v3 H-A: profile distance change {t(ha)} (95% interval {t(halo)} to {t(hahi)}). v3 H-B: mismatch slope {t(hb)} ({t(hblo)} to "
              f"{t(hbhi)}). Robustness: {t(mv('sf_v3_b', 'verdict_note', 's'))}.",
              m("first-stage F"),
              {"type": "interval", "title": "v3 effects with 95% intervals (0 = no effect)", "ref": 0,
               "items": [{"label": "H-A profile change", "est": float(ha.value), "lo": float(halo.value), "hi": float(hahi.value), "text": ha.text},
                         {"label": "H-B mismatch slope", "est": float(hb.value), "lo": float(hblo.value), "hi": float(hbhi.value), "text": hb.text}]})
    c.players(["The app treats Bruno Fernandes's level per game as the same at every club; only his minutes and whom he replaces change his value to a club."],
              ["Club value uses M0 (no system term) for every club."],
              "Treat 'fits our system' claims as untested opinion.",
              "It does not prove that systems never matter; event data cannot see much of what a system asks.")
    c.limits(f"{t(nmov)} movers; v3 used a sample already seen; style is measured from on-ball events.",
             ["v3 confirmatory H-A and H-B, H-C, H-D, H-E and the amendment-3 tests: 2026-27 round 11 onwards, ≥ 30 movers with ≥ 450 post-move minutes."],
             ["v3 amendments 2 and 3 added hypotheses before the confirmatory data exist."])
    cards.append(c)

    # ------------------------------------------------------------------------------------------ 15 PAR
    c = Card("par", "Points above replacement and above average (PAR / PAA)", "par", "Exploratory",
             "Exploratory: a conversion of value to league points with a range; squad totals track team points.")
    mae2, mae1, r2 = v(PV2, "b_team_baseline/v2/mae", ".1f"), v(PV2, "b_team_baseline/v1/mae", ".1f"), v(PV2, "b_team_baseline/v2/r", ".2f")
    nts = v(PV2, "b_team_baseline/n", "int")
    kk, bb = v("data/par/step4.json", "bk/k", ".2f"), v("data/par/step4.json", "bk/b", ".2f")
    c.summary("League points a player's value is worth over a fringe player", "Value per 90 → goals (k) → points (b), replacement pooled",
              f"{t(nts)} team-seasons for the check", f"Team points MAE {t(mae2)} (v2) vs {t(mae1)} (v1)", "Exploratory (team-points check)")
    c.what("How many league points a player's value is worth over a fringe player of his position (PAR) or over an average regular (PAA).",
           "Units: league points per season, with a 90% likely range.")
    c.how(f"k = goals per unit of value ({t(kk)}), b = points per goal of goal difference ({t(bb)}); replacement = the minutes-weighted value of "
          f"fringe players, pooled over both development seasons (PAR v2).",
          "PAR = (v<sub>90</sub> − r<sub>90</sub>) × minutes / 90 × k × b; PAA uses the group average instead of r<sub>90</sub>")
    c.why(f"Points are what clubs care about; replacement is the cost of doing nothing. v1 used a per-season replacement level, unstable for small "
          f"groups: team points MAE {t(mae1)} against {t(mae2)} for v2.")
    sen = f"Marcos Senesi (Bournemouth, 2025-26): {t(v(SP, 'club_dependency/mvp_par', '.1f'))} points over a fringe centre-back."
    c.results(f"Team points vs squad PAR v2 + constant over {t(nts)} team-seasons: MAE {t(mae2)} points, r {t(r2)}.",
              m("MAE", "r"),
              {"type": "bars", "title": "Team-points check, MAE in points (lower is better)", "lower_better": True,
               "items": [bar("PAR v2", mae2, True), bar("PAR v1", mae1)]})
    c.players([sen, f"Adam Wharton (2025-26): {t(v(SP, 'risk_reward/PAR', '.1f'))} points (90% likely range {t(v(SP, 'risk_reward/PAR_lo', '.1f'))} to "
                    f"{t(v(SP, 'risk_reward/PAR_hi', '.1f'))})."],
              [f"Senesi PAR {t(v(SP, 'club_dependency/mvp_par', '.2f'))}; {t(v(SP, 'club_dependency/dependency', '.2f'))} of Bournemouth's positive PAR "
               f"(the 2025-26 club most dependent on one player; he has since left Bournemouth)."],
              "PAR is a season total: it grows with minutes. Compare per 38 matches for players with different minutes.",
              "It inherits possession value's blind spots (off-ball work) and does not include wages or fees.")
    c.limits("Inherits possession value's blind spots; k was amended after the first run.", [], [f"k amendment: {POSTHOC}."])
    cards.append(c)

    # ------------------------------------------------------------------------------------------ 16 club value + minutes
    c = Card("club_value", "Club-specific transfer value and the minutes model", "clubvalue", "Exploratory",
             "Exploratory: the minutes rule is about as good as assuming his minutes stay the same; amendments were made after seeing results.")
    a2, ss_ = v(A2, "mover_check/amendment2/mae", ".3f"), v(A2, "mover_check/mae_baseline_same_share", ".3f")
    a1, rg = v(A2, "mover_check/amendment1/mae", ".3f"), v(A2, "mover_check/registered/mae", ".3f")
    dlo2, dhi2 = v(A2, "mover_check/amendment2/difference_ci95/0", ".3f"), v(A2, "mover_check/amendment2/difference_ci95/1", ".3f")
    c.summary("Points a player would add at a particular club", "M0 level × predicted minutes × whom he replaces × club points per goal",
              f"{t(v(MJ, 'training_rows', 'int'))} club-group rows ({t(v(MJ, 'training_clubs', 'int'))} clubs); {t(nmov)} movers",
              f"Minutes MAE {t(a2)} vs {t(ss_)} (same share); difference 95% interval {t(dlo2)} to {t(dhi2)}",
              "Club-grouped 5-fold CV (minutes model); post-hoc mover check")
    CVd = P.load(CV)
    w = CVd[(CVd.player_id == 430774) & (CVd.team_id != 162) & ~CVd.formation_gap.astype(bool)].sort_values("club_points")
    top, low = w.iloc[-1], w.iloc[0]
    wt = f"@player_id=430774&team_id={int(top.team_id)}"
    wl = f"@player_id=430774&team_id={int(low.team_id)}"
    c.what("What a player would add to a particular club. His level per game travels; his minutes, whom he replaces and the club's points per "
           "goal change.",
           "Units: league points per season at that club, with a 90% likely range.")
    c.how(f"Predict his share of the position's minutes; take minutes from weaker players first, then in rotation (never 0); convert the upgrade "
          f"to points with the club's points per goal. Kept minutes model: {t(v(MJ, 'kept', 's'))}.",
          "Club value = Σ<sub>replaced j</sub> (v<sub>90</sub><sup>him</sup> − v<sub>90</sub><sup>j</sup>) × m<sub>j</sub> / 90 × k × b<sub>club</sub>")
    c.why(f"Keep rule for the minutes model: {t(v(MJ, 'keep_rule', 's'))}. Gradient boosting won {t(v(MJ, 'folds_hgb_better', 'int'))} of 5 folds, "
          f"not all, so the simpler baseline was kept. The registered rule (MAE {t(rg)}) and amendment 1 ({t(a1)}) were worse than assuming "
          f"his minutes share stays the same ({t(ss_)}); amendment 2 ({t(a2)}) is about as good as assuming his minutes stay the same.")
    c.results(f"Mover check on {t(nmov)} past transfers (post-hoc, previously used sample): MAE of minutes share {t(a2)} (amendment 2) vs {t(ss_)} "
              f"(same share); the 95% interval of the difference, {t(dlo2)} to {t(dhi2)}, includes 0.",
              m("MAE"),
              {"type": "bars", "title": "Mover check: MAE of minutes share (lower is better)", "lower_better": True,
               "items": [bar("Amendment 2", a2, True), bar("Same share", ss_), bar("Amendment 1", a1), bar("Registered", rg)]})
    c.players([f"Adam Wharton (Crystal Palace) would add most at {t(v(CV, 'team' + wt, 's'))} ({t(v(CV, 'club_points' + wt, '.1f'))} points a season) and least at "
               f"{t(v(CV, 'team' + wl, 's'))} ({t(v(CV, 'club_points' + wl, '.1f'))}).",
               "The difference comes from whom he would replace and how many minutes he would get, not from a different level per game."],
              [f"Wharton at {t(v(CV, 'team' + wt, 's'))}: {t(v(CV, 'club_points' + wt, '.2f'))} points (90% likely range "
               f"{t(v(CV, 'club_points_lo90' + wt, '.2f'))}–{t(v(CV, 'club_points_hi90' + wt, '.2f'))}), predicted minutes {t(v(CV, 'minutes' + wt, ',.0f'))}."],
              "Higher at clubs where he would start and replace weaker players.",
              "It is not validated as a forecast of points, and it assumes he keeps his usual position.")
    c.limits(f"Assumes he keeps his usual position; squads are 2026-27 rounds 1–10; {t(nmov)} movers. {FORMATION_GAPS}", [],
             [f"Amendment 1 and amendment 2 (primary-group depth charts, rotation minutes, formation gaps): {POSTHOC}."])
    cards.append(c)

    # ------------------------------------------------------------------------------------------ 17 gems and bargains
    c = Card("gems", "Hidden gems and bargains", "diamonds", "Exploratory",
             "Exploratory: last season's list did better than other players, but not by enough to prove it.")
    sh, slo, shi = v(PV2, "d_diamonds/retro_check_v2/diamonds/share", ".2f"), v(PV2, "d_diamonds/retro_check_v2/diamonds/ci95/0", ".2f"), v(PV2, "d_diamonds/retro_check_v2/diamonds/ci95/1", ".2f")
    nsh = v(PV2, "d_diamonds/retro_check_v2/non_diamonds/share", ".2f")
    c.summary("Young players worth a look; value for money", "M0 forecast → PAR per 38; points per £10m of cost (registered: estimated fee; app default: fee + a year's wages)",
              f"{t(v(PV2, 'd_diamonds/retro_check_v2/diamonds/n_list', 'int'))} gems in the retro list; {t(v(BG, 'n_with_value', 'int'))} players with an estimated value",
              f"Retro: {t(sh)} of gems reached the top 20% (95% interval {t(slo)}–{t(shi)}) vs {t(nsh)} of others", "Exploratory (retro check)")
    hen = next(k for k, x in P.load(BG)["players"].items() if x.get("tier") == "Bargain" and x["player_id"] != 430774
               and x["value_for_money"] == max(y["value_for_money"] for y in P.load(BG)["players"].values() if y.get("tier") == "Bargain"))
    c.what("Hidden gems: young players outside the big six whose forecast says they are worth a look. Bargains: forecast points per £10m of "
           "cost: the estimated fee (FootballTransfers) as registered; the app's default adds a year's estimated wages (Salary Sport).",
           f"Gem rule: “{t(v(PV2, 'rule/d_diamonds/rule', 's'))}”. Bargain tiers: quartiles of points per £10m (config/bargains.json).")
    c.how("The M0 forecast per 90 becomes points a season over a fringe player (PAR per 38); bargains divide it by the cost (registered: the estimated fee; the app default adds a year's wages).",
          "Value for money = PAR<sub>38</sub> / (estimated value in £m / 10)")
    c.why("Performance first; price, contract and wage come from estimates entered by hand. The tiers were written before any value was entered.")
    c.results(f"Retro check (2024-25 list): {t(v(PV2, 'd_diamonds/retro_check_v2/diamonds/top20', 'int'))} of "
              f"{t(v(PV2, 'd_diamonds/retro_check_v2/diamonds/n_900_next', 'int'))} gems with 900+ minutes next season reached the top 20% "
              f"(share {t(sh)}, 95% interval {t(slo)}–{t(shi)}); others {t(nsh)}. The difference's interval includes 0.",
              m(),
              {"type": "interval", "title": "Share reaching the top 20% next season (95% intervals)", "ref": None,
               "items": [{"label": "Gems", "est": float(sh.value), "lo": float(slo.value), "hi": float(shi.value), "text": sh.text},
                         {"label": "Others", "est": float(nsh.value), "lo": float(v(PV2, 'd_diamonds/retro_check_v2/non_diamonds/ci95/0', '.2f').value),
                          "hi": float(v(PV2, 'd_diamonds/retro_check_v2/non_diamonds/ci95/1', '.2f').value), "text": nsh.text}]})
    c.players([f"Adam Wharton tops the hidden-gem list, but at an estimated £{t(v(BG, 'players/430774/market_value_gbp', '.1f', scale=1e-6))}m (FootballTransfers) he is a "
               f"fair price, not a bargain ({t(v(BG, 'players/430774/value_for_money', '.2f'))} points per £10m of fee).",
               f"Top bargain on the registered fee-only rule: {t(v(BG, f'players/{hen}/player_name', 's'))} ({t(v(BG, f'players/{hen}/club', 's'))}), "
               f"{t(v(BG, f'players/{hen}/value_for_money', '.1f'))} points per £10m of fee."],
              [f"Wharton tier: {t(v(BG, 'players/430774/tier', 's'))}; top bargain tier: {t(v(BG, f'players/{hen}/tier', 's'))}."],
              "FootballTransfers estimates tend to value young players highly, so young players are less likely to show as bargains.",
              "Estimated values are not fees; wages are gross estimates. Players who left the Premier League are excluded from both lists.")
    c.limits("Chosen on performance first; estimated values and wages are third-party estimates.", [], [])
    cards.append(c)

    # ------------------------------------------------------------------------------------------ v4: game state (descriptive) and score-adjusted ratings
    GS = "data/teams_v4/v4_numbers.json"
    c = Card("game_state", "Game state and team behaviour", "gs-within", "Exploratory",
             "Descriptive: how teams change when winning, drawing or losing; no pass mark.")
    V41 = "data/teams_v4_1/v41.json"                                     # v4.1 (post-hoc): robust-only rule, player FDR, manager ranges
    rows41 = P.load(V41)["robust"]["rows"]
    ri = {(r["metric"], r["state"]): i for i, r in enumerate(rows41)}
    rp = lambda mt, st, f="pct": v(V41, f"robust/rows/{ri[(mt, st)]}/{'regression_pct_of_drawing' if f == 'pct' else f}", ".0f" if f == "pct" else ".3f")  # noqa: E731
    cnt = lambda k: v(V41, f"robust/counts/{k}", "int")  # noqa: E731
    sh_l, np_l, qp_l = rp("shots_p90", "leading"), rp("npxg_for_p90", "leading"), rp("npxg_per_shot", "leading")
    c.summary("Shots, xG and style when a team is winning, drawing or losing",
              "Score before every event; within-team regression (state + minute + home + man advantage + opponent strength + team fixed effects), match bootstrap; "
              "each effect also checked within team and minute window (post-hoc, v4.1)",
              f"{t(v(GS, 'matches', 'int'))} matches, every event; reconstructed scores match {t(v(GS, 'score_matches', 'int'))} of them",
              f"Winning: shots {t(sh_l)}%, npxG {t(np_l)}% vs drawing (robust); {t(cnt('robust'))} of 38 effects robust", "Descriptive (no test)")
    c.what("Whether a team is winning, drawing or losing changes how it plays. We label every moment of every match with the score and compare each team with itself.",
           "State from the score before each event (own goals credited to the other team), minute bucket and man advantage; per-90 rates in each state; "
           "weighted least squares within team-season with 1,000 match-bootstrap resamples. v4.1 (post-hoc): every effect is also estimated by a simple "
           "within-team, same-minute-window comparison with its own match bootstrap. Robust = both 90% ranges exclude zero with the same sign; "
           "depends on method = only one does, or they disagree in sign; no clear effect = neither does.")
    c.how("Each team is compared with itself (team fixed effects), because better teams lead more often; minute, home, red cards and opponent strength are held fixed. "
          "Only effects that a second, simpler method confirms are stated as findings.",
          "y<sub>cell</sub> = β<sub>state</sub> + β<sub>minute</sub> + β<sub>home</sub> + β<sub>man</sub> + β<sub>opp</sub> + α<sub>team-season</sub> + ε, weights = minutes")
    c.why("Shots and npxG are shown side by side so that more volume is not mistaken for better chances.")
    i_sl, i_nl = ri[("shots_p90", "leading")], ri[("npxg_for_p90", "leading")]
    c.results(f"Robust (both methods agree): when a team goes ahead, its shots fall by {t(v(V41, f'robust/rows/{i_sl}/regression_pct_of_drawing', '.0f', scale=-1.0))}% "
              f"and its npxG by {t(v(V41, f'robust/rows/{i_nl}/regression_pct_of_drawing', '.0f', scale=-1.0))}% of its drawing level, while each shot is better "
              f"(npxG per shot +{t(qp_l)}%); it has less of the ball and drops deeper. When it goes behind it has more of the ball, presses higher up the pitch, holds a higher block "
              f"and concedes fewer shots and less npxG. Depends on method: the rise in shots and npxG when losing "
              f"({t(rp('shots_p90', 'trailing'))}% and {t(rp('npxg_for_p90', 'trailing'))}% in the regression, but not in the simple check). "
              f"Of 38 effects (19 measures × winning / losing), {t(cnt('robust'))} are robust, {t(cnt('depends on method'))} depend on method and "
              f"{t(cnt('no clear effect'))} show no clear effect. Share of team-minutes: drawing {t(v(GS, 'share/drawing', '.3f'))}, leading by 1 "
              f"{t(v(GS, 'share/leading_1', '.3f'))}, by 2+ {t(v(GS, 'share/leading_2plus', '.3f'))}.",
              m())
    dep = [f"{rows41[i]['label_metric']}, {STATE_W[rows41[i]['state']]}: regression {t(v(V41, f'robust/rows/{i}/regression', '.3f'))} "
           f"({t(v(V41, f'robust/rows/{i}/regression_lo90', '.3f'))} to {t(v(V41, f'robust/rows/{i}/regression_hi90', '.3f'))}); simple check "
           f"{t(v(V41, f'robust/rows/{i}/check', '.3f'))} ({t(v(V41, f'robust/rows/{i}/check_lo90', '.3f'))} to {t(v(V41, f'robust/rows/{i}/check_hi90', '.3f'))}): depends on method"
           for i, r in enumerate(rows41) if r["label"] == "depends on method"]
    c.players(["Look at a club's Teams & styles page to see how it plays when ahead, level and behind."],
              ["Ranges are 90% match-bootstrap intervals (change per 90 vs drawing)."] + dep,
              "A big change when losing can mean a plan B, or simply more time against deep blocks.",
              "The score is not randomly assigned: these are associations, not causes. The trailing-team rise in shots and xG depends on method "
              "(it needs the opponent-strength, home and red-card terms), so it is not stated as a finding.")
    c.limits("Thin cells in the 2+ goal states; substitutions are not modelled; the robust-only rule and the second method were added after the v4 "
             "results (post-hoc, config/game_state_v41_posthoc.json).", [], ["v4.1 robust-only rule (post-hoc)"])
    cards.append(c)
    c = Card("score_adjusted", "Score-adjusted team ratings", "gs-adjusted", v(GS, "cv/verdict", "s").value,
             f"{v(GS, 'cv/verdict', 's').value}: adjusted ratings beat raw ratings in {v(GS, 'cv/folds_better', 'int').value} of 5 folds (all 5 needed); shown only as exploratory.")
    c.summary("Team style and npxG share reweighted to league-average time winning, drawing and losing", "Reweighting over 18 state × minute cells, with a registered fallback",
              "2024-25 + 2025-26, match-grouped 5-fold CV", f"Next-match npxG share RMSE, adjusted better in {t(v(GS, 'cv/folds_better', 'int'))} of 5 folds",
              f"Pre-registered (sha256 {t(v(GS, 'prereg_settings_sha256', 'sha12'))}); held-out test on 2026-27 rounds 11+ pending")
    c.what("Teams that lead a lot look passive and teams that trail a lot look adventurous. This rating asks what a team would look like with league-average game states.",
           "adjusted = Σ<sub>c</sub> W<sub>c</sub> v̂<sub>c</sub>, W<sub>c</sub> = league share of minutes in cell c; v̂<sub>c</sub> falls back to the state, then the overall value, plus league offsets, under 45 minutes.")
    c.how("Registered before results: predictors use only earlier training-fold matches of the same season; OLS on team and opponent rating and home; RMSE per held-out fold.",
          "Keep if RMSE<sub>adjusted</sub> < RMSE<sub>raw</sub> in all 5 folds (primary target: next-match npxG share)")
    c.why("If adjusting for game state does not predict better, raw ratings stay the default.")
    fold_txt = "; ".join(f"fold {k}: raw {t(v(GS, f'cv/primary/{k}/rmse_raw', '.4f'))}, adjusted {t(v(GS, f'cv/primary/{k}/rmse_adjusted', '.4f'))}" for k in range(5))
    c.results(f"Primary (next-match npxG share RMSE) {fold_txt}. Secondary: adjusted better on the possession and defensive-height axes in "
              f"{t(v(GS, 'cv/secondary/axis1/folds_adjusted_better', 'int'))} and {t(v(GS, 'cv/secondary/axis2/folds_adjusted_better', 'int'))} of 5 folds.",
              m("RMSE"))
    c.players(["Adjusted numbers appear only behind a 'Score-adjusted (exploratory)' switch on the Teams & styles pages."], ["Raw is the default."],
              "Frequent leaders (Arsenal, Liverpool 2024-25) sit higher up the pitch once adjusted.", "The adjustment did not pass its test; do not rank teams by it.")
    c.limits("The held-out test on 2026-27 rounds 11+ (50+ matches) is registered but not run.", ["Held-out test: 2026-27 rounds 11+, at least 50 matches"], [])
    cards.append(c)

    if json.loads((ROOT / V41).read_text(encoding="utf-8"))["players"]["n_survivors"] != 0:   # the wording below assumes no survivors
        raise SystemExit("player_game_state card: shifts survive the FDR correction; rewrite the card before regenerating")
    c = Card("player_game_state", "Players by game state", "gs-players", "Exploratory",
             "Exploratory. No player's numbers change clearly once game state is accounted for (false-discovery-rate correction, post-hoc).")
    c.summary("A player's per-90 numbers reweighted to league-average time winning, drawing and losing",
              "Same reweighting as the team ratings, per player; 90% match bootstrap; Benjamini–Hochberg at 10% across players (post-hoc, v4.1)",
              f"{t(v(V41, 'players/units', 'int'))} player-seasons with 900+ minutes ({t(v(V41, 'players/players', 'int'))} players)",
              f"Shifts surviving the correction: {t(v(V41, 'players/n_survivors', 'int'))}", "Exploratory (no test)")
    c.what("Would a player look different if his team had spent a normal amount of time winning and losing? We recompute his numbers as if it had.",
           "Adjusted per 90 = Σ<sub>c</sub> W<sub>c</sub> v̂<sub>c</sub> over 18 state × minute cells; shift = adjusted − raw; p-value from 1,000 resamples of his "
           "matches (+1 correction, amendment 1); Benjamini–Hochberg, false discovery rate 10%, across players for each of the seven measures.")
    c.how("With hundreds of players, some ranges exclude zero by chance alone, so the list is corrected for the number of players tested.",
          "reject H<sub>(k)</sub> for k ≤ max{k : p<sub>(k)</sub> ≤ 0.10 · k / m}")
    c.why("A one-in-ten chance per player would otherwise produce dozens of false 'movers'.")
    c.results(f"{t(v(V41, 'players/headline', 's'))} Before correction, {t(v(V41, 'players/metrics/shots_p90/range_excludes_zero_uncorrected', 'int'))} of "
              f"{t(v(V41, 'players/metrics/shots_p90/tests', 'int'))} shot ranges excluded zero, fewer than the "
              f"{t(v(V41, 'players/metrics/shots_p90/expected_by_chance_uncorrected', '.0f'))} expected by chance; after correction none survive on any measure.",
              m())
    c.players([f"Bruno Fernandes: {t(v(V41, 'players/bruno/text', 's'))}"],
              ["The uncorrected list of the biggest shifts is kept in the report, labelled 'uncorrected, likely noise'."],
              "Read the adjusted numbers as a check that a player's profile is his own, not as a new rating.",
              "It does not say any player is better or worse than his numbers; nothing here changes PAR, OVR, cards or bargains.")
    c.limits("The correction was added after the v4 results (post-hoc); with 1,000 resamples the smallest possible p is 0.002, so the test has "
             "limited resolution. Sensitivity checks in the report give the same conclusion for outfield players.", [], ["v4.1 FDR correction and amendment 1 (post-hoc)"])
    cards.append(c)

    how_we_test = {
        "plain": ["Before a test, we write down what counts as success and save it with a fingerprint (pre-registration), so the pass mark cannot "
                  "move after we see the result.",
                  "Every model is compared with a simple baseline, such as the league average or a distance-and-angle model. If it does not beat the "
                  "baseline, we do not use it: a complicated model that is no better than a simple one only adds ways to be wrong.",
                  "The final test uses matches the model never saw (2026-27 rounds 1–10), and it is run once."],
        "technical": ("Confirmatory tests are registered as hashed configurations before outcome data are read. Development uses 5-fold "
                      "cross-validation grouped by match (or club), so correlated events never straddle folds. A challenger is kept only if its "
                      "loss is lower in all 5 folds and its calibration error is no worse than the baseline's + 0.002; otherwise the simpler model "
                      "stays. Held-out matches (2026-27 rounds 1–10) are scored once per registered test; later challengers wait for rounds 11 "
                      "onwards. Changes made after seeing results are labelled post-hoc and are never used to claim a pass."),
    }
    glossary = [
        ("Log loss", "How wrong the predicted chances were, punishing confident mistakes.", "−(1/N) Σ [y<sub>i</sub> log p<sub>i</sub> + (1 − y<sub>i</sub>) log(1 − p<sub>i</sub>)].", "Lower is better; compare with a baseline on the same data."),
        ("Calibration error (ECE)", "Whether events predicted at 20% happen about 20% of the time.", "Σ<sub>b</sub> (n<sub>b</sub>/N) |observed<sub>b</sub> − predicted<sub>b</sub>| over probability bins.", "Close to 0."),
        ("AUC", "How well the model ranks events above non-events.", "Area under the ROC curve.", "0.5 = guessing, 1 = perfect; 0.75+ is good for football events."),
        ("Brier score", "Average squared gap between predicted chance and what happened.", "(1/N) Σ (p<sub>i</sub> − y<sub>i</sub>)<sup>2</sup>.", "Lower is better."),
        ("RMSE", "Typical size of an error, with big errors counting more.", "√[(1/N) Σ (actual − predicted)<sup>2</sup>].", "Lower is better, in the unit of the target."),
        ("MAE", "Typical size of an error.", "(1/N) Σ |actual − predicted|.", "Lower is better, in the unit of the target."),
        ("Spearman correlation", "Whether two measures put players in the same order.", "Pearson correlation of the ranks.", "1 = same order, 0 = unrelated."),
        ("Reliability (split-half, Spearman–Brown)", "Whether a measure repeats: his number in one half of the season predicts the other half.", "r between alternate-match halves, stepped up: 2r / (1 + r).", "0.4+ is usable here; 0.7+ is reliable."),
        ("Adjusted Rand index (ARI)", "How similar two groupings of the same players are.", "Pair-counting agreement corrected for chance.", "1 = identical, 0 = chance; 0.75+ counted as stable."),
        ("First-stage F", "Whether an instrument actually moves the thing it is meant to move.", "F statistic of the instruments in the first-stage regression.", "Above about 10; below that the instrument is weak."),
        ("Percentile", "Share of comparable players he is above.", "100 × (peers below + ½ peers equal) / peers, same group and season, 900+ minutes.", "50 is the middle; flags start at 85."),
        ("90% likely range", "The range the true value falls in 9 times out of 10. Shown as 'likely between A and B'.", "5th and 95th percentiles of bootstrap or Monte Carlo draws.", "Narrower is more certain."),
        ("95% confidence interval", "The range used to decide a test: if it excludes 0, the effect is clear.", "2.5th and 97.5th percentiles (bootstrap) or estimate ± 1.96 SE.", "Excluding 0 means the effect is distinguishable from none."),
        ("Bootstrap", "Re-running a calculation on many resampled versions of the data to see how much it could vary.", "Resampling units with replacement (players, matches or team-seasons).", "More resamples give stabler ranges."),
        ("Baseline", "The simple model a new model must beat.", "Registered before the test: e.g. league rate, distance + angle, pass-type rate, last-5 mean.", "A model that does not beat it is not used."),
        ("Cross-validation (match-grouped)", "Testing on parts of the data held back in turn, keeping whole matches together.", "5 folds; each match is in exactly one validation fold.", "Every fold must agree for a model to be kept."),
        ("Held-out test", "A final check on matches the model never saw.", "2026-27 rounds 1–10, scored once per registered test.", "Passed or failed once; no re-runs."),
        ("Pre-registration", "Writing the test and its pass mark down before looking at the result.", "A hashed config committed before outcome data are read.", "Every confirmatory verdict here has one."),
        ("Post-hoc", "A change made after seeing results.", "Labelled in the report; never used to claim a pass.", "Treat as exploratory."),
        ("Keep rule", "A new model is used only if it beats the simpler one every time.", "Lower loss in all 5 folds and ECE ≤ baseline ECE + 0.002.", "All folds better; otherwise the simpler model stays."),
        ("Per 90", "A count scaled to a full match, so players with different minutes compare fairly.", "count / minutes × 90.", "Only meaningful with enough minutes (we use 900+)."),
        ("Turnover cost", "How much danger a player's lost balls hand the opponent, by where and how he loses the ball.", "Σ expected npxG conceded after his turnovers, per 90 or per 100 touches.", "Lower is better; compare within a position."),
        ("Game state", "Whether a team is winning, drawing or losing at that moment.", "Goal difference before the event (own goals to the other team), from each team's view; buckets: +2 or more, +1, 0, −1, −2 or less.", "Compare a team with itself across states."),
        ("npxG per shot", "Average quality of a team's chances.", "Non-penalty xG / non-penalty shots (xg-v1.2).", "Higher = better chances; about 0.10 in this league."),
        ("npxG share", "Share of the match's chance quality a team created.", "npxG for / (npxG for + npxG against).", "0.5 = even; above 0.5 = the better side."),
        ("Big chance", "A shot with a high chance of scoring.", "Non-penalty shot with xg-v1.2 ≥ 0.3.", "More is better for attacks, worse for defences."),
        ("Score-adjusted", "What a team's numbers would look like with league-average time winning, drawing and losing.", "Σ<sub>c</sub> W<sub>c</sub> v̂<sub>c</sub> over 18 state × minute cells (registered fallback under 45 minutes).", "Exploratory here: it failed its pre-registered test."),
        ("PAR / PAA", "League points over a fringe player (PAR) or an average regular (PAA).", "(v<sub>90</sub> − r<sub>90</sub>) × minutes/90 × k × b.", "Higher is better; a season total."),
    ]
    limitations = {"formation_gaps": FORMATION_GAPS}
    doc = {"note": "Generated by src/model_results_v32.py; every number read from a saved file (see provenance).",
           "columns": ["Model", "What it predicts or measures", "Method", "Data and sample", "Key metric vs best baseline", "Validation", "Verdict", "Report"],
           "cards": [c.d for c in cards], "how_we_test": how_we_test, "limitations": limitations,
           "glossary": [{"term": a, "plain": b, "technical": c_, "good": d} for a, b, c_, d in glossary],
           "provenance": [{"id": n.id, "text": n.text, "kind": n.kind, "src": n.src, "field": n.field, "fmt": n.fmt, "scale": n.scale,
                           **({"col": n.col, "func": n.func, "where": n.where, "path": n.path} if n.kind == "agg" else {}),
                           **({"pattern": n.pattern, "group": n.group, "field0": n.field0} if n.kind == "regex" else {})} for n in P.items]}
    OUT.write_text(json.dumps(doc, indent=1, ensure_ascii=False, default=str) + "\n", encoding="utf-8", newline="\n")
    print(f"{len(cards)} cards, {len(glossary)} glossary terms, {len(P.items)} numbers -> {OUT}")


if __name__ == "__main__":
    build()
