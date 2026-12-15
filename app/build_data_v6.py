"""App v6 export: view models for finishing, win probability / clutch / pressure, set pieces, low-block profiles and tactic fit
-> app/data/v6/ (+ meta.json with sha256 of every source and output).

    python app/build_data_v6.py

Inputs: data/v6/* (src/v6_finishing.py, src/v6_pressure.py, src/v6_setpieces.py, src/v6_profiles.py) and the frozen units
(data/positions/units.parquet) for each player's position group. Every number in the app's v6 panels is read from these files.
Players by player_id. Nothing outside app/data/v6/ is written.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import v6_common as c  # noqa: E402

SRC = ROOT / "data" / "v6"
DST = ROOT / "app" / "data" / "v6"
SEASONS = ["2024-25", "2025-26", "2026-27"]
ATTACK = {"W", "AM", "ST"}
MID_ATT = {"W", "AM", "ST", "DM/CM"}
TACTIC_LABEL = {"HIGH_PRESS_433": "High press 4-3-3", "LOW_BLOCK_541": "Low block 5-4-1", "COUNTER_442": "Counter-attacking (style only)"}   # amendment 2 labels
A2 = json.loads((ROOT / "config" / "v6_amendment_2.json").read_text(encoding="utf-8"))
TACTIC_NOTE = {"COUNTER_442": A2["amendment"]["LABELS"]["COUNTER_442_note"]}
FIT_WORDING = A2["amendment"]["TACTIC_FIT_STYLE_SHAPE"]["wording"]
TOO_FEW = A2["amendment"]["TACTIC_FIT_STYLE_SHAPE"]["too_few_message"]
STYLE_LABEL = {"def_height_m": "defensive height", "press_share": "share of defending in the attacking third", "pass_length_m": "pass length",
               "long_pass_share": "share of long passes", "pass_forward_m": "directness (forward distance per pass)", "cross_share": "share of crosses",
               "carry_share": "share of carries", "aerial_share": "share of aerial duels", "tempo_s": "time on the ball",
               "own_third_share": "share of actions in his own third", "final_third_share": "share of actions in the final third",
               "box_share": "share of actions in the box"}
SLOT_LABEL = {"GK": "goalkeeper", "CB": "centre-back", "FB": "full-back", "WB": "wing-back", "CM": "central midfielder", "W": "winger",
              "WM": "wide midfielder", "ST": "striker"}
PROFILE_LABEL = {"technical_retainer": "Technical retainer", "counter_launcher": "Counter launcher", "defensive_base": "Defensive base"}
_SET = json.loads((ROOT / "config" / "v6_amendment_2_settings.json").read_text(encoding="utf-8"))
assert hashlib.sha256(json.dumps(_SET["rules"], sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")).hexdigest() == _SET["settings_sha256"]
FITS_MIN = int(_SET["rules"]["fits_tactic_threshold"]["value"])   # the "Fits tactic" filter (user setting, config/v6_amendment_2_settings.json)
GK_FIT_MESSAGE = "Tactic fit isn't available for goalkeepers: too few distinct style measures to build a reliable profile."
BORDERLINE_FMT = "Borderline: reliability {rel:.2f}, just above the {thr:.1f} threshold; a confirmatory test is pending."

PRESSURE_LABEL = {"npxg": "npxG", "xa": "xA", "box_touches": "box touches", "shots": "shots", "sca": "shot-creating actions",
                  "prog_actions": "progressive actions"}
SITUATION_LABEL = {"late": "Late (minute 70+, drawing or losing)", "six_pointer": "Six-pointers (both teams in the bottom six)",
                   "vs_top6": "Against the top six"}
SITUATION_WORD = {"corner": "Corner", "other set piece": "Free kick or throw-in into the box", "direct free kick": "Direct free kick"}
SP_LABEL = {
    "set_pieces_taken_p90": ("Set pieces taken per 90", "taking"), "corners_taken_p90": ("Corners taken per 90", "taking"),
    "sp_xa_p90": ("Set-piece xA per 90", "taking"), "sp_xa_per_delivery": ("Set-piece xA per delivery", "taking"),
    "sp_chances_p90": ("Chances created from set pieces per 90", "taking"), "dfk_shots_p90": ("Direct free-kick shots per 90", "taking"),
    "dfk_xg_p90": ("Direct free-kick xG per 90", "taking"),
    "sp_shots_p90": ("Set-piece shots per 90", "attacking"), "sp_npxg_p90": ("Set-piece xG per 90", "attacking"),
    "sp_headers_won_opp_box_p90": ("Headers won in the opponent box at set pieces per 90", "attacking"),
    "sp_goals_p90_shrunk": ("Set-piece goals per 90 (shrunk)", "attacking"),
    "sp_aerials_won_own_box_p90": ("Aerials won in his own box at set pieces per 90", "defending"),
    "sp_clearances_p90": ("Set-piece clearances per 90", "defending"), "sp_gk_claims_p90": ("Claims and punches at set pieces per 90", "defending"),
}
# set-piece sections relevant to each position group (v6_definitions set_pieces.groups)
SP_SECTIONS = {"GK": ["defending"], "CB": ["taking", "attacking", "defending"], "DM/CM": ["taking", "attacking", "defending"],
               "FB": ["taking", "attacking"], "AM": ["taking", "attacking"], "W": ["taking", "attacking"], "ST": ["taking", "attacking"]}
SP_GK_ONLY = {"sp_gk_claims_p90"}
SP_DEF_OUTFIELD = {"sp_aerials_won_own_box_p90", "sp_clearances_p90"}
LOWBLOCK_LINES = {"technical_retainer": "keeps the ball under pressure: completes harder passes and gives little away",
                  "counter_launcher": "moves the ball forward quickly once it is won",
                  "defensive_base": "wins the ball back and is hard to get past"}
MEASURE_LABEL = None


def plain_keys(text: str) -> str:
    """Replace measure keys in a definitions note with their labels (no raw keys on pages); '(key)' after a name is dropped."""
    text = re.sub(r"\s*\(([a-z0-9]+_[a-z0-9_]+)\)", lambda m: "" if m.group(1) in MEASURE_LABEL else m.group(0), text)
    return re.sub(r"\b[a-z0-9]+_[a-z0-9_]+\b", lambda m: MEASURE_LABEL.get(m.group(0), m.group(0)).lower() if m.group(0) in MEASURE_LABEL else m.group(0), text)


def measure_labels() -> dict:
    p = ROOT / "app" / "content" / "metric_labels.json"
    d = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    out = {}
    for k, v in d.get("metrics", {}).items():
        out[k] = v if isinstance(v, str) else (v.get("label") or v.get("name") or k) if isinstance(v, dict) else k
    return out


def f(x, k=3):
    if x is None:
        return None
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return None if not np.isfinite(x) else round(x, k)


def sp_relevant(group: str) -> list:
    secs = SP_SECTIONS.get(group, [])
    out = []
    for m, (_, sec) in SP_LABEL.items():
        if sec not in secs:
            continue
        if m in SP_GK_ONLY and group != "GK":
            continue
        if group == "GK" and m not in SP_GK_ONLY and m not in SP_DEF_OUTFIELD:
            continue
        out.append(m)
    return out


# v6.3: plain meanings for table-column tooltips (app/web/js/meanings.js), from the one label map plus the set-piece measures and columns
SP_MEANING = {
    "Set pieces taken": "Corners, free kicks and throw-ins into the box he delivered this season",
    "Set pieces taken per 90": "Corners, free kicks and throw-ins into the box he delivers per 90 minutes",
    "Corners taken": "Corners he took this season", "Corners taken per 90": "Corners he takes per 90 minutes",
    "Set-piece xA per 90": "Expected assists from his set-piece deliveries per 90: the xG of the shots his deliveries set up",
    "Set-piece xA per delivery": "Expected assists per set piece he delivers (players with 20+ deliveries)",
    "Chances created from set pieces per 90": "Shots his set-piece deliveries set up per 90",
    "Direct free-kick shots": "Shots he took straight from a free kick this season", "Direct free-kick shots per 90": "Shots straight from a free kick per 90",
    "Direct free-kick xG per 90": "Expected goals of his direct free-kick shots per 90",
    "Set-piece shots per 90": "Shots he takes within 10 seconds of a set-piece delivery, per 90",
    "Set-piece xG per 90": "Non-penalty expected goals from his set-piece shots per 90",
    "Headers won in the opponent box per 90": "Aerial duels he wins in the opponent's box at set pieces, per 90",
    "Set-piece goals": "Goals he scored from set pieces this season",
    "Set-piece goals per 90 (shrunk)": "Set-piece goals per 90, pulled toward the average because goals are rare (noisy)",
    "Aerials won in own box per 90": "Aerial duels he wins in his own box at opponents' set pieces, per 90",
    "Set-piece clearances per 90": "Clearances he makes at opponents' set pieces, per 90",
    "Goalkeeper claims per 90": "Crosses he claims or punches at opponents' set pieces, per 90",
    "Claims and punches at set pieces": "Crosses he claimed or punched at opponents' set pieces this season (counted together)",
    "Claims and punches at set pieces per 90": "Crosses he claims or punches at opponents' set pieces, per 90 (counted together)",
    "Set-piece npxG": "Non-penalty expected goals from the team's set pieces this season",
    "Set-piece npxG per 90": "Non-penalty expected goals from the team's set pieces per match",
    "Set-piece goals per 90": "Goals from the team's set pieces per match",
    "Set-piece npxG conceded": "Non-penalty expected goals the team allowed from opponents' set pieces this season",
    "Set-piece npxG conceded per 90": "Non-penalty expected goals allowed from opponents' set pieces per match",
    "Set-piece goals conceded": "Goals the team conceded from set pieces this season", "Set-piece goals conceded per 90": "Goals conceded from set pieces per match",
    "npxG per corner": "Expected goals the team creates per corner it takes", "npxG per free kick": "Expected goals the team creates per free kick it takes",
    "npxG conceded per corner": "Expected goals the team allows per corner it concedes", "npxG conceded per free kick": "Expected goals the team allows per free kick it concedes",
    "Share of goals from set pieces": "Set-piece goals as a share of all its non-penalty goals",
    "Share of npxG from set pieces": "Set-piece npxG as a share of all its non-penalty xG"}


def write_meanings():
    lab = json.loads((ROOT / "app" / "content" / "metric_labels.json").read_text(encoding="utf-8"))["metrics"]
    M = {v["label"].lower(): v["meaning"] for v in lab.values() if v.get("label") and v.get("meaning")}
    M.update({k.lower(): v for k, v in SP_MEANING.items()})
    body = json.dumps(dict(sorted(M.items())), ensure_ascii=False, indent=0)
    (ROOT / "app" / "web" / "js" / "meanings.js").write_text(
        "// Generated by app/build_data_v6.py (v6.3) from app/content/metric_labels.json and the set-piece measures: lower-case column label -> plain meaning.\n"
        f"export const MEANINGS = {body};\n", encoding="utf-8", newline="\n")


def cards(Mo, FS, WP, CS, PT, SS, PS, hashes):
    """/models cards (six-section format, as app/content/model_results_v32.json), glossary entries and /results findings."""
    preg = hashes["v6_prereg.json"]["settings_sha256"]
    dfn = hashes["v6_definitions.json"]["settings_sha256"]
    pend = [Mo["pending"]]
    amend = ["Amendment 1 (before the Gaussian-model results): Gaussian mixed models fitted with an own numpy/scipy implementation because statsmodels fails to import with the installed scipy."]
    reg = f"Pre-registration config/v6_prereg.json (sha256 {preg[:12]}…); definitions config/v6_definitions.json (sha256 {dfn[:12]}…)."
    fm = FS["models"]
    pr = lambda p: "below 0.001" if p < 0.001 else f"{p:.3f}"  # noqa: E731

    def card(id_, title, verdict, vline, what_s, what_a, how, why, rtext, chart, pl_s, pl_a, read, not_say, lim, measures, method, metric, validation, formula=None):
        return {"id": id_, "title": title, "verdict": verdict, "verdict_line": vline, "what": {"scout": what_s, "analyst": what_a}, "how": how, "formula": formula,
                "why": why, "results": {"text": rtext, "metrics": [], "chart": chart}, "players": {"scout": pl_s, "analyst": pl_a, "read": read, "not_say": not_say},
                "limits": {"text": lim + " " + reg, "pending": pend if id_ in ("v6-finishing", "v6-pressure") else [], "amendments": amend if id_ in ("v6-finishing", "v6-pressure") else []},
                "summary": {"measures": measures, "method": method, "data": "2024-25 + 2025-26 pooled (2026-27 rounds 1-10 descriptive)", "metric": metric,
                            "validation": validation, "verdict": verdict},
                "report_href": "/report#v6", "card_href": f"/models#m-{id_}"}
    out = []
    real = [k for k in ("OUTCOME", "EXECUTION", "ON_TARGET") if fm[k]["real"]]
    out.append(card("v6-finishing", "Finishing (multilevel)", "Passed" if real else "Failed",
        ("Shot execution passed: players differ in how well they strike the ball, and it repeats. " if fm["EXECUTION"]["real"] else "") +
        ("Finishing (goals vs xG) did not: " if not fm["OUTCOME"]["real"] else "Finishing passed. ") +
        ("on two seasons, goals above xG is not a reliable player skill." if not fm["OUTCOME"]["real"] else ""),
        "Whether a player turns chances into goals better than expected, split into shot selection, finishing, shot execution and hitting the target.",
        f"Three random-intercept models on {FS['n_shots']:,} non-penalty shots: goal ~ logit(xG) + player; (PSxG − xG) per shot on target ~ player; on target ~ logit(xG) + player.",
        "Each player gets an effect pulled toward zero by how much evidence he has (shrinkage). A skill counts as real only if the spread between players is supported by a likelihood-ratio test (p &lt; 0.05) and the shrunk estimates repeat across odd and even matches (reliability ≥ 0.4).",
        "Raw goals minus xG mixes skill with luck. A multilevel model separates the two and says how much of the spread is real.",
        " ".join(f"{r['model']}: variance test p {r['p'] or '–'}, reliability {r['reliability']} → {r['verdict']}." for r in Mo["finishing"]["rows"]),
        {"type": "bars", "title": "Split-half reliability of each finishing layer", "items": [{"label": r["model"].split(" (")[0], "value": max(0.0, r["reliability"] or 0), "text": f"{(r['reliability'] or 0):.2f}", "model": r["verdict"] in ("real skill", "used")} for r in Mo["finishing"]["rows"]], "ref": 0.4, "lower_better": False},
        ["Judge shooters on shot selection and (if it passed) shot execution, not on goals minus xG.", "A 'clinical finisher' label appears only if the finishing test passed; it did not." if not fm["OUTCOME"]["real"] else "Clinical finishers are flagged only where the whole 90% range is above 0."],
        [f"Labels given: clinical finisher {FS['labels']['n_clinical_finisher']}, strong striker of the ball {FS['labels']['n_strong_striker']}."],
        "Ranges are 90% posterior ranges. 'Noisy' layers are shown for context only.", "It does not say that a hot streak will continue.",
        "PSxG v2's model test is pending, so execution is labelled. Shots are pooled over clubs and seasons.", "Finishing, execution, shot selection", "Logistic and Gaussian random-intercept models (ML)", "LRT p, split-half reliability", "Pre-registered rule"))
    W = Mo["wp"]
    out.append(card("v6-wp", "Win probability and clutch value", "Passed" if W["kept"] == "full" else "Failed", W["verdict"],
        "The chance of a win, draw or loss at any minute, and how much a goal at that moment would change a team's expected points (leverage).",
        "Multinomial logistic regression on score difference, minute, man advantage and pre-match Elo (earlier results only), one row per match-minute.",
        "Fitted on development matches; compared with a score-and-minute baseline by 5-fold cross-validation grouped by match. Leverage = E[points if his team scores now] − E[points now], with E = 3·P(win) + P(draw). Clutch value = his leverage-weighted (npxG + xA) per 90 minus his usual rate, shrunk toward the average.",
        "Leverage needs probabilities that know the score, the clock, red cards and team strength.",
        f"Log loss {W['logloss_full']} (full) vs {W['logloss_baseline']} (baseline), better in {sum(1 for f_ in W['folds'] if f_['full_better'])} of 5 folds; calibration error {W['calibration_full']} vs {W['calibration_baseline']}. Clutch: {CS['statement']} Split-half reliability of raw clutch value {Mo['clutch']['reliability']}.",
        {"type": "pairs", "title": "Log loss by fold (lower is better)", "items": [{"label": f"Fold {f_['fold']}", "model": {"value": f_["logloss_full"], "text": f"{f_['logloss_full']:.3f}", "label": "full"}, "base": {"value": f_["logloss_baseline"], "text": f"{f_['logloss_baseline']:.3f}", "label": "baseline"}} for f_ in W["folds"]], "lower_better": True},
        ["Clutch value is descriptive: most ranges include zero."], [f"Mean leverage per team-minute {W['mean_leverage']} expected points."],
        "A positive clutch value means a larger share of his output came when a goal mattered most.", "It does not say he will do it again: clutch value repeats poorly.",
        "Team strength is a simple Elo; the model ignores substitutions and in-match momentum.", "Win/draw/loss probability, leverage, clutch value", "Multinomial logistic regression", "Log loss, calibration error", "5-fold match-grouped CV vs baseline"))
    P = Mo["pressure"]
    a2p = P["amendment_2_sha256"]
    out.append(card("v6-pressure", "Pressure (multilevel)", "Passed" if P["any_list"] else ("Exploratory" if P["any_pass"] else "Failed"),
        ("Registered test: players differ under pressure in " + ", ".join(P["passing"]) + ". " if P["any_pass"] else P["statement"] + " ") +
        ("Amendment 2 (post-hoc proportional check): the difference holds for " + ", ".join(P["lists_shown"]) + "." +
         "".join(f" {m}: {t}" for m, t in P["borderline"].items()) if P["any_list"]
         else "Amendment 2 (post-hoc proportional check): " + P["no_list_statement"]),
        "Whether some players raise (or lower) their output when the stakes are high.",
        f"Weighted linear mixed model per measure on {P['n_cells']:,} player × match × game-state cells ({P['n_players']} attackers and midfielders): rate ~ pressure + minute bucket + opponent Elo + home + player intercept + player slope on pressure.",
        "Pressure = his team's leverage in that spell, standardised. A player 'differs under pressure' on a measure only if the random-slope variance is supported (LRT, p &lt; 0.05) and the slopes repeat across odd and even matches (reliability ≥ 0.4).",
        "A random slope per player is the direct test of 'some players respond to pressure differently'.",
        " ".join(f"{r['measure']}: league effect {r['league_effect']} per SD of pressure (90% {r['lo']} to {r['hi']}), slope variance p {r['p']}, slope reliability {r['reliability']} → {r['verdict']}." for r in P["rows"]),
        {"type": "interval", "title": "League-wide change per SD of pressure (per 90)", "items": [{"label": r["measure"], "est": r["league_effect"], "lo": r["lo"], "hi": r["hi"], "text": f"{r['league_effect']:+.3f}"} for r in P["rows"]], "ref": 0},
        ["The Transfer Room shows a 'pressure performers' list only for measures that also pass the amendment 2 proportional check."],
        ["Registered fit, intercept–slope correlation: " + ", ".join(f"{r['measure']} {r['re_corr']:+.2f}" for r in P["rows"] if r["re_corr"] is not None) +
         ". For npxG, xA and shots the slope reliability was high but the variance test failed: their slopes were a fixed multiple of the intercepts (correlation ±1), so the halves agreed on volume, not on a separate slope."]
        + ["Amendment 2 (post-hoc; Poisson model with offset for minutes, so a rise in proportion to a player's usual output is not counted as a difference): "
           + " ".join(f"{r['measure']}: registered {r['registered_verdict']} (correlation {r['registered_corr']:+.2f}); proportional fit slope variance p {r['p']}, "
                      f"reliability {r['reliability']}, correlation {r['corr']:+.2f} → {r['final']}" + (f" ({'; '.join(r['fails'])})" if r["fails"] else f" ({r['n_performers']} players)") + "."
                      for r in P["amendment_rows"])],
        "Treat every player's under-pressure numbers as descriptive.", "It does not say pressure has no effect on the league as a whole: see the league-wide effects.",
        "Cells are short spells, so per-90 rates are noisy; weights are minutes.", "Six attacking output measures", "Weighted linear mixed model, random slopes (ML); amendment 2: Poisson mixed model (Laplace)", "LRT p, slope reliability, intercept–slope correlation", "Pre-registered rule + post-hoc amendment 2"))
    out[-1]["limits"]["amendments"] = amend + [f"Amendment 2 (post-hoc, written after the v6 results and committed before recomputing; config/v6_amendment_2.json sha256 {a2p[:12]}…): "
                                              "a proportional (Poisson, offset log minutes) refit of the measures that passed; a performers list is shown only if its slope variance is supported, "
                                              "the slopes repeat (reliability ≥ 0.4) and the intercept–slope correlation lies within ±0.7."]
    H = Mo["setpieces"]["hypothesis"]
    out.append(card("v6-setpieces", "Set pieces", "Passed" if H["xg"]["verdict"].startswith("supported") or H["goals"]["verdict"].startswith("supported") else "Exploratory",
        f"xG share: {H['xg']['verdict']}; goals share: {H['goals']['verdict']}.",
        "Who takes set pieces, who attacks and defends them, and how much teams rely on them.",
        "Corners (CornerTaken), free kicks (FreekickTaken / IndirectFreekickTaken) and throw-ins into the box; penalties excluded; a 10-second window after each delivery for headers, clearances and claims.",
        "Each player measure is used for judgements only if its odd/even split-half reliability is at least 0.4. Team test: bottom-half minus top-half share of non-penalty goals (and npxG) from set pieces, 90% interval by match bootstrap.",
        "Set pieces are a large, separate part of the game that open-play models miss.",
        f"Bottom half {100 * H['xg']['bottom_half_share']:.1f}% vs top half {100 * H['xg']['top_half_share']:.1f}% of npxG from set pieces (difference {100 * H['xg']['difference']:.1f} points, 90% {100 * H['xg']['lo90']:.1f} to {100 * H['xg']['hi90']:.1f}); goals {100 * H['goals']['bottom_half_share']:.1f}% vs {100 * H['goals']['top_half_share']:.1f}% (90% {100 * H['goals']['lo90']:.1f} to {100 * H['goals']['hi90']:.1f}). Noisy measures: " + (", ".join(r["measure"] for r in Mo["setpieces"]["rows"] if r["status"] == "noisy") or "none") + ".",
        {"type": "bars", "title": "Split-half reliability of the set-piece measures", "items": [{"label": r["measure"][:28], "value": max(0.0, r["reliability"] or 0), "text": f"{(r['reliability'] or 0):.2f}", "model": r["status"] == "used"} for r in Mo["setpieces"]["rows"]], "ref": 0.4, "lower_better": False},
        ["Every player page has a Set pieces tab; clubs show takers, targets and a shot map; the Set Pieces page ranks all teams and players."], [f"Gaps: {SS['gaps']['qualifier_counts']['CornerTaken']} corners taken vs {SS['gaps']['qualifier_counts']['CornerAwarded events']} CornerAwarded events (logged once for each team)."],
        "Rates are per 90 minutes on the pitch; per-delivery values need 20+ deliveries.", "It does not judge delivery quality beyond the xG of the shots that follow.",
        "Second phases after 10 seconds are not counted as set pieces.", "Takers, targets, defending; team shares", "Split-half reliability; match bootstrap", "Reliability ≥ 0.4; 90% interval", "Pre-registered rule"))
    out[-1].update({"page_href": "/set-pieces", "page_label": "Open the Set Pieces page (all teams and players)"})            # v6.2
    out.append(card("v6-lowblock", "Low-block midfielder profiles", "Exploratory", "Descriptive style scores on the 75 scale; not performance predictions.",
        "Three scores for central and attacking midfielders: technical retainer, counter launcher, defensive base.",
        "OVR v3 method: z-scores vs regulars of his position, shrunk by reliability and minutes, equal weights, 75 = average. Measures were listed in the definitions before computing; substitutions: " + "; ".join(Mo["lowblock"]["substitutions"]),
        "Each score averages the shrunk z-scores of its measures and rescales so the average regular is 75 and one SD is 8 points.",
        "Clubs that defend deep need midfielders who keep the ball, launch counters, or protect the back line.",
        "Descriptive only; no test.", None, ["Use the scores to shortlist styles, then watch the player."], [], "75 = average regular; ranges follow OVR v3.",
        "It does not say he will play better in a low block.", "Only measures in the group's USED list are used.", "Three style scores", "OVR v3 method", "none (descriptive)", "none (descriptive)"))
    Q = Mo["tactic_fit"]["qualification"]
    TF = Mo["tactic_fit"]
    a2h = TF["amendment_2_sha256"]
    out.append(card("v6-fit", "Tactic fit (style shape)", "Exploratory", FIT_WORDING,
        "How closely a player's style matches the typical pattern for a role in teams that play high press 4-3-3, low block 5-4-1 or counter-attacking football (style only).",
        "Style measures only (no output or quality measures): defensive height, share of defending in the attacking third, pass length, share of long passes, "
        "directness, share of crosses, carries, aerial duels, time on the ball and share of actions by zone. Each is standardised against the regulars of his "
        "position. The role template is the average standardised profile of players who started in that slot in qualifying team-matches (450+ minutes). "
        f"{TACTIC_NOTE['COUNTER_442']} Counter-attacking: " + ", ".join(f"{s_} {v['formation_and_style']} formation+style matches → {v['used']}" for s_, v in Q["COUNTER_442"].items()) + ".",
        "Fit = 50 × (1 + r), r = correlation between his profile and the template's across the measures: 100 = the same pattern (a scaled-up version of the "
        "template also scores 100), 50 = unrelated, 0 = the opposite style. 90% range from 200 bootstrap resamples of his matches.",
        "Comparing the shape of a style, not its distance, stops strong players from scoring low just because they do more of everything.",
        "Templates: " + "; ".join(f"{TACTIC_LABEL[t]}: " + ", ".join(f"{k.split('|')[0]} ({k.split('|')[1]}) {v['n_players']}" + (" – too few" if v["too_few"] else "") for k, v in tt.items())
                                  for t, tt in TF["templates_a2"].items()) + ". Qualifying team-matches: " +
        "; ".join(f"{TACTIC_LABEL[k]}: " + ", ".join(f"{s_} {v['qualifying']} ({v['used']})" for s_, v in q.items()) for k, q in Q.items()) + ".",
        None, [TF["earlier_result"].capitalize() + ".", f"Slots with fewer than 5 template players show: {TOO_FEW}."],
        [f"Registered v6 score (distance to the template on key and style measures) replaced by amendment 2 (post-hoc, config/v6_amendment_2.json, sha256 {a2h[:12]}…): it mixed quality with style."],
        "Higher = his style follows the role's typical pattern more closely.", "It does not say he is good enough for the role, or that he will perform better in that tactic.",
        "Style measures come from event data; off-ball positioning is not seen. Goalkeepers are scored on four closely related passing measures, so their fits bunch near 0 or 100 and separate keepers poorly; the app therefore does not show tactic fit for goalkeepers.", "Fit 0-100 per tactic slot", "Correlation with a role template's style profile", "none (descriptive)", "none (descriptive)"))
    out[-1]["limits"]["amendments"] = [f"Amendment 2 (post-hoc, written after the v6 results and committed before recomputing; config/v6_amendment_2.json sha256 {a2h[:12]}…): style measures only and a shape (correlation) score instead of a distance score."]
    gl = [
        ("Multilevel model", "A model with a separate effect for each player, pulled toward the average by how much evidence he has.", "Random-effects (mixed) model fitted by maximum likelihood.", "a supported player variance and reliability ≥ 0.4"),
        ("Shrinkage", "Pulling a noisy estimate toward the average; the less data, the stronger the pull.", "Empirical-Bayes posterior mean.", "estimates that repeat across halves"),
        ("Shot selection", "How good his chances are on average (npxG per shot).", "Mean xG-v1.2 of non-penalty shots.", "higher is better"),
        ("Shot execution", "How much his strike improves the chance once on target (post-shot xG minus xG).", "Player random intercept on PSxG − xG per shot on target.", "a positive shrunk effect"),
        ("Finishing above expectation", "Goals scored beyond the xG of his shots.", "Player random intercept in goal ~ logit(xG).", "only meaningful if the test passed"),
        ("Win probability", "The chance of winning, drawing or losing from this moment.", "Multinomial logistic model on score, minute, red cards and Elo.", "well calibrated"),
        ("Leverage", "How many expected points a goal right now would add.", "E[pts | score now] − E[pts], E = 3·P(win) + P(draw).", "high late in close games"),
        ("Clutch value", "Whether more of his output came when goals mattered most.", "Leverage-weighted minus unweighted (npxG + xA) per 90, shrunk.", "ranges that exclude 0 are rare"),
        ("Pressure situations", "Late and level or behind, six-pointers between bottom-six sides, and matches against the top six.", "Defined in config/v6_definitions.json.", "270+ minutes to show a value"),
        ("Six-pointer", "A match between two of the bottom six teams.", "Final-table ranks 15-20 (2026-27: after round 10).", "–"),
        ("Set-piece xG", "xG of shots from corners, free kicks and other set plays.", "xG-v1.2 situations corner, other set piece, direct free kick; penalties excluded.", "higher for, lower against"),
        ("Technical retainer", "A midfielder who keeps the ball and gives little away.", "Low-block profile score (OVR v3 method).", "above 75"),
        ("Counter launcher", "A midfielder who moves the ball forward quickly once it is won.", "Low-block profile score (OVR v3 method).", "above 75"),
        ("Tactic fit", "How closely his style matches the typical pattern for a role in a tactic (describes style, not quality or future performance).", "50 × (1 + r), r = correlation of his standardised style profile with the role template's (amendment 2).", "70+ = a close match"),
    ]
    glossary = [{"term": a, "plain": b, "technical": c, "good": d} for a, b, c, d in gl]
    findings = [{"verdict": "SUCCESS", "verdict_plain": "Passed", "title": r["title"], "scout": r["text"], "why": None, "analyst": r["text"],
                 "source": "app/data/v6/models.json (data/v6/*_summary.json)", "registration": {"label": "v6 pre-registration", "model": None, "hash": preg}} for r in Mo["results"]]
    return out, glossary, findings


def main() -> int:
    global MEASURE_LABEL
    MEASURE_LABEL = measure_labels()
    DST.mkdir(parents=True, exist_ok=True)
    P = c.prereg()
    D = c.defs()
    prov = c.provenance("app/build_data_v6.py")
    units = pd.read_parquet(ROOT / "data" / "positions" / "units.parquet")
    g31 = pd.read_parquet(ROOT / "data" / "positions" / "unit_metrics_v31.parquet", columns=["season", "player_id", "team_id", "group"])
    units = units.drop(columns="group").merge(g31, on=["season", "player_id", "team_id"], how="left")   # v6.1: the group the site shows (positions v3.1)
    assert units.group.notna().all()
    group_of = {(r.season, int(r.player_id)): r.group for r in units.sort_values("minutes").itertuples()}
    # v6.3: the club a player-season belongs to. units has one row per club stint (match lineups); the main club is the one with the
    # most minutes, and any other club that season becomes the note "also played for X". Never the player's latest club.
    STINTS: dict = {}
    for r in units.sort_values("minutes", ascending=False).itertuples():
        STINTS.setdefault((r.season, int(r.player_id)), []).append((int(r.team_id), r.team, int(round(r.minutes))))
    def club_info(season, pid):
        st = STINTS.get((season, int(pid)))
        if not st:
            return None
        tid, team, mins = st[0]
        also = [f"{t} ({m:,} min)" for _, t, m in st[1:]]
        return {"team_id": tid, "team": team, "minutes": mins, "also": also, "also_note": f"Also played for {', '.join(also)} that season." if also else None}
    played_for = {(s_, pid, t) for (s_, pid), st in STINTS.items() for t, _, _ in st}
    dev_u = units[units.season.isin(c.DEV)].groupby(["player_id", "group"]).minutes.sum().reset_index().sort_values("minutes")
    main_group = dev_u.groupby("player_id").group.last().to_dict()
    groups_any = units.groupby("player_id").group.agg(set).to_dict()

    FS = c.load("finishing_summary.json")
    WP = c.load("wp_cv.json")
    CS = c.load("clutch_summary.json")
    PT = c.load("pressure_tests.json")
    SS = c.load("setpiece_summary.json")
    PS = c.load("profiles_summary.json")
    TT = c.load("tactic_templates.json")

    fin = pd.read_parquet(SRC / "finishing_players.parquet")
    fteam = pd.read_parquet(SRC / "finishing_teams.parquet")
    clutch = pd.read_parquet(SRC / "clutch.parquet")
    sit = pd.read_parquet(SRC / "situations.parquet")
    slopes = pd.read_parquet(SRC / "pressure_slopes.parquet")
    PP = c.load("pressure_proportional.json")                          # amendment 2: proportional check decides what the site shows
    slopes_p = pd.read_parquet(SRC / "pressure_slopes_proportional.parquet")
    shown = set(PP["lists_shown"])
    THR = float(D["reliability"]["threshold_used"])
    borderline = {k: BORDERLINE_FMT.format(rel=PP["measures"][k]["proportional"]["slope_reliability"]["reliability"], thr=THR)
                  for k in shown if PP["measures"][k]["proportional"]["slope_reliability"]["reliability"] < THR + 0.1}   # v6.2: lists that only just pass
    spp = pd.read_parquet(SRC / "setpiece_players.parquet")
    spt = pd.read_parquet(SRC / "setpiece_teams.parquet")
    sps = pd.read_parquet(SRC / "setpiece_shots.parquet")
    # v6.3: minute, shooter and opponent for the shot-map tooltips (read-only join to the shot table the v6 file was built from; exact on all 6,505)
    _xs = pd.read_parquet(ROOT / "data" / "model" / "xg_shots.parquet", columns=["match_id", "player_id", "x", "y", "situation", "minute", "player_name", "is_penalty"])
    _xs = _xs[~_xs.is_penalty.astype(bool)].drop(columns="is_penalty").drop_duplicates(["match_id", "player_id", "x", "y", "situation"])
    sps = sps.merge(_xs, on=["match_id", "player_id", "x", "y", "situation"], how="left", validate="many_to_one")
    _m = c.matches()[["match_id", "home_team_id", "away_team_id"]]
    sps = sps.merge(_m, on="match_id", how="left")
    sps["opp_id"] = sps.home_team_id.where(sps.home_team_id != sps.team_id, sps.away_team_id)
    lb = pd.read_parquet(SRC / "lowblock_profiles.parquet")
    tf = pd.read_parquet(SRC / "tactic_fit_a2.parquet")                  # amendment 2: style-shape fit (registered distance fit kept in tactic_fit.parquet)
    tf = tf[tf.group != "GK"]                                             # v6.2: goalkeepers' fit is not shown anywhere (values kept in the data file)
    PA2 = c.load("profiles_a2_summary.json")
    tcl = pd.read_parquet(SRC / "tactic_clubs.parquet")

    passing = set(PT["passing_measures"])
    fm = FS["models"]
    status_text = {"used": "reliable", "noisy": "noisy: not a reliable skill on two seasons of data"}

    # ------------------------------------------------------------------ players
    players: dict[str, dict] = {}

    def P_(pid):
        return players.setdefault(str(int(pid)), {"player_id": int(pid)})

    for r in fin.itertuples(index=False):
        g = groups_any.get(int(r.player_id), set())
        show = bool((g & ATTACK) or r.shots >= 30)
        if not show:
            continue
        labels = []
        if bool(r.clinical_finisher):
            labels.append("Clinical finisher")
        if bool(r.strong_striker):
            labels.append("Strong striker of the ball")
        P_(r.player_id)["finishing"] = {
            "name": r.player_name, "shots": int(r.shots), "goals": int(r.goals), "conversion_pct": f(r.conversion_pct, 1), "npxg": f(r.npxg, 2),
            "goals_minus_npxg": f(r.goals_minus_npxg, 2), "sot_pct": f(r.sot_pct, 1), "sot_pct_vs_exp": f(r.sot_pct_vs_exp, 1),
            "shot_selection": {"value": f(r.npxg_per_shot, 3), "lo": f(r.npxg_per_shot_lo, 3), "hi": f(r.npxg_per_shot_hi, 3), "status": r.shot_selection_status},
            "finishing": {"value": f(r.finishing, 1), "lo": f(r.finishing_lo, 1), "hi": f(r.finishing_hi, 1), "status": r.finishing_status},
            "execution": {"value": f(100 * r.execution, 3), "lo": f(100 * r.execution_lo, 3), "hi": f(100 * r.execution_hi, 3), "status": r.execution_status,
                          "note": "PSxG model test pending"},
            "on_target": {"value": f(r.on_target_skill, 1), "lo": f(r.on_target_skill_lo, 1), "hi": f(r.on_target_skill_hi, 1), "status": r.on_target_skill_status},
            "labels": labels,
            "current": None if pd.isna(r.cur_shots) else {"shots": int(r.cur_shots), "goals": int(r.cur_goals), "npxg": f(r.cur_npxg, 2)},
            "few_shots": bool(r.shots < 30),
        }
    for r in clutch.itertuples(index=False):
        P_(r.player_id)["clutch"] = {"value": f(r.clutch, 3), "lo": f(r.clutch_lo, 3), "hi": f(r.clutch_hi, 3), "minutes": f(r.mins, 0),
                                     "weighted_p90": f(r.weighted_p90, 3), "unweighted_p90": f(r.unweighted_p90, 3), "raw": f(r.raw, 3)}
    sd = sit[sit.scope == "development"]
    for (pid, s_), g in sd.groupby(["player_id", "situation"]):
        rows = []
        for r in g.itertuples(index=False):
            rows.append({"measure": r.measure, "label": PRESSURE_LABEL[r.measure], "p90_in": f(r.p90_in, 3), "p90_out": f(r.p90_out, 3),
                         "diff": f(r.diff, 3) if r.shown else None, "lo": f(r.diff_lo, 3) if r.shown else None, "hi": f(r.diff_hi, 3) if r.shown else None})
        mins = float(g.mins_in.iloc[0])
        P_(pid).setdefault("situations", {})[s_] = {"label": SITUATION_LABEL[s_], "minutes": f(mins, 0), "shown": bool(mins >= 270), "rows": rows}
    for r in slopes_p[slopes_p.measure.isin(shown)].itertuples(index=False):             # only measures whose list survives amendment 2
        P_(r.player_id).setdefault("pressure", []).append({"measure": r.measure, "label": PRESSURE_LABEL[r.measure], "slope": f(r.slope, 4),
                                                           "lo": f(r.slope_lo, 4), "hi": f(r.slope_hi, 4), "performs": bool(r.performs_under_pressure),
                                                           "borderline": borderline.get(r.measure)})
    rel = SS["reliability"]
    for r in spp.itertuples(index=False):
        if r.minutes <= 0:
            continue
        grp = group_of.get((r.scope, int(r.player_id))) if r.scope in SEASONS else main_group.get(int(r.player_id))
        if grp is None:
            continue
        ms = sp_relevant(grp)
        vals = []
        for m in ms:
            v = getattr(r, m)
            vals.append({"key": m, "label": SP_LABEL[m][0], "section": SP_LABEL[m][1], "value": f(v, 3),
                         "lo": f(r.sp_goals_p90_lo, 3) if m == "sp_goals_p90_shrunk" else None,
                         "hi": f(r.sp_goals_p90_hi, 3) if m == "sp_goals_p90_shrunk" else None,
                         "status": rel[m]["status"], "reliability": f(rel[m]["reliability"], 2)})
        P_(r.player_id).setdefault("setpieces", {})[r.scope] = {
            "group": grp, "minutes": f(r.minutes, 0), "deliveries": int(r.deliveries), "corners": int(r.corners), "free_kicks": int(r.free_kicks),
            "sp_goals": int(r.sp_goals), "sp_shots": int(r.sp_shots), "measures": vals, "sections": SP_SECTIONS.get(grp, [])}
    def main_rows(df):                                                    # one row per player-season: his main club's, else his largest stint
        d = df.copy()
        d["_main"] = [int((club_info(a, b) or {}).get("team_id", -1)) == int(t) for a, b, t in zip(d.season, d.player_id, d.team_id)]
        return d.sort_values(["_main", "minutes"]).groupby(["season", "player_id"]).tail(1)
    for r in main_rows(lb).itertuples(index=False):
        ci_ = club_info(r.season, r.player_id) or {}
        P_(r.player_id).setdefault("lowblock", {})[r.season] = {
            "club": {"team_id": int(r.team_id), "team": dict((t, n) for t, n, _ in STINTS.get((r.season, int(r.player_id)), [])).get(int(r.team_id), ""), "also_note": ci_.get("also_note")},
            "group": r.group, "team_id": int(r.team_id), "minutes": f(r.minutes, 0),
            "scores": [{"key": k, "label": PROFILE_LABEL[k], "score": None if pd.isna(getattr(r, k)) else int(getattr(r, k)), "line": LOWBLOCK_LINES[k]}
                       for k in PROFILE_LABEL]}
    best = tf[tf.best_slot].sort_values("fit", ascending=False).drop_duplicates(["season", "player_id", "team_id", "tactic"])
    hd = lambda x: {"measure": x["measure"], "label": STYLE_LABEL[x["measure"]], "z": f(x["z"], 2), "template_z": f(x["template_z"], 2),  # noqa: E731
                    "direction": "more" if x["z"] > x["template_z"] else "less"}
    for r in best.itertuples(index=False):
        P_(r.player_id).setdefault("tactic_fit", {}).setdefault(r.season, []).append({
            "tactic": r.tactic, "tactic_label": TACTIC_LABEL[r.tactic], "note": TACTIC_NOTE.get(r.tactic), "slot": r.slot, "slot_label": SLOT_LABEL.get(r.slot, r.slot),
            "group": r.group, "team_id": int(r.team_id), "fit": int(round(r.fit)), "lo": None if pd.isna(r.fit_lo) else int(r.fit_lo),
            "hi": None if pd.isna(r.fit_hi) else int(r.fit_hi), "template_players": int(r.template_players), "too_few": False,
            "helps": [hd(x) for x in json.loads(r.helps)], "hurts": [hd(x) for x in json.loads(r.hurts)]})
    scored = set(zip(best.season, best.player_id, best.team_id, best.tactic))
    for r in tf[tf.too_few].drop_duplicates(["season", "player_id", "team_id", "tactic"]).itertuples(index=False):
        if (r.season, r.player_id, r.team_id, r.tactic) not in scored:                     # his position's slot in this tactic has too few template players
            P_(r.player_id).setdefault("tactic_fit", {}).setdefault(r.season, []).append({
                "tactic": r.tactic, "tactic_label": TACTIC_LABEL[r.tactic], "note": TACTIC_NOTE.get(r.tactic), "slot": r.slot, "slot_label": SLOT_LABEL.get(r.slot, r.slot),
                "group": r.group, "team_id": int(r.team_id), "fit": None, "lo": None, "hi": None, "template_players": int(r.template_players),
                "too_few": True, "message": TOO_FEW, "helps": [], "hurts": []})
    for r in units.sort_values("minutes").itertuples(index=False):
        P_(r.player_id).setdefault("groups", {})[r.season] = r.group
    for v in players.values():
        for s_, g_ in v.get("groups", {}).items():                    # v6.2: goalkeepers get a message instead of a fit
            if g_ == "GK":
                v.setdefault("tactic_fit_hidden", {})[s_] = GK_FIT_MESSAGE
                v.setdefault("tactic_fit", {}).pop(s_, None)
        for s_, L in v.get("tactic_fit", {}).items():
            L[:] = [x for x in L if x["group"] == v.get("groups", {}).get(s_, x["group"])]          # the page shows his main group that season
            ci_ = club_info(s_, v["player_id"])                                                    # v6.3: and his main club that season
            if ci_ and any(x["team_id"] == ci_["team_id"] for x in L):
                L[:] = [x for x in L if x["team_id"] == ci_["team_id"]]
            L.sort(key=lambda x: ["HIGH_PRESS_433", "LOW_BLOCK_541", "COUNTER_442"].index(x["tactic"]))
    for (s_, pid_), _st in STINTS.items():                                        # v6.3: every player-season's club (main club + note)
        if str(pid_) in players:
            ci_ = club_info(s_, pid_)
            players[str(pid_)].setdefault("club", {})[s_] = {"team_id": ci_["team_id"], "team": ci_["team"], "minutes": ci_["minutes"], "also_note": ci_["also_note"]}

    # ------------------------------------------------------------------ teams
    teams: dict[str, dict] = {}
    for r in fteam.itertuples(index=False):
        teams.setdefault(f"{r.season}:{int(r.team_id)}", {})["finishing"] = {
            "team": r.team, "shots": int(r.shots), "goals": int(r.goals), "npxg": f(r.npxg, 1), "goals_minus_npxg": f(r.goals_minus_npxg, 1),
            "points_from_finishing": f(r.points_from_finishing, 1), "npxg_per_shot": f(r.npxg_per_shot, 3),
            "finishing": {"value": f(r.finishing, 1), "lo": f(r.finishing_lo, 1), "hi": f(r.finishing_hi, 1)},
            "execution": {"value": f(r.execution, 4), "lo": f(r.execution_lo, 4), "hi": f(r.execution_hi, 4)},
            "on_target": {"value": f(r.on_target_skill, 1), "lo": f(r.on_target_skill_lo, 1), "hi": f(r.on_target_skill_hi, 1)},
            "psxg_faced": f(r.psxg_faced, 1), "goals_conceded_sot": None if pd.isna(r.goals_conceded_sot) else int(r.goals_conceded_sot),
            "goals_prevented": f(r.goals_prevented, 1), "points_from_goalkeeping": f(r.points_from_goalkeeping, 1), "rank": None if pd.isna(r.rank) else int(r.rank)}
    names = spp.drop_duplicates("player_id").set_index("player_id").player_name.to_dict()
    tnames = dict(zip(spt.team_id.astype(int), spt.team))

    def mover_note(season, pid, tid):                                              # on a club page: his other clubs that season
        other = [f"{t} ({m:,} min)" for t_, t, m in STINTS.get((season, int(pid)), []) if t_ != int(tid)]
        return f"Also played for {', '.join(other)}; set-piece figures cover all his clubs that season." if other else None
    for r in spt.itertuples(index=False):
        key = f"{r.season}:{int(r.team_id)}"
        # v6.3: players who played for THIS club that season (club stints from the match lineups), not the v6 file's latest club.
        # Set-piece values are season totals over all his clubs; a mover carries the note.
        sq = spp[(spp.scope == r.season) & (spp.minutes >= 450)]
        sq = sq[[(r.season, int(p_), int(r.team_id)) in played_for for p_ in sq.player_id]]
        takers = sq[sq.deliveries >= 10].sort_values("sp_xa_p90", ascending=False).head(5)
        targets = sq.sort_values("sp_npxg_p90", ascending=False).head(5)
        shots = sps[(sps.season == r.season) & (sps.team_id == r.team_id)]
        teams.setdefault(key, {})["setpieces"] = {
            "team": r.team, "matches": int(r.matches), "rank_table": None if pd.isna(r.rank) else int(r.rank),
            "sp_xg_p90": f(r.sp_xg_p90, 3), "sp_goals_p90": f(r.sp_goals_p90, 3), "sp_xg_against_p90": f(r.sp_xg_against_p90, 3),
            "sp_goals_against_p90": f(r.sp_goals_against_p90, 3), "xg_per_corner": f(r.xg_per_corner, 3), "xg_per_free_kick": f(r.xg_per_free_kick, 3),
            "share_goals_sp": f(r.share_goals_sp, 3), "share_xg_sp": f(r.share_xg_sp, 3), "sp_goals": int(r.sp_goals), "sp_goals_against": int(r.sp_goals_against),
            "corners": int(r.corner), "free_kicks": int(r.free_kick), "sp_xg_against_vs_league": f(r.sp_xg_against_vs_league, 3),
            "ranks": {"sp_xg_p90": int(r.rank_sp_xg_p90), "sp_goals_p90": int(r.rank_sp_goals_p90), "sp_xg_against_p90": int(r.rank_sp_xg_against_p90),
                      "share_xg_sp": int(r.rank_share_xg_sp)},
            "takers": [{"player_id": int(x.player_id), "name": names.get(x.player_id), "sp_xa_p90": f(x.sp_xa_p90, 3), "deliveries": int(x.deliveries),
                        "note": mover_note(r.season, x.player_id, r.team_id)} for x in takers.itertuples()],
            "targets": [{"player_id": int(x.player_id), "name": names.get(x.player_id), "sp_npxg_p90": f(x.sp_npxg_p90, 3), "sp_shots": int(x.sp_shots),
                         "note": mover_note(r.season, x.player_id, r.team_id)} for x in targets.itertuples()],
            "shots": [{"x": f(x.x, 1), "y": f(x.y, 1), "xg": f(x.xg, 3), "goal": bool(x.goal), "situation": SITUATION_WORD.get(x.situation, x.situation),
                       "player_id": int(x.player_id), "player": x.player_name, "minute": None if pd.isna(x.minute) else int(x.minute),
                       "opponent": tnames.get(int(x.opp_id), "")} for x in shots.itertuples()]}
    for r in tcl.itertuples(index=False):
        key = f"{r.season}:{int(r.team_id)}"
        sq = best[(best.season == r.season) & (best.team_id == r.team_id)]
        entry = {"matches": int(r.matches), "counts": {t: int(getattr(r, t)) for t in TACTIC_LABEL},
                 "most_played": r.most_played, "most_played_label": TACTIC_LABEL.get(r.most_played) if r.most_played else None, "best": {}}
        for t in TACTIC_LABEL:
            s2 = sq[sq.tactic == t].sort_values("fit", ascending=False).head(5)
            entry["best"][t] = [{"player_id": int(x.player_id), "name": x.player_name, "slot_label": SLOT_LABEL.get(x.slot, x.slot), "fit": int(round(x.fit)),
                                 "lo": None if pd.isna(x.fit_lo) else int(x.fit_lo), "hi": None if pd.isna(x.fit_hi) else int(x.fit_hi)} for x in s2.itertuples()]
        teams.setdefault(key, {})["tactics"] = entry

    # ------------------------------------------------------------------ lists (players table, Transfer Room)
    lists = {}
    for s_ in SEASONS:
        rows = {}
        for r in lb[lb.season == s_].itertuples(index=False):
            rows.setdefault(f"{int(r.player_id)}:{int(r.team_id)}", {})["lowblock"] = {k: None if pd.isna(getattr(r, k)) else int(getattr(r, k)) for k in PROFILE_LABEL}
        for r in best[best.season == s_].itertuples(index=False):
            rows.setdefault(f"{int(r.player_id)}:{int(r.team_id)}", {}).setdefault("fit", {})[r.tactic] = {"fit": int(round(r.fit)), "slot": r.slot}
        scope = spp[spp.scope == s_]
        for r in scope.itertuples(index=False):
            if r.minutes <= 0 or pd.isna(r.team_id):
                continue
            grp = group_of.get((s_, int(r.player_id)))
            if grp is None:
                continue
            ms = sp_relevant(grp)
            for tid_, _, _ in STINTS.get((s_, int(r.player_id)), [(int(r.team_id), "", 0)]):   # v6.3: his clubs that season, not the file's latest club
                rows.setdefault(f"{int(r.player_id)}:{tid_}", {})["sp"] = {m: f(getattr(r, m), 3) for m in ms}
        fins = fin.set_index("player_id")
        for k in list(rows):
            pid = int(k.split(":")[0])
            if group_of.get((s_, pid)) in ATTACK and pid in fins.index:
                x = fins.loc[pid]
                rows[k]["fin"] = {"npxg_per_shot": f(x.npxg_per_shot, 3), "finishing": f(x.finishing, 1), "execution": f(100 * x.execution, 3),
                                  "conversion_pct": f(x.conversion_pct, 1), "goals_minus_npxg": f(x.goals_minus_npxg, 2)}
        lists[s_] = rows
    sp_cols = [{"key": m, "label": SP_LABEL[m][0], "status": rel[m]["status"]} for m in SP_LABEL]
    fin_cols = [{"key": "npxg_per_shot", "label": "npxG per shot (shot selection)", "status": fm["SHOT_SELECTION"]["used"] and "used" or "noisy"},
                {"key": "finishing", "label": "Finishing: goals above expected per 100 shots", "status": "used" if fm["OUTCOME"]["real"] else "noisy"},
                {"key": "execution", "label": "Shot execution: PSxG above xG per 100 shots on target", "status": "used" if fm["EXECUTION"]["real"] else "noisy"},
                {"key": "conversion_pct", "label": "Conversion % (context)", "status": "context"},
                {"key": "goals_minus_npxg", "label": "Goals minus npxG (context)", "status": "context"}]
    # Transfer Room "Pressure performers": only measures that passed the registered test; whole slope range above the league's rise
    last_unit = units[units.season.isin(c.DEV)].sort_values(["season", "minutes"]).groupby("player_id").last()
    perf = []
    for k in [k for k in PT["tests"] if k in passing]:                                # registered passes; the list itself only where amendment 2 holds
        d_ = slopes_p[(slopes_p.measure == k) & slopes_p.performs_under_pressure].sort_values("slope", ascending=False)
        perf.append({"measure": k, "label": PRESSURE_LABEL[k], "n": int(len(d_)), "re_corr": f(PP["measures"][k]["proportional"]["intercept_slope_correlation"], 2),
                     "volume_note": None, "statement": None if k in shown else PP["no_list_statement"], "borderline": borderline.get(k),
                     "rows": [{"player_id": int(r.player_id), "name": last_unit.player_name.get(r.player_id, ""), "team": last_unit.team.get(r.player_id, ""),
                               "group": main_group.get(r.player_id, ""), "slope": f(r.slope, 3), "lo": f(r.slope_lo, 3), "hi": f(r.slope_hi, 3)}
                              for r in d_.head(15).itertuples(index=False)]})
    lists_meta = {"pressure_performers": perf, "tactics": [{"key": k, "label": v} for k, v in TACTIC_LABEL.items()], "fits_min": FITS_MIN, "sp_columns": sp_cols, "fin_columns": fin_cols,
                  "lowblock_columns": [{"key": k, "label": v} for k, v in PROFILE_LABEL.items()],
                  "fit_label": FIT_WORDING, "tactic_notes": TACTIC_NOTE, "gk_fit_message": GK_FIT_MESSAGE, "fits_min_setting": {"value": FITS_MIN, "style_correlation": _SET["rules"]["fits_tactic_threshold"]["style_correlation"], "source": "config/v6_amendment_2_settings.json", "settings_sha256": _SET["settings_sha256"]}, "pressure_borderline": {PRESSURE_LABEL[k]: v for k, v in borderline.items()},
                  "fits_rule": f"style fit {FITS_MIN} or more in his best slot (describes style, not quality or future performance)"}

    # ------------------------------------------------------------------ models + results
    def pr(p):
        return "below 0.001" if p is not None and p < 0.001 else (None if p is None else f"{p:.3f}")
    fin_rows = []
    for k, lab in (("OUTCOME", "Finishing (goals vs xG)"), ("EXECUTION", "Shot execution (PSxG − xG)"), ("ON_TARGET", "On-target skill")):
        m = fm[k]
        fin_rows.append({"model": lab, "formula": m["formula"], "p": pr(m["p"]), "reliability": f(m["reliability"]["reliability"], 2),
                         "n": m["reliability"]["n"], "verdict": "real skill" if m["real"] else "not shown to be a real skill",
                         "detail": m["verdict"]})
    fin_rows.append({"model": "Shot selection (npxG per shot)", "formula": "split-half of npxG per shot", "p": None,
                     "reliability": f(fm["SHOT_SELECTION"]["reliability"]["reliability"], 2), "n": fm["SHOT_SELECTION"]["reliability"]["n"],
                     "verdict": "used" if fm["SHOT_SELECTION"]["used"] else "noisy", "detail": ""})
    pres_rows = [{"measure": PRESSURE_LABEL[k], "league_effect": f(t["league_effect_per_sd_pressure"], 4), "lo": f(t["league_effect_lo90"], 4),
                  "hi": f(t["league_effect_hi90"], 4), "slope_sd": f(t["slope_sd"], 4), "p": pr(t["p"]),
                  "reliability": f(t["slope_reliability"]["reliability"], 2), "verdict": t["verdict"],
                  "re_corr": f(t.get("intercept_slope_correlation"), 2), "n_performers": t.get("n_performers")} for k, t in PT["tests"].items()]
    sp_rows = [{"measure": SP_LABEL[m][0], "reliability": f(v["reliability"], 2), "n": v["n"], "status": v["status"]} for m, v in rel.items()]
    hyp = SS["hypothesis"]
    hashes = c.cfg_hashes()
    pending = "Confirmatory rerun pending: FINISHING and PRESSURE are rerun unchanged once 50+ matches of 2026-27 round 11 onwards, or a full extra season, exist."
    models = {
        "provenance": prov, "prereg_sha256": hashes["v6_prereg.json"]["settings_sha256"], "definitions_sha256": hashes["v6_definitions.json"]["settings_sha256"],
        "method": "Multilevel models fitted by maximum likelihood in numpy/scipy: logistic random-intercept models by Gauss-Hermite quadrature; "
                  "Gaussian mixed models by profiled likelihood (statsmodels is installed but fails to import with the installed scipy; prereg amendment 1). "
                  "Variance tests are boundary-corrected likelihood-ratio tests. Reliability: odd/even-match split-half over 2024-25 and 2025-26 pooled, Spearman–Brown corrected.",
        "pending": pending,
        "finishing": {"rows": fin_rows, "n_shots": FS["n_shots"], "labels": FS["labels"], "team_label": FS["team_label"], "points_per_goal": FS["points_per_goal"]},
        "wp": {"folds": [{k: (f(v, 4) if isinstance(v, float) else v) for k, v in r.items()} for r in WP["folds"]], "kept": WP["kept"], "verdict": WP["verdict"],
               "logloss_full": f(WP["logloss_full_pooled"], 4), "logloss_baseline": f(WP["logloss_baseline_pooled"], 4),
               "calibration_full": f(WP["calibration_full_pooled"], 4), "calibration_baseline": f(WP["calibration_baseline_pooled"], 4),
               "rule": WP["rule"], "n_matches": WP["n_matches"], "n_rows": WP["n_rows"], "calibration_table": WP["calibration_table"],
               "mean_leverage": f(WP["mean_leverage_dev"], 3)},
        "clutch": {"tau2": CS["tau2"], "n_players": CS["n_players"], "statement": CS["statement"], "reliability": f(CS["reliability_raw"]["reliability"], 2),
                   "no_spread": CS["no_spread"]},
        "pressure": {"rows": pres_rows, "any_pass": PT["any_pass"], "statement": PT["statement"], "n_players": PT["n_players"], "n_cells": PT["n_cells"],
                     "passing": [PRESSURE_LABEL[m] for m in PT["passing_measures"]],
                     # amendment 2 (post-hoc): what the site shows
                     "any_list": PP["any_list"], "lists_shown": [PRESSURE_LABEL[m] for m in PP["lists_shown"]],
                     "display_statement": PP["statement"] if not PP["any_list"] else None, "no_list_statement": PP["no_list_statement"],
                     "amendment_2_sha256": A2["settings_sha256"], "borderline": {PRESSURE_LABEL[k]: v for k, v in borderline.items()},
                     "amendment_rows": [{"measure": PRESSURE_LABEL[k], "registered_verdict": "passed" if PT["tests"][k]["passes"] else "did not pass",
                                         "registered_corr": f(r["registered"]["intercept_slope_correlation"], 2),
                                         "p": pr(r["proportional"]["p"]), "reliability": f(r["proportional"]["slope_reliability"]["reliability"], 2),
                                         "corr": f(r["proportional"]["intercept_slope_correlation"], 2), "rate_ratio": f(r["proportional"]["rate_ratio_per_sd"], 3),
                                         "final": "list shown" if r["list_shown"] else "no list", "n_performers": r["n_performers"],
                                         "fails": [x for x, ok in (("slope variance not supported", r["checks"]["variance_supported"]),
                                                                   ("slopes do not repeat (reliability below 0.4)", r["checks"]["reliable"]),
                                                                   ("intercept–slope correlation outside ±0.7", r["checks"]["correlation_within_0.7"])) if not ok]}
                                        for k, r in PP["measures"].items()],
                     "not_refitted": [{"measure": PRESSURE_LABEL[k], "p": pr(v["registered_p"]), "reliability": f(v["registered_reliability"], 2),
                                       "corr": f(v["registered_intercept_slope_correlation"], 2)} for k, v in PP["not_refitted"].items()]},
        "setpieces": {"rows": sp_rows, "gaps": SS["gaps"], "hypothesis": {k: ({kk: (f(vv, 4) if isinstance(vv, float) else vv) for kk, vv in v.items()} if isinstance(v, dict) else v)
                                                                             for k, v in hyp.items()}},
        "lowblock": {"measures": PS["lowblock"]["measures"], "substitutions": [plain_keys(x) for x in PS["lowblock"]["substitutions"]], "label": PS["label_profiles"]},
        "tactic_fit": {"qualification": PS["qualification"], "templates": PS["templates"], "label": FIT_WORDING, "earlier_result": PS["earlier_result"],
                       "templates_a2": PA2["templates"], "measures_a2": PA2["measures_by_group"], "amendment_2_sha256": A2["settings_sha256"], "too_few_message": TOO_FEW, "gk_message": GK_FIT_MESSAGE,
                       "notes": TACTIC_NOTE,
                       "definitions": {k: {"label": TACTIC_LABEL[k], "formations": D["tactics"][k]["formations"], "style": D["tactics"][k]["style"]} for k in TACTIC_LABEL}},
    }
    # /results: only findings that passed (or robust)
    res = []
    if fm["EXECUTION"]["real"]:
        res.append({"id": "v6-execution", "title": "Shot execution is a real, repeatable skill",
                    "text": f"How well a player strikes the ball (post-shot xG above pre-shot xG on shots on target) differs between players beyond chance "
                            f"(likelihood-ratio p {pr(fm['EXECUTION']['p'])}) and repeats across odd and even matches (reliability {fm['EXECUTION']['reliability']['reliability']:.2f}). "
                            "PSxG model test pending."})
    if fm["SHOT_SELECTION"]["used"]:
        res.append({"id": "v6-selection", "title": "Shot selection (npxG per shot) is reliable",
                    "text": f"Average shot quality repeats across odd and even matches (reliability {fm['SHOT_SELECTION']['reliability']['reliability']:.2f})."})
    if WP["kept"] == "full":
        res.append({"id": "v6-wp", "title": "Win probability: team strength and red cards improve on score and minute",
                    "text": f"The full model beat the score-and-minute baseline on log loss in all 5 match-grouped folds "
                            f"({WP['logloss_full_pooled']:.3f} vs {WP['logloss_baseline_pooled']:.3f}) with calibration within the rule."})
    for k, t in PT["tests"].items():
        if t["passes"] and k in shown:                     # registered pass that also survives the amendment 2 proportional check
            res.append({"id": f"v6-pressure-{k}", "title": f"Players differ under pressure in {PRESSURE_LABEL[k]}",
                        "text": t["verdict"] + "; it also holds on a proportional scale (amendment 2, post-hoc)."})
    if hyp["xg"]["verdict"].startswith("supported"):
        res.append({"id": "v6-sp-xg", "title": "Bottom-half sides get more of their xG from set pieces",
                    "text": f"Set pieces gave {100 * hyp['xg']['bottom_half_share']:.1f}% of bottom-half sides' non-penalty xG vs {100 * hyp['xg']['top_half_share']:.1f}% for top-half sides "
                            f"(difference {100 * hyp['xg']['difference']:.1f} points, 90% interval {100 * hyp['xg']['lo90']:.1f} to {100 * hyp['xg']['hi90']:.1f})."})
    if hyp["goals"]["verdict"].startswith("supported"):
        res.append({"id": "v6-sp-goals", "title": "Bottom-half sides get more of their goals from set pieces",
                    "text": f"Difference {100 * hyp['goals']['difference']:.1f} points (90% interval {100 * hyp['goals']['lo90']:.1f} to {100 * hyp['goals']['hi90']:.1f})."})
    models["results"] = res

    models["cards"], models["glossary"], models["findings"] = cards(models, FS, WP, CS, PT, SS, PS, hashes)
    meta_rel = {"set_pieces": {g: sp_relevant(g) for g in SP_SECTIONS}, "finishing_groups": sorted(ATTACK), "pressure_groups": sorted(MID_ATT),
                "lowblock_groups": ["DM/CM", "AM"]}
    # ------------------------------------------------------------------ v6.2: the Set Pieces page (/set-pieces), from the saved v6 set-piece outputs only
    spm = pd.read_parquet(SRC / "setpiece_team_matches.parquet")
    opp = spm[["season", "match_id", "team_id", "corner_xg", "fk_xg", "corner", "free_kick", "dfk"]].rename(
        columns={"team_id": "opp_id", "corner_xg": "corner_xg_against", "fk_xg": "fk_xg_against", "corner": "corners_against_n", "free_kick": "fk_against_n", "dfk": "dfk_against"})
    dj = spm.merge(opp, on=["season", "match_id", "opp_id"], how="left").groupby(["season", "team_id"]).agg(
        corner_xg_against=("corner_xg_against", "sum"), fk_xg_against=("fk_xg_against", "sum"), corners_against_n=("corners_against_n", "sum"),
        fk_against_n=("fk_against_n", "sum"), dfk_against=("dfk_against", "sum")).reset_index()
    dj["xg_per_corner_against"] = dj.corner_xg_against / dj.corners_against_n.where(dj.corners_against_n > 0)
    dj["xg_per_free_kick_against"] = dj.fk_xg_against / (dj.fk_against_n + dj.dfk_against).where((dj.fk_against_n + dj.dfk_against) > 0)
    TCOL = [("sp_xg", "Set-piece npxG", "for", "total"), ("sp_xg_p90", "Set-piece npxG per 90", "for", "p90"), ("sp_goals", "Set-piece goals", "for", "total"),
            ("sp_goals_p90", "Set-piece goals per 90", "for", "p90"), ("sp_xg_against", "Set-piece npxG conceded", "against", "total"),
            ("sp_xg_against_p90", "Set-piece npxG conceded per 90", "against", "p90"), ("sp_goals_against", "Set-piece goals conceded", "against", "total"),
            ("sp_goals_against_p90", "Set-piece goals conceded per 90", "against", "p90"), ("xg_per_corner", "npxG per corner", "for", "rate"),
            ("xg_per_free_kick", "npxG per free kick", "for", "rate"), ("xg_per_corner_against", "npxG conceded per corner", "against", "rate"),
            ("xg_per_free_kick_against", "npxG conceded per free kick", "against", "rate"), ("share_goals_sp", "Share of goals from set pieces", "share", "share"),
            ("share_xg_sp", "Share of npxG from set pieces", "share", "share")]
    hx = SS["hypothesis"]["xg"]
    last_date = str(pd.to_datetime(spm.date).max().date())
    page = {"provenance": prov, "definition": "Set pieces are corners, free kicks and throw-ins into the box; penalties are excluded. A set piece's shots are "
                                              "those within 10 seconds of the delivery.",
            "seasons": SEASONS, "data_to": last_date, "data_line": f"Seasons 2024-25 and 2025-26 in full and 2026-27 to round 10 (last match {last_date}).",
            "headline": {"text": f"Bottom-half teams get {100 * hx['bottom_half_share']:.1f}% of their chance quality (npxG) from set pieces vs "
                                 f"{100 * hx['top_half_share']:.1f}% for top-half teams ({100 * hx['difference']:+.1f} points, 90% range "
                                 f"{100 * hx['lo90']:.1f} to {100 * hx['hi90']:.1f}).",
                         "bottom": hx["bottom_half_share"], "top": hx["top_half_share"], "difference": hx["difference"], "lo90": hx["lo90"], "hi90": hx["hi90"],
                         "verdict": hx["verdict"], "scope": "2024-25 and 2025-26 pooled; final-table halves", "goals": SS["hypothesis"]["goals"],
                         "sample": "2024-25 and 2025-26 pooled"},
            "team_columns": [{"key": k, "label": lab, "side": sd, "kind": kd} for k, lab, sd, kd in TCOL], "seasons_data": {}}
    BOARDS = {"takers": [("deliveries", "Set pieces taken", None), ("set_pieces_taken_p90", None, None), ("corners", "Corners taken", None), ("corners_taken_p90", None, None),
                         ("sp_xa_p90", None, None), ("sp_xa_per_delivery", None, None), ("sp_chances_p90", None, None), ("dfk_shots", "Direct free-kick shots", None),
                         ("dfk_shots_p90", None, None), ("dfk_xg_p90", None, None)],
              "targets": [("sp_shots_p90", None, None), ("sp_npxg_p90", None, None), ("sp_headers_won_opp_box_p90", None, None), ("sp_goals", "Set-piece goals", None),
                          ("sp_goals_p90_shrunk", None, None)],
              "defenders": [("sp_aerials_won_own_box_p90", None, None), ("sp_clearances_p90", None, None)],
              # v6.3: goalkeepers have their own board (claims and punches are counted together in the saved file)
              "goalkeepers": [("sp_gk_claims", "Claims and punches at set pieces", None), ("sp_gk_claims_p90", "Claims and punches at set pieces per 90", None),
                              ("sp_aerials_won_own_box_p90", None, None), ("sp_clearances_p90", None, None)]}
    TOT_OF = {"deliveries": "set_pieces_taken_p90", "corners": "corners_taken_p90", "dfk_shots": "dfk_shots_p90", "sp_goals": "sp_goals_p90_shrunk",
              "sp_gk_claims": "sp_gk_claims_p90"}
    page["boards"] = {b: {"label": {"takers": "Takers", "targets": "Targets", "defenders": "Defenders", "goalkeepers": "Goalkeepers"}[b],
                          "groups": {"defenders": ["CB", "DM/CM"], "goalkeepers": ["GK"]}.get(b, ["CB", "FB", "DM/CM", "AM", "W", "ST"]),
                          "default_sort": {"takers": "sp_xa_p90", "targets": "sp_npxg_p90", "defenders": "sp_aerials_won_own_box_p90", "goalkeepers": "sp_gk_claims_p90"}[b],
                          "columns": [{"key": k, "label": lab or SP_LABEL[k][0], "status": "count" if k in TOT_OF else rel[k]["status"],
                                       "reliability": None if k in TOT_OF else f(rel[k]["reliability"], 2)} for k, lab, _ in cols]}
                      for b, cols in BOARDS.items()}
    ages = pd.read_parquet(ROOT / "app" / "data" / "player_ages.parquet").set_index("player_id").age.to_dict()
    for s_ in SEASONS:
        T = spt[spt.season == s_].merge(dj[dj.season == s_].drop(columns="season"), on="team_id", how="left")
        rows = []
        for r in T.itertuples(index=False):
            row = {"team_id": int(r.team_id), "team": r.team, "position": None if pd.isna(r.rank) else int(r.rank), "matches": int(r.matches),
                   "half": None if pd.isna(r.rank) else ("top" if r.rank <= 10 else "bottom"), "corners": int(r.corner), "free_kicks": int(r.free_kick + r.dfk),
                   "corners_against": int(r.corners_against_n), "free_kicks_against": int(r.fk_against_n + r.dfk_against), "ranks": {}}
            for k, _, _, kd in TCOL:
                v = getattr(r, k)
                row[k] = None if pd.isna(v) else (int(v) if kd == "total" and k.endswith("goals") or k in ("sp_goals_against",) else f(v, 4))
            rows.append(row)
        for k, _, sd, _ in TCOL:                                         # rank 1 = best: most for, fewest against, highest share
            vals = pd.Series([x[k] for x in rows], dtype=float)
            rk = vals.rank(ascending=(sd == "against"), method="min")
            for x, v in zip(rows, rk):
                x["ranks"][k] = None if pd.isna(v) else int(v)
        rows.sort(key=lambda x: (x["position"] is None, x["position"] or 99))
        halves = {}
        for hv in ("top", "bottom"):
            g = T[(T["rank"] <= 10) if hv == "top" else (T["rank"] > 10)]
            halves[hv] = f(g.sp_xg.sum() / g.npxg.sum(), 4) if len(g) and g.npxg.sum() > 0 else None
        att = sorted([x for x in rows if x["sp_xg_p90"] is not None], key=lambda x: -x["sp_xg_p90"])[:5]
        dfn = sorted([x for x in rows if x["sp_xg_against_p90"] is not None], key=lambda x: x["sp_xg_against_p90"])[:5]
        # players
        tname = dict(zip(spt[spt.season == s_].team_id.astype(int), spt[spt.season == s_].team))
        prow = []
        for r in spp[(spp.scope == s_) & (spp.minutes > 0)].itertuples(index=False):
            pid = int(r.player_id)
            grp = group_of.get((s_, pid))
            if grp is None:
                continue
            relv = set(sp_relevant(grp))
            vals = {}
            for b, cols in BOARDS.items():
                if grp not in page["boards"][b]["groups"]:                 # a goalkeeper's values live on the Goalkeepers board only
                    continue
                for k, _, _ in cols:
                    base = TOT_OF.get(k, k)
                    if base not in relv:
                        continue
                    v = getattr(r, k)
                    vals[k] = None if pd.isna(v) else (int(v) if k in TOT_OF else f(v, 4))
            ci_ = club_info(s_, pid) or {}
            tid_ = ci_.get("team_id", int(r.team_id))                      # that season's main club (the v6 file keeps the latest club in every scope)
            prow.append({"player_id": pid, "name": r.player_name, "team_id": tid_, "team": tname.get(tid_, ""), "group": grp,
                         "age": None if pid not in ages else int(ages[pid]), "minutes": int(round(r.minutes)), "values": vals,
                         "goals_range": [f(r.sp_goals_p90_lo, 4), f(r.sp_goals_p90_hi, 4)] if "sp_goals_p90_shrunk" in vals else None,
                         "tab": f"/player/{pid}/setpieces?season={s_}", "also_note": ci_.get("also_note")})
        prow.sort(key=lambda x: x["name"])
        page["seasons_data"][s_] = {"teams": rows, "half_share": halves, "matches_per_team": sorted({int(x["matches"]) for x in rows}), "best_attack": [x["team_id"] for x in att], "best_defence": [x["team_id"] for x in dfn],
                                    "players": prow, "clubs": sorted({(x["team_id"], x["team"]) for x in prow}, key=lambda t: t[1])}
    dev_t = spt[spt.season.isin(c.DEV)]                                   # the pooled check behind the headline (sums over both seasons)
    page["pooled_check"] = {hv: f(g.sp_xg.sum() / g.npxg.sum(), 4) for hv, g in (("top", dev_t[dev_t["rank"] <= 10]), ("bottom", dev_t[dev_t["rank"] > 10]))}
    out = {"players.json": players, "teams.json": teams, "lists.json": {"meta": lists_meta, "seasons": lists}, "models.json": models,
           "relevance.json": {"provenance": prov, **meta_rel}, "setpieces.json": page}
    meta = {"provenance": prov, "sources": {}, "files": {}}
    for p in sorted(SRC.glob("*")):
        if p.is_file() and p.name != "player_minutes.parquet":
            meta["sources"][f"data/v6/{p.name}"] = hashlib.sha256(p.read_bytes()).hexdigest()
    for n, obj in out.items():
        (DST / n).write_text(json.dumps(c.clean(obj), ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
        meta["files"][n] = hashlib.sha256((DST / n).read_bytes()).hexdigest()
    (DST / "meta.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    write_meanings()
    print(f"{len(out)} files -> {DST}; players {len(players)}, teams {len(teams)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
