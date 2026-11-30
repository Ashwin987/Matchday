"""System fit v3: PRE-REGISTRATION ONLY (writes config/system_fit_v3_preregistration.json) and its guards.

    python src/system_fit_v3_prereg.py write     write the registration and its settings hash (refuses to overwrite)
    python src/system_fit_v3_prereg.py verify    check the file against its hash

    from system_fit_v3_prereg import score_once, confirmatory_gate
    score_once("H_A_primary", run)               # each registered test scored once; refuses on a changed registration
    confirmatory_gate(max_round, n_eligible)     # refuses the confirmatory run on rounds 1-10 or below the threshold

Nothing is computed here. v1, the mover test and v2 stay reported unchanged.
"""
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CFG = ROOT / "config" / "system_fit_v3_preregistration.json"
MARKER = ROOT / "data" / "system_fit_v3" / "scored.json"
TESTS = ("H_A_primary", "H_B_primary")
CONFIRMATORY_TESTS = ("H_A_confirmatory", "H_B_confirmatory", "H_D_confirmatory", "H_E_confirmatory",   # D, E: amendment 2
                      "H_A2_confirmatory", "H_B2_confirmatory", "H_C_confirmatory")                       # amendment 3
CONFIRM_MIN_ROUND = 11          # post-move matches for the confirmatory run: 2026-27 round 11 onwards only
CONFIRM_MIN_MOVERS = 30
CONFIRM_MIN_MINUTES = 450


def canonical(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def registration() -> dict:
    v1 = json.loads((ROOT / "config" / "system_fit_preregistration.json").read_text(encoding="utf-8"))
    v2 = json.loads((ROOT / "config" / "system_fit_v2_preregistration.json").read_text(encoding="utf-8"))
    mv_out = json.loads((ROOT / "data" / "system_fit" / "movers" / "output_hashes.json").read_text())["manifest_sha256"]
    v2_out = json.loads((ROOT / "data" / "system_fit_v2" / "output_hashes.json").read_text())["manifest_sha256"]
    roles_sha = (ROOT / "data" / "roles" / "settings.sha256").read_text().strip()
    return {
        "name": "system-fit v3: profile follows the system (H-A) and mismatch costs value (H-B)",
        "status": "registered; no v3 quantity computed",
        "honesty_statement": (
            "The sample is NOT fresh. The 52 outfield movers are those of the mover test, whose value outcomes "
            "(post-move rating value per 90 and outcomes 2-6, and the M0 predictions) were computed and seen when the "
            "mover test was scored. The roles-v1 features of the movers' units (pre-move and, for the 2024-25 -> "
            "2025-26 window, post-move seasons) exist in roles-v1 outputs and were used to cluster roles. Neither "
            "relationship registered here (profile after the move vs P1/P2/P3; mismatch vs the M0 residual) has been "
            "computed. Every Step 2 result is labelled 'pre-registered, previously used sample'; only the "
            "confirmatory run below uses fresh data."),
        "label_for_results": "pre-registered, previously used sample",
        "data": "development seasons 2024-25 and 2025-26, and 2026-27 rounds 1-10 only (as the mover test); no "
                "2026-27 match after round 10 is used in the primary runs",
        "inputs_frozen": {
            "v1_registration_sha256": v1["settings_sha256"], "v1_amendment_1_sha256": v1["amendment_1_sha256"],
            "v2_registration_sha256": v2["settings_sha256"], "v2_outputs_manifest_sha256": v2_out,
            "mover_test_outputs_manifest_sha256": mv_out, "roles_v1_settings_sha256": roles_sha,
            "movers": "data/system_fit/movers/movers.csv (evaluated == True: 52 outfield movers)",
            "m0_predictions": "data/system_fit/movers/per_mover.csv, column 'M0 (kept)' (stored; never refitted)",
            "counts": "data/roles/player_match_counts.parquet (roles-v1 per player-match counts)",
            "roles": "data/roles/season_memberships.parquet (roles-v1 season role)"},
        "profile": {
            "features": "the 49 roles-v1 raw features (src/roles.py RAW): 18 on-ball zone shares and 18 defensive "
                        "zone shares (6 x 3 grid), 9 action-mix rates (8 per 90 + defensive actions per 1,000 "
                        "opponent touches) and 4 pass-profile features",
            "groups": {"zones": "the 36 on-ball and defensive zone shares", "action_mix": "the 9 action-mix rates",
                       "pass_profile": "the 4 pass-profile features"},
            "construction": "a player's profile for a team-season = roles-v1 features (src/roles.py features()) of "
                            "the counts summed over his player-matches for that team in that season with >= 30 "
                            "minutes, not listed GK (2026-27: rounds 1-10). Summed counts make per-90 rates "
                            "minutes-weighted and shares action-weighted, as in roles-v1",
            "standardisation": "each feature minus its mean, divided by its SD (ddof 1), over the roles-v1 "
                               "development units (outfield player-season-team units with a roles-v1 role in "
                               "2024-25 or 2025-26), each unit's profile built as above",
            "distance": "d(u, v) = sqrt(mean over the group's features of (u_j - v_j)^2) on standardised features "
                        "(Euclidean distance divided by sqrt(number of features), so groups are comparable); the "
                        "full profile uses all 49 features"},
        "movers": "the 52 evaluated outfield movers of the mover test (both windows pooled); pre-move data rules as "
                  "the mover test: P1, P2 and w use only data from before the move (pre-move season); the target "
                  "is the post-move season with the new team (2026-27: rounds 1-10)",
        "H_A_profile_follows_system_PRIMARY": {
            "target": "the mover's post-move profile (new team, post-move season, construction above)",
            "P1": "the mover's pre-move profile (old team, pre-move season), unchanged",
            "P2": "the new team's role template: minutes-weighted mean standardised profile of the new team's "
                  "players whose roles-v1 season role in the PRE-MOVE season equals the mover's pre-move role "
                  "(their profiles with the new team in the pre-move season; the mover excluded); if there is no "
                  "such player (including a team not in the league that season), the league role mean (all units "
                  "with that role in the pre-move season, minutes-weighted, mover excluded)",
            "P3": "w * P1 + (1 - w) * P2; w fitted leave-one-mover-out: for mover i, w_i = the value on the grid "
                  "0.00, 0.01, ..., 1.00 minimising the mean full-profile distance to the actual post-move profile "
                  "over the other 51 movers (ties: the smallest w)",
            "metric": "mean over movers (unweighted) of d(prediction, actual), full profile",
            "test": "paired bootstrap: 2,000 resamples of movers with replacement, seed 20271; predictions fixed "
                    "(w_i not refitted); 95% percentile interval of mean d(P3) - mean d(P1)",
            "success_rule": "SUCCESS if mean d(P3) < mean d(P1) and the whole 95% interval of the difference lies "
                            "below 0; otherwise FAILURE",
            "secondary_reported_not_tests": ["the same comparison per feature group (zones, action mix, pass "
                                             "profile; P3 with the same w_i)", "each window separately",
                                             "P2 vs P1 (mean d(P2) - mean d(P1), same resamples)",
                                             "the distribution of w_i"],
            "scored_once": "score_once('H_A_primary')"},
        "H_B_mismatch_costs_value_PRIMARY": {
            "mismatch": "d(P1, P2), full profile: the mover's pre-move profile vs the new team's role template, "
                        "both pre-move",
            "outcome": "the residual = the mover's actual post-move rating value per 90 (pv-v1.1; column 'actual' "
                       "of per_mover.csv for y1_rating_p90) minus the stored mover-test M0 prediction (column 'M0 "
                       "(kept)'); not refitted",
            "model": "weighted least squares, residual ~ 1 + mismatch, weights = post-move minutes (column "
                     "'post_minutes'); the slope is the estimate",
            "test": "2,000 bootstrap resamples of movers with replacement, seed 20272, WLS refitted on each; 95% "
                    "percentile interval of the slope",
            "success_rule": "SUCCESS if the slope < 0 and the whole 95% interval lies below 0; otherwise FAILURE",
            "secondary_reported_not_tests": ["the same for outcomes (2)-(6) (their per_mover.csv rows)",
                                             "outcome (1) with mismatch computed per feature group"],
            "scored_once": "score_once('H_B_primary')"},
        "CONFIRMATORY_registered_not_run": {
            "status": "registered now, run later; not run with this registration",
            "fresh_data": "2026-27 matches from round 11 onwards only (post-move); nothing from rounds 1-10 enters "
                          "any post-move target",
            "movers": "(a) the 2025-26 -> 2026-27 movers of the mover-test definition, post-move profile and "
                      "outcomes from their round-11-onwards matches with the new team; (b) January 2027 window "
                      "movers: outfield players whose 2026-27 matches are for one league team before the window and "
                      "another after it, with >= 900 minutes for the old team over 2025-26 and 2026-27 before the "
                      "move and a roles-v1 role from their latest unit with the old team",
            "threshold": "run only when at least 30 movers have >= 450 post-move minutes in 2026-27 matches from "
                         "round 11 onwards",
            "rules": "the same metrics, success rules and seeds (20271, 20272); P2 templates from the pre-move "
                     "season (January movers: 2025-26 units of the new team plus its 2026-27 rounds 1-10 units); "
                     "w = the single w fitted on all 52 development-sample movers (not refitted); the M0 prediction "
                     "from the mover-test pre-move fits on 2024-25 + 2025-26 with the mover's pre-move role",
            "guard": "confirmatory_gate() refuses unless the data used reach round >= 11 and the threshold is met; "
                     "each confirmatory test is scored once (score_once('H_A_confirmatory'), "
                     "score_once('H_B_confirmatory'))"},
        "illustrations_exploratory": "five named players vs the role templates of the 20 current teams; labelled "
                                     "exploratory, not tests",
        "guard": {"marker": "data/system_fit_v3/scored.json",
                  "rule": "each registered test is scored once; refused if this file's settings hash does not match "
                          "or the test was already scored"},
        "registered": time.strftime("%Y-%m-%d"),
    }


def write():
    if CFG.exists():
        raise SystemExit(f"{CFG} exists; a registration is never overwritten")
    reg = registration()
    body = {"registration": reg, "settings_sha256": hashlib.sha256(canonical(reg)).hexdigest()}
    CFG.write_text(json.dumps(body, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(f"written {CFG}; settings sha256 {body['settings_sha256']}")


def amendment_2(age_source: str | None) -> dict:
    """Amendment 2 (written 2026-11-30): two confirmatory-only hypotheses. No outcome is computed here."""
    age = ({"status": "registered",
            "age_data": age_source,
            "definition": "age at the move = the integer age (years) WhoScored records for the player on the saved page of his "
                          "last pre-move league match (January movers: his last match for the old team)",
            "model": "WLS of the confirmatory residual on (age - mean age of the confirmatory movers) and its square; weights "
                     "= post-move minutes",
            "tested_coefficient": "the linear term (the age slope at the movers' mean age)",
            "success_rule": "SUCCESS only if the 95% bootstrap interval of the age slope is entirely below 0",
            "seed": 20295, "n_boot": 2000}
           if age_source else {"status": "not testable: no age data"})
    return {
        "title": "AMENDMENT 2: confirmatory hypotheses H-D (competition for the ball) and H-E (age)",
        "written": "2026-11-30",
        "numbering": "the v3 registration has no amendment 1; this amendment is numbered 2 as instructed",
        "honesty_statement": "H-D and H-E are chosen from football reasoning (a player who is no longer his team's main "
                             "ball-user loses the actions his value came from; older players adapt less well to a new "
                             "team), NOT from looking at mover outcomes. No displacement, age or residual relation has been "
                             "computed for any mover before this amendment was written. The registration above is unchanged.",
        "where_they_run": "ONLY in the confirmatory test, on the same fresh-data gate as the registered confirmatory run: "
                          "2026-27 matches from round 11 onwards, run only when >= 30 movers have >= 450 post-move minutes "
                          "(confirmatory_gate); each scored once (score_once('H_D_confirmatory'), score_once('H_E_confirmatory'))",
        "movers_and_residual": "the confirmatory movers and residual of the registered confirmatory run: residual = actual "
                               "post-move rating value per 90 (outcome 1, round 11 onwards) minus the M0 prediction from the "
                               "mover-test pre-move fits; weights = post-move minutes",
        "intervals": "95% percentile bootstrap over movers, 2,000 resamples; a resample with no spread in a regressor is skipped",
        "H_D_competition_for_the_ball": {
            "usage": "a player's on-ball actions (the roles-v1 on-ball action set) divided by all his team's on-ball actions "
                     "while he was on the pitch, over his pre-move-season league matches for that team (>= 30-minute "
                     "outfield player-matches, as in roles-v1)",
            "displacement": "the mover's pre-move usage (old team) minus the highest pre-move usage among the new team's "
                            "players in his roles-v1 role (the new team's >= 900-minute units in that role in the pre-move "
                            "season; January movers: its 2025-26 units plus its 2026-27 rounds 1-10 units), the mover excluded",
            "no_role_player": "a mover whose new team has no such player is left out of H-D; the number left out is reported",
            "model": "WLS of the residual on displacement (with intercept)",
            "success_rule": "SUCCESS only if the 95% bootstrap interval of the displacement slope is entirely above 0 "
                            "(players who would no longer be the main ball-user underperform the M0 forecast)",
            "seed": 20294, "n_boot": 2000},
        "H_E_age": age,
        "no_late_data": "no 2026-27 match after round 10 has been analysed for this amendment; the age check read only "
                        "saved pages of allowed matches (roles.allowed_matches)"}


def write_amendment_2(age_source: str | None) -> str:
    body = json.loads(CFG.read_text(encoding="utf-8"))
    if "amendment_2" in body:
        raise SystemExit("amendment 2 already written; it is never overwritten")
    verify()
    a = amendment_2(age_source)
    body["amendment_2"] = a
    body["amendment_2_sha256"] = hashlib.sha256(canonical(a)).hexdigest()
    CFG.write_text(json.dumps(body, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    return body["amendment_2_sha256"]


def verify_amendment_2() -> str:
    body = json.loads(CFG.read_text(encoding="utf-8"))
    h = hashlib.sha256(canonical(body["amendment_2"])).hexdigest()
    if h != body["amendment_2_sha256"]:
        raise ValueError("amendment 2 changed after it was written")
    return h


def amendment_3() -> dict:
    """Amendment 3 (written 2026-11-30): three more confirmatory-only tests motivated by the exploratory robustness
    check (commit 9027c8f). No outcome is computed here."""
    common = "95% percentile bootstrap over the confirmatory movers, 2,000 resamples"
    return {
        "title": "AMENDMENT 3: confirmatory tests H-A2 (new team vs league template), H-B2 (relative mismatch), H-C (unusualness)",
        "written": "2026-11-30",
        "motivation": "the EXPLORATORY robustness check (commit 9027c8f, data/system_fit_v3_robust/): on the previously used "
                      "mover sample a league-template blend predicted post-move profiles at least as well as the new-team "
                      "blend, and the H-B mismatch slope was not specific to the new team (unusualness absorbed it). These "
                      "tests are motivated by that check and therefore can only be confirmed on fresh data.",
        "honesty_statement": "Written after seeing the exploratory robustness results on the previously used sample; no fresh "
                             "(2026-27 round 11+) data has been read. The registration and amendment 2 are unchanged.",
        "where_they_run": "ONLY in the confirmatory test, on the same fresh-data gate (2026-27 matches from round 11 onwards; "
                          "run only when >= 30 movers have >= 450 post-move minutes; confirmatory_gate); each scored once "
                          "(score_once('H_A2_confirmatory'), score_once('H_B2_confirmatory'), score_once('H_C_confirmatory'))",
        "movers_and_residual": "the confirmatory movers, profiles, templates, residual and weights of the registered "
                               "confirmatory run (residual = actual post-move rating value per 90 from round 11 minus the M0 "
                               "prediction; weights = post-move minutes)",
        "H_A2_new_team_vs_league_template": {
            "statistic": "mean over movers of distance(new-team blend) - distance(league-template blend), full profile (RMS of "
                         "standardised differences)",
            "blends": "new-team blend = w x pre-move profile + (1 - w) x new team's role template (registered P3); league-"
                      "template blend = w_L x pre-move profile + (1 - w_L) x the league role template of the pre-move season "
                      "(minutes-weighted, mover excluded)",
            "w": "both fixed at the values fitted on all 52 development movers (w = 0.53 registered; w_L = 0.37 from the "
                 "robustness check), not refitted",
            "success_rule": "SUCCESS only if the 95% interval is entirely below 0 (the new team's template beats the league's)",
            "interval": common, "seed": 20291},
        "H_B2_relative_mismatch": {
            "model": "WLS of the residual on relative mismatch + unusualness (with intercept)",
            "definitions": "unusualness = the mover's mean mismatch to every league team's same-role template in the pre-"
                           "move season (registered template rule); relative mismatch = mismatch to the new team - unusualness",
            "success_rule": "SUCCESS only if the 95% interval of the relative-mismatch slope is entirely below 0",
            "interval": common, "seed": 20292},
        "H_C_unusualness": {
            "model": "WLS of the residual on unusualness (with intercept)",
            "success_rule": "SUCCESS only if the 95% interval of the unusualness slope is entirely below 0 (unusual players "
                            "underperform the M0 forecast after a move)",
            "interval": common, "seed": 20293},
        "no_late_data": "no 2026-27 match after round 10 has been analysed for this amendment"}


def write_amendment_3() -> str:
    body = json.loads(CFG.read_text(encoding="utf-8"))
    if "amendment_3" in body:
        raise SystemExit("amendment 3 already written; it is never overwritten")
    verify()
    verify_amendment_2()
    a = amendment_3()
    body["amendment_3"] = a
    body["amendment_3_sha256"] = hashlib.sha256(canonical(a)).hexdigest()
    CFG.write_text(json.dumps(body, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    return body["amendment_3_sha256"]


def verify_amendment_3() -> str:
    body = json.loads(CFG.read_text(encoding="utf-8"))
    h = hashlib.sha256(canonical(body["amendment_3"])).hexdigest()
    if h != body["amendment_3_sha256"]:
        raise ValueError("amendment 3 changed after it was written")
    return h


def verify() -> str:
    body = json.loads(CFG.read_text(encoding="utf-8"))
    h = hashlib.sha256(canonical(body["registration"])).hexdigest()
    if h != body["settings_sha256"]:
        raise ValueError("system-fit v3 registration changed after it was written")
    return h


def confirmatory_gate(max_round: int, n_eligible: int) -> None:
    """Refuse the confirmatory run on rounds 1-10 data or before the registered threshold is met."""
    if max_round is None or max_round < CONFIRM_MIN_ROUND:
        raise RuntimeError(f"confirmatory run refused: data reach round {max_round}; it needs 2026-27 matches from "
                           f"round {CONFIRM_MIN_ROUND} onwards")
    if n_eligible < CONFIRM_MIN_MOVERS:
        raise RuntimeError(f"confirmatory run refused: {n_eligible} movers with >= {CONFIRM_MIN_MINUTES} post-move "
                           f"minutes from round {CONFIRM_MIN_ROUND}; needs {CONFIRM_MIN_MOVERS}")


def score_once(name: str, run, marker: Path = MARKER) -> dict:
    if name not in TESTS + CONFIRMATORY_TESTS:
        raise ValueError(f"unknown test {name}")
    h = verify()
    done = json.loads(marker.read_text(encoding="utf-8")) if marker.exists() else {}
    if name in done:
        raise RuntimeError(f"{name} was already scored on {done[name]['when']}; it is never scored again")
    done[name] = {"when": time.strftime("%Y-%m-%d %H:%M:%S"), "settings_sha256": h}
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(json.dumps(done, indent=1), encoding="utf-8")          # written BEFORE scoring
    return run()


def confirmatory(max_round: int, n_eligible: int, run, marker: Path = MARKER) -> dict:
    """The only entry point for the confirmatory run: gate first, then each test once."""
    confirmatory_gate(max_round, n_eligible)
    return {t: score_once(t, lambda t=t: run(t), marker) for t in CONFIRMATORY_TESTS}


if __name__ == "__main__":
    {"write": write, "verify": lambda: print(verify())}.get(sys.argv[1] if len(sys.argv) > 1 else "", lambda: print(__doc__))()
