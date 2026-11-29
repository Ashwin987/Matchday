"""System fit v2: PRE-REGISTRATION ONLY (writes config/system_fit_v2_preregistration.json) and its one-time guard.

    python src/system_fit_v2_prereg.py write     write the registration and its settings hash (refuses to overwrite)
    python src/system_fit_v2_prereg.py verify    check the file against its hash

    from system_fit_v2_prereg import score_once
    score_once("iv_primary_test", run)           # each registered test scored once; refuses on a changed registration

Nothing is fitted and no v2 quantity is computed here. v1 (config/system_fit_preregistration.json + amendment 1) and
its results stay as reported.
"""
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CFG = ROOT / "config" / "system_fit_v2_preregistration.json"
MARKER = ROOT / "data" / "system_fit_v2" / "scored.json"
TESTS = ("iv_primary_test", "event_study_test")


def canonical(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def registration() -> dict:
    v1 = json.loads((ROOT / "config" / "system_fit_preregistration.json").read_text(encoding="utf-8"))
    v1_out = json.loads((ROOT / "data" / "system_fit" / "output_hashes.json").read_text())["manifest_sha256"]
    mv_out = json.loads((ROOT / "data" / "system_fit" / "movers" / "output_hashes.json").read_text())["manifest_sha256"]
    roles_sha = (ROOT / "data" / "roles" / "settings.sha256").read_text().strip()
    return {
        "name": "system-fit v2: instrumental-variable design and manager-change event study",
        "status": "registered; no v2 model fitted and no v2 quantity computed",
        "motivation": "v1 used each team's PRE-MATCH style rating, which barely varies within a team-season (most "
                      "variation is between team-seasons). Once player random intercepts absorbed between-team "
                      "differences, own-team style effects were not identifiable, and v1's keep rule kept M0 for every "
                      "outcome. v2 uses IN-MATCH style, which varies from match to match, and isolates the part of "
                      "that variation caused by the opponent. v1 stays reported unchanged.",
        "data": "development seasons only (2024-25 + 2025-26); no 2026-27 match is used anywhere in v2",
        "inputs_frozen": {
            "v1_registration_sha256": v1["settings_sha256"], "v1_amendment_1_sha256": v1["amendment_1_sha256"],
            "v1_outputs_manifest_sha256": v1_out, "mover_test_outputs_manifest_sha256": mv_out,
            "roles_v1_settings_sha256": roles_sha,
            "lpo_in_match_axes": "data/system_fit/lpo_axes_team_match.parquet (frozen v1 output: in-match team axis "
                                 "scores with the player's actions removed via src/context_lpo.py, projected onto "
                                 "the frozen style axes)",
            "style_ratings": "data/context/style_ratings_prematch.parquet (style-ratings-v1, frozen)"},
        "A_iv_design_primary": {
            "units": "as v1: outfield player-matches >= 30 minutes with a roles-v1 season role; minutes as variance "
                     "weights (rows scaled by sqrt(minutes / mean minutes)); role = roles-v1 season role; depth as v1",
            "outcomes": "as v1: (1) PRIMARY rating value per 90; (2)-(6) secondary, same design, reported, no test",
            "endogenous": "the player's team's IN-MATCH style on axis 1 (possession vs direct) and axis 2 (defensive "
                          "height), leave-player-out (axis*_lpo in the frozen file), standardised with development "
                          "means and SDs; and their interactions with role (role 1 = reference): 2 x 8 = 16 terms",
            "instruments": "the current opponent's pre-match 'effect on opponents' b (style-rating model; opp_b_mean of "
                           "the player's team row for that match, i.e. from matches before this one) on axes 1 and 2, "
                           "standardised; and their interactions with role: 16 instruments (exactly identified)",
            "controls": "all v1 M0 terms (role, depth, home, opponent's pre-match own style a on axes 1-5, shares of "
                        "the player's minutes leading / trailing / a man up / a man down) + opponent strength "
                        "(amendment 1) + TEAM-SEASON FIXED EFFECTS (dummies); player random intercept (stage 2)",
            "estimator": {
                "stage_1": "OLS (unweighted) of each of the 16 endogenous terms on all 16 instruments + all controls "
                           "(team-season dummies included); residuals kept",
                "stage_2": "MixedLM, REML, minutes as variance weights, optimiser Powell then Nelder-Mead (as v1): "
                           "outcome ~ 16 endogenous terms + 16 stage-1 residuals + controls + team-season dummies + "
                           "(1 | player)",
                "inference": "200 bootstrap resamples of matches (all units of a match together), seed 20261; BOTH "
                             "stages refitted on every resample; percentile intervals"},
            "instrument_strength_rule": "first stage of the pooled axis-k term (the axis-k main endogenous term, which "
                                        "is the role-1 slope's regressor): cluster-robust (by match) Wald statistic of "
                                        "the 8 axis-k instruments (b_k and b_k x role) divided by 8 = F. F >= 10 = "
                                        "STRONG; otherwise the axis is reported as WEAK and no causal claim is made "
                                        "for it. The same F is reported for every first stage (descriptive)",
            "primary_hypothesis": {
                "statement": "for outcome (1), the role-specific own-style slopes on axes 1 and 2 (slope for role r = "
                             "main term + role r interaction; 16 slopes) are jointly non-zero",
                "test": "bootstrap Wald test: W = beta' V^-1 beta with V = covariance of the 16 slopes over the 200 "
                        "bootstrap resamples; p from chi-square(16); alpha = 0.05",
                "weak_axis_rule": "if one axis is WEAK the test uses the 8 slopes of the strong axis only (chi-square(8)); "
                                  "if both are WEAK no test is made and the hypothesis is reported as NOT TESTABLE",
                "scored_once": "the test is computed once, through score_once('iv_primary_test')"},
            "effect_size": "per role: the implied range of fit = max minus min over the 20 teams of 2025-26 (the most "
                           "recent development season) of slope_r . z_T, where z_T = the team's typical style = its "
                           "mean in-match axis 1 and 2 scores (full team, not leave-player-out) over 2025-26, "
                           "standardised as the endogenous terms; 90% bootstrap intervals",
            "also_reported_not_tests": ["NAIVE: stage 2 without the residuals (in-match style entered directly), "
                                        "same controls and fixed effects, same bootstrap",
                                        "v1: the role x own pre-match style slopes on axes 1-2 from v1's M1 (all "
                                        "development data), with v1's intervals"],
            "assumption": "conditional on opponent strength, the opponent's own pre-match style and the other controls, "
                          "the opponent's effect on others' style (b) affects the player's outcome only through the "
                          "player's team's in-match style",
            "reduced_form_check": "for centre-backs (roles-v1 roles 1 and 2), the reduced-form association of the "
                                  "instruments b_1 and b_2 with outcome (2) passing value per 90: MixedLM of outcome (2) "
                                  "on b_1, b_2 + controls + team-season dummies + (1 | player), same weights; estimates "
                                  "with 95% intervals from the same 200 match resamples; reported, not a test"},
        "B_manager_change_event_study_secondary": {
            "events": "in-season manager changes in data/context/manager_by_match.parquet (development seasons): per "
                      "team-season, consecutive matches under the same manager form a spell; a spell of fewer than 5 "
                      "matches (interim) is merged into the following spell (into the preceding one if it is the "
                      "last); an event is a boundary between two merged spells, each with >= 5 matches in that "
                      "season. The count is reported before anything else",
            "players": "outfield players with a roles-v1 season role for that team, >= 270 minutes in units (>= 30 "
                       "minutes) both before and after the change, same team",
            "per_player": "delta_y = after minus before, minutes-weighted per-90 outcome over the player's units in "
                          "each spell (both spells of the event, nothing outside them); delta_s_k = after minus "
                          "before of the team's mean in-match style on axis k (k = 1, 2) over all the team's matches "
                          "in each spell, using the player's leave-player-out value where the player featured and "
                          "the full-team value otherwise; standardised as in A",
            "regression": "minutes-weighted least squares (weight = harmonic mean of before and after minutes): "
                          "PRIMARY event-study model delta_y ~ C(role) + delta_s_1 + delta_s_2; the event-study "
                          "coefficients are those on delta_s_1 and delta_s_2. The role-interacted model (delta_s_k x "
                          "role) is also reported, descriptively",
            "outcomes": "(1) primary; (2)-(6) reported",
            "placebo": "500 replicates (seed 20262). Each replicate draws as many placebo breakpoints as there are "
                       "real events, each in a randomly chosen development team-season with no manager change, at a "
                       "random match index leaving >= 5 matches on each side; the same players rule and regression "
                       "are applied to the pooled placebo events",
            "evidence_rule": "an event-study coefficient counts as evidence only if it lies outside the central 95% "
                             "(2.5th-97.5th percentiles) of its placebo distribution; scored once through "
                             "score_once('event_study_test')",
            "reporting": "any result, including no events or no evidence, is reported"},
        "guard": {"marker": "data/system_fit_v2/scored.json",
                  "rule": "the IV primary test and the event-study test are each scored once; refused if this file's "
                          "settings hash does not match or a test was already scored"},
        "registered": time.strftime("%Y-%m-%d"),
    }


def write():
    if CFG.exists():
        raise SystemExit(f"{CFG} exists; a registration is never overwritten")
    reg = registration()
    body = {"registration": reg, "settings_sha256": hashlib.sha256(canonical(reg)).hexdigest()}
    CFG.write_text(json.dumps(body, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(f"written {CFG}; settings sha256 {body['settings_sha256']}")


def verify() -> str:
    body = json.loads(CFG.read_text(encoding="utf-8"))
    h = hashlib.sha256(canonical(body["registration"])).hexdigest()
    if h != body["settings_sha256"]:
        raise ValueError("system-fit v2 registration changed after it was written")
    return h


def score_once(name: str, run, marker: Path = MARKER) -> dict:
    if name not in TESTS:
        raise ValueError(f"unknown test {name}")
    h = verify()
    done = json.loads(marker.read_text(encoding="utf-8")) if marker.exists() else {}
    if name in done:
        raise RuntimeError(f"{name} was already scored on {done[name]['when']}; it is never scored again")
    done[name] = {"when": time.strftime("%Y-%m-%d %H:%M:%S"), "settings_sha256": h}
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(json.dumps(done, indent=1), encoding="utf-8")          # written BEFORE scoring
    return run()


if __name__ == "__main__":
    {"write": write, "verify": lambda: print(verify())}.get(sys.argv[1] if len(sys.argv) > 1 else "", lambda: print(__doc__))()
