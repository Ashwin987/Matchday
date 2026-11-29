"""System-fit model and mover test: PRE-REGISTRATION ONLY (writes config/system_fit_preregistration.json).

    python src/system_fit_prereg.py write     write the registration and its settings hash (refuses to overwrite)
    python src/system_fit_prereg.py verify    check the file against its hash

Nothing is fitted and no outcome is read here. The one-time test guard is `system_fit_guard.score_test_once`.
"""
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CFG = ROOT / "config" / "system_fit_preregistration.json"
MARKER = ROOT / "data" / "system_fit" / "test_scored.json"

ROLES_SHA = "62226f8a6d1cfc8aa6e72090c51130d560764376054c389983a2fa73c81217d0"
AXES = {"axis1": "possession vs direct", "axis2": "defensive height", "axis3": "space conceded deep",
        "axis4": "flank bias (left vs right)", "axis5": "verticality"}


def canonical(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def registration() -> dict:
    pv11 = json.loads((ROOT / "data" / "model" / "pv_v1_1" / "frozen_hashes.json").read_text(encoding="utf-8"))
    roles = json.loads((ROOT / "data" / "roles" / "settings.json").read_text(encoding="utf-8"))
    assert (ROOT / "data" / "roles" / "settings.sha256").read_text().strip() == ROLES_SHA
    return {
        "name": "system-fit model and mover test",
        "status": "registered; nothing fitted, no outcome computed",
        "data_version": "pl-2024-27-v1",
        "development": ["2024-25", "2025-26"],
        "test": "2026-27 rounds 1-10 (rounds inferred as in src/qa_report.py; no later match is ever used)",
        "inputs_frozen": {
            "pv-v1.1": {"frozen_hashes_manifest_sha256": pv11["manifest_sha256"], "frozen": pv11["frozen"]},
            "roles-v1": {"settings_sha256": ROLES_SHA, "k": 8,
                         "k_deviation": roles["k_deviation"]},
            "xpass-v1": "data/model/xpass_v1 (settings 9a42ee33...)", "xg-v1.2": "data/model/xg_v1.2",
            "style-ratings-v1": "data/context/style_ratings_prematch.parquet (pre-match a_mean, axes 1-5)",
            "context_lpo": "src/context_lpo.py"},
        "units": {
            "unit": "player-match", "min_minutes": 30, "weights": "minutes played", "players": "outfield only "
            "(goalkeepers = roles-v1 fixed goalkeeper role, excluded)",
            "role": "the player's roles-v1 season role for that season and team (hard assignment = argmax membership); "
                    "player-season-teams without a roles-v1 unit (under 900 outfield minutes) are excluded",
            "depth": "the player's season mean on-ball x position (roles-v1 onball_mean_x for that season-team), "
                     "standardised with the development mean and SD of roles-v1 units"},
        "outcomes": {
            "1_primary": "pv-v1.1 rating value per 90 (data/model/pv_v1_1/action_values.parquet, rating_value summed over "
                         "the player's actions in the match, x 90 / minutes)",
            "2": "pv-v1.1 rating value from passes per 90 (FAMILY 'passing': pass, cross)",
            "3": "pv-v1.1 rating value from carries and take-ons per 90 (FAMILY 'carrying' + 'dribbling')",
            "4": "PCOE per 100 passes (xpass-v1: completed minus predicted completion, x 100 / passes; out-of-fold "
                 "predictions for development, frozen model for 2026-27); player-matches with no pass excluded for (4)",
            "5": "non-penalty xG + xA per 90 (xg-v1.2; xA = xG of the non-penalty shot whose assisting event is the "
                 "player's pass, the assist link used by the xG features)",
            "6": "possession-adjusted defensive actions per 90 (sum of the *_adj columns in "
                 "data/context/player_match_def_adjusted.parquet, x 90 / minutes)"},
        "covariates": {
            "home": "1 if the player's team is at home",
            "opponent_style": "the opponent's pre-match style rating a_mean on axes 1-5 for that match",
            "game_state_shares": "shares of the player's minutes with their team leading, trailing, a man up, a man down "
                                 "(level and 11 v 11 = reference)",
            "own_team_style": "the player's team's pre-match style rating on axes 1-5, LEAVE-PLAYER-OUT: the team's match "
                              "descriptors are recomputed without the player's actions (src/context_lpo.py) for every "
                              "earlier match the player played, projected onto the frozen axes and run through the frozen "
                              "style-rating filter; the pre-match value for the match is then used",
            "standardisation": "all continuous covariates standardised with development means and SDs"},
        "models": {
            "library": "statsmodels MixedLM, REML, weights = minutes (variance weights), groups = player",
            "M0": "outcome ~ C(role) + depth + home + opp_axis1..5 + leading + trailing + man_up + man_down + (1 | player)",
            "M1": "M0 + C(role):own_axis1..5 + own_axis1..5 + depth:own_axis1..5",
            "M2": "M1 + player random slopes on own_axis1 (possession vs direct) and own_axis2 (defensive height)",
            "keep_rule": "M1 is kept over M0, and M2 over M1, only if the minutes-weighted held-out RMSE is lower in ALL 5 "
                         "match-grouped folds of 2024-25 + 2025-26 (xg_model.make_folds, seed 20241). Held-out "
                         "predictions use the fixed effects plus the player's estimated random effects (0 for players "
                         "not in the training folds). Decided per outcome; outcome (1) decides the model used below.",
            "test": "the kept model, refitted once on all development data, scored ONCE on 2026-27 rounds 1-10 "
                    "(minutes-weighted RMSE against M0 and against the player's development per-90), guarded by "
                    "system_fit_guard.score_test_once"},
        "fit_score": {
            "definition": "for each player and each of the 20 teams in 2026-27: predicted outcome in team T's system "
                          "(T's latest pre-match style vector, the rating before its most recent match up to round 10) "
                          "minus the prediction at league-average style (all own axes 0); other covariates at home = 0.5, "
                          "opponent style 0, game-state shares at development means; the player's own role and depth",
            "intervals": "200 match-bootstrap resamples of development matches (seed 20251), the kept model refitted on "
                         "each; 90% interval = 5th-95th percentile"},
        "identification_check": {
            "definition": "refit the kept model with own-team style replaced by its opponent-induced part only: for each "
                          "match, the mean of the opponents' b effects (style-rating model, opp_b_mean) faced by the team "
                          "in its previous matches of the season (pre-match, no information from the match itself)",
            "report": "for every role x own-axis slope and depth x own-axis slope: whether its sign is the same as in the "
                      "main fit, and its 95% interval; reported whatever the result"},
        "mover_test": {
            "movers": "changed team between consecutive seasons (team with the most minutes each season, ALL rows "
                      "excluded), >= 900 minutes before the move and >= 450 after (2026-27: rounds 1-10 only)",
            "counts_at_registration": {"2024-25 -> 2025-26": 34, "2025-26 -> 2026-27": 23, "pooled": 57},
            "pre_move_only": {"into 2025-26": "every model and baseline fitted on 2024-25 only",
                              "into 2026-27": "fitted on 2024-25 + 2025-26"},
            "target": "the mover's minutes-weighted per-90 outcome with the new team in the post-move season",
            "system_fit_prediction": "the kept model's prediction for the mover in the new team's system: fixed effects "
                                     "with the mover's pre-move role and depth, the new team's style = its pre-match "
                                     "rating before its first match of the post-move season, home 0.5, opponent style 0, "
                                     "game-state shares at the pre-move means, plus the mover's pre-move random effects",
            "baselines": {
                "B1": "the mover's unchanged pre-move per-90 (minutes-weighted, pre-move season, old team)",
                "B2": "the new team's minutes-weighted per-90 for the mover's pre-move role in the pre-move season "
                      "(league role average if the new team had no such player, e.g. a promoted team)",
                "B3": "OLS with 4 predictors (pre-move per-90, old team's role average, new team's role average, league "
                      "role average), fitted on movers only, leave-one-mover-out over the movers being evaluated "
                      "(pooled for the primary test). This gives B3 other movers' post-move outcomes, which favours "
                      "the baseline; it is the only way to fit it on movers in the first window"},
            "primary": "both windows pooled (57 movers), outcome (1), minutes-weighted RMSE (weights = post-move minutes). "
                       "SUCCESS = the system-fit model has lower RMSE than B1, B2 and B3, AND the 95% paired-bootstrap "
                       "interval (2,000 resamples of movers, seed 20252) of RMSE(system fit) - RMSE(best baseline) is "
                       "entirely below 0",
            "secondary": ["each window separately; 2025-26 -> 2026-27 (23 movers, under 30) labelled UNDERPOWERED in "
                          "advance", "outcomes (2)-(6), same rule, reported as secondary"],
            "reporting": "any result, including failure, is reported"},
        "guard": {"marker": "data/system_fit/test_scored.json",
                  "rule": "the 2026-27 test and the mover test are each scored once; the guard refuses if the marker "
                          "exists, if this file's settings hash does not match, or if any 2026-27 match after round 10 "
                          "is in the data"},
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
        raise ValueError("system-fit registration changed after it was written")
    for k in [k for k in body if k.startswith("amendment_") and not k.endswith("_sha256")]:
        if hashlib.sha256(canonical(body[k])).hexdigest() != body.get(f"{k}_sha256"):
            raise ValueError(f"system-fit {k} changed after it was written")
    return h


if __name__ == "__main__":
    {"write": write, "verify": lambda: print(verify())}.get(sys.argv[1] if len(sys.argv) > 1 else "", lambda: print(__doc__))()
