"""Writes config/club_value.json (rules + settings sha256). Run once, before anything in src/club_value.py is computed."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

RULES = {
    "name": "Club-specific transfer value v1 (expected minutes, who he replaces, club points per goal)",
    "written": "2026-12-06",
    "status": "written and committed BEFORE any club-value number was computed",
    "principle": "The per-90 forecast (M0, PAR pipeline) is the same at every club (the tested result: system fit not proven). What varies by club: expected minutes, whose minutes he takes, and the club's points per goal.",
    "data": {
        "development": ["2024-25", "2025-26"],
        "current_partial": "2026-27 rounds 1-10 only (roles.allowed_matches, as PAR); nothing after round 10 is read",
        "units": "positions v2 player-team-season units (data/positions_v2/units.parquet): minutes, group (primary group of the row), players by player_id",
        "value": "pv-v1.2 rating value per 90 (PAR v2 table data/par_v2/par_v2.parquet: rating_value, minutes)",
        "forecast": "M0 forecast value/90 of the PAR pipeline (data/par/diamonds_pool_2025_26.parquet forecast_p90; goalkeepers and players without M0 units: shrunk own value, as the Transfer Room)",
        "b_k": "b and amended k with standard errors from app/data/par/departure_bk.json 'B' (as the app's PAR v2)",
        "ages": "data/par/ages_end_of_season.parquet (age at the end of the season)"
    },
    "step1_1_minutes": {
        "a_slots": {
            "rule": "slots_g = 11 x (sum of group-g minutes) / (sum of all minutes), over development team-seasons = the minutes-weighted average number of group-g players on the pitch; reported per group",
            "club_slots": "the same formula within one club-season (club_slots_cg); used as the model feature 'slot count' and for available minutes",
            "available_minutes": "available minutes of club c in group g over a 38-match season = club_slots_cg x 38 x L, L = league mean of (team-season minutes / 11 / matches) over development team-seasons (on-pitch minutes per match, stoppage time included)",
            "minutes_share": "minutes share of a player = his minutes in the club-season / (club_slots_cg x matches x L_cs), L_cs = that team-season's minutes / 11 / matches; shares within a club-season group sum to 1 (his unit's group = his group)"
        },
        "b_model": {
            "sample": "player-club pairs with a positions v2 unit at the same club in 2024-25 (prior) and 2025-26 (next); the club plays in both seasons",
            "target": "next-season minutes share = next-season minutes at the club / (club_slots in his PRIOR group in the next season x next matches x next L_cs), clipped to [0, 1]",
            "features": {
                "rank": "his rank (1 = best) within the club's prior-season group by shrunk prior value/90 = (rating value + 900/90 x group-season mean value/90) / (minutes + 900) x 90, group-season mean = minutes-weighted value/90 of the group in that season (all players)",
                "slots": "club_slots_cg in the prior season",
                "n_group": "number of units in the club's prior-season group",
                "age": "age at the end of the prior season (missing allowed; HistGradientBoosting handles missing values)",
                "prior_share": "prior-season minutes share"
            },
            "candidate": "sklearn HistGradientBoostingRegressor(loss='absolute_error', max_iter=200, learning_rate=0.05, max_depth=3, min_samples_leaf=20, random_state=20601)",
            "baseline": "linear regression of next share on prior share alone (fitted in the training folds), predictions clipped to [0, 1]",
            "cv": "GroupKFold(5) with groups = prior team-season (club); metric MAE of the share; sklearn GroupKFold default ordering",
            "keep_rule": "keep HistGradientBoosting only if its MAE is lower than the baseline's in all 5 folds; otherwise the baseline is used",
            "final_fit": "the kept model refitted on all rows; prediction intervals from the out-of-fold residuals (actual - predicted share) of the kept model: 5th and 95th percentiles added to the predicted share (90% interval), clipped to [0, 1]"
        },
        "c_mover_check": {
            "label": "previously used sample: the movers' value outcomes were seen in the mover test; their minutes were not modelled",
            "movers": "the 52 evaluated movers of the mover test (data/system_fit/movers/movers.csv evaluated = True; windows 2024-25 -> 2025-26 and 2025-26 -> 2026-27 rounds 1-10)",
            "squad": "destination club's group in the season before the move (season_before); if the destination has no units that season, its season-after group without him",
            "value_for_ranking": "shrunk season-before value/90 (900 pseudo-minutes toward the season-before group mean) for the mover and the incumbents (no M0 refit)",
            "predicted": "the full app pipeline: kept minutes model on (rank after insertion, destination club slots, n_group + 1, age at end of season_before, prior share at the old club), then the step 1.2 taking rule -> predicted share",
            "secondary": "the raw model share before the taking rule (reported, not the primary)",
            "actual": "post-move minutes share at the destination (his season-after minutes / (destination club_slots in his group x matches x L_cs) in season_after; window 2: rounds 1-10)",
            "baseline": "same minutes share as before (his season-before share at the old club)",
            "metric": "MAE of the share; paired bootstrap of MAE(pipeline) - MAE(baseline): 2,000 resamples of movers, seed 20602, 95% percentile interval; also reported per window",
            "note": "the evaluated movers had enough post-move minutes to be evaluated (survivor sample); stated as a limitation"
        },
        "d_hypothetical": {
            "squad": "the club's units in 2026-27 (rounds 1-10); a club with no 2026-27 minutes uses its latest season",
            "position_rule": "a player is always slotted into his PRIMARY position group: positions v2 group of his row with the most minutes in his latest season with minutes (2026-27 rounds 1-10 count); hybrids use their top group (the unit's group). No position change is modelled. Shown in Analyst view as 'Slotted as: <group>'",
            "values": "him: M0 forecast value/90 (forecast_p90). Incumbents: forecast_p90 if in the 2025-26 pool, otherwise shrunk own value/90 over their 2025-26 and 2026-27 (rounds 1-10) rows at any club, 900 pseudo-minutes toward the 2025-26 group mean",
            "ranking": "him inserted and ranked by value/90 against the club's group (ties: incumbent first)",
            "incumbent_minutes": "each incumbent's expected minutes = his 2026-27 minutes share x available minutes (38-match season)",
            "his_minutes": "kept model share x available minutes, with features rank (after insertion), club slots (squad season), n_group + 1, age at end of 2025-26, prior share = his 2025-26 share at his 2025-26 club (most-minutes row); then capped by the step 1.2 taking rule",
            "interval": "90% interval of his minutes from the out-of-fold residual quantiles, each bound passed through the taking rule",
            "labels": {"starter_from_minutes": 2200, "rotation_from_minutes": 1000, "words": ["starter", "rotation", "squad player"],
                       "basis": "expected minutes over a 38-match season: >= 2,200 starter, >= 1,000 rotation, below that squad player"},
            "own_club": "if the club is his current club (latest unit), he is not inserted twice: shown as 'his current club', minutes = his expected minutes there by the model, upgrade 0"
        }
    },
    "step1_2_replaces": {
        "rule": "his minutes come from the group's players he outranks, lowest-ranked first: he takes min(their expected minutes, minutes still needed) from each in turn; his minutes = min(model minutes, total expected minutes of the players he outranks). If he outranks no one he takes no minutes and the upgrade is 0",
        "upgrade_goals": "upgrade = sum over the players he takes minutes from of (his forecast value/90 - their value/90) x minutes taken / 90 x k",
        "record": "names, player_id and minutes taken from each"
    },
    "step1_3_points_per_goal": {
        "model": "PAR step 1b Poisson model (par.poisson_fit on development matches; per team-season expected points over its 38 matches, +1 goal of expected difference spread evenly as in step 1b) -> marginal_ts",
        "club_season": "a current club's latest development team-season (2025-26, else 2024-25)",
        "factor": "f_ts = marginal_ts / mean of marginal over the 40 development team-seasons (the Poisson model gives the club's relative sensitivity; b gives the level)",
        "bootstrap": "200 resamples of development matches with replacement within season (seed 20603); Poisson refitted; f recomputed per resample (its own 40-team-season mean); se_c = SD of f_c over resamples",
        "shrinkage": "f*_c = 1 + w_c (f_c - 1), w_c = tau2 / (tau2 + se_c^2), tau2 = max(0, variance of f over the 40 team-seasons - mean of se^2 over the 40); club points per goal = b x f*_c; interval: 5th-95th percentile of b_j x (1 + w_c (f_cj - 1)), b_j ~ Normal(b, se_b)",
        "no_development_season": "clubs with no development team-season (promoted for 2026-27 with no 2024-25 or 2025-26 season): f* = 1 (league slope b), flagged 'league slope'",
        "report": "all 20 current clubs: marginal, f, se, w, shrunk points per goal with 90% interval"
    },
    "step1_4_club_value": {
        "rule": "club value (league points per 38-match season) = upgrade_goals x club points per goal = sum (v_him - v_i) x m_i / 90 x k x b x f*_c",
        "interval": "90% percentile interval over 200 draws (seed 20604): his value/90 ~ Normal(forecast, sd) with sd = (M0 hi90 - lo90) / (2 x 1.645) (no-M0 players: PAR v2 value_p90_boot_sd x minutes / (minutes + 900)); his model share + a residual drawn from the out-of-fold residuals; k_j ~ Normal(k, se_k), b_j ~ Normal(b, se_b); f_cj from the bootstrap resample j mod 200 (shrunk); ranking and taking recomputed in every draw; incumbents' values fixed at their point estimates",
        "context": "the existing 'vs replacement' forecast PAR per 38 ((forecast - PAR v2 replacement) x 38 x k x b) is kept and shown for context",
        "label": "DESCRIPTIVE: model-derived, not yet validated as a forecast of points",
        "precompute": "every 2025-26 pool player x every current club (20): point estimate, interval, minutes, label and whose minutes; written to data/club_value/ and exported read-only to app/data/club_value/"
    },
    "step1_5_app": {
        "beats": ["His level per game comes with him", "How much he'd play", "What he adds to <club>", "Watch out for"],
        "scout_copy": "Quality per game travels with a player; his value to a club depends on how much he'd play, who he'd replace, and how many points a goal is worth to that club.",
        "assumption_line": "Assumes he plays his usual position (<group>)",
        "departure_next": "departure tool 'replaced by the next player in the squad': the highest-ranked player of his group at that club and season ranked below him (shrunk season value/90, 900 pseudo-minutes), named-replacement formula and draws of PAR (existing)",
        "strengthen": "club 'Where to strengthen': for each of the weakest three ranked groups, the pool players not at the club with the largest club value at this club (top 3), then hidden gems of that group with their club value",
        "labels": {"minutes_model": "shows its CV result and keep decision", "club_value": "DESCRIPTIVE"}
    },
    "limitations": ["injuries and availability are not modelled beyond the prior minutes share", "managers' choices are not modelled", "formation and position changes are not modelled (primary group only)", "incumbents' values are fixed point estimates", "the minutes model is trained on one pair of seasons (stayers only)"]
}


def canon(o):
    return json.dumps(o, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


if __name__ == "__main__":
    out = ROOT / "config" / "club_value.json"
    if out.exists():
        raise SystemExit(f"{out} exists; never overwritten")
    body = {"rules": RULES, "settings_sha256": hashlib.sha256(canon(RULES)).hexdigest()}
    out.write_text(json.dumps(body, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(body["settings_sha256"])
