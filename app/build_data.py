"""Export everything the app shows into app/data/ (read-only use of frozen model outputs).

    python app/build_data.py            (about 5 minutes; most of it is the 339 scouting cards)

Rules: inputs are only READ; the sha256 of every input file is recorded in app/data/meta.json; players are matched by
player_id; data stop at 2026-27 round 10 (the saved data contain nothing later; checked here); scouting data use
src/scouting_data.py (current data, current movers' 2026-27 rows excluded, no post-move outcome).
"""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

APP = Path(__file__).resolve().parent
ROOT = APP.parent
OUT = APP / "data"
sys.path.insert(0, str(ROOT / "src"))

INPUTS: dict[str, str] = {}
ARCHETYPE_NAMES = {0: "Possession, high line", 1: "Direct", 2: "Patient, deeper block"}
AXIS_NAMES = {"axis1": "Possession vs direct", "axis2": "Defensive height", "axis3": "Space conceded deep",
              "axis4": "Flank bias (left +)", "axis5": "Verticality"}


def log(m):
    print(time.strftime("%H:%M:%S"), m, flush=True)


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def src(rel: str) -> Path:
    p = ROOT / rel
    INPUTS[rel] = sha(p)
    return p


def rpq(rel, **kw) -> pd.DataFrame:
    return pd.read_parquet(src(rel), **kw)


def rjson(rel):
    return json.loads(src(rel).read_text(encoding="utf-8"))


def rcsv(rel, **kw):
    return pd.read_csv(src(rel), encoding="utf-8", **kw)


def wjson(name, obj):
    (OUT / name).write_text(json.dumps(obj, ensure_ascii=False, default=_default, separators=(",", ":")), encoding="utf-8")


def _default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if np.isnan(o) else float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, (pd.Timestamp,)):
        return o.isoformat()
    raise TypeError(type(o))


def clean(o):
    """NaN -> None recursively (JSON has no NaN)."""
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, list):
        return [clean(v) for v in o]
    if isinstance(o, float) and np.isnan(o):
        return None
    return o


# ------------------------------------------------------------------------------------------------ teams
def export_teams():
    fs = rpq("data/context/style_ratings_fullseason.parquet",
             columns=["season", "match_id", "date", "team_id", "team", "opponent", "home", "metric", "a_mean", "a_sd", "b_mean"])
    pre = rpq("data/context/style_ratings_prematch.parquet", columns=["match_id", "team_id", "metric", "observed", "pred_mean", "pred_sd"])
    st = fs.merge(pre, on=["match_id", "team_id", "metric"], how="left")
    st["date"] = pd.to_datetime(st.date).dt.strftime("%Y-%m-%d")
    st.to_parquet(OUT / "team_style.parquet", index=False)
    arc = rpq("data/context/archetypes.parquet")
    mgr = rpq("data/context/manager_by_match.parquet", columns=["season", "match_id", "date", "team_id", "team", "manager"])
    mgr["date"] = pd.to_datetime(mgr.date).dt.strftime("%Y-%m-%d")
    mgr = mgr.sort_values(["team_id", "date", "match_id"])
    spells = []
    for (tid, season), g in mgr.groupby(["team_id", "season"]):
        run = (g.manager != g.manager.shift()).cumsum()
        for _, s in g.groupby(run):
            spells.append({"team_id": int(tid), "season": season, "manager": s.manager.iloc[0], "start": s.date.iloc[0],
                           "end": s.date.iloc[-1], "matches": int(len(s))})
    tm = rpq("data/model/xg_v1.2/team_match_xg.parquet", columns=["season", "team_id", "team"])
    teams = []
    for tid, g in tm.groupby("team_id"):
        name = g.team.iloc[-1]
        seasons = sorted(g.season.unique())
        a = arc[arc.team == name]
        teams.append({"team_id": int(tid), "team": name, "seasons": seasons, "current": "2026-27" in seasons,
                      "archetypes": {r.season: {"id": int(r.archetype), "name": ARCHETYPE_NAMES[int(r.archetype)],
                                                "prob": float(r.prob), **{f"axis{i}": float(getattr(r, f"axis{i}")) for i in range(1, 6)}}
                                     for r in a.itertuples()},
                      "manager_spells": [s for s in spells if s["team_id"] == tid]})
    wjson("teams.json", {"teams": sorted(teams, key=lambda t: t["team"]), "axis_names": AXIS_NAMES,
                         "archetype_names": ARCHETYPE_NAMES,
                         "metrics": sorted(st.metric.unique()),
                         "notes": {"a_mean": "the team's own style rating (opponent-adjusted state), with a_sd",
                                   "observed": "the raw in-match value (not adjusted for the opponent)",
                                   "b_mean": "the opponent-induced part"}})
    log(f"teams {len(teams)}; style rows {len(st)}")


# ------------------------------------------------------------------------------------------------ players
def export_players():
    # pv-v1.2 is the default rating (penalty baseline); pv-v1.1 values are kept alongside (*_v11) for the "more" drawer
    pv = rpq("data/model/pv_v1_2/player_season_pv.parquet")
    keep = ["season", "player_id", "team_id", "player_name", "team", "minutes", "matches", "actions", "penalties"] + \
           [c for c in pv.columns if c.endswith("_per90")]
    old = rpq("data/model/pv_v1_1/player_season_pv.parquet")[["season", "player_id", "team_id", "rating_value_per90",
                                                             "rating_value_lo_per90", "rating_value_hi_per90"]]
    old.columns = ["season", "player_id", "team_id", "rating_value_per90_v11", "rating_value_lo_per90_v11", "rating_value_hi_per90_v11"]
    pv[keep].merge(old, on=["season", "player_id", "team_id"], how="left").assign(model_version="pv-v1.2").to_parquet(
        OUT / "player_pv.parquet", index=False)
    smb = rpq("data/roles/season_memberships.parquet")
    dev = smb[smb.season.isin(["2024-25", "2025-26"])]
    smb["depth"] = (smb.onball_mean_x - dev.onball_mean_x.mean()) / dev.onball_mean_x.std()
    import scouting_data as sd
    smb["role_position_flag"] = [bool(sd.EXPECTED_ROLES.get(p) is not None and int(r) not in sd.EXPECTED_ROLES[p])
                                 for p, r in zip(smb.listed_position, smb.role)]
    smb.drop(columns=["model_version", "data_version"]).to_parquet(OUT / "player_roles.parquet", index=False)
    wjson("role_names.json", rjson("data/roles/role_names_draft.json")["names"])
    rpq("data/scouting/player_ages.parquet")[["player_id", "age", "match_id", "date"]].to_parquet(OUT / "player_ages.parquet", index=False)
    rpq("data/system_fit/risk/risk_profile.parquet").to_parquet(OUT / "player_risk.parquet", index=False)
    export_turnover_danger()
    rpq("data/model/xpass_v1/player_season_xpass.parquet",
        columns=["season", "player_id", "team_id", "passes", "pcoe_per100", "pcoe_lo", "pcoe_hi", "pcoe_per100_open_play"]
        ).to_parquet(OUT / "player_pcoe.parquet", index=False)
    xg = rpq("data/model/player_season_xg.parquet")
    xg = xg[~xg.is_all_row][["season", "player_id", "team_id", "minutes", "np_goals", "npxg", "npxg_lo", "npxg_hi", "xa"]]
    xg["npxg_xa_p90"] = (xg.npxg + xg.xa) / xg.minutes.where(xg.minutes > 0) * 90
    xg.to_parquet(OUT / "player_xg.parquet", index=False)
    rpq("data/system_fit/risk/turnovers.parquet", columns=["match_id", "season", "player_id", "team_id", "x", "y", "kind", "value_lost"]
        ).to_parquet(OUT / "player_turnovers.parquet", index=False)
    sh = rpq("data/model/xg_shots.parquet", columns=["season", "match_id", "event_uid", "player_id", "team_id", "x", "y", "goal",
                                                     "is_penalty", "body_part", "minute"])
    pr = rpq("data/model/xg_v1.2/xg_shot_predictions.parquet", columns=["event_uid", "xg"])
    sh = sh.merge(pr, on="event_uid", how="left")
    sh.to_parquet(OUT / "shots.parquet", index=False)
    ps = rpq("data/clean/player_tables/player_season.parquet", columns=["season", "player_id", "player_name", "team_id", "team",
                                                                        "is_all_row", "minutes", "matches"])
    ps = ps[~ps.is_all_row].drop(columns="is_all_row")
    ps.to_parquet(OUT / "player_seasons.parquet", index=False)
    log(f"players: pv {len(pv)}, roles {len(smb)}, seasons {len(ps)}, shots {len(sh)}")


# ------------------------------------------------------------------------------------------------ matches
def export_turnover_danger():
    """Turnover danger per player-season (data/turnover_danger): actual vs expected opponent chances after his turnovers."""
    if not (ROOT / "data" / "turnover_danger" / "player_season.parquet").exists():
        return
    td = rpq("data/turnover_danger/player_season.parquet")
    gap = rpq("data/turnover_danger/pv_gap_player_season.parquet", columns=["season", "player_id", "n", "gap_npxg_per100", "gap_goal_per100", "usage"])
    cols = ["season", "player_id", "group", "minutes", "n", "turnovers_p90", "turnovers_p90_pct", "label"]
    for t in ("shot_a", "xg_a", "shot_b", "xg_b"):
        cols += [f"{t}_p90", f"exp_{t}_p90", f"above_{t}_p90", f"above_{t}_p90_lo", f"above_{t}_p90_hi", f"above_{t}_p90_pct",
                 f"above_{t}_per100", f"above_{t}_per100_lo", f"above_{t}_per100_hi"]
    rel = rjson("data/turnover_danger/reliability.json")
    out = td[cols].merge(gap.rename(columns={"n": "n_pv_turnovers"}), on=["season", "player_id"], how="left")
    out["reliability_xg_a_p90"] = rel["above_xg_a_p90"]["r"]
    out["reliability_shot_a_p90"] = rel["above_shot_a_p90"]["r"]
    out.to_parquet(OUT / "player_turnover_danger.parquet", index=False)


def export_matches():
    m = rpq("data/clean/matches_all.parquet", columns=["match_id", "season", "start_date", "home_team_id", "home_team", "away_team_id",
                                                       "away_team", "home_score", "away_score", "home_manager", "away_manager", "venue"])
    import roles as rl
    allowed = set(rl.allowed_matches().match_id)
    assert set(m.match_id) <= allowed, "a match outside the allowed set (2026-27 after round 10?)"
    m["date"] = pd.to_datetime(m.start_date).dt.strftime("%Y-%m-%d")
    m["season"] = m.season.str.replace(r"^(\d{4})/\d{2}(\d{2})$", r"\1-\2", regex=True)          # 2024/2025 -> 2024-25
    assert set(m.season) <= {"2024-25", "2025-26", "2026-27"}
    m.drop(columns="start_date").to_parquet(OUT / "matches.parquet", index=False)
    av = rpq("data/model/pv_v1_2/action_values.parquet",
             columns=["event_uid", "match_id", "season", "action_seq", "period", "minute", "team_id", "player_id", "type", "result",
                      "x", "y", "end_x", "end_y", "xg", "rating_value"])
    assert set(av.match_id) <= allowed
    ev = rpq("data/clean/events_all.parquet", columns=["event_uid", "expanded_minute", "second"])
    av = av.merge(ev, on="event_uid", how="left").sort_values(["match_id", "action_seq"]).reset_index(drop=True)
    av["t"] = av.expanded_minute.astype(float) * 60 + av.second.astype(float)
    av["t"] = av.groupby("match_id").t.transform(lambda s: s.ffill().bfill())       # inferred carries take the previous time
    # possession sequence: a run of consecutive actions by one team within a period
    new = (av.team_id != av.groupby("match_id").team_id.shift()) | (av.period != av.groupby("match_id").period.shift())
    av["seq"] = new.groupby(av.match_id).cumsum().astype("int32")
    # phase (possession phases v1.5), matched to the sequence start by time and team: approximate, for colouring only
    pp = rpq("data/context/possession_phases_v1_5.parquet", columns=["match_id", "team_id", "start_s", "phase_v1_5"])
    st = av.groupby(["match_id", "seq"]).agg(team_id=("team_id", "first"), t=("t", "first")).reset_index()
    st = st.dropna(subset=["t"]).sort_values("t")
    pp = pp.dropna(subset=["start_s"]).astype({"start_s": float}).sort_values("start_s")
    st = pd.merge_asof(st, pp, left_on="t", right_on="start_s", by=["match_id", "team_id"], direction="backward", tolerance=30.0)
    av = av.merge(st[["match_id", "seq", "phase_v1_5"]].rename(columns={"phase_v1_5": "phase"}), on=["match_id", "seq"], how="left")
    av = av.drop(columns=["expanded_minute", "second", "event_uid"])
    for c in ("x", "y", "end_x", "end_y", "xg", "rating_value", "t"):
        av[c] = av[c].astype("float32")
    av.to_parquet(OUT / "actions.parquet", index=False)
    log(f"matches {len(m)}; actions {len(av)}; sequences {av.groupby('match_id').seq.max().sum()}")


# ------------------------------------------------------------------------------------------------ results
def export_results():
    R = {}
    R["v1"] = {"keep_table": rcsv("data/system_fit/cv_keep_table.csv").to_dict("records"),
               "kept_model_test_2026_27": rcsv("data/system_fit/test_2026_27.csv").to_dict("records"),
               "scored": rjson("data/system_fit/test_scored.json")}
    R["movers"] = {"results": rjson("data/system_fit/movers/results.json"),
                   "per_mover": rcsv("data/system_fit/movers/per_mover.csv").to_dict("records")}
    R["v2"] = {"primary_test": rjson("data/system_fit_v2/primary_test.json"),
               "event_study_vs_placebo": rjson("data/system_fit_v2/event_study.json")["vs_placebo"],
               "event_study_counts": {k: rjson("data/system_fit_v2/event_study.json")[k] for k in ("n_events", "n_players")},
               "first_stage_F": rjson("data/system_fit_v2/point.json").get("first_stage_F"),
               "scored": rjson("data/system_fit_v2/scored.json")}
    R["v3"] = {"h_a": rjson("data/system_fit_v3/h_a.json"), "h_b": rjson("data/system_fit_v3/h_b.json"),
               "diagnostics": rjson("data/system_fit_v3/diagnostics_exploratory.json"),
               "per_mover": rcsv("data/system_fit_v3/per_mover.csv").to_dict("records")}
    R["v3_robust"] = {"h_a": rjson("data/system_fit_v3_robust/h_a_control_placebo.json"),
                      "h_b": rjson("data/system_fit_v3_robust/h_b_confounding.json"),
                      "h_a_placebo_draws": rcsv("data/system_fit_v3_robust/h_a_placebo_draws.csv")["full|P3"].round(5).tolist(),
                      "h_b_placebo_slopes": rcsv("data/system_fit_v3_robust/h_b_placebo_slopes.csv")["placebo_slope"].round(5).tolist()}
    stt = pd.DataFrame(rjson("data/context/style_ratings_v1/test_scored.json")["results"])
    R["style"] = {"opponent_variance_share": rcsv("data/context/style_ratings_v1/opponent_variance_share.csv").to_dict("records"),
                  "test_rmse": stt.pivot(index="metric", columns="model", values="rmse").reset_index().to_dict("records"),
                  "test_cover90": stt.pivot(index="metric", columns="model", values="cover90").reset_index().to_dict("records")}
    wjson("results.json", clean(R))
    log("results exported")


# ------------------------------------------------------------------------------------------------ scouting
def export_scouting():
    import scouting_data as sd
    t0 = time.time()
    for rel in ("data/scouting/player_ages.parquet", "data/scouting/m0_y1_current.pkl", "data/system_fit/risk/risk_profile.parquet",
                "data/roles/season_memberships.parquet", "data/system_fit_v3_robust/h_a_control_placebo.json",
                "data/roles/player_match_counts.parquet"):
        src(rel)
    ctx = sd.Context()
    cards, strips = {}, {}
    for pid in ctx.player_ids():
        c = sd.card_data(ctx, pid, templates=True)
        strips.setdefault(str(c["role"]), c["forecast"]["strip"])
        c["forecast"] = {k: v for k, v in c["forecast"].items() if k != "strip"}
        cards[str(pid)] = clean(c)
    wjson("scouting.json", {"label": sd.LABEL, "rule": "current data (2025-26 + 2026-27 r1-10); current movers' 2026-27 rows "
                            "excluded; no post-move outcome", "w_league": ctx.w_league, "disp_band": sd.DISP_BAND,
                            "strips_by_role": clean(strips), "cards": cards})
    log(f"scouting cards {len(cards)} ({time.time() - t0:.0f}s)")


# ------------------------------------------------------------------------------------------------ models
def export_models():
    import system_fit_v3_prereg as reg
    v3cfg = rjson("config/system_fit_v3_preregistration.json")
    v1cfg, v2cfg = rjson("config/system_fit_preregistration.json"), rjson("config/system_fit_v2_preregistration.json")
    xg_pre, xp_pre = src("config/xg_preregistration.json"), src("config/xpass_v2_preregistration.json")
    xgf, pvt, xpt = rjson("data/model/final_results.json"), rjson("data/model/pv_v1/test_scored.json"), rjson("data/model/xpass_v1/test_scored.json")
    stt = rjson("data/context/style_ratings_v1/test_scored.json")
    rows = pd.DataFrame(stt["results"])
    ax = rows[rows.metric.str.startswith("axis")].pivot(index="metric", columns="model", values="rmse")
    mv = rjson("data/system_fit/movers/results.json")["primary"]
    h_a, h_b = rjson("data/system_fit_v3/h_a.json"), rjson("data/system_fit_v3/h_b.json")
    models = [
        {"id": "xg", "name": "xG (xg-v1.2)", "card": "model_card_xg.md", "kind": "model",
         "verdict": "SUCCESS", "verdict_note": "beats both baselines on the held-out 2026-27 rounds 1-10 (scored once)",
         "summary": {"test_log_loss": xgf["test"]["main"]["log_loss"], "baseline_distance_angle_log_loss": xgf["test"]["distance_angle"]["log_loss"],
                     "test_auc": xgf["test"]["main"]["auc"], "context_variant_log_loss": xgf["test"]["context"]["log_loss"]},
         "hash": rjson("data/model/test_scored.json")["dev_results_sha256"], "hash_label": "dev results sha256"},
        {"id": "pv", "name": "Possession value (pv-v1 / v1.1)", "card": "model_card_pv.md", "kind": "model",
         "verdict": "SUCCESS", "verdict_note": "beats the xT grid and location-only baselines on 2026-27 rounds 1-10 (scored once)",
         "summary": {k: v["log_loss"] for k, v in pvt["results"]["scores"].items() if isinstance(v, dict)},
         "hash": pvt["settings_sha256"], "hash_label": "settings sha256"},
        {"id": "xpass", "name": "xPass (xpass-v1)", "card": "model_card_xpass.md", "kind": "model",
         "verdict": "SUCCESS", "verdict_note": "beats pass-type baselines on 2026-27 rounds 1-10; team context added nothing",
         "summary": {"main_log_loss": xpt["results"]["main"]["log_loss"], "context_log_loss": xpt["results"]["context"]["log_loss"],
                     "baseline_pass_type_log_loss": xpt["results"]["baseline: pass-type rate"]["log_loss"]},
         "hash": xpt["settings_sha256"], "hash_label": "settings sha256"},
        {"id": "style", "name": "Style ratings (style-ratings-v1)", "card": "model_card_style_ratings.md", "kind": "model",
         "verdict": "SUCCESS", "verdict_note": "the filter beats season, last-5 and league means on every axis in 2026-27 rounds 1-10; "
                                               "removing the opponent term worsens it",
         "summary": {"axis_rmse": ax.round(3).to_dict("index")}, "hash": stt["settings_sha256"], "hash_label": "settings sha256"},
        {"id": "roles", "name": "Roles (roles-v1)", "card": "roles_v1.md", "kind": "model", "verdict": "DESCRIPTIVE",
         "verdict_note": "unsupervised; validated by stability (bootstrap ARI), not a prediction test",
         "summary": {}, "hash": (ROOT / "data" / "roles" / "settings.sha256").read_text().strip(), "hash_label": "settings sha256"},
        {"id": "sf_v1", "name": "System fit v1 (pre-registered)", "card": None, "kind": "test", "verdict": "FAILURE",
         "verdict_note": "own-team style terms (M1) never beat the no-system model (M0) in cross-validation; M0 kept for all six outcomes",
         "summary": {}, "hash": v1cfg["settings_sha256"], "hash_label": "registration sha256"},
        {"id": "movers", "name": "Mover test (pre-registered)", "card": None, "kind": "test", "verdict": mv["verdict"],
         "verdict_note": f"M0 vs best baseline RMSE difference {mv['diff_vs_best']:+.4f}, 95% interval "
                         f"[{mv['diff_ci95'][0]:+.4f}, {mv['diff_ci95'][1]:+.4f}] (52 movers)",
         "summary": {"rmse": mv["rmse"]}, "hash": v1cfg["settings_sha256"], "hash_label": "registration sha256"},
        {"id": "sf_v2_iv", "name": "System fit v2: IV design (pre-registered)", "card": None, "kind": "test",
         "verdict": "NOT TESTABLE", "verdict_note": "both style axes had weak instruments", "summary": {},
         "hash": v2cfg["settings_sha256"], "hash_label": "registration sha256"},
        {"id": "sf_v2_es", "name": "System fit v2: manager-change event study (pre-registered, secondary)", "card": None, "kind": "test",
         "verdict": "FAILURE", "verdict_note": "primary outcome inside the placebo range on both axes (1 of 12 outcome-axis cells "
                                               "beyond placebo: defensive actions, axis 2)",
         "summary": {}, "hash": v2cfg["settings_sha256"], "hash_label": "registration sha256"},
        {"id": "sf_v3_a", "name": "System fit v3 H-A: profile follows the new system", "card": None, "kind": "test",
         "verdict": h_a["verdict"], "verdict_note": "pre-registered, previously used sample; exploratory robustness: the league-"
                                                    "role template does at least as well as the new team's",
         "summary": {"P3_minus_P1": h_a["full"]["P3_minus_P1"], "ci95": h_a["full"]["P3_minus_P1_ci95"]},
         "hash": v3cfg["settings_sha256"], "hash_label": "registration sha256"},
        {"id": "sf_v3_b", "name": "System fit v3 H-B: mismatch costs value", "card": None, "kind": "test",
         "verdict": h_b["verdict"], "verdict_note": "pre-registered, previously used sample; exploratory robustness: not specific "
                                                    "to the new team (random-team placebo at the 19th percentile)",
         "summary": {"slope": h_b["primary"]["slope"], "ci95": h_b["primary"]["slope_ci95"]},
         "hash": v3cfg["settings_sha256"], "hash_label": "registration sha256"},
        {"id": "sf_v3_robust", "name": "System fit v3 robustness", "card": None, "kind": "test", "verdict": "EXPLORATORY",
         "verdict_note": "shrinkage control, placebos and confounder checks; registered verdicts unchanged", "summary": {},
         "hash": None, "hash_label": None},
    ]
    gate = "2026-27 round 11 onwards; >= 30 movers with >= 450 post-move minutes"
    pending = [
        {"test": "v3 confirmatory H-A (profile follows the new system)", "registered_in": "v3 registration", "hash": v3cfg["settings_sha256"], "gate": gate},
        {"test": "v3 confirmatory H-B (mismatch costs value)", "registered_in": "v3 registration", "hash": v3cfg["settings_sha256"], "gate": gate},
        {"test": "H-D competition for the ball (displacement slope > 0)", "registered_in": "v3 amendment 2", "hash": v3cfg["amendment_2_sha256"], "gate": gate},
        {"test": "H-E age (age slope < 0)", "registered_in": "v3 amendment 2", "hash": v3cfg["amendment_2_sha256"], "gate": gate},
        {"test": "H-A2 new-team blend beats league-template blend", "registered_in": "v3 amendment 3", "hash": v3cfg["amendment_3_sha256"], "gate": gate},
        {"test": "H-B2 relative-mismatch slope < 0 (with unusualness)", "registered_in": "v3 amendment 3", "hash": v3cfg["amendment_3_sha256"], "gate": gate},
        {"test": "H-C unusualness slope < 0", "registered_in": "v3 amendment 3", "hash": v3cfg["amendment_3_sha256"], "gate": gate},
        {"test": "xPass v2 challenger vs v1", "registered_in": "config/xpass_v2_preregistration.json", "hash": sha(xp_pre),
         "gate": "2026-27 round 11 onwards, >= 100 new matches"},
        {"test": "xG D-Platt vs A", "registered_in": "config/xg_preregistration.json", "hash": sha(xg_pre),
         "gate": json.loads(xg_pre.read_text(encoding="utf-8")).get("trigger", "fresh matches")},
    ]
    done = json.loads(reg.MARKER.read_text(encoding="utf-8")) if reg.MARKER.exists() else {}
    assert not set(done) & set(reg.CONFIRMATORY_TESTS), "a confirmatory test has been scored"
    wjson("models.json", {"models": models, "pending": pending, "confirmatory_scored": sorted(set(done) & set(reg.CONFIRMATORY_TESTS))})
    log(f"models {len(models)}; pending {len(pending)}")


# ------------------------------------------------------------------------------------------------ main
def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    for f in (export_teams, export_players, export_matches, export_results, export_models, export_scouting):
        f()
    import shutil
    docs = OUT / "model_cards"
    docs.mkdir(exist_ok=True)
    for p in (ROOT / "docs").glob("*.md"):
        src(p.relative_to(ROOT).as_posix())
        shutil.copyfile(p, docs / p.name)
    files = {p.relative_to(OUT).as_posix(): {"bytes": p.stat().st_size, "sha256": sha(p)} for p in sorted(OUT.rglob("*"))
             if p.is_file() and p.name != "meta.json"}
    dv = [ln.split(":", 1)[1].strip() for ln in (ROOT / "data_version.txt").read_text().splitlines() if ln.startswith("version:")]
    meta = {"data_version": dv[0] if dv else None,
            "built": time.strftime("%Y-%m-%d %H:%M:%S"), "data_limit": "2024-25, 2025-26 and 2026-27 rounds 1-10",
            "inputs_sha256": dict(sorted(INPUTS.items())), "outputs": files,
            "total_bytes": int(sum(f["bytes"] for f in files.values()))}
    (OUT / "meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
    log(f"done: {len(files)} files, {meta['total_bytes'] / 1e6:.1f} MB, {len(INPUTS)} inputs hashed ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
