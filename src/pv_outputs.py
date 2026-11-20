"""pv-v1 outputs: action values, player-season and team-match tables, sense checks, model card.

    python src/pv_outputs.py        (after `python src/pv_model.py final`)

VALUES (VAEP): for action a_i of team T with P_s = P(T scores within 10 actions) and P_c = P(T concedes) after a_i,
  the previous state's probabilities are taken from T's point of view (if a_{i-1} was by the opponent, its P_s and
  P_c swap), and are 0 at the first action of a period and after a goal.
    offensive = P_s(a_i) - P_s(a_{i-1});  defensive = -(P_c(a_i) - P_c(a_{i-1}));  value = offensive + defensive
  Development seasons use the out-of-fold predictions; 2026-27 the frozen final models.
INTERVALS: 50 refits of both classifiers on development matches resampled with replacement (match-count weights),
  frozen settings; each refit's values give player-season totals; the 90% interval is the 5th-95th percentile of
  (refit total - mean refit total) added to the point total. Refits are saved to disk one by one.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pv_features as pf  # noqa: E402
import pv_model as pm  # noqa: E402
import xg_model as v1  # noqa: E402
import xpass_features as xpf  # noqa: E402
import xpass_model as xm  # noqa: E402
from build_player_tables import data_version  # noqa: E402

OUT = pm.OUT
CARD = xm.ROOT / "docs" / "model_card_pv.md"
N_BOOT = 50
SMALL_MIN = 900
BOOT_DIR = OUT / "boot"
FAMILY = {"pass": "passing", "cross": "passing", "corner": "set pieces", "free_kick": "set pieces", "throw_in": "set pieces",
          "goal_kick": "set pieces", "keeper_throw": "keeper", "carry": "carrying", "take_on": "dribbling", "shot": "shooting",
          "own_goal": "own goals", "tackle": "defending", "interception": "defending", "clearance": "defending",
          "block": "defending", "ball_recovery": "defending", "foul": "fouls", "keeper_save": "keeper", "keeper_claim": "keeper",
          "keeper_punch": "keeper", "keeper_pickup": "keeper", "keeper_sweeper": "keeper", "keeper_smother": "keeper"}


def vaep(a: pd.DataFrame, ps: np.ndarray, pc: np.ndarray) -> pd.DataFrame:
    """a sorted by match and action order; returns offensive, defensive and total value."""
    key = a.match_id.astype(np.int64).values * 10 + a.period.values
    team = a.team_id.values
    prev_ok = np.roll(key, 1) == key
    prev_ok[0] = False
    same = np.roll(team, 1) == team
    ps1, pc1 = np.roll(ps, 1), np.roll(pc, 1)
    prev_s = np.where(same, ps1, pc1)
    prev_c = np.where(same, pc1, ps1)
    g = pf.goal_side(a) != 0
    reset = ~prev_ok | np.roll(g, 1)
    prev_s = np.where(reset, 0.0, prev_s)
    prev_c = np.where(reset, 0.0, prev_c)
    off = ps - prev_s
    de = -(pc - prev_c)
    return pd.DataFrame({"p_scores": ps, "p_concedes": pc, "offensive": off, "defensive": de, "value": off + de}, index=a.index)


def frame_and_predictions() -> tuple[pd.DataFrame, dict]:
    settings, _ = pm.settings_and_hash()
    res = json.loads((OUT / "dev_results.json").read_text(encoding="utf-8"))
    d = pm.load(pm.ORDER, None)                       # all seasons, sorted by match and action order
    extra = [c for c in ("body", "score_diff") if c not in d.columns]
    if extra:
        d = d.merge(pd.read_parquet(OUT / "features.parquet", columns=["event_uid"] + extra), on="event_uid", how="left")
    d = d.sort_values(["match_id", "action_seq"]).reset_index(drop=True)
    for c in ("season", "type", "result", "body"):          # stored as categories; plain strings for group-bys
        d[c] = d[c].astype(str)
    oof = pd.read_parquet(OUT / "oof_dev.parquet", columns=["event_uid"] + [f"oof_{l}_{res['chosen_run']}" for l in pm.LABELS])
    tp = pd.read_parquet(OUT / "test_predictions.parquet")
    p = pd.concat([oof.rename(columns={f"oof_{l}_{res['chosen_run']}": f"p_{l}" for l in pm.LABELS}), tp], ignore_index=True)
    d = d.merge(p, on="event_uid", how="left")
    assert d.p_scores.notna().all() and d.p_concedes.notna().all()
    d["eval_status"] = np.where(d.season.isin(pm.DEV), "out-of-fold", "test (scored once)")
    return d, settings


def minutes_table() -> pd.DataFrame:
    ps = pd.read_parquet(pm.v1.CLEAN / "player_tables" / "player_season.parquet",
                         columns=["season", "player_id", "player_name", "team_id", "team", "is_all_row", "minutes", "matches"])
    return ps[~ps.is_all_row.astype(bool)].drop(columns="is_all_row")


def group_codes(d):
    key = d.season.astype(str) + "|" + d.player_id.astype("Int64").astype(str) + "|" + d.team_id.astype(str)
    return pd.factorize(key)


def bootstrap(d: pd.DataFrame, settings: dict, log=print) -> np.ndarray:
    """N_BOOT refits on resampled development matches; returns (N_BOOT, groups) player-season-team totals."""
    BOOT_DIR.mkdir(parents=True, exist_ok=True)
    codes, uniq = group_codes(d)
    G = len(uniq)
    dev = d.season.isin(pm.DEV).values
    spec = settings["features"]
    ref = d[dev]
    X, cat = pm.design_like(d, spec, ref)
    mids = np.array(sorted(d.match_id[dev].unique()))
    pos = pd.Series(np.arange(len(mids)), index=mids).reindex(d.match_id.values).fillna(-1).astype(int).values   # -1: 2026-27
    rng = np.random.default_rng(pm.SEED + 21)
    draws = [rng.integers(0, len(mids), len(mids)) for _ in range(N_BOOT)]
    has = d.player_id.notna().values
    sims = np.zeros((N_BOOT, G))
    for b in range(N_BOOT):
        fp = BOOT_DIR / f"refit_{b:02d}.npy"
        if fp.exists():
            sims[b] = np.load(fp)
            continue
        t0 = time.time()
        w = np.bincount(draws[b], minlength=len(mids))[pos[dev]].astype(float)
        keep = w > 0
        pr = {}
        for lab in pm.LABELS:
            m = pm.gbm(cat, settings["gbm_params"][lab]).fit(X[dev][keep], d[lab].values[dev][keep], sample_weight=w[keep])
            pr[lab] = m.predict_proba(X)[:, 1]
        v = vaep(d, pr["scores"], pr["concedes"]).value.values
        sims[b] = np.bincount(codes[has], v[has], G)
        np.save(fp, sims[b])
        log(f"    refit {b + 1}/{N_BOOT} ({time.time() - t0:.0f}s, {time.strftime('%H:%M')})")
    return sims


def player_tables(d: pd.DataFrame, sims: np.ndarray, version: str) -> pd.DataFrame:
    codes, uniq = group_codes(d)
    G = len(uniq)
    has = d.player_id.notna().values
    keys = pd.Series(uniq).str.split("|", expand=True)
    t = pd.DataFrame({"season": keys[0], "player_id": keys[1].astype(int), "team_id": keys[2].astype(int)})
    for c in ("value", "offensive", "defensive"):
        t[c] = np.bincount(codes[has], d[c].values[has], G)
    t["actions"] = np.bincount(codes[has], minlength=G)
    dev_mean = sims.mean(0)
    lo, hi = np.percentile(sims - dev_mean, [5, 95], axis=0)
    t["value_lo"], t["value_hi"] = t.value + lo, t.value + hi
    fam = d.type.map(FAMILY).values
    for f in sorted(set(FAMILY.values())):
        mk = has & (fam == f)
        t[f"value_{f.replace(' ', '_')}"] = np.bincount(codes[mk], d.value.values[mk], G)
    mins = minutes_table()
    t = t.merge(mins, on=["season", "player_id", "team_id"], how="left")
    for c in ("value", "value_lo", "value_hi", "offensive", "defensive"):
        t[f"{c}_per90"] = np.where(t.minutes > 0, t[c] / t.minutes * 90, np.nan)
    pg = xm.position_groups(d)
    t["position_group"] = [pg.get((s, p), "unknown") for s, p in zip(t.season, t.player_id)]
    t["small_sample"] = t.minutes.fillna(0) < SMALL_MIN
    t["eval_status"] = np.where(t.season.isin(pm.DEV), "out-of-fold", "test (scored once)")
    t["model_version"], t["data_version"] = pm.MODEL_VERSION, version
    return t.sort_values(["season", "value"], ascending=[True, False]).reset_index(drop=True)


def team_match(d: pd.DataFrame, version: str) -> pd.DataFrame:
    tm = d.groupby(["match_id", "season", "team_id"]).agg(value=("value", "sum"), offensive=("offensive", "sum"),
                                                          defensive=("defensive", "sum"), actions=("value", "size")).reset_index()
    xg = pd.read_parquet(xm.ROOT / "data" / "model" / "xg_v1.2" / "team_match_xg.parquet",
                         columns=["match_id", "team_id", "team", "opponent", "goals_for", "goals_against", "xg_for", "xg_against"])
    tm = tm.merge(xg, on=["match_id", "team_id"], how="left")
    tm["goal_diff"], tm["xg_diff"] = tm.goals_for - tm.goals_against, tm.xg_for - tm.xg_against
    tm["model_version"], tm["data_version"] = pm.MODEL_VERSION, version
    return tm


def sense_checks(d: pd.DataFrame, players: pd.DataFrame, tm: pd.DataFrame) -> dict:
    out = {}
    rows = []
    for scope, x in (("development", tm[tm.season.isin(pm.DEV)]), ("2026-27 (test)", tm[~tm.season.isin(pm.DEV)])):
        rows.append({"scope": scope, "team-matches": len(x), "corr(value, goal difference)": x.value.corr(x.goal_diff),
                     "corr(value, xG difference)": x.value.corr(x.xg_diff),
                     "corr(offensive, goals for)": x.offensive.corr(x.goals_for),
                     "corr(value excl. shots & own goals, goal difference)": np.nan})
    out["match_corr"] = pd.DataFrame(rows)
    # the same correlation without shot and own-goal values (does the value of play before the shot track results?)
    np_ = d[~d.type.isin(["shot", "own_goal"])].groupby(["match_id", "team_id"]).value.sum().rename("v_ns")
    t2 = tm.merge(np_.reset_index(), on=["match_id", "team_id"], how="left")
    for i, (scope, x) in enumerate((("development", t2[t2.season.isin(pm.DEV)]), ("2026-27 (test)", t2[~t2.season.isin(pm.DEV)]))):
        out["match_corr"].loc[i, "corr(value excl. shots & own goals, goal difference)"] = x.v_ns.corr(x.goal_diff)
    q = players[~players.small_sample]
    cols = ["season", "player_name", "team", "position_group", "minutes", "value", "value_per90", "value_lo_per90", "value_hi_per90"]
    out["top_overall"] = q.sort_values("value_per90", ascending=False).groupby("season").head(15)[cols]
    out["top_by_position"] = (q.sort_values("value_per90", ascending=False).groupby(["season", "position_group"]).head(15)
                              [cols].sort_values(["season", "position_group", "value_per90"], ascending=[True, True, False]))
    names = minutes_table().drop_duplicates(["season", "player_id"]).set_index(["season", "player_id"]).player_name
    m = pd.read_parquet(pm.v1.CLEAN / "matches_all.parquet", columns=["match_id", "home_team", "away_team", "home_score", "away_score"])
    lab = dict(zip(m.match_id, m.home_team + " " + m.home_score.astype(str) + "-" + m.away_score.astype(str) + " " + m.away_team))
    a = d.assign(player=[names.get((s, p), "?") if pd.notna(p) else "?" for s, p in zip(d.season, d.player_id)],
                 match=d.match_id.map(lab))
    ac = ["season", "match", "minute", "player", "type", "result", "x", "y", "end_x", "end_y", "offensive", "defensive", "value"]
    out["top_actions"] = a.nlargest(10, "value")[ac]
    out["bottom_actions"] = a.nsmallest(10, "value")[ac]
    dv = d[d.season.isin(pm.DEV)].copy()
    dv["zone"] = xpf.zone(dv.x.values, dv.y.values)
    dv["third"] = np.select([dv.x < 35, dv.x < 70], ["defensive third", "middle third"], "final third")
    out["by_type"] = (dv.groupby("type").agg(actions=("value", "size"), mean_value=("value", "mean"), total=("value", "sum"),
                                             mean_offensive=("offensive", "mean"), mean_defensive=("defensive", "mean"),
                                             success_rate=("result", lambda s: (s == "success").mean()))
                      .sort_values("total", ascending=False).reset_index())
    sel = dv[dv.type.isin(["pass", "cross", "carry", "take_on", "tackle", "interception", "clearance", "ball_recovery", "block"])]
    out["by_type_third"] = sel.pivot_table(index="type", columns="third", values="value", aggfunc="mean").reset_index()
    out["by_type_zone"] = (sel.groupby(["type", "zone"]).agg(actions=("value", "size"), mean_value=("value", "mean"))
                           .reset_index().sort_values(["type", "mean_value"], ascending=[True, False]))
    out["by_type_result_third"] = (sel.groupby(["type", "result", "third"]).value.mean().unstack("third").reset_index())
    return out


def build_all(log=print) -> dict:
    t0 = time.time()
    version = data_version()
    d, settings = frame_and_predictions()
    d = d.join(vaep(d, d.p_scores.values, d.p_concedes.values).drop(columns=["p_scores", "p_concedes"]))
    av = d[["event_uid", "match_id", "season", "action_seq", "period", "minute", "team_id", "player_id", "type", "result",
            "x", "y", "end_x", "end_y", "p_scores", "p_concedes", "offensive", "defensive", "value", "eval_status"]].copy()
    av["model_version"], av["data_version"] = pm.MODEL_VERSION, version
    av.to_parquet(OUT / "action_values.parquet", index=False)
    log(f"  action values written ({time.time() - t0:.0f}s)")
    sims = bootstrap(d, settings, log=log)
    players = player_tables(d, sims, version)
    players.to_parquet(OUT / "player_season_pv.parquet", index=False)
    tm = team_match(d, version)
    tm.to_parquet(OUT / "team_match_pv.parquet", index=False)
    sc = sense_checks(d, players, tm)
    for k, v in sc.items():
        v.to_csv(OUT / f"sense_{k}.csv", index=False)
    write_card(settings, sc)
    log(f"  outputs done ({time.time() - t0:.0f}s)")
    return sc


def write_card(settings: dict, sc: dict) -> None:
    md = v1._md
    _, h = pm.settings_and_hash()
    res = json.loads((OUT / "dev_results.json").read_text(encoding="utf-8"))
    marker = json.loads(pm.MARKER.read_text(encoding="utf-8"))
    ver = pd.read_csv(OUT / "action_verification.csv")
    vs = ver.groupby("check").agg(team_matches=("diff", "size"), mismatches=("diff", lambda s: int((s != 0).sum())),
                                  actions=("actions", "sum"), reference=("reference", "sum")).reset_index()
    acts = pd.read_parquet(OUT / "actions.parquet", columns=["type", "season"])
    feats = pd.read_parquet(OUT / "features.parquet", columns=["season", "scores", "concedes"])
    base = feats.groupby("season")[["scores", "concedes"]].agg(["mean", "sum", "size"])
    base.columns = [f"{a} {b}".replace("mean", "rate").replace("sum", "positives").replace("size", "actions") for a, b in base.columns]
    sel = pd.DataFrame(res["selection"])
    bl = pd.read_csv(OUT / "model_vs_baselines_dev.csv")
    fold_params = {lab: res["runs"]["BASE+SHOT+STATE"][lab]["params"] for lab in pm.LABELS}
    test = pd.DataFrame([{"label": lab, "model": mname, **met} for lab, r in marker["results"].items()
                         for mname, met in r.items() if isinstance(met, dict)])
    lines = [
        "# Model card: possession value (pv-v1, VAEP-style)", "",
        f"- **Model version:** pv-v1 · **Data version:** {settings['data_version']} · **Settings sha256:** `{h}`",
        "- **Code:** src/pv_actions.py, src/pv_features.py, src/pv_model.py, src/pv_outputs.py; visuals src/viz/build_pv_visuals.py",
        "- **What it is:** every on-ball action valued by how much it changes the acting team's chance of scoring and of "
        "conceding within the next 10 actions (VAEP: Decroos et al., 2019).",
        "- **Test:** 2026-27 rounds 1-10 had never been used for possession value; scored once "
        f"({marker['scored_at']}), guarded against re-scoring.", "",
        "## 1. Actions", "",
        "Built from the verified event data (src/pv_actions.py documents the full mapping). Carries are INFERRED: between two "
        "consecutive actions of the same team, match and period with no in-play event between them, a carry is added when "
        "the ball moved more than 3 m from the first action's end to the second's start; never across a dead ball (after a "
        "shot, own goal, foul or offside pass, or into a set-piece restart).", "",
        md(acts.type.value_counts().rename_axis("type").reset_index(name="actions"), 0), "",
        "**Verification (per team-match):** action counts equal the verified player tables (summed per team) and every "
        "action type equals its source events. Inferred carries are not verifiable and are reported separately.", "",
        md(vs, 0), "",
        "## 2. Labels and features", "",
        "scores / concedes = the acting team scores / concedes within the action and the next 9 actions of the same match "
        "and period (own goals count for the team that benefits; the window never crosses a period end).", "",
        md(base.reset_index(), 5), "",
        "Feature groups: BASE (a0 and the two previous actions: type, result, body part, start/end x,y, distance and angle "
        "to goal, movement, time gaps, same team), SHOT (xg-v1.2 for shots: out-of-fold on development, frozen model on "
        "2026-27), STATE (score difference, minute, home, players on the pitch), START (how the possession began), OPP and "
        "OWN (pre-match style ratings, as in xPass v2). Never: player or team identity, phase labels.", "",
        "## 3. Models and selection (development seasons, 5 match-grouped folds, seeds as before)", "",
        "HistGradientBoosting per label. **Tuning (deviation from the requested full grid, decided before any result, for "
        "run time):** the full 2 x 3 x 3 grid of learning rate {0.03, 0.1} x leaves {15, 63, 255} x minimum leaf "
        "{50, 200, 400} costs ~52 min per tuning at this size (measured), ~35 h for the selection. A balanced 6-point design "
        "(every level of every factor twice; each fitted to 600 trees and scored every 50 trees, 50-600) was used instead, "
        "tuned inside each training fold on an inner 20% match split, once per label and fold on the starting set; the "
        "added groups were compared at those fold settings.", "",
        f"Per-fold settings (starting set): {json.dumps(fold_params)}", "",
        "Selection: start from BASE + SHOT + STATE; add START, OPP, OWN in turn; keep a group only if log loss improves in "
        "all 5 folds for both labels and each label's pooled ECE rises by no more than 0.002.", "",
        md(sel, 5), "",
        f"**Groups kept:** {', '.join(res['groups_kept']) or 'none'}. **Final settings (tuned on all development data):** "
        f"{json.dumps(settings['gbm_params'])}.", "",
        "## 4. Against baselines (development, out-of-fold, same folds)", "",
        "xT baseline: a 16 x 12 expected-threat grid (Singh) built from each training fold (moves, shots, goals per zone, "
        "value iteration), turned into probabilities by a logistic calibration on the acting team's xT after the action, "
        "the opponent's xT if the action failed, and goal / own goal now. Location-only: boosting on the action's start and "
        "end x, y only (fixed settings). Logistic regression: the chosen feature set (one-hot categories, standardised "
        "numbers, missing indicators).", "",
        md(bl, 5), "",
        "## 5. Values", "",
        "value = (change in P(scores)) - (change in P(concedes)) from the previous state, taken from the acting team's point "
        "of view, reset to 0 at a period start and after a goal; offensive and defensive parts reported. Player-season "
        "totals and per 90 (verified minutes), by action family, with 90% intervals from 50 refits on resampled "
        "development matches; small_sample = under 900 minutes.", "",
        "## 6. Sense checks", "",
        "Match level (team-match summed value):", "", md(sc["match_corr"], 3), "",
        "A team's summed value includes its goals (a scored shot's value) by construction, so the correlation with goal "
        "difference is partly mechanical; the column without shots and own goals shows how much the build-up values alone "
        "track results.", "",
        "Top 15 by value per 90 (900+ minutes), per season:", "", md(sc["top_overall"], 3), "",
        "Most valuable single actions:", "", md(sc["top_actions"], 3), "", "Most negative single actions:", "",
        md(sc["bottom_actions"], 3), "",
        "Value by action type (development):", "", md(sc["by_type"], 4), "",
        "Mean value by type and third (start location; development):", "", md(sc["by_type_third"], 4), "",
        "## 7. Test: 2026-27 rounds 1-10 (scored once)", "", md(test, 4), "",
        "## Limitations", "",
        "- Carries are inferred from gaps between events; take-ons and carries are not distinguished by the provider beyond "
        "the TakeOn event.",
        "- The 10-action window and the reset after goals follow VAEP; values for shots are dominated by goals scored.",
        "- Aerial duels, ball touches and dispossessions are not actions (not in the requested list); they still separate "
        "actions in time but do not appear in the previous-action features.",
        "- Tuning used a 6-point design and fold settings fixed from the starting set (section 3).",
        "- Restarts that follow the end of an opponent's attack (goal kicks, keeper pickups and claims) receive large "
        "DEFENSIVE value: the previous state is the opponent's attack, so the restart collects the credit for the danger "
        "ending (a known VAEP property). Goalkeepers' and goal-kick takers' totals are inflated by it; compare them within "
        "position.",
        "- Team-match totals average above zero (the first action after a period start or a goal is valued against 0, "
        "and the restart credit above), so summed value is best compared between teams, not read as goals.", ""]
    CARD.write_text("\n".join(lines), encoding="utf-8", newline="\n")


def rebuild_card() -> None:
    """The model card from the saved sense-check tables (no refits, no scoring)."""
    settings, _ = pm.settings_and_hash()
    names = ["match_corr", "top_overall", "top_by_position", "top_actions", "bottom_actions", "by_type", "by_type_third",
             "by_type_zone", "by_type_result_third"]
    write_card(settings, {k: pd.read_csv(OUT / f"sense_{k}.csv") for k in names})


if __name__ == "__main__":
    if "card" in sys.argv:
        rebuild_card()
    else:
        build_all(log=lambda s: print(s, flush=True))
