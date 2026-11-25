"""Possession value v1.1 (pv-v1.1): the frozen pv-v1 classifiers, two changes to how actions are valued.

    python src/pv_v11.py values    action values (rating and match columns), restart baselines, rule counts
    python src/pv_v11.py boot      50 refits for intervals (the same resamples and settings as pv-v1), saved one by one
    python src/pv_v11.py tables    player-season and team-match tables, sense checks, report, model-card section
    python src/pv_v11.py freeze    record the pv-v1.1 file hashes (data/model/pv_v1_1/frozen_hashes.json)

NO RETRAINING: point values use pv-v1's saved predictions (out-of-fold for 2024-25 and 2025-26, the frozen final models
for 2026-27). The refits in `boot` exist only for intervals, exactly as in pv-v1 (same seed, same match draws).

MATCH columns (match_*): pv-v1's outcome-based VAEP values, unchanged; for describing games.
RATING columns (rating_*), for player ratings:
  1. Shots: rating = xG of the shot (xg-v1.2: out-of-fold for development, the frozen model for 2026-27) minus the
     acting team's P(scores) before the shot (rating_defensive = 0). A miss no longer counts 0 and a goal no longer 1.
  2. Own goals: rating 0; their (match) value is kept in own_goal_value and excluded from ratings.
  3. Restarts (goal kicks, throw-ins, corners, free kicks, and a keeper's throw or pass that restarts play after the
     ball went dead): the change is measured from a fixed dead-ball baseline instead of from the opponent's previous
     action. Baseline = the development-data mean P(scores) and P(concedes) after restarts of that type in that start
     zone (7 x 5 grid of 15 m x 13.6 m; zones with fewer than 50 development restarts use the type mean). A keeper
     restart "after the ball went dead" = keeper_throw or a keeper pass whose previous action in the period was a shot,
     own goal, foul or offside pass (pv-v1's dead-ball rule). Keeper saves, catches (pickups), claims, punches,
     smothers and sweeper actions keep their normal value.
  Every other action: rating = match value. The next action's starting state is unchanged.
"""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pv_model as pm  # noqa: E402
import pv_outputs as po  # noqa: E402
import xpass_model as xm  # noqa: E402
from build_player_tables import data_version  # noqa: E402

ROOT = xm.ROOT
OUT = ROOT / "data" / "model" / "pv_v1_1"
BOOT = OUT / "boot"
VERSION = "pv-v1.1"
CARD = ROOT / "docs" / "model_card_pv.md"
RESTART_TYPES = ["goal_kick", "throw_in", "corner", "free_kick"]
KEEPER_RESTART = "keeper_restart"
BX, BY, MIN_ZONE = 7, 5, 50
DEAD_PREV = {"shot", "own_goal", "foul"}
SMALL_MIN = po.SMALL_MIN
FAMILY = po.FAMILY


# ------------------------------------------------------------------------------------------------- values
def frame() -> tuple[pd.DataFrame, dict]:
    d, settings = po.frame_and_predictions()
    xg = pd.read_parquet(ROOT / "data" / "model" / "xg_v1.2" / "xg_shot_predictions.parquet", columns=["event_uid", "xg"])
    d = d.merge(xg, on="event_uid", how="left")
    assert d.loc[d.type == "shot", "xg"].notna().all()
    src = pd.read_parquet(pm.OUT / "actions.parquet", columns=["event_uid", "src_type"])
    d = d.merge(src, on="event_uid", how="left")
    kp = pd.read_parquet(ROOT / "data" / "model" / "xpass_passes.parquet", columns=["event_uid", "keeper"])
    d = d.merge(kp, on="event_uid", how="left")
    d["keeper"] = d.keeper.fillna(False).astype(bool)
    d = d.sort_values(["match_id", "action_seq"]).reset_index(drop=True)
    d["restart_kind"] = restart_kind(d)
    d["zone_key"] = zone_key(d)
    return d, settings


def restart_kind(d: pd.DataFrame) -> np.ndarray:
    key = d.match_id.astype(np.int64).values * 10 + d.period.values
    same_period = np.r_[False, key[1:] == key[:-1]]
    prev_type = np.r_[[""], d.type.values[:-1]]
    prev_src = np.r_[[""], d.src_type.astype(str).values[:-1]]
    prev_dead = same_period & (pd.Series(prev_type).isin(DEAD_PREV).values | (prev_src == "OffsidePass"))
    keeper_ball = d.type.eq("keeper_throw").values | (d.type.eq("pass").values & d.keeper.values)
    kind = np.where(d.type.isin(RESTART_TYPES).values, d.type.values, "")
    return np.where((kind == "") & keeper_ball & prev_dead, KEEPER_RESTART, kind)


def zone_key(d: pd.DataFrame) -> np.ndarray:
    ix = np.clip(np.floor(d.x.values / (105 / BX)), 0, BX - 1).astype(int)
    iy = np.clip(np.floor(d.y.values / (68 / BY)), 0, BY - 1).astype(int)
    return np.where(d.restart_kind.values != "", d.restart_kind.values + "|" + (ix * BY + iy).astype(str), "")


def restart_baseline(d: pd.DataFrame, ps: np.ndarray, pc: np.ndarray) -> dict:
    """Mean P(scores) / P(concedes) after development restarts, by type and zone (type mean for thin zones)."""
    dev = d.season.isin(pm.DEV).values & (d.restart_kind.values != "")
    t = pd.DataFrame({"kind": d.restart_kind.values[dev], "zone": d.zone_key.values[dev], "ps": ps[dev], "pc": pc[dev]})
    by_type = t.groupby("kind").agg(ps=("ps", "mean"), pc=("pc", "mean"), n=("ps", "size"))
    by_zone = t.groupby("zone").agg(ps=("ps", "mean"), pc=("pc", "mean"), n=("ps", "size"))
    out = {}
    for z, r in by_zone.iterrows():
        k = z.split("|")[0]
        src = r if r.n >= MIN_ZONE else by_type.loc[k]
        out[z] = (float(src.ps), float(src.pc), int(r.n), bool(r.n >= MIN_ZONE))
    for k, r in by_type.iterrows():
        out[k] = (float(r.ps), float(r.pc), int(r.n), True)
    return out


def values(d: pd.DataFrame, ps: np.ndarray, pc: np.ndarray, base: dict | None = None) -> tuple[pd.DataFrame, dict]:
    v = po.vaep(d, ps, pc)
    prev_s = ps - v.offensive.values
    off, de = v.offensive.values.copy(), v.defensive.values.copy()
    if base is None:
        base = restart_baseline(d, ps, pc)
    shot = d.type.eq("shot").values
    off[shot], de[shot] = d.xg.values[shot] - prev_s[shot], 0.0
    og = d.type.eq("own_goal").values
    off[og], de[og] = 0.0, 0.0
    rk = d.restart_kind.values != ""
    zk = d.zone_key.values[rk]
    kinds = d.restart_kind.values[rk]
    bs = np.array([base[z][0] if z in base else base[k][0] for z, k in zip(zk, kinds)])
    bc = np.array([base[z][1] if z in base else base[k][1] for z, k in zip(zk, kinds)])
    off[rk], de[rk] = ps[rk] - bs, -(pc[rk] - bc)
    out = pd.DataFrame({"p_scores": ps, "p_concedes": pc,
                        "match_offensive": v.offensive.values, "match_defensive": v.defensive.values, "match_value": v.value.values,
                        "rating_offensive": off, "rating_defensive": de, "rating_value": off + de,
                        "own_goal_value": np.where(og, v.value.values, 0.0)}, index=d.index)
    return out, base


def stage_values():
    t0 = time.time()
    d, _ = frame()
    v, base = values(d, d.p_scores.values, d.p_concedes.values)
    av = d[["event_uid", "match_id", "season", "action_seq", "period", "minute", "team_id", "player_id", "type", "result",
            "x", "y", "end_x", "end_y", "xg", "restart_kind", "eval_status"]].join(v)
    av["model_version"], av["data_version"] = VERSION, data_version()
    av.to_parquet(OUT / "action_values.parquet", index=False)
    po_json(OUT / "restart_baseline.json", {"grid": [BX, BY], "min_zone": MIN_ZONE,
                                            "baseline": {k: {"p_scores": a, "p_concedes": b, "n_dev": n, "own_zone": z}
                                                         for k, (a, b, n, z) in base.items()}})
    changed = ~np.isclose(av.rating_value, av.match_value, atol=1e-12)
    rows = []
    for rule, mask in [("shot: xG - P(scores) before", av.type.eq("shot")), ("own goal: moved to own_goal_value", av.type.eq("own_goal"))] + \
            [(f"restart baseline: {k}", av.restart_kind.eq(k)) for k in RESTART_TYPES + [KEEPER_RESTART]]:
        m = mask.values
        rows.append({"rule": rule, "actions": int(m.sum()), "value_changed": int((m & changed).sum()),
                     "dev_actions": int((m & av.season.isin(pm.DEV).values).sum()),
                     "match_value_total_dev": float(av.match_value[m & av.season.isin(pm.DEV).values].sum()),
                     "rating_value_total_dev": float(av.rating_value[m & av.season.isin(pm.DEV).values].sum())})
    rows.append({"rule": "all other actions (unchanged)", "actions": int((~changed).sum()), "value_changed": 0,
                 "dev_actions": int((~changed & av.season.isin(pm.DEV).values).sum()), "match_value_total_dev": np.nan,
                 "rating_value_total_dev": np.nan})
    pd.DataFrame(rows).to_csv(OUT / "rule_counts.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False))
    print(f"values: {len(av):,} actions ({time.time() - t0:.0f}s)")


def po_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=1, sort_keys=True, default=str), encoding="utf-8", newline="\n")


# ------------------------------------------------------------------------------------------------- intervals
def stage_boot(log=print):
    """pv-v1's 50 refits, recomputed (same draws); per refit: player-season-team totals of rating and match value."""
    BOOT.mkdir(parents=True, exist_ok=True)
    d, settings = frame()
    codes, uniq = po.group_codes(d)
    G = len(uniq)
    dev = d.season.isin(pm.DEV).values
    X, cat = pm.design_like(d, settings["features"], d[dev])
    mids = np.array(sorted(d.match_id[dev].unique()))
    pos = pd.Series(np.arange(len(mids)), index=mids).reindex(d.match_id.values).fillna(-1).astype(int).values
    rng = np.random.default_rng(pm.SEED + 21)                     # identical to pv_outputs.bootstrap
    draws = [rng.integers(0, len(mids), len(mids)) for _ in range(po.N_BOOT)]
    has = d.player_id.notna().values
    for b in range(po.N_BOOT):
        fp = BOOT / f"refit_{b:02d}.npz"
        if fp.exists():
            continue
        t0 = time.time()
        w = np.bincount(draws[b], minlength=len(mids))[pos[dev]].astype(float)
        keep = w > 0
        pr = {}
        for lab in pm.LABELS:
            m = pm.gbm(cat, settings["gbm_params"][lab]).fit(X[dev][keep], d[lab].values[dev][keep], sample_weight=w[keep])
            pr[lab] = m.predict_proba(X)[:, 1]
        v, _ = values(d, pr["scores"], pr["concedes"])
        np.savez(fp, rating=np.bincount(codes[has], v.rating_value.values[has], G),
                 match=np.bincount(codes[has], v.match_value.values[has], G))
        log(f"    refit {b + 1}/{po.N_BOOT} ({time.time() - t0:.0f}s, {time.strftime('%H:%M')})")


def load_boot() -> dict:
    fs = [BOOT / f"refit_{b:02d}.npz" for b in range(po.N_BOOT)]
    assert all(f.exists() for f in fs), "run `python src/pv_v11.py boot` first"
    z = [np.load(f) for f in fs]
    return {k: np.stack([x[k] for x in z]) for k in ("rating", "match")}


# ------------------------------------------------------------------------------------------------- tables
def player_tables(d: pd.DataFrame, sims: dict, version: str) -> pd.DataFrame:
    codes, uniq = po.group_codes(d)
    G = len(uniq)
    has = d.player_id.notna().values
    keys = pd.Series(uniq).str.split("|", expand=True)
    t = pd.DataFrame({"season": keys[0], "player_id": keys[1].astype(int), "team_id": keys[2].astype(int)})
    for c in ("rating_value", "rating_offensive", "rating_defensive", "match_value", "match_offensive", "match_defensive",
              "own_goal_value"):
        t[c] = np.bincount(codes[has], d[c].values[has], G)
    t["actions"] = np.bincount(codes[has], minlength=G)
    for k in ("rating", "match"):
        s = sims[k]
        lo, hi = np.percentile(s - s.mean(0), [5, 95], axis=0)
        t[f"{k}_value_lo"], t[f"{k}_value_hi"] = t[f"{k}_value"] + lo, t[f"{k}_value"] + hi
    fam = d.type.map(FAMILY).values
    for f in sorted(set(FAMILY.values()) - {"own goals"}):
        mk = has & (fam == f)
        t[f"rating_value_{f.replace(' ', '_')}"] = np.bincount(codes[mk], d.rating_value.values[mk], G)
    t = t.merge(po.minutes_table(), on=["season", "player_id", "team_id"], how="left")
    per90 = [c for c in t.columns if c.startswith(("rating_", "match_")) or c == "own_goal_value"]
    for c in per90:
        t[f"{c}_per90"] = np.where(t.minutes > 0, t[c] / t.minutes * 90, np.nan)
    pg = xm.position_groups(d)
    t["position_group"] = [pg.get((s, p), "unknown") for s, p in zip(t.season, t.player_id)]
    t["small_sample"] = t.minutes.fillna(0) < SMALL_MIN
    t["eval_status"] = np.where(t.season.isin(pm.DEV), "out-of-fold", "test (scored once)")
    t["model_version"], t["data_version"] = VERSION, version
    return t.sort_values(["season", "rating_value"], ascending=[True, False]).reset_index(drop=True)


def team_match(d: pd.DataFrame, version: str) -> pd.DataFrame:
    bu = ~d.type.isin(["shot", "own_goal"])
    tm = (d.assign(rating_buildup=np.where(bu, d.rating_value, 0.0), match_buildup=np.where(bu, d.match_value, 0.0))
          .groupby(["match_id", "season", "team_id"])
          .agg(rating_value=("rating_value", "sum"), match_value=("match_value", "sum"),
               rating_buildup=("rating_buildup", "sum"), match_buildup=("match_buildup", "sum"),
               own_goal_value=("own_goal_value", "sum"), actions=("rating_value", "size")).reset_index())
    xg = pd.read_parquet(ROOT / "data" / "model" / "xg_v1.2" / "team_match_xg.parquet",
                         columns=["match_id", "team_id", "team", "opponent", "goals_for", "goals_against", "xg_for", "xg_against"])
    tm = tm.merge(xg, on=["match_id", "team_id"], how="left")
    tm["goal_diff"], tm["xg_diff"] = tm.goals_for - tm.goals_against, tm.xg_for - tm.xg_against
    tm["model_version"], tm["data_version"] = VERSION, version
    return tm


def top15(t: pd.DataFrame, col: str, by=("season",)) -> pd.DataFrame:
    q = t[~t.small_sample & (t.position_group != "unknown")]
    return q.sort_values(col, ascending=False).groupby(list(by)).head(15)


def sense(players: pd.DataFrame, tm: pd.DataFrame) -> dict:
    out = {}
    v1 = pd.read_parquet(pm.OUT / "player_season_pv.parquet")
    rows = []
    for s in sorted(players.season.unique()):
        b = top15(v1[v1.season == s], "value_per90")
        a = top15(players[players.season == s], "rating_value_per90")
        rows.append({"season": s, "gk_in_top15_before (pv-v1 value)": int((b.position_group == "goalkeeper").sum()),
                     "gk_in_top15_after (pv-v1.1 rating)": int((a.position_group == "goalkeeper").sum()),
                     "gk_share_before": (b.position_group == "goalkeeper").mean(),
                     "gk_share_after": (a.position_group == "goalkeeper").mean()})
    out["gk_share_top15"] = pd.DataFrame(rows)
    cols = ["season", "player_name", "team", "position_group", "minutes", "rating_value", "rating_value_per90",
            "rating_value_lo_per90", "rating_value_hi_per90", "match_value_per90"]
    out["top15_season"] = top15(players, "rating_value_per90")[cols]
    out["top15_position"] = (top15(players, "rating_value_per90", ("season", "position_group"))[cols]
                             .sort_values(["season", "position_group", "rating_value_per90"], ascending=[True, True, False]))
    rows = []
    for scope, x in (("development", tm[tm.season.isin(pm.DEV)]), ("2026-27 (test)", tm[~tm.season.isin(pm.DEV)])):
        rows.append({"scope": scope, "team-matches": len(x),
                     "corr(rating value, goal diff)": x.rating_value.corr(x.goal_diff),
                     "corr(rating value, xG diff)": x.rating_value.corr(x.xg_diff),
                     "corr(rating build-up only, goal diff)": x.rating_buildup.corr(x.goal_diff),
                     "corr(rating build-up only, xG diff)": x.rating_buildup.corr(x.xg_diff),
                     "corr(match value, goal diff) [pv-v1]": x.match_value.corr(x.goal_diff),
                     "corr(match build-up only, goal diff) [pv-v1]": x.match_buildup.corr(x.goal_diff),
                     "mean team-match rating value": x.rating_value.mean(), "mean team-match match value": x.match_value.mean()})
    out["match_corr"] = pd.DataFrame(rows)
    return out


def stage_tables():
    version = data_version()
    av = pd.read_parquet(OUT / "action_values.parquet")
    d = av.sort_values(["match_id", "action_seq"]).reset_index(drop=True)
    for c in ("season", "type", "result"):
        d[c] = d[c].astype(str)
    sims = load_boot()
    players = player_tables(d, sims, version)
    players.to_parquet(OUT / "player_season_pv.parquet", index=False)
    tm = team_match(d, version)
    tm.to_parquet(OUT / "team_match_pv.parquet", index=False)
    sc = sense(players, tm)
    for k, v in sc.items():
        v.to_csv(OUT / f"sense_{k}.csv", index=False, encoding="utf-8")
    write_card(sc)
    print(sc["gk_share_top15"].to_string(index=False))
    print(sc["match_corr"].round(3).T.to_string())


def write_card(sc: dict) -> None:
    md = pm.v1._md if hasattr(pm, "v1") and hasattr(pm.v1, "_md") else None
    rc = pd.read_csv(OUT / "rule_counts.csv")

    def table(df, nd=4):
        cols = list(df.columns)
        lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
        for r in df.itertuples(index=False):
            lines.append("| " + " | ".join(("" if pd.isna(v) else f"{v:.{nd}f}") if isinstance(v, float) else str(v)
                                           for v in r) + " |")
        return "\n".join(lines)

    base = json.loads((OUT / "restart_baseline.json").read_text(encoding="utf-8"))["baseline"]
    bt = pd.DataFrame([{"restart type": k, "dev restarts": v["n_dev"], "baseline P(scores)": v["p_scores"],
                        "baseline P(concedes)": v["p_concedes"]} for k, v in base.items() if "|" not in k])
    start = "<!-- pv-v1.1 -->"
    old = CARD.read_text(encoding="utf-8")
    old = old.split(start)[0].rstrip() + "\n"
    s = [start, "", "---", "", "# pv-v1.1: xG shots, restart baseline", "",
         f"- **Model version:** {VERSION}; the pv-v1 classifiers and predictions are reused unchanged (no retraining). "
         "pv-v1's outputs above are unchanged.",
         "- **Code:** src/pv_v11.py (`values`, `boot`, `tables`, `freeze`); outputs in data/model/pv_v1_1/.",
         "- **Two kinds of columns.** `match_*` = pv-v1's outcome-based values (for describing games). `rating_*` = values for "
         "player ratings: shots valued by xG, restarts against a dead-ball baseline, own goals removed (own_goal_value).", "",
         "## Rules and how many actions each changed (all seasons; development totals of value)", "", table(rc, 2), "",
         "Restart baselines by type (development; zone baselines in restart_baseline.json):", "", table(bt, 4), "",
         "## Goalkeepers in the top 15 per season (900+ minutes, value per 90)", "", table(sc["gk_share_top15"], 2), "",
         "## Match level", "", table(sc["match_corr"], 3), "",
         "Build-up only = every action except shots and own goals. Rating values still include each shot's xG minus the "
         "starting P(scores), so they track xG difference more closely than goal difference.", "",
         "## Top 15 per season by rating value per 90 (90% intervals from 50 refits)", ""]
    for season, g in sc["top15_season"].groupby("season"):
        s += [f"### {season}{' (test season, rounds 1-10)' if season not in pm.DEV else ''}", "",
              table(g.drop(columns="season"), 3), ""]
    s += ["## Top 15 per season and position: data/model/pv_v1_1/sense_top15_position.csv", "",
          "## Limits", "",
          "- Shot ratings use xg-v1.2, which over-predicts shots rated 0.4-0.8 by about 10% (see the xG card).",
          "- The restart baseline removes the credit a restart collected for the opponent's attack ending, and also any "
          "credit for winning the restart; that credit stays in the match columns only.",
          "- Keeper restarts after a dead ball are rare: most dead balls near goal restart as goal kicks.", ""]
    CARD.write_text(old + "\n" + "\n".join(s), encoding="utf-8", newline="\n")


# ------------------------------------------------------------------------------------------------- freeze
def sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def stage_freeze():
    files = sorted(p for p in OUT.rglob("*") if p.is_file() and p.name not in ("frozen_hashes.json", "prior_file_hashes.json"))
    rec = {"version": VERSION, "frozen": time.strftime("%Y-%m-%d %H:%M:%S"),
           "files": {p.relative_to(ROOT).as_posix(): sha_file(p) for p in files}}
    rec["manifest_sha256"] = hashlib.sha256(json.dumps(rec["files"], sort_keys=True).encode()).hexdigest()
    po_json(OUT / "frozen_hashes.json", rec)
    print(f"frozen {len(files)} files; manifest sha256 {rec['manifest_sha256']}")


def check_prior() -> list:
    prior = json.loads((OUT / "prior_file_hashes.json").read_text())
    return [f for f, h in prior.items() if sha_file(ROOT / f) != h]


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    st = sys.argv[1] if len(sys.argv) > 1 else ""
    {"values": stage_values, "boot": stage_boot, "tables": stage_tables, "freeze": stage_freeze}.get(
        st, lambda: print(__doc__))()
