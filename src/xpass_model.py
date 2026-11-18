"""xPass v1: expected pass completion, WITHOUT team context (a later version adds the opponent's style).

    python src/xpass_model.py select    development seasons only: both feature sets, LR vs nested-tuned boosting
    python src/xpass_model.py final     hash the choices, refit once, score 2026-27 rounds 1-10 ONCE, bootstrap,
                                        player / keeper / team outputs, sense checks, model card

The test matches (2026-27 rounds 1-10) are scored through `score_test_once`, which writes a marker; after that
it refuses for ever (xpass-v1 can never be re-scored on those matches).
"""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parent))
import xg_model as v1  # noqa: E402
import xpass_features as xpf  # noqa: E402
from build_player_tables import data_version  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "model" / "xpass_passes.parquet"
OUT = ROOT / "data" / "model" / "xpass_v1"
CARD = ROOT / "docs" / "model_card_xpass.md"
MODEL_VERSION = "xpass-v1"
DEV, TEST = ["2024-25", "2025-26"], "2026-27"
SEED = v1.SEED
N_BOOT = 200
N_OUTCOME = 5
SMALL_SAMPLE = 300
INNER_FRAC = 0.2
GBM_GRID = [{"max_iter": it, "max_leaf_nodes": lv, "min_samples_leaf": ms, "learning_rate": 0.1}
            for it in (200, 800) for lv in (15, 63) for ms in (50, 200)]
MARKER = OUT / "test_scored.json"

START_ONLY = {"spline": ["x", "y"],
              "num": ["dir_cos", "dir_sin_abs", "poss_seconds_log", "poss_passes", "pressure_3s"],
              "bin": ["cross", "long_ball", "through_ball", "chipped", "head_pass", "lay_off", "keeper"],
              "cat": ["set_piece", "body", "start_zone", "direction", "prev_event", "won_by"]}
FULL = {"spline": START_ONLY["spline"] + ["length"], "num": START_ONLY["num"] + ["end_x", "end_y", "progression"],
        "bin": list(START_ONLY["bin"]), "cat": START_ONLY["cat"] + ["end_zone"]}
CONTEXT = {"num": ["minute", "players_for", "players_against"], "bin": ["home"], "cat": ["score_state"]}
BASE_TYPE = {"cat": ["ptype"]}                                         # baseline: pass-type completion rate
BASE_START_TYPE = {"spline": ["x", "y"], "cat": ["ptype"]}             # baseline: start location + pass type
CALIB_GROUP = {"open play": "open play", "chipped": "open play", "head pass": "open play", "lay-off": "open play",
               "cross": "cross", "long ball": "long ball", "through ball": "through ball",
               "corner": "set pieces", "free kick": "set pieces", "throw-in": "set pieces", "goal kick": "set pieces",
               "keeper pass": "keeper passes", "keeper throw": "keeper passes"}
POSITION_GROUP = {"GK": "goalkeeper", "DC": "centre-back", "DL": "full-back", "DR": "full-back", "DML": "full-back",
                  "DMR": "full-back", "DMC": "defensive midfield", "MC": "central midfield", "ML": "wide midfield",
                  "MR": "wide midfield", "AMC": "attacking midfield", "AML": "winger", "AMR": "winger", "FWL": "winger",
                  "FWR": "winger", "FW": "forward"}


def spec_features(spec) -> list:
    return [c for v in spec.values() for c in v]


def merge_specs(*specs) -> dict:
    out = {}
    for s in specs:
        for k, v in s.items():
            out[k] = out.get(k, []) + [c for c in v if c not in out.get(k, [])]
    return out


# ------------------------------------------------------------------------------------------- data, guard
def load() -> pd.DataFrame:
    df = pd.read_parquet(DATA)
    df["calib_group"] = df.ptype.map(CALIB_GROUP)
    return df


def test_match_ids() -> set:
    import xg_v12
    blocked, _ = xg_v12.blocked_test_matches()          # 2026-27 rounds 1-10 (the same round inference)
    return blocked


class RescoreGuard(RuntimeError):
    pass


def score_test_once(y, preds: dict, match_ids, settings_hash: str) -> dict:
    """Score the test matches once. Refuses if they were scored before (marker), or if any match is not a
    2026-27 round 1-10 match."""
    ids = {int(m) for m in match_ids}
    if MARKER.exists():
        raise RescoreGuard(f"{MODEL_VERSION} was already scored on 2026-27 rounds 1-10 "
                           f"({json.loads(MARKER.read_text())['scored_at']}); it can never be re-scored on them")
    if not ids <= test_match_ids():
        raise RescoreGuard("score_test_once is only for the 2026-27 rounds 1-10 test matches")
    res = {k: v1.metrics(y, p) for k, p in preds.items()}
    MARKER.parent.mkdir(parents=True, exist_ok=True)
    # the metrics are stored WITH the marker, so a later failure cannot lose a one-time result
    MARKER.write_text(json.dumps({"settings_sha256": settings_hash, "scored_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                                  "n_matches": len(ids), "n_passes": int(len(y)), "results": res}, indent=1, default=float),
                      encoding="utf-8")
    return res


def dev_frame(df):
    d = df[df.season.isin(DEV)].reset_index(drop=True)
    return d, d.match_id.map(v1.make_folds(d.match_id)).values


# --------------------------------------------------------------------------------------------- models
def inner_split(df, seed=SEED + 11) -> np.ndarray:
    m = np.array(sorted(df.match_id.unique()))
    rng = np.random.default_rng(seed)
    val = set(m[rng.permutation(len(m))[: max(1, int(round(len(m) * INNER_FRAC)))]])
    return df.match_id.isin(val).values


_TUNE: dict = {}


def tune(df, spec, grid=None, seed=SEED + 11):
    """Choose boosting settings on an inner split of `df` (training data only)."""
    grid = grid or GBM_GRID
    key = (hash(tuple(sorted(df.match_id.unique()))), json.dumps(spec, sort_keys=True), len(grid))
    if key in _TUNE:
        return _TUNE[key]
    val = inner_split(df, seed)
    rows = []
    for p in grid:
        m = v1.GBMModel([spec], **p).fit(df[~val])
        rows.append({**p, "inner_log_loss": v1.metrics(df.goal.values[val], m.predict(df[val]))["log_loss"]})
    best = min(rows, key=lambda r: (r["inner_log_loss"], r["max_iter"], r["max_leaf_nodes"]))
    _TUNE[key] = ({k: best[k] for k in grid[0]}, rows)
    return _TUNE[key]


class TunedGBM:
    def __init__(self, spec, params=None, grid=None):
        self.spec, self.params, self.grid = spec, params, grid

    def fit(self, df):
        self.seen_matches = set(df.match_id)
        self.params_used = self.params or tune(df, self.spec, self.grid)[0]
        self.m = v1.GBMModel([self.spec], **self.params_used).fit(df)
        return self

    def predict(self, df):
        return self.m.predict(df)


class Logit(v1.LogitModel):
    """v1's logistic regression (same design, splines, C) with a solver tolerance suited to 600k passes."""

    def fit(self, df):
        self.design = v1.Design(self.groups).fit(df)
        self.lr = LogisticRegression(C=self.C, max_iter=2000, tol=1e-6)
        self.lr.fit(self.design.transform(df), df.goal.values)
        return self


class FoldTuned(TunedGBM):
    """Boosting on `spec` with the settings tuned for the MAIN features inside the same training fold."""

    def __init__(self, spec, tune_spec):
        super().__init__(spec)
        self.tune_spec = tune_spec

    def fit(self, df):
        self.params = tune(df, self.tune_spec)[0]
        return super().fit(df)


def as_goal(df):
    """The xG helpers fit on column `goal`; for passes the target is `completed`."""
    return df.assign(goal=df.completed.values)


def per_type_calibration(d, p) -> pd.DataFrame:
    t = pd.DataFrame({"group": d.calib_group.values, "y": d.completed.values, "p": p})
    g = t.groupby("group").agg(passes=("y", "size"), observed=("y", "mean"), predicted=("p", "mean"))
    g["difference"] = g.predicted - g.observed
    g["ece"] = [v1.ece(t.y[t.group == k], t.p[t.group == k]) for k in g.index]
    g["flag"] = (g.passes >= 1000) & (g.difference.abs() > 0.03)
    return g.reset_index()


# -------------------------------------------------------------------------------------- stage: select
def stage_select() -> dict:
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    df = load()
    d, fold_of = dev_frame(df)
    d = as_goal(d)
    y = d.completed.values
    res = {"data_version": data_version(), "n_dev_passes": len(d), "n_dev_matches": int(d.match_id.nunique())}

    def run(name, factory):
        pf, oof, trained = v1.cross_validate(factory, d, fold_of)
        s = v1.metrics(y, oof)
        out = {"name": name, "fold": pf.sort_values("fold").to_dict("list"), "pooled": s}
        print(f"  {name}: pooled LL {s['log_loss']:.5f} ECE {s['ece']:.4f} ({time.time() - t0:.0f}s)", flush=True)
        return out, oof

    runs, oofs = {}, {}
    for fs_name, spec in (("START-ONLY", START_ONLY), ("FULL", FULL)):
        runs[f"{fs_name} LR"], oofs[f"{fs_name} LR"] = run(f"{fs_name} LR", lambda s=spec: Logit([s]))
        runs[f"{fs_name} GBM"], oofs[f"{fs_name} GBM"] = run(f"{fs_name} GBM", lambda s=spec: TunedGBM(s))
        res[f"{fs_name} fold_params"] = {f: tune(d[fold_of != f], spec)[0] for f in range(v1.N_FOLDS)}

    def choose(fs):
        a, b = runs[f"{fs} LR"], runs[f"{fs} GBM"]
        better = int((np.array(b["fold"]["log_loss"]) < np.array(a["fold"]["log_loss"])).sum())
        ok = better >= 4 and b["pooled"]["ece"] <= a["pooled"]["ece"]
        return ("GBM" if ok else "LR"), {"folds_gbm_better": better, "gbm_ece_no_worse": b["pooled"]["ece"] <= a["pooled"]["ece"],
                                         "chosen": "GBM" if ok else "LR"}
    main_model, main_rule = choose("START-ONLY")
    full_model, full_rule = choose("FULL")
    res.update({"runs": runs, "rule_start_only": main_rule, "rule_full": full_rule, "main_set": "START-ONLY",
                "main_model": main_model, "full_model": full_model})
    settings = {"model_version": MODEL_VERSION, "data_version": res["data_version"], "seed": SEED, "main_set": "START-ONLY",
                "main_features": START_ONLY, "main_model": main_model, "variant_features": FULL, "variant_model": full_model,
                "context_features": CONTEXT}
    if main_model == "GBM":
        settings["main_gbm_params"] = tune(d, START_ONLY)[0]
    if full_model == "GBM":
        settings["variant_gbm_params"] = tune(d, FULL)[0]
    # context variant (main model class + CONTEXT), out-of-fold
    ctx_spec = merge_specs(START_ONLY, CONTEXT)
    fac = (lambda: FoldTuned(ctx_spec, START_ONLY)) if main_model == "GBM" else (lambda: Logit([ctx_spec]))
    runs["context"], oofs["context"] = run("context", fac)
    for name, spec in (("baseline type", BASE_TYPE), ("baseline start+type", BASE_START_TYPE)):
        runs[name], oofs[name] = run(name, lambda s=spec: Logit([s]))
    main_key, full_key = f"START-ONLY {main_model}", f"FULL {full_model}"
    res["calibration_by_type"] = {k: per_type_calibration(d, oofs[k]).to_dict("records") for k in (main_key, full_key)}
    pd.DataFrame({"event_uid": d.event_uid, "season": d.season, "match_id": d.match_id, "fold": fold_of, "completed": y,
                  **{f"oof_{k}": v for k, v in oofs.items()}}).to_parquet(OUT / "oof_dev.parquet", index=False)
    (OUT / "settings.json").write_text(json.dumps(settings, indent=1, sort_keys=True), encoding="utf-8")
    res["seconds"] = round(time.time() - t0)
    (OUT / "dev_results.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    return res


# --------------------------------------------------------------------------------------- stage: final
def factory(settings, which="main"):
    if which == "main":
        spec, model, params = settings["main_features"], settings["main_model"], settings.get("main_gbm_params")
    elif which == "variant":
        spec, model, params = settings["variant_features"], settings["variant_model"], settings.get("variant_gbm_params")
    else:
        spec, model, params = merge_specs(settings["main_features"], CONTEXT), settings["main_model"], settings.get("main_gbm_params")
    return (lambda: TunedGBM(spec, params=params)) if model == "GBM" else (lambda: Logit([spec]))


def stage_final() -> dict:
    t0 = time.time()
    version = data_version()
    s_path = OUT / "settings.json"
    s_hash = hashlib.sha256(s_path.read_bytes()).hexdigest()
    settings = json.loads(s_path.read_text(encoding="utf-8"))
    dev = json.loads((OUT / "dev_results.json").read_text(encoding="utf-8"))
    df = load()
    d, fold_of = dev_frame(df)
    d = as_goal(d)
    tst = as_goal(df[df.match_id.isin(test_match_ids())].reset_index(drop=True))
    oof = pd.read_parquet(OUT / "oof_dev.parquet")
    assert (oof.event_uid.values == d.event_uid.values).all()
    main_key, full_key = f"START-ONLY {settings['main_model']}", f"FULL {settings['variant_model']}"

    # step 4: refit once on all development data, score the test matches once
    models = {"main": factory(settings, "main")().fit(d), "FULL variant": factory(settings, "variant")().fit(d),
              "context": factory(settings, "context")().fit(d),
              "baseline: pass-type rate": Logit([BASE_TYPE]).fit(d),
              "baseline: start + pass type": Logit([BASE_START_TYPE]).fit(d)}
    import pickle
    (OUT / "main_model.pkl").write_bytes(pickle.dumps(models["main"]))     # for the visuals (surfaces)
    preds = {k: m.predict(tst) for k, m in models.items()}
    test_res = score_test_once(tst.completed.values, preds, tst.match_id.unique(), s_hash)
    test_cal = {k: per_type_calibration(tst, preds[k]).to_dict("records") for k in ("main", "FULL variant")}
    print(f"  test scored once ({time.time() - t0:.0f}s)", flush=True)

    # per-pass predictions: development out-of-fold, 2026-27 from the final models
    rest = df[~df.season.isin(DEV)].reset_index(drop=True)
    pred = pd.concat([
        pd.DataFrame({"event_uid": d.event_uid, "season": d.season, "xpass": oof[f"oof_{main_key}"].values,
                      "xpass_full": oof[f"oof_{full_key}"].values, "xpass_context": oof["oof_context"].values,
                      "eval_status": "out-of-fold"}),
        pd.DataFrame({"event_uid": rest.event_uid, "season": rest.season, "xpass": models["main"].predict(rest),
                      "xpass_full": models["FULL variant"].predict(rest), "xpass_context": models["context"].predict(rest),
                      "eval_status": np.where(rest.match_id.isin(test_match_ids()), "test (scored once)", "not evaluated")})],
        ignore_index=True)
    pred["model_version"], pred["data_version"] = MODEL_VERSION, version
    pred.to_parquet(OUT / "xpass_predictions.parquet", index=False)

    # step 5: bootstrap (200 refits by match, as match-count weights) + outcome randomness, development only
    boot = bootstrap_groups(d, oof[f"oof_{main_key}"].values, settings)
    print(f"  bootstrap done ({time.time() - t0:.0f}s)", flush=True)
    players, keepers, team_match, team_season = tables(d, oof[f"oof_{main_key}"].values, boot, version)
    players.to_parquet(OUT / "player_season_xpass.parquet", index=False)
    keepers.to_parquet(OUT / "keeper_distribution_xpass.parquet", index=False)
    team_match.to_parquet(OUT / "team_match_xpass.parquet", index=False)
    team_season.to_parquet(OUT / "team_season_xpass.parquet", index=False)
    sense = sense_checks(d, oof[f"oof_{main_key}"].values, players, team_season)
    (OUT / "sense_checks.md").write_text(sense, encoding="utf-8")
    final = {"test": test_res, "test_calibration_by_type": test_cal, "n_test_passes": len(tst),
             "n_test_matches": int(tst.match_id.nunique()), "settings_sha256": s_hash, "seconds": round(time.time() - t0)}
    (OUT / "final_results.json").write_text(json.dumps(final, indent=1, default=float), encoding="utf-8")
    write_card(dev, final, settings, players, version)
    return final


def stage_outputs() -> dict:
    """Finish the outputs from saved files after the one-time test scoring (sense checks, results, card).
    Never touches the test matches: test metrics come only from the guard marker, if it stored them."""
    version = data_version()
    settings = json.loads((OUT / "settings.json").read_text(encoding="utf-8"))
    dev = json.loads((OUT / "dev_results.json").read_text(encoding="utf-8"))
    marker = json.loads(MARKER.read_text(encoding="utf-8"))
    d, _ = dev_frame(load())
    oof = pd.read_parquet(OUT / "oof_dev.parquet")
    assert (oof.event_uid.values == d.event_uid.values).all()
    main_key = f"START-ONLY {settings['main_model']}"
    players = pd.read_parquet(OUT / "player_season_xpass.parquet")
    team_season = pd.read_parquet(OUT / "team_season_xpass.parquet")
    (OUT / "sense_checks.md").write_text(sense_checks(d, oof[f"oof_{main_key}"].values, players, team_season), encoding="utf-8")
    final = {"test": marker.get("results"), "test_calibration_by_type": marker.get("calibration_by_type"),
             "scored_at": marker["scored_at"], "n_test_passes": marker["n_passes"], "n_test_matches": marker["n_matches"],
             "settings_sha256": marker["settings_sha256"]}
    (OUT / "final_results.json").write_text(json.dumps(final, indent=1, default=float), encoding="utf-8")
    write_card(dev, final, settings, players, version)
    return final


# ----------------------------------------------------------------------------------- bootstrap, tables
SPLITS = {"all": lambda d: np.ones(len(d), bool), "open_play": lambda d: (d.set_piece == "none").values,
          "crosses": lambda d: d.cross.values.astype(bool), "long_balls": lambda d: d.long_ball.values.astype(bool),
          "progressive": lambda d: (d.progression >= 10).values,
          "keeper_distribution": lambda d: d.ptype.isin(["goal kick", "keeper throw", "keeper pass"]).values}


def group_codes(d):
    key = d.season + "|" + d.player_id.astype("Int64").astype(str) + "|" + d.team_id.astype(str)
    codes, uniq = pd.factorize(key)
    return codes, uniq


def bootstrap_groups(d, point, settings) -> dict:
    """Per player-season-team and split: N_BOOT x N_OUTCOME draws of simulated completions, centred on the
    out-of-fold expected total. Refits use match-count weights (a bootstrap by match without copying rows)."""
    codes, uniq = group_codes(d)
    G = len(uniq)
    masks = {k: f(d) for k, f in SPLITS.items()}
    mids = np.array(sorted(d.match_id.unique()))
    pos = d.match_id.map({m: i for i, m in enumerate(mids)}).values
    rng = np.random.default_rng(SEED + 1)
    rng_o = np.random.default_rng(SEED + 2)
    model = factory(settings, "main")().fit(d)
    sims = {k: np.zeros((N_BOOT * N_OUTCOME, G), np.float32) for k in SPLITS}
    expb = {k: np.zeros((N_BOOT, G)) for k in SPLITS}
    if settings["main_model"] == "LR":
        X = model.design.transform(d).astype(np.float64)
        lr = LogisticRegression(C=v1.LR_C, max_iter=500, tol=1e-6, warm_start=True)
        lr.coef_, lr.intercept_, lr.classes_ = model.lr.coef_.copy(), model.lr.intercept_.copy(), model.lr.classes_
    for b in range(N_BOOT):
        w = np.bincount(rng.integers(0, len(mids), len(mids)), minlength=len(mids))[pos].astype(float)
        if settings["main_model"] == "LR":
            lr.fit(X, d.completed.values, sample_weight=w)
            p = 1 / (1 + np.exp(-(X @ lr.coef_[0] + lr.intercept_[0])))
        else:
            gb = v1.GBMModel([settings["main_features"]], **settings["main_gbm_params"])
            gb.levels = {c: sorted(d[c].astype(str).unique()) for c in gb.cols.get("cat", [])}
            Xg, cat = gb._X(d)
            from sklearn.ensemble import HistGradientBoostingClassifier
            m = HistGradientBoostingClassifier(categorical_features=np.array(cat), early_stopping=False, l2_regularization=1.0,
                                               random_state=SEED, **settings["main_gbm_params"])
            m.fit(Xg, d.completed.values, sample_weight=w)
            p = m.predict_proba(Xg)[:, 1]
        for k, mk in masks.items():
            expb[k][b] = np.bincount(codes[mk], p[mk], G)
        for r in range(N_OUTCOME):
            u = rng_o.random(len(p)) < p
            for k, mk in masks.items():
                sims[k][b * N_OUTCOME + r] = np.bincount(codes[mk], u[mk], G)
        if b % 20 == 19:
            print(f"    bootstrap {b + 1}/{N_BOOT}", flush=True)
    return {"codes": codes, "uniq": uniq, "sims": sims, "expb": expb}


def position_groups(d) -> pd.Series:
    lu = pd.read_parquet(v1.CLEAN / "lineups_all.parquet", columns=["match_id", "player_id", "team_id", "position", "is_starter"])
    m = pd.read_parquet(v1.CLEAN / "matches_all.parquet", columns=["match_id", "season"])
    lu = lu.merge(m, on="match_id")
    lu["season"] = lu.season.str.replace("/20", "-", regex=False)
    st = lu[lu.is_starter & (lu.position != "Sub")]
    top = st.groupby(["season", "player_id"]).position.agg(lambda s: s.value_counts().index[0])
    return top.map(POSITION_GROUP)


def tables(d, point, boot, version):
    codes, uniq = boot["codes"], boot["uniq"]
    G = len(uniq)
    keys = pd.Series(uniq).str.split("|", expand=True)
    base = pd.DataFrame({"season": keys[0], "player_id": keys[1].astype(int), "team_id": keys[2].astype(int)})
    first = pd.DataFrame({"code": codes, "player_name": d.player_name.values, "team": d.team.values}).drop_duplicates("code")
    base["player_name"] = first.set_index("code").player_name.reindex(range(G)).values
    base["team"] = first.set_index("code").team.reindex(range(G)).values
    pg = position_groups(d)
    base["position_group"] = [pg.get((s, p), "unknown") for s, p in zip(base.season, base.player_id)]
    y = d.completed.values
    for k, f in SPLITS.items():
        mk = f(d)
        n = np.bincount(codes[mk], minlength=G)
        c = np.bincount(codes[mk], y[mk], G)
        e = np.bincount(codes[mk], point[mk], G)
        dif = np.bincount(codes[mk], 1 - point[mk], G)
        shift = e - boot["expb"][k].mean(0)
        sim = boot["sims"][k] + shift
        lo, hi = np.percentile(sim, [5, 95], axis=0)
        sfx = "" if k == "all" else f"_{k}"
        base[f"passes{sfx}"] = n
        base[f"completed{sfx}"] = c
        base[f"expected{sfx}"] = e
        base[f"pcoe{sfx}"] = c - e
        base[f"pcoe_per100{sfx}"] = np.where(n > 0, (c - e) / np.maximum(n, 1) * 100, np.nan)
        base[f"pcoe_lo{sfx}"] = c - hi
        base[f"pcoe_hi{sfx}"] = c - lo
        base[f"difficulty{sfx}"] = np.where(n > 0, dif / np.maximum(n, 1), np.nan)
    base["small_sample"] = base.passes < SMALL_SAMPLE
    base["model_version"], base["data_version"] = MODEL_VERSION, version
    players = base.drop(columns=[c for c in base.columns if c.endswith("_keeper_distribution")])
    kcols = ["season", "player_id", "team_id", "player_name", "team", "position_group"] + \
        [c for c in base.columns if c.endswith("_keeper_distribution")]
    keepers = base[kcols][base.passes_keeper_distribution > 0].copy()
    keepers.columns = [c.replace("_keeper_distribution", "") for c in keepers.columns]
    keepers["small_sample"] = keepers.passes < SMALL_SAMPLE
    keepers["model_version"], keepers["data_version"] = MODEL_VERSION, version
    t = pd.DataFrame({"season": d.season, "match_id": d.match_id, "team_id": d.team_id, "team": d.team, "y": y, "p": point})
    tm = t.groupby(["season", "match_id", "team_id", "team"]).agg(passes=("y", "size"), completed=("y", "sum"),
                                                                  expected=("p", "sum"), mean_xpass=("p", "mean")).reset_index()
    tm["pcoe"] = tm.completed - tm.expected
    tm["pcoe_per100"] = tm.pcoe / tm.passes * 100
    tm["difficulty"] = 1 - tm.mean_xpass
    ts = tm.groupby(["season", "team_id", "team"]).agg(matches=("match_id", "nunique"), passes=("passes", "sum"),
                                                       completed=("completed", "sum"), expected=("expected", "sum")).reset_index()
    ts["pcoe"] = ts.completed - ts.expected
    ts["pcoe_per100"] = ts.pcoe / ts.passes * 100
    ts["difficulty"] = 1 - ts.expected / ts.passes
    for x in (tm, ts):
        x["model_version"], x["data_version"] = MODEL_VERSION, version
    return players.sort_values(["season", "team", "player_name"]), keepers, tm.drop(columns="mean_xpass"), ts


# ----------------------------------------------------------------------------------------- sense, card
def sense_checks(d, point, players, team_season) -> str:
    md = v1._md
    m = pd.read_parquet(v1.CLEAN / "matches_all.parquet", columns=["match_id", "home_team", "away_team"])
    lab = dict(zip(m.match_id, m.home_team + " v " + m.away_team))
    t = d.assign(xpass=point)
    out = ["# xPass v1 sense checks (development seasons, out-of-fold; reported, not tuned on)", ""]
    a = t.groupby(["season", "calib_group"]).agg(passes=("completed", "size"), completed=("completed", "sum"),
                                                 expected=("xpass", "sum")).reset_index()
    tot = t.groupby("season").agg(passes=("completed", "size"), completed=("completed", "sum"), expected=("xpass", "sum")).reset_index()
    tot["calib_group"] = "ALL"
    a = pd.concat([tot, a])
    a["difference"] = a.completed - a.expected
    out += ["## Expected vs actual completed passes, by season and type", "", md(a, 1), ""]
    elig = players[players.passes_open_play >= 1000]
    for s in DEV:
        e = elig[elig.season == s].sort_values("pcoe_per100_open_play", ascending=False)
        cols = ["player_name", "team", "position_group", "passes_open_play", "pcoe_per100_open_play", "pcoe_open_play",
                "pcoe_lo_open_play", "pcoe_hi_open_play", "difficulty_open_play"]
        out += [f"## {s}: top 15 by open-play PCOE per 100 passes (min. 1,000 open-play passes; {len(e)} players)", "",
                md(e.head(15)[cols], 2), "", f"## {s}: bottom 15", "", md(e.tail(15)[cols].iloc[::-1], 2), ""]
    pg = elig.groupby("position_group").agg(players=("player_id", "size"), pcoe_per100=("pcoe_per100_open_play", "mean"),
                                            median=("pcoe_per100_open_play", "median"),
                                            difficulty=("difficulty_open_play", "mean")).reset_index().sort_values("pcoe_per100")
    out += ["## Open-play PCOE per 100 by position group (min. 1,000 open-play passes, both seasons)", "", md(pg, 2), ""]
    cols = ["season", "match", "minute", "player_name", "team", "ptype", "x", "y", "end_x", "end_y", "xpass"]
    t["match"] = t.match_id.map(lab)
    out += ["## 10 most difficult completed passes", "", md(t[t.completed == 1].nsmallest(10, "xpass")[cols], 2), "",
            "## 10 easiest failed passes", "", md(t[t.completed == 0].nlargest(10, "xpass")[cols], 3), ""]
    z = t.groupby("start_zone").agg(passes=("completed", "size"), completion=("completed", "mean"), xpass=("xpass", "mean")).reset_index()
    z["difference"] = z.completion - z.xpass
    out += ["## Completion vs xPass by start zone", "", md(z, 3), ""]
    # possession-heavy vs direct teams: passes per possession and long-ball share, by team-season
    poss = t.groupby(["season", "team"]).agg(passes=("completed", "size"), long_share=("long_ball", "mean")).reset_index()
    pp = t[t.set_piece == "none"].groupby(["season", "team", "match_id"]).poss_passes.max()
    poss = poss.merge(t.groupby(["season", "team"]).poss_passes.mean().rename("mean_poss_passes").reset_index(), on=["season", "team"])
    poss["style"] = poss.groupby("season").mean_poss_passes.transform(
        lambda s: pd.qcut(s.rank(method="first"), 3, labels=["direct", "middle", "possession"]))
    team_style = poss.set_index(["season", "team"])["style"]      # (not .style: that is pandas' Styler)
    e2 = elig.assign(style=[team_style.get((s, tm_), "?") for s, tm_ in zip(elig.season, elig.team)])
    cmp_ = e2.groupby("style").agg(players=("player_id", "size"), pcoe_per100=("pcoe_per100_open_play", "mean"),
                                   difficulty=("difficulty_open_play", "mean")).reset_index()
    ts = team_season.merge(poss[["season", "team", "style", "mean_poss_passes", "long_share"]], on=["season", "team"])
    tcmp = ts.groupby("style").agg(teams=("team", "size"), pcoe_per100=("pcoe_per100", "mean"), difficulty=("difficulty", "mean"),
                                   long_share=("long_share", "mean")).reset_index()
    out += ["## Possession-heavy vs direct teams (a first look at team context; no adjustment)", "",
            "Team style per season = tertile of mean passes-so-far in the possession at each pass (possession = top third).", "",
            "Players (min. 1,000 open-play passes):", "", md(cmp_, 2), "", "Teams:", "", md(tcmp, 3), ""]
    return "\n".join(out)


def write_card(dev, final, settings, players, version):
    md = v1._md
    r = dev["runs"]

    def row(name):
        x = r[name]
        return {"model": name, **{f"fold {i + 1} LL": x["fold"]["log_loss"][i] for i in range(5)},
                "pooled LL": x["pooled"]["log_loss"], "Brier": x["pooled"]["brier"], "AUC": x["pooled"]["auc"],
                "pooled ECE": x["pooled"]["ece"]}
    cand = pd.DataFrame([row(k) for k in ("START-ONLY LR", "START-ONLY GBM", "FULL LR", "FULL GBM", "context",
                                          "baseline type", "baseline start+type")])
    main_key = f"START-ONLY {settings['main_model']}"
    cal = pd.DataFrame(dev["calibration_by_type"][main_key])
    calf = pd.DataFrame(dev["calibration_by_type"][f"FULL {settings['variant_model']}"])
    if final.get("test"):
        test_block = [md(pd.DataFrame([{"model": k, **v} for k, v in final["test"].items()]), 5), "", "Main model by type:", "",
                      md(pd.DataFrame(final["test_calibration_by_type"]["main"]), 3)]
        if final.get("recomputed"):
            rc = final["recomputed"]
            test_block = [f"**Note:** scored once on {final['scored_at']}; the final stage then crashed (in the sense checks)",
                          "before saving the metrics. With the user's explicit one-off approval they were **recomputed on",
                          f"{rc['date']} from the unchanged frozen models** (settings hash {final['settings_sha256'][:8]}... verified;",
                          "main, FULL and context predictions are the per-pass outputs saved by the original run; the two",
                          "baselines are deterministic refits on the development data). Nothing was re-tuned or refitted",
                          "for xPass.", "", *test_block]
    else:
        test_block = [f"**Scored once on {final['scored_at']}; the metrics were not saved.** The final stage computed them",
                      "and wrote the guard marker, then failed later (in the sense checks) before writing its results. The",
                      "guard now refuses to score these matches again, as required. Recovering the numbers (recomputing them",
                      "from the frozen, hashed models) needs an explicit decision; until then the test result is unavailable.",
                      "The guard now stores the metrics together with its marker, so this cannot happen again."]
    rule = dev["rule_start_only"]
    leak = json.loads((OUT / "leakage.json").read_text(encoding="utf-8"))
    fp = pd.DataFrame([{"fold": int(k) + 1, **v} for k, v in dev["START-ONLY fold_params"].items()])
    lines = [
        "# Model card: xPass v1 (expected pass completion, no team context)", "",
        f"- **Model version:** {MODEL_VERSION}", f"- **Data version:** {version}",
        f"- **Development:** {' and '.join(DEV)}, {dev['n_dev_passes']:,} passes in {dev['n_dev_matches']} matches, 5 folds"
        f" grouped by match (seed {SEED})",
        f"- **Test:** 2026-27 rounds 1-10 ({final['n_test_matches']} matches, {final['n_test_passes']:,} passes), never used by"
        " xPass before, scored once; a marker (data/model/xpass_v1/test_scored.json) makes any re-scoring raise.",
        "- **Code:** src/xpass_features.py (dataset), src/xpass_model.py (`select`, then `final`)", "",
        "## What it predicts", "",
        "The probability that a pass is completed, from what is known when the ball is played. Every pass is in the",
        "dataset (open play, set pieces, keeper distribution); an offside pass counts as not completed. **No team",
        "context yet**: the opponent's style and pressing are not features; a later version adds them and is compared",
        "against this one.", "",
        "## The end-point leakage test, and why START-ONLY is the main model", "",
        f"For failed passes followed by an opponent event, the pass end point lies **exactly** on the opponent's",
        f"stopping event in most cases: {leak['by_type']}. Over interceptions, blocked passes, ball recoveries and",
        f"clearances, {leak['within2_stop']:.0%} of failed passes end within 2 m of that event; the opponent event sits at",
        f"the recorded end point (median distance ratio {leak['ratio_median']:.2f}). Failed passes are shorter than",
        f"completed ones of the same type ({leak['lengths']}). So for a failed pass the end point is mostly where the",
        "ball was stopped, not where it was aimed: end point, length, end zone and progression partly encode the",
        "outcome. **START-ONLY is the main model; FULL is a variant** (its scores are optimistic for that reason).", "",
        f"The Angle qualifier equals the start-to-end direction (median difference {leak['angle_diff']:.3f} rad). A ball",
        "stopped on its path keeps its direction, so the direction is known when the ball is played; START-ONLY keeps",
        "it (cosine, |sine| and forward / sideways / backward), and nothing that depends on how far the ball went.", "",
        "## Features", "",
        f"- START-ONLY (main): {', '.join(spec_features(START_ONLY))}",
        f"- FULL (variant): START-ONLY + length, end x/y, progression, end zone",
        f"- CONTEXT (separate variant): {', '.join(spec_features(CONTEXT))}",
        "- Never features: player, team or opponent identity; outcome; KeyPass, ShotAssist, IntentionalAssist,",
        "  BigChanceCreated, OppositeRelatedEvent and anything else that exists because of what happened after.",
        "- Possession, previous event and pressure use the xG model's code and definitions.", "",
        "## Candidates and choice (development, out-of-fold)", "",
        "(a) logistic regression with natural splines (start x/y; and length in FULL); (b) HistGradientBoosting tuned",
        "inside each training fold on an inner split (20% of the training matches), grid 200/800 trees, 15/63 leaves,",
        "minimum leaf 50/200, learning rate 0.1. Rule: (b) only if better than (a) in at least 4 of 5 folds AND its pooled",
        "ECE is no worse.", "", md(cand, 5), "",
        f"START-ONLY: boosting better in {rule['folds_gbm_better']}/5 folds, pooled ECE no worse: "
        f"{'yes' if rule['gbm_ece_no_worse'] else 'no'} -> **{settings['main_model']}** is the main model.", "",
        "Boosting settings chosen inside each fold (START-ONLY):", "", md(fp, 4), "",
        "## Calibration by pass type (development, out-of-fold)", "", "Main model:", "", md(cal, 3), "",
        "FULL variant:", "", md(calf, 3), "",
        "Types with 1,000+ passes off by more than 0.03: " +
        (", ".join(cal[cal.flag].group) if cal.flag.any() else "none") + ".", "",
        "## Test: 2026-27 rounds 1-10 (scored once)", "", *test_block, "",
        "## Player outputs", "",
        "- PCOE = completed minus expected completed passes; per 100 passes; difficulty = mean (1 - xPass). Split by open",
        "  play, crosses, long balls, progressive passes (>= 10 m closer to goal). Keeper distribution (goal kicks, keeper",
        "  throws, keeper passes) has its own table.",
        f"- 90% interval: {N_BOOT} bootstrap refits by match (match-count weights) x {N_OUTCOME} outcome draws, centred on the",
        "  out-of-fold expected total. small_sample: fewer than 300 passes.",
        "- PCOE is for development seasons only (out-of-fold). 2026-27 passes have predictions but no PCOE.", "",
        "## Known limits", "",
        "- **No team context yet**: opponent style, pressing intensity and block height are missing; players on",
        "  possession-heavy teams face different passes (see sense checks). A later version adds this.",
        "- No receiver or defender positions (no tracking data); pressure is a proxy.",
        "- The end point is unusable for failed passes (see above), so START-ONLY knows the direction but not the",
        "  intended distance; long and short passes in the same direction are separated only through the pass-type",
        "  qualifiers.",
        "- Pass-type qualifiers (cross, long ball, through ball) are the provider's labels, partly judged after the pass.", ""]
    CARD.parent.mkdir(parents=True, exist_ok=True)
    CARD.write_text("\n".join(lines), encoding="utf-8", newline="\n")


def main() -> int:
    stage = sys.argv[1] if len(sys.argv) > 1 else ""
    if stage == "select":
        r = stage_select()
        print(json.dumps({"start_only": r["rule_start_only"], "full": r["rule_full"]}, indent=1))
    elif stage == "outputs":
        stage_outputs()
    elif stage == "final":
        f = stage_final()
        print(json.dumps(f["test"], indent=1, default=float))
    else:
        print(__doc__)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
