"""xPass v2: xPass v1 (START-ONLY, boosting) plus pre-match team context. xpass-v1 is never modified.

    python src/xpass_v2_model.py select    forward selection of START / OPP / OWN on development data (nested-tuned
                                           boosting, the same 5 match-grouped folds and seeds as v1), comparison
                                           with v1's recorded out-of-fold predictions, decision, frozen settings
    python src/xpass_v2_model.py final     score 2026-27 rounds 1-10 ONCE (guarded, metrics stored with the marker),
                                           then outputs (per-pass predictions, PCOE tables, analyses, model card)

RULES (fixed before any v2 result was seen):
  Selection: groups added one at a time in the order START, OPP, OWN; a group is kept only if out-of-fold log loss
  improves in all 5 folds AND pooled ECE is no worse than the current set's.
  Tuning (nested, inside each training fold on v1's inner 20% match split): HistGradientBoosting, learning rate
  0.1, leaves {31, 63, 127} x minimum leaf {50, 200, 400}, trees 200-1,000 in steps of 100 (one 1,000-tree fit per
  pair, scored at every 100 trees).
  Replacing v1: v2 becomes current only if its log loss beats v1's in >= 4 of 5 folds, its pooled ECE is no worse
  than v1's, and by pass type (groups with >= 1,000 passes) its ECE is no more than 0.002 above v1's and no group
  is off by more than 0.03.

CLARIFICATION (made by the project owner AFTER seeing that +START improved log loss in all 5 folds but its pooled ECE
  tied the base at 0.0010 to four decimals and was rejected by the strict rule): "no worse" pooled ECE means "may rise
  by at most 0.002" (ECE_TOL, the tolerance of xG v1.1 and of the by-type check). Both paths are run and reported:
    (a) strict      `select`     as first run (pooled ECE may not rise at all)
    (b) clarified   `clarified`  START kept; OPP then OWN re-tested on top of base+START with the same all-folds rule
                                 and the 0.002 ECE tolerance; the base and +START runs are reused from (a)
  `decide` picks path (b) only if it also beats v1 by the replacement rule (overall ECE with the same 0.002
  tolerance; whether it would also pass with no tolerance is recorded); otherwise path (a). Then settings are frozen.

    python src/xpass_v2_model.py clarified    path (b), after `select` and `archive`
    python src/xpass_v2_model.py archive      copy path (a)'s files to *_strict (originals kept until `decide`)
    python src/xpass_v2_model.py decide       choose the path, freeze settings.json + settings.sha256
"""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import xg_model as v1  # noqa: E402
import xpass_features as xpf  # noqa: E402
import xpass_model as xm  # noqa: E402
import xpass_v2_features as f2  # noqa: E402
from build_player_tables import data_version  # noqa: E402

OUT = xm.ROOT / "data" / "model" / "xpass_v2"
MARKER = OUT / "test_scored.json"
MODEL_VERSION = "xpass-v2"
STYLE_VERSION = "style-ratings-v1"
STYLE_SETTINGS = "760f30fcbf55cc70764e078480544390741e222dc81855367b3a3b0b4e26fe31"
LEAVES, MIN_LEAF = (31, 63, 127), (50, 200, 400)
TREES = list(range(200, 1001, 100))
ORDER = ["START", "OPP", "OWN"]
TYPE_TOL = 0.002
ECE_TOL = 0.002          # the clarification (path b); path (a) used 0
PHASE_LABELS = {"phase", "phase_v1_1", "phase_v1_2", "phase_v1_3", "phase_v1_4", "phase_v1_5", "phase_v1_4_rule2",
                "phase_v1_5_base", "advance_10s_m", "kept_advance_10s_m", "progress_10s_m", "recovered_after_brief_loss",
                "continues_poss_seq", "high_turnover", "counterpress_regain", "lost_open_play", "turnover_event", "began_how",
                "began_events", "kept_stop", "goals", "shots", "xg", "duration_s", "n_passes", "n_events"}


SLIM = ["event_uid", "season", "match_id", "completed", "ptype"]


def load(slim: bool = False) -> pd.DataFrame:
    """slim=True (selection only): just the columns the features, folds and calibration need, to save memory."""
    if slim:
        cols = SLIM + [c for c in xm.spec_features(xm.START_ONLY) if c not in SLIM]
        df = pd.read_parquet(xm.DATA, columns=cols)
        df["calib_group"] = df.ptype.map(xm.CALIB_GROUP)
    else:
        df = xm.load()
    c = pd.read_parquet(OUT / "context_features.parquet")
    df = df.merge(c, on="event_uid", how="left", validate="one_to_one")
    return df


def check_style_settings() -> None:
    import style_ratings as sr
    _, h = sr.settings_and_hash()
    if h != STYLE_SETTINGS:
        raise RuntimeError(f"style-ratings settings hash {h} is not the frozen {STYLE_SETTINGS}")


# ----------------------------------------------------------------------------------------------- tuning
_TUNE: dict = {}


def tune(df: pd.DataFrame, spec: dict, seed: int = xm.SEED + 11) -> tuple[dict, list]:
    key = (hash(tuple(sorted(df.match_id.unique()))), json.dumps(spec, sort_keys=True))
    if key in _TUNE:
        return _TUNE[key]
    val = xm.inner_split(df, seed)
    yv = df.goal.values[val]
    rows = []
    for lv in LEAVES:
        for ms in MIN_LEAF:
            m = v1.GBMModel([spec], max_iter=max(TREES), max_leaf_nodes=lv, min_samples_leaf=ms, learning_rate=0.1)
            m.fit(df[~val])
            X = m._X(df[val])[0]
            for k, pr in enumerate(m.gb.staged_predict_proba(X), 1):
                if k in TREES:
                    rows.append({"max_iter": k, "max_leaf_nodes": lv, "min_samples_leaf": ms, "learning_rate": 0.1,
                                 "inner_log_loss": v1.metrics(yv, pr[:, 1])["log_loss"]})
    best = min(rows, key=lambda r: (r["inner_log_loss"], r["max_iter"], r["max_leaf_nodes"]))
    _TUNE[key] = ({k: best[k] for k in ("max_iter", "max_leaf_nodes", "min_samples_leaf", "learning_rate")}, rows)
    return _TUNE[key]


class TunedGBM2(xm.TunedGBM):
    def fit(self, df):
        self.seen_matches = set(df.match_id)
        self.params_used = self.params or tune(df, self.spec)[0]
        self.m = v1.GBMModel([self.spec], **self.params_used).fit(df)
        return self


CV_CACHE = OUT / "cv_cache"


def _fold_cache(spec: dict, d: pd.DataFrame, te: np.ndarray) -> Path:
    """One file per (feature spec, grid, test-fold matches): finished folds survive a crash; fits are deterministic."""
    key = json.dumps({"spec": spec, "leaves": list(LEAVES), "min_leaf": list(MIN_LEAF), "trees": TREES,
                      "test_matches": sorted(int(m) for m in set(d.match_id[te])), "n_train": int((~te).sum())}, sort_keys=True)
    return CV_CACHE / f"{hashlib.sha256(key.encode()).hexdigest()[:20]}.json"


def cross_validate(spec: dict, d: pd.DataFrame, fold_of: np.ndarray, cache: bool = True) -> dict:
    oof = np.zeros(len(d))
    folds, params = [], {}
    for f in range(v1.N_FOLDS):
        tr, te = fold_of != f, fold_of == f
        assert not set(d.match_id[tr]) & set(d.match_id[te])
        cp = _fold_cache(spec, d, te) if cache else None
        if cp is not None and cp.exists():
            c = json.loads(cp.read_text(encoding="utf-8"))
            assert c["event_uid"] == d.event_uid.values[te].tolist()
            oof[te], params[f] = np.array(c["oof"]), c["params"]
        else:
            m = TunedGBM2(spec).fit(d[tr])
            oof[te] = m.predict(d[te])
            params[f] = m.params_used
            if cp is not None:
                CV_CACHE.mkdir(parents=True, exist_ok=True)
                cp.write_text(json.dumps({"spec": spec, "fold": f + 1, "params": params[f], "event_uid": d.event_uid.values[te].tolist(),
                                          "oof": oof[te].tolist()}), encoding="utf-8")
        folds.append({"fold": f + 1, **v1.metrics(d.goal.values[te], oof[te])})
        print(f"    fold {f + 1}: LL {folds[-1]['log_loss']:.5f} params {params[f]} ({time.strftime('%H:%M:%S')})",
              flush=True)
    return {"oof": oof, "folds": pd.DataFrame(folds), "params": params, "pooled": v1.metrics(d.goal.values, oof)}


def feature_lists(groups: list) -> dict:
    return xm.merge_specs(xm.START_ONLY, *[f2.GROUPS[g] for g in groups])


# ------------------------------------------------------------------------------------------- selection
def type_rule(d, p_new, p_old) -> tuple[bool, pd.DataFrame]:
    a = xm.per_type_calibration(d, p_new).set_index("group")
    b = xm.per_type_calibration(d, p_old).set_index("group")
    t = pd.DataFrame({"passes": a.passes, "ece_v1": b.ece, "ece_v2": a.ece, "diff_v1": b.difference, "diff_v2": a.difference})
    big = t.passes >= 1000
    ok = bool(((t.ece_v2 <= t.ece_v1 + TYPE_TOL) | ~big).all() and not (big & (t.diff_v2.abs() > 0.03)).any())
    t["ok"] = (t.ece_v2 <= t.ece_v1 + TYPE_TOL) | ~big
    return ok, t.reset_index()


def stage_select() -> dict:
    t0 = time.time()
    check_style_settings()
    df = load(slim=True)
    d, fold_of = xm.dev_frame(df)
    d = xm.as_goal(d)
    v1oof = pd.read_parquet(xm.OUT / "oof_dev.parquet", columns=["event_uid", "fold", "oof_START-ONLY GBM"])
    assert (v1oof.event_uid.values == d.event_uid.values).all() and (v1oof.fold.values == fold_of).all()
    p_v1 = v1oof["oof_START-ONLY GBM"].values
    runs, rows = {}, []
    kept: list = []
    cur = cross_validate(feature_lists([]), d, fold_of)
    runs["START-ONLY (v2 grid)"] = cur
    print(f"  base: LL {cur['pooled']['log_loss']:.5f} ECE {cur['pooled']['ece']:.4f} ({time.time() - t0:.0f}s)", flush=True)
    for g in ORDER:
        cand = cross_validate(feature_lists(kept + [g]), d, fold_of)
        name = "+".join(["START-ONLY"] + kept + [g])
        runs[name] = cand
        dl = cand["folds"].log_loss.values - cur["folds"].log_loss.values
        keep = bool((dl < 0).all() and cand["pooled"]["ece"] <= cur["pooled"]["ece"])
        rows.append({"candidate": name, "group": g, **{f"fold{f + 1}_delta_ll": dl[f] for f in range(5)},
                     "folds_better": int((dl < 0).sum()), "pooled_ll": cand["pooled"]["log_loss"],
                     "pooled_ll_current": cur["pooled"]["log_loss"], "pooled_ece": cand["pooled"]["ece"],
                     "pooled_ece_current": cur["pooled"]["ece"], "kept": keep})
        print(f"  {name}: deltas {np.round(dl, 5)} ECE {cand['pooled']['ece']:.4f} kept={keep} ({time.time() - t0:.0f}s)", flush=True)
        if keep:
            kept.append(g)
            cur = cand
    sel = pd.DataFrame(rows)
    spec = feature_lists(kept)
    # v2 vs v1 (v1's recorded out-of-fold predictions, same folds)
    p_v2 = cur["oof"]
    f_v1 = pd.DataFrame([{"fold": f + 1, **v1.metrics(d.goal.values[fold_of == f], p_v1[fold_of == f])} for f in range(5)])
    better = int((cur["folds"].log_loss.values < f_v1.log_loss.values).sum())
    pooled_v1, pooled_v2 = v1.metrics(d.goal.values, p_v1), cur["pooled"]
    tok, tcal = type_rule(d, p_v2, p_v1)
    replace = bool(better >= 4 and pooled_v2["ece"] <= pooled_v1["ece"] and tok)
    final_params, final_rows = tune(d, spec)
    settings = {"model_version": MODEL_VERSION, "data_version": data_version(), "style_ratings": STYLE_VERSION,
                "style_ratings_settings_sha256": STYLE_SETTINGS, "seed": xm.SEED, "groups_kept": kept, "features": spec,
                "gbm_params": final_params, "fold_params": {str(k): v for k, v in cur["params"].items()},
                "grid": {"trees": TREES, "leaves": list(LEAVES), "min_leaf": list(MIN_LEAF), "learning_rate": 0.1},
                "replaces_v1": replace}
    OUT.mkdir(parents=True, exist_ok=True)
    s_path = OUT / "settings.json"
    s_path.write_text(json.dumps(settings, indent=1, sort_keys=True), encoding="utf-8")
    h = hashlib.sha256(s_path.read_bytes()).hexdigest()
    (OUT / "settings.sha256").write_text(h, encoding="utf-8")
    pd.DataFrame({"event_uid": d.event_uid, "season": d.season, "match_id": d.match_id, "fold": fold_of,
                  "completed": d.completed.values, "xpass_v1": p_v1,
                  **{f"oof_{k}": v["oof"] for k, v in runs.items()}}).to_parquet(OUT / "oof_dev.parquet", index=False)
    dev = {"selection": sel.to_dict("records"), "runs": {k: {"folds": v["folds"].to_dict("list"), "pooled": v["pooled"],
                                                              "params": {str(a): b for a, b in v["params"].items()}}
                                                          for k, v in runs.items()},
           "v1_folds": f_v1.to_dict("list"), "v1_pooled": pooled_v1, "v2_pooled": pooled_v2, "folds_v2_better": better,
           "type_calibration": tcal.to_dict("records"), "type_rule_ok": tok, "replaces_v1": replace,
           "final_tuning": final_rows, "settings_sha256": h, "seconds": round(time.time() - t0)}
    (OUT / "dev_results.json").write_text(json.dumps(dev, indent=1, default=float), encoding="utf-8")
    return dev


# ------------------------------------------------------------------- clarified path (b) and the decision
STRICT = {"dev": "dev_results_strict.json", "oof": "oof_dev_strict.parquet", "settings": "settings_strict.json"}


def stage_archive() -> None:
    """Copy path (a)'s results to *_strict files (copies; nothing is removed)."""
    import shutil
    for src, dst in (("dev_results.json", STRICT["dev"]), ("oof_dev.parquet", STRICT["oof"]), ("settings.json", STRICT["settings"])):
        if (OUT / dst).exists():
            raise RuntimeError(f"{dst} already exists; path (a) was archived before")
        shutil.copy2(OUT / src, OUT / dst)


def _run_from_strict(dev_a: dict, oof_a: pd.DataFrame, key: str) -> dict:
    r = dev_a["runs"][key]
    return {"oof": oof_a[f"oof_{key}"].values, "folds": pd.DataFrame(r["folds"]), "pooled": r["pooled"],
            "params": {int(k): v for k, v in r["params"].items()}}


def compare_with_v1(d, fold_of, p_v1, cur, ece_tol: float) -> dict:
    f_v1 = pd.DataFrame([{"fold": f + 1, **v1.metrics(d.goal.values[fold_of == f], p_v1[fold_of == f])} for f in range(5)])
    better = int((cur["folds"].log_loss.values < f_v1.log_loss.values).sum())
    pooled_v1, pooled_v2 = v1.metrics(d.goal.values, p_v1), cur["pooled"]
    tok, tcal = type_rule(d, cur["oof"], p_v1)
    overall = pooled_v2["ece"] <= pooled_v1["ece"] + ece_tol
    overall_strict = pooled_v2["ece"] <= pooled_v1["ece"]
    return {"v1_folds": f_v1.to_dict("list"), "v1_pooled": pooled_v1, "v2_pooled": pooled_v2, "folds_v2_better": better,
            "type_calibration": tcal.to_dict("records"), "type_rule_ok": tok, "overall_ece_ok": bool(overall),
            "overall_ece_ok_without_tolerance": bool(overall_strict), "ece_tolerance": ece_tol,
            "replaces_v1": bool(better >= 4 and overall and tok),
            "replaces_v1_without_tolerance": bool(better >= 4 and overall_strict and tok)}


def stage_clarified() -> dict:
    t0 = time.time()
    check_style_settings()
    dev_a = json.loads((OUT / STRICT["dev"]).read_text(encoding="utf-8"))
    oof_a = pd.read_parquet(OUT / STRICT["oof"])
    df = load(slim=True)
    d, fold_of = xm.dev_frame(df)
    d = xm.as_goal(d)
    assert (oof_a.event_uid.values == d.event_uid.values).all() and (oof_a.fold.values == fold_of).all()
    p_v1 = oof_a.xpass_v1.values
    base = _run_from_strict(dev_a, oof_a, "START-ONLY (v2 grid)")
    start = _run_from_strict(dev_a, oof_a, "START-ONLY+START")
    dl = start["folds"].log_loss.values - base["folds"].log_loss.values
    rows = [{"candidate": "START-ONLY+START", "group": "START", **{f"fold{f + 1}_delta_ll": dl[f] for f in range(5)},
             "folds_better": int((dl < 0).sum()), "pooled_ll": start["pooled"]["log_loss"],
             "pooled_ll_current": base["pooled"]["log_loss"], "pooled_ece": start["pooled"]["ece"],
             "pooled_ece_current": base["pooled"]["ece"],
             "kept": bool((dl < 0).all() and start["pooled"]["ece"] <= base["pooled"]["ece"] + ECE_TOL), "reused_from_a": True}]
    assert rows[0]["kept"], "path (b) presumes START passes the clarified rule"
    runs = {"START-ONLY (v2 grid)": base, "START-ONLY+START": start}
    kept, cur = ["START"], start
    for g in ["OPP", "OWN"]:
        cand = cross_validate(feature_lists(kept + [g]), d, fold_of)
        name = "+".join(["START-ONLY"] + kept + [g])
        runs[name] = cand
        dl = cand["folds"].log_loss.values - cur["folds"].log_loss.values
        keep = bool((dl < 0).all() and cand["pooled"]["ece"] <= cur["pooled"]["ece"] + ECE_TOL)
        rows.append({"candidate": name, "group": g, **{f"fold{f + 1}_delta_ll": dl[f] for f in range(5)},
                     "folds_better": int((dl < 0).sum()), "pooled_ll": cand["pooled"]["log_loss"],
                     "pooled_ll_current": cur["pooled"]["log_loss"], "pooled_ece": cand["pooled"]["ece"],
                     "pooled_ece_current": cur["pooled"]["ece"], "kept": keep, "reused_from_a": False})
        print(f"  (b) {name}: deltas {np.round(dl, 5)} ECE {cand['pooled']['ece']:.5f} kept={keep} ({time.time() - t0:.0f}s)", flush=True)
        if keep:
            kept.append(g)
            cur = cand
    cmp_ = compare_with_v1(d, fold_of, p_v1, cur, ECE_TOL)
    res = {"path": "b (clarified)", "ece_tolerance": ECE_TOL, "selection": rows, "groups_kept": kept,
           "features": feature_lists(kept), "fold_params": {str(k): v for k, v in cur["params"].items()},
           "runs": {k: {"folds": v["folds"].to_dict("list"), "pooled": v["pooled"], "params": {str(a): b for a, b in v["params"].items()}}
                    for k, v in runs.items()}, **cmp_, "seconds": round(time.time() - t0)}
    if cmp_["replaces_v1"]:            # only needed if (b) can be chosen
        res["gbm_params"], res["final_tuning"] = tune(d, feature_lists(kept))
    (OUT / "dev_results_clarified.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    new = {f"oof_{k}": v["oof"] for k, v in runs.items() if f"oof_{k}" not in oof_a.columns}
    oof_a.assign(**new).to_parquet(OUT / "oof_dev_clarified.parquet", index=False)
    return res


def stage_decide() -> dict:
    dev_a = json.loads((OUT / STRICT["dev"]).read_text(encoding="utf-8"))
    set_a = json.loads((OUT / STRICT["settings"]).read_text(encoding="utf-8"))
    dev_b = json.loads((OUT / "dev_results_clarified.json").read_text(encoding="utf-8"))
    if MARKER.exists():
        raise RescoreGuard("the test set was already scored; settings can no longer change")
    # path (a) as run: same comparison fields, plus the record of whether it would pass with the tolerance
    oof = pd.read_parquet(OUT / "oof_dev_clarified.parquet")
    chosen = "b" if dev_b["replaces_v1"] else "a"
    if chosen == "b":
        settings = {**set_a, "groups_kept": dev_b["groups_kept"], "features": dev_b["features"], "gbm_params": dev_b["gbm_params"],
                    "fold_params": dev_b["fold_params"], "replaces_v1": True}
        top = {**dev_b, "final_tuning": dev_b["final_tuning"]}
    else:
        settings = dict(set_a)
        top = dict(dev_a)
    settings.update({"selection_path": {"a": "strict", "b": "clarified"}[chosen], "ece_tolerance": ECE_TOL if chosen == "b" else 0.0,
                     "ece_rule_clarification": "pooled ECE may rise by at most 0.002 (clarified after +START tied at 0.0010)"})
    top.update({"chosen_path": chosen, "paths": {"a": dev_a, "b": dev_b},
                "runs": {**dev_a["runs"], **dev_b["runs"]}})
    s_path = OUT / "settings.json"
    s_path.write_text(json.dumps(settings, indent=1, sort_keys=True), encoding="utf-8")
    h = hashlib.sha256(s_path.read_bytes()).hexdigest()
    (OUT / "settings.sha256").write_text(h, encoding="utf-8")
    top["settings_sha256"] = h
    (OUT / "dev_results.json").write_text(json.dumps(top, indent=1, default=float), encoding="utf-8")
    oof.to_parquet(OUT / "oof_dev.parquet", index=False)
    return {"chosen": chosen, "settings": settings, "sha256": h}


# ----------------------------------------------------------------------------------------------- guard
class RescoreGuard(RuntimeError):
    pass


def score_test_once(y, p, match_ids, settings_hash: str, marker: Path | None = None, extra: dict | None = None) -> dict:
    marker = MARKER if marker is None else marker
    ids = {int(m) for m in match_ids}
    if marker.exists():
        raise RescoreGuard(f"{MODEL_VERSION} was already scored on 2026-27 rounds 1-10 "
                           f"({json.loads(marker.read_text())['scored_at']}); it can never be re-scored on them")
    if not ids <= xm.test_match_ids():
        raise RescoreGuard("only the 2026-27 rounds 1-10 test matches can be scored here")
    res = {"xpass-v2": v1.metrics(y, p), **(extra or {})}
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(json.dumps({"settings_sha256": settings_hash, "scored_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                                  "n_matches": len(ids), "n_passes": int(len(y)), "results": res,
                                  "label": "same test matches as v1; v2 chosen on development data only"},
                                 indent=1, default=float), encoding="utf-8")
    return res


def settings_and_hash() -> tuple[dict, str]:
    s_path = OUT / "settings.json"
    h = hashlib.sha256(s_path.read_bytes()).hexdigest()
    if h != (OUT / "settings.sha256").read_text().strip():
        raise RuntimeError("xpass-v2 settings.json changed after it was frozen")
    return json.loads(s_path.read_text(encoding="utf-8")), h


def stage_test() -> dict:
    settings, h = settings_and_hash()
    check_style_settings()
    df = load()
    d, _ = xm.dev_frame(df)
    d = xm.as_goal(d)
    tst = xm.as_goal(df[df.match_id.isin(xm.test_match_ids())].reset_index(drop=True))
    if MARKER.exists():
        raise RescoreGuard("already scored")
    model = xm.TunedGBM(settings["features"], params=settings["gbm_params"]).fit(d)
    p = model.predict(tst)
    # model and test predictions are saved BEFORE the one-time marker, so the outputs stage can be rerun from them
    # without ever scoring the test matches again
    import pickle
    (OUT / "main_model.pkl").write_bytes(pickle.dumps(model))
    pd.DataFrame({"event_uid": tst.event_uid, "match_id": tst.match_id, "completed": tst.completed.values,
                  "xpass_v2": p}).to_parquet(OUT / "test_predictions.parquet", index=False)
    cal = xm.per_type_calibration(tst, p).to_dict("records")
    res = score_test_once(tst.completed.values, p, tst.match_id.unique(), h, extra={"calibration_by_type": cal})
    return {"results": res, "model": model}


def load_scored() -> dict:
    """For rebuilding outputs after the one-time scoring: the frozen model and the stored test results (no scoring)."""
    import pickle
    if not MARKER.exists():
        raise RuntimeError("xpass-v2 has not been scored on the test matches yet; run the final stage")
    settings_and_hash()
    return {"results": json.loads(MARKER.read_text(encoding="utf-8"))["results"],
            "model": pickle.loads((OUT / "main_model.pkl").read_bytes())}


def main() -> int:
    stage = sys.argv[1] if len(sys.argv) > 1 else ""
    pd.set_option("display.width", 250)
    if stage == "select":
        r = stage_select()
        print(pd.DataFrame(r["selection"]).round(5).to_string())
        print("v2 better in", r["folds_v2_better"], "folds; replaces v1:", r["replaces_v1"])
    elif stage == "archive":
        stage_archive()
        print("path (a) archived")
    elif stage == "clarified":
        r = stage_clarified()
        print(pd.DataFrame(r["selection"]).round(5).to_string())
        print("(b) kept", r["groups_kept"], "; v2 better in", r["folds_v2_better"], "folds; pooled ECE v2",
              round(r["v2_pooled"]["ece"], 5), "v1", round(r["v1_pooled"]["ece"], 5), "; type rule", r["type_rule_ok"],
              "; (b) replaces v1:", r["replaces_v1"], "(without tolerance:", r["replaces_v1_without_tolerance"], ")")
    elif stage == "decide":
        r = stage_decide()
        print("chosen path:", r["chosen"], "groups", r["settings"]["groups_kept"], "params", r["settings"]["gbm_params"],
              "replaces v1:", r["settings"]["replaces_v1"], "sha256", r["sha256"])
    elif stage == "final":
        import xpass_v2_outputs
        r = stage_test()
        print("test scored:", json.dumps(r["results"]["xpass-v2"], default=float))
        xpass_v2_outputs.build_all(r)
    elif stage == "amend":          # amend the pre-registration (refuses if any round 11+ match exists), then the card
        import xpass_v2_outputs
        r = xpass_v2_outputs.amend_preregistration()
        print(r["thresholds"].round(5).to_string())
        print("challenger", r["challenger"]["settings"]["gbm_params"], r["challenger"]["sha256"])
        xpass_v2_outputs.rebuild_card()
    elif stage == "amend2":         # by-type limits at the test-set size (refuses if any round 11+ match exists)
        import xpass_v2_outputs
        r = xpass_v2_outputs.amend_limits_test_size()
        print(r["thresholds"].round(5).to_string())
        xpass_v2_outputs.rebuild_card()
    elif stage == "card":           # biggest changes + model card from saved outputs (no bootstrap, no scoring)
        import xpass_v2_outputs
        xpass_v2_outputs.rebuild_card()
    elif stage == "outputs":
        import xpass_v2_outputs
        xpass_v2_outputs.build_all(load_scored())
    else:
        print(__doc__)
    return 0


if __name__ == "__main__":
    sys.exit(main())
