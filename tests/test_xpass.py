"""xPass v1: no leakage into features, START-ONLY has no end point, grouped folds, nested tuning, truly
out-of-fold scoring, determinism, pressure = the xG proxy, the re-scoring guard, xG files untouched."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import xg_model as v1  # noqa: E402
import xpass_features as xpf  # noqa: E402
import xpass_model as xm  # noqa: E402

OUT = ROOT / "data" / "model" / "xpass_v1"
needs_data = pytest.mark.skipif(not xm.DATA.exists(), reason="pass dataset not built")
needs_select = pytest.mark.skipif(not (OUT / "oof_dev.parquet").exists(), reason="xpass select not run")
needs_final = pytest.mark.skipif(not xm.MARKER.exists(), reason="xpass final not run")
SMALL_GRID = [{"max_iter": 20, "max_leaf_nodes": 15, "min_samples_leaf": 50, "learning_rate": 0.1},
              {"max_iter": 20, "max_leaf_nodes": 31, "min_samples_leaf": 50, "learning_rate": 0.1}]


# ---------------------------------------------------------------------------------------------- leakage
def test_no_post_pass_or_identity_feature_in_any_list():
    banned = {c.lower() for c in xpf.POST_PASS | xpf.IDENTITY}
    for spec in (xm.START_ONLY, xm.FULL, xm.CONTEXT, xm.BASE_TYPE, xm.BASE_START_TYPE):
        for c in xm.spec_features(spec):
            assert c.lower() not in banned, c
            assert not any(w in c for w in ("outcome", "completed", "key_pass", "assist", "offside", "next")), c


def test_start_only_contains_no_end_point_field():
    feats = set(xm.spec_features(xm.START_ONLY))
    assert not feats & xpf.END_POINT
    assert not any(c.startswith("end") or "length" in c or "progress" in c for c in feats)
    assert xpf.END_POINT & set(xm.spec_features(xm.FULL))                 # FULL is the end-point variant
    assert not set(xm.spec_features(xm.CONTEXT)) & set(xm.spec_features(xm.START_ONLY))


@needs_select
def test_recorded_settings_use_start_only_as_main():
    s = json.loads((OUT / "settings.json").read_text())
    assert s["main_set"] == "START-ONLY" and s["main_features"] == xm.START_ONLY
    assert not set(xm.spec_features(s["main_features"])) & (xpf.END_POINT | xpf.POST_PASS | xpf.IDENTITY)


# ------------------------------------------------------------------------------------------------ folds
@needs_select
def test_folds_never_share_a_match():
    o = pd.read_parquet(OUT / "oof_dev.parquet", columns=["match_id", "fold", "season"])
    assert (o.groupby("match_id").fold.nunique() == 1).all()
    assert set(o.season) == set(xm.DEV)


@pytest.fixture(scope="module")
def small():
    df = xm.load()
    d, _ = xm.dev_frame(df)
    d = d[d.match_id.isin(sorted(d.match_id.unique())[:40])].reset_index(drop=True)
    return xm.as_goal(d), d.match_id.map(v1.make_folds(d.match_id)).values


@needs_data
def test_nested_tuning_never_sees_the_outer_fold(small, monkeypatch):
    d, fold_of = small
    seen = []
    original = xm.tune

    def recording(df, spec, grid=None, seed=xm.SEED + 11):
        seen.append(set(df.match_id))
        assert set(df.match_id[xm.inner_split(df, seed)]) <= set(df.match_id)
        return original(df, spec, grid=SMALL_GRID, seed=seed)
    monkeypatch.setattr(xm, "tune", recording)
    xm._TUNE.clear()
    _, _, trained_on = v1.cross_validate(lambda: xm.TunedGBM(xm.START_ONLY), d, fold_of)
    assert len(seen) == v1.N_FOLDS
    for f, s in enumerate(seen):
        assert not s & set(d.match_id[fold_of == f]) and s == trained_on[f]
    xm._TUNE.clear()


@needs_data
def test_out_of_fold_scoring_is_truly_out_of_fold(small):
    d, fold_of = small
    fac = lambda: xm.Logit([xm.START_ONLY])  # noqa: E731
    _, oof, trained = v1.cross_validate(fac, d, fold_of)
    for f, s in trained.items():
        assert not s & set(d.match_id[fold_of == f])
    flipped = d.copy()
    flipped.loc[fold_of == 0, "goal"] = 1 - flipped.loc[fold_of == 0, "goal"]
    _, oof2, _ = v1.cross_validate(fac, flipped, fold_of)
    assert np.array_equal(oof[fold_of == 0], oof2[fold_of == 0]) and not np.allclose(oof[fold_of != 0], oof2[fold_of != 0])


@needs_select
def test_saved_out_of_fold_predictions_match_a_refit():
    s = json.loads((OUT / "settings.json").read_text())
    o = pd.read_parquet(OUT / "oof_dev.parquet")
    dev = json.loads((OUT / "dev_results.json").read_text())
    d, fold_of = xm.dev_frame(xm.load())
    assert (o.event_uid.values == d.event_uid.values).all()
    f = 4
    if s["main_model"] == "GBM":         # refit the fold with the settings tuned inside its own training data
        m = xm.TunedGBM(xm.START_ONLY, params=dev["START-ONLY fold_params"][str(f)]).fit(xm.as_goal(d[fold_of != f]))
    else:
        m = xm.Logit([xm.START_ONLY]).fit(xm.as_goal(d[fold_of != f]))
    key = f"oof_START-ONLY {s['main_model']}"
    assert np.allclose(m.predict(d[fold_of == f]), o[key].values[fold_of == f], atol=1e-6)
    pr = pd.read_parquet(OUT / "xpass_predictions.parquet").set_index("event_uid")
    assert np.allclose(pr.loc[d.event_uid, "xpass"].values, o[key].values)


@needs_data
def test_same_seed_gives_identical_predictions(small):
    d, fold_of = small
    for fac in (lambda: xm.Logit([xm.START_ONLY]), lambda: xm.TunedGBM(xm.START_ONLY, params=SMALL_GRID[0])):
        _, a, _ = v1.cross_validate(fac, d, fold_of)
        _, b, _ = v1.cross_validate(fac, d, fold_of)
        assert np.array_equal(a, b)


# ------------------------------------------------------------------------------- shared xG definitions
@needs_data
def test_pressure_reproduces_the_xg_shot_proxy():
    """The pass pressure function, run on shots, gives the xG dataset's pressure_3s."""
    shots = pd.read_parquet(ROOT / "data" / "model" / "xg_shots.parquet", columns=["event_uid", "match_id", "pressure_3s"])
    mids = sorted(shots.match_id.unique())[:15]
    cols = ["match_id", "event_uid", "team_event_id", "period", "minute", "second", "team_id", "type", "outcome",
            "x_m", "y_m", "qualifiers", "player_id", "is_own_goal"]
    ev = pd.read_parquet(xpf.CLEAN / "events_all.parquet", columns=cols, filters=[("match_id", "in", mids)])
    got = {}
    for _, g in ev.groupby("match_id"):
        g = g.reset_index(drop=True)
        qd = g.qualifiers.map(xpf._qd)
        g["q"] = qd.map(set)
        g["t"] = g.period.map(xpf.xf.PERIODS).fillna(0) * 10000 + g.minute.astype(float) * 60 + g.second.fillna(0).astype(float)
        g["opp_link"] = pd.to_numeric(qd.map(lambda d: d.get("OppositeRelatedEvent")), errors="coerce")
        g = g.join(xpf.xf.possessions(g))
        P = g[g.poss_id.notna()].reset_index(drop=True)
        rows = np.flatnonzero(P.type.isin(list(xpf.xf.SHOT_TYPES)).values & ~P.is_own_goal.values.astype(bool))
        got.update(dict(zip(P.event_uid.values[rows], xpf.pressure(P, rows))))
    s = shots[shots.match_id.isin(mids)]
    assert len(s) > 200
    assert (s.event_uid.map(got).values == s.pressure_3s.values).all()


def test_pass_type_and_direction_helpers():
    assert xpf.pass_type({"CornerTaken", "Cross"}, False) == "corner"
    assert xpf.pass_type({"Cross"}, True) == "keeper pass"
    assert xpf.pass_type({"Throughball", "Longball"}, False) == "through ball"
    assert xpf.pass_type(set(), False) == "open play"
    assert list(xpf.direction(np.array([0.0, np.pi, np.pi / 2, 2 * np.pi - 0.1]))) == ["forward", "backward", "sideways", "forward"]
    assert list(xpf.zone(np.array([10.0, 50, 90]), np.array([34.0, 5, 60]))) == ["def centre", "mid wide R", "att wide L"]


# ------------------------------------------------------------------------------------------------ guard
def test_rescoring_guard_refuses_after_the_marker(tmp_path, monkeypatch):
    monkeypatch.setattr(xm, "MARKER", tmp_path / "scored.json")
    ids = sorted(xm.test_match_ids())[:3]
    with pytest.raises(xm.RescoreGuard):                                   # not a test match
        xm.score_test_once(np.array([0, 1]), {"m": np.array([0.2, 0.8])}, [1821049], "h")
    r = xm.score_test_once(np.array([0, 1, 1]), {"m": np.array([0.2, 0.8, 0.6])}, ids, "h")
    assert r["m"]["log_loss"] > 0 and (tmp_path / "scored.json").exists()
    with pytest.raises(xm.RescoreGuard):                                   # never twice
        xm.score_test_once(np.array([0, 1, 1]), {"m": np.array([0.2, 0.8, 0.6])}, ids, "h")


@needs_final
def test_real_test_set_cannot_be_rescored():
    with pytest.raises(xm.RescoreGuard):
        xm.score_test_once(np.array([1]), {"m": np.array([0.5])}, sorted(xm.test_match_ids())[:1], "x")
    assert len(xm.test_match_ids()) == 100


@needs_final
def test_pcoe_outputs_are_development_only():
    p = pd.read_parquet(OUT / "player_season_xpass.parquet")
    assert set(p.season) <= set(xm.DEV)
    pr = pd.read_parquet(OUT / "xpass_predictions.parquet", columns=["season", "eval_status", "model_version", "data_version"])
    assert set(pr[pr.season.isin(xm.DEV)].eval_status) == {"out-of-fold"}
    assert (pr.model_version == "xpass-v1").all() and pr.data_version.nunique() == 1


# --------------------------------------------------------------------------------------- xG untouched
def test_xg_model_files_and_config_are_unchanged():
    rec = json.loads((OUT / "xg_file_hashes.json").read_text())
    assert len(rec) >= 30 and "config/xg_model.json" in rec
    for path, h in rec.items():
        assert hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == h, path
