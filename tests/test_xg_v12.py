"""xG v1.2: no leakage, grouped folds, nested tuning, in-fold calibration, the 2026-27 guard, the free-kick
definition, and v1 / v1.1 left untouched."""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import xg_features as xf  # noqa: E402
import xg_model as v1  # noqa: E402
import xg_v12 as v12  # noqa: E402

OUT = ROOT / "data" / "model" / "xg_v1.2"
SHOTS = ROOT / "data" / "model" / "xg_shots.parquet"
needs_data = pytest.mark.skipif(not SHOTS.exists(), reason="shot dataset not built")
needs_select = pytest.mark.skipif(not (OUT / "settings.json").exists(), reason="v1.2 selection not run")
SMALL_GRID = [{"max_iter": 30, "max_leaf_nodes": 4, "min_samples_leaf": 30, "learning_rate": 0.1},
              {"max_iter": 30, "max_leaf_nodes": 8, "min_samples_leaf": 30, "learning_rate": 0.1}]


@pytest.fixture(scope="module")
def small():
    s = v12.load_shots()
    d, _ = v12.dev_frame(s)
    d = d[d.match_id.isin(sorted(d.match_id.unique())[:120])].reset_index(drop=True)
    return d, d.match_id.map(v1.make_folds(d.match_id)).values


# ------------------------------------------------------------------------------------- leakage
def test_no_post_shot_or_identity_feature_in_any_v12_list():
    banned = xf.POST_SHOT | xf.IDENTITY
    lists = [v12.FEATURES, v12.BIG_CHANCE, v12.CONTEXT, {"num": sum(v12.INTERACTIONS.values(), [])}]
    for spec in lists:
        names = set(xf.all_feature_names([spec]))
        assert names and not names & banned, names & banned
    assert "prev_event" not in xf.all_feature_names([v12.FEATURES])          # replaced by prev_event_v12
    assert "situation" not in xf.all_feature_names([v12.FEATURES])


@needs_select
def test_chosen_settings_have_no_banned_feature():
    s = json.loads((OUT / "settings.json").read_text())
    names = set(xf.all_feature_names([s["features"]]))
    assert not names & (xf.POST_SHOT | xf.IDENTITY)
    assert not names & set(xf.all_feature_names([v12.BIG_CHANCE, v12.CONTEXT]))


# --------------------------------------------------------------------------------------- folds
@needs_select
def test_folds_never_share_a_match_and_match_earlier_versions():
    o = pd.read_parquet(OUT / "oof_candidates.parquet")
    assert (o.groupby("match_id").fold.nunique() == 1).all()
    o1 = pd.read_parquet(ROOT / "data" / "model" / "oof_dev.parquet")
    assert (o.event_uid.values == o1.event_uid.values).all() and (o.fold.values == o1.fold.values).all()


# ------------------------------------------------------------------------------- nested tuning
@needs_data
def test_tuning_never_sees_the_outer_fold(small, monkeypatch):
    d, fold_of = small
    seen = []
    original = v12.tune_gbm

    def recording(df, spec, grid=None, seed=v1.SEED + 11):
        seen.append(set(df.match_id))
        val = v12.inner_split(df, seed)
        assert set(df.match_id[val]) <= set(df.match_id)                      # inner split is inside df
        return original(df, spec, grid=SMALL_GRID, seed=seed)
    monkeypatch.setattr(v12, "tune_gbm", recording)
    v12._TUNE_CACHE.clear()
    _, oof, trained_on = v1.cross_validate(lambda: v12.TunedGBM(v12.FEATURES), d, fold_of)
    assert len(seen) == v1.N_FOLDS
    for f, s in enumerate(seen):
        outer = set(d.match_id[fold_of == f])
        assert not s & outer and s == trained_on[f]
    v12._TUNE_CACHE.clear()


# ---------------------------------------------------------------------------- in-fold calibration
@needs_data
@pytest.mark.parametrize("method", ["isotonic", "platt"])
def test_calibration_is_fitted_inside_the_training_fold_only(small, method):
    d, fold_of = small
    tr, te = d[fold_of != 0], d[fold_of == 0]
    m = v12.TunedGBM(v12.FEATURES, params=SMALL_GRID[0], calibrate=method).fit(tr)
    assert m.cal_matches and m.cal_matches <= set(tr.match_id) and not m.cal_matches & set(te.match_id)
    p = m.predict(te)
    flipped = d.copy()
    flipped.loc[fold_of == 0, "goal"] = 1 - flipped.loc[fold_of == 0, "goal"]
    m2 = v12.TunedGBM(v12.FEATURES, params=SMALL_GRID[0], calibrate=method).fit(flipped[fold_of != 0])
    assert np.array_equal(p, m2.predict(flipped[fold_of == 0]))          # held-out outcomes cannot matter


# -------------------------------------------------------------------------------------- the guard
def test_guard_refuses_2026_27_rounds_1_to_10():
    blocked, known = v12.blocked_test_matches()
    assert len(blocked) == 100 and blocked <= known
    some = sorted(blocked)[:3]
    with pytest.raises(v12.TestSeasonGuard):
        v12.score_test([0, 1, 0], [0.1, 0.5, 0.2], some, ["2026-27"] * 3)
    with pytest.raises(v12.TestSeasonGuard):                                 # round cannot be established
        v12.score_test([0, 1], [0.1, 0.5], [999999990, 999999991], ["2026-27"] * 2)
    with pytest.raises(v12.TestSeasonGuard):
        v12.score_dev([0, 1], [0.1, 0.5], ["2025-26", "2026-27"])
    r = v12.score_test([0, 1], [0.1, 0.5], [1, 2], ["2025-26", "2025-26"])   # other seasons are not guarded
    assert r["log_loss"] > 0


@needs_select
def test_no_v12_output_scores_2026_27():
    res = json.loads((OUT / "dev_results.json").read_text())
    assert res["settings"]["test_status"] == v12.TEST_STATUS
    p = pd.read_parquet(OUT / "xg_shot_predictions.parquet") if (OUT / "xg_shot_predictions.parquet").exists() else None
    if p is not None:
        assert (p[p.season == "2026-27"].eval_status == "not evaluated").all()
        ps = pd.read_parquet(OUT / "player_season_xg.parquet")
        t = ps[ps.season == "2026-27"]
        assert t.np_goals_minus_xg.isna().all() and t.gmx_lo.isna().all()
        fin = json.loads((OUT / "final_results.json").read_text())
        assert "test" not in fin and fin["test_status"] == v12.TEST_STATUS


# ---------------------------------------------------------------------------------- free kicks
def test_free_kick_definition_on_hand_made_shots():
    situation = pd.Series(["direct free kick", "direct free kick", "open play", "other set piece", "corner", "open play"])
    quals = pd.Series([{"DirectFreekick", "RightFoot"}, {"DirectFreekick"}, {"DirectFreekick"}, {"SetPiece"},
                       {"FromCorner"}, {"RegularPlay"}])
    prev = pd.Series(["foul won", "set piece pass", "pass", "foul won", "cross", "none"])
    f = v12.define_free_kick(situation, quals, prev)
    assert f.direct_free_kick.tolist() == [True, True, True, False, False, False]
    # the qualifier alone decides: a shot with the qualifier is a direct free kick whatever came before it
    assert f.situation_v12.tolist() == ["direct free kick", "direct free kick", "direct free kick", "other set piece",
                                        "corner", "open play"]
    # 'foul won' (and 'none') become 'other'; other previous events are unchanged
    assert f.prev_event_v12.tolist() == ["other", "set piece pass", "pass", "other", "cross", "other"]
    # a 'direct free kick' situation without the qualifier is not a direct free kick
    g = v12.define_free_kick(pd.Series(["direct free kick"]), pd.Series([{"SetPiece"}]), pd.Series(["pass"]))
    assert not g.direct_free_kick.iloc[0] and g.situation_v12.iloc[0] == "other set piece"


@needs_data
def test_free_kick_columns_on_real_shots():
    s = v12.load_shots()
    assert (s.direct_free_kick == (s.situation_v12 == "direct free kick")).all()
    assert "foul won" not in set(s.prev_event_v12) and "none" not in set(s.prev_event_v12)
    assert set(s.prev_event_v12) <= set(v12.PREV_LEVELS) | {"other", "pass"}
    # pass and other are the reference: no indicator column, so a free kick after a foul has every prev_* = 0
    ref = s.prev_event_v12.isin(["other", "pass"])
    assert s[v12.PREV_BINS].sum(axis=1).eq((~ref).astype(int)).all()
    assert "prev_other" not in v12.PREV_BINS and "prev_pass" not in v12.PREV_BINS
    fk_after_foul = s.direct_free_kick & (s.prev_event == "foul won")
    assert fk_after_foul.sum() > 500 and (s.loc[fk_after_foul, v12.PREV_BINS].sum(axis=1) == 0).all()


# ---------------------------------------------------------------------------- v1 and v1.1 untouched
def test_v1_and_v11_output_files_are_unchanged():
    rec = json.loads((OUT / "prior_file_hashes.json").read_text())
    assert len(rec) == 25 and any("xg_v1.1/" in k for k in rec)
    for path, h in rec.items():
        assert hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == h, path


def _at(commit, path):
    return subprocess.run(["git", "show", f"{commit}:{path}"], cwd=ROOT, capture_output=True, check=True).stdout


def _norm(b):
    return b.replace(b"\r\n", b"\n")


def test_v1_and_v11_code_and_card_sections_are_unchanged():
    for commit, paths in (("7dd7a50", ["src/xg_model.py", "src/xg_features.py", "tests/test_xg.py"]),
                          # tests/test_xg_v11.py is not pinned: its two "current model" assertions were updated
                          # when xg-v1.2 became current (2026-11-17)
                          ("453983f", ["src/xg_v11.py", "src/model_config.py"])):
        for p in paths:
            assert _norm((ROOT / p).read_bytes()) == _norm(_at(commit, p)), p
    card = _norm((ROOT / "docs" / "model_card_xg.md").read_bytes()).decode()
    v11_card = _norm(_at("453983f", "docs/model_card_xg.md")).decode()
    assert card.startswith(v11_card.rstrip("\n") + "\n")


# ------------------------------------------------------------------------ current model, pre-registration
def test_config_current_is_v12_candidate_a_with_reason():
    from model_config import current_xg
    cfg = json.loads((ROOT / "config" / "xg_model.json").read_text())
    assert cfg["current"] == "xg-v1.2" and cfg["models"]["xg-v1.2"]["chosen_candidate"] == "A"
    assert cfg["current_reason"] == "v1.1 plus the free-kick fix; better than v1.1 in all 5 folds"
    assert current_xg()["predictions"] == OUT / "xg_shot_predictions.parquet"
    assert current_xg()["finishing_column"] == "xg" and "xg_bigchance" in current_xg()["analysis_only_columns"]


def test_preregistration_is_recorded_and_its_settings_are_frozen():
    pre = json.loads((ROOT / "config" / "xg_preregistration.json").read_text())
    assert pre["registered"] == "2026-11-17"
    assert pre["data_at_registration"]["matches_from_round_11_saved"] == 0
    assert set(pre["candidates"]) == {"A", "D-Platt"} and "at least 50" in pre["trigger"]
    assert all(k in pre["rule"] for k in ("i", "ii", "iii", "decision"))
    s = OUT / "settings.json"
    if s.exists():
        assert hashlib.sha256(s.read_bytes()).hexdigest() == pre["candidates"]["A"]["settings_sha256"]
    card = (ROOT / "docs" / "model_card_xg.md").read_text(encoding="utf-8")
    assert "## Pre-registered test" in card and "Registered 2026-11-17" in card
    assert "over-predicted by about 10% in development" in card
