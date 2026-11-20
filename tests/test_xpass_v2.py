"""xPass v2: no phase label, post-pass field or identity feature; context ratings are pre-match only (shuffled-future
check on real data); folds never share a match; nested tuning sees only the training fold; the test guard;
xpass-v1 and xG files unchanged (hashes; the v1 card only gains a v2 section)."""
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
import xpass_v2_features as f2  # noqa: E402
import xpass_v2_model as m2  # noqa: E402

OUT = m2.OUT
have_ctx = pytest.mark.skipif(not (OUT / "context_features.parquet").exists(), reason="context features not built")
selected = pytest.mark.skipif(not (OUT / "settings.json").exists(), reason="xpass v2 not selected")
final = pytest.mark.skipif(not m2.MARKER.exists(), reason="xpass v2 not scored")


def all_specs():
    yield xm.START_ONLY
    for g in f2.GROUPS.values():
        yield g
    yield m2.feature_lists(m2.ORDER)
    if (OUT / "settings.json").exists():
        yield json.loads((OUT / "settings.json").read_text())["features"]


def test_no_phase_label_post_pass_or_identity_feature():
    banned = {c.lower() for c in xpf.POST_PASS | xpf.IDENTITY | m2.PHASE_LABELS}
    for spec in all_specs():
        for c in xm.spec_features(spec):
            assert c.lower() not in banned, c
            assert not c.startswith("phase") and "smooth" not in c and "fullseason" not in c, c
    assert not set(xm.spec_features(m2.feature_lists(m2.ORDER))) & xpf.END_POINT          # still START-ONLY based


@have_ctx
def test_context_features_are_the_prematch_ratings():
    c = pd.read_parquet(OUT / "context_features.parquet", columns=["event_uid", "opponent_id", "opp_press_h_mean", "own_ppp_mean"])
    p = xm.load()[["event_uid", "match_id", "team_id"]].merge(c, on="event_uid").sample(2000, random_state=1)
    pre = pd.read_parquet(ROOT / "data" / "context" / "style_ratings_prematch.parquet",
                          columns=["match_id", "team_id", "metric", "a_mean"])
    ph = pre[pre.metric == "press_height_m"].set_index(["match_id", "team_id"]).a_mean
    pp = pre[pre.metric == "passes_per_possession"].set_index(["match_id", "team_id"]).a_mean
    assert np.allclose(p.opp_press_h_mean, ph.loc[list(zip(p.match_id, p.opponent_id))].values)       # defending team
    assert np.allclose(p.own_ppp_mean, pp.loc[list(zip(p.match_id, p.team_id))].values)               # passing team
    assert (p.team_id != p.opponent_id).all()


@have_ctx
def test_context_ratings_are_prematch_only_shuffled_future():
    import style_ratings as sr
    s, _ = sr.settings_and_hash()
    t = sr.load_frame()
    m = "press_height_m"
    S = sr.Setup(t, m, scale=tuple(s["metrics"][m]["scale"]))
    hp = sr.unpack(s["metrics"][m]["theta"]["full"])
    r1 = sr.run(S, hp, store=True)
    cut = t.kickoff.sort_values().iloc[len(t) // 2]
    t2 = t.copy()
    later = t2.kickoff > cut
    t2.loc[later, f"y_{m}"] = np.random.default_rng(3).permutation(t2.loc[later, f"y_{m}"].values)   # shuffle the future
    r2 = sr.run(sr.Setup(t2, m, scale=tuple(s["metrics"][m]["scale"])), hp, store=True)
    upto = (t.kickoff <= cut).values
    assert np.allclose(r1["a_mean"][upto], r2["a_mean"][upto]) and np.allclose(r1["opp_b_mean"][upto], r2["opp_b_mean"][upto])
    pre = pd.read_parquet(ROOT / "data" / "context" / "style_ratings_prematch.parquet", columns=["match_id", "team_id", "metric", "a_mean"])
    pre = pre[pre.metric == m].set_index(["match_id", "team_id"]).a_mean
    stored = pre.loc[list(zip(t.match_id, t.team_id))].values
    assert np.allclose(stored, r1["a_mean"] * S.sd)                                  # the file is this filter's pre-match a


@selected
def test_folds_never_share_a_match_and_match_v1():
    o = pd.read_parquet(OUT / "oof_dev.parquet", columns=["match_id", "fold", "season", "event_uid"])
    assert (o.groupby("match_id").fold.nunique() == 1).all() and set(o.season) == set(xm.DEV)
    v1o = pd.read_parquet(xm.OUT / "oof_dev.parquet", columns=["event_uid", "fold"])
    assert (o.event_uid.values == v1o.event_uid.values).all() and (o.fold.values == v1o.fold.values).all()


@have_ctx
def test_nested_tuning_never_sees_the_outer_fold(monkeypatch):
    df = m2.load()
    d, _ = xm.dev_frame(df)
    d = xm.as_goal(d[d.match_id.isin(sorted(d.match_id.unique())[:40])].reset_index(drop=True))
    fold_of = d.match_id.map(v1.make_folds(d.match_id)).values
    monkeypatch.setattr(m2, "LEAVES", (15,))
    monkeypatch.setattr(m2, "MIN_LEAF", (50,))
    monkeypatch.setattr(m2, "TREES", [20, 40])
    seen = []
    orig = m2.tune

    def rec(df_, spec, seed=xm.SEED + 11):
        seen.append(set(df_.match_id))
        return orig(df_, spec, seed)
    monkeypatch.setattr(m2, "tune", rec)
    m2._TUNE.clear()
    r = m2.cross_validate(m2.feature_lists(["START"]), d, fold_of, cache=False)
    assert len(seen) == v1.N_FOLDS
    for f, s in enumerate(seen):
        assert not s & set(d.match_id[fold_of == f])
    assert all(p["max_iter"] in (20, 40) for p in r["params"].values())
    m2._TUNE.clear()


def test_rescoring_guard(tmp_path):
    marker = tmp_path / "scored.json"
    ids = sorted(xm.test_match_ids())[:2]
    with pytest.raises(m2.RescoreGuard):
        m2.score_test_once(np.array([1, 0]), np.array([0.7, 0.3]), [1821049], "h", marker=marker)       # not a test match
    m2.score_test_once(np.array([1, 0]), np.array([0.7, 0.3]), ids, "h", marker=marker)
    assert json.loads(marker.read_text())["results"]["xpass-v2"]["log_loss"] > 0
    with pytest.raises(m2.RescoreGuard):
        m2.score_test_once(np.array([1, 0]), np.array([0.7, 0.3]), ids, "h", marker=marker)


@final
def test_real_v2_test_set_cannot_be_rescored():
    with pytest.raises(m2.RescoreGuard):
        m2.stage_test()
    m = json.loads(m2.MARKER.read_text())
    assert m["label"] == "same test matches as v1; v2 chosen on development data only"
    assert m["settings_sha256"] == m2.settings_and_hash()[1] and m["n_matches"] == 100


def test_xpass_v1_and_xg_files_unchanged():
    rec = json.loads((OUT / "xpass_v1_file_hashes.json").read_text())
    card = "docs/model_card_xpass.md"
    for path, h in rec.items():
        if path == card:
            continue
        assert hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == h, path
    pre = json.loads((OUT / "v1_card_prefix.json").read_text())
    b = (ROOT / card).read_bytes()
    assert hashlib.sha256(b[:pre["length"]]).hexdigest() == pre["sha256"]      # v1 card text unchanged; v2 appended
    rec2 = json.loads((ROOT / "data" / "context" / "prior_model_file_hashes.json").read_text())
    for path, h in rec2.items():
        assert hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == h, path


@selected
def test_both_selection_paths_recorded_and_choice_follows_the_rule():
    s, _ = m2.settings_and_hash()
    dev = json.loads((OUT / "dev_results.json").read_text())
    assert set(dev["paths"]) == {"a", "b"} and dev["chosen_path"] in ("a", "b")
    a, b = dev["paths"]["a"], dev["paths"]["b"]
    assert all(r["pooled_ece"] <= r["pooled_ece_current"] or not r["kept"] for r in a["selection"])              # strict
    assert all(r["pooled_ece"] <= r["pooled_ece_current"] + m2.ECE_TOL or not r["kept"] for r in b["selection"])
    assert all(r["kept"] == (all(r[f"fold{f}_delta_ll"] < 0 for f in range(1, 6)) and
                             r["pooled_ece"] <= r["pooled_ece_current"] + (m2.ECE_TOL if p == "b" else 0))
               for p, x in (("a", a), ("b", b)) for r in x["selection"])
    assert b["selection"][0]["group"] == "START" and b["selection"][0]["kept"]
    assert dev["chosen_path"] == ("b" if b["replaces_v1"] else "a")
    assert s["selection_path"] == {"a": "strict", "b": "clarified"}[dev["chosen_path"]]
    if dev["chosen_path"] == "b":
        assert s["groups_kept"] == b["groups_kept"] and s["features"] == m2.feature_lists(b["groups_kept"])


PREREG = ROOT / "config" / "xpass_v2_preregistration.json"
amended = pytest.mark.skipif(not (PREREG.exists() and "amendment" in json.loads(PREREG.read_text())), reason="not amended")


@amended
def test_preregistration_amended_for_path_b_with_noise_aware_type_check():
    import xpass_v2_outputs as o
    pr = json.loads(PREREG.read_text())
    a = pr["amendment"]
    assert a["round_11_plus_matches_present"] == 0 and a["date"] and "through ball" in a["reason"]
    assert pr["challenger_features"] == m2.feature_lists(["START"])
    s = (OUT / "challenger_path_b" / "settings.json").read_bytes()
    assert hashlib.sha256(s).hexdigest() == pr["challenger_settings_sha256"] == (OUT / "challenger_path_b" / "settings.sha256").read_text()
    lim = pr["by_type_ece_check"]
    full = lim.get("superseded_full_development_limits", lim)            # first amendment's limits (kept after amendment 2)
    thr = pd.read_csv(OUT / "prereg_type_thresholds.csv")
    assert full["resamples"] == 200 and (thr.resamples == 200).all()
    assert set(full["p95_limits"]) == set(xm.CALIB_GROUP.values()) == set(thr.group)
    assert all(np.isclose(full["p95_limits"][r.group], r.boot_p95) for r in thr.itertuples())
    assert pr["original_registration"]["settings_sha256"] == m2.settings_and_hash()[1]     # the original is kept
    with pytest.raises(RuntimeError):
        o.amend_preregistration()                                                            # never amended twice


def test_amendment_refuses_once_round_11_matches_exist(monkeypatch):
    import xpass_v2_outputs as o
    monkeypatch.setattr(o, "round11_matches", lambda: {1999999})
    with pytest.raises(RuntimeError, match="round 11"):
        o.amend_preregistration()


def test_weighted_ece_matches_v1_ece_with_unit_weights():
    import xpass_v2_outputs as o
    rng = np.random.default_rng(0)
    p = rng.random(5000)
    y = (rng.random(5000) < p).astype(float)
    assert np.isclose(o.weighted_ece(y, p, np.ones(5000)), v1.ece(y, p))
    w = rng.integers(0, 3, 5000).astype(float)
    rep = np.repeat(np.arange(5000), w.astype(int))
    assert np.isclose(o.weighted_ece(y, p, w), v1.ece(y[rep], p[rep]))                     # weights = copied rows


amended2 = pytest.mark.skipif(not (PREREG.exists() and "amendment_2" in json.loads(PREREG.read_text())), reason="not amended twice")


@amended2
def test_limits_in_force_are_at_test_set_size_and_full_dev_limits_kept():
    import xpass_v2_outputs as o
    pr = json.loads(PREREG.read_text())
    a2, lim = pr["amendment_2"], pr["by_type_ece_check"]
    assert a2["reason"] == "limits must match the test-set size" and a2["round_11_plus_matches_present"] == 0 and a2["date"]
    t = pd.read_csv(OUT / "prereg_type_thresholds_test_size.csv")
    assert lim["matches_per_resample"] == 100 == o.TEST_SIZE and (t.matches_per_resample == 100).all() and (t.resamples == 200).all()
    assert set(lim["p95_limits"]) == set(t.group) == set(xm.CALIB_GROUP.values())
    assert all(np.isclose(lim["p95_limits"][r.group], r.boot_p95) for r in t.itertuples())
    full = pd.read_csv(OUT / "prereg_type_thresholds.csv").set_index("group")
    assert all(np.isclose(lim["superseded_full_development_limits"]["p95_limits"][g], full.boot_p95[g]) for g in full.index)
    # everything else in the registration is unchanged by amendment 2
    for k in ("challenger_settings_sha256", "challenger_features", "challenger_gbm_params", "rule", "test_set", "amendment",
              "original_registration", "both models frozen"):
        assert k in pr
    assert pr["amendment"]["date"] <= a2["date"]
    with pytest.raises(RuntimeError, match="already"):
        o.amend_limits_test_size()


def test_amendment_2_refuses_once_round_11_matches_exist(monkeypatch):
    import xpass_v2_outputs as o
    monkeypatch.setattr(o, "round11_matches", lambda: {1999999})
    with pytest.raises(RuntimeError, match="round 11"):
        o.amend_limits_test_size()


def test_test_size_bootstrap_draws_100_matches():
    import xpass_v2_outputs as o
    rng = np.random.default_rng(1)
    n = 300 * 50
    d = pd.DataFrame({"match_id": np.repeat(np.arange(300), 50), "completed": rng.integers(0, 2, n),
                      "calib_group": rng.choice(["open play", "cross"], n)})
    p = rng.random(n)
    t = o.type_noise_thresholds(d, p, p * 0.9, n_matches=100)
    assert (t.matches_per_resample == 100).all()
    assert np.isclose(t.median_passes_per_resample.sum(), 100 * 50, rtol=0.05)       # ~100 matches x 50 passes
