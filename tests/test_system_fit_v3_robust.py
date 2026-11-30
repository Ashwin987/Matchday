"""System fit v3 robustness (exploratory): labels, registered results untouched, model algebra, fit table, UTF-8, frozen files."""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import system_fit_v3 as v3  # noqa: E402
import system_fit_v3_robust as rb  # noqa: E402

MOJIBAKE = re.compile("[ÃÂ�]|â€")
need = lambda f: pytest.mark.skipif(not (rb.OUT / f).exists(), reason=f"{f} not written")  # noqa: E731


def test_wls_multi_recovers():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 2))
    y = 1 + 2 * X[:, 0] - 3 * X[:, 1]
    assert np.allclose(rb.wls_multi(X, y, rng.uniform(1, 2, 60)), [1, 2, -3])
    x = X[:, 0]
    assert np.allclose(rb.wls_multi(x[:, None], 1 + 2 * x, np.ones(60)), v3.wls(x, 1 + 2 * x, np.ones(60)))


def test_position_flag():
    assert rb.position_flag("AMC", 7) and rb.position_flag("MC", 7) and rb.position_flag("DR", 4)
    assert not rb.position_flag("AMC", 4) and not rb.position_flag("AML", 6) and not rb.position_flag("DC", 2)


@need("h_a_control_placebo.json")
def test_h_a_labelled_and_consistent():
    a = json.loads((rb.OUT / "h_a_control_placebo.json").read_text(encoding="utf-8"))
    reg = json.loads((v3.OUT / "h_a.json").read_text(encoding="utf-8"))
    assert a["label"] == rb.LABEL and a["n"] == 52
    assert np.isclose(a["control"]["full"]["mean_d_P3"], reg["full"]["mean_distance"]["P3"])
    d = json.loads((v3.OUT / "diagnostics_exploratory.json").read_text(encoding="utf-8"))["H_A_placebo_other_team_template"]
    assert np.isclose(a["placebo"]["full|P3"]["percentile_of_real"] / 100, d["share_placebo_P3_at_least_as_close"])  # same draws
    assert len(pd.read_csv(rb.OUT / "h_a_placebo_draws.csv")) == rb.N_PLACEBO


@need("h_b_confounding.json")
def test_h_b_labelled_and_registered_slope():
    b = json.loads((rb.OUT / "h_b_confounding.json").read_text(encoding="utf-8"))
    reg = json.loads((v3.OUT / "h_b.json").read_text(encoding="utf-8"))["primary"]
    assert b["label"] == rb.LABEL
    assert np.isclose(b["fits"]["registered (mismatch only)"]["coef"]["mismatch"]["slope"], reg["slope"])
    cv = pd.read_csv(rb.OUT / "h_b_mover_covariates.csv")
    assert np.allclose(cv.relative_mismatch, cv.mismatch - cv.unusualness)
    assert b["n_level_change_available"] == cv.level_change.notna().sum()


@need("fit_table.csv")
def test_fit_table():
    t = pd.read_csv(rb.OUT / "fit_table.csv", encoding="utf-8")
    assert (t.label == rb.LABEL).all() and t.groupby("player_id").size().eq(20).all() and t.team.nunique() == 20
    assert t.template_source.isin(["team", "league role mean"]).all()
    assert (t[t.template_source == "team"].template_players >= rb.MIN_TEMPLATE_PLAYERS).all()
    cur = t[t.is_current_team]
    assert np.allclose(cur.pred_value_change_p90, 0) and np.allclose(cur.mismatch, cur.mismatch_current_team)
    s = json.loads((rb.OUT / "fit_table_meta.json").read_text(encoding="utf-8"))["slope"]
    assert np.allclose(t.pred_value_change_p90, s * (t.mismatch - t.mismatch_current_team))
    assert (t.pred_value_change_p90_lo90 <= t.pred_value_change_p90 + 1e-12).all()
    assert (t.pred_value_change_p90 <= t.pred_value_change_p90_hi90 + 1e-12).all()
    assert set(t.profile_season) <= {"2025-26", "2026-27"}
    fl = pd.read_csv(rb.OUT / "role_position_flags.csv", encoding="utf-8")
    assert set(fl.player) == set(t[t.role_position_flag].player)
    assert "Martin Ødegaard" in set(fl.player)
    for p in list(rb.OUT.glob("*.csv")) + list(rb.OUT.glob("*.json")):
        assert not MOJIBAKE.search(p.read_text(encoding="utf-8")), p


def test_registered_v3_untouched():
    import pv_v11 as pv
    f = rb.OUT / "prior_file_hashes.json"
    if not f.exists():
        pytest.skip("prior hashes not recorded")
    prior = json.loads(f.read_text())
    assert any(k.startswith("data/system_fit_v3/") for k in prior)
    assert "config/system_fit_v3_preregistration.json" in prior
    changed = [k for k, h in prior.items() if pv.sha_file(ROOT / k) != h]
    cfg = "config/system_fit_v3_preregistration.json"
    if cfg in changed:                     # amendment 2 (2026-11-30) appended; the registration itself must be intact
        import system_fit_v3_prereg as reg
        body = json.loads((ROOT / cfg).read_text(encoding="utf-8"))
        assert reg.verify() == "7f066c47f8b207ea8d8c5092b6f88bb62723688c716116da4f3efd2d4f57313d"
        assert set(body) <= {"registration", "settings_sha256", "amendment_2", "amendment_2_sha256",
                             "amendment_3", "amendment_3_sha256"}                    # amendment 3: 2026-11-30
        changed.remove(cfg)
    assert changed == []


def test_output_hashes():
    f = rb.OUT / "output_hashes.json"
    if not f.exists():
        pytest.skip("not hashed")
    import pv_v11 as pv
    rec = json.loads(f.read_text())["files"]
    assert [p for p, h in rec.items() if pv.sha_file(ROOT / p) != h] == []
