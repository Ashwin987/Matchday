"""Mover test: registered mover definition, pre-move-only fits, one-time scoring, registered verdict, outputs."""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import system_fit_movers as smv  # noqa: E402
import system_fit_prereg as reg  # noqa: E402

scored = pytest.mark.skipif(not (smv.OUT / "results.json").exists(), reason="mover test not scored")
MOJIBAKE = re.compile("[ÃÂ�]|â€")


def test_mover_counts_match_registration():
    mv = smv.movers()
    reg_counts = json.loads(reg.CFG.read_text(encoding="utf-8"))["registration"]["mover_test"]["counts_at_registration"]
    c = mv.groupby("window").size()
    assert c["2024-25 -> 2025-26"] == reg_counts["2024-25 -> 2025-26"] == 34
    assert c["2025-26 -> 2026-27"] == reg_counts["2025-26 -> 2026-27"] == 23
    assert (mv.minutes_before >= 900).all() and (mv.minutes_after >= 450).all()
    assert (mv.old_team_id != mv.new_team_id).all()
    assert int(mv.goalkeeper.sum()) == 5 and int(mv.evaluated.sum()) == 52
    assert not (mv.goalkeeper & mv.evaluated).any()


def test_fits_use_pre_move_data_only():
    import system_fit_model as sm
    for w, (_, _, seasons) in smv.WINDOWS.items():
        for y in sm.OUTCOMES:
            for m in ("M0", "M1"):
                f = smv.FITS / f"{w[:7]}_{y}_{m}.pkl"
                if not f.exists():
                    pytest.skip("fits not built")
                r = sm.load_fit(f)
                assert r["fit_seasons"] == seasons and r["ok"] and r["converged"]


def test_b3_is_leave_one_out():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(20, 4))
    t = X @ np.array([1.0, 0.5, -0.2, 0.1]) + rng.normal(0, 0.1, 20)
    p = smv.b3_loo(X, t)
    t2 = t.copy()
    t2[3] += 100.0                                  # changing mover 3's outcome cannot change its own prediction
    assert np.isclose(smv.b3_loo(X, t2)[3], p[3])


@scored
def test_scored_once_through_guard():
    done = json.loads(reg.MARKER.read_text(encoding="utf-8"))
    assert "mover_test" in done and done["mover_test"]["settings_sha256"] == reg.verify()
    with pytest.raises(RuntimeError):
        import system_fit_guard as guard
        guard.score_test_once("mover_test", lambda: {})


@scored
def test_primary_verdict_follows_rule():
    r = json.loads((smv.OUT / "results.json").read_text())
    p = r["primary"]
    assert p["n"] == 52 and p["outcome"] == "y1_rating_p90"
    beats = all(p["rmse"]["M0 (kept)"] < p["rmse"][b] for b in ("B1", "B2", "B3"))
    assert p["beats_all_baselines"] == beats
    assert p["best_baseline"] == min(("B1", "B2", "B3"), key=lambda b: p["rmse"][b])
    assert p["verdict"] == ("SUCCESS" if beats and p["diff_ci95"][1] < 0 else "FAILURE")
    assert set(r["secondary"]) == {"y1_rating_p90", "y2_pass_p90", "y3_carry_p90", "y4_pcoe_p100", "y5_npxg_xa_p90",
                                   "y6_def_adj_p90"}
    assert "UNDERPOWERED" in r["secondary"]["y1_rating_p90"]["2025-26 -> 2026-27"]["label"]


@scored
def test_per_mover_table():
    d = pd.read_csv(smv.OUT / "per_mover.csv")
    assert d.groupby("y").size().eq(52).all()
    assert d[["actual", "M0 (kept)", "B1", "B2", "B3", "M1 (EXPLORATORY)"]].notna().all().all()
    assert np.allclose(d["err M0 (kept)"], d["M0 (kept)"] - d.actual)
    t = (smv.OUT / "per_mover.csv").read_text(encoding="utf-8")
    assert not MOJIBAKE.search(t) and "Jørgen Strand Larsen" in t and "Rayan Aït-Nouri" in t


def test_hashes():
    f = smv.OUT / "output_hashes.json"
    if not f.exists():
        pytest.skip("not hashed yet")
    import pv_v11 as pv
    rec = json.loads(f.read_text())["files"]
    assert [p for p, h in rec.items() if pv.sha_file(ROOT / p) != h] == []


def test_frozen_inputs_unchanged():
    import pv_v11 as pv
    import system_fit as sf
    prior = json.loads((sf.OUT / "prior_file_hashes.json").read_text())
    out = json.loads((sf.OUT / "output_hashes.json").read_text())["files"]
    allf = {**prior, **{k: v for k, v in out.items() if k != "data/system_fit/test_scored.json"}}
    assert [p for p, h in allf.items() if pv.sha_file(ROOT / p) != h] == []
