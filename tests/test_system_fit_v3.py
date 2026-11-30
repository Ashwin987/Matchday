"""System fit v3: data limits, distance and blend rules, registered verdict rules, guard, outputs, UTF-8, frozen files."""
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
import system_fit_v3_prereg as reg  # noqa: E402

MOJIBAKE = re.compile("[ÃÂ�]|â€")
need = lambda f: pytest.mark.skipif(not (v3.OUT / f).exists(), reason=f"{f} not written")  # noqa: E731


def test_counts_within_limits():
    c = v3.counts()
    assert set(c.season) <= {"2024-25", "2025-26", "2026-27"}
    assert (c.minutes >= 30).all() and not c.is_gk.any()
    import roles as rl
    assert set(c[c.season == "2026-27"].match_id) <= set(rl.allowed_matches().match_id)   # rounds 1-10 only


def test_distance_and_groups():
    assert len(v3.FEATURES) == 49 and sum(len(v3.GROUPS[g]) for g in ("zones", "action_mix", "pass_profile")) == 49
    u, v = np.zeros(49), np.ones(49)
    assert np.isclose(v3.dist(u, v), 1.0)
    assert np.isclose(v3.dist(u, v, v3.GROUPS["pass_profile"]), 1.0)


def test_loo_w_excludes_self():
    rng = np.random.default_rng(0)
    P1, P2 = rng.normal(size=(10, 49)), rng.normal(size=(10, 49))
    A = 0.3 * P1 + 0.7 * P2
    wi, w = v3.loo_w(P1, P2, A)
    assert np.allclose(wi, 0.3) and np.isclose(w, 0.3)


def test_wls_recovers_slope():
    x = np.linspace(0, 1, 30)
    assert np.allclose(v3.wls(x, 2 - 3 * x, np.linspace(1, 2, 30)), [2, -3])


@need("h_a.json")
def test_h_a_rule():
    a = json.loads((v3.OUT / "h_a.json").read_text(encoding="utf-8"))
    f = a["full"]
    assert a["label"] == reg.registration()["label_for_results"] and a["n"] == 52
    assert (a["verdict"] == "SUCCESS") == (f["P3_minus_P1"] < 0 and f["P3_minus_P1_ci95"][1] < 0)


@need("h_b.json")
def test_h_b_rule():
    b = json.loads((v3.OUT / "h_b.json").read_text(encoding="utf-8"))
    p = b["primary"]
    assert p == b["fits"]["y1_rating_p90|full"] and p["n_boot_used"] == 2000
    assert (b["verdict"] == "SUCCESS") == (p["slope"] < 0 and p["slope_ci95"][1] < 0)


@need("per_mover.csv")
def test_templates_pre_move_and_residuals_stored():
    pm = pd.read_csv(v3.OUT / "per_mover.csv")
    assert len(pm) == 52 and pm.template_source.isin(["team", "league role mean"]).all()
    old = pd.read_csv(ROOT / "data" / "system_fit" / "movers" / "per_mover.csv")
    o = old[old.y == "y1_rating_p90"].set_index(["window", "player_id"])
    r = (o["actual"] - o["M0 (kept)"]).loc[list(zip(pm.window, pm.player_id))].to_numpy()
    assert np.allclose(r, pm.resid_y1_rating_p90)


def test_guard_records():
    if not reg.MARKER.exists():
        pytest.skip("nothing scored")
    done = json.loads(reg.MARKER.read_text(encoding="utf-8"))
    assert set(done) <= set(reg.TESTS)                          # confirmatory never run here
    for name in done:
        with pytest.raises(RuntimeError):
            reg.score_once(name, lambda: {})


def test_confirmatory_refused_now():
    import roles as rl
    with pytest.raises(RuntimeError):
        reg.confirmatory_gate(rl.MAX_ROUND_2026, 0)


@need("illustration_mismatch_tables.csv")
def test_illustrations_utf8_and_complete():
    t = pd.read_csv(v3.OUT / "illustration_mismatch_tables.csv", encoding="utf-8")
    assert set(t.player) == set(v3.NAMED) and t.groupby("player").size().eq(20).all()
    assert "Martin Ødegaard" in set(t.player)
    for p in v3.OUT.glob("*.csv"):
        assert not MOJIBAKE.search(p.read_text(encoding="utf-8")), p


def test_frozen_unchanged():
    import pv_v11 as pv
    prior = json.loads((v3.OUT / "prior_file_hashes.json").read_text())
    assert [f for f, h in prior.items() if pv.sha_file(ROOT / f) != h] == []


def test_output_hashes():
    f = v3.OUT / "output_hashes.json"
    if not f.exists():
        pytest.skip("not hashed")
    import pv_v11 as pv
    rec = json.loads(f.read_text())["files"]
    assert [p for p, h in rec.items() if pv.sha_file(ROOT / p) != h] == []
