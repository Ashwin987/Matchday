"""System fit v2: development data only, design blocks, registered rules applied as written, guard use, outputs."""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import system_fit_v2 as v2  # noqa: E402
import system_fit_v2_prereg as reg  # noqa: E402

POINT = v2.OUT / "point.json"
need_point = pytest.mark.skipif(not POINT.exists(), reason="v2 not fitted")
MOJIBAKE = re.compile("[ÃÂ�]|â€")


def test_development_only():
    f = v2.load()
    assert set(f.season) <= {"2024-25", "2025-26"}
    ev, mg = v2.manager_events()
    assert set(mg.season) <= {"2024-25", "2025-26"}


def test_design_blocks():
    f = v2.load().head(2000)
    spec = v2.Spec(f)
    E, en = spec.endog(f)
    Z, zn = spec.instr(f)
    C, cn = spec.controls(f)
    assert E.shape[1] == Z.shape[1] == 16
    assert sum(n.startswith("ts[") for n in cn) == f.team_season.nunique() - 1
    assert all(n.startswith("b") or ":b" in n for n in zn)


def test_slopes_and_ranges():
    fe = pd.Series({"own1": 0.1, "own2": -0.2, **{f"role{r}:own1": 0.01 * r for r in range(2, 9)},
                    **{f"role{r}:own2": 0.0 for r in range(2, 9)}})
    s = v2.slopes(fe)
    assert np.isclose(s["role1_axis1"], 0.1) and np.isclose(s["role3_axis1"], 0.13) and np.isclose(s["role5_axis2"], -0.2)
    T = pd.DataFrame({"z1": [0.0, 1.0, -1.0], "z2": [0.0, 0.0, 1.0]})
    r = v2.fit_ranges(s, T)
    assert np.isclose(r["role1"], max(0, 0.1, -0.3) - min(0, 0.1, -0.3))


def test_manager_spells_rule():
    ev, _ = v2.manager_events()
    assert len(ev) > 0
    assert (ev.n_before >= 5).all() and (ev.n_after >= 5).all()
    assert (ev.before_manager != ev.after_manager).all()


@need_point
def test_strength_rule_applied():
    p = json.loads(POINT.read_text())
    for k in (1, 2):
        F = p["first_stage_F"][f"own{k}"][f"axis{k}_instruments"]
        assert p["strong"][f"axis{k}"] == (F >= 10)


@need_point
def test_primary_test_follows_rule():
    f = v2.OUT / "primary_test.json"
    if not f.exists():
        pytest.skip("not scored")
    t = json.loads(f.read_text())
    p = json.loads(POINT.read_text())
    strong = [k for k in (1, 2) if p["strong"][f"axis{k}"]]
    assert t["strong_axes"] == strong
    if not strong:
        assert t["verdict"].startswith("NOT TESTABLE")
    else:
        assert t["df"] == 8 * len(strong) and (t["verdict"].startswith("REJECT") == (t["p"] < 0.05))


def test_guard_records():
    if not reg.MARKER.exists():
        pytest.skip("nothing scored")
    done = json.loads(reg.MARKER.read_text())
    assert set(done) <= set(reg.TESTS)
    for name in done:
        with pytest.raises(RuntimeError):
            reg.score_once(name, lambda: {})


def test_event_study_evidence_rule():
    f = v2.OUT / "event_study.json"
    if not f.exists():
        pytest.skip("not scored")
    r = json.loads(f.read_text())
    for k, v in r["vs_placebo"].items():
        assert v["evidence"] == (v["estimate"] < v["placebo_p2_5"] or v["estimate"] > v["placebo_p97_5"])
    pl = pd.read_csv(v2.OUT / "placebo_distribution.csv")
    assert pl.groupby("y").size().eq(v2.N_PLACEBO).all()


def test_bootstrap_complete():
    n = len(list(v2.BOOT.glob("boot_*.json"))) if v2.BOOT.exists() else 0
    if n == 0:
        pytest.skip("bootstrap not run")
    assert n == v2.N_BOOT


def test_names_utf8():
    for p in list(v2.OUT.glob("*.csv")):
        t = p.read_text(encoding="utf-8")
        assert not MOJIBAKE.search(t), p
    ev = v2.OUT / "manager_events.csv"
    if ev.exists():
        assert "Nuno Espírito Santo" in ev.read_text(encoding="utf-8")


def test_frozen_unchanged():
    import pv_v11 as pv
    prior = json.loads((v2.OUT / "prior_file_hashes.json").read_text())
    assert [f for f, h in prior.items() if pv.sha_file(ROOT / f) != h] == []


def test_output_hashes():
    f = v2.OUT / "output_hashes.json"
    if not f.exists():
        pytest.skip("not hashed")
    import pv_v11 as pv
    rec = json.loads(f.read_text())["files"]
    assert [p for p, h in rec.items() if pv.sha_file(ROOT / p) != h] == []
