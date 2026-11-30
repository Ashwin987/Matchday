"""System fit v3 pre-registration: hash, one-time guard, and the confirmatory gate (refuses rounds 1-10 / below threshold)."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import system_fit_v3_prereg as reg  # noqa: E402

need = pytest.mark.skipif(not reg.CFG.exists(), reason="v3 registration not written")


@need
def test_registration_hash():
    body = json.loads(reg.CFG.read_text(encoding="utf-8"))
    assert reg.verify() == body["settings_sha256"]
    r = body["registration"]
    v2 = json.loads((ROOT / "config" / "system_fit_v2_preregistration.json").read_text(encoding="utf-8"))
    assert r["inputs_frozen"]["v2_registration_sha256"] == v2["settings_sha256"]
    assert r["label_for_results"] == "pre-registered, previously used sample"
    assert "NOT fresh" in r["honesty_statement"]


@need
def test_guard_once(tmp_path):
    m = tmp_path / "scored.json"
    before = reg.MARKER.read_bytes() if reg.MARKER.exists() else None
    assert reg.score_once("H_A_primary", lambda: {"ok": 1}, m) == {"ok": 1}
    with pytest.raises(RuntimeError):
        reg.score_once("H_A_primary", lambda: {}, m)
    with pytest.raises(ValueError):
        reg.score_once("other", lambda: {}, m)
    assert (reg.MARKER.read_bytes() if reg.MARKER.exists() else None) == before


@pytest.mark.parametrize("max_round,n", [(10, 100), (None, 100), (5, 0), (11, 29), (38, 0)])
def test_confirmatory_gate_refuses(max_round, n, tmp_path):
    with pytest.raises(RuntimeError):
        reg.confirmatory_gate(max_round, n)
    m = tmp_path / "scored.json"
    with pytest.raises(RuntimeError):
        reg.confirmatory(max_round, n, lambda t: {}, m)
    assert not m.exists()


def test_confirmatory_gate_opens_at_threshold():
    reg.confirmatory_gate(11, 30)


def test_amendment_2():
    body = json.loads(reg.CFG.read_text(encoding="utf-8"))
    if "amendment_2" not in body:
        pytest.skip("amendment 2 not written")
    assert reg.verify() == "7f066c47f8b207ea8d8c5092b6f88bb62723688c716116da4f3efd2d4f57313d"
    assert reg.verify_amendment_2() == body["amendment_2_sha256"]
    a = body["amendment_2"]
    assert "NOT from looking at mover outcomes" in a["honesty_statement"]
    assert a["H_D_competition_for_the_ball"]["seed"] == 20294 and a["H_E_age"]["seed"] == 20295
    assert {"H_D_confirmatory", "H_E_confirmatory"} <= set(reg.CONFIRMATORY_TESTS)
    with pytest.raises(SystemExit):
        reg.write_amendment_2("x")
    done = json.loads(reg.MARKER.read_text(encoding="utf-8")) if reg.MARKER.exists() else {}
    assert not set(done) & set(reg.CONFIRMATORY_TESTS)          # nothing confirmatory has run


def test_amendment_3():
    body = json.loads(reg.CFG.read_text(encoding="utf-8"))
    if "amendment_3" not in body:
        pytest.skip("amendment 3 not written")
    assert reg.verify_amendment_3() == body["amendment_3_sha256"]
    reg.verify_amendment_2()
    a = body["amendment_3"]
    assert [a[k]["seed"] for k in ("H_A2_new_team_vs_league_template", "H_B2_relative_mismatch", "H_C_unusualness")] == \
        [20291, 20292, 20293]
    assert "9027c8f" in a["motivation"]
    assert {"H_A2_confirmatory", "H_B2_confirmatory", "H_C_confirmatory"} <= set(reg.CONFIRMATORY_TESTS)
    with pytest.raises(SystemExit):
        reg.write_amendment_3()


def test_no_late_matches_analysed():
    sys.path.insert(0, str(ROOT / "src"))
    import roles as rl
    a = rl.allowed_matches()
    assert rl.MAX_ROUND_2026 == 10 and (a.season == "2026-27").sum() == 100


def test_never_overwritten():
    if not reg.CFG.exists():
        pytest.skip("not written")
    with pytest.raises(SystemExit):
        reg.write()
