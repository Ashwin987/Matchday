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


def test_never_overwritten():
    if not reg.CFG.exists():
        pytest.skip("not written")
    with pytest.raises(SystemExit):
        reg.write()
