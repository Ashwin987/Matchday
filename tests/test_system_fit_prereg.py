"""System-fit pre-registration: the file matches its hash and the one-time guard refuses a second scoring.
Nothing is fitted; the guarded `run` is a stub."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import system_fit_guard as guard  # noqa: E402
import system_fit_prereg as reg  # noqa: E402

need = pytest.mark.skipif(not reg.CFG.exists(), reason="registration not written")


@need
def test_registration_hash_matches():
    body = json.loads(reg.CFG.read_text(encoding="utf-8"))
    assert reg.verify() == body["settings_sha256"]
    r = body["registration"]
    assert r["inputs_frozen"]["roles-v1"]["settings_sha256"] == reg.ROLES_SHA
    frozen = json.loads((ROOT / "data" / "model" / "pv_v1_1" / "frozen_hashes.json").read_text(encoding="utf-8"))
    assert r["inputs_frozen"]["pv-v1.1"]["frozen_hashes_manifest_sha256"] == frozen["manifest_sha256"]
    assert r["mover_test"]["counts_at_registration"]["pooled"] == 57


@need
def test_guard_scores_once(tmp_path):
    marker = tmp_path / "scored.json"
    real_before = reg.MARKER.read_bytes() if reg.MARKER.exists() else None
    calls = []
    assert guard.score_test_once("mover_test", lambda: calls.append(1) or {"ok": 1}, marker) == {"ok": 1}
    with pytest.raises(RuntimeError):
        guard.score_test_once("mover_test", lambda: calls.append(1), marker)
    with pytest.raises(ValueError):
        guard.score_test_once("other", lambda: None, marker)
    real_after = reg.MARKER.read_bytes() if reg.MARKER.exists() else None
    assert calls == [1] and real_after == real_before          # the real marker is never touched by this test


def test_write_never_overwrites():
    if not reg.CFG.exists():
        pytest.skip("registration not written")
    with pytest.raises(SystemExit):
        reg.write()
