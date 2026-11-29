"""System fit v2 pre-registration: the file matches its hash; the guard scores each test once and refuses a re-score."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import system_fit_v2_prereg as reg  # noqa: E402

need = pytest.mark.skipif(not reg.CFG.exists(), reason="v2 registration not written")


@need
def test_registration_hash():
    body = json.loads(reg.CFG.read_text(encoding="utf-8"))
    assert reg.verify() == body["settings_sha256"]
    r = body["registration"]
    v1 = json.loads((ROOT / "config" / "system_fit_preregistration.json").read_text(encoding="utf-8"))
    assert r["inputs_frozen"]["v1_registration_sha256"] == v1["settings_sha256"]
    assert r["inputs_frozen"]["v1_amendment_1_sha256"] == v1["amendment_1_sha256"]
    assert "2026-27" in r["data"] and "no 2026-27 match" in r["data"]


@need
def test_guard_once(tmp_path):
    m = tmp_path / "scored.json"
    before = reg.MARKER.read_bytes() if reg.MARKER.exists() else None
    assert reg.score_once("iv_primary_test", lambda: {"ok": 1}, m) == {"ok": 1}
    with pytest.raises(RuntimeError):
        reg.score_once("iv_primary_test", lambda: {}, m)
    with pytest.raises(ValueError):
        reg.score_once("other", lambda: {}, m)
    assert (reg.MARKER.read_bytes() if reg.MARKER.exists() else None) == before


def test_never_overwritten():
    if not reg.CFG.exists():
        pytest.skip("not written")
    with pytest.raises(SystemExit):
        reg.write()
