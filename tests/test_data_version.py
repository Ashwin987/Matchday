"""data_version.py: the recorded manifest hash must catch any change to the manifest."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from data_version import VersionMismatch, check, read_recorded, sha256_file  # noqa: E402


def _record(tmp_path, manifest):
    rec = tmp_path / "data_version.txt"
    rec.write_text(f"version: test-v1\nmanifest_sha256: {sha256_file(manifest)}\n", encoding="utf-8")
    return rec


def test_unchanged_manifest_passes(tmp_path):
    man = tmp_path / "manifest.csv"
    man.write_text("match_id,status\n1,pass\n", encoding="utf-8")
    rec = _record(tmp_path, man)
    assert check(rec, man) == sha256_file(man)
    assert read_recorded(rec)["version"] == "test-v1"


def test_changed_manifest_is_detected(tmp_path):
    man = tmp_path / "manifest.csv"
    man.write_text("match_id,status\n1,pass\n", encoding="utf-8")
    rec = _record(tmp_path, man)
    man.write_text("match_id,status\n1,quarantine\n", encoding="utf-8")
    with pytest.raises(VersionMismatch, match="changed since test-v1"):
        check(rec, man)


def test_missing_record_is_an_error(tmp_path):
    man = tmp_path / "manifest.csv"
    man.write_text("x\n", encoding="utf-8")
    with pytest.raises(VersionMismatch):
        check(tmp_path / "nope.txt", man)
