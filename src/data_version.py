"""Write data_version.txt at the repo root: an exact, committed record of the data a result was built from.

  python src/data_version.py --version pl-2024-27-v1 [--backup none]   write a new version (first time / new data)
  python src/data_version.py                                          regenerate the current version
  python src/data_version.py --check                                  verify only; writes nothing

Regenerating (and --check) fails if data/clean/manifest.csv no longer has the SHA-256 recorded in
data_version.txt: changed data needs a new version id, given with --version. The file records the
version id, date, backup, matches per season (passing / quarantined / error), total events, the
manifest SHA-256, the SHA-256 of the sorted list of raw page hashes, the code (git HEAD and the git
tree hashes of src/ and tests/ in the working tree) and the QA summary per season.
"""
import argparse
import hashlib
import os
import subprocess
import sys
import tempfile
from datetime import date
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from organize_seasons import MANUAL, SEASON_DIR, Index  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FILE = ROOT / "data_version.txt"
CLEAN = ROOT / "data" / "clean"
CHECKS = ROOT / "data" / "checks"
STATUSES = ("PASS", "INFO", "WARN", "FAIL")


class VersionMismatch(RuntimeError):
    pass


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def raw_hashes(manual: Path = MANUAL) -> list[str]:
    """Content hash of every page in a season folder (cached in data/raw/_index.csv while unchanged)."""
    index = Index(manual.parent / "_index.csv")
    files = sorted(p for p in manual.rglob("*") if p.is_file() and SEASON_DIR.match(p.parent.name))
    hashes = sorted(index.facts(p)["hash"] for p in files)
    index.save()
    return hashes


def _git(*args, env=None) -> str:
    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True,
                              env=env).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return ""


def code_state() -> dict:
    """git HEAD (or none) and the tree hashes of src/ and tests/ as they are in the working tree.

    The tree hashes are built in a temporary index, so the real index is not touched. They equal
    `git rev-parse <commit>:src` for a commit of this working tree, so the record can be checked."""
    head = _git("rev-parse", "--verify", "-q", "HEAD") or "none (no commit yet)"
    with tempfile.TemporaryDirectory() as tmp:
        env = {**os.environ, "GIT_INDEX_FILE": str(Path(tmp) / "index")}
        _git("add", "src", "tests", env=env)
        trees = {d: _git("write-tree", f"--prefix={d}/", env=env) or "unknown" for d in ("src", "tests")}
    dirty = bool(_git("status", "--porcelain", "--", "src", "tests"))
    return {"head": head, "src_tree": trees["src"], "tests_tree": trees["tests"], "dirty": dirty}


def read_recorded(path: Path = FILE) -> dict:
    out = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if ":" in line and not line.startswith((" ", "#")):
                k, v = line.split(":", 1)
                out[k.strip()] = v.strip()
    return out


def check(path: Path = FILE, manifest: Path = CLEAN / "manifest.csv") -> str:
    """Raise VersionMismatch if the manifest's SHA-256 differs from the recorded one; return it otherwise."""
    rec = read_recorded(path)
    if "manifest_sha256" not in rec:
        raise VersionMismatch(f"{path.name} has no manifest_sha256; write a version with --version")
    now = sha256_file(manifest)
    if now != rec["manifest_sha256"]:
        raise VersionMismatch(f"data/clean/manifest.csv changed since {rec.get('version')}: recorded "
                              f"{rec['manifest_sha256']}, now {now}. Write a new version with --version.")
    return now


def render(version: str, backup: str, manifest: Path = CLEAN / "manifest.csv") -> str:
    man = pd.read_csv(manifest)
    seasons = sorted(man.season_folder.dropna().unique())
    raw = raw_hashes()
    code = code_state()
    events = pq.ParquetFile(CLEAN / "events_all.parquet").metadata.num_rows
    lines = [
        "# Data version record. Regenerate with: python src/data_version.py (fails if the manifest changed).",
        f"version: {version}",
        f"date: {date.today().isoformat()}",
        f"backup: {backup}",
        "matches (passing / quarantined / error):",
    ]
    for s in seasons:
        m = man[man.season_folder == s]
        lines.append(f"  {s}: {(m.status == 'pass').sum()} / {(m.status == 'quarantine').sum()} / {(m.status == 'error').sum()}")
    lines += [
        f"matches_passing_total: {(man.status == 'pass').sum()}",
        f"pages_set_aside: {', '.join(f'{k} {v}' for k, v in man[man.season_folder.isna()].status.value_counts().sort_index().items()) or 'none'}",
        f"total_events: {events}",
        f"manifest_sha256: {sha256_file(manifest)}",
        f"raw_files: {len(raw)}",
        f"raw_hashes_sha256: {hashlib.sha256(chr(10).join(raw).encode()).hexdigest()}",
        f"code_git_head: {code['head']}",
        f"code_src_tree: {code['src_tree']}",
        f"code_tests_tree: {code['tests_tree']}",
        f"code_uncommitted_changes: {'yes' if code['dirty'] else 'no'}",
        "qa_summary (PASS / INFO / WARN / FAIL):",
    ]
    qa = pd.read_csv(CHECKS / "qa_summary.csv")
    for s, g in qa.groupby("season", sort=True):
        n = g.status.value_counts()
        lines.append(f"  {s}: " + " / ".join(str(int(n.get(k, 0))) for k in STATUSES))
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", help="new version id (required the first time, and when the data changed)")
    ap.add_argument("--backup", help="backup location, or 'none'")
    ap.add_argument("--check", action="store_true", help="verify the manifest hash only")
    args = ap.parse_args()
    rec = read_recorded()
    try:
        if args.check:
            print(f"OK: manifest matches {rec.get('version')} ({check()})")
            return 0
        if not args.version:
            check()  # regenerating the same version: the data must not have changed
    except VersionMismatch as e:
        print(f"FAIL: {e}", file=sys.stderr)
        return 1
    version = args.version or rec["version"]
    backup = args.backup or rec.get("backup") or "none"
    FILE.write_text(render(version, backup), encoding="utf-8", newline="\n")
    print(FILE.read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
