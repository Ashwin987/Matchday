"""Parse and verify every saved match page in data/raw/manual/<season>/.

Steps:
  - intake: any page placed directly in data/raw/manual/ is filed into its season folder
    (src/organize_seasons.py); unreadable pages go to data/raw/_unreadable/, duplicates to
    data/raw/_duplicates/, each with a line in data/raw/_move_log.csv;
  - each page in a season folder is skipped if its content hash already has a manifest row
    (moving a file does not change its hash, so nothing is re-parsed); --force re-parses;
  - otherwise extract matchCentreData, parse, and compare events-derived counts with the page's
    own stats block per team and per player (src/verify.py):
      no mismatches -> data/clean/matches/<season>/<match_id>/, status "pass"
      any mismatch  -> data/clean/quarantine/<season>/<match_id>/, status "quarantine"
  - a second page with an already-seen match_id -> status "duplicate", not written;
  - any failure (truncated file, no matchCentreData, bad JSON) -> status "error"; the batch carries on;
  - pages set aside in _duplicates/, _unreadable/ and _superseded/ (a bad save replaced by a good one) are
    listed with status "duplicate" / "unreadable" / "superseded"
    and the reason from the move log, so nothing is skipped silently.
Outputs are never deleted. manifest.csv is the source of truth for which folder is current.
"""
import argparse
import os
import re
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from extract import KEY, MANUAL, ROOT, extract_object, page_meta, read_text  # noqa: E402
from organize_seasons import SEASON_DIR, Index, intake, read_log, season_folder  # noqa: E402
from parse import CLEAN, parse_match  # noqa: E402
from verify import compare  # noqa: E402

MANIFEST_COLS = ["match_id", "season", "season_folder", "date", "home", "away", "score", "competition",
                 "source_file", "content_hash", "n_events", "status", "n_mismatches", "duplicate_of",
                 "error", "output_dir", "parsed_at"]


def match_id_of(text: str, path: Path) -> int:
    for pat in (r"matchId\s*:\s*(\d+)", r'rel="canonical"[^>]+/matches/(\d+)/'):
        m = re.search(pat, text)
        if m:
            return int(m.group(1))
    m = re.search(r"(\d{5,})", path.stem)
    if m:
        return int(m.group(1))
    raise ValueError("no match id in page or file name")


def _rel(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def _abs(s: str) -> Path:
    p = Path(s)
    return p if p.is_absolute() else ROOT / p


def output_dir(out_dir: Path, status: str, sfolder: str, mid: int) -> Path:
    return out_dir / ("matches" if status == "pass" else "quarantine") / sfolder / str(mid)


def process_file(path: Path, out_dir: Path, seen: dict[int, str], parsed_at: str, h: str) -> dict:
    src = _rel(path)
    row = {c: None for c in MANIFEST_COLS}
    row.update(source_file=src, content_hash=h, parsed_at=parsed_at, season_folder=path.parent.name)
    try:
        text = read_text(path)
        if KEY not in text:
            raise ValueError(f"{KEY} not found")
        d = extract_object(text)
        mid = match_id_of(text, path)
        meta = page_meta(text)
        row.update(match_id=mid, date=d.get("startDate"), home=d["home"]["name"],
                   away=d["away"]["name"], score=d.get("ftScore") or d.get("score"),
                   competition=meta["competition"], season=meta["season"],
                   season_folder=season_folder(meta["season"]) if meta["season"] else path.parent.name,
                   n_events=len(d["events"]))
        if mid in seen:
            row.update(status="duplicate", duplicate_of=seen[mid])
            return row
        tables = parse_match(d, mid, meta, src, parsed_at)
        report = compare(d, tables["events"])
        mism = report[~report.ok]
        status = "pass" if mism.empty else "quarantine"
        dest = output_dir(out_dir, status, row["season_folder"], mid)
        dest.mkdir(parents=True, exist_ok=True)
        for name, df in tables.items():
            df.to_parquet(dest / f"{name}.parquet", index=False)
        report.to_csv(dest / "verification.csv", index=False)
        mism.to_csv(dest / "mismatches.csv", index=False)
        seen[mid] = src
        row.update(status=status, n_mismatches=len(mism), output_dir=_rel(dest))
    except Exception as e:  # one bad file must never stop the batch
        row.update(status="error", error=f"{type(e).__name__}: {e}")
        traceback.print_exc(limit=1, file=sys.stderr)
    return row


def reuse(old: dict, path: Path, out_dir: Path) -> dict | None:
    """Carry an unchanged page's manifest row over to its current path.

    Outputs written before season folders existed (matches/<id>/) are moved to
    matches/<season>/<id>/. Returns None if the outputs cannot be found (then re-parse)."""
    row = {c: (old.get(c) if old.get(c) not in ("", None) else None) for c in MANIFEST_COLS}
    row["source_file"] = _rel(path)
    if row["status"] not in ("pass", "quarantine"):
        return row
    mid, sfolder = int(row["match_id"]), path.parent.name
    want = output_dir(out_dir, row["status"], sfolder, mid)
    if not want.exists():
        legacy = out_dir / ("matches" if row["status"] == "pass" else "quarantine") / str(mid)
        if not legacy.exists():
            return None
        want.parent.mkdir(parents=True, exist_ok=True)
        os.replace(legacy, want)  # move, not copy
    row.update(season_folder=sfolder, output_dir=_rel(want))
    return row


def set_aside_rows(input_dir: Path, index: Index) -> list[dict]:
    """Manifest rows for pages in data/raw/_duplicates/ and _unreadable/, with the logged reason."""
    raw = input_dir.parent
    entries = read_log(raw / "_move_log.csv")
    log = {r["to_path"]: r for r in entries}
    moved_to = {r["from_path"]: r["to_path"] for r in entries if r.get("from_path") and r.get("to_path")}

    def current(path: str) -> str:
        """Follow a path through later moves in the log (e.g. manual/<id>.html -> manual/<season>/<id>.html)."""
        seen = set()
        while path in moved_to and path not in seen:
            seen.add(path)
            path = moved_to[path]
        return path

    rows = []
    for kind, status in (("_duplicates", "duplicate"), ("_unreadable", "unreadable"), ("_superseded", "superseded")):
        d = raw / kind
        if not d.exists():
            continue
        for p in sorted(x for x in d.iterdir() if x.is_file()):
            f, entry = index.facts(p), log.get(_rel(p), {})
            row = {c: None for c in MANIFEST_COLS}
            row.update(match_id=f["match_id"], season=f["title_season"], source_file=_rel(p),
                       content_hash=f["hash"], status=status,
                       duplicate_of=current(entry["related_path"]) if entry.get("related_path") else None,
                       error=entry.get("reason") or f"in {kind}/ (no log entry)")
            rows.append(row)
    return rows


def run_batch(input_dir: Path = MANUAL, out_dir: Path = CLEAN, force: bool = False) -> pd.DataFrame:
    out_dir.mkdir(parents=True, exist_ok=True)
    index = Index(input_dir.parent / "_index.csv")
    for m in intake(input_dir, index):
        print(f"[intake] {m['status']}: {_rel(m['path'])} {m.get('reason', '')}".rstrip())
    manifest_path = out_dir / "manifest.csv"
    prev = {}
    if manifest_path.exists() and not force:
        old = pd.read_csv(manifest_path, dtype=str, keep_default_na=False)
        prev = {r["content_hash"]: r for r in old.to_dict("records")
                if r["status"] in ("pass", "quarantine", "error")}
    parsed_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    seen: dict[int, str] = {}
    rows = []
    files = sorted(p for p in input_dir.rglob("*") if p.is_file() and SEASON_DIR.match(p.parent.name))
    for path in files:
        h = index.facts(path)["hash"]
        old = prev.get(h)
        row = reuse(old, path, out_dir) if old else None
        if row is not None and (row["match_id"] is None or int(row["match_id"]) not in seen):
            if row["match_id"] is not None and row["status"] != "error":
                seen[int(row["match_id"])] = row["source_file"]
            rows.append(row)
            continue
        row = process_file(path, out_dir, seen, parsed_at, h)
        print(f"[{row['status']}] {path.parent.name}/{path.name} match={row['match_id']} "
              f"mismatches={row['n_mismatches']} {row['error'] or ''}".rstrip())
        rows.append(row)
    rows += set_aside_rows(input_dir, index)
    index.save()
    manifest = pd.DataFrame(rows, columns=MANIFEST_COLS)
    manifest.to_csv(manifest_path, index=False)
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="re-parse files even if unchanged")
    args = ap.parse_args()
    m = run_batch(force=args.force)
    print(m.groupby(["season", "status"], dropna=False).size().to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
