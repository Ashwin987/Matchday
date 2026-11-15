"""Keep saved match pages in one folder per season: data/raw/manual/<YYYY-YY>/.

  python src/organize_seasons.py --plan     scan, validate, write data/raw/_move_plan.csv
  python src/organize_seasons.py --move     re-scan, validate, move, verify (re-hash), log
  python src/organize_seasons.py --aside PATH --to {duplicates,unreadable,superseded} --reason TEXT [--related PATH]

The season is read from the page itself: the <title> ("... - Premier League 2025/2026 Live"),
confirmed by the season link ("/Regions/../Seasons/<id>/..." with text "Premier League - 2025/2026").
The season move only runs if every file has a readable, consistent season and no two files share
a match_id or a content hash. Files are moved (os.replace), never copied or deleted. Every move is
appended to data/raw/_move_log.csv with its reason.

data/raw/_index.csv caches path, size, modified time, hash, season and match_id per file, so a file
whose size and modified time are unchanged is not read again. src/batch.py calls intake() to file
any new page placed directly in data/raw/manual/.
"""
import argparse
import csv
import hashlib
import os
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANUAL = ROOT / "data" / "raw" / "manual"
SEASON_DIR = re.compile(r"^\d{4}-\d{2}$")
PLAN_COLS = ["current_path", "match_id", "season", "season_id", "title_season", "link_season",
             "hash", "target_path", "problem"]
LOG_COLS = ["logged_at", "action", "from_path", "to_path", "match_id", "season", "hash", "related_path", "reason"]
INDEX_COLS = ["path", "size", "mtime_ns", "hash", "match_id", "title_season", "link_season", "season_id"]


def raw_dir(manual: Path) -> Path:
    return manual.parent


def season_folder(season: str) -> str:
    """'2025/2026' -> '2025-26'."""
    a, b = season.split("/")
    return f"{a}-{b[-2:]}"


def rel(p: Path) -> str:
    try:
        return p.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return p.resolve().as_posix()


def _abs(s: str) -> Path:
    p = Path(s)
    return p if p.is_absolute() else ROOT / p


def read_page_facts(path: Path) -> dict:
    raw = path.read_bytes()
    text = raw.decode("utf-8", errors="replace")
    title = re.search(r"<title>\s*(.*?)\s*</title>", text, re.S)
    title_season = None
    if title:
        m = re.search(r"(\d{4}/\d{4})", title.group(1))
        title_season = m.group(1) if m else None
    link = re.search(r'href="/Regions/\d+/Tournaments/\d+/Seasons/(\d+)[^"]*"[^>]*>\s*([^<]*?)\s*</a>', text)
    link_season, season_id = None, None
    if link:
        season_id = int(link.group(1))
        m = re.search(r"(\d{4}/\d{4})", link.group(2))
        link_season = m.group(1) if m else None
    mid = re.search(r"matchId\s*:\s*(\d+)", text) or re.search(r'rel="canonical"[^>]+/matches/(\d+)/', text)
    return {"match_id": int(mid.group(1)) if mid else None, "title_season": title_season,
            "link_season": link_season, "season_id": season_id,
            "hash": hashlib.sha256(raw).hexdigest()}


def facts_problem(f: dict) -> str:
    problem = []
    if f["match_id"] is None:
        problem.append("no match id")
    if f["title_season"] is None:
        problem.append("no season in <title>")
    if f["link_season"] is None:
        problem.append("no season link")
    if f["title_season"] and f["link_season"] and f["title_season"] != f["link_season"]:
        problem.append(f"title season {f['title_season']} != link season {f['link_season']}")
    return "; ".join(problem)


class Index:
    """Cached page facts keyed by path; reused while size and modified time are unchanged."""

    def __init__(self, path: Path):
        self.path, self.rows = path, {}
        if path.exists():
            with path.open(encoding="utf-8") as fh:
                for r in csv.DictReader(fh):
                    self.rows[r["path"]] = r
        self.reads = 0

    def facts(self, p: Path) -> dict:
        st = p.stat()
        r = self.rows.get(rel(p))
        if r and int(r["size"]) == st.st_size and int(r["mtime_ns"]) == st.st_mtime_ns:
            return {"match_id": int(r["match_id"]) if r["match_id"] else None,
                    "title_season": r["title_season"] or None, "link_season": r["link_season"] or None,
                    "season_id": int(r["season_id"]) if r["season_id"] else None, "hash": r["hash"]}
        f = read_page_facts(p)
        self.reads += 1
        self.rows[rel(p)] = {"path": rel(p), "size": st.st_size, "mtime_ns": st.st_mtime_ns,
                             **{k: ("" if f[k] is None else f[k]) for k in INDEX_COLS[3:]}}
        return f

    def moved(self, old: Path, new: Path) -> None:
        r = self.rows.pop(rel(old), None)
        if r is not None:  # os.replace keeps size and modified time, so the entry stays valid
            r["path"] = rel(new)
            self.rows[rel(new)] = r

    def save(self) -> None:
        live = {k: v for k, v in self.rows.items() if _abs(k).exists()}
        write_csv(self.path, sorted(live.values(), key=lambda r: r["path"]), INDEX_COLS)


def write_csv(path: Path, rows: list[dict], cols: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def append_log(log_path: Path, rows: list[dict]) -> None:
    new = not log_path.exists()
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=LOG_COLS, extrasaction="ignore")
        if new:
            w.writeheader()
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        for r in rows:
            w.writerow({"logged_at": now, **r})


def read_log(log_path: Path) -> list[dict]:
    if not log_path.exists():
        return []
    with log_path.open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def move(src: Path, dst: Path, index: Index) -> None:
    if dst.exists():
        raise FileExistsError(f"{rel(dst)} already exists; not overwriting")
    dst.parent.mkdir(parents=True, exist_ok=True)
    os.replace(src, dst)  # a move on the same volume; never a copy or delete
    index.moved(src, dst)


def set_aside(src: Path, kind: str, reason: str, index: Index, log_path: Path,
              related: str = "", manual: Path = MANUAL) -> Path:
    """Move a page to data/raw/_duplicates/ or data/raw/_unreadable/ and log why."""
    f = index.facts(src)
    dst = raw_dir(manual) / f"_{kind}" / src.name
    move(src, dst, index)
    append_log(log_path, [{"action": f"moved to _{kind}", "from_path": rel(src), "to_path": rel(dst),
                           "match_id": f["match_id"] or "", "season": f["title_season"] or "",
                           "hash": f["hash"], "related_path": related, "reason": reason}])
    return dst


# --------------------------------------------------------------------------- season move
def build_plan(manual: Path, index: Index) -> list[dict]:
    rows = []
    for p in sorted(x for x in manual.rglob("*") if x.is_file()):
        f = index.facts(p)
        problem = facts_problem(f)
        season = f["title_season"] if not problem else None
        target = manual / season_folder(season) / p.name if season else None
        rows.append({"current_path": rel(p), "match_id": f["match_id"], "season": season,
                     "season_id": f["season_id"], "title_season": f["title_season"],
                     "link_season": f["link_season"], "hash": f["hash"],
                     "target_path": rel(target) if target else None, "problem": problem})

    def add(r, msg):
        r["problem"] = (r["problem"] + "; " if r["problem"] else "") + msg

    ids = {}
    for r in rows:
        if r["season"]:
            ids.setdefault(r["season"], set()).add(r["season_id"])
    for r in rows:
        if r["season"] and len(ids[r["season"]]) > 1:
            add(r, f"season {r['season']} has several season ids")
    for col, label in (("match_id", "duplicate match_id"), ("hash", "duplicate content hash")):
        counts = Counter(r[col] for r in rows if r[col] is not None)
        for r in rows:
            if r[col] is not None and counts[r[col]] > 1:
                add(r, label)
    targets = Counter(r["target_path"] for r in rows if r["target_path"])
    for r in rows:
        if r["target_path"] and targets[r["target_path"]] > 1:
            add(r, "two files map to the same target")
        if r["target_path"] and r["target_path"] != r["current_path"] and _abs(r["target_path"]).exists():
            add(r, "target already exists")
    return rows


class PlanRefused(RuntimeError):
    pass


def execute(rows: list[dict], index: Index, log_path: Path) -> list[dict]:
    """Move every file per the plan. Refuses (moves nothing) if any row has a problem."""
    bad = [r for r in rows if r["problem"]]
    if bad:
        raise PlanRefused(f"{len(bad)} files have problems; nothing moved: "
                          + "; ".join(f"{r['current_path']} ({r['problem']})" for r in bad[:5]))
    done = []
    for r in rows:
        src, dst = _abs(r["current_path"]), _abs(r["target_path"])
        if src == dst:
            continue
        move(src, dst, index)
        done.append({"action": "moved to season folder", "from_path": r["current_path"], "to_path": r["target_path"],
                     "match_id": r["match_id"], "season": r["season"], "hash": r["hash"],
                     "reason": f"season {r['season']} from <title>, confirmed by season link id {r['season_id']}"})
    append_log(log_path, done)
    return done


def verify(before: list[dict], manual: Path) -> dict:
    """Re-hash every file after the move (no cache) and check folders against each page's season."""
    after = [p for p in manual.rglob("*") if p.is_file()]
    facts = {p: read_page_facts(p) for p in after}
    misplaced = [rel(p) for p, f in facts.items()
                 if not f["title_season"] or p.parent.name != season_folder(f["title_season"])]
    return {"files_before": len(before), "files_after": len(after),
            "hashes_equal": Counter(r["hash"] for r in before) == Counter(f["hash"] for f in facts.values()),
            "misplaced": misplaced}


# --------------------------------------------------------------------------- intake of new pages
def intake(manual: Path = MANUAL, index: Index | None = None) -> list[dict]:
    """File pages placed directly in manual/ into their season folder.

    Unreadable season or match id -> data/raw/_unreadable/; same content hash as a page already filed
    (or a file-name clash) -> data/raw/_duplicates/. Every move is logged; nothing is skipped silently.
    """
    index = index or Index(raw_dir(manual) / "_index.csv")
    log_path = raw_dir(manual) / "_move_log.csv"
    filed = {}
    for p in sorted(x for x in manual.rglob("*") if x.is_file() and SEASON_DIR.match(x.parent.name)):
        f = index.facts(p)
        filed.setdefault(("hash", f["hash"]), p)
        filed.setdefault(("match", f["match_id"]), p)
    moves = []
    for p in sorted(x for x in manual.iterdir() if x.is_file()):
        f = index.facts(p)
        problem = facts_problem(f)
        if problem:
            dst = set_aside(p, "unreadable", f"new page: {problem}", index, log_path, manual=manual)
            moves.append({"path": dst, "status": "unreadable", "reason": problem})
            continue
        # Only identical content (or a file-name clash) is set aside here. A page for an already-filed
        # match with different content is filed; the batch's duplicate detection then decides, and it
        # only counts pages that parse, so a broken copy never hides a good one.
        twin = filed.get(("hash", f["hash"]))
        target = manual / season_folder(f["title_season"]) / p.name
        if twin is not None or target.exists():
            why = "same content hash" if twin is not None else "a file with this name is already in the season folder"
            twin = twin or target
            dst = set_aside(p, "duplicates", f"new page: {why} as {rel(twin)}", index, log_path,
                            related=rel(twin), manual=manual)
            moves.append({"path": dst, "status": "duplicate", "reason": why, "related": rel(twin)})
            continue
        move(p, target, index)
        append_log(log_path, [{"action": "filed new page", "from_path": rel(p), "to_path": rel(target),
                               "match_id": f["match_id"], "season": f["title_season"], "hash": f["hash"],
                               "reason": f"season {f['title_season']} from <title> and season link"}])
        filed[("hash", f["hash"])] = filed[("match", f["match_id"])] = target
        moves.append({"path": target, "status": "filed"})
    index.save()
    return moves


def main() -> int:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--plan", action="store_true")
    g.add_argument("--move", action="store_true")
    g.add_argument("--aside")
    ap.add_argument("--to", choices=["duplicates", "unreadable", "superseded"])
    ap.add_argument("--reason", default="")
    ap.add_argument("--related", default="")
    args = ap.parse_args()
    raw = raw_dir(MANUAL)
    index, log_path = Index(raw / "_index.csv"), raw / "_move_log.csv"
    if args.aside:
        dst = set_aside(_abs(args.aside), args.to, args.reason, index, log_path, related=args.related)
        index.save()
        print(f"moved {args.aside} -> {rel(dst)}")
        return 0
    rows = build_plan(MANUAL, index)
    index.save()
    write_csv(raw / "_move_plan.csv", rows, PLAN_COLS)
    bad = [r for r in rows if r["problem"]]
    print(f"{len(rows)} files ({index.reads} read, rest from the index); by season: "
          f"{dict(Counter(r['season'] for r in rows))}; problems: {len(bad)}")
    for r in bad:
        print("  PROBLEM", r["current_path"], "|", r["problem"])
    if args.plan:
        return 1 if bad else 0
    try:
        done = execute(rows, index, log_path)
    except PlanRefused as e:
        print("REFUSED:", e)
        return 1
    index.save()
    v = verify(rows, MANUAL)
    append_log(log_path, [{"action": "verify season move",
                           "reason": f"files before {v['files_before']}, after {v['files_after']}; "
                                     f"hash multiset equal: {v['hashes_equal']}; files outside their season "
                                     f"folder: {len(v['misplaced'])}"}])
    print(f"moved {len(done)}; verify: {v['files_before']} -> {v['files_after']} files, "
          f"hashes equal: {v['hashes_equal']}, misplaced: {v['misplaced'] or 0}")
    return 0 if v["hashes_equal"] and v["files_before"] == v["files_after"] and not v["misplaced"] else 2


if __name__ == "__main__":
    sys.exit(main())
