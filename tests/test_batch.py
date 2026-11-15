"""Batch pipeline tests: graceful failure, quarantine, duplicates, idempotency, season folders.

Each test works on copies of the saved 1983850 page in pytest's tmp_path; the
real data/clean/ is never touched.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from batch import run_batch  # noqa: E402
from extract import find_page, object_span, read_text  # noqa: E402

SRC = find_page(1983850)


def _dirs(tmp_path):
    inp, out = tmp_path / "raw" / "manual", tmp_path / "out"
    inp.mkdir(parents=True)
    return inp, out


def test_truncated_file_fails_gracefully(tmp_path):
    inp, out = _dirs(tmp_path)
    text = read_text(SRC)
    start, end = object_span(text)
    (inp / "a_truncated.html").write_text(text[: start + (end - start) // 2], encoding="utf-8")
    (inp / "b_good.html").write_text(text, encoding="utf-8")
    (inp / "c_notes.txt").write_text("not a match page", encoding="utf-8")
    m = run_batch(inp, out).set_index("source_file")
    statuses = {Path(k).name: v for k, v in m.status.items()}
    assert statuses == {"a_truncated.html": "error", "b_good.html": "pass", "c_notes.txt": "unreadable"}
    # the unreadable page is moved aside (never silently skipped) and the move is logged
    assert (tmp_path / "raw" / "_unreadable" / "c_notes.txt").exists()
    assert "c_notes.txt" in (tmp_path / "raw" / "_move_log.csv").read_text()
    assert "unbalanced" in m.loc[[k for k in m.index if k.endswith("a_truncated.html")][0], "error"]
    assert (out / "matches" / "2026-27" / "1983850" / "events.parquet").exists()
    assert (inp / "2026-27" / "b_good.html").exists()  # filed into its season folder


def test_altered_count_goes_to_quarantine(tmp_path):
    inp, out = _dirs(tmp_path)
    text = read_text(SRC)
    start, end = object_span(text)
    d = json.loads(text[start:end])
    stats = d["home"]["stats"]["passesTotal"]
    minute = next(iter(stats))
    stats[minute] += 1  # page now claims one more Man Utd pass than the events show
    (inp / "altered.html").write_text(text[:start] + json.dumps(d) + text[end:], encoding="utf-8")
    m = run_batch(inp, out)
    assert m.status.tolist() == ["quarantine"]
    assert int(m.n_mismatches.iloc[0]) == 1
    q = out / "quarantine" / "2026-27" / "1983850"
    assert (q / "mismatches.csv").exists() and (q / "events.parquet").exists()
    assert not (out / "matches" / "2026-27" / "1983850").exists()
    mism = (q / "mismatches.csv").read_text()
    assert "passes" in mism and "Man Utd" in mism

    sys.path.insert(0, str(ROOT / "src"))
    from build_tables import build
    assert build(out)["events_all"].empty  # quarantined match excluded


def test_combined_tables_carry_season(tmp_path):
    inp, out = _dirs(tmp_path)
    (inp / "m.html").write_text(read_text(SRC), encoding="utf-8")
    run_batch(inp, out)
    from build_tables import build
    t = build(out)
    for name in ("events_all", "lineups_all", "formations_all", "matches_all"):
        assert t[name].season.eq("2026/2027").all(), name
        assert t[name].competition.eq("Premier League").all(), name
    assert {"own_goals"} <= set(t["players"].columns) and {"own_goals"} <= set(t["teams"].columns)


def test_duplicate_and_idempotent(tmp_path):
    inp, out = _dirs(tmp_path)
    text = read_text(SRC)
    (inp / "a.html").write_text(text, encoding="utf-8")
    (inp / "b.htm").write_text(text, encoding="utf-8")
    m = run_batch(inp, out)
    assert m.status.tolist() == ["pass", "duplicate"]
    assert m.duplicate_of.iloc[1].endswith("a.html")
    first_parsed = m.parsed_at.iloc[0]
    m2 = run_batch(inp, out)  # unchanged content -> skipped, row carried over
    assert m2.status.tolist() == ["pass", "duplicate"]
    assert m2.parsed_at.iloc[0] == first_parsed


def test_moved_page_is_not_reparsed(tmp_path):
    """Moving a page does not change its hash: the row is carried over with the new path."""
    inp, out = _dirs(tmp_path)
    (inp / "m.html").write_text(read_text(SRC), encoding="utf-8")
    m1 = run_batch(inp, out)
    src = inp / "2026-27" / "m.html"
    dst = inp / "2026-27" / "1983850.html"
    src.replace(dst)
    m2 = run_batch(inp, out)
    assert m2.status.tolist() == ["pass"]
    assert m2.parsed_at.iloc[0] == m1.parsed_at.iloc[0]
    assert m2.source_file.iloc[0].endswith("2026-27/1983850.html")


def test_legacy_output_folder_is_moved_not_reparsed(tmp_path):
    """Outputs written before season folders (matches/<id>/) move to matches/<season>/<id>/."""
    inp, out = _dirs(tmp_path)
    (inp / "m.html").write_text(read_text(SRC), encoding="utf-8")
    m1 = run_batch(inp, out)
    new = out / "matches" / "2026-27" / "1983850"
    legacy = out / "matches" / "1983850"
    new.replace(legacy)
    m2 = run_batch(inp, out)
    assert m2.parsed_at.iloc[0] == m1.parsed_at.iloc[0]
    assert (new / "events.parquet").exists() and not legacy.exists()


def test_move_plan_refuses_when_a_season_cannot_be_read(tmp_path):
    from organize_seasons import Index, PlanRefused, build_plan, execute
    import pytest
    manual = tmp_path / "raw" / "manual"
    manual.mkdir(parents=True)
    (manual / "good.html").write_text(read_text(SRC), encoding="utf-8")
    (manual / "bad.htm").write_text("<html><title>Premier League Scores</title></html>", encoding="utf-8")
    index = Index(tmp_path / "raw" / "_index.csv")
    rows = build_plan(manual, index)
    bad = [r for r in rows if r["problem"]]
    assert len(bad) == 1 and "no season" in bad[0]["problem"]
    with pytest.raises(PlanRefused):
        execute(rows, index, tmp_path / "raw" / "_move_log.csv")
    # nothing moved, including the good page
    assert (manual / "good.html").exists() and (manual / "bad.htm").exists()
    assert not (manual / "2026-27").exists()
    assert not (tmp_path / "raw" / "_move_log.csv").exists()


def test_move_plan_refuses_duplicate_match_ids(tmp_path):
    from organize_seasons import Index, build_plan
    manual = tmp_path / "raw" / "manual"
    manual.mkdir(parents=True)
    text = read_text(SRC)
    (manual / "x.html").write_text(text, encoding="utf-8")
    (manual / "x.htm").write_text(text.replace("<title>", "<title> "), encoding="utf-8")  # same match, new hash
    rows = build_plan(manual, Index(tmp_path / "raw" / "_index.csv"))
    assert all("duplicate match_id" in r["problem"] for r in rows)


def test_set_aside_related_path_follows_later_moves(tmp_path):
    """A duplicate logged against manual/<id>.html points at that page's current season-folder path."""
    from batch import set_aside_rows
    from organize_seasons import Index, append_log, rel
    inp, _ = _dirs(tmp_path)
    raw = inp.parent
    kept = inp / "2026-27" / "x.html"
    kept.parent.mkdir()
    kept.write_text("kept", encoding="utf-8")
    dup = raw / "_duplicates" / "x.htm"
    dup.parent.mkdir()
    dup.write_text("dup", encoding="utf-8")
    flat = (inp / "x.html").resolve().as_posix()
    append_log(raw / "_move_log.csv", [
        {"action": "moved to _duplicates", "from_path": (inp / "x.htm").resolve().as_posix(), "to_path": rel(dup),
         "related_path": flat, "reason": "identical"},
        {"action": "moved to season folder", "from_path": flat, "to_path": rel(kept), "reason": "season"},
    ])
    rows = set_aside_rows(inp, Index(raw / "_index.csv"))
    assert [(r["status"], r["duplicate_of"]) for r in rows] == [("duplicate", rel(kept))]
