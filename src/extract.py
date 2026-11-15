"""Pull the `matchCentreData: {...}` JSON object out of a saved WhoScored page.

No page script is executed: the object is located by brace matching that
skips over string literals, then decoded with json.loads.
"""
import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANUAL = ROOT / "data" / "raw" / "manual"
KEY = "matchCentreData"


class ExtractError(ValueError):
    pass


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def content_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_files() -> list[Path]:
    """Every file under data/raw/manual/ (season folders included, any extension) with the key."""
    return [p for p in sorted(MANUAL.rglob("*")) if p.is_file() and KEY in read_text(p)]


def find_page(match_id: int) -> Path:
    """The saved page for a match: data/raw/manual/<season>/<match_id>.htm[l] (or the old flat layout)."""
    for p in sorted(MANUAL.rglob(f"{match_id}.*")):
        if p.is_file() and p.suffix in (".html", ".htm"):
            return p
    raise FileNotFoundError(f"no saved page for match {match_id} under {MANUAL}")


def find_source() -> Path:
    files = source_files()
    if not files:
        raise FileNotFoundError(f"no file containing {KEY!r} in {MANUAL}")
    return files[0]


def object_span(text: str, key: str = KEY) -> tuple[int, int]:
    """(start, end) of the object literal after `key`; end is exclusive."""
    i = text.find(key)
    if i < 0:
        raise ExtractError(f"{key!r} not found")
    start = text.find("{", i)
    if start < 0:
        raise ExtractError(f"no object after {key!r}")
    depth, in_str, esc, quote = 0, False, False, ""
    for j in range(start, len(text)):
        c = text[j]
        if in_str:
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == quote:
                in_str = False
        elif c in "\"'":
            in_str, quote = True, c
        elif c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return start, j + 1
    raise ExtractError("unbalanced braces (file truncated?)")


def extract_object(text: str, key: str = KEY) -> dict:
    start, end = object_span(text, key)
    try:
        return json.loads(text[start:end])
    except json.JSONDecodeError as e:
        raise ExtractError(f"invalid JSON in {key}: {e}") from e


def page_meta(text: str) -> dict:
    """Competition/season from the page head: <title>, canonical URL, season link."""
    meta = {"competition": None, "season": None, "region_id": None,
            "tournament_id": None, "season_id": None, "canonical_url": None}
    m = re.search(r"<title>\s*(.*?)\s*</title>", text, re.S)
    if m:  # "Home 4-4 Away - Premier League 2026/2027 Live"
        tm = re.search(r" - (.+?) (\d{4}/\d{4})(?: Live)?$", m.group(1).strip())
        if tm:
            meta["competition"], meta["season"] = tm.group(1), tm.group(2)
    m = re.search(r'<link[^>]+rel="canonical"[^>]+href="([^"]+)"', text)
    if m:
        meta["canonical_url"] = m.group(1)
    m = re.search(r"/Regions/(\d+)/Tournaments/(\d+)/Seasons/(\d+)", text)
    if m:
        meta["region_id"], meta["tournament_id"], meta["season_id"] = map(int, m.groups())
    return meta


def load(path: Path | None = None) -> tuple[dict, Path]:
    path = path or find_source()
    return extract_object(read_text(path)), path
