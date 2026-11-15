"""Regression tests for the verification metric definitions in src/verify.py."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from parse import build_events  # noqa: E402
from verify import compare, metric_masks  # noqa: E402

FIXTURE = ROOT / "tests" / "fixtures" / "bernardo_silva_1821376.json"


def test_blocked_cross_is_not_a_clearance():
    """1821376: Bernardo Silva has 3 Clearance events, one tagged BlockedCross; page says 2."""
    d = json.loads(FIXTURE.read_text(encoding="utf-8"))
    ev = build_events(d, 1821376, FIXTURE.name, "test")

    assert (ev.type == "Clearance").sum() == 3
    blocked = ev.qualifiers.map(lambda s: "BlockedCross" in {q["type"] for q in json.loads(s)})
    assert int(blocked.sum()) == 1

    assert int(metric_masks(ev)["clearances"].sum()) == 2

    r = compare(d, ev)
    row = r[(r.level == "player") & (r.player_name == "Bernardo Silva") & (r.metric == "clearances")]
    assert len(row) == 1
    assert int(row.page.iloc[0]) == 2
    assert int(row.parsed.iloc[0]) == 2
    assert bool(row.ok.iloc[0])
