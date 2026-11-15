"""Tests for the verified dribble/aerial metrics and the accepted-issues triage."""
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import accepted_issues  # noqa: E402
from extract import find_page, load  # noqa: E402
from parse import build_events  # noqa: E402
from qa_report import Check, soft_status, triage  # noqa: E402
from verify import STAT_KEY, compare  # noqa: E402


# 1. Dribbles attempted and aerial duels are verified --------------------------------
def test_new_metrics_are_verified():
    assert STAT_KEY["dribbles attempted"] == "dribblesAttempted"
    assert STAT_KEY["aerial duels"] == "aerialsTotal"
    assert STAT_KEY["aerial duels won"] == "aerialsWon"


@pytest.mark.parametrize("mid, team, metric, old_rule_count, page", [
    # Liverpool had 30 TakeOns; 5 are OverRun, which the page does not count.
    (1983560, "Liverpool", "dribbles attempted", 30, 25),
    # Ipswich v Bournemouth: 54 Aerial events each; the page adds 3 aerial fouls each.
    (1983846, "Ipswich", "aerial duels", 54, 57),
    (1983846, "Ipswich", "aerial duels won", 30, 33),
])
def test_dribble_and_aerial_rules_match_page(mid, team, metric, old_rule_count, page):
    d, path = load(find_page(mid))
    ev = build_events(d, mid, path.name, "test")
    r = compare(d, ev)
    row = r[(r.level == "team") & (r.team == team) & (r.metric == metric)].iloc[0]
    assert (row.parsed, row.page) == (page, page)
    assert r[r.metric == metric].ok.all()  # team and every player
    old = {"dribbles attempted": ev.type == "TakeOn",
           "aerial duels": ev.type == "Aerial",
           "aerial duels won": (ev.type == "Aerial") & (ev.outcome == "Successful")}[metric]
    assert int((old & (ev.team == team)).sum()) == old_rule_count


# 2. Accepted issues -------------------------------------------------------------------
class _D:
    """Minimal Data stand-in: accepted keys are scoped to the run's match_ids."""

    def __init__(self, accepted, match_ids=(1, 2, 3)):
        self.accepted, self.stale, self.match_ids = accepted, [], set(match_ids)


def test_triage_splits_open_accepted_and_stale():
    D = _D({"9": {"1": "reviewed", "3": "was reviewed", "99": "other season"}})
    c = Check("9", "s", "n")
    items = pd.DataFrame({"key": ["1", "2"], "events": [1000, 1001]})
    open_, accepted = triage(c, items, D)
    assert open_["key"].tolist() == ["2"]
    assert accepted["key"].tolist() == ["1"] and accepted.reason.tolist() == ["reviewed"]
    # "3" is in this run's matches but gone from the items -> stale; "99" belongs to another season -> ignored
    assert c.stale == ["3"] and D.stale == [{"check": "9", "key": "3", "reason": "was reviewed"}]
    assert soft_status(open_, accepted, c) == "WARN"


def test_all_accepted_is_info_and_stale_is_warn():
    c = Check("6", "s", "n")
    open_, acc = triage(c, pd.DataFrame({"key": ["1|Hull"]}), _D({"6": {"1|Hull": "ok"}}))
    assert soft_status(open_, acc, c) == "INFO"
    c2 = Check("6", "s", "n")
    open_, acc = triage(c2, pd.DataFrame({"key": ["1|Hull"]}), _D({"6": {"1|Hull": "ok", "2|Leeds": "old"}}))
    assert soft_status(open_, acc, c2) == "WARN"  # every item accepted, but one accepted key is stale
    c3 = Check("6", "s", "n")
    open_, acc = triage(c3, pd.DataFrame(columns=["key"]), _D({}))
    assert soft_status(open_, acc, c3) == "PASS"


def test_accepted_file_maps_one_item_to_several_checks(tmp_path):
    p = tmp_path / "acc.csv"
    pd.DataFrame([{"check_ids": "7;15;21", "key": "1_2_3", "item": "card", "reason": "no player"},
                  {"check_ids": "6", "key": "1983594|Hull", "item": "subs", "reason": "6 subs"}]).to_csv(p, index=False)
    acc = accepted_issues.load(p)
    assert set(acc) == {"7", "15", "21", "6"}
    assert acc["15"] == {"1_2_3": "no player"} and acc["6"] == {"1983594|Hull": "6 subs"}
    assert accepted_issues.load(tmp_path / "missing.csv") == {}
