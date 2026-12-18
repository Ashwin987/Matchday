"""v6.8 tests: panel clarity (tactic fit vs club role fit line, Signing Score context, 'Not ranked' wording) and the mobile header fix.
The divergence line appears only when the two shown fits differ by 20 or more and names his two biggest style differences; every Signing
Score carries its rank sentence; player pages do not scroll sideways at 360 and 390 px in either view (browser pass)."""
import json
import random
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "app"
sys.path.insert(0, str(APP))
D67 = APP / "data" / "v67"
SAKA, RICE = 367185, 332325
TOT, CHE, BRE, SUN = 30, 15, 189, 16
CTX = "Compared within this club's options; don't compare scores between clubs."

pytestmark = pytest.mark.skipif(not (D67 / "clubs.json").exists(), reason="run python app/build_data_v67.py")


@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient
    import server
    return TestClient(server.app)


def panels(client, pid):
    r = client.get(f"/api/v67/player/{pid}")
    assert r.status_code == 200
    return r.json()["panels"]


def sample_pids(n=60):
    ids = sorted(int(f.stem) for f in (D67 / "players").glob("*.json"))
    random.Random(68).shuffle(ids)
    return sorted(set(ids[:n]) | {SAKA, RICE})


def test_divergence_line_only_when_gap_is_20_or_more(client):
    import v67
    shown = hidden = 0
    for pid in sample_pids():
        for X in panels(client, pid).values():
            S, T = X["suit"], X.get("tactic_fit") or {}
            d = S.get("divergence")
            if S.get("available") and T.get("fit") is not None:
                gap = abs(int(T["fit"]) - int(S["fit"]))
                assert (d is not None) == (gap >= 20), (pid, X["team"], T["fit"], S["fit"])
                if d:
                    shown += 1
                    assert d["gap"] == gap and d["tactic_fit"] == T["fit"] and d["role_fit"] == S["fit"]
                    word = "better" if T["fit"] > S["fit"] else "worse"
                    assert d["text"].startswith(f"He fits how {X['team']} aim to play (") and f" fit {T['fit']}) {word} than he matches {S['who']} ({S['fit']})" in d["text"]
                    # the two biggest style differences, recomputed from the comparison rows
                    diffs = sorted([r for r in S["rows"] if r["result"] != "matches"], key=lambda r: -abs(r["his_z"] - r["club_z"]))[:2]
                    assert d["measures"] == [r["measure"] for r in diffs]
                    for r in diffs:
                        assert v67.ph(r["measure"], r["result"]) in d["text"]
                else:
                    hidden += 1
            else:
                assert d is None
    assert shown > 0 and hidden > 0


def test_divergence_examples(client):
    P = panels(client, SAKA)
    assert P[str(TOT)]["suit"]["divergence"]["text"] == ("He fits how Tottenham aim to play (high-press 4-3-3 fit 94) better than he matches their current "
                                                         "wingers (58): he presses high more and defends higher up.")
    assert P[str(BRE)]["suit"].get("divergence") is None                         # 10 vs 28: gap 18
    R = panels(client, RICE)
    assert R[str(SUN)]["suit"]["divergence"]["text"].startswith("He fits how Sunderland aim to play (counter-attacking fit 52) worse than he matches "
                                                                   "their current central midfielders (84): he ")


def test_score_context_next_to_every_signing_score(client):
    P = panels(client, SAKA)
    assert P[str(TOT)]["score"]["context"] == f"Rank 1 of 34 options for Tottenham. {CTX}"
    for pid in sample_pids(30):
        for X in panels(client, pid).values():
            if X.get("score"):
                s = X["score"]
                assert s["context"] == f"Rank {s['rank']} of {s['of']} options for {X['team']}. {CTX}"
    S = client.get(f"/api/v64/shortlist/{TOT}?view=analyst").json()
    for sec in S["sections"]:
        n = len(sec["rows"])
        for x in sec["top3"] + sec["rows"]:
            assert x["context"] == f"Rank {x['rank']} of {n} options for Tottenham. {CTX}"
    W = client.get(f"/api/v64/why/{SAKA}?for={TOT}&view=scout").json()
    assert W["score"]["context"] == f"Rank {W['score']['rank']} of {W['score']['of']} options for Tottenham. {CTX}"


def test_not_ranked_wording(client):
    seen = set()
    for pid in sample_pids(80):
        for X in panels(client, pid).values():
            ns = X.get("not_shortlisted")
            if not ns:
                continue
            seen.add(ns["reason"])
            if ns["reason"] == "no_value":
                assert ns["text"] == "Not ranked: no estimated value available for this player."
            else:
                assert ns["text"].startswith(f"Not on {X['team']}'s shortlist: ")
    assert {"no_value", "beyond", "current"} <= seen


def test_page_code_renders_the_new_lines():
    an = (APP / "web" / "js" / "pages" / "another.js").read_text(encoding="utf-8")
    sl = (APP / "web" / "js" / "pages" / "shortlist.js").read_text(encoding="utf-8")
    assert 'data-v68": "divergence"' in an and "scoreContext(X.score.context" in an
    assert sl.count("scoreContext(") >= 5 and 'title: r.context' in sl
    css = (APP / "web" / "css" / "matchday.css").read_text(encoding="utf-8")
    assert ".phead { grid-template-columns: minmax(0, 1fr); }" in css


def test_browser_pass_no_horizontal_scroll_and_lines():
    f = ROOT / "reports" / "app_screens" / "v6_8" / "checks.json"
    if not f.exists():
        pytest.skip("run python app/screens_v68.py")
    R = json.loads(f.read_text(encoding="utf-8"))
    S = R["summary"]
    assert S["problems"] == [] and S["external_requests"] == 0 and S["console_errors"] == 0 and S["checks_true"] == S["checks_total"] > 0
    for w in (360, 390):
        for v in ("scout", "analyst"):
            for name in ("saka", "rice", "haaland", "raya", "murphy"):
                for tab in ("overview", "contract", "highlights", "another", "compare", "details", "setpieces"):
                    pg = R["pages"][f"{name}_{tab}|{w}|{v}"]
                    assert pg["no_horizontal_scroll"] and pg["doc_width"] <= w, (name, tab, w, v)
    for w in (390, 1440):
        for v in ("scout", "analyst"):
            for k in ("saka_30", "saka_15", "rice_16"):
                for load in ("direct", "reload"):
                    assert R["pages"][f"{k}_{load}|{w}|{v}"]["divergence_ok"]
