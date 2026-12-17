"""v6.6 tests: shot zones amendment 1 (post-hoc summary-line thresholds) and the outside-wide note.
Lines appear only when the amended rule holds (checked independently from the saved v6.5 tables), no line has fewer than 30 shots
behind it, the v6.5 lines are kept for the record, the API and pages serve the amended lines and show the note."""
import gzip
import hashlib
import json
import math
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "app"
sys.path.insert(0, str(APP))
sys.path.insert(0, str(ROOT / "src"))
D65, D66 = APP / "data" / "v65", APP / "data" / "v66"
AM_FILE = ROOT / "config" / "shot_zones_amendment_1.json"
NOTE = ("Goals from wide areas outside the box are rare and include crosses or deflections that went in; "
        "their conversion is not a reliable skill signal.")
SP = ("set_piece", "direct_fk")
ARSENAL, MAN_CITY, WEST_HAM, BURNLEY = 13, 167, 29, 184

pytestmark = pytest.mark.skipif(not (D66 / "summary_lines.json").exists(), reason="run python app/build_data_v66.py")


@pytest.fixture(scope="module")
def T():
    return json.loads((D65 / "teams.json").read_text(encoding="utf-8"))["teams"]


@pytest.fixture(scope="module")
def L():
    return json.loads((D65 / "league.json").read_text(encoding="utf-8"))["league"]


@pytest.fixture(scope="module")
def SL():
    return json.loads((D66 / "summary_lines.json").read_text(encoding="utf-8"))["teams"]


@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient
    import server
    return TestClient(server.app)


# ---------------------------------------------------------------------------------------------- amendment
def test_amendment_hash_recorded_and_post_hoc():
    rec = json.loads((ROOT / "config" / "v6_6_config_hashes.json").read_text(encoding="utf-8"))
    assert hashlib.sha256(AM_FILE.read_bytes().replace(b"\r\n", b"\n")).hexdigest() == rec["sha256"]["config/shot_zones_amendment_1.json"]
    D = json.loads(AM_FILE.read_text(encoding="utf-8"))
    canon = json.dumps(D["amendment"], sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    assert hashlib.sha256(canon).hexdigest() == D["settings_sha256"] == rec["amendment_settings_hash"]["config/shot_zones_amendment_1.json [amendment]"]
    A = D["amendment"]
    assert A["status"].startswith("POST-HOC") and "trivial" in A["reason"]
    assert A["amends_file_hash"] == hashlib.sha256((ROOT / "config" / "shot_zones_v1.json").read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    assert A["rule"]["a_min_shots"]["n"] == 30 and A["outside_wide_check"]["note_under_zone_table"] == NOTE


def test_v65_outputs_kept_and_v65_lines_recorded(T, SL):
    assert sum(len(t["summary"]) for t in T.values()) == 111                     # the v6.5 file is unchanged
    rec = json.loads((ROOT / "reports" / "v6_6" / "summary_lines_v65.json").read_text(encoding="utf-8"))["teams"]
    for k, t in T.items():
        assert rec[k]["lines"] == ([ln["text"] for ln in t["summary"]] or [t["summary_none"]])
        assert [ln["text"] for ln in SL[k]["summary_v65"]] == [ln["text"] for ln in t["summary"]]
    new = json.loads((ROOT / "reports" / "v6_6" / "summary_lines_v66.json").read_text(encoding="utf-8"))["teams"]
    assert all(new[k]["lines"] == ([ln["text"] for ln in SL[k]["summary"]] or [SL[k]["summary_none"]]) for k in SL)


def test_v65_rules_reproduced_from_saved_tables(T, L):
    import build_data_v66 as B
    for k, t in T.items():
        got = B.summaries(t["for"], t["against"], L[t["season"]]["teams"], t["matches"], amended=False)
        assert [ln["text"] for ln in got] == [ln["text"] for ln in t["summary"]], k


# ---------------------------------------------------------------------------------------------- the amended rule, independently
def _v65_clear(rg):
    return rg[0] > 0 or rg[1] < 0


def _eligible(t, lg):
    """every candidate that passes the v6.5 rule AND amendment 1, with its pick score and the shots behind it."""
    F, A, m = t["for"], t["against"], t["matches"]
    out = {"attack_zone": [], "goals_source": [], "defence_zone": [], "set_piece": {}}
    for z, r in F["zones"].items():
        rg = r["range90"].get("npxg_per_shot")
        tv, lv = r["npxg_per_shot"], r["league"]["npxg_per_shot"]
        if r["shots"] >= 10 and rg and rg[0] > 0 and r["shots"] >= 30 and (tv - lv) / lv >= 0.2 and tv - lv >= 0.02:
            out["attack_zone"].append((tv / lv, z, r["shots"]))
    for cl, r in F["cells"].items():
        rg = r["range90"].get("share_of_goals")
        tv, lv = r["share_of_goals"], r["league"]["share_of_goals"]
        if r["goals"] >= 3 and rg and rg[0] > 0 and r["shots"] >= 30 and (tv - lv) / lv >= 0.2 and tv - lv >= 5:
            out["goals_source"].append((tv - lv, cl, r["shots"]))
    for z, r in A["zones"].items():
        rg = r["range90"].get("shots_per_match")
        tv, lv = r["shots_per_match"], r["league"]["shots_per_match"]
        if not (rg and _v65_clear(rg) and lv):
            continue
        behind = r["shots"] if tv >= lv else lv * m
        if behind >= 30 and abs(tv - lv) / lv >= 0.2 and abs(tv - lv) >= 0.3:
            out["defence_zone"].append((abs(math.log(max(tv, 1e-9) / lv)), z, behind))
    share = sum(lg["situations"][s]["share_of_shots"] for s in SP) / 100
    for side, X in (("for", F), ("against", A)):
        rg = X["set_piece"]["range90"].get("npxg_share")
        tv, lv = X["set_piece"]["npxg_share"], lg["set_piece"]["npxg_share"]
        if not (rg and _v65_clear(rg)):
            continue
        behind = sum(X["situations"][s]["shots"] for s in SP) if tv >= lv else share * X["total"]["shots"]
        if behind >= 30 and abs(tv - lv) / lv >= 0.2 and abs(tv - lv) >= 5:
            out["set_piece"][side] = behind
    return out


def test_lines_appear_only_when_the_amended_rule_holds(T, L, SL):
    for k, t in T.items():
        E = _eligible(t, L[t["season"]]["teams"])
        got = {ln["rule"]: ln for ln in SL[k]["summary"]}
        for rule, key in (("attack_zone", "zone"), ("goals_source", "cell"), ("defence_zone", "zone")):
            if E[rule]:
                assert got[rule][key] == max(E[rule])[1], (k, rule)                 # the v6.5 pick among the eligible
            else:
                assert rule not in got, (k, rule, got.get(rule))
        if E["set_piece"]:
            assert set(got["set_piece_reliance"]["parts"]) == set(E["set_piece"]), k
        else:
            assert "set_piece_reliance" not in got, k
        assert (SL[k]["summary_none"] is not None) == (not SL[k]["summary"])
        assert len(SL[k]["summary"]) <= 4


def test_no_line_with_fewer_than_30_shots_behind_it(T, L, SL):
    n = 0
    for k, t in T.items():
        F, A, m = t["for"], t["against"], t["matches"]
        for ln in SL[k]["summary"]:
            if ln["rule"] == "attack_zone":
                behind = [F["zones"][ln["zone"]]["shots"]]
            elif ln["rule"] == "goals_source":
                behind = [F["cells"][ln["cell"]]["shots"]]
            elif ln["rule"] == "defence_zone":
                r = A["zones"][ln["zone"]]
                behind = [r["shots"] if r["shots_per_match"] >= r["league"]["shots_per_match"] else r["league"]["shots_per_match"] * m]
            else:
                lg = L[t["season"]]["teams"]
                share = sum(lg["situations"][s]["share_of_shots"] for s in SP) / 100
                behind = []
                for side in ln["parts"]:
                    X = F if side == "for" else A
                    hi = X["set_piece"]["npxg_share"] >= lg["set_piece"]["npxg_share"]
                    behind.append(sum(X["situations"][s]["shots"] for s in SP) if hi else share * X["total"]["shots"])
            assert min(behind) >= 30, (k, ln["text"], behind)
            assert ln["shots_behind"] >= 30
            n += 1
    assert n == 71


def test_counts_and_the_four_teams(SL):
    C = json.loads((D66 / "check.json").read_text(encoding="utf-8"))
    assert C["v65_reproduced"] and C["lines_v65"] == 111 and C["lines_v66"] == 71 and C["lines_removed"] == 40 and C["lines_added"] == 0
    txt = lambda tid: [ln["text"] for ln in SL[f"2025-26|{tid}"]["summary"]]  # noqa: E731
    assert txt(ARSENAL) == ["Concedes few shots from the six-yard box: 0.7 per match vs league 1.3",
                            "Set pieces: 18% of the npxG it concedes comes from set pieces vs league 28%"]
    assert not any("outside wide" in s for k in SL for s in [ln["text"] for ln in SL[k]["summary"]])
    assert "Most dangerous zone" not in " ".join(txt(MAN_CITY)) and len(txt(MAN_CITY)) == 3
    assert txt(WEST_HAM) == ["Concedes many shots from the six-yard box: 1.9 per match vs league 1.3"]
    assert len(txt(BURNLEY)) == 2


# ---------------------------------------------------------------------------------------------- outside-wide check
def test_outside_wide_goals_listed_with_qualifiers():
    OW = json.loads((D66 / "outside_wide.json").read_text(encoding="utf-8"))
    S = pd.read_parquet(D65 / "shots.parquet")
    g = S[(S.zone == "outside_wide") & (S.goal == 1)]
    assert OW["goals"] == len(g) == len(OW["goals_list"]) == 16 and OW["shots"] == int((S.zone == "outside_wide").sum())
    assert sum(OW["classes"].values()) == 16 and OW["classes"].get("direct_corner") == 4
    assert all(r["qualifiers"] for r in OW["goals_list"])
    xg = pd.read_parquet(ROOT / "data" / "model" / "xg_v1.2" / "xg_shot_predictions.parquet", columns=["event_uid", "xg"]).set_index("event_uid").xg
    assert all(xg[e] == x for e, x in zip(g.event_uid, g.xg))                    # xG read, never changed
    assert sorted(r["xg"] for r in OW["goals_list"]) == sorted(g.xg.tolist())


# ---------------------------------------------------------------------------------------------- API, pages, static, browser
def test_api_serves_amended_lines_and_the_note(client, SL, T):
    for tid in (ARSENAL, MAN_CITY, WEST_HAM):
        D = client.get(f"/api/v65/team/{tid}?season=2025-26").json()
        assert [ln["text"] for ln in D["summary"]] == [ln["text"] for ln in SL[f"2025-26|{tid}"]["summary"]]
        assert D["summary_v65"] == [ln["text"] for ln in T[f"2025-26|{tid}"]["summary"]]
        assert "amendment 1" in D["summary_rules"] and D["labels"]["zone_note"] == NOTE
    assert client.get("/api/v65/player/315227").json()["labels"]["zone_note"] == NOTE
    lg = client.get("/api/v65/league?season=2025-26").json()
    for r in lg["teams"]:
        Y = SL[f"2025-26|{r['team_id']}"]
        assert r["summary"] == ([ln["text"] for ln in Y["summary"]] or [Y["summary_none"]])
    card = client.get("/api/v65/models").json()["cards"][0]
    assert "Amendment 1" in card["results"]["text"] and card["limits"]["amendments"]


def test_note_rendered_under_the_zone_table():
    js = (APP / "web" / "js" / "pages" / "shots.js").read_text(encoding="utf-8")
    assert '"data-zone-note": "1"' in js and "labels.zone_note" in js and '"data-summary-rules": "1"' in js


def test_static_build_has_amended_lines(SL):
    f = ROOT / "dist" / "api" / "c" / f"{ARSENAL}.json.gz"
    if not f.exists():
        pytest.skip("run python src/export_static.py")
    C = json.loads(gzip.decompress(f.read_bytes()))
    X = C.get(f"/v65/team/{ARSENAL}?season=2025-26")
    if X is None or "summary_rules" not in X:
        pytest.skip("dist/ was built before v6.6: rebuild with python src/export_static.py")
    assert [ln["text"] for ln in X["summary"]] == [ln["text"] for ln in SL[f"2025-26|{ARSENAL}"]["summary"]] and X["labels"]["zone_note"] == NOTE


def test_browser_pass_local():
    f = ROOT / "reports" / "app_screens" / "v6_6" / "checks.json"
    if not f.exists():
        pytest.skip("run python app/screens_v66.py")
    R = json.loads(f.read_text(encoding="utf-8"))
    S = R["summary"]
    assert S["problems"] == [] and S["external_requests"] == 0 and S["console_errors"] == 0 and S["checks_true"] == S["checks_total"] > 0
    for w in (1440, 390):
        for v in ("scout", "analyst"):
            for where in ("team", "club"):
                for name in ("arsenal", "man_city", "west_ham"):
                    for load in ("direct", "reload"):
                        pg = R["pages"][f"{where}_{name}_{load}|{w}|{v}"]
                        assert pg["summary_for_ok"] and pg["summary_against_ok"] and pg["note_for"] and pg["note_against"], (where, name, load, w, v)
            assert R["pages"][f"player_haaland|{w}|{v}"]["note_player"]
