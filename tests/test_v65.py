"""v6.5 tests: shot zones and situations, totals against xg-v1.2 and v6 finishing, for = against, the browser's filter
aggregation, summary lines against their rules, the API text, the static build and the browser checks."""
import gzip
import hashlib
import json
import math
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "app"
WEB = APP / "web" / "js"
sys.path.insert(0, str(APP))
sys.path.insert(0, str(ROOT / "src"))
D65 = APP / "data" / "v65"
CFG = json.loads((ROOT / "config" / "shot_zones_v1.json").read_text(encoding="utf-8"))
EMPTY = re.compile(r"\b(None|null|NaN|undefined)\b")
RAW = re.compile(r"\b(?:npxg_per_shot|share_of_shots|share_of_goals|conversion_raw|conversion_shrunk|shots_per_match|set_piece|direct_fk|open_play|"
                 r"six_yard|central_box|left_box|right_box|edge_central|outside_central|outside_wide|range90|player_id|team_id)\b")
HAALAND, SENESI, ARSENAL = 315227, 328330, 13

pytestmark = pytest.mark.skipif(not (D65 / "teams.json").exists(), reason="run python app/build_data_v65.py")


@pytest.fixture(scope="module")
def B():
    import build_data_v65
    return build_data_v65


@pytest.fixture(scope="module")
def S():
    return pd.read_parquet(D65 / "shots.parquet")


@pytest.fixture(scope="module")
def T():
    return json.loads((D65 / "teams.json").read_text(encoding="utf-8"))["teams"]


@pytest.fixture(scope="module")
def P():
    return json.loads((D65 / "players.json").read_text(encoding="utf-8"))["players"]


@pytest.fixture(scope="module")
def L():
    return json.loads((D65 / "league.json").read_text(encoding="utf-8"))["league"]


@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient
    import server
    return TestClient(server.app)


def strings(o, key=None):
    if isinstance(o, str):
        yield key, o
    elif isinstance(o, dict):
        for k, v in o.items():
            yield from strings(v, k)
    elif isinstance(o, list):
        for v in o:
            yield from strings(v, key)


# ---------------------------------------------------------------------------------------------- config and assignment
def test_config_hash_unchanged():
    want = json.loads((ROOT / "config" / "v6_5_config_hashes.json").read_text(encoding="utf-8"))["sha256"]["config/shot_zones_v1.json"]
    got = hashlib.sha256((ROOT / "config" / "shot_zones_v1.json").read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    assert got == want == "00ade297eab7a7eb791dbe5833846adbf272d5d384101ab6f6a537022fed6117"


# hand-checked: d = 105 - x, w = |y - 34|; six-yard box d <= 5.5 & w <= 9.16; box d <= 16.5 & w <= 20.16; edge d <= 25; y > 34 = left
@pytest.mark.parametrize("x,y,zone", [
    (105.0, 34.0, "six_yard"), (99.5, 34.0, "six_yard"), (99.5, 43.16, "six_yard"), (99.5, 24.84, "six_yard"),
    (99.49, 34.0, "central_box"), (99.5, 43.17, "left_box"), (99.5, 24.83, "right_box"), (88.5, 34.0, "central_box"), (88.5, 43.16, "central_box"),
    (88.5, 43.17, "left_box"), (88.5, 54.16, "left_box"), (88.5, 13.84, "right_box"), (100.0, 54.16, "left_box"), (100.0, 13.84, "right_box"),
    (88.49, 34.0, "edge_central"), (88.49, 54.16, "edge_central"), (88.49, 13.84, "edge_central"), (80.0, 34.0, "edge_central"), (80.0, 54.16, "edge_central"),
    (79.99, 34.0, "outside_central"), (40.0, 34.0, "outside_central"), (79.99, 13.84, "outside_central"),
    (88.5, 54.17, "outside_wide"), (88.5, 13.83, "outside_wide"), (104.0, 60.0, "outside_wide"), (104.0, 5.0, "outside_wide"), (70.0, 66.0, "outside_wide")])
def test_zone_boundaries(B, x, y, zone):
    assert B.zone_of(x, y) == zone


def test_every_shot_has_its_zone_from_coordinates(B, S):
    assert (S.zone == [B.zone_of(x, y) for x, y in zip(S.x, S.y)]).all()
    assert set(S.zone) == set(z["id"] for z in CFG["zones"])


@pytest.mark.parametrize("uid,sit,zone,body,minute,player,opp", [
    ("1903117_183_504", "counter", "central_box", "left foot", 63, "Antoine Semenyo", "Liverpool"),      # FastBreak qualifier
    ("1903145_26_675", "direct_fk", "outside_central", "right foot", 82, "Dominik Szoboszlai", "Arsenal"),  # DirectFreekick qualifier
    ("1903119_170_757", "set_piece", "six_yard", "left foot", 96, "Rodrigo Muniz", "Brighton")])       # FromCorner qualifier
def test_situation_hand_checked(S, uid, sit, zone, body, minute, player, opp):
    r = S[S.event_uid == uid].iloc[0]
    assert (r.situation, r.zone, r.body_part, r.minute, r.player_name, r.opponent, r.goal) == (sit, zone, body, minute, player, opp, 1)
    ev = pd.read_parquet(ROOT / "data" / "clean" / "events_all.parquet", columns=["match_id", "team_id", "team_event_id", "qualifiers"])
    m, t, e = uid.split("_")
    q = ev[(ev.match_id == int(m)) & (ev.team_id == int(t)) & (ev.team_event_id == int(e))].qualifiers.iloc[0]
    assert {"counter": "FastBreak", "direct_fk": "DirectFreekick", "set_piece": "FromCorner"}[sit] in q


def test_no_penalties_and_situations_from_v6_labels(S):
    src = pd.read_parquet(ROOT / "data" / "model" / "xg_shots.parquet", columns=["event_uid", "situation", "is_penalty"])
    assert not src[src.is_penalty].event_uid.isin(S.event_uid).any()
    j = S[["event_uid", "situation"]].merge(src, on="event_uid", suffixes=("", "_src"))
    assert len(j) == len(S) == int((~src.is_penalty).sum())
    m = {s["id"]: set(s["from"]) for s in CFG["situations"]["categories"]}
    assert all(b in m[a] for a, b in zip(j.situation, j.situation_src))
    sp = pd.read_parquet(ROOT / "data" / "v6" / "setpiece_shots.parquet")          # v6 set-piece shots = set piece + direct free kick
    assert len(sp) == int(S.situation.isin(["set_piece", "direct_fk"]).sum())


def test_xg_is_xg_v12_exactly(S):
    xg = pd.read_parquet(ROOT / "data" / "model" / "xg_v1.2" / "xg_shot_predictions.parquet", columns=["event_uid", "xg"])
    j = S[["event_uid", "xg"]].merge(xg, on="event_uid", suffixes=("", "_src"))
    assert len(j) == len(S) and (j.xg == j.xg_src).all()


# ---------------------------------------------------------------------------------------------- totals
def test_totals_equal_existing_npxg_totals(S):
    import v6_common as c
    ref = pd.read_parquet(ROOT / "data" / "model" / "xg_v1.2" / "player_season_xg.parquet")
    ref["season"] = c.season_fix(ref.season)
    allr = ref[ref.is_all_row]
    one = ref[~ref.is_all_row & ~ref.set_index(["season", "player_id"]).index.isin(allr.set_index(["season", "player_id"]).index)]
    R = pd.concat([allr, one]).set_index(["season", "player_id"])
    G = S.groupby(["season", "player_id"]).agg(g=("goal", "sum"), x=("xg", "sum"))
    j = G.join(R[["npxg", "np_goals"]], how="left")
    assert j.npxg.notna().all() and np.allclose(j.x, j.npxg, atol=1e-9) and (j.g == j.np_goals).all()
    ft = pd.read_parquet(ROOT / "data" / "v6" / "finishing_teams.parquet")
    ft["season"] = c.season_fix(ft.season)
    TG = S.groupby(["season", "team_id"]).agg(n=("goal", "size"), g=("goal", "sum"), x=("xg", "sum"))
    jt = ft.set_index(["season", "team_id"]).join(TG)
    assert (jt.shots == jt.n).all() and (jt.goals == jt.g).all() and np.allclose(jt.npxg, jt.x, atol=1e-9)
    tm = pd.read_parquet(ROOT / "data" / "model" / "xg_v1.2" / "team_match_xg.parquet")
    a = S.groupby(["match_id", "opp_id"]).xg.sum()
    a.index.names = ["match_id", "team_id"]
    k = tm.set_index(["match_id", "team_id"]).join(a.rename("xa")).fillna({"xa": 0})
    assert np.allclose(k.npxg_against, k.xa, atol=1e-9)


def test_zone_and_situation_sums_equal_totals(P, T):
    def chk(X):
        tot = X["total"]
        for key in ("zones", "situations"):
            assert sum(r["shots"] for r in X[key].values()) == tot["shots"]
            assert sum(r["goals"] for r in X[key].values()) == tot["goals"]
            assert math.isclose(sum(r["npxg"] for r in X[key].values()), tot["npxg"], abs_tol=1e-9)
        assert sum(r["shots"] for r in X["cells"].values()) == tot["shots"]
        if tot["shots"]:
            assert math.isclose(sum(r["share_of_shots"] for r in X["zones"].values()), 100, abs_tol=1e-6)
    for p in P.values():
        for X in p["seasons"].values():
            chk(X)
    for t in T.values():
        chk(t["for"]); chk(t["against"])


def test_for_of_a_team_equals_against_of_its_opponents(S, T):
    for k, t in T.items():
        se, tid = k.split("|")
        mine = S[(S.season == se) & (S.team_id == int(tid))]
        faced = S[(S.season == se) & (S.opp_id == int(tid))]
        assert t["for"]["total"]["shots"] == len(mine) and t["against"]["total"]["shots"] == len(faced)
        for mid, d in mine.groupby("match_id"):                       # what tid took in a match = what the opponent faced in it
            opp = int(d.opp_id.iloc[0])
            assert set(S[(S.match_id == mid) & (S.opp_id == opp)].event_uid) == set(d.event_uid)
            assert opp != int(tid)
    assert sum(t["for"]["total"]["shots"] for t in T.values()) == sum(t["against"]["total"]["shots"] for t in T.values()) == len(S)


def test_league_averages_pool_every_shot(S, L):
    for se, X in L.items():
        d = S[S.season == se]
        assert X["teams"]["total"]["shots"] == len(d) and math.isclose(X["teams"]["total"]["npxg"], d.xg.sum(), abs_tol=1e-9)
        for z, r in X["teams"]["zones"].items():
            dz = d[d.zone == z]
            assert r["shots"] == len(dz) and math.isclose(r["npxg_per_shot"] or 0, dz.xg.mean() if len(dz) else 0, abs_tol=1e-12)
        for g, Y in X["groups"].items():
            dg = d if g == "ALL" else d[d.group == g]
            assert Y["total"]["shots"] == len(dg)
            assert sum(row[4] for row in X["cube"][g]) == len(dg)


def test_conversion_shrinkage_as_configured(P, L):
    k = CFG["shrinkage_k_shots"]
    for p in list(P.values())[:200]:
        for se, X in p["seasons"].items():
            lg = L[se]["groups"][X["group"]]["zones"]
            for z, r in X["zones"].items():
                if lg[z]["conv"] is not None:
                    assert math.isclose(r["conversion_shrunk"], 100 * (r["goals"] + k * lg[z]["conv"]) / (r["shots"] + k), rel_tol=1e-12)


# ---------------------------------------------------------------------------------------------- filters (the browser's own code, run in node)
def test_browser_aggregation_matches_pandas(S, client):
    node = shutil.which("node")
    if not node:
        pytest.skip("node not installed")
    src = (WEB / "pages" / "shots.js").read_text(encoding="utf-8")
    a, b = re.search(r"^// -+ aggregation$", src, re.M).start(), re.search(r"^// -+ pitch$", src, re.M).start()
    code = "const ZID=" + json.dumps([z["id"] for z in CFG["zones"]]) + ";const SID=" + json.dumps([s["id"] for s in CFG["situations"]["categories"]]) + ";\n"
    code += "const ok=(v)=>v!==null&&v!==undefined&&Number.isFinite(+v);\n" + src[a:b].replace("export function", "function")
    D = client.get(f"/api/v65/player/{HAALAND}").json()
    cases = [{"season": "2025-26", "sit": "all", "body": "all", "state": "all"}, {"season": "2025-26", "sit": "set_piece", "body": "all", "state": "all"},
             {"season": "2025-26", "sit": "all", "body": "header", "state": "all"}, {"season": "2024-25", "sit": "open_play", "body": "foot", "state": "losing"},
             {"season": "2026-27", "sit": "all", "body": "all", "state": "winning"}]
    code += "const D=" + json.dumps(D) + ";const C=" + json.dumps(cases) + ";\n"
    code += "console.log(JSON.stringify(C.map((F)=>{const {U,L}=aggregate(D.shots,D.by_season[F.season].cube,F);return {U,L};})));"
    out = json.loads(subprocess.run([node, "-"], input=code, capture_output=True, text=True, encoding="utf-8", check=True).stdout)
    hs = S[S.player_id == HAALAND]
    for F, o in zip(cases, out):
        d = hs[hs.season == F["season"]]
        if F["sit"] != "all":
            d = d[d.situation == F["sit"]]
        if F["body"] != "all":
            d = d[d.body == F["body"]]
        if F["state"] != "all":
            d = d[d.state == F["state"]]
        assert o["U"]["total"]["n"] == len(d) and o["U"]["total"]["g"] == d.goal.sum() and math.isclose(o["U"]["total"]["x"], d.xg.sum(), abs_tol=1e-9)
        for z in o["U"]["zones"]:
            assert o["U"]["zones"][z]["n"] == int((d.zone == z).sum())
        lg = S[(S.season == F["season"]) & (S.group == "ST")]
        for col, key in (("situation", "sit"), ("body", "body"), ("state", "state")):
            if F[key] != "all":
                lg = lg[lg[col] == F[key]]
        assert o["L"]["total"]["n"] == len(lg) and math.isclose(o["L"]["total"]["x"], lg.xg.sum(), abs_tol=1e-4)
    # unfiltered = the saved table
    X = json.loads((D65 / "players.json").read_text(encoding="utf-8"))["players"][str(HAALAND)]["seasons"]["2025-26"]
    assert {z: out[0]["U"]["zones"][z]["n"] for z in X["zones"]} == {z: r["shots"] for z, r in X["zones"].items()}


# ---------------------------------------------------------------------------------------------- summaries
def _fmt_pair(a, b, d):
    x, y = f"{a:.{d}f}", f"{b:.{d}f}"
    return (f"{a:.{d + 1}f}", f"{b:.{d + 1}f}") if x == y else (x, y)


ZW = {"six_yard": "six-yard box", "central_box": "central box", "left_box": "left box", "right_box": "right box", "edge_central": "edge central area",
      "outside_central": "outside central area", "outside_wide": "outside wide area"}
SW = {"open_play": "open play", "counter": "counters", "set_piece": "set pieces", "direct_fk": "direct free kicks"}


def test_summary_lines_follow_their_rules(T, L):
    clear = lambda r: r[0] > 0 or r[1] < 0                                                      # noqa: E731
    for k, t in T.items():
        F, A, lg = t["for"], t["against"], L[t["season"]]["teams"]
        got = {ln["rule"]: ln for ln in t["summary"]}
        # attack zone
        c = [(r["npxg_per_shot"] / r["league"]["npxg_per_shot"], z) for z, r in F["zones"].items()
             if r["shots"] >= 10 and "npxg_per_shot" in r["range90"] and r["range90"]["npxg_per_shot"][0] > 0]
        if c:
            z = max(c)[1]; r = F["zones"][z]; a, b = _fmt_pair(r["npxg_per_shot"], r["league"]["npxg_per_shot"], 2)
            assert got["attack_zone"]["text"] == f"Most dangerous zone: {ZW[z]}, {a} npxG per shot vs league {b}"
        else:
            assert "attack_zone" not in got
        # goals source
        c = [(r["share_of_goals"] - r["league"]["share_of_goals"], cl) for cl, r in F["cells"].items()
             if r["goals"] >= 3 and "share_of_goals" in r["range90"] and r["range90"]["share_of_goals"][0] > 0]
        if c:
            cl = max(c)[1]; r = F["cells"][cl]; z, s_ = cl.split("|"); a, b = _fmt_pair(r["share_of_goals"], r["league"]["share_of_goals"], 0)
            assert got["goals_source"]["text"] == f"Scores {a}% of its non-penalty goals from {ZW[z]} {SW[s_]}, vs league {b}%"
        else:
            assert "goals_source" not in got
        # defence zone
        c = [(abs(math.log(max(r["shots_per_match"], 1e-9) / r["league"]["shots_per_match"])), z) for z, r in A["zones"].items()
             if "shots_per_match" in r["range90"] and clear(r["range90"]["shots_per_match"]) and r["league"]["shots_per_match"]]
        if c:
            z = max(c)[1]; r = A["zones"][z]; a, b = _fmt_pair(r["shots_per_match"], r["league"]["shots_per_match"], 1)
            word = "few" if r["shots_per_match"] < r["league"]["shots_per_match"] else "many"
            assert got["defence_zone"]["text"] == f"Concedes {word} shots from the {ZW[z]}: {a} per match vs league {b}"
            assert (r["range90"]["shots_per_match"][1] < 0) == (word == "few")
        else:
            assert "defence_zone" not in got
        # set pieces
        parts = []
        for X, tpl in ((F, "{a}% of its npxG comes from set pieces vs league {b}%"), (A, "{a}% of the npxG it concedes comes from set pieces vs league {b}%")):
            rg = X["set_piece"]["range90"].get("npxg_share")
            if rg and clear(rg):
                a, b = _fmt_pair(X["set_piece"]["npxg_share"], lg["set_piece"]["npxg_share"], 0)
                parts.append(tpl.format(a=a, b=b))
        if parts:
            assert got["set_piece_reliance"]["text"] == "Set pieces: " + "; ".join(parts)
        else:
            assert "set_piece_reliance" not in got
        assert (t["summary_none"] == CFG["summary_rules"]["none"]) == (not t["summary"])


def test_summary_numbers_match_the_tables(T):
    for t in T.values():
        for ln in t["summary"]:
            if ln["rule"] == "set_piece_reliance":
                continue
            X = t["for"] if ln["side"] == "for" else t["against"]
            row = X["zones"][ln["zone"]] if "zone" in ln else X["cells"][ln["cell"]]
            assert ln["team"] == row[ln["measure"]] and ln["league"] == row["league"][ln["measure"]]
            assert ln["range90"] == row["range90"][ln["measure"]]


def test_ranges_are_bootstrap_ranges_of_the_difference(T):
    t = T[f"2025-26|{ARSENAL}"]
    for z, r in t["for"]["zones"].items():
        if r["shots"] >= 20:
            lo, hi = r["range90"]["npxg_per_shot"]
            d = r["npxg_per_shot"] - r["league"]["npxg_per_shot"]
            assert lo <= d <= hi and lo < hi


# ---------------------------------------------------------------------------------------------- API
def test_api_player_team_league(client):
    p = client.get(f"/api/v65/player/{HAALAND}").json()
    assert p["available"] and p["seasons"] == ["2024-25", "2025-26", "2026-27"] and len(p["shots"]) == sum(
        p["by_season"][s]["tables"]["total"]["shots"] for s in p["seasons"])
    src = pd.read_parquet(ROOT / "data" / "model" / "xg_v1.2" / "xg_shot_predictions.parquet", columns=["event_uid", "xg"]).set_index("event_uid").xg
    assert all(sh["xg"] == src[sh["id"]] for sh in p["shots"])                                   # exact xg-v1.2 values reach the page
    assert client.get(f"/api/v65/player/{SENESI}").json()["available"]
    assert client.get("/api/v65/player/1").json()["available"] is False
    t = client.get(f"/api/v65/team/{ARSENAL}?season=2025-26").json()
    assert t["season"] == "2025-26" and len(t["for"]["shots"]) == t["for"]["tables"]["total"]["shots"] and len(t["against"]["shots"]) == t["against"]["tables"]["total"]["shots"]
    assert all(sh["tid"] == ARSENAL for sh in t["for"]["shots"]) and all(sh["oid"] == ARSENAL for sh in t["against"]["shots"])
    lg = client.get("/api/v65/league?season=2025-26").json()
    assert len(lg["teams"]) == 20 and all(r["summary"] for r in lg["teams"])
    pc = client.get("/api/v65/players-cols?season=2025-26").json()
    assert pc["rows"][str(HAALAND)]["box_shot_share"] > 80


def test_no_raw_keys_or_empty_values_in_api_text(client):
    for url in (f"/api/v65/player/{HAALAND}", f"/api/v65/team/{ARSENAL}?season=2025-26", "/api/v65/league?season=2025-26", "/api/v65/models"):
        D = client.get(url).json()
        assert "NaN" not in json.dumps(D)
        for k, s in strings(D):
            if k in ("id", "z", "s", "b", "bp", "st", "o", "rule", "se", "d", "href", "team", "club", "unit"):
                continue
            assert not EMPTY.search(s), (url, k, s)
            if k in ("text", "label", "summary", "summary_none", "compare_label", "plain", "technical", "good", "scout", "analyst", "how", "why", "verdict_line"):
                assert not RAW.search(s), (url, k, s)


def test_models_card_and_glossary(client):
    D = client.get("/api/v65/models").json()
    assert [c["title"] for c in D["cards"]] == ["Shot maps and zones"]
    assert [g["term"] for g in D["glossary"]] == ["Shot zone", "npxG per shot", "Conversion (noisy)", "Shots against"]
    js = (WEB / "pages" / "model_results.js").read_text(encoding="utf-8")
    assert 'get("/v65/models")' in js


def test_pages_use_the_panel_and_drawer_keeps_other_maps():
    pj = (WEB / "pages" / "player.js").read_text(encoding="utf-8")
    assert "await playerShots(el, P.player_id, P.season)" in pj
    mj = (WEB / "pages" / "players.js").read_text(encoding="utf-8")
    assert '"map-shots"' not in mj and '"map-defensive"' in mj and "map-chances-" in mj and '"map-goal-mouth"' in mj
    assert 'teamShots(el, T.team_id, T.season, "team")' in (WEB / "pages" / "styles.js").read_text(encoding="utf-8")
    assert 'teamShots(el, tid, C.season, "club")' in (WEB / "pages" / "club.js").read_text(encoding="utf-8")
    assert "leagueShots(el" in (WEB / "pages" / "styles.js").read_text(encoding="utf-8")


def test_static_rules_cover_v65():
    sj = (WEB / "static.js").read_text(encoding="utf-8")
    assert r'[/^\/v65\/player\/(\d+)$/, "p"]' in sj and r'[/^\/v65\/team\/(\d+)$/, "c"]' in sj
    import export_static as E
    assert E.bundle_of(f"/v65/player/{HAALAND}") == f"p/{HAALAND}.json.gz" and E.bundle_of("/v65/team/13?season=2025-26") == "c/13.json.gz"


def test_shot_list_in_static_build():
    f = ROOT / "dist" / "api" / "p" / f"{HAALAND}.json.gz"
    if not f.exists():
        pytest.skip("run python src/export_static.py")
    B = json.loads(gzip.decompress(f.read_bytes()))
    key = next((k for k in B if k.startswith(f"/v65/player/{HAALAND}")), None)
    if key is None and not any(k.startswith("/v65/") for k in B):
        pytest.skip("dist/ was built before v6.5: rebuild with python src/export_static.py")
    assert key and len(B[key]["shots"]) > 200 and {"d", "opp", "min", "s", "bp", "xg", "o"} <= set(B[key]["shots"][0])
    C = json.loads(gzip.decompress((ROOT / "dist" / "api" / "c" / f"{ARSENAL}.json.gz").read_bytes()))
    assert all(f"/v65/team/{ARSENAL}?season={s}" in C for s in ("2024-25", "2025-26", "2026-27"))


# ---------------------------------------------------------------------------------------------- browser
def _checks(sub):
    f = ROOT / "reports" / "app_screens" / sub / "checks.json"
    if not f.exists():
        pytest.skip(f"run python app/screens_v65.py ({sub})")
    return json.loads(f.read_text(encoding="utf-8"))


def test_browser_pass_local():
    R = _checks("v6_5")
    S = R["summary"]
    assert S["problems"] == [] and S["external_requests"] == 0 and S["console_errors"] == 0
    assert S["tooltips_checked"] >= 8 and S["tooltip_xg_exact"] == S["shot_tooltips"] >= 8
    for w in (1440, 390):
        for v in ("scout", "analyst"):
            for k in ("player_haaland", "player_senesi", "team_arsenal", "team_bottom", "club_arsenal", "club_bottom"):
                pg = R["pages"][f"{k}|{w}|{v}"]
                assert pg["panel"] and pg["reload_ok"] and pg["table_matches_api"] and pg["filters_ok"] and pg["zone_click_ok"], (k, w, v, pg)
            assert R["pages"][f"league|{w}|{v}"]["table_rows"] == 20
