"""v6.2 tests: the Set Pieces page (/set-pieces), goalkeepers' tactic fit hidden, the "Fits tactic" threshold read from config,
and the borderline label on the progressive-actions pressure list. Page numbers are recomputed from the saved v6 set-piece files."""
import hashlib
import json
import math
import re
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "app"
sys.path.insert(0, str(APP))
sys.path.insert(0, str(ROOT / "src"))

APPV6 = APP / "data" / "v6"
V6 = ROOT / "data" / "v6"
WEB = APP / "web" / "js"
built = pytest.mark.skipif(not (APPV6 / "setpieces.json").exists(), reason="app/data/v6 not built")
computed = pytest.mark.skipif(not (V6 / "setpiece_teams.parquet").exists(), reason="v6 set-piece outputs not present")
SEASONS = ["2024-25", "2025-26", "2026-27"]
GK_MSG = "Tactic fit isn't available for goalkeepers: too few distinct style measures to build a reliable profile."
BORDER = "Borderline: reliability 0.43, just above the 0.4 threshold; a confirmatory test is pending."
TOTALS = {"deliveries": "set_pieces_taken_p90", "corners": "corners_taken_p90", "dfk_shots": "dfk_shots_p90", "sp_goals": "sp_goals_p90_shrunk",
          "sp_gk_claims": "sp_gk_claims_p90"}   # v6.3: the goalkeepers board adds a claims total


def rd(n):
    return json.loads((APPV6 / n).read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient
    import server
    return TestClient(server.app)


def _close(a, b, tol=6e-5):
    if a is None or b is None or (isinstance(b, float) and math.isnan(b)):
        return a is None and (b is None or (isinstance(b, float) and math.isnan(b)))
    return abs(float(a) - float(b)) <= tol


# ---------------------------------------------------------------------------------------------- 2.2 threshold from config
def test_threshold_config_hash_label_and_use():
    d = json.loads((ROOT / "config" / "v6_amendment_2_settings.json").read_text(encoding="utf-8"))
    canon = json.dumps(d["rules"], sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    assert hashlib.sha256(canon).hexdigest() == d["settings_sha256"]
    T = d["rules"]["fits_tactic_threshold"]
    assert T["value"] == 70 and T["style_correlation"] == 0.4 and T["label"] == "user setting"
    assert "50 now means an unrelated style" in T["reason"]
    assert 50 * (1 + T["style_correlation"]) == T["value"]
    a2 = json.loads((ROOT / "config" / "v6_amendment_2.json").read_text(encoding="utf-8"))
    assert d["rules"]["amends"]["v6_amendment_2_settings_sha256"] == a2["settings_sha256"]
    src = (APP / "build_data_v6.py").read_text(encoding="utf-8")
    assert re.search(r"FITS_MIN\s*=\s*int\(_SET\[", src) and not re.search(r"FITS_MIN\s*=\s*\d", src)


@built
def test_threshold_reaches_the_app():
    d = json.loads((ROOT / "config" / "v6_amendment_2_settings.json").read_text(encoding="utf-8"))
    L = rd("lists.json")["meta"]
    assert L["fits_min"] == d["rules"]["fits_tactic_threshold"]["value"]
    assert L["fits_min_setting"]["settings_sha256"] == d["settings_sha256"]
    assert str(L["fits_min"]) in L["fits_rule"]


# ---------------------------------------------------------------------------------------------- 1.2 teams: every number from the saved files
@built
@computed
def test_team_table_matches_source_files():
    P = rd("setpieces.json")
    spt = pd.read_parquet(V6 / "setpiece_teams.parquet")
    spm = pd.read_parquet(V6 / "setpiece_team_matches.parquet")
    for s in SEASONS:
        T = spt[spt.season == s].set_index("team_id")
        rows = P["seasons_data"][s]["teams"]
        assert len(rows) == len(T) == 20
        for r in rows:
            src = T.loc[r["team_id"]]
            for c in P["team_columns"]:
                k = c["key"]
                if k.endswith("_against") and k.startswith("xg_per"):
                    continue
                assert _close(r[k], src[k], 6e-5 if c["kind"] != "total" else 6e-5), (s, r["team"], k, r[k], src[k])
            assert r["position"] == int(src["rank"]) and r["half"] == ("top" if src["rank"] <= 10 else "bottom")
            # defending per corner / per free kick: opponents' set-piece xG over opponents' corners / free kicks in this team's matches
            m = spm[(spm.season == s) & (spm.team_id == r["team_id"])][["match_id", "opp_id"]]
            o = spm[spm.season == s].merge(m, left_on=["match_id", "team_id"], right_on=["match_id", "opp_id"])
            assert _close(r["xg_per_corner_against"], o.corner_xg.sum() / o.corner.sum())
            assert _close(r["xg_per_free_kick_against"], o.fk_xg.sum() / (o.free_kick.sum() + o.dfk.sum()))
        # ranks: 1 = best (most for, fewest against, highest share)
        for c in P["team_columns"]:
            v = pd.Series([r[c["key"]] for r in rows], dtype=float)
            exp = v.rank(ascending=c["side"] == "against", method="min")
            assert [r["ranks"][c["key"]] for r in rows] == [None if math.isnan(x) else int(x) for x in exp], (s, c["key"])
        # group averages and top-5 cards
        tt = T[T["rank"] <= 10]
        bb = T[T["rank"] > 10]
        assert _close(P["seasons_data"][s]["half_share"]["top"], tt.sp_xg.sum() / tt.npxg.sum())
        assert _close(P["seasons_data"][s]["half_share"]["bottom"], bb.sp_xg.sum() / bb.npxg.sum())
        assert P["seasons_data"][s]["best_attack"] == [int(x) for x in T.sp_xg_p90.sort_values(ascending=False, kind="stable").index[:5]]
        assert P["seasons_data"][s]["best_defence"] == [int(x) for x in T.sp_xg_against_p90.sort_values(kind="stable").index[:5]]


@built
@computed
def test_headline_read_from_saved_summary():
    H = rd("setpieces.json")["headline"]
    S = json.loads((V6 / "setpiece_summary.json").read_text(encoding="utf-8"))["hypothesis"]["xg"]
    exp = (f"Bottom-half teams get {100 * S['bottom_half_share']:.1f}% of their chance quality (npxG) from set pieces vs {100 * S['top_half_share']:.1f}% "
           f"for top-half teams ({100 * S['difference']:+.1f} points, 90% range {100 * S['lo90']:.1f} to {100 * S['hi90']:.1f}).")
    assert H["text"] == exp
    assert H["text"] == "Bottom-half teams get 26.9% of their chance quality (npxG) from set pieces vs 23.5% for top-half teams (+3.5 points, 90% range 1.7 to 5.2)."
    D = rd("setpieces.json")
    assert "penalties are excluded" in D["definition"] and "throw-ins into the box" in D["definition"]
    assert D["seasons"] == SEASONS and re.match(r"\d{4}-\d\d-\d\d$", D["data_to"])


# ---------------------------------------------------------------------------------------------- 1.3 players
@built
@computed
def test_player_boards_match_source_and_relevance():
    P = rd("setpieces.json")
    REL = rd("relevance.json")["set_pieces"]
    spp = pd.read_parquet(V6 / "setpiece_players.parquet")
    ages = pd.read_parquet(APP / "data" / "player_ages.parquet").set_index("player_id").age.to_dict()
    for s in SEASONS:
        src = spp[spp.scope == s].set_index("player_id")
        for p in P["seasons_data"][s]["players"]:
            r = src.loc[p["player_id"]]
            assert p["minutes"] == int(round(r.minutes))
            assert p["age"] == (int(ages[p["player_id"]]) if p["player_id"] in ages else None)
            rel = set(REL[p["group"]])
            for k, v in p["values"].items():
                assert TOTALS.get(k, k) in rel, (p["name"], p["group"], k)                       # no position-irrelevant measure
                if k in TOTALS:
                    assert v == int(r[k]), (p["name"], k)
                else:
                    assert _close(v, r[k]), (p["name"], k, v, r[k])
            assert p["tab"] == f"/player/{p['player_id']}/setpieces?season={s}"
    for b, B in P["boards"].items():
        for c in B["columns"]:
            assert c["status"] in ("used", "noisy", "count")
    assert P["boards"]["defenders"]["groups"] == ["CB", "DM/CM"]            # v6.3: goalkeepers moved to their own board
    assert P["boards"]["goalkeepers"]["groups"] == ["GK"]
    assert next(c for c in P["boards"]["targets"]["columns"] if c["key"] == "sp_goals_p90_shrunk")["status"] == "noisy"


@built
def test_filters_return_only_matching_players():
    """The page filters by position, club, age range and minutes (900+ by default); the browser pass checks the rendered rows.
    Here: every row carries the fields the filters use, and the same filter on the payload gives only matching players."""
    D = rd("setpieces.json")["seasons_data"]["2025-26"]
    for p in D["players"]:
        assert isinstance(p["minutes"], int) and isinstance(p["team_id"], int) and p["group"] in ("GK", "CB", "FB", "DM/CM", "AM", "W", "ST")
        assert p["age"] is None or isinstance(p["age"], int)
    sel = [p for p in D["players"] if p["group"] == "CB" and p["minutes"] >= 1500 and p["age"] is not None and p["age"] <= 25]
    assert sel and all(p["group"] == "CB" and p["minutes"] >= 1500 and p["age"] <= 25 for p in sel)
    assert {tid for tid, _ in D["clubs"]} == {p["team_id"] for p in D["players"]}
    js = (WEB / "pages" / "set_pieces.js").read_text(encoding="utf-8")
    for f in ("p.minutes >= (st.min || 0)", "p.group === st.group", "String(p.team_id) === st.club", "p.age >= st.age_min", "p.age <= st.age_max", 'int("min", 900)'):
        assert f in js, f


@built
def test_page_shows_no_raw_values():
    bad = re.compile(r"\b(None|null|NaN|nan|undefined)\b")

    def walk(o):
        if isinstance(o, dict):
            for v in o.values():
                yield from walk(v)
        elif isinstance(o, list):
            for v in o:
                yield from walk(v)
        elif isinstance(o, str):
            yield o
        elif isinstance(o, float):
            assert math.isfinite(o)
    for t in walk(rd("setpieces.json")):
        assert not bad.search(t), t
    D = rd("setpieces.json")
    for B in D["boards"].values():                                   # column labels are plain words, not keys
        for c in B["columns"]:
            assert "_" not in c["label"], c["label"]
    for c in D["team_columns"]:
        assert "_" not in c["label"]


# ---------------------------------------------------------------------------------------------- routes, endpoints, links
@built
def test_set_pieces_route_and_endpoint(client):
    for p in ("/set-pieces", "/set-pieces?tab=players&board=targets", "/set-pieces?tab=teams&season=2024-25"):
        r = client.get(p)
        assert r.status_code == 200 and "text/html" in r.headers["content-type"]
    for s in SEASONS:
        J = client.get(f"/api/v6/setpieces?season={s}").json()
        assert J["season"] == s and len(J["teams"]) == 20 and J["players"] and J["headline"]["text"]
    assert client.get("/api/v6/setpieces").json()["season"] == "2025-26"
    main = (WEB / "main.js").read_text(encoding="utf-8")
    assert '"set-pieces": () => import("./pages/set_pieces.js")' in main and '"set-pieces": "setpieces"' in main
    html = (APP / "web" / "index.html").read_text(encoding="utf-8")
    nav = re.findall(r">([A-Z ]+)</a>", re.search(r'id="modes-nav".*?</nav>', html, re.S).group(0))
    assert nav.index("SET PIECES") == nav.index("TRANSFER ROOM") + 1 and nav[nav.index("SET PIECES") + 1] == "RESULTS"


def test_static_export_includes_set_pieces():
    import export_static as ex
    src = (ROOT / "src" / "export_static.py").read_text(encoding="utf-8")
    assert 'f"/v6/setpieces?season={s}"' in src
    assert ex.SEASONS == SEASONS or set(SEASONS) <= set(ex.SEASONS)


@built
def test_links_resolve(client):
    D = rd("setpieces.json")
    players = rd("players.json")
    teams = rd("teams.json")
    for s in SEASONS:
        S = D["seasons_data"][s]
        for t in S["teams"]:
            assert f"{s}:{t['team_id']}" in teams                         # club page has its v6 set-piece section
        for p in S["players"][:: max(1, len(S["players"]) // 40)]:
            assert str(p["player_id"]) in players
            J = client.get(f"/api/v6/player/{p['player_id']}?season={s}").json()
            assert J["setpieces"]["season"] is not None
    v6 = (WEB / "pages" / "v6.js").read_text(encoding="utf-8")
    assert "See all set pieces" in v6 and "/set-pieces?tab=players&board=" in v6 and "/set-pieces?tab=teams&season=" in v6
    club = (WEB / "pages" / "club.js").read_text(encoding="utf-8")
    assert 'id: "setpieces"' in club and 'location.hash === "#setpieces"' in club
    M = rd("models.json")
    card = next(c for c in M["cards"] if c["id"] == "v6-setpieces")
    assert card["page_href"] == "/set-pieces"
    assert "c.page_href" in (WEB / "pages" / "model_results.js").read_text(encoding="utf-8")


# ---------------------------------------------------------------------------------------------- 2.1 goalkeepers' tactic fit hidden
@built
@computed
def test_gk_tactic_fit_hidden_everywhere(client):
    tf = pd.read_parquet(V6 / "tactic_fit_a2.parquet")
    assert (tf.group == "GK").any()                                    # values kept in the data file
    players = rd("players.json")
    gks = [(pid, s) for pid, v in players.items() for s, g in v.get("groups", {}).items() if g == "GK"]
    assert gks
    for pid, s in gks:
        v = players[pid]
        assert not v.get("tactic_fit", {}).get(s), (pid, s)
        assert v["tactic_fit_hidden"][s] == GK_MSG
    pid, s = next((p, s) for p, s in gks if s == "2025-26")
    J = client.get(f"/api/v6/player/{pid}?season={s}").json()
    assert J["tactic_fit"] == [] and J["tactic_fit_hidden"] == GK_MSG
    L = rd("lists.json")
    gk_ids = {int(p) for p, s in gks}
    for s, rows in L["seasons"].items():
        for k, r in rows.items():
            if int(k.split(":")[0]) in gk_ids and players[k.split(":")[0]].get("groups", {}).get(s) == "GK":
                assert not r.get("fit"), k
    assert L["meta"]["gk_fit_message"] == GK_MSG
    for k, T in rd("teams.json").items():
        for tac, lst in ((T.get("tactics") or {}).get("best") or {}).items():
            for x in lst:
                assert "GK" not in x.get("slot", "") and x.get("slot_label") != "Goalkeeper", (k, x)
    v6 = (WEB / "pages" / "v6.js").read_text(encoding="utf-8")
    assert "V.tactic_fit_hidden" in v6
    assert "gk_fit_message" in (WEB / "pages" / "profile.js").read_text(encoding="utf-8")
    assert (WEB / "pages" / "transfer_room.js").read_text(encoding="utf-8").count("gk_fit_message") == 2


# ---------------------------------------------------------------------------------------------- 2.3 borderline label
@built
def test_borderline_label_wherever_the_list_appears():
    M = rd("models.json")
    if not M["pressure"]["any_list"]:
        pytest.skip("no pressure list shown")
    assert M["pressure"]["borderline"] == {"progressive actions": BORDER}
    card = next(c for c in M["cards"] if c["id"] == "v6-pressure")
    assert BORDER in json.dumps(card, ensure_ascii=False)
    perf = rd("lists.json")["meta"]["pressure_performers"]
    for m in perf:
        if m.get("rows"):
            assert m["borderline"] == BORDER, m["measure"]
    pr = [r for v in rd("players.json").values() for r in v.get("pressure", []) if r.get("performs")]
    assert pr and all(r["borderline"] == BORDER for r in pr if r["measure"] == "prog_actions")
    assert "r.borderline" in (WEB / "pages" / "v6.js").read_text(encoding="utf-8")
    assert "m.borderline" in (WEB / "pages" / "transfer_room.js").read_text(encoding="utf-8")
    rep = (ROOT / "src" / "report" / "content7.py").read_text(encoding="utf-8")
    assert "Borderline: reliability" in rep and "a confirmatory test is pending" in rep


# ---------------------------------------------------------------------------------------------- 4.1 browser pass
def test_browser_checks_v62():
    f = ROOT / "reports" / "app_screens" / "v6_2" / "checks.json"
    if not f.exists():
        pytest.skip("run python app/screens_v62.py")
    R = json.loads(f.read_text(encoding="utf-8"))
    assert R["external_requests"] == 0 and R["console_errors"] == 0
    assert R["summary"]["pages_with_problems"] == 0, R["failures"]
    names = {k.split("|")[0] for k in R["pages"]}
    for n in ("sp_teams", "sp_teams_reload", "sp_takers", "sp_targets", "sp_defenders", "sp_filtered", "sp_filtered_reload", "gk_another", "saka_setpieces",
              "club_setpieces", "transfer", "models_setpieces", "interaction"):
        assert n in names, n
    for w in (1440, 390):
        for v in ("scout", "analyst"):
            assert f"reports/app_screens/v6_2/sp_teams_{w}_{v}.png" in R["screenshots"]
