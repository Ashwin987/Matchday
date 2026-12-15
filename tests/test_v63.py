"""v6.3 tests: the season's club on every v6 output (mid-season movers: the club with the most minutes, plus a note), the goalkeepers'
set-piece board, chart labelling (sample in every subtitle), the chart inventory and the shared interaction layer. The browser checks
(app/screens_v63.py) are read from their saved results."""
import json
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
WEB = APP / "web" / "js"
UNITS = ROOT / "data" / "positions" / "units.parquet"
built = pytest.mark.skipif(not (APPV6 / "setpieces.json").exists(), reason="app/data/v6 not built")
units_ok = pytest.mark.skipif(not UNITS.exists(), reason="units.parquet not present")
SEASONS = ["2024-25", "2025-26", "2026-27"]
MARTINEZ, VILLA, CHELSEA = 102248, 24, 15
STRAND_LARSEN, WOLVES = 333048, 161
INV = json.loads((ROOT / "tests" / "chart_inventory.json").read_text(encoding="utf-8"))


def rd(n):
    return json.loads((APPV6 / n).read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient
    import server
    return TestClient(server.app)


@pytest.fixture(scope="module")
def stints():
    u = pd.read_parquet(UNITS)
    return u.groupby(["season", "player_id", "team_id"], as_index=False).minutes.sum()


def main_club(stints, season, pid):
    s = stints[(stints.season == season) & (stints.player_id == pid)].sort_values("minutes", ascending=False)
    return None if s.empty else int(s.iloc[0].team_id)


# ---------------------------------------------------------------------------------------------- 4.1 season's club
@built
@units_ok
def test_martinez_2025_26_is_aston_villa_everywhere(client, stints):
    assert main_club(stints, "2025-26", MARTINEZ) == VILLA
    P = rd("players.json")[str(MARTINEZ)]
    assert P["club"]["2025-26"]["team"] == "Aston Villa" and P["club"]["2025-26"]["team_id"] == VILLA and not P["club"]["2025-26"]["also_note"]
    assert client.get(f"/api/v6/player/{MARTINEZ}?season=2025-26").json()["club"]["team"] == "Aston Villa"
    assert client.get(f"/api/v3/player/{MARTINEZ}?season=2025-26&view=scout").json()["team"] == "Aston Villa"
    assert client.get(f"/api/v33/profile/{MARTINEZ}?season=2025-26").json()["team"] == "Aston Villa"
    sp = rd("setpieces.json")["seasons_data"]["2025-26"]["players"]
    row = next(p for p in sp if p["player_id"] == MARTINEZ)
    assert row["team"] == "Aston Villa" and row["team_id"] == VILLA and row["group"] == "GK"
    for tid in (VILLA, CHELSEA):                                                  # the club page squad lists come from the season's units
        sq = client.get(f"/api/v3/club/{tid}?season=2025-26").json()
        ids = json.dumps(sq)
        assert (f'"player_id": {MARTINEZ}' in ids) == (tid == VILLA), tid
    assert not any(x["player_id"] == MARTINEZ for x in rd("teams.json")[f"2025-26:{CHELSEA}"]["setpieces"]["takers"] + rd("teams.json")[f"2025-26:{CHELSEA}"]["setpieces"]["targets"])
    L = rd("lists.json")["seasons"]["2025-26"]
    assert not any(k.startswith(f"{MARTINEZ}:") and not k.endswith(f":{VILLA}") for k in L)


@built
@units_ok
def test_best_takers_and_targets_played_for_the_club_that_season(stints):
    played = set(zip(stints.season, stints.player_id.astype(int), stints.team_id.astype(int)))
    T = rd("teams.json")
    n = 0
    for k, v in T.items():
        s, tid = k.split(":")
        for x in (v.get("setpieces") or {}).get("takers", []) + (v.get("setpieces") or {}).get("targets", []):
            assert (s, x["player_id"], int(tid)) in played, (k, x["name"])
            n += 1
    assert n > 100


@built
@units_ok
def test_every_player_season_club_is_the_most_minutes_club(stints):
    P = rd("players.json")
    multi = stints.groupby(["season", "player_id"]).team_id.nunique()
    checked = movers = 0
    for (s, pid), k in multi.items():
        c = (P.get(str(int(pid))) or {}).get("club", {}).get(s)
        if c is None:
            continue
        assert c["team_id"] == main_club(stints, s, pid), (s, pid)
        assert bool(c["also_note"]) == (k > 1), (s, pid)
        checked += 1
        movers += k > 1
    assert checked > 1000 and movers >= 20


@built
def test_mid_season_mover_shows_main_club_and_note(client):
    c = client.get(f"/api/v6/player/{STRAND_LARSEN}?season=2025-26").json()["club"]
    assert c["team"] == "Wolves" and c["team_id"] == WOLVES
    assert c["also_note"].startswith("Also played for Crystal Palace") and "that season" in c["also_note"]
    sp = next(p for p in rd("setpieces.json")["seasons_data"]["2025-26"]["players"] if p["player_id"] == STRAND_LARSEN)
    assert sp["team"] == "Wolves" and "Crystal Palace" in sp["also_note"]
    js = (WEB / "pages" / "set_pieces.js").read_text(encoding="utf-8")
    assert "p.also_note" in js and "data-also" in js
    v6 = (WEB / "pages" / "v6.js").read_text(encoding="utf-8")
    assert "also_note" in v6


@built
def test_goalkeepers_only_on_the_goalkeepers_board():
    S = rd("setpieces.json")
    B = S["boards"]
    assert B["goalkeepers"]["groups"] == ["GK"] and "GK" not in sum((B[b]["groups"] for b in ("takers", "targets", "defenders")), [])
    gk_keys = {c["key"] for c in B["goalkeepers"]["columns"]}
    assert {"sp_gk_claims", "sp_gk_claims_p90"} <= gk_keys and B["goalkeepers"]["default_sort"] == "sp_gk_claims_p90"
    other = {c["key"] for b in ("takers", "targets", "defenders") for c in B[b]["columns"]}
    for s in SEASONS:
        for p in S["seasons_data"][s]["players"]:
            if p["group"] == "GK":
                assert set(p["values"]) <= gk_keys, (s, p["name"], set(p["values"]) - gk_keys)
            else:
                assert not ({"sp_gk_claims", "sp_gk_claims_p90"} & set(p["values"])), (s, p["name"])
                assert set(p["values"]) <= other | gk_keys
    assert sum(p["group"] == "GK" for p in S["seasons_data"]["2025-26"]["players"]) >= 20
    assert '"goalkeepers"' in (WEB / "pages" / "set_pieces.js").read_text(encoding="utf-8")


# ---------------------------------------------------------------------------------------------- 2.2 labelling
@built
def test_headline_states_its_sample_and_pooled_check_matches():
    S = rd("setpieces.json")
    assert S["headline"]["sample"] == "2024-25 and 2025-26 pooled"
    assert abs(S["pooled_check"]["top"] - S["headline"]["top"]) < 6e-4 and abs(S["pooled_check"]["bottom"] - S["headline"]["bottom"]) < 6e-4
    js = (WEB / "pages" / "set_pieces.js").read_text(encoding="utf-8")
    for s in ('"data-sp": "sample"', '"data-sp": "chart-sub"', '"data-sp": "pooled-note"', "The headline figure pools both seasons", "legendToggle("):
        assert s in js, s
    for s in SEASONS:
        assert set(S["seasons_data"][s]["half_share"]) >= {"top", "bottom"}


# ---------------------------------------------------------------------------------------------- 3.1 / 3.2 inventory and the interaction layer
def test_chart_inventory_is_complete_and_points_at_real_code():
    C = INV["charts"]
    ids = [c["id"] for c in C]
    assert len(ids) == len(set(ids)) and len(C) >= 60
    for c in C:
        f = ROOT / c["file"]
        assert f.exists(), c["file"]
        key = re.search(r'="([^"]+)"', c["sel"]).group(1)
        src = f.read_text(encoding="utf-8")
        assert key in src or key.rsplit("-", 1)[0] + "-" in src, c["id"]                    # literal id, or built from a prefix (model-, finding-, map-chances-)
        assert c["path"].startswith("/") and c["sel"] and c["type"]
    assert "Hub simulator" in INV["not_charts"]


def test_interaction_layer_is_local_and_wired():
    js = (WEB / "chart_interact.js").read_text(encoding="utf-8")
    for s in ("pointerover", "pointerdown", "keydown", "Escape", "data-legend-series", "data-ci-guide", "MutationObserver", "role: \"tooltip\""):
        assert s in js, s
    main = (WEB / "main.js").read_text(encoding="utf-8")
    assert "installCharts()" in main and "enhanceCharts(" in main and "hideTip()" in main
    for f in list(WEB.rglob("*.js")):
        if "archive" in f.parts:
            continue
        t = f.read_text(encoding="utf-8")
        assert not re.search(r"(?:import|from)\s+[\"']https?://", t), f.name                   # no CDN modules
        assert "<script src=\"http" not in t
    m = (WEB / "meanings.js").read_text(encoding="utf-8")
    labels = json.loads((APP / "content" / "metric_labels.json").read_text(encoding="utf-8"))["metrics"]
    names = [v["label"] for v in labels.values() if v.get("meaning")]
    found = sum(1 for n in names if json.dumps(n.lower(), ensure_ascii=False) in m)
    assert found >= 0.9 * len(names), (found, len(names))


def test_chart_files_use_data_ci_not_raw_values():
    for f in ["svg.js", "ui.js", "pages/players.js", "pages/profile.js", "pages/player.js", "pages/scouting.js", "pages/movers.js", "pages/value.js",
              "pages/matches.js", "pages/model_results.js", "pages/set_pieces.js", "pages/styles.js", "pages/v6.js", "pages/club.js", "pages/findings.js"]:
        t = (WEB / f).read_text(encoding="utf-8")
        assert "data-ci" in t or "CI(" in t or "figure(" in t, f
        assert 's("title", {}, `' not in t, f                                                  # tooltips come from data-ci, not SVG titles


# ---------------------------------------------------------------------------------------------- 4.2 browser checks
def _checks(sub):
    f = ROOT / "reports" / "app_screens" / sub / "checks.json"
    if not f.exists():
        pytest.skip(f"run python app/screens_v63.py ({sub})")
    return json.loads(f.read_text(encoding="utf-8"))


def test_browser_interactivity_every_chart():
    R = _checks("v6_3")
    S = R["summary"]
    assert R["external_requests"] == 0 and S["console_errors"] == 0
    assert S["pages_with_problems"] == 0, S["problems"]
    assert S["charts_not_passing"] == [] and S["charts_passing"] == S["charts_checked"] == len(INV["charts"])
    for w in (1440, 390):
        for v in ("scout", "analyst"):
            assert any(k.endswith(f"|{w}|{v}") for k in R["pages"]), (w, v)
    assert "touch|390|scout" in R["pages"]
    tips = [r for p in R["pages"].values() for r in p["charts"].values() if r.get("tip")]
    assert tips and all(not re.search(r"\b(None|null|NaN)\b", r["tip"]) for r in tips)
    clicked = {r["id"] for p in R["pages"].values() for r in p["charts"].values() if r.get("clicked")}
    assert {"sp-reliance", "style-map", "value-top20"} <= clicked
    legends = {r["id"] for p in R["pages"].values() for r in p["charts"].values() if r.get("legend")}
    assert {"sp-reliance", "style-map"} <= legends


def test_static_interactivity_every_public_chart():
    R = _checks("v6_3_static")
    S = R["summary"]
    assert R["external_requests"] == 0 and S["console_errors"] == 0
    assert S["pages_with_problems"] == 0, S["problems"]
    assert S["charts_not_passing"] == [] and S["charts_passing"] == S["charts_checked"] == len([c for c in INV["charts"] if not c.get("local_only")])
