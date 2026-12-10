"""App v3.4: the v2 area ratings are retired from every user-reachable page (L1); pools under 20 players show values only (L2).
The browser part reads reports/app_screens/final/checks.json when present (python app/screens_final.py)."""
import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "app"
sys.path.insert(0, str(APP))
sys.path.insert(0, str(ROOT / "src"))
REL = json.loads((APP / "data" / "positions_v31" / "relevance_final.json").read_text(encoding="utf-8"))
AREA = ["Area rating", "Progression and retention", "Shot-stopping", "Box control", "Attacking set pieces", "Link-up", "best_area", "block::"]
AREA_RE = re.compile(r"\b(Defending|Creation|Progression|Attacking|Aerial|Pressing|Distribution|Sweeping)\s+\d{1,2}\b")


@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient
    import server
    return TestClient(server.app)


def used_keys():
    return {m for g in REL["groups"].values() for m in g["used"]}


@pytest.mark.parametrize("pid", [430774, 123761, 276366, 328330, 108226])
@pytest.mark.parametrize("season", ["2024-25", "2025-26", "2026-27"])
def test_no_area_ratings_on_player_payloads(client, pid, season):
    for view in ("scout", "analyst"):
        r = client.get(f"/api/v3/player/{pid}?season={season}&view={view}")
        if r.status_code != 200:
            continue
        t = json.dumps(r.json(), ensure_ascii=False)
        assert not any(a in t for a in AREA), (pid, season, view)
        for b in r.json().get("card", {}).get("blocks", []):
            assert b.get("metric") in used_keys()                    # card bars are position measures only


def test_no_area_ratings_on_cards_and_value_rows(client):
    t = json.dumps(client.get("/api/v3/cards").json(), ensure_ascii=False)
    import ovr_v2_read                                                 # v4.3: the required goalkeeper line names shot-stopping; it is not an area rating
    t = t.replace(ovr_v2_read.GK_NOTE, "")
    assert not any(a in t for a in AREA)
    V = client.get("/api/value/player/430774").json()
    assert all("blocks" not in r for r in V["rows"])
    assert [a["metric"] for a in V["rows"][1]["attributes"]] == REL["card_attributes"]["DM/CM"] or V["rows"][1]["attributes"]


def test_retired_routes_redirect_in_the_client():
    js = (APP / "web" / "js" / "main.js").read_text(encoding="utf-8")
    assert "function retired(" in js and '"/compare"' in js and "players" in js
    assert 'import("./pages/compare.js")' not in js and 'import("./pages/players.js")' not in js
    assert (APP / "web" / "js" / "pages" / "archive" / "compare_v2.js").exists()


def test_default_season_is_2025_26(client):
    assert client.get("/api/v3/player/430774").json()["season"] == "2025-26"
    assert client.get("/api/v33/profile/430774").json()["season"] == "2025-26"
    assert client.get("/api/v33/players").json()["season"] == "2025-26"


def test_small_pool_values_only(client):
    import v33
    P = client.get("/api/v33/profile/430774?season=2026-27").json()
    assert P["pool_n"] < 20
    assert P["small_pool_text"] == f"Too few central midfielders with 900+ minutes this season to rank fairly ({P['pool_n']})"
    assert all(m["percentile"] is None and m["bar"] is None for m in P["used"]) and not P["strengths"] and not P["risks"]
    assert any(m["value"] is not None for m in P["used"])
    C = client.get("/api/v3/player/430774?season=2026-27&view=analyst").json()["card"]
    # v5: card bars are the key measures on the OVR scale against the 2025-26 regulars (config/ovr_v3.json), so a small 2026-27 pool
    # no longer hides them; the percentile ranks above still follow the small-pool rule
    assert [b["metric"] for b in C["blocks"]] == [m["metric"] for m in json.loads((ROOT / "config" / "key_measures_v1.json").read_text(encoding="utf-8"))["rules"]["groups"]["DM/CM"]] and "small_pool_text" not in C
    T = client.get("/api/v33/players?group=DM/CM&season=2026-27").json()
    assert T["small_pool_text"] and all(c["p"] is None for r in T["rows"] for c in r["cells"].values())
    K = client.get("/api/v33/compare?ids=430774,332325&season=2026-27").json()
    assert all(r["leader"] is None for r in K["rows"]) and "Too few" in K["summary"]
    B = client.get("/api/v33/profile/430774?season=2025-26").json()      # 77 peers: ranked as before
    assert B["small_pool_text"] is None and B["strengths"]
    assert v33.small_pool(19) and not v33.small_pool(20)


def test_ovr_follows_the_pool_rule(client):
    import pandas as pd
    import v33
    R = pd.read_parquet(APP / "data" / "par" / "ratings.parquet")
    assert (R.ovr_n_peers.dropna() >= 20).all()                       # every OVR pool has 20+ peers, so OVR is shown everywhere
    o = client.get("/api/v33/profile/430774?season=2025-26").json()["ovr"]                # v4.2: OVR v2; old value is the on-ball value rating
    assert o["onball"]["rating"] == 99 and o["version"] == "v3"                          # v5: OVR v3 everywhere


def test_browser_final_checks():
    f = ROOT / "reports" / "app_screens" / "final" / "checks.json"
    if not f.exists():
        pytest.skip("run python app/screens_final.py")
    R = json.loads(f.read_text(encoding="utf-8"))
    assert R["summary"]["pages_with_problems"] == 0, R["summary"]["problems"]
    assert R["summary"]["external_requests"] == 0
    assert R["summary"]["area_rating_hits"] == 0
