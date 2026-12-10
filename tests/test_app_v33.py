"""App v3.3: full position profiles (I1, I2), PAR panels and club-specific values (I3), bargains with wages, age filter and current club (I4),
no raw keys or empty values (I5; the browser part is read from reports/app_screens/v3_3/checks.json when present)."""
import json
import random
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "app"
sys.path.insert(0, str(APP))
sys.path.insert(0, str(ROOT / "src"))
REL = json.loads((APP / "data" / "positions_v31" / "relevance_final.json").read_text(encoding="utf-8"))
LABELS = json.loads((APP / "content" / "metric_labels.json").read_text(encoding="utf-8"))["metrics"]
BARG = APP / "data" / "market" / "bargains.json"
market = pytest.mark.skipif(not BARG.exists(), reason="market values not entered")
PLAYERS = {"Wharton": (430774, "DM/CM"), "Bruno": (123761, "AM"), "Rice": (332325, "DM/CM"), "Saka": (367185, "W"), "Raya": (276366, "GK"),
           "Gabriel": (334087, "CB"), "Haaland": (315227, "ST")}
USED_N = {"GK": 12, "CB": 33, "FB": 31, "DM/CM": 31, "AM": 27, "W": 26, "ST": 19}
EMPTY = re.compile(r"\bNone\b|\bnull\b|\bNaN\b")


@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient
    import server
    return TestClient(server.app)


def strings(o):
    if isinstance(o, dict):
        for v in o.values():
            yield from strings(v)
    elif isinstance(o, list):
        for v in o:
            yield from strings(v)
    elif isinstance(o, str):
        yield o


# ---------------------------------------------------------------------------------------------- G1: one label map
def test_every_relevance_metric_has_a_label():
    keys = {m for g in REL["groups"].values() for m in list(g["used"]) + list(g["noisy"])}
    assert keys <= set(LABELS)
    for k in keys:
        assert LABELS[k]["label"] and LABELS[k]["label"] != k and "_" not in LABELS[k]["label"]
        assert LABELS[k]["meaning"]
    assert LABELS["gk_claims_punches_p90"]["label"] == "Claims and punches per 90"
    assert LABELS["interceptions_own_half_p90"]["label"] == "Interceptions in own half per 90"
    assert LABELS["gains_p90"]["label"] == "Value gained per 90"
    assert LABELS["losses_size_p90"]["label"] == "Value lost per 90"


# ---------------------------------------------------------------------------------------------- I1: All measures = USED, noisy list matches
@pytest.mark.parametrize("name", list(PLAYERS))
def test_all_measures_equal_used(client, name):
    pid, g = PLAYERS[name]
    P = client.get(f"/api/v33/profile/{pid}?season=2025-26").json()
    assert P["group"] == g
    used = [m["key"] for c in P["categories"] for m in c["measures"]]
    assert sorted(used) == sorted(REL["groups"][g]["used"]) and len(used) == USED_N[g]
    assert sorted(m["key"] for m in P["noisy"]) == sorted(REL["groups"][g]["noisy"])
    for m in P["used"] + P["noisy"]:
        assert m["label"] == LABELS[m["key"]]["label"]                  # the one label map, never a raw key
        if m["direction"] == "higher is bad" and m["percentile"] is not None:
            assert m["bar"] == pytest.approx(100 - m["percentile"]) and m["flipped"]
        if m["context"]:
            assert m["category"] == "Context"
    assert P["pool_text"].startswith(f"Compared with {P['pool_n']} ") and "900+ minutes in 2025-26" in P["pool_text"]
    assert len(P["strengths"]) == min(5, len(P["strengths"])) and len(P["risks"]) <= 2
    if g == "GK":
        gp = next(m for m in P["used"] if m["key"] == "gk_goals_prevented_p90")
        assert gp["range"] and "90% likely range" in gp["range"]["text"] and "noisy over one season" in gp["range"]["text"]


def test_reliability_words(client):
    import v33
    assert v33.rel_word(0.85) == "very reliable" and v33.rel_word(0.7) == "reliable" and v33.rel_word(0.45) == "fairly reliable"


def test_small_sample_badge_and_season_pool(client):
    P = client.get("/api/v33/profile/279379?season=2025-26").json()          # Gabriel Jesus, 502 minutes
    assert P["small_sample"] and P["small_sample_text"]
    a = client.get("/api/v33/profile/430774?season=2025-26").json()
    b = client.get("/api/v33/profile/430774?season=2024-25").json()
    assert a["pool_n"] != b["pool_n"] and "2024-25" in b["pool_text"]


# ---------------------------------------------------------------------------------------------- I2: percentiles recomputed independently
def test_percentiles_match_independent_recompute(client):
    U = pd.read_parquet(APP / "data" / "positions_v31" / "unit_metrics_v31.parquet")
    M = pd.read_parquet(ROOT / "data" / "positions" / "player_season_metrics.parquet", columns=["season", "player_id", "team_id", "aerial_win_pct"])
    U = U.merge(M, on=["season", "player_id", "team_id"], how="left")
    S = U[U.season == "2025-26"]
    rng = random.Random(33)
    picks = rng.sample(sorted(S[S.minutes >= 900].player_id.unique().tolist()), 5)
    for pid in picks:
        P = client.get(f"/api/v33/profile/{pid}?season=2025-26").json()
        x = S[S.player_id == pid].sort_values("minutes").iloc[-1]
        peers = S[(S.group == x.group) & (S.minutes >= 900)]
        for m in P["used"]:
            v = x[m["key"]]
            if pd.isna(v):
                assert m["percentile"] is None
                continue
            col = peers[m["key"]].dropna().to_numpy(float)
            want = 100 * ((col < v).sum() + 0.5 * (col == v).sum()) / len(col)
            assert m["percentile"] == pytest.approx(want), (pid, m["key"])


# ---------------------------------------------------------------------------------------------- G5 / G6
def test_compare_three_players(client):
    C = client.get("/api/v33/compare?ids=430774,332325,402596&season=2025-26").json()
    assert C["group"] == "DM/CM" and len(C["rows"]) == 31 and len(C["players"]) == 3
    assert C["summary"].startswith("Wharton leads on ")
    n = sum(1 for r in C["rows"] if r["leader"] is not None and r["key_measure"])     # v5: leads are counted on key measures
    assert sum(C["leads"].values()) == n and C["summary"].endswith(f"of {C['n_key']} key measures")
    W = client.get("/api/v33/compare?ids=430774,123761&season=2025-26").json()
    assert any("Fernandes is compared using central midfielder measures" in w for w in W["warnings"])


def test_players_table_filters(client):
    T = client.get("/api/v33/players?group=CB&season=2025-26&age_min=25&age_max=30").json()
    assert T["rows"] and all(25 <= r["age"] <= 30 for r in T["rows"])
    assert [c["key"] for c in T["columns"]] == list(REL["groups"]["CB"]["used"])
    km = json.loads((ROOT / "config" / "key_measures_v1.json").read_text(encoding="utf-8"))["rules"]["groups"]["CB"]
    assert T["default_columns"] == [m["metric"] for m in km]                           # v5: default columns are the key measures
    assert "aerials_won_p90" in T["rows"][0]["cells"]


def test_ovr_explained(client):
    P = client.get("/api/v33/profile/430774?season=2025-26").json()
    o = P["ovr"]
    import pandas as pd
    o3 = pd.read_parquet(APP / "data" / "ovr_v3" / "ovr_v3.parquet")                  # v5: OVR is OVR v3; the old 99 is the on-ball value rating
    w = o3[(o3.player_id == 430774) & (o3.season == "2025-26")].iloc[0]
    pool = o3[(o3.season == "2025-26") & (o3.group == "DM/CM") & o3.peer].c_star.dropna()
    pct = 100.0 * ((pool < w.c_star).sum() + 0.5 * (pool == w.c_star).sum()) / len(pool)
    assert o["ovr"] == round(w.ovr_v3) and o["n_peers"] == 77 and o["ovr_pct"] == pytest.approx(pct) and o["version"] == "v3"
    assert o["onball"]["rating"] == 99
    assert "position" in o["rule"].lower() and o["card_line"]


# ---------------------------------------------------------------------------------------------- I3: PAR panels and club values
def test_departure_modes_and_picks_differ(client):
    D = client.get("/api/v3/departure?player=430774&season=2025-26&team_id=162").json()
    pts = {s["mode"]: s["analyst"].get("points") for s in D["sentences"]}
    P = client.get("/api/v3/player/430774?season=2025-26").json()
    assert pts["replacement"] == pytest.approx(P["par"]["value"])        # the default (league standard) = the headline PAR
    assert len({round(pts[m], 3) for m in ("replacement", "average", "next")}) == 3
    a = client.get("/api/v3/departure?player=430774&season=2025-26&team_id=162&replacement=332325").json()
    b = client.get("/api/v3/departure?player=430774&season=2025-26&team_id=162&replacement=344166").json()
    sa = next(s for s in a["sentences"] if s["mode"] == "named")
    sb = next(s for s in b["sentences"] if s["mode"] == "named")
    assert sa["analyst"]["points"] != pytest.approx(sb["analyst"]["points"])
    assert "Declan Rice" in sa["scout"] and "Daichi Kamada" in sb["scout"]
    assert sa["analyst"]["minutes"] == pytest.approx(sb["analyst"]["minutes"])  # same minutes


@pytest.mark.parametrize("pid,low,high", [(430774, ("Arsenal", 2.7), ("Sunderland", 5.4)), (123761, ("Brentford", 1.8), ("Nottingham Forest", 7.1)),
                                          (332325, ("Man City", 1.3), ("Sunderland", 4.1))])
def test_club_values_match_file(client, pid, low, high):
    C = client.get(f"/api/v33/club-values/{pid}").json()
    T = pd.read_parquet(APP / "data" / "club_value" / "amendment2" / "club_value.parquet")
    T = T[T.player_id == pid].set_index("team")
    assert len(C["rows"]) == 20
    vals = [r for r in C["rows"] if r["points"] is not None]
    assert [r["points"] for r in vals] == sorted([r["points"] for r in vals], reverse=True)
    assert vals[0]["team"] == high[0] and round(vals[0]["points"], 1) == high[1]
    assert vals[-1]["team"] == low[0] and round(vals[-1]["points"], 1) == low[1]
    for r in vals:
        assert r["points"] == pytest.approx(float(T.loc[r["team"], "club_points"]))
    assert sum(r["is_current"] for r in C["rows"]) == 1
    assert len({round(r["points"], 2) for r in vals}) > 1
    for r in C["rows"]:
        if r["formation_gap"]:
            assert r["text"] == f"No {C['noun']} slot in their formation"


def test_simulator_reads_the_same_file(client):
    C = client.get("/api/v33/club-values/430774").json()
    for r in [x for x in C["rows"] if x["points"] is not None][:3]:
        S = client.get(f"/api/v3/simulate?player=430774&club={r['team_id']}").json()
        adds = next(b for b in S["beats"] if b["id"] == "adds")
        assert adds["analyst"]["club_points"] == pytest.approx(r["points"])


# ---------------------------------------------------------------------------------------------- I4: bargains
@market
def test_total_cost_is_fee_plus_52_weeks(client):
    B = client.get("/api/v3/bargains").json()
    M = json.loads(BARG.read_text(encoding="utf-8"))
    assert B["include_wages"] is True
    rng = random.Random(4)
    for r in rng.sample([r for r in B["rows"] if not r["wage_missing"]], 5):
        e = M["players"][str(r["player_id"])]
        wk = e["weekly_wage"] * (M["eur_to_gbp"] if e.get("wage_currency") == "EUR" else 1.0)
        assert r["total_gbp"] == pytest.approx(r["fee_gbp"] + 52 * wk)
        assert r["pts_per_10m"] == pytest.approx(r["par38"] / (r["total_gbp"] / 1e7))
    vals = [r["pts_per_10m"] for r in B["rows"]]
    assert vals == sorted(vals, reverse=True)
    F = client.get("/api/v3/bargains?wages=0").json()
    assert F["include_wages"] is False
    for r in F["rows"][:5]:
        assert r["pts_per_10m"] == pytest.approx(r["par38"] / (r["fee_gbp"] / 1e7))
    assert B["coverage"].startswith(f"Ranked among {B['n_ranked']} players with an estimated value (")


@market
def test_missing_wage_ranks_on_fee(client):
    import v3
    M = v3.market_data()
    for e in M["players"].values():
        if "value_for_money_total" in e and e.get("wage_missing"):
            assert e["value_for_money_total"] == pytest.approx(e["value_for_money"])


@market
@pytest.mark.parametrize("q,lo,hi", [("age_max=24", None, 24), ("age_min=25&age_max=30", 25, 30), ("age_min=31", 31, None), ("age_min=18&age_max=30", 18, 30)])
def test_age_filter(client, q, lo, hi):
    A = client.get("/api/v3/bargains").json()
    B = client.get(f"/api/v3/bargains?{q}").json()
    assert B["rows"] and B["n_ranked"] == A["n_ranked"] == len(A["rows"])
    assert B["showing"] == f"Showing {len(B['rows'])} of {A['n_ranked']} ranked players"
    for r in B["rows"]:
        assert (lo is None or r["age"] >= lo) and (hi is None or r["age"] <= hi)
    T = client.get(f"/api/v3/transfer?season=2025-26&{q}").json()
    for r in T["rows"]:
        assert (lo is None or r["age"] >= lo) and (hi is None or r["age"] <= hi)


@market
def test_no_gem_at_a_big_six_club_by_current_club(client):
    import v3
    big6 = set(v3.v3().cfg["big_six"])
    T = client.get("/api/v3/transfer?season=2025-26").json()
    assert all(r["club_now"] not in big6 for r in T["rows"])
    signed = {s["player_name"]: s for s in T["signed"]}
    assert signed["Elliot Anderson"]["text"] == "already signed by Man City"
    assert signed["Mateus Fernandes"]["text"] == "already signed by Tottenham"


@market
def test_bargain_story_is_30_or_under(client):
    H = client.get("/api/v3/hub").json()
    s = next(x for x in H["stories"] if x["id"] == "bargain")
    B = client.get("/api/v3/bargains?age_max=30").json()
    top = next(r for r in B["rows"] if r["pts_per_10m"] > 0)
    assert s["analyst"]["player_id"] == top["player_id"] and top["age"] <= 30


@market
def test_no_left_the_premier_league_wording(client):
    for path in ["/api/v3/bargains", "/api/v3/player/108226", "/api/v3/transfer"]:
        body = json.dumps(client.get(path).json(), ensure_ascii=False)
        assert "Left the Premier League" not in body
    P = client.get("/api/v3/player/108226").json()
    if P.get("status_flag", {}).get("excluded"):
        assert P["status_flag"]["text"] == "No 2026-27 minutes" and "source lists him at" in P["status_flag"]["detail"]


# ---------------------------------------------------------------------------------------------- I5: no raw keys or empty values
@pytest.mark.parametrize("path", ["/api/v33/profile/430774", "/api/v33/profile/276366", "/api/v33/compare?ids=430774,332325,402596",
                                  "/api/v33/club-values/123761", "/api/v3/bargains", "/api/v3/transfer"])
def test_no_empty_values_in_text(client, path):
    D = client.get(path).json()
    for s in strings(D):
        assert not EMPTY.search(s), (path, s[:120])


def test_rendered_labels_are_never_raw_keys(client):
    for pid, _ in PLAYERS.values():
        P = client.get(f"/api/v33/profile/{pid}").json()
        for m in P["used"] + P["noisy"]:
            assert m["label"] != m["key"] and "_" not in m["label"]


def test_browser_checks():
    f = ROOT / "reports" / "app_screens" / "v3_3" / "checks.json"
    if not f.exists():
        pytest.skip("run python app/screens_v33.py")
    R = json.loads(f.read_text(encoding="utf-8"))
    assert R["summary"]["pages_with_problems"] == 0, R["summary"]["problems"]
    assert R["summary"]["external_requests"] == 0
    I = R["interactive"]
    for k, v in I.items():
        assert v["headline"] is not None
        assert f"{abs(v['headline']):.1f}" in v["left"].replace("−", "-") or "likely between" in v["left"]   # same number in both panels
    assert I["replacement"]["title"] == "Points above a fringe player" and "league standard" in I["replacement"]["baseline"]
    assert I["average"]["title"] == "Points above an average regular"
    assert I["next"]["title"] == "Points above Daichi Kamada"
    assert I["named:Declan Rice"]["headline"] != I["named:Daichi Kamada"]["headline"]
