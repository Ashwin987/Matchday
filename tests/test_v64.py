"""v6.4 tests: spending bands, eligibility, the Signing Score, the Full shortlist, the "Why he's recommended" section and the browser checks."""
import csv
import hashlib
import json
import math
import re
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
D64 = APP / "data" / "v64"
BUD = json.loads((ROOT / "config" / "club_budgets_v1.json").read_text(encoding="utf-8"))
SIG = json.loads((ROOT / "config" / "signing_score_v1.json").read_text(encoding="utf-8"))
EMPTY = re.compile(r"\b(None|null|NaN|undefined)\b")

pytestmark = pytest.mark.skipif(not (D64 / "shortlists.json").exists(), reason="run python app/build_data_v64.py")


@pytest.fixture(scope="module")
def S():
    return json.loads((D64 / "shortlists.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient
    import server
    return TestClient(server.app)


@pytest.fixture(scope="module")
def B64():
    import build_data_v64
    return build_data_v64


def strings(o):
    if isinstance(o, str):
        yield o
    elif isinstance(o, dict):
        for v in o.values():
            yield from strings(v)
    elif isinstance(o, list):
        for v in o:
            yield from strings(v)


def cands(S):
    for tid, c in S["clubs"].items():
        for s in c["sections"]:
            for x in s["candidates"]:
                yield tid, c, s, x


# ---------------------------------------------------------------------------------------------- configs and bands
def test_config_hashes_unchanged():
    H = json.loads((ROOT / "config" / "v6_4_config_hashes.json").read_text(encoding="utf-8"))["sha256"]
    for f, h in H.items():
        assert hashlib.sha256((ROOT / f).read_bytes()).hexdigest() == h, f
    assert set(H) == {"config/club_budgets_v1.json", "config/signing_score_v1.json"}


def test_bands_as_configured(S):
    """recomputed here from the inputs: squad = depth lists + current rows; 900+ 2025-26 minutes (promoted: whole squad); 1.5 x P90 fee, 1.25 x P90 wage"""
    B = json.loads((D64 / "budgets.json").read_text(encoding="utf-8"))["clubs"]
    assert len(B) == 20
    CV = pd.read_parquet(APP / "data" / "club_value" / "amendment2" / "club_value.parquet")
    u = pd.read_parquet(ROOT / "data" / "positions" / "units.parquet")
    m = u[u.season == "2025-26"].groupby("player_id").minutes.sum()
    pl = set(u[u.season == "2025-26"].team_id)
    M = json.loads((APP / "data" / "market" / "bargains.json").read_text(encoding="utf-8"))["players"]
    for tid, b in B.items():
        rows = CV[CV.team_id == int(tid)]
        sq = set(rows[rows.is_current].player_id.astype(int))
        for d in rows.depth:
            sq |= {int(x["player_id"]) for x in json.loads(d)}
        prom = int(tid) not in pl
        assert prom == b["promoted"], b["team"]
        use = [p for p in sq if prom or m.get(p, 0) >= 900]
        vals = [M[str(p)]["market_value_gbp"] / 1e6 for p in use if str(p) in M and M[str(p)].get("market_value_gbp") is not None]
        wag = [M[str(p)]["weekly_wage"] for p in use if str(p) in M and M[str(p)].get("market_value_gbp") is not None and M[str(p)].get("weekly_wage") is not None
               and not M[str(p)].get("wage_missing")]
        assert len(vals) >= 6 and len(wag) >= 6
        if b["fee_method"] == "derived":
            assert b["fee_ceiling_gbp_m"] == pytest.approx(1.5 * np.percentile(vals, 90), rel=1e-9), b["team"]
            assert b["wage_ceiling_gbp_week"] == pytest.approx(1.25 * np.percentile(wag, 90), rel=1e-9), b["team"]
            assert b["method_label"] == BUD["labels"]["derived"]
    order = sorted(B.values(), key=lambda b: -b["fee_ceiling_gbp_m"])
    for i, b in enumerate(order, 1):
        assert b["band_rank"] == i and b["top_third"] == (i <= 7)
        assert (b["fee_floor_gbp_m"] == pytest.approx(0.1 * b["fee_ceiling_gbp_m"])) if b["top_third"] else b["fee_floor_gbp_m"] is None
    tpl = list(csv.DictReader((ROOT / "data" / "market" / "club_budgets_override_template.csv").open(encoding="utf-8")))
    assert {r["club"] for r in tpl} == {b["team"] for b in B.values()} and list(tpl[0]) == BUD["overrides"]["columns"]


def test_override_replaces_values_and_is_labelled(B64, tmp_path, monkeypatch):
    V, M, CV, m2526, P, pl2526, tbl, *_ = B64.load()
    f = tmp_path / "club_budgets_override.csv"
    f.write_text("club,fee_ceiling_gbp_m,wage_ceiling_gbp_week,source,date\nBrentford,200,300000,test,2026-12-15\n", encoding="utf-8")
    monkeypatch.setattr(B64, "OVERRIDE", f)
    out, derived = B64.bands(V, M, CV, m2526, pl2526, tbl)
    b = out[189]
    assert b["fee_ceiling_gbp_m"] == 200 and b["wage_ceiling_gbp_week"] == 300000 and b["method_label"] == "set by user"
    assert b["fee_method"] == b["wage_method"] == "user" and b["override"] == {"source": "test", "date": "2026-12-15"}
    assert derived[189][0] != 200                                                                        # the template keeps the derived values
    assert out[167]["method_label"] == BUD["labels"]["derived"]
    assert b["band_rank"] == 1 and b["top_third"]                                                       # re-ranked with the override
    import v64
    c = {"team": "Brentford", "band": {**b, "fee_floor_gbp_m": b["fee_floor_gbp_m"]}}
    assert v64.band_block(c, "scout")["set_by_user"] and "set by user" in v64.band_block(c, "scout")["text"]


def test_within_stretch_boundaries(B64):
    a = B64.afford
    assert a(50.0, 100000, 50.0, 100000) == "within"                       # equal to both ceilings: within
    assert a(50.01, 100000, 50.0, 100000) == "stretch"
    assert a(62.5, 125000, 50.0, 100000) == "stretch"                      # exactly 25% above both: stretch
    assert a(62.51, 100000, 50.0, 100000) is None and a(10.0, 125001, 50.0, 100000) is None
    assert a(50.0, None, 50.0, 100000) == "within" and a(60.0, None, 50.0, 100000) == "stretch"   # missing wage: fee only


def test_fee_floor_rule(B64, S):
    top = {"top_third": True, "fee_floor_gbp_m": 14.3}
    assert B64.floor_ok(top, 14.3e6, "rotation") and not B64.floor_ok(top, 14.29e6, "rotation") and B64.floor_ok(top, 1e6, "starter")
    assert B64.floor_ok({"top_third": False, "fee_floor_gbp_m": None}, 1e5, "squad player")
    city = S["clubs"]["167"]
    for s in city["sections"]:
        for x in s["candidates"]:
            assert x["role"] == "starter" or x["total_cost_gbp"] / 1e6 >= city["band"]["fee_floor_gbp_m"], x["name"]
            assert "Murphy" not in x["name"]


def test_every_recommended_player_is_eligible(S, B64):
    import v3
    CV = pd.read_parquet(APP / "data" / "club_value" / "amendment2" / "club_value.parquet").set_index(["player_id", "team_id"])
    M = json.loads((APP / "data" / "market" / "bargains.json").read_text(encoding="utf-8"))["players"]
    B = json.loads((D64 / "budgets.json").read_text(encoding="utf-8"))["clubs"]
    big6 = set(SIG and v3.cfg()["big_six"])
    n = 0
    for tid, c, s, x in cands(S):
        b = B[tid]
        r = CV.loc[(x["player_id"], int(tid))]
        assert not r.is_current and not r.formation_gap and r.group == s["group"]
        assert x["player_id"] not in b["squad"] and x["club_now"] != c["team"]
        assert M[str(x["player_id"])]["market_value_gbp"] == x["fee_gbp"]
        assert B64.afford(x["fee_gbp"] / 1e6, x["weekly_wage_gbp"], b["fee_ceiling_gbp_m"], b["wage_ceiling_gbp_week"]) == x["affordability"]
        assert B64.floor_ok(b, x["total_cost_gbp"], x["role"])
        assert x["club_points"] == pytest.approx(float(r.club_points))
        n += 1
    assert n > 2000
    for tid, c in S["clubs"].items():
        for s in c["sections"]:
            ids = {x["player_id"]: x for x in s["candidates"]}
            L = s["lists"]
            assert set(L["bargains"]) | set(L["hidden_gems"]) | set(L["most_points"]) <= set(ids)
            assert len(L["bargains"]) == min(3, len(ids)) and len(L["most_points"]) == min(3, len(ids))
            assert [ids[p]["vfm"] for p in L["bargains"]] == sorted([ids[p]["vfm"] for p in L["bargains"]], reverse=True)
            assert L["bargains"] == [x["player_id"] for x in sorted(ids.values(), key=lambda x: (-x["vfm"], x["name"]))[:3]]
            assert L["most_points"] == [x["player_id"] for x in sorted(ids.values(), key=lambda x: (-x["club_points"], x["name"]))[:3]]
            for p in L["hidden_gems"]:
                assert ids[p]["age"] < 25 and ids[p]["club_now"] not in big6


# ---------------------------------------------------------------------------------------------- the Signing Score
def _find(S, tid, name):
    for s in S["clubs"][str(tid)]["sections"]:
        for x in s["candidates"]:
            if x["name"] == name:
                return s, x
    raise KeyError(name)


@pytest.mark.parametrize("tid,name,gk", [(189, "Jacob Murphy", False), (189, "Marcus Tavernier", False), (167, "Robin Roefs", True),
                                         (167, "Bukayo Saka", False), (189, "Georginio Rutter", False)])
def test_signing_score_is_the_configured_weighted_mean(S, tid, name, gk):
    s, x = _find(S, tid, name)
    C, W = x["components"], SIG["weights"]
    if gk:
        assert C["style_fit"] is None and x["fit_note"] == SIG["goalkeepers"]["label"]
        want = (40 * C["impact"] + 20 * C["value_for_money"] + 15 * C["risk"]) / 75          # by hand: 40/75, 20/75, 15/75
    else:
        want = W["impact"] * C["impact"] + W["style_fit"] * C["style_fit"] + W["value_for_money"] * C["value_for_money"] + W["risk"] * C["risk"]
    assert x["score"] == pytest.approx(want, abs=0.06)                                       # components are stored to one decimal
    # the percentiles themselves, recomputed for the whole section
    xs = s["candidates"]
    def pct(v, vals):
        o = [u for u in vals if u is not None]
        o.remove(v)
        return 50.0 if not o else 100 * (sum(u < v for u in o) + 0.5 * sum(u == v for u in o)) / len(o)
    assert C["impact"] == pytest.approx(pct(x["club_points"], [y["club_points"] for y in xs]), abs=0.051)
    assert C["value_for_money"] == pytest.approx(pct(x["vfm"], [y["vfm"] for y in xs]), abs=0.051)
    assert C["risk"] == pytest.approx(pct(x["risk"], [y["risk"] for y in xs]), abs=0.051)
    rp = x["risk_parts"]
    assert x["risk"] == pytest.approx(np.mean(list(rp.values())))
    assert rp["age"] == (100 if x["age"] <= 29 else 60 if x["age"] < 32 else 20)
    assert rp["sample"] == (100 if x["minutes_2025_26"] >= 1800 else 70 if x["minutes_2025_26"] >= 900 else 30)
    assert x["vfm"] == pytest.approx(x["club_points"] / (x["total_cost_gbp"] / 1e7))
    assert x["total_cost_gbp"] == pytest.approx(x["fee_gbp"] + 52 * (x["weekly_wage_gbp"] or 0))


def test_shortlist_order_weakest_first_then_by_gap(S, client):
    for tid, c in S["clubs"].items():
        g = [s["group"] for s in c["sections"]]
        assert sorted(g) == sorted(["GK", "CB", "FB", "DM/CM", "AM", "W", "ST"])
        w = [s for s in c["sections"] if s["weakest"]]
        assert [s["group"] for s in c["sections"][:len(w)]] == c["weakest"]
        rest = [s["points_per38"] for s in c["sections"][len(w):] if s["ranked"] and not s["formation_gap"]]
        assert rest == sorted(rest)
        for s in c["sections"]:
            assert [x["rank"] for x in s["candidates"]] == list(range(1, len(s["candidates"]) + 1))
            assert [x["score"] for x in s["candidates"]] == sorted([x["score"] for x in s["candidates"]], reverse=True)
    for tid in (189, 167, 13, 16):
        C = client.get(f"/api/v3/club/{tid}").json()
        assert [w["group"] for w in C["strengthen"]] == S["clubs"][str(tid)]["weakest"]          # same order as the dashboard


# ---------------------------------------------------------------------------------------------- API text
def test_summaries_match_their_sources(S, client):
    n = 0
    for tid, c, s, x in cands(S):
        if (x["player_id"] + int(tid)) % 7:                                                     # a seventh of all pairs (every pair: app/checks_v64.py)
            continue
        W = client.get(f"/api/v64/why/{x['player_id']}?for={tid}").json()
        t, N = W["summary"], W["summary_numbers"]
        assert N["points"] == round(x["club_points"], 1)
        if x["club_points"] >= 0.05:
            assert f"about {x['club_points']:.1f} points a season at {c['team']}" in t
        assert f"£{x['total_cost_gbp'] / 1e6:.1f}m" in t and N["total_m"] == round(x["total_cost_gbp"] / 1e6, 1)
        if "fit" in N:
            assert f"(fit {round(x['fit']['fit'])})" in t
        if "age" in N:
            assert f"age {math.floor(x['age'])}" in t and x["age"] >= 30
        assert ("within " + c["team"]) in t if x["affordability"] == "within" else "stretch" in t
        assert W["score"]["value"] == round(x["score"]) and W["score"]["of"] == len(s["candidates"])
        assert W["cost"]["fee"] == f"£{x['fee_gbp'] / 1e6:.1f}m"
        n += 1
    assert n > 300


def test_murphy_brentford_reads_like_the_brief(client):
    W = client.get("/api/v64/why/141486?for=189").json()
    t = W["summary"]
    assert t.startswith("Jacob Murphy would add about 1.9 points a season at Brentford as a rotation winger, mainly through chance creation")
    assert "counter-attacking approach (fit" in t and "within Brentford's budget" in t and "age 31" in t
    assert W["links"]["club"]["href"] == "/club/189" and W["links"]["shortlist"]["href"] == "/club/189/shortlist"
    assert any("only as good as" in r for r in W["risks"]) and any("style, not performance" in r for r in W["risks"])


def test_goalkeeper_gets_the_v62_message_and_no_style(client, S):
    s, x = _find(S, 167, "Robin Roefs")
    W = client.get(f"/api/v64/why/{x['player_id']}?for=167").json()
    assert W["style"]["gk"] and "isn't available for goalkeepers" in W["style"]["text"]
    assert next(c for c in W["score"]["components"] if c["key"] == "style_fit")["value"] is None


def test_no_raw_values_in_api_text(client, S):
    for tid in S["clubs"]:
        for v in ("scout", "analyst"):
            J = client.get(f"/api/v64/shortlist/{tid}?view={v}").json()
            bad = [x for x in strings(J) if EMPTY.search(x)]
            assert not bad, (tid, v, bad[:3])
            assert len(J["sections"]) == 7
    assert client.get("/api/v64/shortlist/184").status_code == 404                         # Burnley: not in 2026-27
    W = client.get("/api/v64/why/141486?for=167").json()                                    # Murphy is not on Man City's list
    assert W["available"] is False and "not on Man City's shortlist" in W["message"]
    C = client.get("/api/v3/club/184").json()
    assert C["budget"]["available"] is False and "not in the 2026-27 Premier League" in C["budget"]["note"]
    assert all(not w["bargains"] and not w["diamonds"] and not w["best_value"] for w in C["strengthen"])


def test_models_card_and_glossary(client):
    D = client.get("/api/v3/models").json()
    card = next(c for c in D["cards"] if c["id"] == "club_value")
    assert "Signing Score" in " ".join(card["budget"]["scout"]) and "not a prediction of performance" in " ".join(card["budget"]["scout"])
    assert {"Spending band", "Within budget", "Stretch", "Signing Score"} <= {g["term"] for g in D["glossary"]}


# ---------------------------------------------------------------------------------------------- front end (source) and browser
def test_section_only_with_for_and_dashboard_unchanged():
    pj = (WEB / "pages" / "player.js").read_text(encoding="utf-8")
    assert "if (forId) node.append(await whySection(P, forId, from));" in pj
    cj = (WEB / "pages" / "club.js").read_text(encoding="utf-8")
    old = subprocess.run(["git", "show", "bbb9195:app/web/js/pages/club.js"], cwd=ROOT, capture_output=True, text=True, encoding="utf-8").stdout
    for s in ('sectionTitle("Where to strengthen", "Three weakest positions")', '"Bargains (value for money)"', '"Hidden gems (by performance)"',
              "`Most points added to ${C.team}`", "`£${(d.market_value_gbp / 1e6).toFixed(1)}m (${d.value_source}, ${d.value_date})"):
        assert s in old and s in cj, s
    removed = [l for l in old.splitlines() if l not in cj.splitlines()]
    assert len(removed) <= 8, removed                                                        # only the chip, the sentence, empty texts and the button lines changed
    assert "Full shortlist →" in cj and "data-badge\": \"stretch\"" in cj


def _checks(sub):
    f = ROOT / "reports" / "app_screens" / sub / "checks.json"
    if not f.exists():
        pytest.skip(f"run python app/screens_v64.py ({sub})")
    return json.loads(f.read_text(encoding="utf-8"))


def test_browser_pass_local():
    R = _checks("v6_4")
    S = R["summary"]
    assert S["problems"] == [] and S["external_requests"] == 0 and S["console_errors"] == 0
    assert S["tooltips_checked"] >= 8
    for w in (1440, 390):
        for v in ("scout", "analyst"):
            for c in ("brentford", "mancity"):
                f = R["flows"][f"shortlist_{c}|{w}|{v}"]
                assert f["filters_in_url"] and f["reload_keeps"] and f["card_back_ok"] and f["row_back_ok"]
                assert R["pages"][f"shortlist_{c}|{w}|{v}"]["sections"] == 7
                assert R["pages"][f"club_{c}|{w}|{v}"]["sentence"] and R["pages"][f"club_{c}|{w}|{v}"]["button"] == 1
            assert R["pages"][f"player_normal|{w}|{v}"]["why"] == 0
            assert R["pages"][f"why_from_club_brentford_reload|{w}|{v}"]["section_ok"]
