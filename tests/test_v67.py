"""v6.7 tests: the "At another club" panels (every player x club), club role profiles and club role fit (config/club_role_fit_v1.json).
Panel numbers match the records and the club value file; a club role profile is the minutes-weighted average of the named players (hand
check from the saved v6.1 style units); the fit formula on synthetic cases; the matches / more / less rule; the special cases; the page
behaviour (click expands without navigating, ?club= by direct load and reload, keyboard toggling, "Club page ->") from the browser pass."""
import gzip
import hashlib
import json
import math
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
D67 = APP / "data" / "v67"
CFG = ROOT / "config" / "club_role_fit_v1.json"
SAKA, RICE, HAALAND, RAYA, WHARTON, MURPHY = 367185, 332325, 315227, 276366, 430774, 141486
TOT, CHE, BRE, SUN, MCI, ARS, LEE = 30, 15, 189, 16, 167, 13, 19
BAD = re.compile(r"\b(None|null|NaN|nan|undefined)\b")

pytestmark = pytest.mark.skipif(not (D67 / "clubs.json").exists(), reason="run python app/build_data_v67.py")


@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient
    import server
    return TestClient(server.app)


@pytest.fixture(scope="module")
def CV():
    return pd.read_parquet(APP / "data" / "club_value" / "amendment2" / "club_value.parquet")


@pytest.fixture(scope="module")
def C():
    return json.loads((D67 / "clubs.json").read_text(encoding="utf-8"))["clubs"]


def rec(pid):
    return json.loads((D67 / "players" / f"{pid}.json").read_text(encoding="utf-8"))


def panels(client, pid):
    r = client.get(f"/api/v67/player/{pid}")
    assert r.status_code == 200
    return r.json()


# ---------------------------------------------------------------------------------------------- config
def test_config_hash_recorded_before_results():
    D = json.loads(CFG.read_text(encoding="utf-8"))
    canon = json.dumps(D["rules"], sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    rec_ = json.loads((ROOT / "config" / "v6_7_config_hashes.json").read_text(encoding="utf-8"))
    assert hashlib.sha256(canon).hexdigest() == D["settings_sha256"] == rec_["rules_hash"]["config/club_role_fit_v1.json [rules]"]
    assert hashlib.sha256(CFG.read_bytes().replace(b"\r\n", b"\n")).hexdigest() == rec_["sha256"]["config/club_role_fit_v1.json"]
    R = D["rules"]
    assert R["label"] == "Describes style, not quality or future performance."
    assert R["club_role_profile"]["min_minutes"] == 450 and R["measure_comparison"]["threshold_z"] == 0.75
    assert [b["min"] for b in R["club_role_fit"]["verdict_bands"]] == [70, 55, 0]


# ---------------------------------------------------------------------------------------------- records
def test_every_player_with_a_club_value_x_every_club(CV):
    chk = json.loads((D67 / "check.json").read_text(encoding="utf-8"))
    assert chk["records"] == len(CV) == CV.player_id.nunique() * CV.team_id.nunique() == 7120
    files = list((D67 / "players").glob("*.json"))
    assert len(files) == CV.player_id.nunique()
    for f in files[:40]:
        assert len(json.loads(f.read_text(encoding="utf-8"))["records"]) == 20


def test_signing_scores_and_shortlist_reasons_follow_v64():
    S = json.loads((APP / "data" / "v64" / "shortlists.json").read_text(encoding="utf-8"))["clubs"]
    cand = {(x["player_id"], int(tid)): x for tid, c in S.items() for s in c["sections"] for x in s["candidates"]}
    n = 0
    for f in (D67 / "players").glob("*.json"):
        P = json.loads(f.read_text(encoding="utf-8"))
        for r in P["records"]:
            k = (P["player_id"], r["team_id"])
            if k in cand:
                assert r["score"]["score"] == cand[k]["score"] and r["shortlist_reason"] is None and r["affordability"] == cand[k]["affordability"]
                n += 1
            else:
                assert "score" not in r and r["shortlist_reason"] in ("current", "gap", "no_value", "in_squad", "beyond", "fee_floor")
            if r["affordability"] is not None:
                assert r["affordability"] in ("within", "stretch", "beyond")
    assert n == len(cand)


def test_panel_numbers_match_records_and_club_value(client, CV):
    want = {(SAKA, TOT): (6.5, "starter"), (SAKA, CHE): (3.4, "rotation"), (RICE, SUN): (4.1, None), (RICE, MCI): (1.3, None)}
    for (pid, tid), (pts, role) in want.items():
        X = panels(client, pid)["panels"][str(tid)]
        cv = CV[(CV.player_id == pid) & (CV.team_id == tid)].iloc[0]
        assert X["adds"]["points"] == pytest.approx(float(cv.club_points)) and round(X["adds"]["points"], 1) == pts
        assert X["adds"]["lo90"] == pytest.approx(float(cv.club_points_lo90)) and X["adds"]["hi90"] == pytest.approx(float(cv.club_points_hi90))
        assert f"about {pts:.1f} points a season" in X["summary"]
        if role:
            assert X["adds"]["role"] == role == cv.label
    X = panels(client, SAKA)["panels"][str(CHE)]
    assert "as a rotation player" in X["summary"]


def test_club_role_profile_is_minutes_weighted_average_hand_check(C):
    """Tottenham's wingers, recomputed from the saved v6.1 style units (data/v6/style_units.parquet) and the v6.1 reference"""
    g = "W"
    P = C[str(TOT)]["groups"][g]["profile"]
    assert P["ok"] and len(P["players"]) >= 2
    ref = json.loads((ROOT / "data" / "v6" / "tactic_templates_a2.json").read_text(encoding="utf-8"))["reference"][g]
    MG = json.loads(CFG.read_text(encoding="utf-8"))["rules"]["measures"]["measures_by_group"][g]
    SU = pd.read_parquet(ROOT / "data" / "v6" / "style_units.parquet")
    U = pd.read_parquet(ROOT / "data" / "positions" / "unit_metrics_v31.parquet", columns=["season", "player_id", "team_id", "group", "minutes"])
    rows = []
    for x in P["players"]:
        u = U[(U.player_id == x["player_id"]) & (U.season == x["season"]) & (U.group == g)]
        assert len(u) == 1, "hand check uses single-unit players"
        assert float(u.minutes.iloc[0]) == pytest.approx(x["minutes"], abs=0.06)
        s = SU[(SU.player_id == x["player_id"]) & (SU.season == x["season"]) & (SU.team_id == int(u.team_id.iloc[0]))].iloc[0]
        rows.append((float(u.minutes.iloc[0]), {m: (s[m] - ref[m]["mean"]) / ref[m]["sd"] for m in MG}))
    for m in MG:
        ok = [(w, z[m]) for w, z in rows if np.isfinite(z[m])]
        want = sum(w * v for w, v in ok) / sum(w for w, _ in ok)
        assert P["z"][m] == pytest.approx(want, abs=1e-9), m


def test_fit_formula_synthetic_cases():
    from v6_amend2 import shape_fit
    t = np.array([1.0, -0.5, 0.3, 2.0, -1.2, 0.0])
    assert shape_fit(t[None], t)[0] == pytest.approx(100)                 # identical shape
    assert shape_fit((3 * t + 0.7)[None], t)[0] == pytest.approx(100)     # scaled (and shifted) shape
    assert shape_fit((-t)[None], t)[0] == pytest.approx(0)                # opposite
    import build_data_v67 as B
    assert B.role_fit(t, t) == pytest.approx(100) and B.role_fit(-2 * t, t) == pytest.approx(0)
    assert [B.verdict(v) for v in (100, 70, 69, 55, 54, 0)] == ["Strong style match", "Strong style match", "Partial match", "Partial match",
                                                                 "Different style", "Different style"]


def test_matches_more_less_rule():
    import build_data_v67 as B
    assert B.compare(0.5, 1.2) == "matches"          # same sign, 0.7 apart
    assert B.compare(0.5, 1.25) == "less"            # 0.75 apart: not a match
    assert B.compare(1.4, 0.2) == "more"
    assert B.compare(-0.1, 0.1) == "less"            # different sign
    assert B.compare(0.1, -0.1) == "more"
    for f in list((D67 / "players").glob("*.json"))[:60]:
        for r in json.loads(f.read_text(encoding="utf-8"))["records"]:
            for x in (r.get("role_fit") or {}).get("comparison", []):
                assert x["result"] == B.compare(x["his_z"], x["club_z"])


def test_role_fit_shown_values_and_ranges():
    for f in (D67 / "players").glob("*.json"):
        for r in json.loads(f.read_text(encoding="utf-8"))["records"]:
            RF = r.get("role_fit") or {}
            if RF.get("fit") is not None:
                assert 0 <= RF["fit"] <= 100 and RF["fit_rounded"] == math.floor(RF["fit"] + 0.5)
                if RF["lo90"] is not None:
                    assert RF["lo90"] <= RF["fit_rounded"] <= RF["hi90"]


def test_special_cases(client):
    X = panels(client, SAKA)
    cur = X["panels"][str(ARS)]
    assert cur["status"] == "current" and cur["row_status"] == "His current club" and "current club" in cur["summary"]
    assert "points above a fringe player" in cur["adds"]["text"] and cur["suit"]["who"] == "his team-mates in that role"
    assert cur["not_shortlisted"]["text"] == "Not on Arsenal's shortlist: his current club."
    assert SAKA not in [p["player_id"] for p in cur["suit"]["players"]]
    gap = X["panels"][str(LEE)]
    assert gap["status"] == "gap" and gap["row_status"] == "No winger slot in Leeds's formation" and "suit" in gap and not gap["suit"].get("available")
    G = panels(client, RAYA)
    import v64
    for P in G["panels"].values():
        assert P["suit"]["gk"] and P["suit"]["text"] == v64.GK_STYLE and "fit" not in P["suit"]
    B = X["panels"][str(BRE)]
    assert B["not_shortlisted"]["text"] == "Not on Brentford's shortlist: beyond budget." and B["cost"]["affordability_text"] == "beyond budget"


def test_no_raw_keys_none_null_nan_in_panel_text(client):
    for pid in (SAKA, RICE, HAALAND, RAYA, MURPHY, WHARTON):
        D = panels(client, pid)
        for X in D["panels"].values():
            texts = [X["title"], X["summary"], X["play"]["tactic"]["text"], X["play"]["uses"] or "", X["play"]["cluster_text"], X["play"]["tags_text"] or "",
                     (X.get("score") or {}).get("text", ""), (X.get("not_shortlisted") or {}).get("text", ""), X["adds"]["text"],
                     X["suit"]["text"], X["suit"].get("suits", ""), X["suit"].get("different", ""), *(X["risks"]),
                     *(X["cost"].get(k, "") or "" for k in ("text", "fee", "wages", "total", "band", "affordability_text", "per10m"))]
            for t in texts:
                assert not BAD.search(t) and not re.search(r"\b[a-z]+_[a-z0-9_]+\b", t), t


def test_page_code_expands_rows_and_keeps_club_in_url():
    js = (APP / "web" / "js" / "pages" / "another.js").read_text(encoding="utf-8")
    assert '"aria-expanded"' in js and "data-club-link" in js and "Open as a full section" not in js   # link text comes from the API
    assert 'chip(r.team, r.team_id, M.clubs[tid], false)' in js            # the badge is not a link
    pj = (APP / "web" / "js" / "pages" / "player.js").read_text(encoding="utf-8")
    assert "&club=${clubOpen}" in pj and "clubPanels(" in pj and "forBlocks(" in pj


def test_models_card_and_glossary(client):
    M = client.get("/api/v6/models").json()
    c = next(x for x in M["cards"] if x["id"] == "v6-fit")
    assert c["role_fit"]["title"].startswith("Club role fit") and "Describes style, not quality or future performance." in c["role_fit"]["scout"]
    assert any(g["term"] == "Club role fit" for g in M["glossary"])


def test_static_build_has_panels():
    f = ROOT / "dist" / "api" / "p" / f"{SAKA}.json.gz"
    if not f.exists():
        pytest.skip("run python src/export_static.py")
    B = json.loads(gzip.decompress(f.read_bytes()))
    X = B.get(f"/v67/player/{SAKA}")
    if X is None:
        pytest.skip("dist/ was built before v6.7: rebuild with python src/export_static.py")
    assert round(X["panels"][str(TOT)]["adds"]["points"], 1) == 6.5


def test_browser_pass_local():
    f = ROOT / "reports" / "app_screens" / "v6_7" / "checks.json"
    if not f.exists():
        pytest.skip("run python app/screens_v67.py")
    R = json.loads(f.read_text(encoding="utf-8"))
    S = R["summary"]
    assert S["problems"] == [] and S["external_requests"] == 0 and S["console_errors"] == 0 and S["checks_true"] == S["checks_total"] > 0
    for w in (1440, 390):
        for v in ("scout", "analyst"):
            for name in ("saka", "rice", "haaland", "raya", "murphy"):
                pg = [x for k, x in R["pages"].items() if k.startswith(f"{name}_") and k.endswith(f"|{w}|{v}")]
                clicks = [x for k, x in R["pages"].items() if k.startswith(f"{name}_") and "_click|" in k and k.endswith(f"|{w}|{v}")]
                reloads = [x for k, x in R["pages"].items() if k.startswith(f"{name}_") and "_reload|" in k and k.endswith(f"|{w}|{v}")]
                assert len(clicks) == 3 and len(reloads) == 3 and all(x["no_navigation"] and x["url_has_club"] for x in clicks)
                assert all(x["url_kept"] and x["expanded"] and x["row_in_view"] for x in reloads)
                kb = R["pages"][f"{name}_keyboard|{w}|{v}"]
                assert kb["enter_closes"] and kb["space_opens"] and kb["club_page_opens"]
                assert pg
