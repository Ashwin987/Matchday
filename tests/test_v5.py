"""v5: OVR v3 (key measures, game scale vs the position average; configs committed before results), key measures across the app,
bargains contract filter, About and source footer. The browser part is read from reports/app_screens/v5/checks.json when present."""
import hashlib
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
sys.path.insert(0, str(ROOT / "src" / "report"))
KM = json.loads((ROOT / "config" / "key_measures_v1.json").read_text(encoding="utf-8"))
C3 = json.loads((ROOT / "config" / "ovr_v3.json").read_text(encoding="utf-8"))
KEYS = {g: [m["metric"] for m in v] for g, v in KM["rules"]["groups"].items()}
GROUPS = ["GK", "CB", "FB", "DM/CM", "AM", "W", "ST"]
O3 = pd.read_parquet(APP / "data" / "ovr_v3" / "ovr_v3.parquet")
CK = json.loads((APP / "data" / "ovr_v3" / "checks.json").read_text(encoding="utf-8"))
FOOTER = ("Data: match event data from WhoScored (Opta). Estimated values: FootballTransfers. Estimated wages: Salary Sport (value date "
          "2026-12-07). Independent analysis, not affiliated with or endorsed by any club, league or data provider.")
TITLE = "Matchday: Player Value and System Fit in the Premier League"
MAIL = "mailto:ashwin.ramases@gmail.com"


def canon(o) -> bytes:
    return json.dumps(o, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient
    import server
    return TestClient(server.app)


def two_per_group(season="2025-26"):
    R = O3[(O3.season == season) & O3.peer].sort_values("minutes", ascending=False)
    return {g: R[R.group == g].player_id.head(2).astype(int).tolist() for g in GROUPS}


# ------------------------------------------------------------------------------------------------ Parts 1 and 2: configs and OVR v3
def test_configs_hashes_match_outputs():
    assert hashlib.sha256(canon(KM["rules"])).hexdigest() == KM["settings_sha256"] == CK["key_measures_sha256"]
    assert hashlib.sha256(canon(C3["rules"])).hexdigest() == C3["settings_sha256"] == CK["settings_sha256"]
    assert set(KEYS) == set(GROUPS)


def test_ovr_v3_in_range_everywhere_in_outputs():
    lo, hi = C3["rules"]["scale"]["floor"], C3["rules"]["scale"]["cap"]
    for c in ("ovr_v3", "ovr_v3_lo90", "ovr_v3_hi90"):
        v = O3[c].dropna()
        assert len(v) and v.between(lo, hi).all(), c
    import server
    R = server.store_par().ratings
    assert (R.ovr_version == "v3").all()
    assert R.ovr.dropna().between(lo, hi).all() and R.ovr_lo90.dropna().between(lo, hi).all() and R.ovr_hi90.dropna().between(lo, hi).all()


def test_regulars_centred_on_scale_in_full_seasons():
    ctr, sd = C3["rules"]["scale"]["centre"], C3["rules"]["scale"]["per_sd"]
    for r in CK["distribution_regulars"]:
        if r["season"] in ("2024-25", "2025-26"):
            assert abs(r["mean"] - ctr) < 1.0 and abs(r["sd"] - sd) < 1.0, r


def test_app_ovr_is_v3_not_v2():
    import server
    R = server.store_par().ratings.merge(O3[["season", "player_id", "team_id", "ovr_v3"]], on=["season", "player_id", "team_id"])
    assert len(R) > 1000
    assert (R.ovr.fillna(-1) == R.ovr_v3.fillna(-1)).all()
    assert (R.ovr.fillna(-1) != R.ovr_v2.fillna(-1)).any()


def test_v2_never_labelled_ovr_in_app_pages():
    """OVR v2 and its amendment appear only on /models (content JSON) and in the report: no page script or API label calls it OVR."""
    for f in (APP / "web" / "js").rglob("*.js"):
        if "archive" in f.parts:
            continue
        s = f.read_text(encoding="utf-8")
        assert "OVR v2" not in s and "v2 amendment" not in s.lower(), f.name


def test_api_ovr_in_range_and_v3(client):
    lo, hi = C3["rules"]["scale"]["floor"], C3["rules"]["scale"]["cap"]
    for g in GROUPS:
        T = client.get("/api/v33/players", params={"group": g, "season": "2025-26"}).json()
        v = [r["ovr"] for r in T["rows"] if r.get("ovr") is not None]
        assert v and min(v) >= lo and max(v) <= hi, g
    for path in ("/api/v3/transfer", "/api/v3/bargains", "/api/v3/hub"):
        D = client.get(path).json()
        rows = D.get("rows") or D.get("leaders") or []
        v = [r["ovr"] for r in rows if r.get("ovr") is not None]
        assert v and min(v) >= lo and max(v) <= hi, path
    pr = client.get("/api/v33/profile/367185", params={"season": "2025-26"}).json()
    assert pr["ovr"]["version"] == "v3" and lo <= pr["ovr"]["ovr"] <= hi


def test_ovr_explain_key_rows_formula_and_card_line(client):
    pr = client.get("/api/v33/profile/361822", params={"season": "2025-26"}).json()["ovr"]
    assert pr["card_line"] == "OVR compares him with the average regular in his position (75 = average), using the key measures below."
    assert [k["key"] for k in pr["keys"]] == KEYS["CB"]
    for k in pr["keys"]:
        assert {"value_text", "average_text", "z", "shrink", "points"} <= set(k)
    assert "m / (m + 900)" in pr["formula"] and "75 + 8" in pr["formula"]
    assert abs(sum(k["points"] or 0 for k in pr["keys"]) - (pr["ovr"] - 75)) < 2.5    # contributions add up to OVR - 75 (before rounding)


def test_goals_line_for_strikers(client):
    hid = int(O3[(O3.season == "2025-26") & (O3.player_name.str.contains("Haaland"))].player_id.iloc[0])
    g = client.get(f"/api/v33/profile/{hid}", params={"season": "2025-26"}).json()["ovr"]["goals"]
    assert g and not g["analyst_only"] and g["text"].startswith("Scoring at this rate")
    assert g["average"] == int(json.loads((APP / "data" / "ovr_v3" / "reference.json").read_text(encoding="utf-8"))["striker_goals_average"]["2025-26"])


# ------------------------------------------------------------------------------------------------ Part 3: key measures across the app
def test_card_bars_are_key_measures_two_per_position(client):
    for g, ids in two_per_group().items():
        assert len(ids) == 2, g
        for pid in ids:
            P = client.get(f"/api/v3/player/{pid}", params={"season": "2025-26"}).json()
            assert [b["metric"] for b in P["card"]["blocks"]] == KEYS[g], (g, pid)
            for b in P["card"]["blocks"]:
                assert b["value_text"] and (b["rating"] is None or 55 <= b["rating"] <= 97)
            import card_data
            if int(pid) in card_data.eligible().player_id.astype(int).tolist():
                c = card_data.card(pid)
                if c["season"] == "2025-26" and c["group"] == g:
                    assert [b["metric"] for b in c["blocks"]] == KEYS[g]


def test_players_table_default_columns_are_key_measures(client):
    for g in GROUPS:
        T = client.get("/api/v33/players", params={"group": g, "season": "2025-26"}).json()
        assert T["default_columns"] == KEYS[g], g
        cols = [c["key"] for c in T["columns"]]
        assert set(KEYS[g]) <= set(cols)


def test_no_measure_outside_relevance_list(client):
    import v33
    for g in GROUPS:
        used = set(v33.d33().rel["groups"][g]["used"])
        T = client.get("/api/v33/players", params={"group": g, "season": "2025-26"}).json()
        cols = [c["key"] for c in T["columns"]]
        assert set(cols) <= used, (g, set(cols) - used)
        assert set(KEYS[g]) <= used, (g, set(KEYS[g]) - used)
        pid = two_per_group()[g][0]
        pr = client.get(f"/api/v33/profile/{pid}", params={"season": "2025-26"}).json()
        for m in pr["strengths"] + pr["risks"]:
            assert m["key"] in KEYS[g], (g, m["key"])                 # strengths and risks from key measures only


def test_compare_key_first_and_leads_on_key_measures(client):
    ids = two_per_group()["W"]
    C = client.get("/api/v33/compare", params={"ids": ",".join(map(str, ids)), "season": "2025-26"}).json()
    n = len(KEYS["W"])
    assert [r["key"] for r in C["rows"][:n]] == KEYS["W"] and all(r["key_measure"] for r in C["rows"][:n])
    assert not any(r["key_measure"] for r in C["rows"][n:])
    assert re.search(rf"leads on \d+ of {n} key measures", C["summary"])


def test_summaries_regenerated_from_key_measures():
    S5 = pd.read_parquet(APP / "data" / "ovr_v3" / "scout_summaries_v5.parquet")
    S43 = pd.read_parquet(APP / "data" / "ovr_v43" / "scout_summaries_v43.parquet")
    assert len(S5) == len(S43)
    import v3
    k = ("2025-26", 367185, int(O3[(O3.player_id == 367185) & (O3.season == "2025-26")].team_id.iloc[0]))
    assert v3.v3().scout31.loc[k].scout == S5.set_index(["season", "player_id", "team_id"]).loc[k].scout


# ------------------------------------------------------------------------------------------------ Part 4: Transfer Room and bargains
def test_ovr_link_and_column(client):
    T = client.get("/api/v3/transfer").json()
    B = client.get("/api/v3/bargains").json()
    for D in (T, B):
        assert D["ovr_how"] == {"text": "How the overall rating is calculated", "href": "/models#m-positions"}
        assert all("ovr" in r for r in D["rows"])
    M = json.loads((APP / "content" / "model_results_v32.json").read_text(encoding="utf-8"))
    card = [c for c in M["cards"] if c["id"] == "positions"]
    assert card and card[0]["card_href"] == "/models#m-positions" and "OVR" in card[0]["title"]
    assert client.get("/models").status_code == 200


@pytest.mark.parametrize("f", ["all", "2027", "2028", "2029", "2030+", "12m"])
def test_contract_filter_returns_only_matching(client, f):
    B = client.get("/api/v3/bargains", params={"contract": f}).json()
    allr = client.get("/api/v3/bargains").json()["rows"]
    rows = B["rows"]
    assert B["contract"] == f
    for r in rows:
        if f == "all":
            continue
        assert r["contract_known"], r
        if f == "12m":
            assert r["contract_months"] <= 12
        elif f == "2030+":
            assert r["contract_year"] >= 2030
        else:
            assert r["contract_year"] == int(f)
    if f == "all":
        assert len(rows) == len(allr)
    else:
        exp = [r["player_id"] for r in allr if r["contract_known"] and (
            (f == "12m" and r["contract_months"] <= 12) or (f == "2030+" and r["contract_year"] >= 2030) or (f.isdigit() and r["contract_year"] == int(f)))]
        assert [r["player_id"] for r in rows] == exp


def test_contract_filter_combines_with_age_and_wages(client):
    B = client.get("/api/v3/bargains", params={"contract": "2030+", "age_max": 23, "wages": 0}).json()
    assert B["include_wages"] is False
    for r in B["rows"]:
        assert r["contract_year"] >= 2030 and r["age"] is not None and r["age"] <= 23
    for r in client.get("/api/v3/bargains").json()["rows"]:
        assert r["contract_until"] in ("out of date", "not available") or re.fullmatch(r"[A-Z][a-z]{2} 20\d\d", r["contract_until"])


# ------------------------------------------------------------------------------------------------ Part 5: About and footer
def test_footer_about_and_placeholders():
    idx = (APP / "web" / "index.html").read_text(encoding="utf-8")
    assert FOOTER in idx
    for lab in ("Methods", "Results", "Models", "About", "Technical report"):
        assert f">{lab}</a>" in idx
    ui = (APP / "web" / "js" / "ui.js").read_text(encoding="utf-8")
    assert FOOTER in ui
    about = (APP / "web" / "js" / "pages" / "about.js").read_text(encoding="utf-8")
    assert MAIL in about and TITLE in about and "Tools and assistance" not in about
    import card_data
    assert card_data.FOOTER == FOOTER
    for f in [ROOT / "README.md", APP / "README.md"] + list((APP / "web").rglob("*.js")) + [APP / "web" / "index.html"]:
        s = f.read_text(encoding="utf-8")
        for ph in ("[DATA SOURCE", "[CONTACT]", "[project title]", "[TOOLS", "Tools and assistance"):
            assert ph not in s, (f.name, ph)
    import content1
    assert content1.PROJECT_TITLE == TITLE and content1.CONTACT[1] == MAIL and content1.SOURCE_FOOTER == FOOTER


def test_report_placeholders_only_url_and_date():
    md = ROOT / "docs" / "technical_report.md"
    if not md.exists():
        pytest.skip("report not built")
    s = md.read_text(encoding="utf-8")
    assert "Tools and assistance" not in s and TITLE in s and MAIL in s
    left = set(re.findall(r"\[[A-Z][A-Za-z &/_-]{2,}\](?!\()", s))
    assert left <= {"[URL]", "[DATE]"}, left


# ------------------------------------------------------------------------------------------------ Part 6: browser pass
def test_browser_pass():
    f = ROOT / "reports" / "app_screens" / "v5" / "checks.json"
    if not f.exists():
        pytest.skip("browser pass not run yet (app/screens_v5.py)")
    C = json.loads(f.read_text(encoding="utf-8"))
    assert C["console_errors"] == 0 and C["external_requests"] == 0
    assert C["failures"] == [], C["failures"][:5]


# ------------------------------------------------------------------------------------------------ OVR v3 amendment 1 (post-hoc)
A31 = json.loads((ROOT / "config" / "ovr_v3_amendment_1.json").read_text(encoding="utf-8"))
AFFECTED = {("2024-25", 68049), ("2024-25", 92550), ("2024-25", 148474), ("2024-25", 382241), ("2025-26", 100008), ("2024-25", 136460),
            ("2025-26", 262854)}


def test_amendment_config_post_hoc_and_amends_v3():
    assert hashlib.sha256(canon(A31["rules"])).hexdigest() == A31["settings_sha256"] == CK["amendment_1"]["settings_sha256"]
    assert A31["rules"]["post_hoc"] is True and A31["rules"]["amends"]["settings_sha256"] == C3["settings_sha256"]
    assert A31["rules"]["min_key_measures"] == 4


def test_missing_measures_left_out_and_minimum():
    mn = A31["rules"]["min_key_measures"]
    assert (O3.n_key <= O3.n_key_total).all()
    assert O3[O3.n_key < mn].ovr_v3.isna().all() and O3[O3.n_key >= mn].ovr_v3.notna().all()
    for g in GROUPS:
        d = O3[O3.group == g]
        vals = d[[f"k{i}::value" for i in range(len(KEYS[g]))]]
        assert (vals.notna().sum(axis=1).to_numpy() == d.n_key.to_numpy()).all(), g
    aff = {(r["season"], r["player_id"]) for r in CK["amendment_1"]["regulars_affected"]}
    assert aff == AFFECTED


def test_coverage_and_no_rating_shown(client):
    c = client.get("/api/v3/player/100008", params={"season": "2025-26"}).json()["card"]
    assert c["coverage"] == "based on 4 of 6 key measures" and c["ovr"] is not None
    o = client.get("/api/v33/profile/100008", params={"season": "2025-26"}).json()["ovr"]
    assert o["coverage"] == "based on 4 of 6 key measures" and sum(k.get("left_out", False) for k in o["keys"]) == 2
    nr = O3[O3.ovr_v3.isna() & (O3.season == "2025-26")]
    assert len(nr)
    pid = int(nr.player_id.iloc[0])
    o = client.get(f"/api/v33/profile/{pid}", params={"season": "2025-26"}).json()["ovr"]
    assert o["ovr"] is None and o["no_rating"] == "Not enough data for an overall rating"
