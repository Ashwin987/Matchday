"""PAR, club data, diamonds, ratings and plain language (src/par.py; rules config/par_diamonds.json + amendment 1).

Settings committed before computing; arithmetic of b, k, levels, PAR/PAA/PAR per 38 and the departure tool; validation
numbers reproduce; diamonds rules; the retro check uses 2024-25 only; OVR and block ratings; every Scout statement is
consistent with its Analyst numbers; plain-language content; app endpoints; archive hashes; earlier outputs unchanged."""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "app"))
import par  # noqa: E402

OUT = par.OUT
built = pytest.mark.skipif(not (OUT / "step7.json").exists(), reason="PAR not built")
# outputs the instructions ask to update (the shared gallery); everything else written before this work must be unchanged
EXPECTED_CHANGES = {"reports/visuals/index.html", "reports/visuals/manifest.csv"}


def first_commit_time(path):
    t = subprocess.run(["git", "log", "--diff-filter=A", "--format=%ct", "--", path], cwd=ROOT, capture_output=True, text=True).stdout.split()
    assert t, f"{path} never committed"
    return int(t[-1])


def test_settings_hash_and_committed_before_computing():
    par.rules()
    par.amendment()
    if (OUT / "step1.json").exists():
        assert first_commit_time("config/par_diamonds.json") < os.path.getmtime(OUT / "step1.json")
        assert par.rjson("step1.json")["settings_sha256"] == par.settings_sha()
    if (OUT / "step4.json").exists():
        assert first_commit_time("config/par_diamonds_amendment1.json") < os.path.getmtime(OUT / "step4.json")
        assert par.rjson("step4.json")["amendment_sha256"] == par.amendment_sha()


def test_config_lists_every_template_and_verdict_word():
    R = par.rules()
    sc = R["step7_ratings_language"]["scout_summaries"]["templates_in_order_first_match_wins"]
    assert [t["id"] for t in sc] == ["high_risk_creator", "elite", "secure", "specialist", "two_strengths", "below_level", "default"]
    assert R["step7_ratings_language"]["verdict_words"] == {"SUCCESS": "Proven", "FAILURE": "Not proven", "NOT TESTABLE": "Couldn't test",
                                                           "EXPLORATORY": "Early sign", "DESCRIPTIVE": "Description"}


def test_ols_and_pctile_helpers():
    x = np.arange(10.0)
    y = 2 * x + 1
    o = par.ols(x, y)
    assert abs(o["slope"] - 2) < 1e-12 and abs(o["intercept"] - 1) < 1e-12
    assert abs(par.ols(x, 3 * x, intercept=False)["slope"] - 3) < 1e-12
    assert list(par.pctile(np.array([0, 5, 10]), np.array([1, 5, 9]))) == pytest.approx([0, 50, 100])
    assert par.wilson(0, 10)[0] == 0
    assert abs(par.exp_points(np.array([1e-9]), np.array([1e-9]))[0] - 1) < 1e-6        # 0-0 certain: 1 point


@built
def test_step1_b_reproduces():
    T = pd.read_csv(OUT / "team_seasons.csv")
    assert len(T) == 40 and (T.matches == 38).all()
    assert T.groupby("season").gd.sum().abs().max() == 0
    s1 = par.rjson("step1.json")
    b = np.polyfit(T.gd, T.points, 1)[0]
    assert abs(b - s1["primary_ols"]["slope"]) < 1e-10
    assert s1["primary_ols"]["ci95"][0] < b < s1["primary_ols"]["ci95"][1]
    P = pd.read_csv(OUT / "step1_poisson_marginal.csv")
    assert len(P) == 40 and (P.marginal > 0).all()
    assert abs(P.marginal.mean() - s1["sensitivity_poisson"]["mean"]) < 1e-12
    pooled = s1["rule_of_thumb"]["pooled"]
    assert pooled["points"] == T.points.sum() and pooled["goals"] == T.gf.sum()


@built
def test_step2_k_both_fits():
    D = pd.read_csv(OUT / "step2_team_seasons.csv")
    s2 = par.rjson("step2.json")
    assert len(D) == 40
    assert abs((D.pv_sum * D.npxgd).sum() / (D.pv_sum ** 2).sum() - s2["no_intercept"]["slope"]) < 1e-10
    assert abs(np.polyfit(D.pv_sum, D.npxgd, 1)[0] - s2["with_intercept"]["slope"]) < 1e-10
    B = par.bk()
    assert B["k_variant"] == "amended" and B["k"] == s2["with_intercept"]["slope"]
    assert par.bk(variant="registered")["k"] == s2["no_intercept"]["slope"]


@built
def test_step3_levels_formula():
    U = par.units()
    L = pd.read_csv(OUT / "step3_levels.csv").set_index(["season", "group"])
    for (s, g), d in U[U.season.isin(par.DEV)].groupby(["season", "group"]):
        f = d[(d.minutes >= 270) & (d.minutes < 900)]
        G = d.rating_value.sum() / d.minutes.sum() * 90
        M = f.minutes.sum()
        R = (f.rating_value.sum() * 90 + 900 * G) / (M + 900)
        a = d[d.minutes >= 900]
        assert abs(L.loc[(s, g), "replacement_p90"] - R) < 1e-10
        assert abs(L.loc[(s, g), "average_p90"] - a.rating_value.sum() / a.minutes.sum() * 90) < 1e-10


@built
def test_step4_par_arithmetic_and_intervals():
    T = pd.read_parquet(OUT / "par.parquet")
    B, Breg = par.bk(), par.bk(variant="registered")
    kb, kbr = B["k"] * B["b"], Breg["k"] * Breg["b"]
    assert np.allclose(T.PAR, (T.value_p90 - T.replacement_p90) * T.minutes / 90 * kb)
    assert np.allclose(T.PAA, (T.value_p90 - T.average_p90) * T.minutes / 90 * kb)
    assert np.allclose(T.PAR_per38, (T.value_p90 - T.replacement_p90) * 38 * kb)
    assert np.allclose(T.PAR_reg, T.PAR * kbr / kb)
    assert (T.PAR_lo <= T.PAR_hi).all() and (T.PAA_lo <= T.PAA_hi).all()
    inside = ((T.PAR >= T.PAR_lo) & (T.PAR <= T.PAR_hi))[T.minutes >= 900].mean()
    assert inside > 0.95
    assert (T[T.season == par.CUR].level_season == "2025-26").all()
    # 2026-27: only rounds 1-10 (allowed) matches feed the values
    pm = par.player_matches()
    assert set(pm.match_id) <= set(par.allowed().match_id)
    c = par.rjson("step4.json")["consistency"]
    assert c["max_abs_value_diff"] < 1e-9 and c["max_abs_minutes_diff"] < 1e-6


@built
def test_departure_named_arithmetic():
    T = pd.read_parquet(OUT / "par.parquet").reset_index(drop=True)
    D = pd.read_parquet(OUT / "value_p90_draws.parquet")
    draws = D[[f"d{j}" for j in range(200)]].to_numpy()
    bkd = par.rjson("bk_draws.json")
    i = T.index[(T.player_id == 123761) & (T.season == "2025-26")][0]
    j = T.index[(T.player_id == 367185) & (T.season == "2025-26")][0]
    d = par.departure(T, draws, np.array(bkd["b"]), np.array(bkd["k"]), par.bk(), int(i), int(j))
    B = par.bk()
    assert abs(d["vs_named"]["points"] - (T.value_p90[i] - T.value_p90[j]) * T.minutes[i] / 90 * B["k"] * B["b"]) < 1e-9
    assert d["vs_replacement"]["points"] == T.PAR[i] and d["vs_average"]["points"] == T.PAA[i]


@built
def test_validation_reproduces():
    s4 = par.rjson("step4.json")
    T = pd.read_parquet(OUT / "par.parquet")
    TS = par.team_seasons()
    V = TS.merge(T[T.season.isin(par.DEV)].groupby(["season", "team_id"]).PAR.sum().rename("s").reset_index())
    pred = V.s + 20
    assert abs(np.corrcoef(pred, V.points)[0, 1] - s4["amended"]["validation_i_team"]["pooled"]["pearson_r"]) < 1e-10
    assert abs((pred - V.points).abs().mean() - s4["amended"]["validation_i_team"]["pooled"]["mae"]) < 1e-10
    st = s4["amended"]["validation_ii_stability"]
    assert st["ci95"][0] < st["pearson_r"] < st["ci95"][1]
    assert st["pearson_r"] == pytest.approx(s4["registered"]["validation_ii_stability"]["pearson_r"], abs=1e-12)  # scale-free
    assert set(s4["amended"]["validation_iii_position"]) == set(par.GROUPS)


@built
def test_clubs():
    C = pd.read_parquet(OUT / "clubs.parquet")
    assert len(C) == 60
    T = pd.read_parquet(OUT / "par.parquet")
    for r in C.itertuples():
        d = T[(T.season == r.season) & (T.team_id == r.team_id)]
        assert abs(d.PAR.sum() - r.par_sum) < 1e-9
        assert r.mvp_player_id == d.sort_values("PAR").player_id.iloc[-1]
        assert 0 < r.dependency <= 1
        assert len(r.where_to_strengthen) == 3
    P = pd.read_parquet(OUT / "clubs_positions.parquet")
    for (s, t), d in C.groupby(["season", "team_id"]):
        p = P[(P.season == s) & (P.team_id == t) & P.ranked].sort_values("points_per38")
        assert list(d.where_to_strengthen.iloc[0]) == list(p.group.head(3))
    assert C[C.season.isin(par.DEV)].style_plain.notna().all()


@built
def test_diamonds_rules():
    D = pd.read_parquet(OUT / "diamonds_2025_26.parquet")
    top6 = set(par.team_seasons(["2025-26"]).sort_values(["points", "gd", "gf"], ascending=False).team.head(6))
    assert (D.age <= 24).all() and (D.minutes >= 900).all() and not D.team.isin(top6).any()
    assert D.score_par38.is_monotonic_decreasing and (D.rank_overall == np.arange(1, len(D) + 1)).all()
    assert D.diamond.sum() == len(set(D[D.top10].player_id) | set(D[D.top5_group].player_id))
    assert D.top10.sum() == 10 and (D.groupby("group").top5_group.sum() <= 5).all()
    assert D.market_value.isna().all()
    gk = D[D.group == "GK"]
    assert (gk.score_basis == "GK: shrunk own value").all()
    assert all("GK: no M0 forecast" in f for f in gk.reliability_flags)
    s6 = par.rjson("step6.json")
    assert s6["main"]["m0"]["converged"] and s6["main"]["m0"]["fit_seasons"] == ["2024-25", "2025-26"]
    assert s6["retro"]["m0"]["fit_seasons"] == ["2024-25"] and s6["retro"]["b_k"]["seasons"] == ["2024-25"]


@built
def test_retro_check_counts():
    R = pd.read_parquet(OUT / "diamonds_2024_25_retro.parquet")
    rc = par.rjson("step6.json")["retro_check"]
    d = R[R.diamond & R.played_900_next]
    assert rc["diamonds"]["n_900_next"] == len(d) and rc["diamonds"]["top20"] == int(d.top20_next.sum())
    lo, hi = rc["diamonds"]["ci95"]
    assert lo <= rc["diamonds"]["share"] <= hi


@built
def test_ratings():
    X = pd.read_parquet(OUT / "ratings.parquet")
    o = X.ovr.dropna()
    assert o.between(0, 99).all() and (X.ovr_lo90 <= X.ovr_hi90).all()
    peers = X[X.peer & X.season.isin(par.DEV)]
    blocks = [c for c in X.columns if c.startswith("block::")]
    assert peers[blocks].notna().any(axis=1).all()
    assert X[~X.peer][blocks].isna().all().all()
    v = X[X.peer & (X.season == "2025-26") & (X.group == "AM")]
    assert v.ovr.max() == 99 or v.ovr.max() >= 97


@built
def test_every_scout_statement_matches_its_analyst_numbers():
    S = pd.read_parquet(OUT / "scout_summaries.parquet")
    assert len(S) > 500
    for r in S.itertuples():
        a = json.loads(r.analyst)
        assert par.check_summary({"template": r.template, "scout": r.scout, "analyst": a}), (r.player_name, r.scout)
        if r.template in ("elite", "two_strengths", "default"):
            assert a["s1"].lower() in r.scout
        if "top 10%" in r.scout:
            assert a["gains_p90_pct"] >= 90
    # a deliberately wrong statement is caught
    r = S.iloc[0]
    a = json.loads(r.analyst)
    a["s1_rating"] = -1
    assert not par.check_summary({"template": r.template, "scout": r.scout, "analyst": a})


@built
def test_plain_language():
    pl = json.loads((ROOT / "app" / "content" / "plain_language.json").read_text(encoding="utf-8"))
    cat = json.loads((ROOT / "app" / "data" / "v2" / "positions_catalogue.json").read_text(encoding="utf-8"))["metrics"]
    keys = {m["key"] for m in pl["metrics"]}
    assert set(cat) <= keys
    assert {"gains_p90", "losses_p90", "turnovers_p90", "counters_conceded_p90", "usage", "value_per100_actions", "onoff_xgd_p90",
            "above_xg_a_p90", "above_xg_b_p90", "value_p90", "PAR", "PAA", "PAR_per38", "ovr", "axis1", "axis5"} <= keys
    for m in pl["metrics"]:
        assert m["plain_name"] and m["meaning"].endswith(".") and m["higher_is"] in ("good", "bad", "neutral") and m["technical_name"]
    assert pl["verdict_words"]["NOT TESTABLE"] == "Couldn't test"
    ids = {f["id"] for f in pl["findings"]}
    assert {"style", "opponent", "context", "system", "profiles", "shrinkage", "risk", "unusual", "par_b", "diamonds_retro"} <= ids
    models = json.loads((ROOT / "app" / "data" / "models.json").read_text(encoding="utf-8"))["models"]
    assert {f"model:{m['id']}" for m in models} <= ids
    for f in pl["findings"]:
        assert f["scout"] and f["analyst"] and f["verdict_plain"] == pl["verdict_words"][next(k for k in pl["verdict_words"] if f["verdict"].startswith(k))]
        if f["id"].startswith("par_") or f["id"] == "diamonds_retro":
            assert any(ch.isdigit() for ch in f["analyst"])


@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient
    import server
    return TestClient(server.app)


@built
def test_app_endpoints(client):
    v = client.get("/api/value?season=2025-26&limit=20").json()
    assert v["rows"][0]["PAR"] >= v["rows"][-1]["PAR"] and len(v["rows"]) == 20
    d = client.get("/api/value/departure?player=123761&season=2025-26&replacement=367185").json()
    assert d["vs_named"]["lo90"] <= d["vs_named"]["hi90"]
    v2 = ROOT / "app" / "data" / "par_v2" / "par_v2.parquet"           # the app serves PAR v2 once it has been exported
    T = pd.read_parquet(v2 if v2.exists() else ROOT / "app" / "data" / "par" / "par.parquet")
    x = T[(T.player_id == 123761) & (T.season == "2025-26")].iloc[0]
    assert abs(d["vs_replacement"]["points"] - x.PAR) < 1e-9
    assert len(client.get("/api/clubs?season=2025-26").json()["rows"]) == 20
    assert client.get("/api/clubs/13?season=2025-26").json()["team"] == "Arsenal"
    tr = client.get("/api/transfer-room").json()
    assert tr["rows"] and all(r["market_value"] is None for r in tr["rows"])
    assert client.get("/api/plain-language").json()["verdict_words"]["SUCCESS"] == "Proven"
    p = client.get("/api/value/player/367185").json()
    assert any(r["scout"] for r in p["rows"])


@built
def test_app_data_archived_with_hashes():
    arch = ROOT / "app" / "data_archive" / "pre_par"
    h = json.loads((arch / "archive_hashes.json").read_text(encoding="utf-8"))["files"]
    assert h and all(par.sha_file(arch / k) == v for k, v in h.items())
    assert not any(k.startswith("par/") for k in h)
    ex = par.rjson("export_hashes.json")["files"]
    assert all(par.sha_file(ROOT / k) == v for k, v in ex.items())


@built
def test_gallery_has_par_section_utf8():
    html = (ROOT / "reports" / "visuals" / "index.html").read_bytes().decode("utf-8")
    assert 'charset="utf-8"' in html and "par/diamonds_cards_2025-26.png" in html and "Value to the club" in html
    for f in ["points_vs_goal_difference.png", "team_par_vs_points.png", "par_top20_2025-26.png", "par_by_club_2025-26.png"]:
        assert (ROOT / "reports" / "visuals" / "par" / f).exists()


@built
def test_earlier_outputs_unchanged():
    res = par.stage_check()
    assert set(res["changed"]) <= EXPECTED_CHANGES, res["changed"]
    assert not res["missing"]
