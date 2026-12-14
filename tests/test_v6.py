"""v6 (Part 7.1): definitions on hand-checked matches, set-piece identification on hand-checked events, multilevel fits on
synthetic data, leverage by hand, shrinkage, tactic qualification, the fit score, relevance on pages, label rules, clean
values, and provenance of every new number. Saved outputs are checked when present (data/ and app/data/ are local)."""
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "app"))
import v6_common as c  # noqa: E402

V6 = ROOT / "data" / "v6"
APPV6 = ROOT / "app" / "data" / "v6"
built = pytest.mark.skipif(not (V6 / "player_minutes.parquet").exists(), reason="v6 outputs not built (src/v6_*.py)")
app_built = pytest.mark.skipif(not (APPV6 / "meta.json").exists(), reason="app/data/v6 not built (app/build_data_v6.py)")


# ------------------------------------------------------------------------------------------------ configs
def test_configs_hash_checked_and_committed_before_results():
    D, P = c.defs(), c.prereg()                    # raises on a hash mismatch
    assert P["definitions"]["settings_sha256"] == json.loads((ROOT / "config" / "v6_definitions.json").read_text(encoding="utf-8"))["settings_sha256"]
    d = json.loads((ROOT / "config" / "v6_prereg.json").read_text(encoding="utf-8"))
    assert hashlib.sha256(c.canon(d["amendment_1"])).hexdigest() == d["amendment_1_sha256"]
    assert "before" in d["amendment_1"]["written"]
    for t in ("HIGH_PRESS_433", "LOW_BLOCK_541", "COUNTER_442"):
        assert D["tactics"][t]["formations"], t


# ------------------------------------------------------------------------------------------------ 1. definitions on 3 hand-checked matches
@built
def test_definitions_on_hand_checked_matches():
    G = pd.read_parquet(V6 / "player_minutes.parquet", filters=[("match_id", "in", [1821107, 1821097, 1821189])])
    # (a) Nottingham Forest 0-1 Fulham, 2024-25 (Fulham scored at 50'): Forest trail from 50'; their minutes from 70' are LATE, Fulham's are not
    f = G[G.match_id == 1821107]
    forest, fulham = f[f.team_id == 174], f[f.team_id == 170]
    assert forest[forest.match_minute >= 70].late.all() and len(forest[forest.match_minute >= 70]) > 0
    assert not forest[forest.match_minute < 70].late.any()
    assert not fulham.late.any()                                        # leading from 50' to the end
    assert not f.six_pointer.any() and not f.vs_top6.any()              # 7th v 11th
    # (b) Southampton 1-1 Ipswich, 2024-25: 20th v 19th = a six-pointer for both, not a top-six match
    s = G[G.match_id == 1821097]
    assert s.six_pointer.all() and s.at_bottom6.all() and not s.vs_top6.any()
    # (c) Arsenal 2-2 Liverpool, 2024-25: 2nd v 1st = against the top six for both, not a six-pointer
    a = G[G.match_id == 1821189]
    assert a.vs_top6.all() and not a.six_pointer.any()


def test_final_table_order():
    t = c.final_tables()
    t25 = t[t.season == "2024-25"].set_index("team")
    assert t25.loc["Liverpool", "rank"] == 1 and t25.loc["Southampton", "rank"] == 20
    assert t25.loc["Ipswich", "bottom_six"] and t25.loc["Arsenal", "top_six"] and not t25.loc["Nottingham Forest", "top_six"]
    assert t.groupby("season").size().to_dict() == {"2024-25": 20, "2025-26": 20, "2026-27": 20}


# ------------------------------------------------------------------------------------------------ 2. set-piece identification on 3 hand-checked events
def test_setpiece_identification_hand_checked():
    import v6_setpieces as sp
    ev = pd.DataFrame({"type": ["Pass"] * 5, "qualifiers": [
        '[{"type": "Cross", "value": null}, {"type": "CornerTaken", "value": null}, {"type": "PassEndY", "value": "83.3"}, {"type": "PassEndX", "value": "71.7"}]',  # 1821107_170_19
        '[{"type": "Zone", "value": "Back"}, {"type": "PassEndX", "value": "13.4"}, {"type": "FreekickTaken", "value": null}, {"type": "PassEndY", "value": "38.5"}]',  # 1821107_170_48
        '[{"type": "PassEndY", "value": "69.3"}, {"type": "PassEndX", "value": "92.2"}, {"type": "ThrowIn", "value": null}]',                                           # 1821107_174_32: into the box
        '[{"type": "ThrowIn", "value": null}, {"type": "PassEndY", "value": "7.3"}, {"type": "PassEndX", "value": "46.2"}]',                                             # 1821107_174_6: not into the box
        '[{"type": "Penalty", "value": null}, {"type": "PassEndX", "value": "88"}]']})
    assert list(sp.classify(ev)) == ["corner", "free_kick", "throw_in_box", "", ""]


@built
def test_setpiece_identification_on_saved_events():
    import v6_setpieces as sp
    ev = pd.read_parquet(ROOT / "data" / "clean" / "events_all.parquet", columns=["event_uid", "type", "qualifiers"],
                         filters=[("event_uid", "in", ["1821107_170_19", "1821107_170_48", "1821107_174_32", "1821107_174_6"])]).set_index("event_uid")
    k = dict(zip(ev.index, sp.classify(ev)))
    assert k == {"1821107_170_19": "corner", "1821107_170_48": "free_kick", "1821107_174_32": "throw_in_box", "1821107_174_6": ""}


# ------------------------------------------------------------------------------------------------ 3. multilevel fits recover a known variance and find none when there is none
def test_logistic_multilevel_recovers_and_rejects():
    rng = np.random.default_rng(11)
    J, n = 200, 40
    g = np.repeat(np.arange(J), n)
    xg = rng.uniform(0.03, 0.5, J * n)
    X = np.c_[np.ones(J * n), c.logit_clip(xg)]
    b = rng.normal(0, 0.6, J)
    y = rng.random(J * n) < c.expit(X[:, 1] + b[g])
    m = c.LogitRI(y, X, g).fit()
    assert 0.4 < m.s < 0.8 and m.p < 1e-6
    y0 = rng.random(J * n) < c.expit(X[:, 1])
    m0 = c.LogitRI(y0, X, g).fit()
    assert m0.p > 0.05 and m0.s < 0.25


def test_gaussian_multilevel_slope_recovers_and_rejects():
    rng = np.random.default_rng(12)
    J, n = 200, 50
    g = np.repeat(np.arange(J), n)
    x = rng.normal(size=J * n)
    w = rng.uniform(0.2, 1.5, J * n)
    X = np.c_[np.ones(J * n), x]
    for sd, expect in ((0.5, True), (0.0, False)):
        u0, u1 = rng.normal(0, 0.7, J), rng.normal(0, sd, J)
        y = 1 + 0.3 * x + u0[g] + u1[g] * x + rng.normal(size=J * n) / np.sqrt(w)
        full, ri = c.lmm(y, X, X, g, weights=w), c.lmm(y, X, X[:, :1], g, weights=w)
        p = c.p_boundary(2 * (full.llf - ri.llf), 2)
        assert (p < 0.05) == expect
        if expect:
            assert 0.15 < full.cov_re[1, 1] < 0.4                      # true slope variance 0.25
        assert abs(full.fe_params[1] - 0.3) < 0.1


def test_boundary_p():
    assert c.p_boundary(0.0, 1) == 0.5
    assert abs(c.p_boundary(2.706, 1) - 0.05) < 0.001
    assert abs(c.p_boundary(5.138, 2) - 0.05) < 0.002


# ------------------------------------------------------------------------------------------------ 4. leverage on a hand-computed example
@built
def test_leverage_hand_computed():
    import v6_pressure as vp
    M = json.loads((V6 / "wp_model.json").read_text(encoding="utf-8"))
    coef, icpt = np.array(M["coef"]), np.array(M["intercept"])
    # home side, 0-0 at minute 80, eleven v eleven, equal Elo: features by hand
    t = 80 / 90
    x = [0, 0, 0, t, t * t] + ([0, 0, 0, 0] if M["kept"] == "full" else [])
    x1 = [1, t, t * t, t, t * t] + ([0, 0, 0, 0] if M["kept"] == "full" else [])
    sm = lambda z: np.exp(z - z.max()) / np.exp(z - z.max()).sum()  # noqa: E731
    p0, p1 = sm(coef @ x + icpt), sm(coef @ x1 + icpt)
    hand = (3 * p1[0] + p1[1]) - (3 * p0[0] + p0[1])
    ex = vp.wp_example(0, 80)
    assert math.isclose(ex["leverage"], hand, rel_tol=1e-9)
    assert 0.5 < hand < 2.0
    assert vp.wp_example(0, 85)["leverage"] > vp.wp_example(3, 85)["leverage"]   # a goal matters more at 0-0 than at 3-0
    assert vp.wp_example(0, 85)["leverage"] > vp.wp_example(0, 10)["leverage"]   # and more late than early


# ------------------------------------------------------------------------------------------------ 5. shrinkage on a synthetic case
def test_shrinkage_synthetic():
    raw = np.array([1.0, -1.0, 0.0, 2.0, -2.0])
    se2 = np.array([1.0, 1.0, 1.0, 1.0, 1.0])
    e = c.eb_normal(raw, se2)                         # var(raw) = 2.5, mean se2 = 1 -> tau2 = 1.5, factor 0.6
    assert math.isclose(e["tau2"], 1.5) and np.allclose(e["factor"], 0.6) and np.allclose(e["shrunk"], 0.6 * raw)
    assert np.allclose(e["hi"] - e["shrunk"], 1.645 * np.sqrt(1.5 * 1 / 2.5))
    z = c.eb_normal(np.array([0.1, -0.1, 0.0]), np.array([5.0, 5.0, 5.0]))
    assert z["tau2"] == 0 and np.allclose(z["shrunk"], 0.0)              # no spread beyond noise: everyone at the mean


def test_split_half_spearman_brown():
    r = c.spearman_brown([1, 2, 3, 4, 5, 6], [1, 2, 3, 4, 5, 6])
    assert math.isclose(r["reliability"], 1.0)
    assert c.spearman_brown([1, 2, 3, 4, 5], [5, 4, 3, 2, 1])["reliability"] == 0.0
    df = pd.DataFrame({"p": [1] * 4 + [2] * 3, "match_id": [10, 11, 12, 13, 20, 21, 22], "date": pd.to_datetime(["2024-08-01", "2024-08-08", "2024-08-15", "2024-08-22"] * 1 + ["2024-08-01", "2024-08-08", "2024-08-15"])})
    assert list(c.odd_even(df, "p")) == [0, 1, 0, 1, 0, 1, 0]


# ------------------------------------------------------------------------------------------------ 6. tactic qualification rules
def test_tactic_qualification_rules():
    import v6_profiles as vp
    D = c.defs()
    n = 90
    rng = np.random.default_rng(3)
    S = pd.DataFrame({"season": "2024-25", "match_id": np.arange(n), "team_id": 1, "formation_main": ["433"] * 30 + ["541"] * 30 + ["442"] * 30,
                      "ppda": rng.uniform(8, 25, n), "press_height_m": rng.uniform(35, 55, n), "block_height_mix_m": rng.uniform(30, 50, n),
                      "possession_share": rng.uniform(0.3, 0.7, n), "directness": rng.uniform(0.05, 0.3, n)})
    S.loc[0, ["ppda", "press_height_m"]] = [5, 70]                       # 4-3-3, most intense press, highest line -> qualifies
    S.loc[1, ["ppda", "press_height_m"]] = [5, 20]                       # intense but low -> not
    S.loc[30, ["block_height_mix_m", "possession_share"]] = [10, 0.30]   # 5-4-1 deep, little ball -> qualifies
    S.loc[31, ["block_height_mix_m", "possession_share"]] = [10, 0.50]   # deep but 50% ball -> not
    Q, counts = vp.qualify(S, D)
    assert Q.loc[0, "HIGH_PRESS_433_full"] and not Q.loc[1, "HIGH_PRESS_433_full"]
    assert Q.loc[30, "LOW_BLOCK_541_full"] and not Q.loc[31, "LOW_BLOCK_541_full"]
    assert not Q.loc[30, "HIGH_PRESS_433_full"]                          # formation must hold too
    # fewer than 30 qualifying team-matches in a development season -> style-only fallback, reported
    for t in ("HIGH_PRESS_433", "LOW_BLOCK_541", "COUNTER_442"):
        assert counts[t]["2024-25"]["used"] == "style-only"
        assert (Q[t] == Q[f"{t}_style"]).all()


# ------------------------------------------------------------------------------------------------ 7. the fit score on a synthetic template
def test_fit_score_synthetic_template():
    import v6_profiles as vp
    mu, sd = np.array([1.0, 2.0, 3.0]), np.array([0.5, 1.0, 2.0])
    X = np.array([[1.0, 2.0, 3.0], [1.5, 3.0, 5.0], [2.0, 4.0, 7.0], [1.5, np.nan, 3.0]])
    Z, d, fit = vp.fit_scores(X, mu, sd)
    assert fit[0] == 100 and math.isclose(d[1], 1.0) and fit[1] == round(100 * math.exp(-0.5)) and math.isclose(d[2], 2.0) and fit[2] == round(100 * math.exp(-2))
    assert math.isclose(d[3], math.sqrt(0.5))                            # a missing measure is skipped, not counted as average


# ------------------------------------------------------------------------------------------------ 8-10. pages: relevance, label rules, clean values, provenance
def _api():
    from fastapi.testclient import TestClient
    import server
    return TestClient(server.app)


@app_built
def test_relevance_on_pages():
    R = json.loads((APPV6 / "relevance.json").read_text(encoding="utf-8"))
    P = json.loads((APPV6 / "players.json").read_text(encoding="utf-8"))
    for pid, v in P.items():
        for scope, sp in (v.get("setpieces") or {}).items():
            allowed = set(R["set_pieces"][sp["group"]])
            assert {m["key"] for m in sp["measures"]} <= allowed, (pid, scope)
        for s_, lb in (v.get("lowblock") or {}).items():
            assert lb["group"] in R["lowblock_groups"]
        for s_, L in (v.get("tactic_fit") or {}).items():
            assert all(t["group"] == v["groups"].get(s_, t["group"]) for t in L)
        if v.get("finishing"):
            assert (set(v.get("groups", {}).values()) & set(R["finishing_groups"])) or v["finishing"]["shots"] >= 30
    assert "sp_gk_claims_p90" not in R["set_pieces"]["CB"] and R["set_pieces"]["GK"] == [m for m in R["set_pieces"]["GK"] if m in ("sp_gk_claims_p90", "sp_aerials_won_own_box_p90", "sp_clearances_p90")]
    api = _api()
    for pid in (88526, 107252):                   # a midfielder and anyone else in the file
        r = api.get(f"/api/v6/player/{pid}?season=2025-26")
        if r.status_code != 200:
            continue
        j = r.json()
        if j["group"] and j["setpieces"]["season"]:
            assert {m["key"] for m in j["setpieces"]["season"]["measures"]} <= set(R["set_pieces"][j["group"]])
        if j["group"] not in ("DM/CM", "AM"):
            assert j["lowblock"] is None
        if j["group"] not in R["pressure_groups"]:
            assert j["situations"] is None


@app_built
def test_label_rules():
    M = json.loads((APPV6 / "models.json").read_text(encoding="utf-8"))
    P = json.loads((APPV6 / "players.json").read_text(encoding="utf-8"))
    S = json.loads((V6 / "finishing_summary.json").read_text(encoding="utf-8"))
    labels = [l for v in P.values() for l in ((v.get("finishing") or {}).get("labels") or [])]
    if not S["models"]["OUTCOME"]["real"]:
        assert "Clinical finisher" not in labels
    if not S["models"]["EXECUTION"]["real"]:
        assert "Strong striker of the ball" not in labels
    for v in P.values():
        f = v.get("finishing")
        if f and "Clinical finisher" in f["labels"]:
            assert f["finishing"]["lo"] > 0
        if f and "Strong striker of the ball" in f["labels"]:
            assert f["execution"]["lo"] > 0
    T = json.loads((V6 / "pressure_tests.json").read_text(encoding="utf-8"))
    passing = {k for k, t in T["tests"].items() if t["passes"]}
    assert T["any_pass"] == bool(passing)
    for v in P.values():
        for r in v.get("pressure", []):
            assert r["measure"] in passing
    if not T["any_pass"]:
        assert M["pressure"]["statement"] == c.prereg()["PRESSURE"]["no_pass_statement"]
        assert all(not v.get("pressure") for v in P.values())
    js = (ROOT / "app" / "web" / "js" / "pages" / "v6.js").read_text(encoding="utf-8")
    assert '"Clinical finisher"' not in js and "Performs under pressure" in js and "P.any_pass" in js


@app_built
def test_no_raw_values_in_app_files():
    for n in ("players.json", "teams.json", "lists.json", "models.json"):
        t = (APPV6 / n).read_text(encoding="utf-8")
        assert "NaN" not in t and "Infinity" not in t, n
        assert '"None"' not in t and '"nan"' not in t and '"null"' not in t, n
    M = json.loads((APPV6 / "models.json").read_text(encoding="utf-8"))
    for card in M["cards"]:
        for k in ("title", "verdict_line"):
            assert "_" not in card[k], card["id"]
        assert card["verdict"] in ("Passed", "Failed", "Exploratory", "Pending")
    P = json.loads((APPV6 / "players.json").read_text(encoding="utf-8"))
    for v in list(P.values())[:400]:
        for sp in (v.get("setpieces") or {}).values():
            assert all("_" not in m["label"] for m in sp["measures"])
        for L in (v.get("tactic_fit") or {}).values():
            for t in L:
                assert all("_" not in x["label"] for x in t["helps"] + t["hurts"]), t


@app_built
def test_api_answers_are_clean():
    api = _api()
    for u in ("/api/v6/models", "/api/v6/lists?season=2025-26", "/api/v6/team/13?season=2025-26", "/api/v6/player/88526?season=2025-26"):
        r = api.get(u)
        assert r.status_code == 200, u
        t = r.text
        assert "NaN" not in t and '"None"' not in t, u


@app_built
def test_every_new_number_has_provenance():
    meta = json.loads((APPV6 / "meta.json").read_text(encoding="utf-8"))
    for n, h in meta["files"].items():
        assert hashlib.sha256((APPV6 / n).read_bytes()).hexdigest() == h, n
    for src, h in meta["sources"].items():
        assert hashlib.sha256((ROOT / src).read_bytes()).hexdigest() == h, src
    pre = c.cfg_hashes()["v6_prereg.json"]["settings_sha256"]
    for n in ("finishing_summary.json", "wp_cv.json", "clutch_summary.json", "pressure_tests.json", "setpiece_summary.json", "profiles_summary.json"):
        j = json.loads((V6 / n).read_text(encoding="utf-8"))
        assert j["provenance"]["prereg_sha256"] == pre and j["provenance"]["source"].startswith("src/v6_"), n
    M = json.loads((APPV6 / "models.json").read_text(encoding="utf-8"))
    assert M["prereg_sha256"] == pre
    # spot-check: numbers on the cards equal the saved files
    W = json.loads((V6 / "wp_cv.json").read_text(encoding="utf-8"))
    assert M["wp"]["kept"] == W["kept"] and M["wp"]["logloss_full"] == round(W["logloss_full_pooled"], 4)
    S = json.loads((V6 / "setpiece_summary.json").read_text(encoding="utf-8"))
    assert M["setpieces"]["hypothesis"]["xg"]["verdict"] == S["hypothesis"]["xg"]["verdict"]


def test_frozen_outputs_untouched_by_v6_code():
    """v6 code writes only under data/v6/ and app/data/v6/."""
    for f in ("v6_finishing.py", "v6_pressure.py", "v6_setpieces.py", "v6_profiles.py", "v6_common.py"):
        t = (ROOT / "src" / f).read_text(encoding="utf-8")
        for bad in ("data/ovr_v3", "data/par", "club_value/", "key_measures_v1.json\", \"w"):
            assert f"to_parquet(ROOT / \"{bad}" not in t
        assert ".to_parquet(" not in t or "c.OUT" in t or "OUT /" in t
