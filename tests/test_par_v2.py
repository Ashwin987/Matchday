"""PAR v2 fixes, npxG on the card, transitions after turnovers, promising attacks ended (config/par_v2_transitions.json).

Settings committed before computing; PAR v2 arithmetic, baseline and MAE; Scout top tier consistent with its numbers (Bruno no
longer 'Solid'); big-six diamonds rule and retro check; npxG excludes penalties everywhere and the card fields add up;
transition outcomes follow their definitions; keep rule applied as written; units and variance shares; promising threshold
chosen by the rule; app endpoints; app data archived with hashes; gallery UTF-8; earlier outputs unchanged."""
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
import par_v2  # noqa: E402
import promising as pr  # noqa: E402
import transitions as tr  # noqa: E402

OUT = par_v2.OUT
have_par = pytest.mark.skipif(not (OUT / "par_v2.json").exists(), reason="PAR v2 not built")
have_tr = pytest.mark.skipif(not (tr.OUT / "summary.json").exists(), reason="transitions not built")
have_pr = pytest.mark.skipif(not (pr.OUT / "summary.json").exists(), reason="promising not built")
EXPECTED_CHANGES = {"reports/visuals/index.html", "reports/visuals/manifest.csv"}


def committed_at(path):
    t = subprocess.run(["git", "log", "--diff-filter=A", "--format=%ct", "--", path], cwd=ROOT, capture_output=True, text=True).stdout.split()
    assert t, f"{path} never committed"
    return int(t[-1])


def test_settings_committed_before_outputs():
    par_v2.rules()
    t = committed_at("config/par_v2_transitions.json")
    for f in [OUT / "par_v2.json", OUT / "npxg_check.json", tr.OUT / "build_summary.json", pr.OUT / "build_summary.json"]:
        if f.exists():
            assert t < os.path.getmtime(f), f
            assert json.loads(f.read_text(encoding="utf-8"))["settings_sha256"] == par_v2.sha()


@have_par
def test_replacement_v2_formula():
    U = par.units()
    L = pd.read_csv(OUT / "levels_v2.csv").set_index("group")
    for g, d in U[U.season.isin(par.DEV)].groupby("group"):
        f = d[(d.minutes >= 270) & (d.minutes < 900)]
        G = d.rating_value.sum() / d.minutes.sum() * 90
        M = f.minutes.sum()
        assert abs(L.loc[g, "replacement_v2_p90"] - (f.rating_value.sum() * 90 + 1800 * G) / (M + 1800)) < 1e-12
    T = pd.read_parquet(OUT / "par_v2.parquet")
    B = par.bk()
    kb = B["k"] * B["b"]
    assert np.allclose(T.PAR, (T.value_p90 - T.replacement_p90) * T.minutes / 90 * kb)
    assert np.allclose(T.replacement_p90, T.group.map(L.replacement_v2_p90), rtol=0, atol=1e-12)
    T1 = pd.read_parquet(par.OUT / "par.parquet")
    assert np.allclose(T.PAR_v1, T1.PAR) and np.allclose(T.PAA, T1.PAA)
    assert (T.PAR_lo <= T.PAR_hi).all()


@have_par
def test_team_baseline_and_mae():
    j = par_v2.rjson("par_v2.json")["b_team_baseline"]
    V = pd.read_csv(OUT / "team_baseline.csv")
    assert len(V) == 40
    assert abs((V.points - V.par_sum).mean() - j["c"]) < 1e-9
    assert abs((V.par_sum + j["c"] - V.points).abs().mean() - j["v2"]["mae"]) < 1e-9
    assert j["c_ci95"][0] < j["c"] < j["c_ci95"][1]


@have_par
def test_scout_top_tier():
    S = pd.read_parquet(OUT / "scout_summaries_v2.parquet")
    for r in S.itertuples():
        a = json.loads(r.analyst)
        assert par_v2.check_summary_v2({"template": r.template, "scout": r.scout, "analyst": a}), (r.player_name, r.scout)
        assert (r.template == "elite_ovr") == (a["ovr"] is not None and a["ovr"] >= 95)
    b = S[(S.player_name == "Bruno Fernandes") & (S.season == "2025-26")].scout.iloc[0]
    assert not b.startswith("Solid") and b.startswith("Elite attacking midfielder")
    ch = pd.read_csv(OUT / "scout_changed.csv")
    assert len(ch) == int(S.changed.sum()) and (ch.scout != ch.scout_v1).all()
    # wrong statements are caught
    r = S[S.template == "elite_ovr"].iloc[0]
    a = json.loads(r.analyst)
    a["ovr"] = 80
    assert not par_v2.check_summary_v2({"template": r.template, "scout": r.scout, "analyst": a})


@have_par
def test_big_six_diamonds_and_retro():
    D = pd.read_parquet(OUT / "diamonds_2025_26_v2.parquet")
    assert not D.team.isin(par_v2.BIG6).any() and (D.age <= 24).all() and (D.minutes >= 900).all()
    assert D.score_par38.is_monotonic_decreasing and D.top10.sum() == 10 and (D.groupby("group").top5_group.sum() <= 5).all()
    j = par_v2.rjson("par_v2.json")["d_diamonds"]
    for tag in ("v1", "v2"):
        R = pd.read_parquet(OUT / f"diamonds_2024_25_retro_{tag}rule.parquet")
        rc = j[f"retro_check_{tag}"]
        d = R[R.diamond & R.played_900_next]
        assert rc["diamonds"]["n_900_next"] == len(d) and rc["diamonds"]["top20"] == int(d.top20_next.sum())
    R2 = pd.read_parquet(OUT / "diamonds_2024_25_retro_v2rule.parquet")
    assert not R2.team.isin(par_v2.BIG6).any()
    assert j["retro_meta"]["b_k"]["seasons"] == ["2024-25"] and j["retro_meta"]["m0"]["fit_seasons"] == ["2024-25"]


@have_par
def test_npxg_excludes_penalties_and_card():
    j = par_v2.rjson("npxg_check.json")
    assert j["all_excluded"] and len(j["checks"]) >= 7
    C = pd.read_parquet(OUT / "player_npxg_card.parquet")
    S = par_v2.shots()
    np_ = S[~S.is_penalty.astype(bool)]
    g = np_.groupby(par.KEY).agg(npxg_s=("xg", "sum"), goals_s=("goal", "sum"))
    x = C.set_index(par.KEY).join(g)
    x = x[x.npxg_s.notna()]
    assert np.allclose(x.npxg, x.npxg_s) and np.allclose(x.np_goals, x.goals_s)
    assert np.allclose(C.goals_minus_npxg, C.np_goals - C.npxg)
    assert (C.goals_minus_npxg_lo90 <= C.goals_minus_npxg_hi90 + 1e-12).all()
    assert np.allclose(C.npxg_p90, C.npxg / C.minutes * 90)


@have_tr
def test_transition_outcomes_follow_definitions():
    T = pd.read_parquet(tr.OUT / "turnovers.parquet")
    assert (T.progression_m >= 0).all()
    assert (T.box <= T.final_third).all() or ((T.box == 1) & (T.final_third == 0)).sum() == 0
    assert ((T.next_own_start - T.t <= 5) == (T.regain5 == 1)).all()
    assert ((T.t_foul <= T.t_win).fillna(False) == (T.foul10 == 1)).all()
    assert T.scramble_x.dropna().between(0, 105).all()
    assert (T.t_win <= T.t + 10 + 1e-9).all()
    assert set(T.match_id) <= set(par.allowed().match_id)
    assert T.opp_possession.notna().all()


@have_tr
def test_transitions_keep_rule_and_units():
    s = json.loads((tr.OUT / "summary.json").read_text(encoding="utf-8"))
    cv = pd.read_csv(tr.OUT / "cv_table.csv")
    for k, d in s["cv"]["decision"].items():
        f = cv[cv.target == k]
        assert len(f) == 5
        wins = bool((f.model < f.baseline).all())
        assert d["keep_model"] == (wins and d["calibration_model"] <= d["calibration_baseline"] + 0.002)
    for k, v in s["variance"].items():
        assert 0 <= v["share_team_season"] <= 1 and 0 <= v["share_player"] <= 1
    St = pd.read_parquet(tr.OUT / "team_season.parquet")
    assert len(St[St.season.isin(par.DEV)]) == 40
    T = tr.with_expected()
    d = T[(T.season == "2025-26") & (T.team_id == St.team_id.iloc[0])]
    row = St[(St.season == "2025-26") & (St.team_id == St.team_id.iloc[0])].iloc[0]
    assert abs(row.above_regain5 - d.d_regain5.sum() / len(d) * 100) < 1e-9
    assert "not observed" in s["off_ball_note"]


def test_crossed_ml_recovers_simulated_variances():
    rng = np.random.default_rng(7)
    n = 20000
    g1, g2 = rng.integers(0, 40, n), rng.integers(0, 400, n)
    a, b = rng.normal(0, 0.3, 40), rng.normal(0, 0.5, 400)
    y = a[g1] + b[g2] + rng.normal(0, 1, n)
    r = tr.crossed_ml(y, g1, g2)
    assert abs(r["var_team_season"] - a.var()) < 0.06 and abs(r["var_player"] - b.var()) < 0.08 and abs(r["var_residual"] - 1) < 0.05


@have_pr
def test_promising_threshold_rule_and_attribution():
    th = json.loads((pr.OUT / "threshold.json").read_text(encoding="utf-8"))
    rel = th["reliability"]
    best = max(rel, key=lambda t: (rel[t]["r"], -float(t)))
    assert float(best) == th["chosen"]
    P = pd.read_parquet(pr.OUT / "possessions.parquet")
    I = pd.read_parquet(pr.OUT / "involvements.parquet")
    e = P[P.ended_by.notna()]
    inv = set(zip(I.possession_id, I.player_id))
    share = np.mean([(p, int(q)) in inv for p, q in zip(e.possession_id, e.ended_by)])
    assert share == 1.0                                        # every player who ended an attack has an involvement row (turnover events added)
    assert I.groupby("possession_id").ended.sum().le(1).all()
    assert not P[P[f"promising_{th['chosen']}"]].has_shot.any()
    s = json.loads((pr.OUT / "summary.json").read_text(encoding="utf-8"))
    d = s["cv"]["decision"]
    cv = pd.read_csv(pr.OUT / "cv_table.csv")
    assert d["keep_model"] == (bool((cv.model < cv.baseline).all()) and d["calibration_model"] <= d["calibration_baseline"] + 0.002)
    assert not s["named_missing"]
    S = pd.read_parquet(pr.OUT / "player_season.parquet")
    assert np.allclose(S.above_p90, (S.ended - S.exp) / S.minutes * 90)


@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient
    import server
    return TestClient(server.app)


@pytest.mark.skipif(not (ROOT / "app" / "data" / "par_v2" / "par_v2.parquet").exists(), reason="not exported")
def test_app(client):
    r = client.get("/api/rest-defence?season=2025-26").json()
    assert len(r["rows"]) == 20 and "not observed" in r["note"]
    t = client.get("/api/players/123761/transitions").json()
    assert t["transitions"] and t["promising"]
    p = client.get("/api/players/123761").json()
    assert any(s.get("npxg_card") for s in p["seasons"])
    v = client.get("/api/value/player/123761").json()
    b = [x for x in v["rows"] if x["season"] == "2025-26"][0]
    assert b["scout"]["text"].startswith("Elite")
    tr_ = client.get("/api/transfer-room").json()
    assert tr_["par_version"] == "v2" and not any(x["team"] in par_v2.BIG6 for x in tr_["rows"])
    pl = client.get("/api/plain-language").json()
    assert pl["version"] == "plain-language-v2" and {"above_regain5", "ended_p90", "npxg_per_shot"} <= {m["key"] for m in pl["metrics"]}


@pytest.mark.skipif(not (par_v2.ARCH / "archive_hashes.json").exists(), reason="not exported")
def test_archive_and_export_hashes():
    h = json.loads((par_v2.ARCH / "archive_hashes.json").read_text(encoding="utf-8"))["files"]
    assert h and all(par.sha_file(par_v2.ARCH / k) == v for k, v in h.items())
    assert not any(k.startswith("par_v2/") for k in h)
    ex = par_v2.rjson("export_hashes.json")["files"]
    assert all(par.sha_file(ROOT / k) == v for k, v in ex.items())


@pytest.mark.skipif(not (ROOT / "reports" / "visuals" / "par_v2").exists(), reason="visuals not built")
def test_gallery_utf8():
    html = (ROOT / "reports" / "visuals" / "index.html").read_bytes().decode("utf-8")
    assert 'charset="utf-8"' in html and "par_v2/rest_defence_table_2025-26.png" in html and "par/diamonds_cards_2025-26.png" in html
    for f in ["bruno_turnovers_what_next.png", "bruno_promising_attacks_ended.png", "transitions_regain_actual_vs_expected.png",
              "promising_actual_vs_expected.png"]:
        assert (ROOT / "reports" / "visuals" / "par_v2" / f).exists()


@have_par
def test_earlier_outputs_unchanged():
    res = par_v2.stage_check()
    assert set(res["changed"]) <= EXPECTED_CHANGES, res["changed"]
    assert not res["missing"]
