"""Turnover danger: pre-registration committed before fitting and unchanged; turnovers outfield-only from allowed matches;
windows consistent; out-of-fold expectations; the keep rule applied as written; player tables arithmetic; PV gap arithmetic;
named players; visuals in the gallery (UTF-8); app block; app data archived with hashes; frozen files unchanged."""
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
import turnover_danger as td  # noqa: E402

OUT = td.OUT
built = pytest.mark.skipif(not (OUT / "player_season.parquet").exists(), reason="turnover danger not built")


def test_prereg_unchanged_and_committed_before_fitting():
    td.verify_prereg()
    first = subprocess.run(["git", "log", "--diff-filter=A", "--format=%ct", "--", "config/turnover_danger.json"], cwd=ROOT,
                           capture_output=True, text=True).stdout.split()
    assert first, "config/turnover_danger.json was never committed"
    if (OUT / "cv_decision.json").exists():
        assert int(first[-1]) < os.path.getmtime(OUT / "cv_decision.json")
        assert json.loads((OUT / "cv_decision.json").read_text())["settings_sha256"] == td.verify_prereg()


@built
def test_turnovers_allowed_outfield_and_windows():
    import roles as rl
    T = pd.read_parquet(OUT / "turnovers.parquet")
    assert set(T.match_id) <= set(rl.allowed_matches().match_id)
    u = pd.read_parquet(ROOT / "data" / "positions_v2" / "units.parquet")
    gk = set(map(tuple, u[u.group == "GK"][["season", "player_id"]].values))
    assert not any((s, p) in gk for s, p in zip(T.season, T.player_id))
    assert set(T.kind) == {"failed pass", "failed take-on", "dispossessed", "miscontrol", "error"}
    assert not T.event_uid.duplicated().any()
    assert ((T.kind == "error") | T.counted).all() and not T[~T.counted].kind.ne("error").any()
    for w in ("a", "b"):
        assert ((T[f"xg_{w}"] > 0) <= (T[f"shot_{w}"] == 1)).all()
        assert (T[f"goal_{w}"] <= T[f"shot_{w}"]).all()
    assert (T.counter_shot_a <= T.shot_a).all() and (T.counter_shot_b <= T.shot_b).all()
    assert (T[T.opp_possession.isna()].shot_a == 0).all()
    # the window-a possession is the opponent's
    A = pd.read_parquet(ROOT / "app" / "data" / "v2" / "actions_v2.parquet", columns=["possession_id", "team_id"]).drop_duplicates("possession_id")
    m = T.dropna(subset=["opp_possession"]).merge(A, left_on="opp_possession", right_on="possession_id", suffixes=("", "_p"))
    assert (m.team_id_p == m.opp_id).all() and len(m) == T.opp_possession.notna().sum()


@built
def test_keep_rule_applied_as_registered():
    cv = pd.read_csv(OUT / "cv_table.csv")
    dec = json.loads((OUT / "cv_decision.json").read_text())["decision"]
    assert set(dec) == set(td.TARGETS)
    for t, d in dec.items():
        f = cv[cv.target == t]
        assert len(f) == 5
        wins = bool((f.model < f.baseline).all())
        assert d["model_better_all_folds"] == wins
        assert d["keep_model"] == (wins and d["calibration_model"] <= d["calibration_baseline"] + td.ECE_TOL)
    P = pd.read_parquet(OUT / "predictions.parquet")
    dev = P[P.season.isin(td.DEV)]
    for t, d in dec.items():
        col = "model_" if d["keep_model"] else "baseline_"
        assert np.allclose(dev[f"exp_{t}"], dev[f"{col}{t}"])
    assert P[[f"exp_{t}" for t in td.TARGETS]].notna().all().all()
    assert set(P.season) == {"2024-25", "2025-26", "2026-27"}


@built
def test_player_table_arithmetic():
    P = pd.read_parquet(OUT / "player_season.parquet")
    assert (P.minutes >= 900).all() and (P.group != "GK").all()
    for t in td.TARGETS:
        assert np.allclose(P[f"above_{t}_p90"], P[f"{t}_p90"] - P[f"exp_{t}_p90"])
        assert (P[f"above_{t}_p90_lo"] <= P[f"above_{t}_p90_hi"]).all()
        assert P[f"above_{t}_p90_pct"].between(0, 100).all()
    T = td.turnovers_with_expected()
    b = T[(T.player_id == 123761) & (T.season == "2025-26")]
    r = P[(P.player_id == 123761) & (P.season == "2025-26")].iloc[0]
    assert r.n == len(b) and abs(r.xg_a - b.xg_a.sum()) < 1e-9 and abs(r.exp_xg_a - b.exp_xg_a.sum()) < 1e-6
    rel = json.loads((OUT / "reliability.json").read_text())
    assert all(-1 <= v["r"] <= 1 and v["n_player_seasons"] > 50 for v in rel.values())


@built
def test_pv_gap_arithmetic():
    G = pd.read_parquet(OUT / "pv_gap_player_season.parquet")
    assert np.allclose(G.gap_goal, G.goal10 - G.pv_p) and np.allclose(G.gap_npxg, G.npxg10 - G.pv_p)
    T = pd.read_parquet(OUT / "pv_turnovers.parquet")
    assert T.pv_action.all() and set(T.kind) <= {"failed pass", "failed take-on"}
    assert T.pv_p_concedes.between(0, 1).all() and set(T.goal10) <= {0, 1}
    res = json.loads((OUT / "pv_gap.json").read_text())
    c = res["gap_vs_usage"]["development"]["gap_npxg_per100"]
    assert c["interval90"][0] <= c["spearman"] <= c["interval90"][1]


@built
def test_named_players():
    N = pd.read_csv(OUT / "named_players.csv")
    assert set(N.player_id) <= set(td.NAMED)
    assert {123761, 367185, 332325, 394786} <= set(N.player_id)
    names = pd.read_parquet(ROOT / "data" / "positions_v2" / "units.parquet", columns=["player_id", "player_name"]).drop_duplicates("player_id")
    nm = names.set_index("player_id").player_name
    for pid, n in td.NAMED.items():
        if pid in nm.index:
            assert nm[pid] == n, (pid, nm[pid], n)


@built
def test_visuals_in_gallery():
    vis = ROOT / "reports" / "visuals"
    for f in ("turnover_danger/bruno_fernandes_turnover_map.png", "turnover_danger/pv_gap_vs_usage.png"):
        assert (vis / f).stat().st_size > 20_000
    html = (vis / "index.html").read_bytes().decode("utf-8")
    assert "Turnover danger" in html and "turnover_danger/bruno_fernandes_turnover_map.png" in html
    assert "Ã" not in html                                                      # no double-encoded UTF-8


@built
def test_app_block():
    if not (ROOT / "app" / "data" / "player_turnover_danger.parquet").exists():
        pytest.skip("app not re-exported")
    from fastapi.testclient import TestClient
    import server
    c = TestClient(server.app)
    S = [s for s in c.get("/api/players/123761").json()["seasons"] if s["season"] == "2025-26"][0]
    t = S["turnover_danger"]
    P = pd.read_parquet(OUT / "player_season.parquet")
    r = P[(P.player_id == 123761) & (P.season == "2025-26")].iloc[0]
    assert abs(t["above_xg_a_p90"] - r.above_xg_a_p90) < 1e-9 and t["group"] == r.group


def test_app_data_archived_with_hashes():
    import pv_v11 as pv
    arch = ROOT / "app" / "data_archive" / "pre_turnover_danger"
    if not arch.exists():
        pytest.skip("app data not re-exported for turnover danger")
    h = json.loads((arch / "archive_hashes.json").read_text())
    assert h["files"] and all(pv.sha_file(arch / k) == v for k, v in h["files"].items())


def test_frozen_unchanged():
    import pv_v11 as pv
    prior = json.loads((OUT / "prior_file_hashes.json").read_text())
    assert [k for k, h in prior.items() if pv.sha_file(ROOT / k) != h] == []
