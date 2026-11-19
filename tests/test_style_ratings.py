"""style-ratings-v1: the Kalman filter recovers known parameters on simulated data; pre-match ratings never use the
current or later matches; zero-sum handling; hyperparameters chosen on development seasons only; the test guard;
leave-player-out on a hand-made example; existing model files unchanged; visuals in the manifest."""
import csv
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))
import style_ratings as sr  # noqa: E402

OUT = ROOT / "data" / "context"
VIS = ROOT / "reports" / "visuals"
selected = pytest.mark.skipif(not (sr.RDIR / "settings.json").exists(), reason="style ratings not selected")
final = pytest.mark.skipif(not (OUT / "style_ratings_prematch.parquet").exists(), reason="style ratings final not run")


def simulate(n_teams=8, seasons=("2024-25", "2025-26"), h=0.4, r=0.09, seed=1, metric="m", drift=0.0):
    """Double round robin per season; true a_i, b_j fixed (or slowly drifting); y = h*home + a_i + b_j + e."""
    rng = np.random.default_rng(seed)
    a = rng.normal(0, 1.0, n_teams)
    b = rng.normal(0, 0.5, n_teams)
    a -= a.mean()
    b -= b.mean()
    rows, mid, day = [], 0, 0
    for s in seasons:
        for rep in range(2):
            for i in range(n_teams):
                for j in range(n_teams):
                    if i == j:
                        continue
                    if rep == 1:
                        a += rng.normal(0, drift, n_teams)
                    mid += 1
                    day += 1
                    for team, opp, home in ((i, j, True), (j, i, False)):
                        y = h * home + a[team] + b[opp] + rng.normal(0, np.sqrt(r))
                        rows.append({"season": s, "match_id": mid, "team_id": team, "opponent_id": opp, "home": home,
                                     "kickoff": pd.Timestamp("2024-08-01") + pd.Timedelta(days=day),
                                     "lead_share": 0.0, "trail_share": 0.0, "up_share": 0.0, "down_share": 0.0,
                                     f"y_{metric}": y})
    t = pd.DataFrame(rows).sort_values(["kickoff", "match_id", "home"], ascending=[True, True, False]).reset_index(drop=True)
    return t, a, b


HP = {"q_a": 1e-6, "q_b": 1e-6, "r": 0.09, "s": 0.0, "v0_a": 1.0, "v0_b": 0.25, "m_p": 0.0, "v_p": 1.0,
      "opponent": True, "game_state": False}


def test_filter_recovers_known_parameters_on_simulated_data():
    t, a, b = simulate()
    S = sr.Setup(t, "m", scale=(0.0, 1.0))
    r = sr.run(S, HP)
    x = r["x"]
    est_a = x[sr.N_STATIC:sr.N_STATIC + S.N]
    est_b = x[sr.N_STATIC + S.N:]
    assert np.corrcoef(est_a, a)[0, 1] > 0.97 and np.corrcoef(est_b, b)[0, 1] > 0.9
    assert abs(x[1] - 0.4) < 0.08                                            # home effect
    assert np.abs((est_a - est_a.mean()) - a).max() < 0.25


def test_hyperparameter_fit_recovers_the_noise_level():
    t, _, _ = simulate(seed=3)
    t["season"] = np.where(t.season == "2024-25", "2024-25", "2025-26")
    S = sr.Setup(t, "m", scale=(0.0, 1.0))
    f = sr.fit(S, game_state=False, maxiter=150)
    hp = sr.unpack(f["theta"])
    assert 0.06 < hp["r"] < 0.13                                             # true r = 0.09


def test_prematch_ratings_never_use_the_current_or_later_matches():
    t, _, _ = simulate(seed=5)
    S = sr.Setup(t, "m", scale=(0.0, 1.0))
    r1 = sr.run(S, HP, store=True)
    cut = t.match_id.max() // 2
    t2 = t.copy()
    later = t2.match_id >= cut
    t2.loc[later, "y_m"] = np.random.default_rng(9).permutation(t2.loc[later, "y_m"].values) * 5 + 3   # scramble the future
    r2 = sr.run(sr.Setup(t2, "m", scale=(0.0, 1.0)), HP, store=True)
    upto = (t.match_id <= cut).values                                        # the cut match itself is pre-match too
    for k in ("pred_mean", "pred_var", "a_mean", "b_mean", "opp_b_mean"):
        assert np.allclose(r1[k][upto], r2[k][upto]), k
    assert not np.allclose(r1["a_mean"][~upto], r2["a_mean"][~upto])


def test_zero_sum_metric_uses_one_observation_per_match_and_no_opponent_effect():
    t, a, _ = simulate(seed=7, metric="possession_share")
    t["y_possession_share"] = np.where(t.home, 0.5 + 0.03 + 0.05 * (a[t.team_id] - a[t.opponent_id]), np.nan)
    t.loc[~t.home, "y_possession_share"] = 1 - t.groupby("match_id").y_possession_share.transform("first")[~t.home]
    S = sr.Setup(t, "possession_share", scale=(0.5, 0.05))
    assert S.zero_sum
    r = sr.run(S, dict(HP, opponent=False), store=True)
    assert r["n_obs"] == t.match_id.nunique()                               # one per match
    est = r["x"][sr.N_STATIC:sr.N_STATIC + S.N]
    assert np.corrcoef(est, a)[0, 1] > 0.99 and np.allclose(r["x"][sr.N_STATIC + S.N:], 0)


@selected
def test_hyperparameters_were_chosen_on_development_seasons_only():
    s, h = sr.settings_and_hash()
    assert s["fit_seasons"] == ["2024-25", "2025-26"]
    t = sr.load_frame()
    m = "block_height_mix_m"
    cfg = s["metrics"][m]
    S1 = sr.Setup(t, m, scale=tuple(cfg["scale"]))
    t2 = t.copy()
    t2.loc[t2.season == "2026-27", f"y_{m}"] = 999.0                       # wreck the test season
    S2 = sr.Setup(t2, m, scale=tuple(cfg["scale"]))
    dev = sr.dev_matches(S1)
    hp = sr.unpack(cfg["theta"]["full"])
    assert sr.run(S1, hp, match_filter=dev)["ll"] == sr.run(S2, hp, match_filter=dev)["ll"]
    dev_t = t[t.season.isin(sr.DEV)]
    assert np.isclose(cfg["scale"][0], dev_t[f"y_{m}"].mean()) and np.isclose(cfg["scale"][1], dev_t[f"y_{m}"].std(ddof=0))


def test_rescoring_guard(tmp_path):
    marker = tmp_path / "scored.json"
    sr.score_test_once([{"metric": "x", "rmse": 1.0}], "h", 100, marker=marker)
    assert json.loads(marker.read_text())["results"][0]["rmse"] == 1.0
    with pytest.raises(sr.RescoreGuard):
        sr.score_test_once([{"metric": "x"}], "h", 100, marker=marker)


@final
def test_real_test_set_cannot_be_rescored_and_metrics_are_stored():
    with pytest.raises(sr.RescoreGuard):
        sr.stage_test()
    m = json.loads(sr.MARKER.read_text())
    assert m["settings_sha256"] == sr.settings_and_hash()[1] and len(m["results"]) > 0 and m["n_matches"] == 100


@final
def test_outputs_have_the_required_columns_and_flags():
    p = pd.read_parquet(OUT / "style_ratings_prematch.parquet")
    for c in ("team", "match_id", "date", "metric", "a_mean", "a_sd", "b_mean", "b_sd", "low_confidence", "version",
              "data_version"):
        assert c in p, c
    first = p[p.metric == "axis1"].sort_values("date").groupby("team").head(5)
    assert first.low_confidence.all()
    assert p[p.metric.isin(["possession_share", "field_tilt"])].b_mean.isna().all()
    f = pd.read_parquet(OUT / "style_ratings_fullseason.parquet")
    assert f.reporting_only.all()


# ------------------------------------------------------------------------------------- leave-player-out
def test_leave_player_out_on_a_handmade_match():
    import context_lpo as lpo
    from test_context import handmade
    ev, mt, fm = handmade()
    ev.loc[ev.type == "Tackle", "player_id"] = 77                         # the home tackle by its own player
    w = {"tackles": 0.5, "interceptions": 0.1, "clearances": 0.3, "blocks": 0.1}
    full = lpo.descriptors_from_events(ev, mt, fm, {"2024-25": set()}, w).set_index("team_id")
    out = lpo.descriptors_from_events(lpo.without_player(ev, 77), mt, fm, {"2024-25": set()}, w).set_index("team_id")
    assert full.loc[1, "ppda"] == 3.0 and np.isnan(out.loc[1, "ppda"])     # no pressing action left
    assert full.loc[1, "tackle_height_m"] == 65 and np.isnan(out.loc[1, "tackle_height_m"])
    assert out.loc[1, "possession_share"] == full.loc[1, "possession_share"]
    assert out.loc[2, "possession_share"] == full.loc[2, "possession_share"]
    assert (lpo.without_player(ev, 77).type == "End").sum() == 2          # player-less events stay


# --------------------------------------------------------------------------------------- unchanged files
def test_existing_model_files_unchanged():
    for rec_file in ("prior_model_file_hashes.json", "prior_v1_file_hashes.json", "prior_v1_1_file_hashes.json"):
        rec = json.loads((OUT / rec_file).read_text())
        for path, h in rec.items():
            assert hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == h, path


@final
def test_style_visuals_in_the_manifest_with_footers():
    from PIL import Image
    with (VIS / "manifest.csv").open(encoding="utf-8") as fh:
        rows = [r for r in csv.DictReader(fh) if r["section"] == "style_ratings"]
    assert len(rows) >= 7
    for r in rows:
        p = VIS / r["file"]
        assert p.exists() and p.stat().st_size > 0 and r["model_version"] == sr.VERSION
        if p.suffix == ".png":
            foot = Image.open(p).info.get("Description", "")
        elif p.suffix == ".gif":
            foot = Image.open(p).info.get("comment", b"").decode()
        elif p.suffix == ".html":
            t = p.read_text(encoding="utf-8")
            assert "<script src" not in t and not re.search(r"(https?:)?//[a-z0-9.-]+\.[a-z]{2,}", t, re.I)
            foot = re.search(r"<footer>(.*?)</footer>", t).group(1)
        else:
            foot = p.read_bytes().decode("latin-1")
        assert r["data_version"] in foot and sr.VERSION in foot, r["file"]
