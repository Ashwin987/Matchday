"""roles-v1 tests: grid, frame, features, no outcome inputs, the k rule, outputs, frozen files."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import roles as R  # noqa: E402

OUT = R.OUT
built = pytest.mark.skipif(not (OUT / "settings.json").exists(), reason="roles final not run")


def test_cell_grid():
    assert list(R.cell([0, 17.49, 17.5, 104.9, 105], [0, 22.7, 22.7, 45.4, 68])) == [0, 1, 4, 17, 17]
    assert R.cell_label(17) == "x 88-105 m, left" and R.cell_label(0) == "x 0-18 m, right"


def test_features_shares_and_rates():
    c = pd.DataFrame(0.0, index=[0, 1], columns=R.COUNT_COLS)
    c.loc[0, "on_05"], c.loc[0, "on_17"], c.loc[0, "def_00"] = 3, 1, 2
    c["minutes"], c["n_short"], c["n_def"], c["opp_touches"] = 180.0, 20.0, 4.0, 400.0
    c["n_op"], c["n_op_fwd"], c["n_op_cmp"], c["sum_prog"], c["n_op_box"] = 10.0, 4.0, 8.0, 40.0, 1.0
    f = R.features(c)
    assert np.allclose(f[R.ON].sum(1), 1) and np.allclose(f[R.DF].sum(1), 1)
    assert f.loc[0, "on_05"] == 0.75 and f.loc[1, "on_00"] == pytest.approx(1 / 18)   # no actions -> uniform
    assert f.loc[0, "short_p90"] == 10 and f.loc[0, "def_per_1000_opp_touches"] == 10
    assert f.loc[0, "fwd_share"] == 0.4 and f.loc[0, "fwd_progression_m"] == 5 and f.loc[0, "box_share"] == 0.1


def test_no_value_or_outcome_inputs():
    for col in R.COUNT_COLS + R.RAW:
        assert not any(f in col.lower() for f in R.FORBIDDEN), col
    src = (ROOT / "src" / "roles.py").read_text(encoding="utf-8")
    for bad in ("action_values", "player_season_pv", "xg_shot_predictions", "player_season_xpass", "oof_",
                "test_predictions", "final_models", "main_model", "\"goals\"", "home_score"):
        assert bad not in src, bad


def test_choose_k_rule():
    t = pd.DataFrame({"k": [6, 7, 8, 9], "bic": [-1000.0, -1030.0, -1036.0, -1040.0], "ari_mean": [0.9, 0.7, 0.8, 0.9]})
    assert R.choose_k(t) == 8           # 7 is within 1% of the best but unstable; 6 is 3.8% away
    t["ari_mean"] = 0.5
    assert R.choose_k(t) is None


def test_allowed_matches_stop_at_round_10():
    m = R.allowed_matches()
    t = m[m.season == R.TEST_SEASON]
    assert len(t) <= 100 and pd.to_datetime(t.date).max() <= pd.Timestamp("2026-11-08")
    assert set(m.season) == set(R.DEV) | {R.TEST_SEASON}


def test_attacking_frame_left_is_high_y():
    c = R.load_counts()
    y = np.arange(18) % 3
    share_left = (c[R.ON].to_numpy() * (y == 2)).sum(1) / np.maximum(c[R.ON].sum(1).to_numpy(), 1)
    assert share_left[c.position.eq("DL").to_numpy()].mean() > 0.6
    assert share_left[c.position.eq("DR").to_numpy()].mean() < 0.15


@built
def test_settings_hash_and_k_table():
    s = json.loads((OUT / "settings.json").read_text(encoding="utf-8"))
    assert (OUT / "settings.sha256").read_text().strip() == R.sha(s)
    t = pd.read_csv(OUT / "k_table.csv")
    assert list(t.k) == R.KS and len(list((OUT / "boot").glob("boot_*.json"))) == R.N_BOOT
    assert R.choose_k(t) == s["chosen_k_by_rule"]
    if s["chosen_k_by_rule"] is None:          # recorded deviation: the k used and why
        assert not t.chosen.any() and s["k_deviation"]["k"] == s["chosen_k"] and s["k_deviation"]["reason"]
        assert t.set_index("k").loc[s["chosen_k"], "stable"]
    else:
        assert s["chosen_k"] == int(t.loc[t.chosen, "k"].iloc[0])


@built
def test_season_memberships():
    s = pd.read_parquet(OUT / "season_memberships.parquet")
    k = json.loads((OUT / "settings.json").read_text())["chosen_k"]
    P = s[[f"p_role_{j}" for j in range(1, k + 1)]].to_numpy()
    assert np.allclose(P.sum(1), 1) and (s.role == P.argmax(1) + 1).all()
    assert (s.minutes >= R.MIN_UNIT).all() and not s.listed_position.eq("GK").any()
    assert set(s[~s.projected].season) == set(R.DEV) and set(s[s.projected].season) <= {R.TEST_SEASON}
    assert not s.duplicated(["season", "player_id", "team_id"]).any()
    gk = pd.read_parquet(OUT / "goalkeepers.parquet")
    assert not set(map(tuple, gk[["season", "player_id", "team_id"]].values)) & set(
        map(tuple, s[["season", "player_id", "team_id"]].values))


@built
def test_match_memberships():
    m = pd.read_parquet(OUT / "match_memberships.parquet")
    k = json.loads((OUT / "settings.json").read_text())["chosen_k"]
    P = m[[f"p_role_{j}" for j in range(1, k + 1)]].to_numpy()
    assert np.allclose(P.sum(1), 1) and (m.minutes >= R.MIN_MATCH).all() and not m.position.eq("GK").any()
    assert m.match_id.isin(R.allowed_matches().match_id).all()
    s = m.dropna(subset=["season_role"])
    assert ((s.switched == 1) == (s.role != s.season_role)).all()


@built
def test_names_utf8():
    s = pd.read_parquet(OUT / "season_memberships.parquet")
    names = set(s.player_name)
    assert any("ã" in n or "é" in n or "ü" in n for n in names)
    assert not any("�" in n or "Ã" in n for n in names)


def test_frozen_model_files_unchanged():
    assert R.check_frozen() == []
