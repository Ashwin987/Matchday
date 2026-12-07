"""Club value post-hoc amendment 2: primary-group depth charts, rotation taking (never 0), formation gaps, current club; earlier runs kept."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
A2 = ROOT / "data" / "club_value" / "amendment2"
built = pytest.mark.skipif(not (A2 / "club_value.parquet").exists(), reason="python src/club_value_a2.py all")


def test_amendment2_config_labelled_and_hashed():
    import club_value_a2 as a
    d = a.amendment2()
    assert d["amendment"]["label"] == "post-hoc amendment" and "No further amendments" in d["amendment"]["status"]


def test_take2_rotation_never_zero():
    from club_value_a2 import take2
    sh, up, T = take2(0.1, 0.4, np.array([0.5, 0.3]), np.array([0.6, 0.4]))           # outranks no one: proportional from all
    assert abs(sh[0] - 0.4) < 1e-12 and np.allclose(T[0], [0.24, 0.16]) and up[0] < 0
    sh, up, T = take2(0.4, 0.5, np.array([0.5, 0.3, 0.2]), np.array([0.5, 0.3, 0.2]))  # below him first, lowest first, then rotation
    assert abs(sh[0] - 0.5) < 1e-12 and np.allclose(T[0], [0.0, 0.3, 0.2])
    sh, up, T = take2(0.4, 0.6, np.array([0.5, 0.3, 0.2]), np.array([0.5, 0.3, 0.2]))
    assert np.allclose(T[0], [0.1, 0.3, 0.2])


@built
def test_value_table_rules():
    D = pd.read_parquet(A2 / "club_value.parquet")
    other = D[~D.is_current & ~D.formation_gap]
    assert (other.minutes > 0).all() and other.club_points.notna().all()
    assert (D[D.is_current].label == "current club").all() and not D[~D.is_current].label.eq("current club").any()
    g = D[D.formation_gap]
    assert g.club_points.isna().all() and g.minutes.isna().all() and g.gap_text.str.contains("We only model his usual position").all()
    bruno = D[D.player_id == 123761].set_index("team")
    assert bool(bruno.loc["Hull", "formation_gap"]) and bruno.loc["Man Utd", "label"] == "current club"
    R = pd.read_csv(A2 / "depth_chart_removals.csv")
    assert ((R.player_id == 424191) & (R.removed_from == "DM/CM")).any()          # Sesko out of Man Utd's DM/CM depth chart


@built
def test_mover_check_post_hoc_and_earlier_runs_kept():
    v = json.loads((A2 / "value.json").read_text(encoding="utf-8"))
    mc = v["mover_check"]
    assert mc["label"] == "post-hoc amendment, previously used sample" and mc["n"] == 52 and mc["zero_predicted_a2"] == 0
    assert {"registered", "amendment1", "amendment2"} <= set(mc)
    assert (ROOT / "data" / "club_value" / "registered_run").exists() and (ROOT / "data" / "club_value" / "club_value.parquet").exists()
    meta = json.loads((ROOT / "app" / "data" / "club_value" / "amendment2" / "meta.json").read_text(encoding="utf-8"))
    arc = ROOT / meta["archive"]
    assert (arc / "hashes.json").exists() and (arc / "club_value.parquet").exists()
