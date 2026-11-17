"""xG v1.1: no leakage, grouped folds, the forward-selection rule, big chance kept out of finishing, v1 untouched."""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import xg_features as xf  # noqa: E402
import xg_model as v1  # noqa: E402
import xg_v11 as v11  # noqa: E402
from model_config import current_xg, xg_model  # noqa: E402

OUT = ROOT / "data" / "model" / "xg_v1.1"
needs = pytest.mark.skipif(not (OUT / "settings.json").exists(), reason="v1.1 selection not run")
needs_final = pytest.mark.skipif(not (OUT / "player_season_xg.parquet").exists(), reason="v1.1 final not run")
V1_COMMIT = "7dd7a50"


# ------------------------------------------------------------------------------------ leakage
@needs
def test_no_post_shot_or_identity_column_in_any_v11_feature_list():
    s = json.loads((OUT / "settings.json").read_text())
    banned = xf.POST_SHOT | xf.IDENTITY
    for extra in (None, "BIG_CHANCE", "CONTEXT"):
        names = set(xf.all_feature_names([s["features"]] + ([extra] if extra else [])))
        assert names and not names & banned, (extra, names & banned)
    main = set(xf.all_feature_names([s["features"]]))
    assert not main & set(xf.all_feature_names(["BIG_CHANCE", "CONTEXT"]))   # variants never leak into main


# -------------------------------------------------------------------------------------- folds
@needs
def test_folds_never_share_a_match_and_match_v1():
    o = pd.read_parquet(OUT / "oof_dev.parquet")
    assert (o.groupby("match_id").fold.nunique() == 1).all()
    o1 = pd.read_parquet(ROOT / "data" / "model" / "oof_dev.parquet")
    assert (o.event_uid.values == o1.event_uid.values).all() and (o.fold.values == o1.fold.values).all()


# ------------------------------------------------------------------------------ selection rule
def _run(lls, ece):
    return {"fold_ll": list(lls), "pooled_ece": ece}


def test_rule_needs_every_fold_and_bounded_ece():
    base = _run([0.30] * 5, 0.010)
    assert v11.rule(base, _run([0.29] * 5, 0.012))["meets_rule"]                  # ECE +0.002 is allowed
    assert not v11.rule(base, _run([0.29] * 5, 0.0121))["meets_rule"]             # +0.0021 is not
    assert not v11.rule(base, _run([0.20, 0.20, 0.20, 0.20, 0.30], 0.010))["meets_rule"]   # one fold not better
    r = v11.rule(base, _run([0.297] * 5, 0.0))
    assert r["meets_rule"] and r["folds_better"] == 5 and r["mean_gain_pct"] == pytest.approx(1.0)


def test_forward_selection_on_a_synthetic_example():
    # G2 has the largest mean gain but is worse in one fold; G3 helps everywhere but hurts calibration
    # on its own; G1 helps in every fold. After G1 is added, G3 is fine (calibration recovers).
    table = {
        ("BASE",): _run([0.300] * 5, 0.010),
        ("BASE", "G1"): _run([0.295] * 5, 0.010),
        ("BASE", "G2"): _run([0.250, 0.250, 0.250, 0.250, 0.301], 0.010),
        ("BASE", "G3"): _run([0.290] * 5, 0.020),
        ("BASE", "G1", "G2"): _run([0.240, 0.240, 0.240, 0.240, 0.296], 0.010),
        ("BASE", "G1", "G3"): _run([0.290] * 5, 0.011),
        ("BASE", "G1", "G3", "G2"): _run([0.291] * 5, 0.011),
    }
    calls = []

    def evaluate(groups):
        calls.append(tuple(groups))
        return table[tuple(groups)]
    chosen, cur, log = v11.forward_select(evaluate, ["BASE"], ["G1", "G2", "G3"])
    assert chosen == ["BASE", "G1", "G3"]
    assert cur == table[("BASE", "G1", "G3")]
    step1 = {t["candidate"]: t for t in log if t["step"] == 1}
    assert step1["G1"]["added"] and not step1["G2"]["meets_rule"] and not step1["G3"]["meets_rule"]
    assert [t["candidate"] for t in log if t["step"] == 3] == ["G2"] and not log[-1]["added"]


# ------------------------------------------------------------------ big chance is not finishing
@needs_final
def test_xg_bigchance_is_never_used_in_finishing_ratings():
    p = pd.read_parquet(OUT / "player_season_xg.parquet")
    pred = pd.read_parquet(OUT / "xg_shot_predictions.parquet").set_index("event_uid")
    shots = pd.read_parquet(ROOT / "data" / "model" / "xg_shots.parquet")
    np_s = shots[~shots.is_penalty].assign(xg=lambda s: s.event_uid.map(pred.xg),
                                           xbc=lambda s: s.event_uid.map(pred.xg_bigchance))
    team = p[~p.is_all_row].set_index(["season", "player_id", "team_id"])
    by = np_s.groupby(["season", "player_id", "team_id"])[["xg", "xbc", "goal"]].sum()
    j = team.join(by, how="inner")
    assert np.allclose(j.npxg, j.xg) and np.allclose(j.npxg_bigchance, j.xbc)
    assert np.allclose(j.np_goals_minus_xg, j.goal - j.xg)
    differs = (j.xg - j.xbc).abs() > 0.05
    assert differs.sum() > 50 and not np.allclose(j.np_goals_minus_xg[differs], (j.goal - j.xbc)[differs])
    cfg = xg_model("xg-v1.1")          # the current model moved on to xg-v1.2 on 2026-11-17
    assert cfg["version"] == "xg-v1.1" and cfg["finishing_column"] == "xg"
    assert current_xg()["finishing_column"] == "xg"
    assert "xg_bigchance" in cfg["analysis_only_columns"]
    # the finishing code path is handed the main xG only
    import inspect
    src = inspect.getsource(v11.stage_final)
    assert "finishing_table(shots, allnp, point," in src and "point = np.concatenate([oof.xg_oof.values" in src


# --------------------------------------------------------------------------- v1 is untouched
def test_v1_output_files_are_unchanged():
    rec = json.loads((OUT / "v1_file_hashes.json").read_text())
    assert len(rec) == 12
    for path, h in rec.items():
        assert hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == h, path


def _at_v1(path):
    return subprocess.run(["git", "show", f"{V1_COMMIT}:{path}"], cwd=ROOT, capture_output=True, check=True).stdout


def test_v1_code_and_card_are_unchanged():
    for path in ("src/xg_model.py", "src/xg_features.py", "tests/test_xg.py"):
        assert (ROOT / path).read_bytes().replace(b"\r\n", b"\n") == _at_v1(path).replace(b"\r\n", b"\n"), path
    card = (ROOT / "docs" / "model_card_xg.md").read_bytes().replace(b"\r\n", b"\n").decode()
    v1_card = _at_v1("docs/model_card_xg.md").replace(b"\r\n", b"\n").decode()
    assert card.startswith(v1_card.rstrip("\n") + "\n")


def test_config_lists_v11_and_names_a_current_model():
    cfg = xg_model(v11.MODEL_VERSION)
    assert cfg["predictions"] == OUT / "xg_shot_predictions.parquet"
    assert current_xg()["version"] in ("xg-v1.1", "xg-v1.2")   # xg-v1.2 is current since 2026-11-17
    assert xg_model("xg-v1")["predictions"] == ROOT / "data" / "model" / "xg_shot_predictions.parquet"
