"""Positions v2: groups (FWL/FWR -> W, hybrid rule), reliability reporting, quota panels, pre-registration before fitting,
calibrated models and keep rule, fresh-data test gate, cards (UTF-8), v1 untouched."""
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import positions_v2 as v2  # noqa: E402

MOJIBAKE = re.compile("[ÃÂ�]|â€")
need = lambda f: pytest.mark.skipif(not (v2.OUT / f).exists(), reason=f"{f} not written")  # noqa: E731


@need("units.parquet")
def test_groups():
    U = pd.read_parquet(v2.OUT / "units.parquet")
    assert v2.GROUP_OF["FWL"] == v2.GROUP_OF["FWR"] == "W"
    assert (U.hybrid == (U.share < 0.5)).all()
    assert U[U.hybrid].second_group.notna().all()
    saka = U[(U.player_id == 367185) & U.peer]
    assert set(saka.group) == {"W"}


@need("reliability.csv")
def test_reliability_reporting():
    R = pd.read_csv(v2.OUT / "reliability.csv")
    assert {"n", "r", "r_lo90", "r_hi90", "reliability", "label"} <= set(R.columns)
    pos_r = R[R.r > 0]
    assert np.allclose(pos_r.reliability, 2 * pos_r.r / (1 + pos_r.r))
    assert R[R.r <= 0].reliability.isna().all() and (R[R.r <= 0].label == "low").all()
    ok = R.dropna(subset=["r"])
    assert ((ok.r_lo90 <= ok.r + 1e-9) & (ok.r <= ok.r_hi90 + 1e-9)).all()


def test_templates_rules():
    T = json.loads(v2.TEMPLATES.read_text(encoding="utf-8"))
    U = pd.read_parquet(v2.OUT / "player_season_metrics.parquet")
    for g, v in T["groups"].items():
        assert v["blocks"][0]["block"] == v2.FIRST_BLOCK[g]
        quotas = {b["block"]: b["quota"] for b in v2.BLOCKS[g]}
        chosen = []
        for b in v["blocks"]:
            assert len(b["chosen"]) <= quotas[b["block"]]
            assert (b["unfilled"] is None) == (len(b["chosen"]) == quotas[b["block"]])
            for m in b["chosen"]:
                assert m["always_shown"] or m["reliability"] >= v2.REL_FLOOR
                chosen.append(m["metric"])
        P = U[U.season.isin(v2.DEV) & (U.group == g) & U.peer]
        free = [c for c in chosen if c not in v2.ALWAYS_SHOW.get(g, [])]
        for i, a in enumerate(free):
            for b in free[i + 1:]:
                assert abs(P[a].corr(P[b])) <= v2.REDUNDANT + 1e-9, (g, a, b)
    gk = [m for b in T["groups"]["GK"]["blocks"] for m in b["chosen"]]
    assert {"gk_goals_prevented_p90", "gk_goals_prevented_per_sot"} <= {m["metric"] for m in gk}


def test_prereg_committed_before_fit():
    assert v2.verify_prereg() == json.loads(v2.CFG.read_text(encoding="utf-8"))["settings_sha256"]
    log = subprocess.run(["git", "log", "--format=%s", "--", "config/position_models_v2_preregistration.json"], cwd=ROOT,
                         capture_output=True, text=True).stdout.strip().splitlines()
    assert log and log[-1].startswith("Position models v2 pre-registration")


@need("cv_results.json")
def test_keep_rule_and_status():
    cv = json.loads((v2.OUT / "cv_results.json").read_text(encoding="utf-8"))
    assert cv["registration_sha256"] == v2.verify_prereg()
    for name, r in cv["results"].items():
        beats = all(f["logloss_model"] < f["logloss_baseline"] for f in r["folds"])
        ece_ok = r["pooled"]["ece_model"] <= r["pooled"]["ece_baseline"] + v2.v1.ECE_TOL
        assert r["kept"] == (beats and ece_ok)
        assert r["status"] == ("CV-validated, test pending" if r["kept"] else "not kept (baseline stays)")


def test_fresh_gate_refuses_now():
    import roles as rl
    for n, rnd in ((0, rl.MAX_ROUND_2026), (49, 12), (100, 10), (100, None)):
        with pytest.raises(RuntimeError):
            v2.fresh_gate(n, rnd)
    v2.fresh_gate(50, 11)
    with pytest.raises(RuntimeError):
        v2.stage_test()
    assert not (v2.OUT / "test_scored.json").exists()


def test_aerial_pairs_one_row_per_duel():
    A = v2.aerial_pairs()
    assert A.event_uid.is_unique and not (set(A.event_uid) & set(A.partner_uid))
    full = pd.read_parquet(v2.v1.OUT / "duels_aerial.parquet")
    assert abs(len(A) - len(full) / 2) <= 5


def test_calibrated_uses_training_rows_only():
    rng = np.random.default_rng(0)
    n = 4000
    d = pd.DataFrame({"match_id": rng.integers(0, 200, n), "x_m": rng.uniform(0, 105, n), "y_m": rng.uniform(0, 68, n),
                      "gs": 0, "home": rng.integers(0, 2, n), "opp_prior": rng.uniform(0.3, 0.7, n), "dtype": "a"})
    d["y"] = (rng.random(n) < 0.3 + 0.004 * d.x_m).astype(int)
    m = v2.Calibrated(lambda: v2.v1.HGBModel(["x_m", "y_m", "gs", "home", "opp_prior"], ["dtype"])).fit(d)
    p = m.predict(d)
    assert ((p > 0) & (p < 1)).all() and abs(p.mean() - d.y.mean()) < 0.03


@need("cards_built.json")
def test_cards():
    b = json.loads((v2.OUT / "cards_built.json").read_text(encoding="utf-8"))
    assert len(b["built"]) == 10 and "Mohamed Salah" in b["built"] and b["skipped_player_ids"] == []
    from viz.position_card import slug
    for n in b["built"]:
        assert (ROOT / "reports" / "visuals" / "positions_v2" / f"position_card_v2_{slug(n)}.png").exists()
    raya = json.loads((v2.OUT / "cards" / "david_raya.json").read_text(encoding="utf-8"))
    gp = [m for blk in raya["blocks"] for m in blk["items"] if m["metric"] == "gk_goals_prevented_p90"][0]
    assert gp["interval90"][0] < gp["value"] < gp["interval90"][1] and gp["always_shown"]
    for p in list(v2.OUT.rglob("*.json")) + list(v2.OUT.glob("*.csv")) + [v2.TEMPLATES]:
        assert not MOJIBAKE.search(p.read_text(encoding="utf-8")), p


def test_v1_and_frozen_unchanged():
    import pv_v11 as pv
    f = v2.OUT / "prior_file_hashes.json"
    prior = json.loads(f.read_text())
    assert any(k.startswith("data/positions/") for k in prior) and "config/position_models_preregistration.json" in prior
    assert [k for k, h in prior.items() if pv.sha_file(ROOT / k) != h and not _archived_ok(k, h, pv)] == []


def test_output_hashes():
    f = v2.OUT / "output_hashes.json"
    if not f.exists():
        pytest.skip("not hashed")
    import pv_v11 as pv
    assert [p for p, h in json.loads(f.read_text())["files"].items() if pv.sha_file(ROOT / p) != h] == []


def _archived_ok(k, h, pv) -> bool:
    """app/data/ was re-exported on instruction for pv-v1.2 (2026-12-01); the previous bytes must survive unchanged in
    app/data_archive/pre_pv_v1_2/. Every other frozen file must be unchanged."""
    a = ROOT / "app" / "data_archive" / "pre_pv_v1_2" / k[len("app/data/"):]
    return k.startswith("app/data/") and a.exists() and pv.sha_file(a) == h
