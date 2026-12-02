"""Position metrics, xDuel and PSxG: registration before fitting, one-time test, keep rule, groups, metric definitions,
reliability labels, templates, cards (UTF-8), data limits, frozen files."""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import positions as pos  # noqa: E402

MOJIBAKE = re.compile("[ÃÂ�]|â€")
need = lambda f: pytest.mark.skipif(not (pos.OUT / f).exists(), reason=f"{f} not written")  # noqa: E731


def test_registration_hash_and_content():
    body = json.loads(pos.CFG.read_text(encoding="utf-8"))
    assert pos.verify_prereg() == body["settings_sha256"]
    r = body["registration"]
    assert "ALL 5" in r["keep_rule"] and "0.002" in r["keep_rule"] and "ONCE" in r["keep_rule"]
    assert r["model_class"]["params"] == pos.HGB


def test_registration_committed_before_results():
    import subprocess
    log = subprocess.run(["git", "log", "--format=%H %s", "--", "config/position_models_preregistration.json"], cwd=ROOT,
                         capture_output=True, text=True).stdout.strip().splitlines()
    assert log and log[-1].split(" ", 1)[1].startswith("Position models pre-registration")


@need("cv_results.json")
def test_keep_rule_applied():
    cv = json.loads((pos.OUT / "cv_results.json").read_text(encoding="utf-8"))["results"]
    for name, r in cv.items():
        beats = all(f["logloss_model"] < f["logloss_baseline"] for f in r["folds"])
        ece_ok = r["pooled"]["ece_model"] <= r["pooled"]["ece_baseline"] + pos.ECE_TOL
        assert r["kept"] == (beats and ece_ok) and len(r["folds"]) == 5


@need("test_scored.json")
def test_one_time_guard():
    with pytest.raises(SystemExit):
        pos.stage_test()
    t = json.loads((pos.OUT / "test_results.json").read_text(encoding="utf-8"))
    assert set(t["results"]) == set(pos.MODELS)
    cv = json.loads((pos.OUT / "cv_results.json").read_text(encoding="utf-8"))["results"]
    for name in pos.MODELS:                                     # outputs use the kept model, else the baseline
        p = pd.read_parquet(pos.OUT / f"pred_{name}.parquet")
        assert np.allclose(p.p_used, p.p_model if cv[name]["kept"] else p.p_baseline)


@need("units.parquet")
def test_groups_and_data_limits():
    import roles as rl
    U = pd.read_parquet(pos.OUT / "units.parquet")
    assert set(U.group.dropna()) <= set(pos.GROUPS) and set(U.season) <= {"2024-25", "2025-26", "2026-27"}
    assert (U.peer == (U.minutes >= 900)).all()
    C = pd.read_parquet(pos.OUT / "player_match_counts.parquet", columns=["match_id"])
    assert set(C.match_id) <= set(rl.allowed_matches().match_id)


def test_progressive_definition():
    x, y = np.array([50.0, 50.0, 80.0, 30.0]), np.array([34.0, 34.0, 10.0, 34.0])
    ex, ey = np.array([70.0, 60.0, 90.0, 20.0]), np.array([34.0, 34.0, 30.0, 34.0])
    # 55 -> 35 m (36% closer: yes); 55 -> 45 (18%: no); outside box -> inside box: yes; backwards: no
    assert pos.progressive(x, y, ex, ey).tolist() == [True, False, True, False]


def test_compute_and_labels():
    S = pd.DataFrame({"minutes": [180.0], "opp_touches": [500.0], "tackles": [6.0], "tackles_won": [4.0], "challenges_lost": [4.0]})
    for c in set(sum(([c["num"], c["den"]] for c in pos.CATALOGUE.values()), [])):
        for part in re.split(r"[+-]", c):
            if part and part not in ("90", "opp") and part not in S:
                S[part] = 0.0
    M = pos.compute(S)
    assert M.tackles_won_p90.iloc[0] == 2.0 and M.tackles_won_padj.iloc[0] == 8.0
    assert M.tackle_success.iloc[0] == pytest.approx(60.0)
    assert [pos.rel_label(v) for v in (0.75, 0.5, 0.1)] == ["reliable", "moderate", "low"]


@need("reliability.csv")
def test_templates_follow_rule():
    T = json.loads((ROOT / "config" / "position_templates.json").read_text(encoding="utf-8"))
    for g, v in T["groups"].items():
        assert len(v["panel"]) <= pos.PANEL_MAX
        for m in v["panel"]:
            assert g in pos.CATALOGUE[m["metric"]]["groups"] and m["reliability"] >= pos.REL_FLOOR
        for m in v["more"]:
            if m["flag"] == "LOW RELIABILITY":
                assert m["reliability"] is None or m["reliability"] < pos.REL_FLOOR


@need("cards_built.json")
def test_cards_and_utf8():
    built = json.loads((pos.OUT / "cards_built.json").read_text(encoding="utf-8"))
    assert len(built["built"]) == 9 and built["skipped_player_ids"] == []
    assert "Gabriel Magalhães" in built["built"]
    for p in list(pos.OUT.rglob("*.json")) + list(pos.OUT.glob("*.csv")) + [ROOT / "config" / "position_templates.json"]:
        assert not MOJIBAKE.search(p.read_text(encoding="utf-8")), p
    for n in built["built"]:
        from viz.position_card import slug
        assert (ROOT / "reports" / "visuals" / "positions" / f"position_card_{slug(n)}.png").exists()


@need("cards_built.json")
def test_card_renders(tmp_path):
    from viz import position_card as pc
    d = pc.card_data(319785)
    assert d["group"] == "CB" and d["season"] == "2025-26" and len(d["panel"]) >= 8
    assert pc.render_png(d, tmp_path / "c.png").stat().st_size > 50_000


def test_frozen_unchanged():
    import pv_v11 as pv
    f = pos.OUT / "prior_file_hashes.json"
    if not f.exists():
        pytest.skip("prior hashes not recorded")
    prior = json.loads(f.read_text())
    assert [k for k, h in prior.items() if pv.sha_file(ROOT / k) != h and not _archived_ok(k, h, pv)] == []


def test_output_hashes():
    f = pos.OUT / "output_hashes.json"
    if not f.exists():
        pytest.skip("not hashed")
    import pv_v11 as pv
    rec = json.loads(f.read_text())["files"]
    assert [p for p, h in rec.items() if pv.sha_file(ROOT / p) != h] == []


def _archived_ok(k, h, pv) -> bool:
    """app/data/ was re-exported on instruction for pv-v1.2 (2026-12-01); the previous bytes must survive unchanged in
    app/data_archive/pre_pv_v1_2/. Every other frozen file must be unchanged."""
    a = ROOT / "app" / "data_archive" / "pre_pv_v1_2" / k[len("app/data/"):]
    return k.startswith("app/data/") and a.exists() and pv.sha_file(a) == h
