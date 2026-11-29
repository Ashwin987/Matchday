"""System fit v1: leave-player-out style, frame, screen + amendment, guard use, fit scores, names, frozen files."""
import glob
import json
import re
import sys
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import system_fit as sf  # noqa: E402
import system_fit_prereg as reg  # noqa: E402

FRAME = sf.OUT / "player_match_frame.parquet"
need_frame = pytest.mark.skipif(not FRAME.exists(), reason="frame not built")
need_scores = pytest.mark.skipif(not (sf.OUT / "fit_scores_outcome1.parquet").exists(), reason="fit scores not built")
MOJIBAKE = re.compile("[ÃÂ�]|â€")


@pytest.mark.skipif(not sf.LPO_DIR.exists(), reason="LPO not built")
def test_lpo_full_rows_reproduce_stored_descriptors():
    import context_lpo as lpo
    d = pd.read_parquet(sorted(sf.LPO_DIR.glob("chunk_*.parquet"))[17])
    st = pd.read_parquet(ROOT / "data" / "context" / "team_match_style_v1_2.parquet")
    full = d[d.removed_player_id == -1].merge(st, on=["match_id", "team_id"], suffixes=("", "_st"))
    assert len(full) == 2 * d.match_id.nunique()
    for c in [c for c in lpo.DESCRIPTORS if f"{c}_st" in full.columns]:
        a, b = full[c].astype(float).values, full[f"{c}_st"].astype(float).values
        assert np.allclose(a, b, equal_nan=True), c


@pytest.mark.skipif(not sf.LPO_DIR.exists(), reason="LPO not built")
def test_lpo_matches_reference_function():
    import context_lpo as lpo
    d = pd.read_parquet(sorted(sf.LPO_DIR.glob("chunk_*.parquet"))[40])
    r = d[d.removed_player_id != -1].iloc[3]
    _, b = lpo.team_descriptors_without_player(int(r.match_id), int(r.team_id), int(r.removed_player_id))
    x, y = r[lpo.DESCRIPTORS].astype(float).values, b.astype(float).values
    assert np.allclose(x, y, equal_nan=True)


def test_perturbed_filter_equals_rerun():
    import style_ratings as sr
    settings, _ = sr.settings_and_hash()
    t = sr.load_frame()
    cfg = settings["metrics"]["axis1"]
    S = sr.Setup(t, "axis1", scale=tuple(cfg["scale"]))
    hp = sr.unpack(cfg["theta"]["full"], True, True)
    rows = np.flatnonzero(t.team_id.values == t.team_id.iloc[5])[:30]
    sel = rows[::2]
    d = np.random.default_rng(1).normal(0, 0.3, len(sel))
    Dy = np.zeros((len(t), 1))
    Dy[sel, 0] = d
    al, af = np.full(len(rows), np.nan), np.full(len(rows), np.nan)
    sf._run_perturbed(S, hp, Dy, {r: [(k, 0)] for k, r in enumerate(rows)}, al, af)
    S.y = S.y.copy()
    S.y[sel] += d
    assert np.allclose(al, sr.run(S, hp, store=True)["a_mean"][rows], atol=1e-12)


@need_frame
def test_frame_units_and_matches():
    import roles
    f = pd.read_parquet(FRAME)
    assert set(f.match_id) <= set(roles.allowed_matches().match_id)
    u = f[f.unit]
    assert (u.minutes >= 30).all() and u.role.notna().all()
    assert (f.position != "GK").all()
    assert u[[f"own_axis{i}_lpo" for i in range(1, 6)]].notna().all().all()
    assert u[[f"opp_axis{i}" for i in range(1, 6)]].notna().all().all()
    s = json.loads((sf.OUT / "lpo_summary.json").read_text())
    assert s["full_rows_max_diff"] == 0.0


@need_frame
def test_outcome_1_is_pv_v11_sum():
    import pv_v11 as pv
    f = pd.read_parquet(FRAME).sample(200, random_state=0)
    av = pd.read_parquet(pv.OUT / "action_values.parquet", columns=["match_id", "player_id", "rating_value"])
    av = av[av.match_id.isin(set(f.match_id))]
    s = av.groupby(["match_id", "player_id"]).rating_value.sum()
    exp = [s.get((m, p), 0.0) * 90 / mi for m, p, mi in zip(f.match_id, f.player_id, f.minutes)]
    assert np.allclose(f.y1_rating_p90, exp)


@need_frame
def test_screen_reads_2024_25_only():
    import system_fit_screen as sc
    f, _ = sc.load()
    assert set(f.season) == {"2024-25"}


def test_amendment_hash_and_rule():
    body = json.loads(reg.CFG.read_text(encoding="utf-8"))
    if "amendment_1" not in body:
        pytest.skip("amendment not written")
    reg.verify()
    am = body["amendment_1"]
    added = [a["name"] for a in am["features_added"]]
    assert len(added) <= 6
    c = am["screen"]["candidates_outcome_1"]
    for a in added:
        assert c[a]["folds_positive"] == 5 and c[a]["max_abs_corr_with_preregistered"] < 0.8
    passing = sorted((v["mean_importance"], k) for k, v in c.items() if v["passes"])[::-1]
    assert added == [k for _, k in passing][:6]


def test_guard_records_only_registered_tests():
    if reg.MARKER.exists():
        done = json.loads(reg.MARKER.read_text(encoding="utf-8"))
        assert set(done) <= {"development_kept_model_test", "mover_test"}
        assert all(v["settings_sha256"] == reg.verify() for v in done.values())


@need_scores
def test_fit_scores_complete():
    f = pd.read_parquet(sf.OUT / "fit_scores_outcome1.parquet")
    assert f.groupby("player_id").team.nunique().eq(20).all()
    assert (f.lo90 <= f.fit + 1e-9).mean() > 0.95 and (f.fit <= f.hi90 + 1e-9).mean() > 0.95
    assert (f.n_boot == 200).all()


def test_names_utf8():
    files = glob.glob(str(sf.OUT / "**" / "*.parquet"), recursive=True) + glob.glob(str(sf.OUT / "**" / "*.csv"), recursive=True)
    checked = 0
    for p in files:
        if "lpo" in Path(p).parts:
            continue
        if p.endswith(".csv"):
            t = Path(p).read_text(encoding="utf-8")
            assert not MOJIBAKE.search(t), p
            continue
        import pyarrow.parquet as pq
        cols = [c for c in pq.read_schema(p).names if c in ("player_name", "team", "player_team")]
        for c in cols:
            s = pd.read_parquet(p, columns=[c])[c].dropna().astype(str).unique()
            assert not any(MOJIBAKE.search(x) for x in s), (p, c)
            assert all(unicodedata.normalize("NFC", x) == x for x in s), (p, c)
            checked += 1
    if checked:
        risk = sf.OUT / "risk" / "risk_profile.parquet"
        if risk.exists():
            assert "Martin Ødegaard" in set(pd.read_parquet(risk, columns=["player_name"]).player_name)


def test_visuals_html_utf8():
    idx = ROOT / "reports" / "visuals" / "index.html"
    if not idx.exists():
        pytest.skip("gallery not built")
    t = idx.read_text(encoding="utf-8")
    assert '<meta charset="utf-8">' in t.lower().replace("'", '"') or 'charset="utf-8"' in t.lower()
    assert not MOJIBAKE.search(t)


def test_frozen_files_unchanged():
    import pv_v11 as pv
    prior = json.loads((sf.OUT / "prior_file_hashes.json").read_text())
    assert [f for f, h in prior.items() if pv.sha_file(ROOT / f) != h] == []


def test_output_hashes_match():
    f = sf.OUT / "output_hashes.json"
    if not f.exists():
        pytest.skip("outputs not hashed yet")
    import pv_v11 as pv
    rec = json.loads(f.read_text())["files"]
    marker = "data/system_fit/test_scored.json"          # the guard's marker: appended to by design (mover test)
    assert [p for p, h in rec.items() if p != marker and pv.sha_file(ROOT / p) != h] == []
