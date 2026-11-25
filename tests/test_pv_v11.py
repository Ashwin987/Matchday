"""pv-v1.1 tests: rating rules, unchanged match values, restart baseline, tables, UTF-8 names, frozen files."""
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
import pv_v11 as pv  # noqa: E402

AV = pv.OUT / "action_values.parquet"
built = pytest.mark.skipif(not AV.exists(), reason="pv-v1.1 values not built")
tables = pytest.mark.skipif(not (pv.OUT / "player_season_pv.parquet").exists(), reason="pv-v1.1 tables not built")
MOJIBAKE = re.compile("[ÃÂ�]|â€")


@pytest.fixture(scope="module")
def av():
    return pd.read_parquet(AV)


def test_keeper_restart_needs_dead_ball():
    d = pd.DataFrame({"match_id": [1] * 6, "period": [1] * 6,
                      "type": ["foul", "keeper_throw", "pass", "keeper_throw", "shot", "pass"],
                      "src_type": ["Foul", "Pass", "Pass", "Pass", "MissedShots", "Pass"],
                      "keeper": [False, False, False, False, False, True]})
    assert list(pv.restart_kind(d)) == ["", "keeper_restart", "", "", "", "keeper_restart"]
    d2 = d.assign(period=[1, 2, 2, 2, 2, 2])           # a new period is not a dead ball from the previous action
    assert pv.restart_kind(d2)[1] == ""


@built
def test_match_columns_are_pv_v1(av):
    v1 = pd.read_parquet(ROOT / "data" / "model" / "pv_v1" / "action_values.parquet", columns=["event_uid", "value"])
    m = av[["event_uid", "match_value"]].merge(v1, on="event_uid")
    assert len(m) == len(av) == len(v1) and np.allclose(m.match_value, m.value)


@built
def test_shot_rating_is_xg_minus_prior(av):
    s = av[av.type == "shot"]
    prior = s.p_scores - s.match_offensive
    assert np.allclose(s.rating_offensive, s.xg - prior) and (s.rating_defensive == 0).all()
    assert s.xg.between(0, 1).all()


@built
def test_own_goals_moved_out(av):
    o = av[av.type == "own_goal"]
    assert (o.rating_value == 0).all() and np.allclose(o.own_goal_value, o.match_value)
    assert (av.loc[av.type != "own_goal", "own_goal_value"] == 0).all()


@built
def test_keeper_actions_and_open_play_unchanged(av):
    k = av[av.type.isin(["keeper_save", "keeper_pickup", "keeper_claim", "keeper_sweeper", "keeper_punch", "keeper_smother"])]
    assert np.allclose(k.rating_value, k.match_value)
    other = av[(av.restart_kind == "") & ~av.type.isin(["shot", "own_goal"])]
    assert np.allclose(other.rating_value, other.match_value)


@built
def test_restart_baseline_centres_dev_values(av):
    base = json.loads((pv.OUT / "restart_baseline.json").read_text())["baseline"]
    dev = av[av.season.isin(pv.pm.DEV) & (av.restart_kind != "")].copy()
    dev["zone"] = pv.zone_key(dev)
    own = dev[dev.zone.map(lambda z: base.get(z, {}).get("own_zone", False))]
    g = own.groupby("zone").rating_value.mean()
    assert g.abs().max() < 1e-9
    assert set(dev.restart_kind) <= set(pv.RESTART_TYPES + [pv.KEEPER_RESTART])
    assert (av.loc[av.restart_kind == "goal_kick", "type"] == "goal_kick").all()


@built
def test_only_allowed_matches(av):
    v1 = pd.read_parquet(ROOT / "data" / "model" / "pv_v1" / "actions.parquet", columns=["match_id"])
    assert set(av.match_id) == set(v1.match_id)
    assert av[av.season == "2026-27"].match_id.nunique() <= 100


@tables
def test_player_tables():
    t = pd.read_parquet(pv.OUT / "player_season_pv.parquet")
    av = pd.read_parquet(AV, columns=["rating_value", "player_id"])
    assert np.isclose(t.rating_value.sum(), av.rating_value[av.player_id.notna()].sum())
    for k in ("rating", "match"):
        assert (t[f"{k}_value_lo"] <= t[f"{k}_value"] + 1e-9).all() and (t[f"{k}_value"] <= t[f"{k}_value_hi"] + 1e-9).all()
    fam = [c for c in t.columns if c.startswith("rating_value_") and not c.endswith(("_lo", "_hi", "_per90"))]
    assert np.allclose(t[fam].sum(1), t.rating_value)
    assert (t.model_version == "pv-v1.1").all()


# ------------------------------------------------------------------------------------------------- encoding
def _names(df):
    return [c for c in ("player_name", "team", "opponent", "player", "match") if c in df.columns]


def test_pv_names_utf8():
    files = sorted(glob.glob(str(ROOT / "data" / "model" / "pv_v1*" / "*.parquet")))
    checked = 0
    for f in files:
        import pyarrow.parquet as pq
        cols = [c for c in pq.read_schema(f).names if c in ("player_name", "team", "opponent", "player", "match")]
        if not cols:
            continue
        d = pd.read_parquet(f, columns=cols)
        for c in cols:
            s = d[c].dropna().astype(str)
            assert not s.str.contains(MOJIBAKE).any(), (f, c)
            assert all(unicodedata.normalize("NFC", x) == x for x in s.unique()), (f, c)
            checked += 1
    assert checked >= 2
    for f in glob.glob(str(ROOT / "data" / "model" / "pv_v1*" / "*.csv")) + [str(pv.CARD)]:
        t = Path(f).read_text(encoding="utf-8")
        assert not MOJIBAKE.search(t), f
    t = pd.read_parquet(ROOT / "data" / "model" / "pv_v1" / "player_season_pv.parquet", columns=["player_name"])
    assert "Emiliano Martínez" in set(t.player_name) and "Bruno Guimarães" in set(t.player_name)


@pytest.mark.parametrize("folder", ["pv", "pv_v1_1"])
def test_pv_html_utf8(folder):
    fs = glob.glob(str(ROOT / "reports" / "visuals" / folder / "*.html"))
    if not fs:
        pytest.skip("visuals not built")
    for f in fs:
        t = Path(f).read_text(encoding="utf-8")
        assert '<meta charset="utf-8">' in t and not MOJIBAKE.search(t), f
        assert "Martínez" in t or "Guimarães" in t or "é" in t, f


def test_prior_frozen_files_unchanged():
    assert pv.check_prior() == []


def test_frozen_record_matches():
    f = pv.OUT / "frozen_hashes.json"
    if not f.exists():
        pytest.skip("pv-v1.1 not frozen yet")
    rec = json.loads(f.read_text())
    bad = [p for p, h in rec["files"].items() if pv.sha_file(ROOT / p) != h]
    assert bad == []
