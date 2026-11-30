"""Scouting cards: card data complete and labelled, cards build, no post-move outcome is read, current data only,
UTF-8, frozen files unchanged."""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import scouting_data as sd  # noqa: E402

MOJIBAKE = re.compile("[ÃÂ�]|â€")
FORBIDDEN = ["movers.csv", "per_mover", "resid", "M0 (kept)", "scored.json", "test_2026_27", "post_minutes"]
need = pytest.mark.skipif(not (sd.OUT / "players.json").exists(), reason="cards not built")


def test_sources_never_touch_mover_outcomes():
    for f in ("src/scouting_data.py", "src/viz/scouting_card.py"):
        text = (ROOT / f).read_text(encoding="utf-8")
        code = text.split('"""', 2)[-1]                     # skip the module docstring
        assert not [w for w in FORBIDDEN if w in code], f


@need
def test_cards_complete():
    meta = json.loads((sd.OUT / "players.json").read_text(encoding="utf-8"))
    assert set(meta["cards"]) | set(meta["skipped_no_900_unit"]) == set(sd.PLAYERS)
    for n in meta["cards"]:
        c = json.loads((sd.CARDS / f"{sd.slug(n)}.json").read_text(encoding="utf-8"))
        assert c["label"] == sd.LABEL and c["name"] == n
        assert len(c["clubs"]) == 20 and sum(cl["is_current"] for cl in c["clubs"]) <= 1
        assert c["profile_unit"]["season"] in sd.CUR and c["profile_unit"]["minutes"] >= 900
        f = c["forecast"]
        assert f["lo90"] < f["value"] < f["hi90"]
        assert len(c["risk"]) == 7 and all(0 <= r["percentile"] <= 100 for r in c["risk"])
        assert [r["metric"] for r in c["risk"] if r["exploratory"]] == ["unusualness"]
        assert len(c["zones"]["now"]) == len(c["zones"]["predicted"]) == 18
        assert np.isclose(sum(c["zones"]["now"]), 1, atol=1e-6)
        for cl in c["clubs"]:
            assert (cl["top_user"] is None) == (cl["displacement"] != cl["displacement"])   # NaN iff no top user


@need
def test_ages_from_allowed_pages_only():
    import roles as rl
    a = pd.read_parquet(sd.OUT / "player_ages.parquet")
    allowed = rl.allowed_matches()
    assert set(a.match_id) <= set(allowed[allowed.season.isin(sd.CUR)].match_id)
    assert a.age.between(15, 45).all()


@need
def test_m0_excludes_current_movers_post_move_rows():
    import system_fit_model as sm
    r = sm.load_fit(sd.OUT / "m0_y1_current.pkl")
    U = sm.load_units()
    U = U[U.season.isin(sd.CUR)]
    sq = sd.squads(sd.counts())
    mv = set(sq.index[sq.current_mover])
    keep = U[~((U.season == "2026-27") & U.player_id.isin(mv))]
    assert r["n"] == keep[sd.Y].notna().sum() < U[sd.Y].notna().sum()
    assert r["fit_seasons"] == sd.CUR and r["converged"]


@need
def test_card_builds_and_reads_no_outcome(tmp_path, monkeypatch):
    from viz import scouting_card as sc
    seen = []
    for mod, fn in ((pd, "read_csv"), (pd, "read_parquet")):
        orig = getattr(mod, fn)
        monkeypatch.setattr(mod, fn, lambda p, *a, _o=orig, **k: (seen.append(str(p)), _o(p, *a, **k))[1])
    card = sc.load_card("bruno_fernandes")
    h = sc.render_html(card, tmp_path / "c.html")
    p = sc.render_png(card, tmp_path / "c.png")
    assert h.exists() and p.exists() and p.stat().st_size > 50_000
    t = h.read_text(encoding="utf-8")
    assert t.count("<svg") == 4 and "Bruno Fernandes" in t and sd.LABEL in t and not MOJIBAKE.search(t)
    assert not [s for s in seen if any(w in s for w in FORBIDDEN)]


@need
def test_outputs_utf8():
    for p in list((ROOT / "reports" / "visuals" / "scouting").glob("*.html")) + list(sd.OUT.rglob("*.json")) + list(sd.OUT.glob("*.csv")):
        assert not MOJIBAKE.search(p.read_text(encoding="utf-8")), p
    assert "Scouting cards" in (ROOT / "reports" / "visuals" / "index.html").read_text(encoding="utf-8")


def test_frozen_unchanged():
    import pv_v11 as pv
    f = sd.OUT / "prior_file_hashes.json"
    if not f.exists():
        pytest.skip("prior hashes not recorded")
    prior = json.loads(f.read_text())
    changed = [k for k, h in prior.items() if pv.sha_file(ROOT / k) != h]
    cfg = "config/system_fit_v3_preregistration.json"            # amendment 2 appended on purpose (commit 3abe3ca)
    if cfg in changed:
        import system_fit_v3_prereg as reg
        assert reg.verify() == "7f066c47f8b207ea8d8c5092b6f88bb62723688c716116da4f3efd2d4f57313d"
        reg.verify_amendment_2()
        changed.remove(cfg)
    assert changed == []


def test_output_hashes():
    f = sd.OUT / "output_hashes.json"
    if not f.exists():
        pytest.skip("not hashed")
    import pv_v11 as pv
    rec = json.loads(f.read_text())["files"]
    assert [p for p, h in rec.items() if pv.sha_file(ROOT / p) != h] == []
