"""v4.1 (post-hoc): robust-only game-state findings, FDR-corrected player movers, block-bootstrap manager ranges, and the tightened
labelled-update path of the hash audit (config/hash_updates/). Reads data/teams_v4_1/ (python src/game_state_v41.py)."""
import copy
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
V41 = ROOT / "data" / "teams_v4_1" / "v41.json"
CFG = ROOT / "config" / "game_state_v41_posthoc.json"
built = pytest.mark.skipif(not V41.exists(), reason="v4.1 outputs not built")


def canon(o):
    return json.dumps(o, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


# --------------------------------------------------------------------------------------------- item 1: labelled hash updates
import final_audit_hashes as fah  # noqa: E402

H_OLD = "a" * 64
H_NEW = "b" * 64
H_OTHER = "c" * 64
MAN = "data/x/output_hashes.json"


def _record(tmp_path, entries, manifest=MAN, name="output_hashes_update_1.json"):
    d = tmp_path / "upd"
    d.mkdir(exist_ok=True)
    (d / name).write_text(json.dumps({"label": "t", "updates_manifest": manifest, "files": entries}), encoding="utf-8")
    return d


def _row(file, actual, group=MAN):
    return {"group": group, "file": file, "expected": H_OLD, "actual": actual, "ok": actual == H_OLD, "kind": "registered output"}


GOOD = {"path": "data/x/a.json", "sha256": H_NEW, "reason": "recorded rebuild", "date": "2026-12-08"}


def test_update_listed_exact_path_and_hash_passes(tmp_path):
    rows = fah.apply_updates([_row("data/x/a.json", H_NEW)], fah.load_updates(_record(tmp_path, [GOOD])))
    assert rows[0]["ok"] and "labelled update" in rows[0]["note"] and "recorded rebuild" in rows[0]["note"]


def test_update_unlisted_change_still_fails(tmp_path):
    upd = fah.load_updates(_record(tmp_path, [GOOD]))
    rows = fah.apply_updates([_row("data/x/b.json", H_NEW), _row("data/x/a.json.bak", H_NEW)], upd)
    assert not any(r["ok"] for r in rows)


def test_update_listed_file_with_different_hash_still_fails(tmp_path):
    upd = fah.load_updates(_record(tmp_path, [GOOD]))
    rows = fah.apply_updates([_row("data/x/a.json", H_OTHER), _row("data/x/a.json", None)], upd)
    assert not any(r["ok"] for r in rows)


def test_update_for_another_manifest_does_not_apply(tmp_path):
    upd = fah.load_updates(_record(tmp_path, [GOOD]))
    rows = fah.apply_updates([_row("data/x/a.json", H_NEW, group="data/y/output_hashes.json")], upd)
    assert not rows[0]["ok"]


def test_update_does_not_touch_other_kinds(tmp_path):
    upd = fah.load_updates(_record(tmp_path, [GOOD]))
    r = _row("data/x/a.json", H_NEW)
    r["kind"] = "registered rules"
    assert not fah.apply_updates([r], upd)[0]["ok"]


@pytest.mark.parametrize("drop", ["path", "sha256", "reason", "date"])
def test_update_record_missing_field_rejected(tmp_path, drop):
    e = {k: v for k, v in GOOD.items() if k != drop}
    with pytest.raises(ValueError):
        fah.load_updates(_record(tmp_path, [e]))


@pytest.mark.parametrize("field,value", [("sha256", "46dc7d5d"), ("sha256", "Z" * 64), ("reason", "  "), ("date", "08/12/2026"),
                                         ("path", "data/x/*.json")])
def test_update_record_bad_field_rejected(tmp_path, field, value):
    e = dict(GOOD, **{field: value})
    with pytest.raises(ValueError):
        fah.load_updates(_record(tmp_path, [e]))


def test_update_record_old_dict_format_rejected(tmp_path):
    d = tmp_path / "upd"
    d.mkdir()
    (d / "u.json").write_text(json.dumps({"label": "t", "files": {"data/x/a.json": H_NEW}}), encoding="utf-8")
    with pytest.raises(ValueError):
        fah.load_updates(d)


def test_committed_update_record():
    p = ROOT / "config" / "hash_updates" / "output_hashes_update_1.json"
    assert p.exists() and not list(ROOT.glob("data/**/output_hashes_update_*.json"))   # moved out of the git-ignored data/ folder
    upd = fah.load_updates()
    assert set(upd) == {("data/system_fit/output_hashes.json", "data/system_fit/test_scored.json")}
    d = json.loads(p.read_text(encoding="utf-8"))
    assert d["record_sha256"] == hashlib.sha256(json.dumps(d["files"], sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    assert "config/hash_updates" not in (ROOT / ".gitignore").read_text(encoding="utf-8")


# --------------------------------------------------------------------------------------------- rules file
def test_posthoc_rules_and_amendment_hashes():
    d = json.loads(CFG.read_text(encoding="utf-8"))
    assert "post-hoc" in d["label"]
    assert hashlib.sha256(canon(d["rules"])).hexdigest() == d["settings_sha256"]
    assert hashlib.sha256(canon(d["amendment_1"])).hexdigest() == d["amendment_1_sha256"]
    assert d["rules"]["manager_ranges"]["min_matches"] == 8


# --------------------------------------------------------------------------------------------- item 2: robust-only rule
def test_label_rule():
    import game_state_v41 as g
    assert g.label(-1, -2, -0.5, -0.8, -1.2, -0.1) == "robust"
    assert g.label(1, 0.5, 2, -0.1, -0.5, 0.4) == "depends on method"
    assert g.label(1, 0.5, 2, -1, -2, -0.5) == "depends on method"       # both exclude zero, opposite signs
    assert g.label(0.1, -0.5, 0.6, -0.1, -0.5, 0.4) == "no clear effect"


@built
def test_robust_labels_expected():
    d = json.loads(V41.read_text(encoding="utf-8"))["robust"]
    lab = {(r["metric"], r["state"]): r["label"] for r in d["rows"]}
    assert len(lab) == 38
    assert lab[("shots_p90", "leading")] == "robust" and lab[("npxg_for_p90", "leading")] == "robust"
    assert lab[("shots_p90", "trailing")] == "depends on method" and lab[("npxg_for_p90", "trailing")] == "depends on method"
    c = d["counts"]
    assert sum(c.values()) == 38 and c["robust"] == sum(v == "robust" for v in lab.values())
    assert {(f["metric"], f["state"]) for f in d["findings"]} == {k for k, v in lab.items() if v == "robust"}


@built
def test_app_states_only_robust_findings():
    sys.path.insert(0, str(ROOT / "app"))
    import v4
    G = v4.styles()["game_state"]
    lab = {(r["metric"], r["state"]): r["label"] for r in G["rows"]}
    assert G["findings"] and all(lab[(f["metric"], f["state"])] == "robust" for f in G["findings"])
    mr = json.loads((ROOT / "app" / "content" / "model_results_v32.json").read_text(encoding="utf-8"))
    card = next(c for c in mr["cards"] if c["id"] == "game_state")
    scout = json.dumps(card.get("scout", card), ensure_ascii=False).lower()
    assert "robust" in scout


# --------------------------------------------------------------------------------------------- item 3: FDR
def test_bh_known_answer():
    import game_state_v41 as g
    p = np.array([0.001, 0.008, 0.039, 0.041, 0.042, 0.06, 0.074, 0.205, 0.212, 0.216, np.nan])
    assert g.bh(p, 0.05).sum() == 2                               # Benjamini & Hochberg (1995)-style example: first two pass
    assert not g.bh(np.array([0.5, 0.9]), 0.1).any()
    assert g.bh(np.array([0.01, 0.02, 0.03]), 0.1).all()


def test_boot_p_never_zero():
    import game_state_v41 as g
    d = np.ones(999)
    assert g.boot_p(d) == pytest.approx(2 / 1000) and g.boot_p_first(d) == 0.0


@built
def test_player_fdr_result_and_wording():
    P = json.loads(V41.read_text(encoding="utf-8"))["players"]
    assert P["q"] == 0.1 and P["units"] > 700 and len(P["metrics"]) == 7
    assert P["n_survivors"] == sum(m["survive_bh"] for m in P["metrics"].values())
    if P["n_survivors"] == 0:
        assert P["headline"].startswith("No player's numbers change clearly once game state is accounted for")
        assert "likely noise" in P["uncorrected_label"].lower() and "uncorrected" in P["uncorrected_label"].lower()
    assert P["bruno"]["text"] == "Adjusting for Man Utd's game state barely changes his numbers, so his risk-and-reward profile is his own."
    assert "amendment 1" in P["p_value"]


@built
def test_player_view_fdr_text():
    sys.path.insert(0, str(ROOT / "app"))
    import v4
    pl = v4.player(123761, "2025-26")
    assert "barely changes his numbers" in json.dumps(pl, ensure_ascii=False)
    assert pl["fdr"]["headline"]


# --------------------------------------------------------------------------------------------- item 4: manager ranges
def test_block_means_shapes_and_kalman_widens():
    import game_state_v41 as g
    a = np.linspace(-1, 1, 10)
    w, b = g.block_means(a, np.full(10, 0.3), np.random.default_rng(1), 4000, 3)
    assert w.shape == b.shape == (4000,)
    assert np.std(w) > np.std(b)
    assert abs(np.mean(b) - a.mean()) < 0.05


@built
def test_manager_ranges_too_few_and_counts():
    M = json.loads(V41.read_text(encoding="utf-8"))["managers"]
    for c in M["changes"]:
        enough = c["n_before"] >= 8 and c["n_after"] >= 8
        assert c["enough"] == enough
        has_range = any(k.endswith("_lo90") for v in c["style"].values() for k in v)
        assert has_range == enough, (c["team"], c["season"])
        if not enough:
            assert c["too_few_text"] == "too few matches to judge"
        assert c["ppg_note"] == "Small samples: points per game swings a lot over a few matches."
    assert M["n_enough"] + M["n_too_few"] == len(M["changes"])
    assert M["n_clear"] <= M["n_clear_blocks_only"] <= M["n_style_ranges"]


@built
def test_v41_writes_only_new_folder():
    src = (ROOT / "src" / "game_state_v41.py").read_text(encoding="utf-8")
    assert 'OUT = ROOT / "data" / "teams_v4_1"' in src
    for bad in ("TV /", "gs.cl.OUT"):
        assert all(bad not in line or "read" in line or "exists" in line for line in src.splitlines() if "to_" in line or "write" in line)


@built
def test_app_manager_payload_has_ranges_and_blocks_only():
    sys.path.insert(0, str(ROOT / "app"))
    import v4
    for c in v4.managers()["changes"]:
        a = c["style"]["axis1"]
        if c["enough"]:
            assert {"change_lo90", "change_hi90", "change_lo90_blocks_only", "change_hi90_blocks_only"} <= set(a), c["team"]
        else:
            assert "change_lo90" not in a and c["too_few_text"] == "too few matches to judge"


def test_browser_pass_v41():
    p = ROOT / "reports" / "app_screens" / "v41" / "checks.json"
    if not p.exists():
        pytest.skip("run python app/screens_v41.py")
    c = json.loads(p.read_text(encoding="utf-8"))
    assert c["summary"]["loads_checked"] == 28 and c["summary"]["pages_with_problems"] == 0
    assert c["summary"]["console_errors"] == 0 and c["summary"]["external_requests"] == 0 and not c["external_requests"]
    assert {k.split("|")[1] for k in c["pages"]} == {"1440", "390"} and {k.split("|")[2] for k in c["pages"]} == {"scout", "analyst"}
