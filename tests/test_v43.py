"""v4.3: OVR v2 amendment 1 (post-hoc; config committed alone before results; one context-free rule for defending, aerial, claiming and
pressing areas; weights unchanged; adopted per group by the acceptance rule), goalkeeper and striker labels.
The browser part is read from reports/app_screens/v4_3/checks.json when present."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "app"
sys.path.insert(0, str(APP))
sys.path.insert(0, str(ROOT / "src"))
V2 = json.loads((ROOT / "config" / "ovr_v2.json").read_text(encoding="utf-8"))
A1 = json.loads((ROOT / "config" / "ovr_v2_amendment_1.json").read_text(encoding="utf-8"))
R1 = A1["rules"]
CK = json.loads((ROOT / "data" / "ovr_v2_amend1" / "checks.json").read_text(encoding="utf-8"))
DEC = {d["group"]: d for d in CK["decision"]}
O = pd.read_parquet(ROOT / "data" / "ovr_v2_amend1" / "ovr_amend1.parquet")
O3 = pd.read_parquet(APP / "data" / "ovr_v3" / "ovr_v3.parquet")
GROUPS = ["GK", "CB", "FB", "DM/CM", "AM", "W", "ST"]
GK_NOTE = ("Shot-stopping isn't included: over one season, differences between keepers are smaller than the noise. "
           "This rating covers distribution, claiming and errors.")
ST_NOTE = "The striker rating tracks overall value only loosely; use it alongside npxG and points above replacement."
SALIBA, RAYA, HAALAND = 361822, 276366, 315227


def canon(o) -> bytes:
    return json.dumps(o, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient
    import server
    return TestClient(server.app)


# ------------------------------------------------------------------------------------------------ Part 1: config
def test_amendment_config_hash_post_hoc_and_amends_v2():
    assert hashlib.sha256(canon(R1)).hexdigest() == A1["settings_sha256"] == CK["settings_sha256"]
    assert R1["post_hoc"] is True and "post-hoc" in R1["label"]
    assert R1["amends"]["settings_sha256"] == V2["settings_sha256"] == CK["amends_settings_sha256"]
    assert "teams spend more time defending" in R1["reason"]


def test_one_rule_weights_unchanged_no_measure_added():
    cf = set(R1["context_free_measures"])
    covered = R1["scope"]["areas_covered"]
    for g in GROUPS:
        a2 = {a["key"]: a for a in V2["rules"]["groups"][g]["areas"]}
        for a in R1["groups"][g]["areas"]:
            assert a["weight"] == a2[a["key"]]["weight"], (g, a["key"])
            m1, m2 = [m["metric"] for m in a["measures"]], [m["metric"] for m in a2[a["key"]]["measures"]]
            assert set(m1) <= set(m2), (g, a["key"])                                  # nothing added
            if a["key"] in covered.get(g, []):
                assert m1 and set(m1) <= cf, (g, a["key"])                            # only context-free measures
                removed = [r["metric"] for r in R1["changes"][g][a["key"]]["removed"]]
                assert sorted(removed + m1) == sorted(m2) and all(r.endswith("_p90") for r in removed)
                assert R1["changes"][g][a["key"]]["added"] == []
            else:
                assert m1 == m2, (g, a["key"])                                        # other areas unchanged
    assert R1["uncertainty"] == V2["rules"]["uncertainty"]


def test_outputs_manifest_and_app_copies():
    man = json.loads((ROOT / "data" / "ovr_v2_amend1" / "output_hashes.json").read_text(encoding="utf-8"))
    for rel, h in man["files"].items():
        assert hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() == h, rel
    meta = json.loads((APP / "data" / "ovr_v43" / "meta.json").read_text(encoding="utf-8"))
    for n, h in meta["files"].items():
        assert hashlib.sha256((APP / "data" / "ovr_v43" / n).read_bytes()).hexdigest() == h, n
    assert meta["files"]["ovr_v2_amendment_1_config.json"] == hashlib.sha256((ROOT / "config" / "ovr_v2_amendment_1.json").read_bytes()).hexdigest()


def test_v2_values_unchanged_in_amendment_file():
    V = pd.read_parquet(ROOT / "data" / "ovr_v2" / "ovr_v2.parquet")
    for c in ("ovr_v2", "ovr_v2_lo90", "ovr_v2_hi90", "ovr_v2_pct", "onball_ovr"):
        assert np.allclose(V[c].to_numpy(float), O[c].to_numpy(float), equal_nan=True), c


# ------------------------------------------------------------------------------------------------ Part 1.2: acceptance, mechanical
def test_acceptance_rule_applied_per_group():
    A = R1["acceptance"]
    assert A["min_reliability"] == 0.60 and A["max_drop_vs_v2"] == 0.05
    for g in GROUPS:
        d = DEC[g]
        a = d["reliability_a1"] if d["reliability_a1"] is not None else float("nan")
        ok = bool(np.isfinite(a) and a >= 0.60 and a >= d["reliability_v2"] - 0.05)
        assert d["adopt"] == ok, g
        v = O[O.group == g]
        col = "ovr_a1" if ok else "ovr_v2"
        assert np.allclose(v.ovr_final.to_numpy(float), v[col].to_numpy(float), equal_nan=True), g
        assert (v.version == ("amendment 1" if ok else "OVR v2")).all()
    assert set(CK["top10_adopted"]) == {g for g in GROUPS if DEC[g]["adopt"]}
    assert {r["label"] for r in CK["named"]} == {"Saliba", "Gabriel", "van Dijk", "Senesi", "Humphreys", "Guéhi", "Fofana", "Rice", "Wharton",
                                                  "Haaland", "R. Jiménez", "Igor Jesus", "Raya"}


# ------------------------------------------------------------------------------------------------ Part 1.4 / 2: app
def test_app_uses_adopted_version_and_explains_it(client):
    pids = {"GK": RAYA, "CB": SALIBA, "ST": HAALAND, "DM/CM": 430774, "W": 367185, "AM": 123761}
    for g, pid in pids.items():
        p = client.get(f"/api/v33/profile/{pid}?season=2025-26").json()["ovr"]
        r = O3[(O3.player_id == pid) & (O3.season == "2025-26")].sort_values("minutes").iloc[-1]   # v5: the app uses OVR v3
        assert p["ovr"] == round(r.ovr_v3), g
        assert p["version"] == "v3" and p["version_line"] is None and p["areas"] == [], g
        assert [k["key"] for k in p["keys"]] == [m["metric"] for m in json.loads((ROOT / "config" / "key_measures_v1.json").read_text(encoding="utf-8"))["rules"]["groups"][g]], g


def test_goalkeeper_label(client):
    import card_data
    import ovr_v2_read
    assert ovr_v2_read.GK_NOTE == card_data.GK_NOTE == GK_NOTE
    p = client.get(f"/api/v33/profile/{RAYA}?season=2025-26").json()
    assert p["ovr"]["gk_note"] == GK_NOTE
    assert any(k["key"] == "gk_goals_prevented_p90" and k["noisy"] and k["noisy_text"] for k in p["ovr"]["keys"])   # v5: key-measure row
    assert "noisy over one season" in json.dumps(p["gk_goals_prevented"]) and "90%" in json.dumps(p["gk_goals_prevented"])
    assert client.get(f"/api/v3/card/{RAYA}").json()["gk_note"] == GK_NOTE
    assert client.get(f"/api/v33/profile/{SALIBA}?season=2025-26").json()["ovr"]["gk_note"] is None
    js = (APP / "web" / "js" / "pages" / "profile.js").read_text(encoding="utf-8")
    assert "O.gk_note" in js and "O.st_note" in js and "O.version_line" in js


def test_striker_label_if_weak(client):
    weak = DEC["ST"]["par_corr_final"] < 0.5
    p = client.get(f"/api/v33/profile/{HAALAND}?season=2025-26").json()["ovr"]
    assert (p["st_note"] == ST_NOTE) if weak else p["st_note"] is None
    lim = (ROOT / "reports" / "final_audit.md").read_text(encoding="utf-8").split("## Known limitations", 1)[1]
    assert (ST_NOTE.split(";")[0] in lim) == weak


def test_models_card_and_report():
    c = [x for x in json.loads((APP / "content" / "model_results_v32.json").read_text(encoding="utf-8"))["cards"] if x["id"] == "positions"][0]
    txt = json.dumps(c, ensure_ascii=False)
    assert "post-hoc" in txt and "amendment 1" in txt and "shot-stopping isn't included" in txt and "tracks overall value only loosely" in txt
    html = ROOT / "reports" / "technical_report" / "technical_report.html"
    if html.exists():
        s = html.read_text(encoding="utf-8")
        assert 'id="ovr-a1"' in s and "post-hoc" in s and "tracks overall value only loosely" in s and "isn&#x27;t included" in s or "isn't included" in s


def test_summaries_v43():
    s = pd.read_parquet(APP / "data" / "ovr_v43" / "scout_summaries_v43.parquet")
    assert len(s) == 764 and "changed" in s.columns


# ------------------------------------------------------------------------------------------------ Part 3: browser pass
def test_browser_pass():
    p = ROOT / "reports" / "app_screens" / "v4_3" / "checks.json"
    if not p.exists():
        pytest.skip("browser pass not run")
    s = json.loads(p.read_text(encoding="utf-8"))["summary"]
    assert s["pages_with_problems"] == 0 and s["console_errors"] == 0 and s["external_requests"] == 0 and s["loads_checked"] >= 60
