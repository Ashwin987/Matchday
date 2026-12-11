"""App v2: replays follow context-layer possessions and never cross a stoppage; highlight clips belong to the player; panels
match the v2.1 templates; v2.1 changes only as specified; PCOE 2026-27 from stored predictions; the 403 page archived; local
only, no external requests; frozen files unchanged."""
import json
import re
import shutil
import socket
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "app"
sys.path.insert(0, str(APP))
sys.path.insert(0, str(ROOT / "src"))
built = pytest.mark.skipif(not (APP / "data" / "v2" / "meta.json").exists(), reason="app v2 data not exported")


@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient
    import server
    return TestClient(server.app)


@pytest.fixture(autouse=True)
def no_external_network(monkeypatch):
    real = socket.socket.connect

    def guard(self, addr):
        host = addr[0] if isinstance(addr, tuple) else addr
        if host not in ("127.0.0.1", "localhost", "::1", "testserver"):
            raise AssertionError(f"external connection attempted: {addr}")
        return real(self, addr)
    monkeypatch.setattr(socket.socket, "connect", guard)


@built
def test_possessions_never_cross_a_stoppage():
    a = pd.read_parquet(APP / "data" / "v2" / "actions_v2.parquet", columns=["match_id", "action_seq", "possession_id", "restart", "period", "phase_v1_5"])
    a = a.sort_values(["match_id", "action_seq"])
    first = a.groupby("possession_id").cumcount() == 0
    assert not (a.restart & ~first).any()                                  # a restart only ever opens a possession
    assert (a.groupby("possession_id").period.nunique() == 1).all()
    assert a.phase_v1_5.notna().all()
    stored = pd.read_parquet(ROOT / "data" / "context" / "possession_phases_v1_5.parquet", columns=["possession_id", "phase_v1_5"])
    got = a.drop_duplicates("possession_id").merge(stored, on="possession_id", suffixes=("", "_stored"))
    assert len(got) == a.possession_id.nunique() and (got.phase_v1_5 == got.phase_v1_5_stored).all()


@built
def test_replay_labels(client):
    D = client.get("/api/matches/1983850").json()
    A = D["actions"]
    seq = np.array(A["seq"])
    for q in D["sequences"][:200]:
        idx = np.where(seq == q["seq"])[0]
        assert A["minute"][idx[0]] == q["minute"] and q["label"].startswith(f"{q['minute']}'")
        assert len(idx) == q["n"] and q["phase"] in q["label"]
        assert not any(A["restart"][i] for i in idx[1:])


@built
def test_highlight_clips_belong_to_the_player(client):
    for pid, opt in ((123761, "value"), (367185, "shots"), (319785, "ball_wins"), (276366, "saves")):
        H = client.get(f"/api/highlights/{pid}", params={"season": "2025-26", "option": opt}).json()
        assert H["option"] == opt and 0 < len(H["clips"]) <= 10
        for c in H["clips"]:
            tgt = [a for a in c["actions"] if a["is_target"]]
            assert len(tgt) == 1 and tgt[0]["player_id"] == pid
            assert len({a["seq"] for a in c["actions"]}) == len(c["actions"])
            # all actions in the player's team frame: the target action keeps its stored coordinates
            a = pd.read_parquet(APP / "data" / "v2" / "actions_v2.parquet", columns=["match_id", "action_seq", "x", "y"],
                                filters=[("match_id", "==", c["match_id"])])
            st = a[a.action_seq == c["target_seq"]].iloc[0]
            assert abs(tgt[0]["x"] - st.x) < 1e-4 and abs(tgt[0]["y"] - st.y) < 1e-4
        sc = [c["score"] for c in H["clips"]]
        assert sc == sorted(sc, reverse=True)
    assert client.get("/api/highlights/319785").json()["option"] == "ball_wins"
    assert client.get("/api/highlights/276366").json()["option"] == "saves"
    assert client.get("/api/highlights/123761").json()["option"] == "value"


@built
def test_panels_match_v21_templates(client):
    T = json.loads((ROOT / "config" / "position_templates_v2_1.json").read_text(encoding="utf-8"))
    for pid in (319785, 276366, 367185, 123761, 332325):
        P = client.get(f"/api/players/{pid}/position").json()
        tg = T["groups"][P["compared_with"]]
        assert [b["block"] for b in P["blocks"]] == [b["block"] for b in tg["blocks"]]
        for b, tb in zip(P["blocks"], tg["blocks"]):
            assert [i["metric"] for i in b["items"]] == [m["metric"] for m in tb["chosen"]]
        assert all(m.get("flag") in (None, "LOW RELIABILITY", "CV-validated, test pending") for m in P["more"])
        assert not any(m["metric"].endswith("v2model_p90") for b in P["blocks"] for m in b["items"])
    gk = client.get("/api/players/276366/position").json()
    gp = [i for b in gk["blocks"] for i in b["items"] if i["metric"] == "gk_goals_prevented_p90"][0]
    assert gp["interval90"][0] < gp["value"] < gp["interval90"][1] and gp["note"] == "noisy over one season"


def test_v21_changes_only_as_specified():
    t2 = json.loads((ROOT / "config" / "position_templates_v2.json").read_text(encoding="utf-8"))
    t21 = json.loads((ROOT / "config" / "position_templates_v2_1.json").read_text(encoding="utf-8"))
    swap = {"fouls_p90": {"interceptions_p90", "ball_winning_value_p90"}, "key_passes_p90": {"key_passes_open_p90"}}
    for g, v in t2["groups"].items():
        for b2, b21 in zip(v["blocks"], t21["groups"][g]["blocks"]):
            m2, m21 = [m["metric"] for m in b2["chosen"]], [m["metric"] for m in b21["chosen"]]
            for x, y in zip(m2, m21):
                assert x == y or (x in swap and y in swap[x] and (x != "fouls_p90" or g == "DM/CM")), (g, x, y)
    assert "fouls_p90" not in [m["metric"] for b in t21["groups"]["DM/CM"]["blocks"] for m in b["chosen"]]
    assert "unreliable from event data" in t21["groups"]["CB"]["note"]
    assert all(t21["groups"][g]["shown_separately"][0]["metric"] == "key_passes_setpiece_p90" for g in t21["groups"] if g != "GK")


@built
def test_pcoe_2026_27_from_stored_predictions(client):
    xp = pd.read_parquet(ROOT / "data" / "model" / "xpass_v1" / "xpass_predictions.parquet", columns=["event_uid", "season", "xpass", "eval_status"])
    xp = xp[xp.season == "2026-27"]
    ev = pd.read_parquet(ROOT / "data" / "clean" / "events_all.parquet", columns=["event_uid", "player_id", "outcome"])
    P = xp.merge(ev, on="event_uid")
    me = P[P.player_id == 394786]                                               # Florian Wirtz
    want = ((me.outcome == "Successful").sum() - me.xpass.sum()) / len(me) * 100
    s = [x for x in client.get("/api/players/394786").json()["seasons"] if x["season"] == "2026-27"][0]
    assert abs(s["pcoe"]["pcoe_per100"] - want) < 1e-9 and "test season" in s["pcoe"]["label"]


@built
def test_compare_modes(client):
    same = client.get("/api/compare", params={"a": 123761, "b": 394786}).json()["position_compare"]
    cross = client.get("/api/compare", params={"a": 319785, "b": 367185}).json()["position_compare"]
    assert cross["mode"] == "cross group" and set(cross["shared"]) <= {"tackles_won_p90", "prog_passes_p90", "prog_carries_p90", "interceptions_p90"}
    assert same["mode"] in ("same group", "cross group")


@built
def test_findings_shrinkage_card(client):
    c = [c for c in client.get("/api/findings").json()["cards"] if c["id"] == "shrinkage"][0]
    assert c["title"] == "Shrinkage had the lowest forecast error, but not significantly" and c["verdict"] == "FAILURE"
    assert "Why FAILURE" in c["text"]


def test_403_page_archived():
    raw = ROOT / "data" / "raw"
    assert not list(raw.glob("www.whoscored.com_matches_1983850_*"))
    arch = list((raw / "archive").glob("www.whoscored.com_matches_1983850_*"))
    assert len(arch) == 2
    log = (raw / "archive" / "_archive_log.csv").read_text(encoding="utf-8")
    assert "403" in log and "1983850" in log


def test_local_only_no_external_assets():
    import server
    assert server.HOST == "127.0.0.1"
    url = re.compile(r"https?://(?!www\.w3\.org/2000/svg|www\.linkedin\.com/in/ashwin-ramaseshan-a63188201/|sports-analytics-site-wine\.vercel\.app/|matchday-two-inky\.vercel\.app/)", re.I)
    for p in (APP / "web").rglob("*"):
        if p.is_file():
            assert not url.search(p.read_text(encoding="utf-8")), p


def test_highlight_reels():
    vids = sorted((ROOT / "reports" / "highlights").glob("highlights_*.mp4"))
    if not vids:
        pytest.skip("reels not rendered")
    probe = shutil.which("ffprobe")
    for v in vids:
        assert v.stat().st_size > 100_000
        if probe:
            out = subprocess.run([probe, "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height", "-of", "csv=p=0", str(v)],
                                 capture_output=True, text=True).stdout.strip()
            assert out == "1920,1080", (v, out)


def test_frozen_unchanged():
    import pv_v11 as pv
    prior = json.loads((ROOT / "data" / "app_v2" / "prior_file_hashes.json").read_text())
    assert [k for k, h in prior.items() if pv.sha_file(ROOT / k) != h and not _archived_ok(k, h, pv)] == []


def _archived_ok(k, h, pv) -> bool:
    """app/data/ was re-exported on instruction for pv-v1.2 (2026-12-01); the previous bytes must survive unchanged in
    app/data_archive/pre_pv_v1_2/. Every other frozen file must be unchanged."""
    a = ROOT / "app" / "data_archive" / "pre_pv_v1_2" / k[len("app/data/"):]
    return k.startswith("app/data/") and a.exists() and pv.sha_file(a) == h


def test_front_end_javascript_parses():
    """Every front-end module must parse (node --check); a syntax error breaks a whole page."""
    node = shutil.which("node")
    if not node:
        pytest.skip("node not installed")
    for p in sorted((APP / "web" / "js").rglob("*.js")):
        r = subprocess.run([node, "--input-type=module", "--check"], input=p.read_text(encoding="utf-8"), capture_output=True, text=True, encoding="utf-8")
        assert r.returncode == 0, f"{p}: {r.stderr[:300]}"
