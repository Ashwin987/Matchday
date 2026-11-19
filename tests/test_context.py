"""Team context layer v1: descriptor definitions on a hand-made match, game-state splits, phase rules,
the possession adjustment (development seasons only), the manager loader, xG / xPass files unchanged,
and the built outputs (verification, versions, visuals)."""
import csv
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import context_layer as cl  # noqa: E402
import context_managers as cm  # noqa: E402

OUT = ROOT / "data" / "context"
VIS = ROOT / "reports" / "visuals"
built = pytest.mark.skipif(not (OUT / "team_match_style.parquet").exists(), reason="context layer not built")
URL = re.compile(r"(https?:)?//[a-z0-9.-]+\.[a-z]{2,}", re.I)
H, A = 1, 2


def q(*names):
    return json.dumps([{"type": n} for n in names])


def E(minute, second, team, typ, x, y=34.0, ex=None, ey=None, outcome="Successful", quals=(), period="FirstHalf",
      touch=True, own=False, player=10):
    return {"period": period, "minute": minute, "second": second, "team_id": team, "type": typ, "outcome": outcome,
            "x_m": float(x), "y_m": float(y), "end_x_m": None if ex is None else float(ex),
            "end_y_m": None if ey is None else float(ey), "qualifiers": q(*quals), "is_touch": touch, "is_own_goal": own,
            "player_id": None if player is None else player + (0 if team == H else 100)}


def handmade():
    """Home (1) v away (2). Home scores at 0:16 and leads for the rest of the match (90 minutes)."""
    rows = [
        E(0, 0, H, "Pass", 52, 34, 60, 34),                                   # kick-off
        E(0, 5, H, "Pass", 60, 34, 75, 60),                                   # final-third entry, left lane
        E(0, 8, H, "Pass", 75, 34, 90, 34, outcome="Unsuccessful"),
        E(0, 9, A, "Interception", 20, 34),                                    # away regain
        E(0, 11, A, "Pass", 22, 34, 40, 34),                                   # away pass in its own 60%
        E(0, 12, H, "Tackle", 65, 34),                                         # home pressing action (x >= 42)
        E(0, 13, A, "Pass", 40, 34, 55, 34, outcome="Unsuccessful"),           # away pass in its own 60%
        E(0, 14, H, "BallRecovery", 70, 34),                                   # home regain 5 s after losing it
        E(0, 16, H, "Goal", 95, 34, quals=("RightFoot",)),
        E(0, 30, A, "Pass", 52, 34, 45, 34),                                   # kick-off after the goal
        E(0, 35, A, "Foul", 50, 34, outcome="Unsuccessful"),                   # away pressing action
        E(45, 0, H, "End", 0, touch=False, player=None) | {"x_m": None, "y_m": None, "player_id": None},
        E(45, 0, H, "Pass", 30, 34, 50, 34, period="SecondHalf"),              # second-half kick-off
        E(46, 0, H, "Pass", 50, 34, 45, 34, period="SecondHalf"),              # a backward pass, 60 s later
        E(60, 0, A, "Pass", 105, 0, 100, 34, outcome="Unsuccessful", quals=("CornerTaken", "Cross"),
          period="SecondHalf"),                                                # away corner
        E(60, 2, H, "Clearance", 10, 34, period="SecondHalf"),                 # home defensive action, own third
        E(90, 0, H, "End", 0, period="SecondHalf", touch=False, player=None) | {"x_m": None, "y_m": None, "player_id": None},
    ]
    ev = pd.DataFrame(rows)
    ev["match_id"] = 1
    ev["event_uid"] = [f"1_{i}" for i in range(len(ev))]
    ev["player_id"] = ev.player_id.astype("Int64")
    mt = pd.DataFrame({"match_id": [1], "season": ["2024-25"], "start_date": ["2024-08-17"], "home_team_id": [H],
                       "home_team": ["Home"], "away_team_id": [A], "away_team": ["Away"], "home_score": [1], "away_score": [0]})
    fm = pd.DataFrame({"match_id": [1, 1, 1], "team_id": [H, H, A], "seq": [0, 1, 0], "formation": ["4231", "3421", "442"],
                       "start_minute": [0, 60, 0], "end_minute": [60, 90, 90]})
    return ev, mt, fm


@pytest.fixture(scope="module")
def small():
    ev, mt, fm = handmade()
    p = cl.prepare(ev, mt, {"2024-25": set()})
    poss = cl.match_possessions(p, {"1_8": 0.4})
    tm = cl.team_match_style(p, poss, mt, fm, "test").set_index("team_id")
    return p, poss, tm


# --------------------------------------------------------------------------------------- descriptors
def test_pressing_descriptors_on_a_handmade_match(small):
    _, _, tm = small
    h = tm.loc[H]
    assert h.ppda == 3.0                     # away passes in their own 60% (x < 63): 3; home pressing actions there: 1
    assert h.ppda_level == 2.0 and np.isnan(h.ppda_leading)
    assert h.press_height_m == 65.0 and h.press_share_att_third == 0.0
    assert h.high_turnovers == 1             # the recovery at (70, 34) is 35 m from goal
    assert h.counterpress_regains == 1 and h.counterpress_rate == 1.0
    # away: home passes at x < 63 in home's frame (52, 60, 30, 50) = 4; away pressing actions at x >= 42: the foul
    assert tm.loc[A].opp_passes_opp60 == 4 and tm.loc[A].press_actions_ppda_zone == 1 and tm.loc[A].ppda == 4.0


def test_block_possession_territory_and_shape_descriptors(small):
    _, _, tm = small
    h, a = tm.loc[H], tm.loc[A]
    assert h.block_height_m == 37.5 and h.block_share_own_third == 0.5        # tackle at 65, clearance at 10
    assert h.possession_share == 5 / 8 and a.possession_share == 3 / 8          # passes 5 v 3 (the corner is a cross)
    fwd = 8 + 15 + 20 - 5
    length = 8 + np.hypot(15, 26) + 20 + 5
    assert h.directness == pytest.approx(fwd / length)
    assert h.long_ball_share == 0 and h.field_tilt == 0.75                      # touches at x >= 70: home 3, away 1
    assert h.entries == 1 and h.attacks_left_share == 1.0 and h.attacks_right_share == 0.0
    assert a.crosses == 1 and a.open_play_crosses == 0 and np.isnan(a.crosses_per_entry)
    assert h.formations == "4231 > 3421" and h.n_formation_changes == 1 and h.back_line_main == "back four"
    assert h.min_back_three == pytest.approx(30.0) and h.back_three_share == pytest.approx(30 / 90)
    assert a.formation_main == "442" and a.back_three_share == 0


def test_game_state_minutes_and_split_sums(small):
    _, _, tm = small
    h, a = tm.loc[H], tm.loc[A]
    assert h.minutes == pytest.approx(90.0)
    assert h.minutes_level == pytest.approx(16 / 60) and h.minutes_leading == pytest.approx(90 - 16 / 60)
    assert a.minutes_trailing == pytest.approx(h.minutes_leading) and a.minutes_leading == 0
    assert cl.check_state_sums(tm.reset_index()) == 0.0
    assert h.min_back_three_leading == pytest.approx(30.0)


def test_possessions_and_scores_on_the_handmade_match(small):
    _, poss, _ = small
    assert list(poss.team_id) == [H, A, H, A, H, A]
    assert list(poss.start_type) == ["kick-off", "regain", "regain", "kick-off", "kick-off", "corner"]
    assert list(poss.phase) == ["transition other", "transition other", "high regain", "transition other",
                                "settled attack", "set piece"]
    assert poss.goals.tolist() == [0, 0, 1, 0, 0, 0] and poss.xg.tolist()[2] == 0.4
    assert list(poss.game_state) == ["level", "level", "level", "trailing", "leading", "trailing"]


# ------------------------------------------------------------------------------------------- phases
def test_phase_rules_on_handmade_possessions():
    p = pd.DataFrame([
        # start_type, won_by, advance_10s_m, start_x, duration_s, n_passes -> expected
        ("throw-in", "throw-in", 40, 20, 30, 12, "set piece"),          # set piece wins over everything
        ("corner", "set piece", np.nan, 105, 3, 1, "set piece"),
        ("regain", "other regain", 35, 30, 8, 3, "counter"),
        ("regain", "high regain", 30, 72, 5, 2, "counter"),             # counter wins over high regain
        ("regain", "high regain", 10, 72, 25, 9, "high regain"),        # high regain wins over settled
        ("regain", "other regain", 29.9, 40, 21, 3, "settled attack"),
        ("regain", "other regain", 5, 40, 10, 8, "settled attack"),
        ("kick-off", "set piece", 0, 52, 19, 7, "transition other"),
        ("regain", "other regain", 5, 69.9, 4, 1, "transition other"),
    ], columns=["start_type", "won_by", "advance_10s_m", "start_x", "duration_s", "n_passes", "expected"])
    assert list(cl.phase_label(p)) == list(p.expected)


# ------------------------------------------------------------------------------- possession adjustment
def _fake_def():
    rng = np.random.default_rng(0)
    n = 4000
    pm = pd.DataFrame({"season": rng.choice(["2024-25", "2025-26", "2026-27"], n), "minutes": 90.0,
                       "position_group": rng.choice(["centre-back", "winger"], n), "opp_possession_share": rng.uniform(0.3, 0.7, n)})
    for c in cl.DEF_STATS:
        pm[c] = rng.poisson(np.exp(0.5 + 1.5 * pm.opp_possession_share))
    return pm


def test_adjustment_is_fitted_on_development_seasons_only():
    pm = _fake_def()
    f1 = cl.fit_adjustment(pm)
    pm2 = pm.copy()
    test = pm2.season == "2026-27"
    for c in cl.DEF_STATS:
        pm2.loc[test, c] = pm2.loc[test, c] * 50 + 7                 # wreck 2026-27: the fit must not move
    f2 = cl.fit_adjustment(pm2)
    assert np.allclose(f1.b, f2.b) and np.allclose(f1.a, f2.a)
    assert set(f1.fit_seasons) == {"2024-25+2025-26"}
    assert f1.b.between(1.0, 2.0).all()                               # recovers the simulated slope (1.5)
    adj = cl.apply_adjustment(pm, f1)
    for c in cl.DEF_STATS:                                            # raw kept, adjusted added; equal at 50%
        assert (adj[c] == pm[c]).all() and f"{c}_adj" in adj
        assert np.allclose(adj.loc[adj.opp_possession_share == 0.5, c], adj.loc[adj.opp_possession_share == 0.5, f"{c}_adj"])


@built
def test_saved_adjustment_used_development_seasons_only_and_keeps_raw():
    f = pd.read_csv(OUT / "def_adjustment_factors.csv")
    assert set(f.fit_seasons) == {"2024-25+2025-26"}
    a = pd.read_parquet(OUT / "player_match_def_adjusted.parquet")
    pm = pd.read_parquet(ROOT / "data" / "clean" / "player_tables" / "player_match.parquet",
                         columns=["match_id", "player_id"] + cl.DEF_STATS)
    j = a.merge(pm, on=["match_id", "player_id"], suffixes=("", "_pt"))
    assert len(j) == len(a)
    for c in cl.DEF_STATS:
        assert (j[c] == j[f"{c}_pt"]).all() and f"{c}_adj" in a
    refit = cl.fit_adjustment(a)
    assert np.allclose(refit.sort_values(["position_group", "stat"]).b.values,
                       f.sort_values(["position_group", "stat"]).b.values, atol=1e-8)


# ------------------------------------------------------------------------------------------- managers
def _matches():
    d = pd.to_datetime(["2024-08-17", "2024-12-01", "2025-05-25", "2024-08-18", "2025-05-25"])
    return pd.DataFrame({"team": ["A", "A", "A", "B", "B"], "season": ["2024-25"] * 5, "date": d})


def _write(tmp_path, rows):
    p = tmp_path / "m.csv"
    pd.DataFrame(rows, columns=["team", "season", "manager", "start_date", "end_date", "notes"]).to_csv(p, index=False)
    return p


def test_manager_loader_accepts_a_valid_table(tmp_path):
    p = _write(tmp_path, [("A", "2024-25", "M1", "2024-07-01", "2024-11-30", ""),
                          ("A", "2024-25", "M2", "2024-12-01", "2025-06-30", "interim"),
                          ("B", "2024-25", "M3", "2024-07-01", "2025-06-30", "")])
    assert len(cm.load_managers(p, _matches())) == 3


@pytest.mark.parametrize("rows, message", [
    ([("A", "2024-25", "", "", "", ""), ("B", "2024-25", "M3", "2024-07-01", "2025-06-30", "")], "manager is empty"),
    ([("A", "2024-25", "M1", "2024-07-01", "2025-06-30", "")], "B 2024-25: no row"),
    ([("A", "2024-25", "M1", "2024-07-01", "2024-12-01", ""), ("A", "2024-25", "M2", "2024-12-01", "2025-06-30", ""),
      ("B", "2024-25", "M3", "2024-07-01", "2025-06-30", "")], "overlap"),
    ([("A", "2024-25", "M1", "2024-07-01", "2024-11-01", ""), ("A", "2024-25", "M2", "2024-12-02", "2025-06-30", ""),
      ("B", "2024-25", "M3", "2024-07-01", "2025-06-30", "")], "covered by 0 spells"),
    ([("A", "2024-25", "M1", "2024-06-01", "2025-06-30", ""), ("B", "2024-25", "M3", "2024-07-01", "2025-06-30", "")],
     "inside the season"),
    ([("A", "2024-25", "M1", "01/07/2024", "2025-06-30", ""), ("B", "2024-25", "M3", "2024-07-01", "2025-06-30", "")],
     "not a YYYY-MM-DD date"),
])
def test_manager_loader_fails_clearly(tmp_path, rows, message):
    with pytest.raises(cm.ManagerTableError, match=message):
        cm.load_managers(_write(tmp_path, rows), _matches())


@built
def test_manager_template_is_unfilled_and_its_empty_copy_is_rejected():
    t = pd.read_csv(cm.TEMPLATE, dtype=str, keep_default_na=False)
    assert len(t) == 60 and not t.manager.str.strip().any() and not t.start_date.str.strip().any()
    assert set(t.context_version) == {cl.CONTEXT_VERSION} and t.data_version.nunique() == 1
    with pytest.raises(cm.ManagerTableError, match="manager is empty"):
        cm.load_managers(cm.TEMPLATE)


# ------------------------------------------------------------------------------------------ built output
@built
def test_rebuilt_counts_match_the_verified_player_tables():
    v = pd.read_csv(OUT / "verification.csv")
    assert len(v) == len(cl.VERIFY) and (v.mismatches == 0).all() and (v.team_matches == 1720).all()
    assert (v.total_events == v.total_player_tables).all()
    s = json.loads((OUT / "build_summary.json").read_text())
    assert s["scores"]["score_mismatches"] == 0 and s["state_split_max_abs_diff"] == 0


@built
def test_built_state_splits_sum_to_totals_and_versions_recorded():
    tm = pd.read_parquet(OUT / "team_match_style.parquet")
    assert len(tm) == 1720 and cl.check_state_sums(tm) < 1e-9
    assert (tm.minutes - tm.minutes_leading - tm.minutes_level - tm.minutes_trailing).abs().max() < 1e-9
    for f in ("team_match_style.parquet", "possession_phases.parquet", "player_match_def_adjusted.parquet",
              "player_season_def_adjusted.parquet"):
        d = pd.read_parquet(OUT / f, columns=["context_version", "data_version"])
        assert set(d.context_version) == {"context-v1"} and set(d.data_version) == {cl.data_version()}, f
    p = pd.read_parquet(OUT / "possession_phases.parquet", columns=["season", "xg", "phase"])
    assert p[p.season == "2026-27"].xg.isna().all()                    # xG: development seasons only
    assert set(p.phase) == {"counter", "high regain", "settled attack", "set piece", "transition other"}


# ------------------------------------------------------------------------------------ models untouched
def test_xg_and_xpass_files_and_configs_unchanged():
    rec = json.loads((OUT / "prior_model_file_hashes.json").read_text())
    assert len(rec) >= 60 and "config/xg_model.json" in rec and "data/model/xpass_v1/test_scored.json" in rec
    for path, h in rec.items():
        assert hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == h, path


# --------------------------------------------------------------------------------------------- visuals
@built
def test_context_visuals_are_in_the_manifest_with_footers_and_no_urls():
    from PIL import Image
    with (VIS / "manifest.csv").open(encoding="utf-8") as fh:
        rows = [r for r in csv.DictReader(fh) if r["section"] == "context"]
    files = {Path(r["file"]).name for r in rows}
    assert {"style_map.png", "team_style_small_multiples.png", "game_state_possession_extremes.png",
            "team_style_explorer.html", "pressing_through_season.gif"} <= files
    for r in rows:
        p = VIS / r["file"]
        assert p.exists() and p.stat().st_size > 0 and r["model_version"] in ("context-v1", "context-v1.1", "context-v1.2")
        if p.suffix == ".png":
            foot = Image.open(p).info.get("Description", "")
        elif p.suffix == ".gif":
            foot = Image.open(p).info.get("comment", b"").decode()
        elif p.suffix == ".html":
            t = p.read_text(encoding="utf-8")
            assert not URL.search(t) and "<script src" not in t and "<link " not in t
            foot = re.search(r"<footer>(.*?)</footer>", t).group(1)
        else:
            foot = p.read_bytes().decode("latin-1")
        assert r["data_version"] in foot and r["model_version"] in foot, r["file"]
    assert "context" in (VIS / "index.html").read_text(encoding="utf-8")
