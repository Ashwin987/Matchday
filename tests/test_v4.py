"""v4: game state, team behaviour by state, Teams & styles, score-adjusted ratings (registered CV), player game-state view.
Reads the built outputs in data/game_state/ and data/teams_v4/ (python src/game_state.py build; ... cells; game_state_teams.py; score_adjust.py;
game_state_players.py; teams_v4.py) and, for the browser part, reports/app_screens/v4/checks.json (python app/screens_v4.py)."""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
GS = ROOT / "data" / "game_state"
TV = ROOT / "data" / "teams_v4"
SCREENS = ROOT / "reports" / "app_screens" / "v4" / "checks.json"

pytestmark = pytest.mark.skipif(not (GS / "timeline.parquet").exists() or not (TV / "styles.json").exists(),
                                reason="v4 outputs not built")


@pytest.fixture(scope="module")
def timeline():
    return pd.read_parquet(GS / "timeline.parquet")


# --------------------------------------------------------------------------------------------- A3: five hand-checked matches
# Each entry lists the goals and counted dismissals as read by hand from the match events (period, clock minute, clock second,
# side credited). Own goals are credited to the other side. The test rebuilds the state minute by minute from this list and the
# match's half-time cut, and compares it with the stored timeline at the midpoint of every elapsed minute.
HAND = {
    1821058: {"what": "own goal (Pinnock, Brentford player, credited to Crystal Palace)", "final": (2, 1),
              "goals": [("FirstHalf", 28, 33, "home"), ("SecondHalf", 56, 2, "away"), ("SecondHalf", 75, 32, "home")], "reds": []},
    1821054: {"what": "straight red card (Ashley Young, Everton, 65:46)", "final": (0, 3),
              "goals": [("FirstHalf", 25, 0, "away"), ("SecondHalf", 55, 22, "away"), ("SecondHalf", 86, 2, "away")],
              "reds": [("SecondHalf", 65, 46, "home")]},
    1821069: {"what": "second yellow (Declan Rice, Arsenal, 48:12)", "final": (1, 1),
              "goals": [("FirstHalf", 37, 59, "home"), ("SecondHalf", 57, 8, "away")], "reds": [("SecondHalf", 48, 12, "home")]},
    1821074: {"what": "two stoppage-time goals (91:14 and 95:37) turn 2-1 into 2-3", "final": (2, 3),
              "goals": [("SecondHalf", 49, 58, "home"), ("SecondHalf", 56, 8, "home"), ("SecondHalf", 86, 37, "away"),
                        ("SecondHalf", 91, 14, "away"), ("SecondHalf", 95, 37, "away")], "reds": []},
    1983549: {"what": "2026-27 (round 1-10) match, plain 2-0", "final": (2, 0),
              "goals": [("FirstHalf", 41, 51, "home"), ("SecondHalf", 52, 32, "home")], "reds": []},
}


def _elapsed(period, minute, second, h1_end):
    clock = minute * 60 + second
    return clock if period == "FirstHalf" else h1_end + clock - 45 * 60


@pytest.mark.parametrize("mid", list(HAND))
def test_hand_checked_minute_by_minute(timeline, mid):
    t = timeline[timeline.match_id == mid].sort_values("start_s")
    assert len(t) > 0
    h1_end = float(t[t.bucket <= 2].end_s.max())
    length = float(t.end_s.max())
    assert np.isclose(t.minutes.sum() * 60, length)
    assert np.allclose(t.start_s.values[1:], t.end_s.values[:-1])              # no gaps, no overlaps
    spec = HAND[mid]
    goals = [(_elapsed(p, m, s, h1_end), side) for p, m, s, side in spec["goals"]]
    reds = [(_elapsed(p, m, s, h1_end), side) for p, m, s, side in spec["reds"]]
    checked = 0
    for k in range(int(length // 60)):
        x = k * 60 + 30.0
        row = t[(t.start_s <= x) & (t.end_s > x)].iloc[0]
        hg = sum(1 for e, sd in goals if e <= x and sd == "home")
        ag = sum(1 for e, sd in goals if e <= x and sd == "away")
        hp = 11 - sum(1 for e, sd in reds if e <= x and sd == "home")
        ap = 11 - sum(1 for e, sd in reds if e <= x and sd == "away")
        assert (row.home_goals, row.away_goals, row.home_players, row.away_players) == (hg, ag, hp, ap), (mid, k)
        in_h1 = x < h1_end
        rel = x if in_h1 else x - h1_end
        exp_b = (0 if rel < 900 else 1 if rel < 1800 else 2) + (0 if in_h1 else 3)
        assert row.bucket == exp_b, (mid, k)
        checked += 1
    assert checked >= 90
    last = t.iloc[-1]
    assert (last.home_goals, last.away_goals) == spec["final"]


def test_stoppage_time_goals_land_in_last_bucket(timeline):
    t = timeline[timeline.match_id == 1821074]
    late = t[t.home_goals + t.away_goals >= 4]
    assert len(late) and (late.bucket == 5).all()


# --------------------------------------------------------------------------------------------- A: reconstruction and minutes
def test_score_reconstruction_all_860():
    c = pd.read_csv(GS / "score_check.csv")
    assert len(c) == 860 and c.match.all()
    assert c.groupby("season").size().to_dict() == {"2024-25": 380, "2025-26": 380, "2026-27": 100}


def test_no_2026_27_after_round_10():
    m = pd.read_parquet(ROOT / "data" / "clean" / "matches_all.parquet", columns=["match_id", "season"])
    later = set(m[m.season == "2026/2027"].match_id)
    c = pd.read_csv(GS / "score_check.csv")
    assert set(c[c.season == "2026-27"].match_id) <= later and (c.season == "2026-27").sum() == 100


def test_minutes_by_state_symmetric():
    s = pd.read_csv(GS / "minutes_by_state.csv")
    s = s[s.scope == "all"]
    v = dict(zip(s.state, s.share))
    assert math.isclose(v["leading_1"], v["trailing_1"], abs_tol=1e-9)
    assert math.isclose(v["leading_2plus"], v["trailing_2plus"], abs_tol=1e-9)
    assert math.isclose(sum(v.values()), 1.0, abs_tol=1e-9)


# --------------------------------------------------------------------------------------------- B2: synthetic known effect
def test_within_fit_recovers_known_effect():
    import game_state_teams as gt
    rng = np.random.default_rng(1)
    n, ng = 6000, 40
    g = rng.integers(0, ng, n)
    alpha = rng.normal(0, 2, ng)
    trailing = (rng.random(n) < 0.3 + 0.01 * g).astype(float)          # state correlated with team: pooled fit would be biased
    leading = ((1 - trailing) * (rng.random(n) < 0.4)).astype(float)
    X = np.column_stack([trailing, leading])
    y = alpha[g] + 1.5 * trailing - 0.8 * leading + rng.normal(0, 0.1, n)
    w = rng.uniform(0.5, 2, n)
    beta, a = gt.within_fit(y, X, w, g, ng)
    assert np.allclose(beta, [1.5, -0.8], atol=0.02)
    assert np.allclose(a, alpha, atol=0.05)


# --------------------------------------------------------------------------------------------- E: reweighting with a known answer
def test_reweighting_known_answer():
    import score_adjust as sa
    nC = len(sa.COMPS)
    mi, si = sa.CI["minutes"], sa.CI["np_shots"]
    # league: every cell 100 minutes, 18 shots (18 per 90) except trailing cells (index 12-17): 27 per 90
    league = np.zeros((18, nC))
    league[:, mi] = 100.0
    league[:, si] = np.where(np.arange(18) >= 12, 30.0, 20.0)
    Wc = np.full(18, 1 / 18)
    # synthetic team: spent all its time trailing, shoots exactly at its cell's rate + nothing else
    P = np.zeros((1, 18, nC))
    P[0, 12:, mi] = 90.0
    P[0, 12:, si] = 31.0                    # 31 per 90 when trailing
    raw, adj = sa.adjust(P, "shots_p90", Wc, league, {"match_len": 95.0})
    assert np.isclose(raw[0], 31.0)
    # leading/drawing cells fall back: no state minutes -> overall value + league offset (cell - overall)
    lo = 90 * league[:, si].sum() / league[:, mi].sum()                 # 21 per 90 * ... league overall
    cell = 90 * league[:, si] / league[:, mi]
    exp = (np.where(np.arange(18) >= 12, 31.0, 31.0 + cell - lo) * Wc).sum()
    assert np.isclose(adj[0], exp)
    assert adj[0] < raw[0]                                              # less trailing time -> fewer shots after adjustment


def test_reweighting_identity_when_team_matches_league_weights():
    import score_adjust as sa
    nC = len(sa.COMPS)
    mi, si = sa.CI["minutes"], sa.CI["np_shots"]
    rng = np.random.default_rng(3)
    P = np.zeros((1, 18, nC))
    P[0, :, mi] = 100.0
    P[0, :, si] = rng.uniform(10, 30, 18)
    Wc = np.full(18, 1 / 18)
    raw, adj = sa.adjust(P, "shots_p90", Wc, P[0].copy(), {"match_len": 95.0})
    assert np.isclose(raw[0], adj[0])


# --------------------------------------------------------------------------------------------- npxG per shot consistency
def test_npxg_per_shot_is_npxg_over_shots():
    t = pd.read_parquet(TV / "by_state_team_season.parquet")
    need = {"npxg_per_shot", "npxg", "np_shots"}
    if not need <= set(t.columns):
        pytest.skip("component columns not stored")
    s = t[t.np_shots > 0].sample(5, random_state=20261208)
    assert np.allclose(s.npxg_per_shot, s.npxg / s.np_shots, rtol=1e-6)


def test_npxg_per_shot_from_cells():
    c = pd.read_parquet(GS / "team_match_cells.parquet", columns=["season", "team_id", "state3", "npxg", "np_shots"])
    g = c.groupby(["season", "team_id", "state3"])[["npxg", "np_shots"]].sum()
    g = g[g.np_shots > 0].sample(5, random_state=7)
    import game_state_teams as gt
    d = pd.DataFrame({k: 0.0 for k in gt.COMP}, index=g.index)
    d["minutes"], d["npxg"], d["np_shots"] = 90.0, g.npxg, g.np_shots
    v = gt.values(d)
    assert np.allclose(v.npxg_per_shot, g.npxg / g.np_shots)


# --------------------------------------------------------------------------------------------- E2: CV design
def test_cv_was_scored_once_with_grouped_folds_and_dev_seasons_only():
    mk = json.loads((TV / "score_adjust_cv_scored.json").read_text(encoding="utf-8"))
    reg = json.loads((ROOT / "config" / "game_state_prereg_v1.json").read_text(encoding="utf-8"))
    assert mk["registration_sha256"] == reg["settings_sha256"]
    assert mk["verdict"] in ("Passed", "Failed")
    f = pd.read_csv(TV / "score_adjust_cv_folds.csv")
    prim = f[f.target == "target_npxg_share"]
    assert sorted(prim.fold) == [0, 1, 2, 3, 4]
    assert mk["folds_adjusted_better_primary"] == int(prim.adjusted_better.sum())
    assert (mk["verdict"] == "Passed") == bool(prim.adjusted_better.all())
    # every team-match of 2024-25 + 2025-26 is tested exactly once: 760 matches x 2 teams (some fall short of 5 earlier matches)
    assert prim.n_test_raw.sum() <= 1520
    with pytest.raises(SystemExit):                                     # refuses to run twice
        import score_adjust as sa
        sa.stage_cv()


def test_cv_folds_group_by_match():
    import score_adjust as sa
    reg = sa.prereg()["registration"]
    rows, _, _ = sa.team_match_cells()
    rows = rows[rows.season.isin(sa.DEV)]
    assert set(rows.season) == {"2024-25", "2025-26"}
    mids = np.sort(rows.match_id.unique())
    perm = np.random.default_rng(reg["cv_design"]["seed"]).permutation(len(mids))
    fold_of = {m: int(i % 5) for m, i in zip(mids[perm], range(len(mids)))}
    f = rows.match_id.map(fold_of)
    assert rows.assign(f=f).groupby("match_id").f.nunique().max() == 1    # both teams of a match share a fold


# --------------------------------------------------------------------------------------------- C: cluster names
def test_cluster_names_follow_centres():
    import teams_v4 as tv
    S = json.loads((TV / "styles.json").read_text(encoding="utf-8"))
    assert len(S["clusters"]) >= 2
    for c in S["clusters"]:
        name, desc = tv.cluster_name(c["centre"])
        assert c["name"] == name and c["description"] == desc
        a1 = c["centre"]["axis1"]
        if a1 >= 0.25:
            assert "ossession" in c["name"]
        elif a1 <= -0.25:
            assert "irect" in c["name"]


def test_axis_names_consistent_with_loadings():
    S = json.loads((TV / "styles.json").read_text(encoding="utf-8"))
    for ax, a in S["axis_names"].items():
        for pole, sign in (("pos", 1), ("neg", -1)):
            d = a["poles"][pole]["descriptors"]
            assert all(sign * v > 0 for v in d.values()), (ax, pole)


# --------------------------------------------------------------------------------------------- browser checks
def test_scout_view_has_no_raw_labels_or_empty_values():
    if not SCREENS.exists():
        pytest.skip("run python app/screens_v4.py")
    c = json.loads(SCREENS.read_text(encoding="utf-8"))
    assert len(c["pages"]) >= 48
    for k, p in c["pages"].items():
        assert p["loaded"] and p["heading_visible"] and not p["errors"] and not p["error_text"], k
        assert not p["empty_values"] and not p["raw_keys"], k
        if k.endswith("|scout"):
            assert not p["scout_raw"], k
    assert not c.get("external_requests")


# --------------------------------------------------------------------------------------------- no None / null / NaN in app data
def _walk(o, path=""):
    if isinstance(o, dict):
        for k, v in o.items():
            yield from _walk(v, f"{path}/{k}")
    elif isinstance(o, list):
        for i, v in enumerate(o):
            yield from _walk(v, f"{path}/{i}")
    else:
        yield path, o


@pytest.mark.parametrize("name", ["styles.json", "team_pages.json", "manager_changes.json", "players_panel.json", "v4_numbers.json"])
def test_no_none_nan_in_outputs(name):
    p = ROOT / "app" / "data" / "v4" / name
    if not p.exists():
        p = TV / name
    text = p.read_text(encoding="utf-8")
    assert "NaN" not in text and "Infinity" not in text
    bad = [k for k, v in _walk(json.loads(text)) if v is None or (isinstance(v, str) and v.strip().lower() in ("none", "null", "nan"))]
    assert not bad, bad[:5]


# --------------------------------------------------------------------------------------------- frozen outputs untouched
def test_v4_writes_only_new_folders():
    for mod in ("game_state", "game_state_teams", "score_adjust", "game_state_players", "teams_v4"):
        src = (ROOT / "src" / f"{mod}.py").read_text(encoding="utf-8")
        assert "to_parquet(gs.cl.OUT" not in src and "to_parquet(cl.OUT" not in src


def test_adjusted_ratings_labelled_exploratory_when_failed():
    mk = json.loads((TV / "score_adjust_cv_scored.json").read_text(encoding="utf-8"))
    sys.path.insert(0, str(ROOT / "app"))
    import v4
    st = v4.adjusted_status()
    if mk["verdict"] == "Failed":
        assert st["default"] == "raw" and "exploratory" in st["label"].lower()


# --------------------------------------------------------------------------------------------- G6: report PDF navigation
def test_report_pdf_bookmarks_contents_and_no_blank_pages():
    pdf = ROOT / "reports" / "technical_report" / "technical_report.pdf"
    if not pdf.exists():
        pytest.skip("report PDF not built")
    sys.path.insert(0, str(ROOT / "src" / "report"))
    import check_pdf
    r = check_pdf.check(pdf)
    assert not r["blank_pages"] and r["page2_starts"].split("\n")[2] == "Contents"
    assert r["contents_entries"] == r["bookmarks"] and not r["contents_links_wrong"] and not r["bookmarks_not_on_their_page"]
    assert r["ok"]
