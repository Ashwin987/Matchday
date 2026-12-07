"""What matters for each position (app v3.1 item 9): config hash, final rule, summaries/risks/cards only from the group's used set, stories."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
OUT = ROOT / "data" / "positions"
built = pytest.mark.skipif(not (OUT / "relevance_final.json").exists(), reason="python src/position_relevance.py all")


def canon(o):
    return json.dumps(o, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


@pytest.fixture(scope="module")
def cfg():
    return json.loads((ROOT / "config" / "position_relevance.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def F():
    return json.loads((OUT / "relevance_final.json").read_text(encoding="utf-8"))


def test_config_hash_and_table(cfg):
    assert hashlib.sha256(canon(cfg["rules"])).hexdigest() == cfg["settings_sha256"]
    M = cfg["rules"]["matrix"]
    assert set(M) == {"GK", "CB", "FB", "DM/CM", "AM", "W", "ST"}
    for g, d in M.items():
        for m, e in d.items():
            assert e["direction"] in ("higher is good", "higher is bad", "neutral") and e["reason"]
            assert (e["role"] in ("strength", "risk", "context")) == e["relevant"]
    # the task's starting table
    assert not M["GK"]["turnovers_p90"]["relevant"] and not M["GK"]["xa_p90"]["relevant"] and not M["GK"]["npxg_p90"]["relevant"]
    assert not M["CB"]["take_ons_p90"]["relevant"] and not M["CB"]["promising_ended_p90"]["relevant"]
    assert M["CB"]["turnover_cost_own_third_p90"]["role"] == "risk" and M["ST"]["promising_above_exp_p90"]["role"] == "risk"
    assert not M["ST"]["tackles_won_p90"]["relevant"] and not M["ST"]["prog_passes_p90"]["relevant"]
    assert M["ST"]["goals_minus_xg_p90"]["role"] == "context" and M["FB"]["npxg_p90"]["role"] == "context"


@built
def test_final_rule(F, cfg):
    EV = pd.read_csv(OUT / "relevance_evidence.csv")
    assert {"reliability", "spread_iqr_over_median", "spearman_par_p90", "spearman_lo95", "spearman_hi95"} <= set(EV.columns)
    for g, G in F["groups"].items():
        for m, v in G["used"].items():
            assert cfg["rules"]["matrix"][g][m]["relevant"]
            assert (g == "GK" and m in ("gk_goals_prevented_p90", "gk_goals_prevented_per_sot")) or v["reliability"] >= 0.4
        for m, v in G["noisy"].items():
            assert v["reliability"] is None or v["reliability"] < 0.4
        assert not set(G["not_relevant"]) & (set(G["used"]) | set(G["noisy"]))
    assert "gk_goals_prevented_p90" in F["groups"]["GK"]["used"]


@built
def test_summaries_risks_cards_only_from_used_set(F):
    S = pd.read_parquet(OUT / "scout_summaries_v31.parquet")
    for r in S.itertuples():
        used = F["groups"][r.group]["used"]
        for m in json.loads(r.metrics):
            assert m in used, (r.player_name, m)
        a = json.loads(r.analyst)
        if a["risk_clause"]:
            assert used[a["risk_clause"]]["role"] == "risk" and "Watch:" in r.scout
    R = pd.read_parquet(OUT / "risk_profile_v31.parquet")
    for r in R.itertuples():
        for d in json.loads(r.risks):
            assert F["groups"][r.group]["used"][d["metric"]]["role"] == "risk"
    C = pd.read_parquet(OUT / "card_attributes_v31.parquet")
    for g, ms in F["card_attributes"].items():
        assert len(ms) == 4 and all(F["groups"][g]["used"][m]["role"] == "strength" for m in ms)
    assert all([a["metric"] for a in json.loads(x)] == F["card_attributes"][g] for g, x in zip(C.group, C.attributes))


@built
def test_story_premises():
    SP = json.loads((OUT / "story_picks.json").read_text(encoding="utf-8"))
    rr = SP["risk_reward"]
    assert rr["group"] not in ("CB", "GK") and rr["turnover_cost_p90_pct"] >= 85 and rr["gains_p90_pct"] >= 90
    P = pd.read_parquet(ROOT / "data" / "par_v2" / "par_v2.parquet")
    P = P[P.season == "2025-26"]
    U = pd.read_parquet(OUT / "unit_metrics_v31.parquet")
    U = U[(U.season == "2025-26") & ~U.group.isin(["CB", "GK"]) & (U.turnover_cost_p90_pct >= 85) & (U.gains_p90_pct >= 90)]
    best = P.merge(U[["player_id", "team_id"]], on=["player_id", "team_id"]).sort_values("PAR").iloc[-1]
    assert int(best.player_id) == rr["player_id"]
    cd = SP["club_dependency"]
    deps = P.groupby("team_id").apply(lambda d: d.PAR.max() / d.PAR.clip(lower=0).sum(), include_groups=False)
    assert int(deps.idxmax()) == cd["team_id"] and abs(deps.max() - cd["dependency"]) < 1e-9
    D = pd.read_parquet(ROOT / "data" / "par_v2" / "diamonds_2025_26_v2.parquet")
    assert SP["transfer_room"]["player_id"] == int(D[D.diamond].sort_values("rank_overall").iloc[0].player_id)


@built
def test_turnover_cost_ranks_differently_from_raw_count():
    S = json.loads((OUT / "summary.json").read_text(encoding="utf-8"))
    rc = S["rank_correlation_turnover_cost_vs_count"]
    assert 0 < rc["all_peers"] < 0.95
    T = pd.read_parquet(OUT / "turnover_cost.parquet")
    D = T[T.season.isin(["2024-25", "2025-26"]) & T.peer & (T.group != "GK")]
    assert (D.turnover_cost_p90.rank() != D.turnovers_p90.rank()).mean() > 0.5
    assert np.isfinite(D.turnover_cost_p90).all() and (D.turnover_cost_p90 >= 0).all()
