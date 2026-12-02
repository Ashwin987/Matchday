"""Possession value v1.2 (pv-v1.2): pv-v1.1 plus a penalty baseline. Frozen pv-v1 classifiers, no retraining.

    python src/pv_v12.py values    action values: v1.1 rows with the penalty rule applied; penalty baseline; rule re-check
    python src/pv_v12.py tables    player-season and team-match tables (intervals: v1.1's 50-refit offsets reused)
    python src/pv_v12.py report    changes vs v1.1, top 15s (season; positions v2 groups), named players, penalty counts
    python src/pv_v12.py freeze    frozen hashes (data/model/pv_v1_2/frozen_hashes.json)

PENALTY RULE (extends v1.1's dead-ball baseline rule to penalty kicks): rating_offensive of a penalty shot = its xG (the stored
penalty rate, 0.834) minus the penalty baseline = the development-data mean P(scores) at a penalty (the frozen pv-v1
predictions); rating_defensive = 0 (as for every shot). Taking a penalty is therefore worth about 0 in rating columns. MATCH
columns keep the goal. Every other action keeps its v1.1 values exactly.

Intervals: the 50 pv-v1 refits are not re-run; player intervals reuse v1.1's refit offsets around the new point value (the
penalty baseline's own refit-to-refit variation is not included; it is a single development mean of ~170 penalties).
"""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pv_v11 as v11  # noqa: E402
import pv_model as pm  # noqa: E402

ROOT = v11.ROOT
OUT = ROOT / "data" / "model" / "pv_v1_2"
VERSION = "pv-v1.2"
NAMED = {123761: "Bruno Fernandes", 367185: "Bukayo Saka", 395692: "Cole Palmer", 108226: "Mohamed Salah", 315227: "Erling Haaland"}


def log(m):
    print(time.strftime("%H:%M:%S"), m, flush=True)


def penalties(av: pd.DataFrame) -> np.ndarray:
    xs = pd.read_parquet(ROOT / "data" / "model" / "xg_shots.parquet", columns=["event_uid", "is_penalty"])
    pen = av.event_uid.map(xs.set_index("event_uid").is_penalty).fillna(False).astype(bool).values
    return pen & (av.type == "shot").values


def stage_values():
    OUT.mkdir(parents=True, exist_ok=True)
    av = pd.read_parquet(v11.OUT / "action_values.parquet")
    pen = penalties(av)
    dev = av.season.isin(pm.DEV).values
    base = float(av.p_scores.values[pen & dev].mean())
    goals = (av.result.values[pen] == "success")
    conv_dev = float((av.result.values[pen & dev] == "success").mean())
    old = av.rating_value.values.copy()
    av.loc[pen, "rating_offensive"] = av.xg.values[pen] - base
    av.loc[pen, "rating_defensive"] = 0.0
    av["rating_value"] = av.rating_offensive + av.rating_defensive
    av["is_penalty"] = pen
    av["model_version"] = VERSION
    changed = ~np.isclose(av.rating_value.values, old, atol=1e-12)
    assert not (changed & ~pen).any(), "only penalty rows may change"
    av.to_parquet(OUT / "action_values.parquet", index=False)
    rec = {"rule": "penalty rating_offensive = xG (stored penalty rate) - development mean P(scores) at a penalty; rating_defensive = 0",
           "penalty_baseline_p_scores": base, "n_penalties_dev": int((pen & dev).sum()), "n_penalties_all": int(pen.sum()),
           "penalty_xg": float(np.unique(av.xg.values[pen]).round(6)[0]), "conversion_dev": conv_dev,
           "goals_from_penalties_all": int(goals.sum()),
           "penalty_rating_mean_v11": float(old[pen].mean()), "penalty_rating_mean_v12": float(av.rating_value.values[pen].mean()),
           "penalty_rating_range_v12": [float(av.rating_value.values[pen].min()), float(av.rating_value.values[pen].max())],
           "match_columns": "unchanged (keep the goal)"}
    v11.po_json(OUT / "penalty_baseline.json", rec)
    # re-check v1.1's dead-ball rules still apply exactly, and list single-action set-piece types with mean rating > +0.1
    v11a = pd.read_parquet(v11.OUT / "action_values.parquet", columns=["event_uid", "restart_kind", "rating_value", "type"])
    rk = v11a.restart_kind.fillna("").values != ""
    same = np.allclose(v11a.rating_value.values[rk], av.rating_value.values[rk], atol=1e-12)
    xs = pd.read_parquet(ROOT / "data" / "model" / "xg_shots.parquet", columns=["event_uid", "situation"])
    av2 = av.merge(xs, on="event_uid", how="left")
    rows = []
    for k in v11.RESTART_TYPES + [v11.KEEPER_RESTART]:
        m = av2.restart_kind.values == k
        rows.append({"set_piece": f"restart: {k}", "n": int(m.sum()), "mean_rating": float(av2.rating_value.values[m].mean())})
    for sit in ["direct free kick", "corner", "other set piece", "penalty"]:
        m = (av2.type.values == "shot") & (av2.situation.values == sit)
        rows.append({"set_piece": f"shot: {sit}", "n": int(m.sum()), "mean_rating": float(av2.rating_value.values[m].mean())})
    R = pd.DataFrame(rows)
    R["above_0_1"] = R.mean_rating > 0.1
    R.to_csv(OUT / "dead_ball_recheck.csv", index=False)
    v11.po_json(OUT / "dead_ball_recheck.json", {"v11_restart_rule_unchanged": bool(same),
                                                  "single_action_set_pieces_mean_rating_above_0_1": R[R.above_0_1].to_dict("records")})
    log(f"penalty baseline {base:.4f} (dev n {rec['n_penalties_dev']}, conversion {conv_dev:.3f}); penalty rating v1.1 mean "
        f"{rec['penalty_rating_mean_v11']:+.3f} -> v1.2 {rec['penalty_rating_mean_v12']:+.4f}; restarts unchanged {same}")
    log("\n" + R.round(4).to_string(index=False))


def stage_tables():
    from build_player_tables import data_version
    av = pd.read_parquet(OUT / "action_values.parquet")
    d = av.sort_values(["match_id", "action_seq"]).reset_index(drop=True)
    for c in ("season", "type", "result"):
        d[c] = d[c].astype(str)
    sims = v11.load_boot()
    players = v11.player_tables(d, sims, data_version())
    players["model_version"] = VERSION
    pen = d[d.is_penalty & d.player_id.notna()].groupby([d.season, d.player_id.astype("int64"), d.team_id]).size()
    pen.index.names = ["season", "player_id", "team_id"]
    players = players.merge(pen.rename("penalties").reset_index(), on=["season", "player_id", "team_id"], how="left")
    players["penalties"] = players.penalties.fillna(0).astype(int)
    players.to_parquet(OUT / "player_season_pv.parquet", index=False)
    tm = v11.team_match(d, data_version())
    tm["model_version"] = VERSION
    tm.to_parquet(OUT / "team_match_pv.parquet", index=False)
    log(f"tables: {len(players)} player-season-teams, {len(tm)} team-matches")


def stage_report():
    a = pd.read_parquet(v11.OUT / "player_season_pv.parquet")
    b = pd.read_parquet(OUT / "player_season_pv.parquet")
    k = ["season", "player_id", "team_id"]
    m = b[k + ["player_name", "team", "minutes", "penalties", "rating_value_per90", "rating_value_lo_per90", "rating_value_hi_per90"]].merge(
        a[k + ["rating_value_per90"]].rename(columns={"rating_value_per90": "v11_per90"}), on=k)
    m = m.rename(columns={"rating_value_per90": "v12_per90"})
    m["change_per90"] = m.v12_per90 - m.v11_per90
    m.to_csv(OUT / "changes_vs_v11.csv", index=False, encoding="utf-8")
    U = pd.read_parquet(ROOT / "data" / "positions_v2" / "units.parquet")[k + ["group", "peer"]]
    m = m.merge(U, on=k, how="left")
    big = m[m.minutes >= 900]
    top20 = big.reindex(big.change_per90.abs().sort_values(ascending=False).index).head(20)
    tops = {}
    for s, g in big.groupby("season"):
        tops[s] = g.sort_values("v12_per90", ascending=False).head(15)[["player_name", "team", "group", "minutes", "penalties", "v12_per90", "v11_per90"]]
    topg = {}
    for (s, grp), g in big[big.peer.fillna(False)].groupby(["season", "group"]):
        topg[f"{s}|{grp}"] = g.sort_values("v12_per90", ascending=False).head(15)[["player_name", "team", "minutes", "penalties", "v12_per90", "v11_per90"]]
    pens = b[b.penalties > 0].sort_values(["season", "penalties"], ascending=[True, False])[["season", "player_name", "team", "penalties"]]
    named = m[m.player_id.isin(NAMED)].sort_values(["player_id", "season"])[["player_name", "season", "team", "minutes", "penalties", "v11_per90", "v12_per90", "change_per90"]]
    out = {"top20_changes_900min": top20.to_dict("records"), "top15_season": {s: v.to_dict("records") for s, v in tops.items()},
           "top15_season_group": {s: v.to_dict("records") for s, v in topg.items()}, "penalties_per_player_season": pens.to_dict("records"),
           "named": named.to_dict("records"), "n_player_seasons_changed": int((m.change_per90.abs() > 1e-12).sum())}
    v11.po_json(OUT / "report.json", out)
    pd.set_option("display.width", 220)
    log("top 20 changes (>= 900 min):\n" + top20[["season", "player_name", "team", "minutes", "penalties", "v11_per90", "v12_per90", "change_per90"]].round(3).to_string(index=False))
    log("named:\n" + named.round(3).to_string(index=False))
    log("penalty takers per season:\n" + pens.groupby("season").apply(lambda g: ", ".join(f"{r.player_name} {r.penalties}" for r in g.itertuples())).to_string())


def stage_freeze():
    files = sorted(p for p in OUT.rglob("*") if p.is_file() and p.name not in ("frozen_hashes.json",) and "sensitivity" not in p.parts)
    rec = {"version": VERSION, "frozen": time.strftime("%Y-%m-%d %H:%M:%S"), "files": {p.relative_to(ROOT).as_posix(): v11.sha_file(p) for p in files}}
    rec["manifest_sha256"] = hashlib.sha256(json.dumps(rec["files"], sort_keys=True).encode()).hexdigest()
    v11.po_json(OUT / "frozen_hashes.json", rec)
    log(f"frozen {len(files)} files; manifest {rec['manifest_sha256']}")


if __name__ == "__main__":
    {"values": stage_values, "tables": stage_tables, "report": stage_report, "freeze": stage_freeze}.get(
        sys.argv[1] if len(sys.argv) > 1 else "", lambda: print(__doc__))()
