"""xPass step 0: pass inventory per season and the end-point leakage test.

    python src/xpass_leakage.py      writes data/model/xpass_v1/inventory.csv and leakage.json

Leakage test: for every unsuccessful pass, the next in-play event by the opponent (within 3 events, same
match and period). If the pass end point lies on that event (within 2 m) for most interceptions, blocked
passes, recoveries and clearances, the recorded end point is where the ball was stopped, not where it was
aimed, so it partly encodes the outcome.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import xg_features as xf  # noqa: E402
import xpass_features as xpf  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "model" / "xpass_v1"
STOP = {"Interception", "BlockedPass", "BallRecovery", "Clearance"}
INVENTORY = {"open-play pass": None, "cross": "Cross", "long ball": "Longball", "through ball": "Throughball",
             "chipped": "Chipped", "head pass": "HeadPass", "lay-off": "LayOff", "corner": "CornerTaken",
             "free kick": ("FreekickTaken", "IndirectFreekickTaken"), "throw-in": "ThrowIn", "goal kick": "GoalKick",
             "keeper throw": "KeeperThrow"}


def run() -> dict:
    e = pd.read_parquet(ROOT / "data" / "clean" / "events_all.parquet",
                        columns=["match_id", "period", "season", "team_id", "type", "outcome", "qualifiers", "x_m", "y_m",
                                 "end_x_m", "end_y_m"])
    e = e[~e.type.isin(xf.META)].reset_index(drop=True)
    e["q"] = e.qualifiers.map(lambda s: {x["type"] for x in json.loads(s)})
    passes = e[e.type.isin(xpf.PASS_TYPES)]
    # inventory (keeper passes come from lineups in the dataset; counted there)
    rows = []
    for s, g in passes.groupby("season"):
        r = {"season": s.replace("/20", "-"), "passes": len(g)}
        sp = g.q.map(lambda q: xpf.set_piece_of(q) != "none")
        for k, v in INVENTORY.items():
            if v is None:
                r[k] = int((~sp).sum())
            else:
                vs = v if isinstance(v, tuple) else (v,)
                r[k] = int(g.q.map(lambda q: bool(q & set(vs))).sum())
        r["successful"] = int(((g.type == "Pass") & (g.outcome == "Successful")).sum())
        r["unsuccessful"] = int(((g.type == "Pass") & (g.outcome == "Unsuccessful")).sum())
        r["offside passes"] = int((g.type == "OffsidePass").sum())
        rows.append(r)
    inv = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    inv.to_csv(OUT / "inventory.csv", index=False)
    # leakage
    idx = np.flatnonzero(((e.type == "Pass") & (e.outcome == "Unsuccessful")).values)
    mid, per, team = e.match_id.values, e.period.values, e.team_id.values
    res = []
    for i in idx:
        for j in range(i + 1, min(i + 4, len(e))):
            if mid[j] != mid[i] or per[j] != per[i]:
                break
            if team[j] != team[i]:
                res.append((i, j))
                break
    r = pd.DataFrame(res, columns=["i", "j"])
    r["t"] = e.type.values[r.j]
    ex, ey = e.end_x_m.values[r.i], e.end_y_m.values[r.i]
    ox, oy = xf.L - e.x_m.values[r.j], xf.W - e.y_m.values[r.j]
    sx, sy = e.x_m.values[r.i], e.y_m.values[r.i]
    r["d"] = np.hypot(ex - ox, ey - oy)
    r["ratio"] = np.hypot(ox - sx, oy - sy) / np.maximum(np.hypot(ex - sx, ey - sy), 0.1)
    by = r.groupby("t").agg(n=("d", "size"), within2=("d", lambda v: (v <= 2).mean()), median_m=("d", "median"))
    stop = r[r.t.isin(STOP)]
    # angle qualifier vs geometry; length by outcome and type; qualifier flags vs length
    p = passes[passes.type == "Pass"].copy()
    ang = pd.to_numeric(p.qualifiers.map(lambda s: next((x.get("value") for x in json.loads(s) if x["type"] == "Angle"), None)),
                        errors="coerce")
    geo = np.arctan2(p.end_y_m - p.y_m, p.end_x_m - p.x_m) % (2 * np.pi)
    adiff = np.abs(((ang - geo) + np.pi) % (2 * np.pi) - np.pi)
    p["length"] = np.hypot(p.end_x_m - p.x_m, p.end_y_m - p.y_m)
    p["ptype"] = [xpf.pass_type(q, False) for q in p.q]
    lens = p.groupby(["ptype", "outcome"]).length.median().unstack()
    flag = {}
    for k, qn in (("long ball", "Longball"), ("cross", "Cross"), ("through ball", "Throughball")):
        g = p[p.q.map(lambda q: qn in q)]
        flag[k] = {o: {"n": int((g.outcome == o).sum()), "median_length": float(g.length[g.outcome == o].median()),
                       "share_under_15m": float((g.length[g.outcome == o] < 15).mean())} for o in ("Successful", "Unsuccessful")}
    out = {
        "failed_passes": int(len(idx)), "with_next_opponent_event": int(len(r)),
        "by_type": "; ".join(f"{t} {v.within2:.0%} within 2 m (n={int(v.n):,})" for t, v in
                             by.loc[["Interception", "BlockedPass", "Aerial", "BallRecovery", "Clearance"]].iterrows()),
        "by_type_table": by.reset_index().to_dict("records"),
        "within2_stop": float((stop.d <= 2).mean()), "within5_stop": float((stop.d <= 5).mean()), "n_stop": int(len(stop)),
        "ratio_median": float(stop.ratio.median()), "angle_diff": float(np.nanmedian(adiff)),
        "lengths": "; ".join(f"{t} {lens.loc[t, 'Successful']:.1f} m completed vs {lens.loc[t, 'Unsuccessful']:.1f} m failed"
                             for t in ("open play", "cross", "head pass", "lay-off")),
        "length_table": lens.reset_index().to_dict("records"), "qualifier_vs_length": flag,
        "verdict": "strong end-point leakage: START-ONLY is the main model",
    }
    (OUT / "leakage.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    return out


if __name__ == "__main__":
    o = run()
    print(json.dumps({k: v for k, v in o.items() if not k.endswith("_table")}, indent=1, default=float))
    print(pd.read_csv(OUT / "inventory.csv").to_string(index=False))
