"""Phases v1.5 (context-v1.5, labels only: the shared possession definition used by xG and xPass is unchanged).
Writes possession_phases_v1_5.parquet carrying every v1.4 column unchanged.

    python src/context_v15.py      diagnosis of v1.3 counter goals lost in v1.4, phases v1.5, tables, examples

COUNTER PROGRESSION (replaces v1.4 rule 2). progress_10s_m = net metres gained toward goal by our kept-ball
actions that start within the first 10 s of the possession, through the whole possession as defined:
  - a completed pass adds end x - start x (negative for a backward pass);
  - a carry adds (x of our next event) - (where our previous action left the ball: a completed pass's end x,
    otherwise the previous event's x), when no opponent event came between them and the previous action kept
    the ball. WhoScored has no carry events, so carries are these gaps; a successful take-on gains through the
    carry that follows it;
  - failed passes, failed take-ons and other failed actions add 0, and the movement after them (the opponent
    touched the ball) is not a carry. They do NOT stop the count.
Counter: an open-play change of possession and progress_10s_m >= 30. Everything else is v1.3; v1.4's brief-loss
rule (continuations, set-piece continuations included) is applied unchanged on top.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import context_layer as cl  # noqa: E402
import context_v12 as v12  # noqa: E402
import context_v13 as v13  # noqa: E402
import context_v14 as v14  # noqa: E402
import xg_features as xf  # noqa: E402

OUT = cl.OUT
V15 = "context-v1.5"
DEV = cl.DEV


def failed(typ, outcome) -> bool:
    return outcome == "Unsuccessful" or typ in ("Dispossessed", "OffsidePass")


def progress(rows: list, t0: float) -> float:
    """rows: (own, type, outcome, el, x, end_x) of one possession in order."""
    total, ball, last_own = 0.0, None, False        # ball = where our last kept action left it
    for own, typ, outcome, el, x, end_x in rows:
        if not own:
            ball, last_own = None, False             # an opponent touched it: the next gap is not a carry
            continue
        if el - t0 > cl.COUNTER_S:
            break
        if last_own and ball is not None and np.isfinite(x):
            total += x - ball                        # carry from where we left the ball
        if failed(typ, outcome):
            ball, last_own = None, True              # adds 0; what follows is not a carry
            continue
        if typ == "Pass" and np.isfinite(end_x):
            total += end_x - x
            ball = end_x
        else:
            ball = x if np.isfinite(x) else ball
        last_own = True
    return total


def match_progress(g: pd.DataFrame) -> pd.DataFrame:
    g = g.reset_index(drop=True)
    poss = xf.possessions(g)
    P = g.loc[poss.index, ["team_id", "type", "outcome", "el", "x_m", "end_x_m"]].join(poss).reset_index(drop=True)
    out = []
    for pid, e in P.groupby("poss_id", sort=True):
        own = (e.team_id == e.poss_team.iloc[0]).values
        rows = list(zip(own, e.type.values, e.outcome.values, e.el.values, e.x_m.values.astype(float),
                        e.end_x_m.values.astype(float)))
        out.append({"poss_seq": int(pid), "progress_10s_m": progress(rows, e.el.iloc[0])})
    o = pd.DataFrame(out)
    o["match_id"] = g.match_id.iloc[0]
    return o


def diagnose(p14: pd.DataFrame) -> pd.DataFrame:
    """Goals (development seasons) that were counter in v1.3 and are not in v1.4, with the reason."""
    d = p14[p14.season.isin(DEV) & (p14.goals > 0) & (p14.phase_v1_3 == "counter") & (p14.phase_v1_4 != "counter")].copy()
    r2 = d.phase_v1_4_rule2 != "counter"
    d["reason"] = np.where(r2 & d.recovered_after_brief_loss, "rule 2 (also flagged by rule 1)",
                           np.where(r2, "rule 2 (counter progression)", "rule 1 (brief loss)"))
    d["stopped_by"] = np.where(r2, d.kept_stop, "")
    return d


def build(ev: pd.DataFrame) -> dict:
    p14 = pd.read_parquet(OUT / "possession_phases_v1_4.parquet")
    diag = diagnose(p14)
    f = pd.concat([match_progress(g) for _, g in ev.groupby("match_id", sort=True)], ignore_index=True)
    p = p14.merge(f, on=["match_id", "poss_seq"], how="left", validate="one_to_one")
    assert len(p) == len(p14) and p.progress_10s_m.notna().all()
    order = p.sort_values(["match_id", "poss_seq"]).index
    q = p.loc[order].reset_index(drop=True)
    q["phase_v1_5_base"] = v13.phase_label_v13(q.assign(advance_10s_m=q.progress_10s_m))
    r = v14.apply_brief_loss(q.drop(columns=["recovered_after_brief_loss", "continues_poss_seq", "phase_v1_4"]),
                             base_col="phase_v1_5_base")
    assert (r.recovered_after_brief_loss.values == q.recovered_after_brief_loss.values).all()   # rule 1 unchanged
    q["phase_v1_5"] = r.phase_v1_4.values
    q["context_version_v1_5"] = V15
    p = q.set_index(["match_id", "poss_seq"]).loc[list(zip(p14.match_id, p14.poss_seq))].reset_index()[
        list(p14.columns) + ["progress_10s_m", "phase_v1_5_base", "phase_v1_5", "context_version_v1_5"]]
    p.to_parquet(OUT / "possession_phases_v1_5.parquet", index=False)

    dev = p[p.season.isin(DEV)]
    rows = []
    for ver, col in (("v1.3", "phase_v1_3"), ("v1.4", "phase_v1_4"), ("v1.5", "phase_v1_5")):
        for ph, e in dev.groupby(col):
            rows.append({"version": ver, "phase": ph, "possessions": len(e), "share_possessions": len(e) / len(dev),
                         "goals": int(e.goals.sum()), "share_goals": e.goals.sum() / dev.goals.sum(),
                         "xg": e.xg.sum(), "share_xg": e.xg.sum() / dev.xg.sum(),
                         "goals_per_100_possessions": 100 * e.goals.sum() / len(e)})
    t = pd.DataFrame(rows)
    t.insert(0, "context_version", V15)
    t.to_csv(OUT / "phase_shares_v1_3_v1_4_v1_5.csv", index=False)
    back = p.set_index(["match_id", "poss_seq"]).loc[list(zip(diag.match_id, diag.poss_seq))]
    diag["phase_v1_5"] = back.phase_v1_5.values
    diag["progress_10s_m"] = back.progress_10s_m.values
    m = pd.read_parquet(cl.CLEAN / "matches_all.parquet", columns=["match_id", "start_date", "home_team", "away_team"])
    diag = diag.merge(m, on="match_id", how="left")
    diag["match"] = diag.home_team + " v " + diag.away_team + " (" + pd.to_datetime(diag.start_date).dt.strftime("%Y-%m-%d") + ")"
    keep = ["reason", "stopped_by", "match", "team", "start_minute", "began_events", "start_x", "advance_10s_m",
            "kept_advance_10s_m", "progress_10s_m", "recovered_after_brief_loss", "phase_v1_3", "phase_v1_4", "phase_v1_5",
            "goals", "xg"]
    diag[keep].to_csv(OUT / "counter_goals_lost_in_v1_4.csv", index=False)
    return {"phases": p, "table": t, "diag": diag[keep]}


def main() -> int:
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 90)
    r = build(v12.prepared_events())
    t = r["table"]
    print(t.pivot(index="phase", columns="version",
                  values=["share_possessions", "share_goals", "share_xg", "goals_per_100_possessions"]).round(3).to_string())
    d = r["diag"]
    print(len(d), d.goals.sum())
    print(d.groupby("reason").goals.sum().to_string())
    print(d[d.reason != "rule 1 (brief loss)"].stopped_by.value_counts().to_string())
    print(pd.crosstab(d.reason, d.phase_v1_5).to_string())
    print(d.sample(5, random_state=15).T.to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
