"""Phases v1.4 (context-v1.4, labels only: the shared possession definition used by xG and xPass is unchanged).
Writes possession_phases_v1_4.parquet carrying every v1.3 column unchanged.

    python src/context_v14.py        phases v1.4, table v1.3 vs v1.4, changes per rule, examples

RULE 1 - BRIEF LOSS. Our possession k is a CONTINUATION of our previous possession k-2 when:
  - k began with an open-play change of possession (won in open play, not a restart),
  - the possession in between (k-1) was the opponent's, in the same period, and was brief: the opponent made a
    single event of its own in it, or it lasted under 2 s; and it contained no completed opponent pass,
  - k-2 was ours, in the same period.
  k then takes k-2's v1.4 phase (resolved in order, so chains carry the first phase through) and
  recovered_after_brief_loss = True. It is never a new counter or high regain on its own.

RULE 2 - COUNTER PROGRESSION. The 30 m in 10 s counts only ground gained while we keep the ball: from the
possession's first event, within 10 s, the furthest x reached by our events (event x; the end x of a completed
pass), stopping at the first lost ball: our failed pass (its start counts, its end does not), offside pass,
failed take-on, dispossession or failed touch (each counts at its own x), or an opponent's tackle (nothing more
counts). WhoScored has no carry events: a carry shows as the next event of ours further upfield, so it counts.
kept_advance_10s_m replaces advance_10s_m in the counter rule; everything else is v1.3.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import context_layer as cl  # noqa: E402
import context_v11 as v11  # noqa: E402
import context_v12 as v12  # noqa: E402
import context_v13 as v13  # noqa: E402
import xg_features as xf  # noqa: E402

OUT = cl.OUT
V14 = "context-v1.4"
BRIEF_S = 2.0
OWN_LOSS = {("Pass", "Unsuccessful"), ("OffsidePass", None), ("TakeOn", "Unsuccessful"), ("Dispossessed", None),
            ("BallTouch", "Unsuccessful")}


def is_own_loss(typ, outcome) -> bool:
    return (typ, outcome) in OWN_LOSS or (typ, None) in OWN_LOSS


def kept_advance(rows: list, t0: float, x0: float) -> tuple[float, str]:
    """rows: (own, type, outcome, el, x, end_x) of one possession in order. Returns (metres gained while the ball
    was kept within 10 s, what stopped the count)."""
    reach, why = x0, "kept to 10 s or the end of the possession"
    for own, typ, outcome, el, x, end_x in rows:
        if el - t0 > cl.COUNTER_S:
            break
        if not own:
            if typ == "Tackle":
                why = "opponent tackle"
                break
            continue
        if np.isfinite(x):
            reach = max(reach, x)
        if is_own_loss(typ, outcome):
            why = f"our {typ}{' (failed)' if outcome == 'Unsuccessful' else ''}"
            break
        if typ == "Pass" and outcome == "Successful" and np.isfinite(end_x):
            reach = max(reach, end_x)
    return reach - x0, why


def match_facts(g: pd.DataFrame) -> pd.DataFrame:
    """Per possession of ONE prepared match: own events, own completed passes, kept advance, what stopped it."""
    g = g.reset_index(drop=True)
    poss = xf.possessions(g)
    P = g.loc[poss.index, ["team_id", "type", "outcome", "el", "x_m", "end_x_m"]].join(poss).reset_index(drop=True)
    out = []
    for pid, e in P.groupby("poss_id", sort=True):
        team = e.poss_team.iloc[0]
        own = (e.team_id == team).values
        rows = list(zip(own, e.type.values, e.outcome.values, e.el.values, e.x_m.values.astype(float),
                        e.end_x_m.values.astype(float)))
        adv, why = kept_advance(rows, e.el.iloc[0], float(e.x_m.iloc[0]))
        out.append({"poss_seq": int(pid), "n_own_events": int(own.sum()),
                    "own_completed_passes": int(((e.type == "Pass") & (e.outcome == "Successful")).values[own].sum()),
                    "kept_advance_10s_m": adv, "kept_stop": why})
    o = pd.DataFrame(out)
    o["match_id"] = g.match_id.iloc[0]
    return o


def brief(prev) -> bool:
    return (prev.n_own_events == 1 or prev.duration_s < BRIEF_S) and prev.own_completed_passes == 0


def phase_base_v14(p: pd.DataFrame) -> np.ndarray:
    """v1.3 with the kept advance (rule 2)."""
    return v13.phase_label_v13(p.assign(advance_10s_m=p.kept_advance_10s_m))


def apply_brief_loss(p: pd.DataFrame, base_col: str = "phase_v1_4_rule2") -> pd.DataFrame:
    """Rule 1, per match in possession order. p sorted by match_id, poss_seq."""
    phase = p[base_col].to_numpy(dtype=object).copy()
    flag = np.zeros(len(p), dtype=bool)
    from_seq = np.full(len(p), -1)
    m, team, per = p.match_id.to_numpy(), p.team_id.to_numpy(), p.period.to_numpy()
    change = v13.open_play_change(p).to_numpy()
    for i in range(2, len(p)):
        a, b = i - 2, i - 1
        if not change[i] or m[a] != m[i] or m[b] != m[i] or per[a] != per[i] or per[b] != per[i]:
            continue
        if team[b] != team[i] and team[a] == team[i] and brief(p.iloc[b]):
            phase[i], flag[i], from_seq[i] = phase[a], True, p.poss_seq.iat[a]
    out = p.copy()
    out["recovered_after_brief_loss"] = flag
    out["continues_poss_seq"] = from_seq
    out["phase_v1_4"] = phase
    return out


def build(ev: pd.DataFrame) -> dict:
    p13 = pd.read_parquet(OUT / "possession_phases_v1_3.parquet")
    f = pd.concat([match_facts(g) for _, g in ev.groupby("match_id", sort=True)], ignore_index=True)
    p = p13.merge(f, on=["match_id", "poss_seq"], how="left", validate="one_to_one")
    assert len(p) == len(p13) and p.kept_advance_10s_m.notna().all()
    p = p.sort_values(["match_id", "poss_seq"]).reset_index(drop=True)
    p["phase_v1_4_rule2"] = phase_base_v14(p)
    p = apply_brief_loss(p)
    p["context_version_v1_4"] = V14
    p = p.set_index(["match_id", "poss_seq"]).loc[list(zip(p13.match_id, p13.poss_seq))].reset_index()[
        list(p13.columns) + [c for c in p.columns if c not in p13.columns]]
    p.to_parquet(OUT / "possession_phases_v1_4.parquet", index=False)

    dev = p[p.season.isin(cl.DEV)]
    rows = []
    for ver, col in (("v1.3", "phase_v1_3"), ("v1.4", "phase_v1_4")):
        for ph, e in dev.groupby(col):
            rows.append({"version": ver, "phase": ph, "possessions": len(e), "share_possessions": len(e) / len(dev),
                         "goals": int(e.goals.sum()), "share_goals": e.goals.sum() / dev.goals.sum(),
                         "xg": e.xg.sum(), "share_xg": e.xg.sum() / dev.xg.sum()})
    t = pd.DataFrame(rows)
    t.insert(0, "context_version", V14)
    t.to_csv(OUT / "phase_shares_v1_3_v1_4.csv", index=False)
    r2 = p.phase_v1_4_rule2 != p.phase_v1_3
    r1 = p.phase_v1_4 != p.phase_v1_4_rule2
    changes = {"all seasons": {"rule 1 brief loss: flagged": int(p.recovered_after_brief_loss.sum()),
                               "rule 1 brief loss: phase changed": int(r1.sum()),
                               "rule 2 counter progression: phase changed": int(r2.sum()),
                               "either: phase changed vs v1.3": int((p.phase_v1_4 != p.phase_v1_3).sum())},
               "development": {"rule 1 brief loss: flagged": int(dev.recovered_after_brief_loss.sum()),
                               "rule 1 brief loss: phase changed": int((dev.phase_v1_4 != dev.phase_v1_4_rule2).sum()),
                               "rule 2 counter progression: phase changed": int((dev.phase_v1_4_rule2 != dev.phase_v1_3).sum()),
                               "either: phase changed vs v1.3": int((dev.phase_v1_4 != dev.phase_v1_3).sum())}}
    moves1 = pd.crosstab(dev[dev.recovered_after_brief_loss].phase_v1_3, dev[dev.recovered_after_brief_loss].phase_v1_4)
    moves2 = pd.crosstab(dev.phase_v1_3[dev.phase_v1_4_rule2 != dev.phase_v1_3],
                         dev.phase_v1_4_rule2[dev.phase_v1_4_rule2 != dev.phase_v1_3])
    ex = examples(p)
    ex.to_csv(OUT / "phase_v1_4_examples.csv", index=False)
    return {"phases": p, "table": t, "changes": changes, "moves1": moves1, "moves2": moves2, "examples": ex}


def examples(p: pd.DataFrame) -> pd.DataFrame:
    m = pd.read_parquet(cl.CLEAN / "matches_all.parquet", columns=["match_id", "start_date", "home_team", "away_team"])
    dev = p[p.season.isin(cl.DEV)]
    idx = p.set_index(["match_id", "poss_seq"])
    r1 = dev[dev.recovered_after_brief_loss & (dev.phase_v1_4 != dev.phase_v1_3)].sample(3, random_state=14)
    r2 = dev[(dev.phase_v1_4_rule2 != dev.phase_v1_3) & ~dev.recovered_after_brief_loss].sample(3, random_state=14)
    rows = []
    for rule, d in (("1 brief loss", r1), ("2 counter progression", r2)):
        for r in d.itertuples():
            prev = idx.loc[(r.match_id, r.poss_seq - 1)]
            rows.append({"rule": rule, "match_id": r.match_id, "team": r.team, "minute": r.start_minute,
                         "began": r.began_events, "start_x": round(r.start_x, 1),
                         "v1.3": r.phase_v1_3, "v1.4": r.phase_v1_4,
                         "opponent possession before": f"{prev.team}: {int(prev.n_own_events)} own event(s), "
                                                       f"{prev.duration_s:.0f} s, {int(prev.own_completed_passes)} completed",
                         "continues": (f"poss {int(r.continues_poss_seq)} ({idx.loc[(r.match_id, r.continues_poss_seq)].phase_v1_4})"
                                       if r.recovered_after_brief_loss else ""),
                         "advance_10s_m (v1.3)": round(r.advance_10s_m, 1), "kept_advance_10s_m": round(r.kept_advance_10s_m, 1),
                         "kept count stopped by": r.kept_stop})
    ex = pd.DataFrame(rows).merge(m, on="match_id", how="left")
    ex.insert(1, "match", ex.home_team + " v " + ex.away_team + " (" + pd.to_datetime(ex.start_date).dt.strftime("%Y-%m-%d") + ")")
    return ex.drop(columns=["home_team", "away_team", "start_date"])


def main() -> int:
    import json
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 90)
    r = build(v12.prepared_events())
    print(r["table"].pivot(index="phase", columns="version", values=["share_possessions", "share_goals", "share_xg"]).round(3).to_string())
    print(json.dumps(r["changes"], indent=1))
    print(r["moves1"].to_string())
    print(r["moves2"].to_string())
    print(r["examples"].T.to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
