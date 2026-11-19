"""Phases v1.3 (context-v1.3). Earlier files are never modified; v1.3 writes possession_phases_v1_3.parquet
carrying every v1.2 column unchanged.

    python src/context_v13.py        phases v1.3, phase table v1 vs v1.2 vs v1.3, five examples per phase

RULE. A possession is a counter or high regain only if it began with an open-play change of possession: it was
won in open play (won_by 'high regain' / 'other regain' in the shared possession definition: the other team made
a controlling action that was not a restart) and it does not start from a restart (throw-in, goal kick,
kick-off, free kick, corner, penalty). Any kind of open-play change counts - the opponent's failed or
intercepted pass, a dispossession, a lost duel or take-on, a loose ball collected, or our defensive action.
Then (first match wins), as before:
  set piece        corner, free kick in the attacking half (start x >= 52.5) or penalty
  counter          open-play change of possession and >= 30 m toward goal within 10 s
  high regain      open-play change of possession starting at x >= 70 (the attacking third)
  settled attack   >= 20 s or >= 8 passes
  transition other everything else
Restarts follow v1.2 (throw-ins, goal kicks, own-half free kicks: settled attack or transition other).

began_how (for checking only, it does not change the phase) describes the change of possession from the start
event and the three in-play events before it, first match wins: failed or intercepted pass (we intercepted,
or the opponent's last event was a failed pass), dispossession (opponent Dispossessed), lost duel or take-on
(opponent lost a take-on or an aerial duel), our defensive action (our tackle, clearance, block, save, won
aerial, or a keeper sweep, pickup, claim or punch), otherwise loose ball collected. began_events lists those events.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import context_layer as cl  # noqa: E402
import context_v11 as v11  # noqa: E402
import context_v12 as v12  # noqa: E402
import xg_features as xf  # noqa: E402

OUT = cl.OUT
V13 = "context-v1.3"
LOOKBACK = 3
OUR_DEFENSIVE = {"Tackle", "Clearance", "BlockedPass", "Save", "Interception", "BallRecovery", "KeeperSweeper",
                 "KeeperPickup", "Claim", "Punch"}


def open_play_change(p: pd.DataFrame) -> pd.Series:
    """Won in open play and not a restart."""
    return p.won_by.isin(cl.REGAIN) & (v11.restart_type(p) == "none")


def phase_label_v13(p: pd.DataFrame) -> np.ndarray:
    """p needs start_type, start_x, won_by, advance_10s_m, duration_s, n_passes."""
    rt = v11.restart_type(p)
    set_piece = np.isin(rt, ["corner", "free kick (attacking half)", "penalty"])
    change = open_play_change(p)
    counter = change & (p.advance_10s_m.fillna(-1) >= cl.COUNTER_M)
    high = change & (p.start_x >= cl.FINAL_THIRD)
    settled = (p.duration_s >= cl.SETTLED_S) | (p.n_passes >= cl.SETTLED_PASSES)
    return np.select([set_piece, counter, high, settled], ["set piece", "counter", "high regain", "settled attack"],
                     "transition other")


def began_how(window: list, gainer) -> str:
    """window: [(team, type, outcome), ...] = the 3 in-play events before the start, then the start event."""
    opp = [(t, ty, o) for t, ty, o in window[:-1] if t != gainer]
    ours = [(t, ty, o) for t, ty, o in window if t == gainer]
    if any(ty == "Interception" for _, ty, _ in ours) or (opp and opp[-1][1] == "Pass" and opp[-1][2] == "Unsuccessful"):
        return "failed or intercepted pass"
    if any(ty == "Dispossessed" for _, ty, _ in opp):
        return "dispossession"
    if any((ty == "TakeOn" and o == "Unsuccessful") or (ty == "Aerial" and o == "Unsuccessful") for _, ty, o in opp):
        return "lost duel or take-on"
    if any(ty in OUR_DEFENSIVE - {"Interception", "BallRecovery"} or (ty == "Aerial" and o == "Successful")
           for _, ty, o in ours):
        return "our defensive action"
    return "loose ball collected"


def match_beginnings(g: pd.DataFrame) -> pd.DataFrame:
    g = g.reset_index(drop=True)
    if "player_name" not in g:
        g = g.assign(player_name=None)
    poss = xf.possessions(g)
    P = g.loc[poss.index, ["period", "team_id", "type", "outcome", "player_name", "minute", "second"]].join(poss)
    P = P.reset_index(drop=True)
    starts = P.index[P.poss_id.ne(P.poss_id.shift())]
    rows = []
    for s in starts:
        r = P.loc[s]
        ks = [k for k in range(max(0, s - LOOKBACK), s) if P.period[k] == r.period] + [s]
        win = [(P.team_id[k], P.type[k], P.outcome[k]) for k in ks]
        desc = " | ".join(f"{'us' if P.team_id[k] == r.poss_team else 'opp'} {P.type[k]}"
                          f"{'' if P.outcome[k] == 'Successful' else ' (failed)'}" for k in ks)
        rows.append({"poss_seq": int(r.poss_id), "began_how": began_how(win, r.poss_team), "began_events": desc,
                     "start_minute": int(r.minute), "start_player": r.player_name})
    out = pd.DataFrame(rows)
    out["match_id"] = g.match_id.iloc[0]
    return out


def build(ev: pd.DataFrame) -> dict:
    p12 = pd.read_parquet(OUT / "possession_phases_v1_2.parquet")
    b = pd.concat([match_beginnings(g) for _, g in ev.groupby("match_id", sort=True)], ignore_index=True)
    p = p12.merge(b, on=["match_id", "poss_seq"], how="left", validate="one_to_one")
    assert len(p) == len(p12) and p.began_how.notna().all()
    p["open_play_change"] = open_play_change(p)
    p.loc[~p.open_play_change, "began_how"] = np.where(p.restart_type[~p.open_play_change] != "none",
                                                       "restart: " + p.restart_type[~p.open_play_change], "kick-off")
    p["phase_v1_3"] = phase_label_v13(p)
    p["context_version_v1_3"] = V13
    p.to_parquet(OUT / "possession_phases_v1_3.parquet", index=False)
    rows = []
    for scope, d in [("development", p[p.season.isin(cl.DEV)]), ("2026-27", p[p.season == "2026-27"])]:
        for ver, col in (("v1", "phase"), ("v1.2", "phase_v1_2"), ("v1.3", "phase_v1_3")):
            for ph, e in d.groupby(col):
                rows.append({"scope": scope, "version": ver, "phase": ph, "possessions": len(e),
                             "share_possessions": len(e) / len(d), "goals": int(e.goals.sum()),
                             "share_goals": e.goals.sum() / d.goals.sum(),
                             "xg": e.xg.sum() if scope == "development" else np.nan,
                             "share_xg": e.xg.sum() / d.xg.sum() if scope == "development" else np.nan})
    t = pd.DataFrame(rows)
    t.insert(0, "context_version", V13)
    t.to_csv(OUT / "phase_shares_v1_v1_2_v1_3.csv", index=False)
    dev = p[p.season.isin(cl.DEV)]
    ex = (dev.groupby("phase_v1_3", group_keys=False).apply(lambda d: d.sample(5, random_state=13))
          .sort_values(["phase_v1_3", "match_id", "start_s"]))
    m = pd.read_parquet(cl.CLEAN / "matches_all.parquet", columns=["match_id", "start_date", "home_team", "away_team"])
    ex = ex.merge(m, on="match_id", how="left")
    ex["match"] = ex.home_team + " v " + ex.away_team + " (" + pd.to_datetime(ex.start_date).dt.strftime("%Y-%m-%d") + ")"
    cols = ["phase_v1_3", "phase_v1_2", "match", "team", "start_minute", "start_player", "began_how", "began_events",
            "start_x", "advance_10s_m", "duration_s", "n_passes", "goals", "xg"]
    ex[cols].to_csv(OUT / "phase_v1_3_examples.csv", index=False)
    how = pd.crosstab(dev.began_how, dev.phase_v1_3)
    how.to_csv(OUT / "phase_v1_3_by_began_how.csv")
    return {"phases": p, "table": t, "examples": ex[cols], "how": how}


def main() -> int:
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 80)
    r = build(v12.prepared_events())
    d = r["table"][r["table"].scope == "development"]
    print(d.pivot(index="phase", columns="version", values=["share_possessions", "share_goals", "share_xg"]).round(3).to_string())
    print(r["how"].to_string())
    print(r["examples"].round(2).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
