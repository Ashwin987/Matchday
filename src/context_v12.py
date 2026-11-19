"""Team context layer v1.2 (context-v1.2): phases v1.2 and revised offside measures. v1 and v1.1 files are never
modified; v1.2 writes new files carrying every earlier column unchanged.

    python src/context_v12.py phases      possession_phases_v1_2.parquet + phase table v1 vs v1.1 vs v1.2
    python src/context_v12.py offsides    team_match_style_v1_2.parquet + provoked-line reliability
    python src/context_v12.py all

PHASES v1.2. Counter and high regain need a real open-play TURNOVER: the possession was won in open play (won_by
'high regain' / 'other regain') AND the gaining team made a tackle (a Tackle event: a won tackle), an
interception, a ball recovery or a won aerial duel either as the possession's first event or among the last
three in-play events before it. A restart never starts a turnover. Then (first match wins):
  set piece        corner, free kick in the attacking half (start x >= 52.5) or penalty (as v1.1)
  counter          turnover and >= 30 m toward goal within 10 s
  high regain      turnover starting at x >= 70
  settled attack   >= 20 s or >= 8 passes
  transition other everything else
So possessions from throw-ins, goal kicks and own-half free kicks are settled attack or transition other.
restart_type is kept from v1.1.

OFFSIDE MEASURES. offside_trap_usage = offsides against per match (the opponent's OffsideGiven events; the v1.1
column offsides_against). provoked_line_height_m = mean x of the defending team's OffsideProvoked events (the
defender who played the attacker offside), in the defending team's own frame (metres from its own goal line).
It is kept only if its split-half reliability is >= 0.6 in both development seasons (see KEEP_RULE).
offside_line_m (v1.1) is DEPRECATED: the column stays, nothing downstream uses it.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import context_layer as cl  # noqa: E402
import context_v11 as v11  # noqa: E402
import xg_features as xf  # noqa: E402

OUT = cl.OUT
V12 = "context-v1.2"
TURNOVER_TYPES = {"Tackle", "Interception", "BallRecovery"}          # plus a won Aerial
LOOKBACK = 3
KEEP_RULE = 0.6
# measures that stay in their tables but must not be used downstream
DEPRECATED = {"offside_line_m": "context-v1.2: OffsideGiven x is where the offside pass was aimed, not the line; "
                                "low reliability (split-half 0.31-0.41). Use offside_trap_usage / provoked_line_height_m."}
STATES = cl.STATES
SFX = [""] + [f"_{s}" for s in STATES]


# ------------------------------------------------------------------------------------------------ phases
def is_turnover_event(team, typ, outcome, gainer) -> bool:
    return team == gainer and (typ in TURNOVER_TYPES or (typ == "Aerial" and outcome == "Successful"))


def match_turnovers(g: pd.DataFrame) -> pd.DataFrame:
    """For ONE prepared match (source order): per possession, whether it starts with a real open-play turnover."""
    g = g.reset_index(drop=True)
    poss = xf.possessions(g)
    P = g.loc[poss.index, ["period", "team_id", "type", "outcome"]].join(poss).reset_index(drop=True)
    starts = P.index[P.poss_id.ne(P.poss_id.shift())]
    rows = []
    for s in starts:
        r = P.loc[s]
        gainer = r.poss_team
        cand = [s] + [k for k in range(max(0, s - LOOKBACK), s) if P.period[k] == r.period]
        hit = any(is_turnover_event(P.team_id[k], P.type[k], P.outcome[k], gainer) for k in cand)
        rows.append({"poss_seq": int(r.poss_id), "turnover_event": bool(hit)})
    out = pd.DataFrame(rows)
    out["match_id"] = g.match_id.iloc[0]
    return out


def phase_label_v12(p: pd.DataFrame) -> np.ndarray:
    """p needs start_type, start_x, won_by, advance_10s_m, duration_s, n_passes, turnover_event."""
    rt = v11.restart_type(p)
    set_piece = np.isin(rt, ["corner", "free kick (attacking half)", "penalty"])
    turnover = p.won_by.isin(cl.REGAIN) & p.turnover_event.astype(bool) & (rt == "none")
    counter = turnover & (p.advance_10s_m.fillna(-1) >= cl.COUNTER_M)
    high = turnover & (p.start_x >= cl.FINAL_THIRD)
    settled = (p.duration_s >= cl.SETTLED_S) | (p.n_passes >= cl.SETTLED_PASSES)
    return np.select([set_piece, counter, high, settled], ["set piece", "counter", "high regain", "settled attack"],
                     "transition other")


def prepared_events() -> pd.DataFrame:
    inp = cl.load_inputs()
    return cl.prepare(inp["events"], inp["matches"], inp["gk"])


def build_phases(ev: pd.DataFrame) -> dict:
    p11 = pd.read_parquet(OUT / "possession_phases_v1_1.parquet")
    tv = pd.concat([match_turnovers(g) for _, g in ev.groupby("match_id", sort=True)], ignore_index=True)
    p = p11.merge(tv, on=["match_id", "poss_seq"], how="left", validate="one_to_one")
    assert p.turnover_event.notna().all() and len(p) == len(p11)
    p["phase_v1_2"] = phase_label_v12(p)
    p["context_version_v1_2"] = V12
    p.to_parquet(OUT / "possession_phases_v1_2.parquet", index=False)
    rows = []
    for scope, d in [("development", p[p.season.isin(cl.DEV)]), ("2026-27", p[p.season == "2026-27"])]:
        for ver, col in (("v1", "phase"), ("v1.1", "phase_v1_1"), ("v1.2", "phase_v1_2")):
            for ph, e in d.groupby(col):
                rows.append({"scope": scope, "version": ver, "phase": ph, "possessions": len(e),
                             "share_possessions": len(e) / len(d), "goals": int(e.goals.sum()),
                             "share_goals": e.goals.sum() / d.goals.sum(),
                             "xg": e.xg.sum() if scope == "development" else np.nan,
                             "share_xg": e.xg.sum() / d.xg.sum() if scope == "development" else np.nan})
    t = pd.DataFrame(rows)
    t.insert(0, "context_version", V12)
    t.to_csv(OUT / "phase_shares_v1_v1_1_v1_2.csv", index=False)
    moves = pd.crosstab(p.restart_type, p.phase_v1_2)
    moves.to_csv(OUT / "phase_v1_2_by_restart_type.csv")
    return {"phases": p, "table": t, "moves": moves}


# ---------------------------------------------------------------------------------------------- offsides
def provoked_components(ev: pd.DataFrame) -> pd.DataFrame:
    """Per (match, defending team, state): OffsideProvoked count and x sum (the defender's own frame)."""
    m = (ev.type == "OffsideProvoked").values
    if np.isnan(ev.x_m.values[m]).any():
        raise ValueError("OffsideProvoked without x")
    d = pd.DataFrame({"match_id": ev.match_id.values, "team_id": ev.team_id.values,
                      "state": cl.persp_state(ev.team_id, ev.home, ev.diff_home),
                      "n_provoked": m.astype(float), "sum_x_provoked": np.where(m, ev.x_m.values, 0.0)})
    return d.groupby(["match_id", "team_id", "state"]).sum()


def add_offside_measures(t11: pd.DataFrame, ev: pd.DataFrame) -> pd.DataFrame:
    comp = provoked_components(ev)
    idx = pd.MultiIndex.from_tuples([(m, tm, s) for m, tm in zip(t11.match_id, t11.team_id) for s in STATES],
                                    names=["match_id", "team_id", "state"])
    w = comp.reindex(idx).fillna(0.0).unstack("state")
    w.columns = [f"{c}_{s}" for c, s in w.columns]
    for c in ("n_provoked", "sum_x_provoked"):
        w[c] = sum(w[f"{c}_{s}"] for s in STATES)
    for s in SFX:
        n = w[f"n_provoked{s}"]
        w[f"provoked_line_height_m{s}"] = np.where(n > 0, w[f"sum_x_provoked{s}"] / n.where(n > 0, 1), np.nan)
    out = t11.merge(w.reset_index(), on=["match_id", "team_id"], how="left", validate="one_to_one")
    for s in SFX:
        out[f"offside_trap_usage{s}"] = out[f"n_offsides_against{s}"]
    out["context_version_v1_2"] = V12
    return out


def run_offsides(ev: pd.DataFrame) -> dict:
    t11 = pd.read_parquet(OUT / "team_match_style_v1_1.parquet")
    t = add_offside_measures(t11, ev)
    rel = v11.split_half(t, ["provoked_line_height_m", "offside_trap_usage", "offside_line_m", "block_height_mix_m"])
    dev = rel[rel.season.isin(cl.DEV) & (rel.measure == "provoked_line_height_m")]
    keep = bool((dev.split_half_r >= KEEP_RULE).all() and len(dev) == 2)
    if not keep:          # rejected: not in the table; the components stay in a diagnostics file
        diag = t[["season", "match_id", "team_id", "team"] + [c for c in t if "provoked" in c]]
        diag.assign(context_version=V12, status="rejected: split-half < 0.6").to_parquet(
            OUT / "provoked_line_rejected_v1_2.parquet", index=False)
        t = t.drop(columns=[c for c in t if "provoked" in c])
    t.to_parquet(OUT / "team_match_style_v1_2.parquet", index=False)
    pair = (t11.set_index(["match_id", "team_id"]).n_offsides_against
            - provoked_components(ev).groupby(level=[0, 1]).n_provoked.sum()
            .reindex(t11.set_index(["match_id", "team_id"]).index).fillna(0))
    registry = {"context_version": V12, "deprecated": DEPRECATED,
                "provoked_line_height_m": {"kept": keep, "rule": f"split-half >= {KEEP_RULE} in both development seasons",
                                           "split_half": dev.set_index("season").split_half_r.round(3).to_dict()},
                "offside_trap_usage": "offsides against per match (= offsides_against, v1.1)",
                "provoked_vs_given_count_mismatch_team_matches": int((pair != 0).sum())}
    (OUT / "measure_registry_v1_2.json").write_text(json.dumps(registry, indent=1), encoding="utf-8")
    rel.insert(0, "context_version", V12)
    rel.to_csv(OUT / "reliability_split_half_v1_2.csv", index=False)
    return {"table": t, "reliability": rel, "keep": keep, "registry": registry}


def main() -> int:
    stage = sys.argv[1] if len(sys.argv) > 1 else "all"
    pd.set_option("display.width", 250)
    ev = prepared_events()
    if stage in ("phases", "all"):
        r = build_phases(ev)
        print(r["table"].pivot_table(index=["scope", "phase"], columns="version",
                                     values=["share_possessions", "share_goals", "share_xg"]).round(3).to_string())
        print(r["moves"].to_string())
    if stage in ("offsides", "all"):
        r = run_offsides(ev)
        print(r["reliability"].pivot(index="measure", columns="season", values="split_half_r").round(2).to_string())
        print(json.dumps(r["registry"], indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
