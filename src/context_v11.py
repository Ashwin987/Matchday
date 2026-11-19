"""Team context layer v1.1 (context-v1.1): the phase fix and new block and line measures. v1 files are never
modified; v1.1 writes new files that carry every v1 column unchanged plus the new columns.

    python src/context_v11.py phases      possession_phases_v1_1.parquet + phase table v1 vs v1.1
    python src/context_v11.py measures    team_match_style_v1_1.parquet, verification, reliability, offside check
    python src/context_v11.py all

Definitions (also in docs/context_definitions.md, "context-v1.1"):

PHASES. Set piece = possessions starting from a corner, a free kick taken in the attacking half (start x >= 52.5
in the team's frame; direct free-kick shots included) or a penalty. Possessions starting from a throw-in, a goal
kick or an own-half free kick take the phase of what follows: the v1 rules (counter, high regain, settled attack,
transition other) apply with the restart in place of the regain. So a quick throw-in or goal kick followed by
30 m toward goal within 10 s is a counter, a restart taken at x >= 70 is a high regain, and so on. Kick-offs keep
their v1 label. `restart_type` keeps how every possession started (corner, free kick (attacking half), free kick
(own half), penalty, throw-in, goal kick, kick-off, or none).

MEASURES. x is in the DEFENDING team's frame: metres from its own goal line (own events as recorded; opponent
events rotated, x -> 105 - x).
  a) height by type: mean x of tackles attempted (Tackle + Challenge), interceptions, clearances (verified
     definition: Clearance not BlockedCross + Punch) and blocks (BlockedPass + outfield Save).
  b) mix-adjusted block height: sum_k w_k * height_k with fixed weights w_k = the league share of type k among
     the four types over the development seasons. A type with no action in the match (or state) is left out
     and the remaining weights are rescaled; season values pool the sums first.
  c) offside line: for every OffsideGiven event of the opponent (the player caught offside; its x is the
     attacker-frame position where the offside pass was aimed and equals the OffsidePass end point), 105 - x.
     Per team-match: count and mean; season values pool the sums.
  d) opponent receptions: the opponent's completed open-play passes (the verified pass definition - not Cross,
     ThrowIn, KeeperThrow - minus restarts: corner, free kick, goal kick; plus completed open-play crosses),
     received at 105 - end x. Mean x, share received in our defensive third (x < 35), share received more than
     5 m behind our mix-adjusted block height of that match (x < block_height_mix - 5).
  e) every measure is split by game state (the defending team's state at the event) with its components.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import context_layer as cl  # noqa: E402

OUT = cl.OUT
V11 = "context-v1.1"
L = cl.L
TYPES = ["tackles", "interceptions", "clearances", "blocks"]
TYPE_MASK = {"tackles": "m_tackles_attempted", "interceptions": "m_interceptions", "clearances": "m_clearances",
             "blocks": "m_blocks"}
RESTART_Q = {"CornerTaken", "FreekickTaken", "IndirectFreekickTaken", "GoalKick", "ThrowIn"}
BEHIND_M = 5.0
SFX = [""] + [f"_{s}" for s in cl.STATES]
NEW_COMPONENTS = ([f"n_{t}" for t in TYPES] + [f"sum_x_{t}" for t in TYPES]
                  + ["n_offsides_against", "sum_x_offsides_against",
                     "n_recv", "sum_x_recv", "n_recv_def_third", "n_recv_behind_block",
                     "opp_completed_passes", "opp_completed_restart_passes", "opp_crosses", "opp_completed_op_crosses"])
NEW_MEASURES = {
    "tackle_height_m": ("sum_x_tackles", "n_tackles"),
    "interception_height_m": ("sum_x_interceptions", "n_interceptions"),
    "clearance_height_m": ("sum_x_clearances", "n_clearances"),
    "block_action_height_m": ("sum_x_blocks", "n_blocks"),
    "block_height_mix_m": None,
    "offsides_against": ("n_offsides_against", None),
    "offside_line_m": ("sum_x_offsides_against", "n_offsides_against"),
    "recv_mean_x_m": ("sum_x_recv", "n_recv"),
    "recv_share_def_third": ("n_recv_def_third", "n_recv"),
    "recv_share_behind_block": ("n_recv_behind_block", "n_recv"),
}


# ------------------------------------------------------------------------------------------------ phases
def restart_type(p: pd.DataFrame) -> np.ndarray:
    fk = p.start_type == "free kick"
    return np.select([fk & (p.start_x >= L / 2), fk, p.start_type.isin(["corner", "throw-in", "goal kick", "penalty",
                                                                         "kick-off"])],
                     ["free kick (attacking half)", "free kick (own half)", p.start_type], "none")


def phase_label_v11(p: pd.DataFrame) -> np.ndarray:
    """p needs start_type, start_x, won_by, advance_10s_m, duration_s, n_passes."""
    rt = restart_type(p)
    set_piece = np.isin(rt, ["corner", "free kick (attacking half)", "penalty"])
    other_restart = np.isin(rt, ["throw-in", "goal kick", "free kick (own half)"])
    start = p.won_by.isin(cl.REGAIN) | other_restart                # the restart takes the place of the regain
    counter = start & (p.advance_10s_m.fillna(-1) >= cl.COUNTER_M)
    high = start & (p.start_x >= cl.FINAL_THIRD)
    settled = (p.duration_s >= cl.SETTLED_S) | (p.n_passes >= cl.SETTLED_PASSES)
    return np.select([set_piece, counter, high, settled], ["set piece", "counter", "high regain", "settled attack"],
                     "transition other")


def build_phases() -> dict:
    v1 = pd.read_parquet(OUT / "possession_phases.parquet")
    p = v1.copy()
    p["restart_type"] = restart_type(p)
    p["phase_v1_1"] = phase_label_v11(p)
    p["context_version_v1_1"] = V11
    p.to_parquet(OUT / "possession_phases_v1_1.parquet", index=False)
    rows = []
    for scope, d in [("development", p[p.season.isin(cl.DEV)]), ("2026-27", p[p.season == "2026-27"])]:
        for ver, col in (("v1", "phase"), ("v1.1", "phase_v1_1")):
            for ph, e in d.groupby(col):
                rows.append({"scope": scope, "version": ver, "phase": ph, "possessions": len(e),
                             "share_possessions": len(e) / len(d), "goals": int(e.goals.sum()),
                             "share_goals": e.goals.sum() / d.goals.sum(),
                             "xg": e.xg.sum() if scope == "development" else np.nan,
                             "share_xg": e.xg.sum() / d.xg.sum() if scope == "development" else np.nan})
    t = pd.DataFrame(rows)
    t.insert(0, "context_version", V11)
    t.to_csv(OUT / "phase_shares_v1_vs_v1_1.csv", index=False)
    moves = pd.crosstab([p.restart_type], p.phase_v1_1)
    moves.to_csv(OUT / "phase_v1_1_by_restart_type.csv")
    return {"phases": p, "table": t, "moves": moves}


# ---------------------------------------------------------------------------------------------- measures
def event_components(ev: pd.DataFrame) -> pd.DataFrame:
    """Per (match, defending team, state): counts and x sums for a) and c), and the reception components of d)
    without the behind-block count (that needs the match's mix height; see receptions())."""
    keys = ["match_id", "team_id", "state"]
    own = pd.DataFrame({"match_id": ev.match_id.values, "team_id": ev.team_id.values,
                        "state": cl.persp_state(ev.team_id, ev.home, ev.diff_home)})
    for t in TYPES:
        m = ev[TYPE_MASK[t]].values
        if np.isnan(ev.x_m.values[m]).any():
            raise ValueError(f"{t}: an event without x")
        own[f"n_{t}"] = m.astype(float)
        own[f"sum_x_{t}"] = np.where(m, ev.x_m.values, 0.0)
    a = own.groupby(keys).sum()
    opp = pd.DataFrame({"match_id": ev.match_id.values, "team_id": ev.opp.values,
                        "state": cl.persp_state(ev.opp, ev.home, ev.diff_home)})
    off = (ev.type == "OffsideGiven").values
    opp["n_offsides_against"] = off.astype(float)
    opp["sum_x_offsides_against"] = np.where(off, L - ev.x_m.values, 0.0)
    r = reception_mask(ev)
    opp["opp_completed_passes"] = ev.m_passes_completed.values.astype(float)
    opp["opp_completed_restart_passes"] = (ev.m_passes_completed & ev.q.map(lambda s: bool(s & RESTART_Q))).values.astype(float)
    opp["opp_crosses"] = ev.m_crosses.values.astype(float)
    opp["opp_completed_op_crosses"] = (ev.m_open_play_crosses & (ev.outcome == "Successful")).values.astype(float)
    rx = L - ev.end_x_m.values
    opp["n_recv"] = r.astype(float)
    opp["sum_x_recv"] = np.where(r, rx, 0.0)
    opp["n_recv_def_third"] = (r & (rx < cl.OWN_THIRD)).astype(float)
    b = opp.groupby(keys).sum()
    return a.join(b, how="outer").fillna(0.0)


def reception_mask(ev: pd.DataFrame) -> np.ndarray:
    restart = ev.q.map(lambda s: bool(s & RESTART_Q))
    passes = ev.m_passes_completed & ~restart
    crosses = ev.m_open_play_crosses & (ev.outcome == "Successful")
    m = (passes | crosses).values
    if np.isnan(ev.end_x_m.values[m]).any():
        raise ValueError("a completed pass without an end point")
    return m


def mix_weights(comp: pd.DataFrame) -> dict:
    tot = {t: float(comp[f"n_{t}"].sum()) for t in TYPES}
    s = sum(tot.values())
    return {t: tot[t] / s for t in TYPES}


def mix_height(c: pd.DataFrame, w: dict, sfx: str = "") -> pd.Series:
    num = 0.0
    den = 0.0
    for t in TYPES:
        n = c[f"n_{t}{sfx}"].astype(float)
        h = c[f"sum_x_{t}{sfx}"] / n.where(n > 0, np.nan)
        num = num + np.where(n > 0, w[t] * h.fillna(0), 0.0)
        den = den + np.where(n > 0, w[t], 0.0)
    return pd.Series(np.where(den > 0, num / np.where(den > 0, den, 1), np.nan), index=c.index)


def receptions(ev: pd.DataFrame, mix_match: pd.Series) -> pd.DataFrame:
    """Event-level opponent receptions in the defending team's frame, with the behind-block flag."""
    r = reception_mask(ev)
    e = ev[r]
    d = pd.DataFrame({"season": e.season.values, "match_id": e.match_id.values, "team_id": e.opp.values,
                      "state": cl.persp_state(e.opp, e.home, e.diff_home), "x": L - e.end_x_m.values,
                      "y": cl.W - e.end_y_m.values})
    d["block_height_mix_m_match"] = mix_match.reindex(pd.MultiIndex.from_arrays([d.match_id, d.team_id])).values
    d["behind_block"] = d.x < d.block_height_mix_m_match - BEHIND_M
    return d


def measure_values(c: pd.DataFrame, w: dict, sfx: str = "") -> pd.DataFrame:
    out = {}
    for name, spec in NEW_MEASURES.items():
        if spec is None:
            out[name + sfx] = mix_height(c, w, sfx).values
            continue
        num, den = spec
        n = c[num + sfx].astype(float)
        if den is None:
            out[name + sfx] = n.values
        else:
            d = c[den + sfx].astype(float)
            out[name + sfx] = np.where(d > 0, n / d.where(d > 0, 1), np.nan)
    return pd.DataFrame(out, index=c.index)


def build_measures(ev: pd.DataFrame, tm_v1: pd.DataFrame, weights: dict | None = None) -> dict:
    """ev: prepared events (context_layer.prepare). Returns the v1.1 table (v1 columns unchanged + new), the
    receptions, and the weights used (development-season league mix unless given)."""
    comp = event_components(ev)
    idx = pd.MultiIndex.from_tuples([(m, t, s) for m, t in zip(tm_v1.match_id, tm_v1.team_id) for s in cl.STATES],
                                    names=["match_id", "team_id", "state"])
    comp = comp.reindex(idx).fillna(0.0)
    if weights is None:
        dev = set(tm_v1[tm_v1.season.isin(cl.DEV)].match_id)
        weights = mix_weights(comp[comp.index.get_level_values("match_id").isin(dev)])
    match_tot = comp.groupby(level=["match_id", "team_id"]).sum()
    mix_match = mix_height(match_tot, weights)
    rec = receptions(ev, mix_match)
    behind = rec[rec.behind_block].groupby(["match_id", "team_id", "state"]).size()
    comp["n_recv_behind_block"] = behind.reindex(comp.index).fillna(0).astype(float).values
    wide = comp.unstack("state")
    wide.columns = [f"{c}_{s}" for c, s in wide.columns]
    for c in NEW_COMPONENTS:
        wide[c] = sum(wide[f"{c}_{s}"] for s in cl.STATES)
    vals = pd.concat([measure_values(wide, weights, s) for s in SFX], axis=1)
    new = pd.concat([vals, wide[[c + s for c in NEW_COMPONENTS for s in SFX]]], axis=1).reset_index()
    out = tm_v1.merge(new, on=["match_id", "team_id"], how="left", validate="one_to_one")
    out["context_version_v1_1"] = V11
    return {"table": out, "receptions": rec, "weights": weights}


# ------------------------------------------------------------------------------------------ verification
def verify(t: pd.DataFrame) -> pd.DataFrame:
    pm = pd.read_parquet(cl.CLEAN / "player_tables" / "player_match.parquet",
                         columns=["match_id", "team_id", "tackles_attempted", "interceptions", "clearances", "blocks",
                                  "offsides", "passes_completed", "crosses"])
    pt = pm.groupby(["match_id", "team_id"]).sum()
    x = t.set_index(["match_id", "team_id"])
    opp = pd.MultiIndex.from_arrays([t.match_id, t.opponent_id])
    checks = {
        "tackles (a)": (x.n_tackles.values, pt.tackles_attempted.reindex(x.index).values),
        "interceptions (a)": (x.n_interceptions.values, pt.interceptions.reindex(x.index).values),
        "clearances (a)": (x.n_clearances.values, pt.clearances.reindex(x.index).values),
        "blocks (a)": (x.n_blocks.values, pt.blocks.reindex(x.index).values),
        "offsides against = opponent offsides (c)": (x.n_offsides_against.values, pt.offsides.reindex(opp).values),
        "opponent completed passes (d)": (x.opp_completed_passes.values, pt.passes_completed.reindex(opp).values),
        "opponent crosses (d)": (x.opp_crosses.values, pt.crosses.reindex(opp).values),
        "receptions = completed passes - restarts + completed open-play crosses (d)":
            (x.n_recv.values, (x.opp_completed_passes - x.opp_completed_restart_passes + x.opp_completed_op_crosses).values),
        "a) counts = v1 components": (x[[f"n_{k}" for k in TYPES]].sum(axis=1).values,
                                      x[["tackles_attempted", "interceptions", "clearances", "blocks"]].sum(axis=1).values),
    }
    rows = [{"check": k, "team_matches": len(a), "mismatches": int((np.nan_to_num(a, nan=-1) != np.nan_to_num(b, nan=-1)).sum()),
             "total": float(np.nansum(a))} for k, (a, b) in checks.items()]
    v = pd.DataFrame(rows)
    v.insert(0, "context_version", V11)
    return v


def split_half(t: pd.DataFrame, names: list) -> pd.DataFrame:
    rows = []
    for s, d in t.groupby("season"):
        d = d.sort_values(["team", "date", "match_id"]).copy()
        d["k"] = d.groupby("team").cumcount()
        for name in names:
            a = d[d.k % 2 == 0].groupby("team")[name].mean()
            b = d[d.k % 2 == 1].groupby("team")[name].mean()
            j = pd.concat([a, b], axis=1, keys=["a", "b"]).dropna()
            r = j.a.corr(j.b) if len(j) > 2 else np.nan
            rows.append({"season": s, "measure": name, "teams": len(j), "split_half_r": r})
    return pd.DataFrame(rows)


def pooled_season(t: pd.DataFrame, w: dict, keys=("season", "team")) -> pd.DataFrame:
    s = t.groupby(list(keys))[NEW_COMPONENTS + ["def_actions", "def_actions_x_sum", "def_actions_def_third"]].sum()
    v = measure_values(s, w)
    v["block_height_m"] = s.def_actions_x_sum / s.def_actions
    v["block_share_own_third"] = s.def_actions_def_third / s.def_actions
    v["matches"] = t.groupby(list(keys)).size()
    return v


def offside_examples(ev: pd.DataFrame) -> pd.DataFrame:
    """Five hand-picked offsides: deepest, highest, median, a wide one and one recorded in the attacker's own half,
    with the linked OffsidePass and OffsideProvoked events."""
    g = ev[ev.type == "OffsideGiven"]
    keys = ["match_id", "period", "minute"]
    p = ev[ev.type == "OffsidePass"][keys + ["team_id", "player_name", "x_m", "y_m", "end_x_m", "end_y_m"]]
    v = ev[ev.type == "OffsideProvoked"][keys + ["team_id", "player_name", "x_m"]]
    picks = [g.x_m.idxmax(), g.x_m.idxmin(), (g.x_m - g.x_m.median()).abs().idxmin(),
             (g.y_m - 2).abs().idxmin(), g[g.x_m < L / 2].x_m.idxmax() if (g.x_m < L / 2).any() else g.index[0]]
    why = ["deepest (nearest the defending goal)", "highest line (in the attacker's own half: suspicious)", "median",
           "widest (near a touchline)", "another in the attacker's own half"]
    rows = []
    for i, w_ in zip(picks, why):
        e = g.loc[i]
        pp = p[(p.match_id == e.match_id) & (p.period == e.period) & (p.minute == e.minute) & (p.team_id == e.team_id)]
        vv = v[(v.match_id == e.match_id) & (v.period == e.period) & (v.minute == e.minute) & (v.team_id != e.team_id)]
        rows.append({"why": w_, "match_id": e.match_id, "minute": int(e.minute), "caught": e.player_name,
                     "given_x_attacker_frame": e.x_m, "given_y": e.y_m, "line_x_defending_frame": L - e.x_m,
                     "pass_by": pp.player_name.iloc[0] if len(pp) else None,
                     "pass_from_x": pp.x_m.iloc[0] if len(pp) else np.nan, "pass_end_x": pp.end_x_m.iloc[0] if len(pp) else np.nan,
                     "provoked_by": vv.player_name.iloc[0] if len(vv) else None,
                     "provoked_x_defending_frame": vv.x_m.iloc[0] if len(vv) else np.nan})
    return pd.DataFrame(rows)


def run_measures() -> dict:
    tm = pd.read_parquet(OUT / "team_match_style.parquet")
    inp = cl.load_inputs()
    ev = cl.prepare(inp["events"], inp["matches"], inp["gk"])
    res = build_measures(ev, tm)
    t = res["table"]
    t.to_parquet(OUT / "team_match_style_v1_1.parquet", index=False)
    rec = res["receptions"]
    rec.insert(0, "context_version", V11)
    rec.to_parquet(OUT / "opponent_receptions_v1_1.parquet", index=False)
    ver = verify(t)
    ver.to_csv(OUT / "verification_v1_1.csv", index=False)
    names = list(NEW_MEASURES) + ["block_height_m", "block_share_own_third"]
    rel = split_half(t, names)
    rel.to_csv(OUT / "reliability_split_half_v1_1.csv", index=False)
    ps = pooled_season(t, res["weights"])
    ps.to_csv(OUT / "team_season_block_line_v1_1.csv")
    corr = pd.DataFrame({"measure": list(NEW_MEASURES),
                         "r_team_match": [t[n].corr(t.block_height_m) for n in NEW_MEASURES],
                         "r_team_season_dev": [ps.loc[cl.DEV][n].corr(ps.loc[cl.DEV].block_height_m) for n in NEW_MEASURES],
                         "r_team_season_all": [ps[n].corr(ps.block_height_m) for n in NEW_MEASURES]})
    corr.to_csv(OUT / "correlation_with_v1_block_height.csv", index=False)
    ex = offside_examples(ev)
    ex.to_csv(OUT / "offside_coordinate_check.csv", index=False)
    (OUT / "mix_weights_v1_1.json").write_text(json.dumps({"context_version": V11, "fit_seasons": cl.DEV,
                                                          "weights": res["weights"]}, indent=1), encoding="utf-8")
    return {"verification": ver, "reliability": rel, "corr": corr, "weights": res["weights"], "examples": ex, "season": ps}


def main() -> int:
    stage = sys.argv[1] if len(sys.argv) > 1 else "all"
    pd.set_option("display.width", 250)
    if stage in ("phases", "all"):
        r = build_phases()
        print(r["table"].round(3).to_string())
        print(r["moves"].to_string())
    if stage in ("measures", "all"):
        r = run_measures()
        print(r["verification"].to_string())
        print(json.dumps(r["weights"], indent=1))
        print(r["reliability"].pivot(index="measure", columns="season", values="split_half_r").round(2).to_string())
        print(r["corr"].round(2).to_string())
        print(r["examples"].round(2).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
