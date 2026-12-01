"""Positions v2 (written alongside v1; v1 outputs and its pre-registration are untouched). Outputs: data/positions_v2/.

    python src/positions_v2.py groups       FWL/FWR -> W; >= 50% of minutes in the group, else top group + hybrid flag
    python src/positions_v2.py counts       v1 player-match counts (read only) + the new v2 count columns
    python src/positions_v2.py metrics      v2 catalogue: v1 metrics + new entries (per 90 and possession-adjusted), peer pct
    python src/positions_v2.py reliability  raw split-half r with a 90% player bootstrap; Spearman-Brown only when r > 0
    python src/positions_v2.py templates    panels with block quotas -> config/position_templates_v2.json
    python src/positions_v2.py gk           goals prevented with 90% match-bootstrap intervals per goalkeeper-season
    python src/positions_v2.py prereg       config/position_models_v2_preregistration.json (BEFORE fitting; commit alone)
    python src/positions_v2.py cv           5-fold CV of the v2 models and the keep decision
    python src/positions_v2.py test         FRESH-data test gate: refuses until >= 50 matches from 2026-27 round 11+ exist
    python src/positions_v2.py settings     settings and output hashes

Data: 2024-25, 2025-26 and 2026-27 rounds 1-10 only. Players by player_id.
"""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import positions as v1  # noqa: E402  (v1 functions are reused read-only; v1 files are never written)

OUT = ROOT / "data" / "positions_v2"
CFG = ROOT / "config" / "position_models_v2_preregistration.json"
TEMPLATES = ROOT / "config" / "position_templates_v2.json"
DEV, TEST = v1.DEV, v1.TEST
GROUP_OF = {**v1.GROUP_OF, "FWL": "W", "FWR": "W"}
GROUPS = v1.GROUPS
MIN_PEER, REL_MIN, REL_FLOOR, REDUNDANT = 900, 1800, 0.4, 0.85
N_BOOT_REL, SEED_REL = 1000, 20311
N_BOOT_GK, SEED_GK = 1000, 20312
log = v1.log


def save_json(name, obj):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(json.dumps(obj, indent=1, ensure_ascii=False, default=v1._d), encoding="utf-8")


# ------------------------------------------------------------------------------------------------ 1. groups
def stage_groups():
    pm = v1.player_matches()
    pm["group"] = pm.position.map(GROUP_OF)
    k = ["season", "player_id", "team_id"]
    gm = pm.dropna(subset=["group"]).groupby(k + ["group"]).minutes.sum().reset_index()
    tot = gm.groupby(k).minutes.sum().rename("group_total")
    gm = gm.merge(tot.reset_index(), on=k)
    gm["share"] = gm.minutes / gm.group_total
    gm = gm.sort_values(["share", "minutes"])
    top = gm.groupby(k).last().reset_index()[k + ["group", "share"]]
    second = gm.groupby(k).nth(-2).reset_index()[k + ["group", "share"]].rename(columns={"group": "second_group", "share": "second_share"}) \
        if len(gm) else pd.DataFrame(columns=k + ["second_group", "second_share"])
    u = pm.groupby(k).agg(player_name=("player_name", "last"), team=("team", "last"), minutes=("minutes", "sum"),
                          matches=("match_id", "nunique")).reset_index()
    u = u.merge(top, on=k, how="left").merge(second, on=k, how="left")
    u["hybrid"] = u.share < 0.5
    u.loc[~u.hybrid, ["second_group", "second_share"]] = [None, np.nan]
    smb = pd.read_parquet(ROOT / "data" / "roles" / "season_memberships.parquet", columns=k + ["role"])
    u = u.merge(smb.rename(columns={"role": "roles_v1_role"}), on=k, how="left")
    u["peer"] = u.minutes >= MIN_PEER
    u["label"] = np.where(u.season == TEST, "2026-27 rounds 1-10", "development")
    old = pd.read_parquet(v1.OUT / "units.parquet")[k + ["group"]].rename(columns={"group": "group_v1"})
    u = u.merge(old, on=k, how="left")
    u.to_parquet(OUT / "units.parquet", index=False)
    sizes = u[u.peer].groupby(["season", "group"]).size().unstack(0).reindex(GROUPS).fillna(0).astype(int)
    moved = u[u.peer & (u.group != u.group_v1)][["season", "player_id", "player_name", "team", "group_v1", "group", "share", "hybrid"]]
    hyb = u[u.peer & u.hybrid][["season", "player_id", "player_name", "team", "group", "share", "second_group", "second_share"]]
    save_json("groups.json", {"sizes": sizes.to_dict(), "moved_from_v1": moved.to_dict("records"), "hybrids": hyb.to_dict("records"),
                              "rule": "group = the group with most minutes (listed positions; FWL/FWR -> W); hybrid if that group "
                                      "holds < 50% of his minutes (both groups shown)"})
    log("sizes:\n" + sizes.to_string() + f"\nmoved {len(moved)}; hybrids {len(hyb)}")


# ------------------------------------------------------------------------------------------------ 3. counts
def stage_counts():
    t0 = time.time()
    C = pd.read_parquet(v1.OUT / "player_match_counts.parquet")
    ev = v1.load_events()
    K = ["match_id", "player_id"]
    T, X, Y = ev.type, ev.x_m, ev.y_m
    q = ev.qualifiers
    own_box = v1.in_box(X, Y, v1.OWN_BOX)
    add = {}
    add["interceptions_own_half"] = ev[(T == "Interception") & (X < 52.5)].groupby(K).size()
    add["clearances_own_box"] = ev[(T == "Clearance") & own_box].groupby(K).size()
    blk = (T == "Save") & v1.has_q(q, "OutfielderBlock")
    dmask = T.isin(["Tackle", "Interception", "Clearance", "BallRecovery"]) | blk
    add["def_actions_own_box"] = ev[dmask & own_box].groupby(K).size()
    # set-piece attacking: non-penalty xG from corners and other set pieces
    xs = pd.read_parquet(ROOT / "data" / "model" / "xg_shots.parquet", columns=["event_uid", "match_id", "player_id", "situation", "is_penalty"])
    xp = pd.read_parquet(ROOT / "data" / "model" / "xg_v1.2" / "xg_shot_predictions.parquet", columns=["event_uid", "xg"])
    sp = xs.merge(xp, on="event_uid")
    sp = sp[sp.situation.isin(["corner", "other set piece"]) & ~sp.is_penalty]
    add["set_piece_npxg"] = sp.groupby(K).xg.sum()
    add["set_piece_shots"] = sp.groupby(K).size()
    av = pd.read_parquet(ROOT / "data" / "model" / "pv_v1_1" / "action_values.parquet",
                         columns=["match_id", "player_id", "type", "rating_value"])
    add["ball_winning_value"] = av[av.type.isin(["tackle", "interception", "ball_recovery"])].groupby(K).rating_value.sum()
    for k_, s_ in add.items():
        s_ = s_.rename(k_)
        s_.index = s_.index.set_names(K)
        C = C.merge(s_.reset_index(), on=K, how="left")
        C[k_] = C[k_].fillna(0.0)
    C.to_parquet(OUT / "player_match_counts.parquet", index=False)
    log(f"v2 counts: {len(C)} rows; added {list(add)} ({time.time() - t0:.0f}s)")


# ------------------------------------------------------------------------------------------------ catalogue
def _w(groups):
    return [("W" if g == "W" else g) for g in groups]


NEW = [
    ("interceptions_own_half_p90", "Interceptions in own half per 90", "defending", "interceptions_own_half", "90", 1, "good", ["CB", "FB", "DM/CM"]),
    ("interceptions_own_half_padj", "Interceptions in own half per 1,000 opponent touches", "defending", "interceptions_own_half", "opp", 1000, "good", ["CB", "FB", "DM/CM"]),
    ("clearances_own_box_p90", "Clearances in own box per 90", "defending", "clearances_own_box", "90", 1, "neutral", ["CB", "FB"]),
    ("clearances_own_box_padj", "Clearances in own box per 1,000 opponent touches", "defending", "clearances_own_box", "opp", 1000, "neutral", ["CB", "FB"]),
    ("recoveries_own_padj", "Recoveries in own third per 1,000 opponent touches", "defending", "recoveries_own", "opp", 1000, "neutral", ["CB", "FB", "DM/CM"]),
    ("def_actions_own_box_p90", "Defensive actions in own box per 90", "defending", "def_actions_own_box", "90", 1, "neutral", ["CB", "FB"]),
    ("def_actions_own_box_padj", "Defensive actions in own box per 1,000 opponent touches", "defending", "def_actions_own_box", "opp", 1000, "neutral", ["CB", "FB"]),
    ("dribbled_past_per_takeon", "Dribbled past per take-on faced (%)", "defending", "challenges_lost", "ground_duels", 100, "bad", ["CB", "FB", "DM/CM"]),
    ("dribbled_past_padj", "Dribbled past per 1,000 opponent touches", "defending", "challenges_lost", "opp", 1000, "bad", ["CB", "FB", "DM/CM"]),
    ("aerials_own_box_won_p90", "Aerials won in own box per 90", "defending", "aerials_own_box_won", "90", 1, "good", ["CB", "FB"]),
    ("aerials_own_box_won_padj", "Aerials won in own box per 1,000 opponent touches", "defending", "aerials_own_box_won", "opp", 1000, "good", ["CB"]),
    ("ball_winning_value_p90", "Ball-winning value per 90 (pv-v1.1: tackles, interceptions, recoveries)", "defending", "ball_winning_value", "90", 1, "good", ["CB", "FB", "DM/CM", "AM", "W", "ST"]),
    ("ball_winning_value_padj", "Ball-winning value per 1,000 opponent touches", "defending", "ball_winning_value", "opp", 1000, "good", ["CB", "FB", "DM/CM"]),
    ("high_regains_padj", "High regains per 1,000 opponent touches", "defending", "high_regains", "opp", 1000, "good", ["AM", "W", "ST", "DM/CM"]),
    ("set_piece_npxg_p90", "Set-piece xG per 90 (corners and other set pieces)", "attack", "set_piece_npxg", "90", 1, "good", ["CB", "ST"]),
    ("gk_claims_punches_p90", "Crosses claimed or punched per 90", "goalkeeping", "gk_claims+gk_punches", "90", 1, "good", ["GK"]),
    ("set_piece_shots_p90", "Set-piece shots per 90", "attack", "set_piece_shots", "90", 1, "good", ["CB", "ST"]),
]
CATALOGUE = {}
for k, c in v1.CATALOGUE.items():
    c2 = dict(c)
    c2["groups"] = sorted(set(c["groups"]) | ({"W"} if "ST" in c["groups"] and k in ("high_regains_p90", "recoveries_final_p90") else set()))
    CATALOGUE[k] = c2
CATALOGUE["high_regains_p90"]["groups"] = sorted(set(CATALOGUE["high_regains_p90"]["groups"]) | {"AM", "W", "ST"})
CATALOGUE["recoveries_final_p90"]["groups"] = sorted(set(CATALOGUE["recoveries_final_p90"]["groups"]) | {"AM", "W", "ST"})
for c in NEW:
    CATALOGUE[c[0]] = dict(zip(("key", "label", "category", "num", "den", "scale", "direction", "groups"), c))
MIN_DEN = {**v1.MIN_DEN, "dribbled_past_per_takeon": 10}


def compute(S: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=S.index)
    for k, c in CATALOGUE.items():
        num = v1._expr(S, c["num"])
        if c["den"] == "90":
            v = num / S.minutes.where(S.minutes > 0) * 90
        elif c["den"] == "opp":
            v = num / S.opp_touches.where(S.opp_touches > 0) * c["scale"]
        else:
            den = v1._expr(S, c["den"])
            v = num / den.where(den >= MIN_DEN.get(k, 1)) * c["scale"]
        out[k] = v
    return out


META = ["season", "player_id", "team_id", "match_id", "minute_on", "minute_off", "position", "group", "opp_id", "date", "half"]


def stage_metrics():
    C = pd.read_parquet(OUT / "player_match_counts.parquet")
    U = pd.read_parquet(OUT / "units.parquet")
    k = ["season", "player_id", "team_id"]
    num = [c for c in C.columns if c not in META]
    S = C.groupby(k)[num].sum()
    T = U.merge(compute(S).reset_index(), on=k, how="left")
    for key in CATALOGUE:
        T[f"{key}_pct"] = np.nan
        for _, idx in T[T.peer].groupby(["season", "group"]).groups.items():
            T.loc[idx, f"{key}_pct"] = T.loc[idx, key].rank(pct=True) * 100
    T.to_parquet(OUT / "player_season_metrics.parquet", index=False)
    S.reset_index().to_parquet(OUT / "player_season_counts.parquet", index=False)
    save_json("catalogue.json", {"metrics": CATALOGUE, "min_denominators": MIN_DEN,
                                 "new_in_v2": [c[0] for c in NEW],
                                 "note": "take-ons faced = ground take-on duels (tackles against a take-on + times dribbled past)"})
    log(f"v2 metrics: {len(T)} units x {len(CATALOGUE)} metrics")


# ------------------------------------------------------------------------------------------------ 2. reliability
def rel_label(r, sb):
    if r is None or np.isnan(r) or r <= 0:
        return "low"
    return "reliable" if sb >= 0.7 else "moderate" if sb >= 0.4 else "low"


def halves():
    C = pd.read_parquet(OUT / "player_match_counts.parquet")
    k = ["season", "player_id", "team_id"]
    C = C[C.season.isin(DEV)].sort_values(k + ["date", "match_id"])
    C["half"] = C.groupby(k).cumcount() % 2
    num = [c for c in C.columns if c not in META]
    return compute(C.groupby(k + ["half"])[num].sum()).reset_index()


def stage_reliability():
    V = halves()
    U = pd.read_parquet(OUT / "units.parquet")
    k = ["season", "player_id", "team_id"]
    u = U[U.season.isin(DEV) & (U.minutes >= REL_MIN)][k + ["group"]]
    rng = np.random.default_rng(SEED_REL)
    rows = []
    a0, b0 = V[V.half == 0].set_index(k), V[V.half == 1].set_index(k)
    for g in GROUPS:
        ug = u[u.group == g].set_index(k).index
        for key in CATALOGUE:
            ab = pd.DataFrame({"a": a0[key].reindex(ug), "b": b0[key].reindex(ug)}).dropna()
            n = len(ab)
            if n < 10 or ab.a.std() == 0 or ab.b.std() == 0:
                rows.append({"metric": key, "group": g, "n": n, "r": None, "r_lo90": None, "r_hi90": None, "reliability": None,
                             "label": "low", "note": "not estimable (n < 10 or no variation)"})
                continue
            a, b = ab.a.values, ab.b.values
            r = float(np.corrcoef(a, b)[0, 1])
            bs = []
            for _ in range(N_BOOT_REL):
                i = rng.integers(0, n, n)
                if np.std(a[i]) > 0 and np.std(b[i]) > 0:
                    bs.append(np.corrcoef(a[i], b[i])[0, 1])
            sb = 2 * r / (1 + r) if r > 0 else None
            rows.append({"metric": key, "group": g, "n": n, "r": r, "r_lo90": float(np.percentile(bs, 5)),
                         "r_hi90": float(np.percentile(bs, 95)), "reliability": sb, "label": rel_label(r, sb if sb else 0),
                         "note": None if r > 0 else "r <= 0: no Spearman-Brown correction; labelled low"})
    R = pd.DataFrame(rows)
    R.to_csv(OUT / "reliability.csv", index=False, encoding="utf-8")
    old = pd.read_csv(v1.OUT / "reliability.csv")[["metric", "group", "reliability", "label"]].rename(
        columns={"reliability": "reliability_v1", "label": "label_v1"})
    cmp_ = R.merge(old, on=["metric", "group"], how="left")
    cmp_.to_csv(OUT / "reliability_v1_vs_v2.csv", index=False, encoding="utf-8")
    log(f"reliability cells {len(R)}; labels {R.label.value_counts().to_dict()}")


# ------------------------------------------------------------------------------------------------ 4. panels with quotas
B = lambda name, quota, cands, must=None: {"block": name, "quota": quota, "candidates": cands, "must_try": must or []}  # noqa: E731
BLOCKS = {
    "CB": [B("Defending", 7, ["aerial_above_exp_per_duel", "aerial_win_pct", "interceptions_p90", "clearances_p90", "shots_blocked_p90",
                              "tackles_won_p90", "dribbled_past_per_takeon", "interceptions_own_half_p90", "interceptions_padj",
                              "clearances_own_box_p90", "def_actions_own_box_p90", "aerials_own_box_won_p90", "aerials_won_p90",
                              "aerial_above_exp_p90", "ball_winning_value_p90", "recoveries_p90", "recoveries_own_p90", "xg_blocked_p90",
                              "tackle_success", "dribbled_past_p90", "threat_removed_p90", "clearances_padj", "tackles_won_padj"],
             ["aerial_above_exp_per_duel", "aerial_win_pct", "interceptions_p90", "clearances_p90", "shots_blocked_p90",
              "tackles_won_p90", "dribbled_past_per_takeon"]),
           B("Progression", 3, ["prog_passes_p90", "passes_final_third_p90", "prog_carries_p90", "pcoe_per100", "pcoe_long_per100",
                                "pv_passing_p90"]),
           B("Attacking set pieces", 1, ["aerials_opp_box_won_p90", "set_piece_npxg_p90", "set_piece_shots_p90"])],
    "FB": [B("Defending", 5, ["tackles_won_p90", "interceptions_p90", "recoveries_p90", "dribbled_past_per_takeon", "ground_above_exp_p90",
                              "aerials_won_p90", "aerial_win_pct", "clearances_p90", "interceptions_own_half_p90", "ball_winning_value_p90",
                              "dribbled_past_p90", "shots_blocked_p90", "tackle_success", "def_actions_own_box_p90", "recoveries_padj"]),
           B("Progression", 4, ["prog_carries_p90", "prog_passes_p90", "passes_final_third_p90", "pv_carrying_p90", "pv_passing_p90",
                                "pcoe_per100"]),
           B("Creation", 3, ["xa_p90", "sca_p90", "key_passes_p90", "passes_into_box_p90", "crosses_p90", "box_touches_p90"])],
    "DM/CM": [B("Defending", 5, ["recoveries_p90", "tackles_won_p90", "interceptions_p90", "ball_winning_value_p90", "dribbled_past_per_takeon",
                                 "aerials_won_p90", "recoveries_padj", "interceptions_own_half_p90", "high_regains_p90", "recoveries_mid_p90",
                                 "tackle_success", "fouls_p90", "dribbled_past_p90", "shots_blocked_p90"]),
              B("Progression and retention", 5, ["prog_passes_p90", "pcoe_per100", "passes_final_third_p90", "prog_carries_p90",
                                                 "pv_passing_p90", "pv_carrying_p90", "turnovers_p90", "pcoe_long_per100"]),
              B("Creation", 2, ["sca_p90", "xa_p90", "passes_into_box_p90", "key_passes_p90"])],
    "AM": [B("Creation", 5, ["xa_p90", "sca_p90", "key_passes_p90", "passes_into_box_p90", "passes_final_third_p90"]),
           B("Attacking", 3, ["npxg_p90", "np_shots_p90", "box_touches_p90", "xg_per_shot", "pv_shooting_p90", "goals_minus_xg_p90"]),
           B("Progression", 2, ["prog_carries_p90", "prog_passes_p90", "pv_carrying_p90", "take_ons_p90", "pcoe_per100"]),
           B("Defending", 2, ["high_regains_p90", "recoveries_final_p90", "high_regains_padj", "ball_winning_value_p90"],
             ["high_regains_p90", "recoveries_final_p90"])],
    "W": [B("Creation", 4, ["xa_p90", "sca_p90", "key_passes_p90", "passes_into_box_p90", "crosses_p90"]),
          B("Attacking", 4, ["npxg_p90", "np_shots_p90", "box_touches_p90", "xg_per_shot", "take_ons_p90", "take_on_success",
                             "pv_dribbling_p90", "pv_shooting_p90", "goals_minus_xg_p90"]),
          B("Progression", 2, ["prog_carries_p90", "pv_carrying_p90", "prog_passes_p90", "pcoe_per100"]),
          B("Defending", 2, ["high_regains_p90", "recoveries_final_p90", "high_regains_padj", "ball_winning_value_p90", "tackles_won_p90"])],
    "ST": [B("Attacking", 6, ["npxg_p90", "np_shots_p90", "xg_per_shot", "box_touches_p90", "pv_shooting_p90", "goals_minus_xg_p90",
                              "take_ons_p90", "take_on_success"]),
           B("Aerial", 2, ["aerials_opp_box_won_p90", "aerials_won_p90", "aerial_win_pct", "aerial_above_exp_per_duel", "aerial_above_exp_p90"]),
           B("Link-up", 2, ["sca_p90", "key_passes_p90", "xa_p90", "pcoe_per100", "passes_into_box_p90"]),
           B("Pressing", 1, ["high_regains_p90", "recoveries_final_p90", "high_regains_padj"])],
    "GK": [B("Shot-stopping", 3, ["gk_goals_prevented_p90", "gk_goals_prevented_per_sot", "gk_save_pct_vs_exp"],
             ["gk_goals_prevented_p90", "gk_goals_prevented_per_sot", "gk_save_pct_vs_exp"]),
           B("Box control", 2, ["gk_cross_claim_rate", "gk_claims_punches_p90", "errors_shot_p90"]),
           B("Sweeping", 1, ["gk_sweeper_outside_p90"]),
           B("Distribution", 3, ["gk_long_pcoe_per100", "gk_launch_share", "gk_prog_passes_p90", "pcoe_per100", "passes_final_third_p90"])],
}
NOTES = {("GK", "Shot-stopping"): "save % minus expected save % equals goals prevented per 100 shots on target faced (same "
                                   "numbers: (PSxG - goals) / shots on target), and its split-half r is <= 0, so it is not shown twice"}
ALWAYS_SHOW = {"GK": ["gk_goals_prevented_p90", "gk_goals_prevented_per_sot"]}     # shown with intervals even if unreliable
FIRST_BLOCK = {"CB": "Defending", "FB": "Defending", "DM/CM": "Defending", "ST": "Attacking", "W": "Attacking", "AM": "Attacking",
               "GK": "Shot-stopping"}


def stage_templates():
    R = pd.read_csv(OUT / "reliability.csv")
    rel = {(r.metric, r.group): r for r in R.itertuples()}
    T = pd.read_parquet(OUT / "player_season_metrics.parquet")
    out = {"rule": f"per block, candidates in order (must-try first, then by corrected reliability); a metric enters only if its "
                   f"corrected split-half reliability is >= {REL_FLOOR} (r > 0) and |correlation| with every metric already chosen in "
                   f"the panel is <= {REDUNDANT} (development player-seasons of the group, >= {MIN_PEER} minutes); blocks that cannot "
                   "fill their quota say so. GK goals prevented (per 90 and per 100 shots on target) is ALWAYS shown, with a 90% "
                   "interval and the label 'noisy over one season'.", "groups": {}}
    for g in GROUPS:
        P = T[T.season.isin(DEV) & (T.group == g) & T.peer]
        chosen, blocks = [], []
        order = sorted(BLOCKS[g], key=lambda b: b["block"] != FIRST_BLOCK[g])
        for b in order:
            picks, skipped = [], []
            cands = list(dict.fromkeys(b["must_try"] + sorted([c for c in b["candidates"] if c not in b["must_try"]],
                                                              key=lambda c: -(rel[(c, g)].reliability if (c, g) in rel and
                                                                              rel[(c, g)].reliability == rel[(c, g)].reliability and
                                                                              rel[(c, g)].reliability is not None else -9))))
            for c in cands:
                if len(picks) >= b["quota"]:
                    break
                r = rel.get((c, g))
                sb = None if r is None or r.reliability != r.reliability else r.reliability
                always = c in ALWAYS_SHOW.get(g, [])
                if not always and (sb is None or sb < REL_FLOOR):
                    skipped.append({"metric": c, "why": f"reliability {('n/a' if sb is None else f'{sb:.2f}')} < {REL_FLOOR}"})
                    continue
                red = [o for o in chosen if P[[c, o]].dropna().shape[0] > 10 and abs(P[c].corr(P[o])) > REDUNDANT]
                if red and not always:
                    skipped.append({"metric": c, "why": f"|r| > {REDUNDANT} with {red[0]} ({P[c].corr(P[red[0]]):.2f})"})
                    continue
                picks.append({"metric": c, "label": CATALOGUE[c]["label"], "direction": CATALOGUE[c]["direction"],
                              "reliability": sb, "r": None if r is None else r.r, "r_lo90": None if r is None else r.r_lo90,
                              "r_hi90": None if r is None else r.r_hi90, "n": None if r is None else int(r.n),
                              "reliability_label": "low" if r is None else r.label,
                              "always_shown": always,
                              "note": "noisy over one season (shown with a 90% interval)" if always else None,
                              "reason": ("always shown (shot-stopping)" if always else
                                         f"{'must-try; ' if c in b['must_try'] else ''}reliability {sb:.2f}, not redundant")})
                chosen.append(c)
            blocks.append({"block": b["block"], "quota": b["quota"], "chosen": picks, "skipped": skipped,
                           "unfilled": None if len(picks) >= b["quota"] else
                           f"only {len(picks)} of {b['quota']}: no other candidate passes the reliability and redundancy rules",
                           "note": NOTES.get((g, b["block"]))})
        out["groups"][g] = {"blocks": blocks, "first_block": FIRST_BLOCK[g]}
    TEMPLATES.write_text(json.dumps(out, indent=1, ensure_ascii=False, default=v1._d) + "\n", encoding="utf-8", newline="\n")
    for g, v in out["groups"].items():
        log(g + ": " + " | ".join(f"{b['block']} ({len(b['chosen'])}/{b['quota']}): " + ", ".join(p["metric"] for p in b["chosen"])
                                  for b in v["blocks"]))


# ------------------------------------------------------------------------------------------------ GK intervals
def stage_gk():
    C = pd.read_parquet(OUT / "player_match_counts.parquet")
    U = pd.read_parquet(OUT / "units.parquet")
    k = ["season", "player_id", "team_id"]
    gk = U[(U.group == "GK") & U.peer][k]
    rng = np.random.default_rng(SEED_GK)
    rows = []
    for u in gk.itertuples(index=False):
        m = C[(C.season == u.season) & (C.player_id == u.player_id) & (C.team_id == u.team_id)]
        gp = (m.gk_psxg - m.gk_goals_conceded).values
        mins, sot = m.minutes.values, m.gk_sot_faced.values
        i = rng.integers(0, len(m), size=(N_BOOT_GK, len(m)))
        p90 = gp[i].sum(1) / mins[i].sum(1) * 90
        psot = gp[i].sum(1) / np.maximum(sot[i].sum(1), 1) * 100
        rows.append({"season": u.season, "player_id": int(u.player_id), "team_id": int(u.team_id),
                     "goals_prevented": float(gp.sum()), "goals_prevented_p90": float(gp.sum() / mins.sum() * 90),
                     "gp_p90_lo90": float(np.percentile(p90, 5)), "gp_p90_hi90": float(np.percentile(p90, 95)),
                     "goals_prevented_per100_sot": float(gp.sum() / max(sot.sum(), 1) * 100),
                     "gp_sot_lo90": float(np.percentile(psot, 5)), "gp_sot_hi90": float(np.percentile(psot, 95)),
                     "sot_faced": int(sot.sum()), "matches": int(len(m))})
    G = pd.DataFrame(rows)
    G.to_parquet(OUT / "gk_goals_prevented_intervals.parquet", index=False)
    log(f"GK intervals: {len(G)} goalkeeper-seasons; median 90% width per 90 "
        f"{(G.gp_p90_hi90 - G.gp_p90_lo90).median():.3f}")


# ------------------------------------------------------------------------------------------------ 5. pre-registration
HGB = dict(v1.HGB)
SEED_SIDE, SEED_INNER = 20321, 20322
FRESH_MIN_ROUND, FRESH_MIN_MATCHES = 11, 50


def registration() -> dict:
    return {
        "name": "position models v2: aerial xDuel (pair rows), ground xDuel, PSxG, all isotonic-calibrated",
        "written": "2026-11-30", "status": "written BEFORE any v2 model was fitted; v1 and its registration are unchanged",
        "why": "v1 models beat their baselines on log loss in every fold but failed the ECE tolerance (data/positions/cv_results.json); "
               "v2 adds calibration and removes the double counting of aerial pairs",
        "data": {"cv": f"5 match-grouped folds of {DEV} (xg_model.make_folds, seed {v1.FOLD_SEED})",
                 "test": "FRESH data only: 2026-27 matches from round 11 onwards, once at least 50 such matches are saved; 2026-27 "
                         "rounds 1-10 were already used to score the v1 models and are never used to test v2"},
        "aerial_xDuel_v2": {"unit": "one row per aerial duel PAIR; the side is chosen at random with seed "
                                    f"{SEED_SIDE} (numpy default_rng, one uniform draw per pair in (match_id, event_id) order of the "
                                    "lower event id); the other player's probability is 1 - p",
                            "features": "as v1, for the chosen side (x, y, duel type, game state, home, opponent prior win rate)",
                            "baseline": "as v1 (type x 18-zone win rate), on the same pair rows"},
        "ground_xDuel_v2": {"unit": "as v1 (take-on duels from the defender's side)", "features": "as v1", "baseline": "as v1"},
        "PSxG_v2": {"unit": "as v1 (shots on target)", "features": "as v1", "baseline": "as v1 (logistic on logit xG)"},
        "model_class": {"estimator": "HistGradientBoostingClassifier", "params": HGB},
        "calibration": f"isotonic regression (sklearn IsotonicRegression, out_of_bounds='clip') fitted on INNER out-of-fold "
                       f"predictions within each training fold only: the training fold is split into 5 inner match-grouped folds "
                       f"(make_folds, seed {SEED_INNER}); the model is refitted on the inner training parts, the isotonic map is "
                       "fitted on the inner held-out predictions, and the final model (fitted on the whole training fold) is "
                       "passed through that map; nothing from the outer held-out fold is used",
        "keep_rule": f"as v1: lower log loss than the baseline in ALL 5 folds AND pooled out-of-fold ECE (10 bins) <= baseline ECE + "
                     f"{v1.ECE_TOL}",
        "after_cv": "a kept model is labelled 'CV-validated, test pending' until the fresh-data test runs; baselines stay the default "
                    "in panels until then",
        "test_gate": f"refuses unless >= {FRESH_MIN_MATCHES} saved matches from 2026-27 round >= {FRESH_MIN_ROUND} exist; scored once "
                     "(data/positions_v2/test_scored.json)",
        "seeds": {"folds": v1.FOLD_SEED, "side": SEED_SIDE, "inner_folds": SEED_INNER, "hgb": HGB["random_state"]}}


def canon(o) -> bytes:
    return json.dumps(o, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def stage_prereg():
    if CFG.exists():
        raise SystemExit(f"{CFG} exists; never overwritten")
    reg = registration()
    body = {"registration": reg, "settings_sha256": hashlib.sha256(canon(reg)).hexdigest()}
    CFG.write_text(json.dumps(body, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    log(f"written {CFG}; sha256 {body['settings_sha256']}")


def verify_prereg() -> str:
    body = json.loads(CFG.read_text(encoding="utf-8"))
    h = hashlib.sha256(canon(body["registration"])).hexdigest()
    if h != body["settings_sha256"] or body["registration"] != registration():
        raise ValueError("v2 registration changed after it was written")
    return h


def fresh_gate(n_fresh_matches: int, max_round: int | None) -> None:
    if max_round is None or max_round < FRESH_MIN_ROUND or n_fresh_matches < FRESH_MIN_MATCHES:
        raise RuntimeError(f"v2 test refused: {n_fresh_matches} saved matches from 2026-27 round >= {FRESH_MIN_ROUND} "
                           f"(needs {FRESH_MIN_MATCHES}); data reach round {max_round}")


def stage_test():
    import roles as rl
    verify_prereg()
    fresh_gate(0, rl.MAX_ROUND_2026)


# ------------------------------------------------------------------------------------------------ v2 models
def aerial_pairs() -> pd.DataFrame:
    A = pd.read_parquet(v1.OUT / "duels_aerial.parquet")
    ev = pd.read_parquet(ROOT / "data" / "clean" / "events_all.parquet", columns=["event_uid", "match_id", "event_id", "team_event_id"])
    A = A.merge(ev[["event_uid", "team_event_id"]], on="event_uid", how="left")
    # pair key: the two rows of one duel are linked through OppositeRelatedEvent; equivalently (match, unordered event_uid pair)
    o = pd.read_parquet(ROOT / "data" / "clean" / "events_all.parquet", columns=["event_uid", "match_id", "team_id", "type", "qualifiers"])
    o = o[o.type == "Aerial"].copy()
    o["rel"] = o.qualifiers.str.extract(r'"OppositeRelatedEvent", "value": "(\d+)"')[0].astype(float)
    te = ev.set_index("event_uid").team_event_id
    o["te"] = o.event_uid.map(te)
    ref = o[["match_id", "te", "team_id", "event_uid"]].rename(columns={"te": "rel", "team_id": "rt", "event_uid": "partner"})
    j = o.merge(ref, on=["match_id", "rel"], how="left")
    j = j[j.rt != j.team_id].drop_duplicates("event_uid")
    partner = j.set_index("event_uid").partner
    A["partner"] = A.event_uid.map(partner)
    A = A.dropna(subset=["partner"])
    A["pair"] = np.where(A.event_uid < A.partner, A.event_uid + "|" + A.partner, A.partner + "|" + A.event_uid)
    pairs = A.groupby("pair").event_uid.apply(sorted).reset_index()
    pairs = pairs[pairs.event_uid.str.len() == 2].sort_values("pair").reset_index(drop=True)
    rng = np.random.default_rng(SEED_SIDE)
    pick = rng.random(len(pairs)) < 0.5
    chosen = [e[1] if p else e[0] for e, p in zip(pairs.event_uid, pick)]
    R = A[A.event_uid.isin(set(chosen))].copy()
    R["partner_uid"] = R.partner
    return R.reset_index(drop=True)


class Calibrated:
    """HGB + isotonic map fitted on inner out-of-fold predictions of the training data only."""

    def __init__(self, base_factory):
        self.base_factory = base_factory

    def fit(self, d):
        import xg_model
        from sklearn.isotonic import IsotonicRegression
        folds = xg_model.make_folds(d.match_id, k=5, seed=SEED_INNER)
        f = d.match_id.map(folds).values
        inner = np.full(len(d), np.nan)
        for k in range(5):
            tr, te = f != k, f == k
            inner[te] = self.base_factory().fit(d[tr]).predict(d[te])
        self.iso = IsotonicRegression(out_of_bounds="clip", y_min=1e-4, y_max=1 - 1e-4).fit(inner, d.y.values)
        self.m = self.base_factory().fit(d)
        return self

    def predict(self, d):
        return self.iso.predict(self.m.predict(d))


MODELS = {
    "xDuel_aerial_v2": {"data": aerial_pairs,
                        "model": lambda: Calibrated(lambda: v1.HGBModel(["x_m", "y_m", "gs", "home", "opp_prior"], ["dtype"])),
                        "baseline": lambda: v1.RateBaseline(True)},
    "xDuel_ground_v2": {"data": lambda: pd.read_parquet(v1.OUT / "duels_ground.parquet"),
                        "model": lambda: Calibrated(lambda: v1.HGBModel(["x_m", "y_m", "gs", "home", "opp_prior"], ["dtype"])),
                        "baseline": lambda: v1.RateBaseline(False)},
    "PSxG_v2": {"data": lambda: pd.read_parquet(v1.OUT / "shots_on_target.parquet"),
                "model": lambda: Calibrated(lambda: v1.HGBModel(["xg", "goal_mouth_y", "goal_mouth_z"], ["body_part", "situation"])),
                "baseline": lambda: v1.LogitXG()},
}


def stage_cv():
    import xg_model
    h = verify_prereg()
    res = {}
    for name, spec in MODELS.items():
        t0 = time.time()
        d = spec["data"]()
        d = d[d.season.isin(DEV)].reset_index(drop=True)
        folds = xg_model.make_folds(d.match_id, k=5, seed=v1.FOLD_SEED)
        f = d.match_id.map(folds).values
        om, ob, rows = np.full(len(d), np.nan), np.full(len(d), np.nan), []
        for k in range(5):
            tr, te = f != k, f == k
            om[te] = spec["model"]().fit(d[tr]).predict(d[te])
            ob[te] = spec["baseline"]().fit(d[tr]).predict(d[te])
            rows.append({"fold": k, "n": int(te.sum()), "logloss_model": v1.logloss(d.y.values[te], om[te]),
                         "logloss_baseline": v1.logloss(d.y.values[te], ob[te])})
        y = d.y.values
        em, eb = xg_model.ece(y, om), xg_model.ece(y, ob)
        beats = all(r["logloss_model"] < r["logloss_baseline"] for r in rows)
        keep = bool(beats and em <= eb + v1.ECE_TOL)
        res[name] = {"n": int(len(d)), "base_rate": float(y.mean()), "folds": rows,
                     "pooled": {"logloss_model": v1.logloss(y, om), "logloss_baseline": v1.logloss(y, ob), "ece_model": em,
                                "ece_baseline": eb, "auc_model": v1._auc(y, om), "auc_baseline": v1._auc(y, ob)},
                     "beats_baseline_all_folds": beats, "ece_ok": bool(em <= eb + v1.ECE_TOL), "kept": keep,
                     "status": "CV-validated, test pending" if keep else "not kept (baseline stays)"}
        pd.DataFrame({"event_uid": d.event_uid, "oof_model": om, "oof_baseline": ob}).to_parquet(OUT / f"oof_{name}.parquet", index=False)
        log(f"{name}: kept {keep}; folds {[r['logloss_model'] < r['logloss_baseline'] for r in rows]}; ECE {em:.4f} vs {eb:.4f} "
            f"({time.time() - t0:.0f}s)")
    save_json("cv_results.json", {"registration_sha256": h, "results": res,
                                  "panels_use": "baselines (the fresh-data test has not run)"})


# ------------------------------------------------------------------------------------------------ settings
def stage_settings():
    import pv_v11 as pv
    s = {"model": "positions-v2", "registration_sha256": verify_prereg(), "groups": GROUP_OF, "hybrid_rule": "< 50% of minutes",
         "min_peer_minutes": MIN_PEER, "reliability": {"min_minutes": REL_MIN, "boot": N_BOOT_REL, "seed": SEED_REL,
                                                       "floor": REL_FLOOR, "redundancy": REDUNDANT},
         "gk_interval": {"boot": N_BOOT_GK, "seed": SEED_GK}, "data": "2024-25, 2025-26 (development), 2026-27 rounds 1-10 (labelled)"}
    save_json("settings.json", s)
    skip = {"output_hashes.json", "prior_file_hashes.json"}
    rec = {p.relative_to(ROOT).as_posix(): pv.sha_file(p) for p in sorted(OUT.rglob("*")) if p.is_file() and p.name not in skip}
    for p in [TEMPLATES] + sorted((ROOT / "reports" / "visuals" / "positions_v2").glob("*")):
        if p.exists():
            rec[p.relative_to(ROOT).as_posix()] = pv.sha_file(p)
    out = {"files": rec, "manifest_sha256": hashlib.sha256(json.dumps(rec, sort_keys=True).encode()).hexdigest()}
    (OUT / "output_hashes.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    prior = json.loads((OUT / "prior_file_hashes.json").read_text())
    log(f"{len(rec)} files hashed; manifest {out['manifest_sha256']}; frozen changed: {[f for f, h in prior.items() if pv.sha_file(ROOT / f) != h]}")


STAGES = {"groups": stage_groups, "counts": stage_counts, "metrics": stage_metrics, "reliability": stage_reliability,
          "templates": stage_templates, "gk": stage_gk, "prereg": stage_prereg, "cv": stage_cv, "test": stage_test,
          "settings": stage_settings}

if __name__ == "__main__":
    STAGES.get(sys.argv[1] if len(sys.argv) > 1 else "", lambda: print(__doc__))()
