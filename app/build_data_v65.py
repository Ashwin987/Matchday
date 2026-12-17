"""v6.5: shot maps and shot zones for every player and every team (for AND against).

    python app/build_data_v65.py

Rules: config/shot_zones_v1.json (hash-checked against config/v6_5_config_hashes.json before anything is computed).
Reads saved outputs only (xg-v1.2 shot predictions are read, never changed). Writes app/data/v65/ only:
    shots.parquet          every non-penalty shot (all seasons) with zone, situation, body part, game state, xG, outcome
    penalties.json         penalties taken / scored per player-season and team-season (for and against)
    players.json           per player-season zone, situation and zone x situation tables with position-group league averages
    teams.json             per team-season FOR and AGAINST tables, 90% match-bootstrap ranges, rule-based summary lines
    league.json            league averages per season (all teams; each position group) and the filter cube
    totals_check.json      per-player and per-team totals vs xg-v1.2 / v6 finishing totals
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import v6_common as c  # noqa: E402

CFG_PATH = ROOT / "config" / "shot_zones_v1.json"
OUT = ROOT / "app" / "data" / "v65"
SEASONS = ["2024-25", "2025-26", "2026-27"]


def file_hash(p: Path) -> str:
    return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def load_cfg() -> dict:
    want = json.loads((ROOT / "config" / "v6_5_config_hashes.json").read_text(encoding="utf-8"))["sha256"]["config/shot_zones_v1.json"]
    got = file_hash(CFG_PATH)
    if got != want:
        raise SystemExit(f"config/shot_zones_v1.json hash mismatch: {got} != {want}")
    return json.loads(CFG_PATH.read_text(encoding="utf-8"))


CFG = load_cfg()
ZONES = [z["id"] for z in CFG["zones"]]
ZLAB = {z["id"]: z["label"] for z in CFG["zones"]}
SITS = [s["id"] for s in CFG["situations"]["categories"]]
SLAB = {s["id"]: s["label"] for s in CFG["situations"]["categories"]}
SIT_OF = {src: s["id"] for s in CFG["situations"]["categories"] for src in s["from"]}
SP = ("set_piece", "direct_fk")
K = float(CFG["shrinkage_k_shots"])
B = 2000
SEED = 65
ZWORD = {"six_yard": "six-yard box", "central_box": "central box", "left_box": "left box", "right_box": "right box",
         "edge_central": "edge central area", "outside_central": "outside central area", "outside_wide": "outside wide area"}
SWORD = {"open_play": "open play", "counter": "counters", "set_piece": "set pieces", "direct_fk": "direct free kicks"}
CELLS = [f"{z}|{s}" for z in ZONES for s in SITS]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ------------------------------------------------------------------------------------------------ assignment
def zone_of(x: float, y: float) -> str:
    """config zones; inclusive boundaries (a shot on a line goes to the inner zone)."""
    d, w = 105.0 - float(x), abs(float(y) - 34.0)
    if d <= 5.5 and w <= 9.16:
        return "six_yard"
    if d <= 16.5 and w <= 20.16:
        if w <= 9.16:
            return "central_box"
        return "left_box" if y > 34.0 else "right_box"
    if w <= 20.16:
        return "edge_central" if d <= 25.0 else "outside_central"
    return "outside_wide"


def situation_of(src: str) -> str:
    return SIT_OF[src]


def body_class(bp: str) -> str:
    for k in ("foot", "header", "other"):
        if bp in CFG["body_part"][k]:
            return k
    return "other"


def state_word(s: str) -> str:
    return "winning" if s.startswith("leading") else "losing" if s.startswith("trailing") else "drawing"


def outcome_of(goal: int, on_target: bool, etype: str) -> str:
    if goal:
        return "goal"
    if on_target:
        return "saved"
    if etype == "ShotOnPost":
        return "post"
    if etype == "SavedShot":
        return "blocked"
    return "off target"


# ------------------------------------------------------------------------------------------------ data
def build_shots() -> tuple[pd.DataFrame, pd.DataFrame]:
    s = pd.read_parquet(ROOT / "data" / "model" / "xg_shots.parquet",
                        columns=["season", "match_id", "event_uid", "player_id", "player_name", "team_id", "team", "is_penalty", "goal",
                                 "x", "y", "body_part", "situation", "minute", "period"])
    xg = pd.read_parquet(ROOT / "data" / "model" / "xg_v1.2" / "xg_shot_predictions.parquet", columns=["event_uid", "xg"])
    s = s.merge(xg, on="event_uid", how="left", validate="one_to_one")
    assert s.xg.notna().all()
    s["season"] = c.season_fix(s.season)
    m = c.matches()[["match_id", "date", "home_team_id", "away_team_id", "home_team", "away_team"]]
    s = s.merge(m, on="match_id", how="left", validate="many_to_one")
    assert s.date.notna().all()
    s["home"] = s.team_id == s.home_team_id
    s["opp_id"] = np.where(s.home, s.away_team_id, s.home_team_id).astype("int64")
    s["opponent"] = np.where(s.home, s.away_team, s.home_team)
    gs = pd.read_parquet(ROOT / "data" / "game_state" / "events_state.parquet", columns=["event_uid", "home_state", "away_state"])
    s = s.merge(gs, on="event_uid", how="left", validate="one_to_one")
    assert s.home_state.notna().all()
    s["state"] = [state_word(h if hm else a) for h, a, hm in zip(s.home_state, s.away_state, s.home)]
    ev = pd.read_parquet(ROOT / "data" / "clean" / "events_all.parquet", columns=["match_id", "team_id", "team_event_id", "type"])
    ev = ev[ev.type.isin(["Goal", "SavedShot", "MissedShots", "ShotOnPost"])]
    ev = ev.assign(event_uid=ev.match_id.astype(str) + "_" + ev.team_id.astype(str) + "_" + ev.team_event_id.astype(str))[["event_uid", "type"]]
    s = s.merge(ev.drop_duplicates("event_uid"), on="event_uid", how="left", validate="one_to_one")
    sot = set(pd.read_parquet(ROOT / "data" / "positions" / "shots_on_target.parquet", columns=["event_uid"]).event_uid)
    s["on_target"] = s.event_uid.isin(sot)
    s["goal"] = s.goal.astype(int)
    s["player_id"] = s.player_id.astype("int64")
    s["team_id"] = s.team_id.astype("int64")
    pens = s[s.is_penalty.astype(bool)].copy()
    s = s[~s.is_penalty.astype(bool)].copy()
    s["zone"] = [zone_of(x, y) for x, y in zip(s.x, s.y)]
    s["situation"] = s.situation.map(situation_of)
    s["body"] = s.body_part.map(body_class)
    s["outcome"] = [outcome_of(g, o, t) for g, o, t in zip(s.goal, s.on_target, s.type)]
    s["minute"] = s.minute.astype(int)
    s["date"] = pd.to_datetime(s.date).dt.strftime("%Y-%m-%d")
    keep = ["event_uid", "season", "match_id", "date", "team_id", "team", "opp_id", "opponent", "home", "player_id", "player_name", "minute",
            "x", "y", "zone", "situation", "body_part", "body", "state", "xg", "on_target", "outcome", "goal"]
    return s[keep].sort_values(["season", "date", "match_id", "minute", "event_uid"]).reset_index(drop=True), pens


def groups() -> pd.DataFrame:
    m = pd.read_parquet(ROOT / "app" / "data" / "v2" / "positions_metrics.parquet", columns=["season", "player_id", "team_id", "minutes", "group"])
    m = m.dropna(subset=["group"]).sort_values(["season", "player_id", "minutes"], ascending=[True, True, False])
    return m.drop_duplicates(["season", "player_id"])[["season", "player_id", "group"]]


# ------------------------------------------------------------------------------------------------ tables
def agg(d: pd.DataFrame) -> tuple[float, float, float]:
    return float(len(d)), float(d.goal.sum()), float(d.xg.sum())


def ratio(a, b):
    return None if not b else a / b


def row_measures(n, g, x, tot_n, tot_g, lg: dict, matches: int | None = None) -> dict:
    p = lg["conv"] if lg and lg.get("conv") is not None else None
    out = {"shots": int(n), "goals": int(g), "npxg": x, "npxg_per_shot": ratio(x, n), "conversion_raw": None if not n else 100 * g / n,
           "conversion_shrunk": None if p is None else 100 * (g + K * p) / (n + K),
           "share_of_shots": None if not tot_n else 100 * n / tot_n, "share_of_goals": None if not tot_g else 100 * g / tot_g}
    if matches is not None:
        out["shots_per_match"] = n / matches if matches else None
    return out


def league_block(d: pd.DataFrame, team_matches: int | None = None) -> dict:
    """pooled league averages per zone, situation and zone x situation cell (+ totals)."""
    tn, tg, tx = agg(d)
    out = {"total": {"shots": tn, "goals": tg, "npxg": tx, "npxg_per_shot": ratio(tx, tn), "conv": ratio(tg, tn)}}
    for key, col, vals in (("zones", "zone", ZONES), ("situations", "situation", SITS)):
        G = d.groupby(col).agg(n=("goal", "size"), g=("goal", "sum"), x=("xg", "sum"))
        out[key] = {}
        for v in vals:
            n, g, x = (float(G.loc[v, "n"]), float(G.loc[v, "g"]), float(G.loc[v, "x"])) if v in G.index else (0.0, 0.0, 0.0)
            out[key][v] = {"shots": n, "goals": g, "npxg": x, "npxg_per_shot": ratio(x, n), "conv": ratio(g, n),
                           "share_of_shots": None if not tn else 100 * n / tn, "share_of_goals": None if not tg else 100 * g / tg,
                           "shots_per_match": None if not team_matches else n / team_matches}
    G = d.groupby(["zone", "situation"]).agg(n=("goal", "size"), g=("goal", "sum"), x=("xg", "sum"))
    out["cells"] = {}
    for z in ZONES:
        for s_ in SITS:
            n, g, x = (float(G.loc[(z, s_), "n"]), float(G.loc[(z, s_), "g"]), float(G.loc[(z, s_), "x"])) if (z, s_) in G.index else (0.0, 0.0, 0.0)
            out["cells"][f"{z}|{s_}"] = {"shots": n, "goals": g, "npxg": x, "npxg_per_shot": ratio(x, n), "conv": ratio(g, n),
                                         "share_of_shots": None if not tn else 100 * n / tn, "share_of_goals": None if not tg else 100 * g / tg,
                                         "shots_per_match": None if not team_matches else n / team_matches}
    spx = float(d[d.situation.isin(SP)].xg.sum())
    spg = float(d[d.situation.isin(SP)].goal.sum())
    out["set_piece"] = {"npxg_share": None if not tx else 100 * spx / tx, "goals_share": None if not tg else 100 * spg / tg}
    out["box_shot_share"] = None if not tn else 100 * float(d.zone.isin(["six_yard", "central_box", "left_box", "right_box"]).sum()) / tn
    return out


def unit_tables(d: pd.DataFrame, lg: dict, matches: int | None = None) -> dict:
    tn, tg, tx = agg(d)
    out = {"total": {"shots": int(tn), "goals": int(tg), "npxg": tx, "npxg_per_shot": ratio(tx, tn), "conversion_raw": None if not tn else 100 * tg / tn,
                     **({"shots_per_match": tn / matches} if matches else {})}}
    for key, col, vals in (("zones", "zone", ZONES), ("situations", "situation", SITS)):
        out[key] = {}
        for v in vals:
            dd = d[d[col] == v]
            n, g, x = agg(dd)
            L = lg[key][v]
            r = row_measures(n, g, x, tn, tg, L, matches)
            r["league"] = {k: L[k] for k in ("npxg_per_shot", "conv", "share_of_shots", "share_of_goals", "shots_per_match") if k in L}
            r["league"]["conversion"] = None if L["conv"] is None else 100 * L["conv"]
            r["vs_league_npxg_per_shot"] = None if r["npxg_per_shot"] is None or L["npxg_per_shot"] is None else r["npxg_per_shot"] - L["npxg_per_shot"]
            out[key][v] = r
    out["cells"] = {}
    for z in ZONES:
        for s_ in SITS:
            dd = d[(d.zone == z) & (d.situation == s_)]
            if not len(dd):
                continue
            n, g, x = agg(dd)
            L = lg["cells"][f"{z}|{s_}"]
            r = row_measures(n, g, x, tn, tg, L, matches)
            r["league"] = {k: L[k] for k in ("npxg_per_shot", "share_of_shots", "share_of_goals", "shots_per_match") if k in L}
            r["league"]["conversion"] = None if L["conv"] is None else 100 * L["conv"]
            out["cells"][f"{z}|{s_}"] = r
    spx = float(d[d.situation.isin(SP)].xg.sum())
    spg = float(d[d.situation.isin(SP)].goal.sum())
    out["set_piece"] = {"npxg_share": None if not tx else 100 * spx / tx, "goals_share": None if not tg else 100 * spg / tg}
    box = d.zone.isin(["six_yard", "central_box", "left_box", "right_box"])
    out["box_shot_share"] = None if not tn else 100 * float(box.sum()) / tn
    return out


# ------------------------------------------------------------------------------------------------ bootstrap (teams)
def per_match_arrays(d: pd.DataFrame, mids: list) -> dict:
    """(n_matches, K) arrays of shots, goals, npxg per zone / situation / cell / total / set piece."""
    idx = {m: i for i, m in enumerate(mids)}
    keys = [f"z:{z}" for z in ZONES] + [f"s:{s_}" for s_ in SITS] + [f"c:{cl}" for cl in CELLS] + ["total", "sp"]
    kix = {k: i for i, k in enumerate(keys)}
    A = {m: np.zeros((len(mids), len(keys))) for m in ("n", "g", "x")}
    for r in d.itertuples(index=False):
        i = idx[r.match_id]
        for k in (f"z:{r.zone}", f"s:{r.situation}", f"c:{r.zone}|{r.situation}", "total") + (("sp",) if r.situation in SP else ()):
            A["n"][i, kix[k]] += 1
            A["g"][i, kix[k]] += r.goal
            A["x"][i, kix[k]] += r.xg
    return {"keys": keys, "kix": kix, **A}


def boot_ranges(arr: dict, lg: dict, n_matches: int, rng: np.random.Generator) -> dict:
    """90% ranges of (team - league) for every measure; league fixed."""
    W = rng.multinomial(n_matches, [1.0 / n_matches] * n_matches, size=B).astype(float)     # B x n
    N, G, X = W @ arr["n"], W @ arr["g"], W @ arr["x"]
    kix = arr["kix"]
    tot_n, tot_g, tot_x = N[:, kix["total"]], G[:, kix["total"]], X[:, kix["total"]]
    out = {}
    with np.errstate(divide="ignore", invalid="ignore"):
        for k, i in kix.items():
            if k in ("total", "sp"):
                continue
            kind, name = k.split(":", 1)
            L = lg["zones" if kind == "z" else "situations" if kind == "s" else "cells"][name]
            vals = {"shots_per_match": N[:, i] / n_matches, "npxg_per_shot": X[:, i] / N[:, i], "conversion": 100 * G[:, i] / N[:, i],
                    "share_of_shots": 100 * N[:, i] / tot_n, "share_of_goals": 100 * G[:, i] / tot_g}
            lgv = {"shots_per_match": L["shots_per_match"], "npxg_per_shot": L["npxg_per_shot"], "conversion": None if L["conv"] is None else 100 * L["conv"],
                   "share_of_shots": L["share_of_shots"], "share_of_goals": L["share_of_goals"]}
            out[k] = {}
            for m, v in vals.items():
                if lgv[m] is None:
                    continue
                dv = v[np.isfinite(v)] - lgv[m]
                if len(dv) < 0.5 * B:
                    continue
                lo, hi = np.percentile(dv, [5, 95])
                out[k][m] = [float(lo), float(hi)]
        sp = {"npxg_share": 100 * X[:, kix["sp"]] / tot_x, "goals_share": 100 * G[:, kix["sp"]] / tot_g}
        out["sp"] = {}
        for m, v in sp.items():
            if lg["set_piece"][m] is None:
                continue
            dv = v[np.isfinite(v)] - lg["set_piece"][m]
            if len(dv) >= 0.5 * B:
                lo, hi = np.percentile(dv, [5, 95])
                out["sp"][m] = [float(lo), float(hi)]
    return out


def attach_ranges(T: dict, R: dict) -> None:
    for kind, key in (("z", "zones"), ("s", "situations"), ("c", "cells")):
        for name, row in T[key].items():
            rr = R.get(f"{kind}:{name}", {})
            row["range90"] = {m: v for m, v in rr.items()}
            row["clear"] = {m: bool(v[0] > 0 or v[1] < 0) for m, v in rr.items()}
    T["set_piece"]["range90"] = R.get("sp", {})
    T["set_piece"]["clear"] = {m: bool(v[0] > 0 or v[1] < 0) for m, v in R.get("sp", {}).items()}


# ------------------------------------------------------------------------------------------------ summaries
def fmt_pair(a: float, b: float, dec: int, pct: bool = False) -> tuple[str, str]:
    """round per config; one more decimal when both would print the same."""
    fa, fb = f"{a:.{dec}f}", f"{b:.{dec}f}"
    if fa == fb:
        fa, fb = f"{a:.{dec + 1}f}", f"{b:.{dec + 1}f}"
    return fa, fb


def summaries(F: dict, A: dict, lg: dict) -> list[dict]:
    R = CFG["summary_rules"]
    lines = []
    # 1 attack zone
    cand = []
    for z, r in F["zones"].items():
        if r["shots"] >= 10 and r["clear"].get("npxg_per_shot") and r["range90"]["npxg_per_shot"][0] > 0:
            cand.append((r["npxg_per_shot"] / r["league"]["npxg_per_shot"], z))
    if cand:
        _, z = max(cand)
        r = F["zones"][z]
        a, b = fmt_pair(r["npxg_per_shot"], r["league"]["npxg_per_shot"], 2)
        lines.append({"rule": "attack_zone", "side": "for", "zone": z, "measure": "npxg_per_shot", "team": r["npxg_per_shot"], "league": r["league"]["npxg_per_shot"],
                      "range90": r["range90"]["npxg_per_shot"],
                      "text": f"Most dangerous zone: {ZWORD[z]}, {a} npxG per shot vs league {b}"})
    # 2 goals source
    cand = []
    for cl, r in F["cells"].items():
        if r["goals"] >= 3 and r["clear"].get("share_of_goals") and r["range90"]["share_of_goals"][0] > 0:
            cand.append((r["share_of_goals"] - r["league"]["share_of_goals"], cl))
    if cand:
        _, cl = max(cand)
        r = F["cells"][cl]
        z, s_ = cl.split("|")
        a, b = fmt_pair(r["share_of_goals"], r["league"]["share_of_goals"], 0)
        lines.append({"rule": "goals_source", "side": "for", "cell": cl, "measure": "share_of_goals", "team": r["share_of_goals"], "league": r["league"]["share_of_goals"],
                      "range90": r["range90"]["share_of_goals"], "text": f"Scores {a}% of its non-penalty goals from {ZWORD[z]} {SWORD[s_]}, vs league {b}%"})
    # 3 defence zone
    cand = []
    for z, r in A["zones"].items():
        L = r["league"]["shots_per_match"]
        if r["clear"].get("shots_per_match") and L:
            t = max(r["shots_per_match"], 1e-9)
            cand.append((abs(np.log(t / L)), z))
    if cand:
        _, z = max(cand)
        r = A["zones"][z]
        a, b = fmt_pair(r["shots_per_match"], r["league"]["shots_per_match"], 1)
        low = r["shots_per_match"] < r["league"]["shots_per_match"]
        lines.append({"rule": "defence_zone", "side": "against", "zone": z, "measure": "shots_per_match", "team": r["shots_per_match"], "league": r["league"]["shots_per_match"],
                      "range90": r["range90"]["shots_per_match"],
                      "text": f"Concedes {'few' if low else 'many'} shots from the {ZWORD[z]}: {a} per match vs league {b}"})
    # 4 set-piece reliance
    parts, nums = [], {}
    for side, T, tpl in (("for", F, "{team}% of its npxG comes from set pieces vs league {league}%"),
                         ("against", A, "{team}% of the npxG it concedes comes from set pieces vs league {league}%")):
        if T["set_piece"]["clear"].get("npxg_share"):
            a, b = fmt_pair(T["set_piece"]["npxg_share"], lg["set_piece"]["npxg_share"], 0)
            parts.append(tpl.replace("{team}", a).replace("{league}", b))
            nums[side] = {"team": T["set_piece"]["npxg_share"], "league": lg["set_piece"]["npxg_share"], "range90": T["set_piece"]["range90"]["npxg_share"]}
    if parts:
        lines.append({"rule": "set_piece_reliance", "side": "+".join(nums), "measure": "set_piece_npxg_share", "parts": nums, "text": "Set pieces: " + "; ".join(parts)})
    return lines[: R["max_lines"]]


# ------------------------------------------------------------------------------------------------ cube (filters)
def cube(d: pd.DataFrame) -> list:
    """league counts per zone x situation x body x state: [zone, situation, body, state, shots, goals, npxg]."""
    G = d.groupby(["zone", "situation", "body", "state"]).agg(n=("goal", "size"), g=("goal", "sum"), x=("xg", "sum")).reset_index()
    return [[r.zone, r.situation, r.body, r.state, int(r.n), int(r.g), round(float(r.x), 6)] for r in G.itertuples(index=False)]


# ------------------------------------------------------------------------------------------------ totals check
def totals_check(s: pd.DataFrame) -> dict:
    out = {}
    P = s.groupby(["season", "player_id"]).agg(shots=("goal", "size"), goals=("goal", "sum"), npxg=("xg", "sum")).reset_index()
    ref = pd.read_parquet(ROOT / "data" / "model" / "xg_v1.2" / "player_season_xg.parquet")
    ref["season"] = c.season_fix(ref.season)
    allr = ref[ref.is_all_row.astype(bool)]
    one = ref[~ref.is_all_row.astype(bool)]
    one = one[~one.set_index(["season", "player_id"]).index.isin(allr.set_index(["season", "player_id"]).index)]
    ref = pd.concat([allr, one])[["season", "player_id", "np_goals", "npxg"]]
    assert not ref.duplicated(["season", "player_id"]).any()
    j = P.merge(ref, on=["season", "player_id"], how="outer", indicator=True)
    both = j[j._merge == "both"]
    out["players_vs_xg_v12_player_season"] = {
        "player_seasons_with_shots": int(len(P)), "matched": int(len(both)), "only_shots": int((j._merge == "left_only").sum()),
        "only_reference": int(((j._merge == "right_only") & (j.npxg_y.fillna(0) > 0)).sum()),
        "only_reference_zero_npxg": int(((j._merge == "right_only") & (j.npxg_y.fillna(0) == 0)).sum()),
        "max_abs_npxg_diff": float((both.npxg_x - both.npxg_y).abs().max()), "max_abs_goal_diff": float((both.goals - both.np_goals).abs().max()),
        "npxg_total_shots": float(P.npxg.sum()), "npxg_total_reference": float(ref.npxg.sum())}
    fp = pd.read_parquet(ROOT / "data" / "v6" / "finishing_players.parquet", columns=["player_id", "shots", "goals", "npxg"])
    dev = s[s.season.isin(c.DEV)].groupby("player_id").agg(shots=("goal", "size"), goals=("goal", "sum"), npxg=("xg", "sum"))
    fp = fp.merge(pd.read_parquet(ROOT / "data" / "v6" / "finishing_players.parquet", columns=["player_id", "cur_shots", "cur_goals", "cur_npxg"]), on="player_id")
    cur = s[s.season == c.CUR].groupby("player_id").agg(cs=("goal", "size"), cg=("goal", "sum"), cx=("xg", "sum"))
    jj = fp.set_index("player_id").join(dev, rsuffix="_z", how="left").join(cur, how="left").fillna({"shots_z": 0, "goals_z": 0, "npxg_z": 0, "cs": 0, "cg": 0, "cx": 0})
    out["players_vs_v6_finishing"] = {"players": int(len(fp)), "players_with_no_dev_shots": int((jj.shots == 0).sum()),
                                      "max_abs_dev_shot_diff": float((jj.shots - jj.shots_z).abs().max()), "max_abs_dev_goal_diff": float((jj.goals - jj.goals_z).abs().max()),
                                      "max_abs_dev_npxg_diff": float((jj.npxg - jj.npxg_z).abs().max()),
                                      "max_abs_2026_27_shot_diff": float((jj.cur_shots.fillna(0) - jj.cs).abs().max()),
                                      "max_abs_2026_27_goal_diff": float((jj.cur_goals.fillna(0) - jj.cg).abs().max()),
                                      "max_abs_2026_27_npxg_diff": float((jj.cur_npxg.fillna(0) - jj.cx).abs().max()),
                                      "shooters_not_in_finishing": int(len(set(s.player_id) - set(fp.player_id)))}
    T = s.groupby(["season", "team_id"]).agg(shots=("goal", "size"), goals=("goal", "sum"), npxg=("xg", "sum"))
    ft = pd.read_parquet(ROOT / "data" / "v6" / "finishing_teams.parquet", columns=["season", "team_id", "shots", "goals", "npxg"])
    ft["season"] = c.season_fix(ft.season)
    jt = ft.set_index(["season", "team_id"]).join(T, rsuffix="_z")
    out["teams_vs_v6_finishing"] = {"team_seasons": int(len(ft)), "max_abs_shot_diff": float((jt.shots - jt.shots_z).abs().max()),
                                    "max_abs_goal_diff": float((jt.goals - jt.goals_z).abs().max()), "max_abs_npxg_diff": float((jt.npxg - jt.npxg_z).abs().max())}
    # against: team_match_xg npxg_against (rows = team-matches)
    tm = pd.read_parquet(ROOT / "data" / "model" / "xg_v1.2" / "team_match_xg.parquet", columns=["season", "match_id", "team_id", "npxg_for", "npxg_against", "shots_for", "shots_against"])
    tm["season"] = c.season_fix(tm.season)
    sf = s.groupby(["match_id", "team_id"]).agg(n=("goal", "size"), x=("xg", "sum"))
    sa = s.groupby(["match_id", "opp_id"]).agg(n=("goal", "size"), x=("xg", "sum"))
    sa.index.names = ["match_id", "team_id"]
    k = tm.set_index(["match_id", "team_id"]).join(sf).join(sa, rsuffix="_a").fillna({"n": 0, "x": 0, "n_a": 0, "x_a": 0})
    out["team_matches_vs_xg_v12"] = {"team_matches": int(len(tm)), "max_abs_npxg_for_diff": float((k.npxg_for - k.x).abs().max()),
                                     "max_abs_npxg_against_diff": float((k.npxg_against - k.x_a).abs().max()),
                                     "note": "team_match_xg shots_for counts penalties too; npxg_for excludes them"}
    return out


def team_season_npxg_check(s: pd.DataFrame) -> dict:
    T = s.groupby(["season", "team_id"]).agg(goals=("goal", "sum"), npxg=("xg", "sum")).reset_index()
    ts = pd.read_parquet(ROOT / "data" / "model" / "xg_v1.2" / "team_season_xg.parquet", columns=["season", "team_id", "npxg", "np_goals"])
    ts["season"] = c.season_fix(ts.season)
    j = ts.merge(T, on=["season", "team_id"], suffixes=("_ref", ""))
    return {"team_seasons": int(len(ts)), "matched": int(len(j)), "max_abs_npxg_diff": float((j.npxg_ref - j.npxg).abs().max()),
            "max_abs_goal_diff": float((j.np_goals - j.goals).abs().max())}


# ------------------------------------------------------------------------------------------------ main
def main() -> int:
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    s, pens = build_shots()
    log(f"{len(s)} non-penalty shots, {len(pens)} penalties")
    G = groups()
    s = s.merge(G, on=["season", "player_id"], how="left")
    s["group"] = s.group.fillna("ALL")
    s.to_parquet(OUT / "shots.parquet", index=False)
    M = c.matches()
    nm = {}
    mids = {}
    for se in SEASONS:
        mm = M[M.season == se]
        for tid in set(mm.home_team_id) | set(mm.away_team_id):
            ms = mm[(mm.home_team_id == tid) | (mm.away_team_id == tid)].match_id.tolist()
            nm[(se, int(tid))] = len(ms)
            mids[(se, int(tid))] = ms
    # league
    league = {}
    for se in SEASONS:
        d = s[s.season == se]
        n_tm = 2 * int((M.season == se).sum())
        L = {"matches": int((M.season == se).sum()), "team_matches": n_tm, "teams": league_block(d, n_tm), "groups": {}, "cube": {"ALL": cube(d)}}
        for g in sorted(s.group.unique()):
            if g == "ALL":
                continue
            dg = d[d.group == g]
            L["groups"][g] = league_block(dg)
            L["cube"][g] = cube(dg)
        L["groups"]["ALL"] = league_block(d)
        league[se] = L
    # players
    players = {}
    for (se, pid), d in s.groupby(["season", "player_id"]):
        g = d.group.iloc[0]
        lg = league[se]["groups"][g]
        name = d.player_name.mode().iloc[0]
        tabs = unit_tables(d, lg)
        players.setdefault(str(int(pid)), {"player_id": int(pid), "name": name, "seasons": {}})["seasons"][se] = {
            "group": g, "teams": sorted(d.team.unique().tolist()), **tabs}
    # penalties
    pens["season"] = c.season_fix(pens.season)
    pens["opp_id"] = np.where(pens.team_id == pens.home_team_id, pens.away_team_id, pens.home_team_id).astype("int64")
    pen = {"players": {}, "teams_for": {}, "teams_against": {}}
    for (se, pid), d in pens.groupby(["season", "player_id"]):
        pen["players"][f"{se}|{int(pid)}"] = [int(len(d)), int(d.goal.sum())]
    for (se, tid), d in pens.groupby(["season", "team_id"]):
        pen["teams_for"][f"{se}|{int(tid)}"] = [int(len(d)), int(d.goal.sum())]
    for (se, tid), d in pens.groupby(["season", "opp_id"]):
        pen["teams_against"][f"{se}|{int(tid)}"] = [int(len(d)), int(d.goal.sum())]
    # teams
    rng = np.random.default_rng(SEED)
    teams = {}
    names = dict(zip(s.team_id, s.team))
    for (se, tid) in sorted(nm):
        lg = league[se]["teams"]
        n = nm[(se, tid)]
        F = s[(s.season == se) & (s.team_id == tid)]
        A = s[(s.season == se) & (s.opp_id == tid)]
        TF, TA = unit_tables(F, lg, n), unit_tables(A, lg, n)
        attach_ranges(TF, boot_ranges(per_match_arrays(F, mids[(se, tid)]), lg, n, rng))
        attach_ranges(TA, boot_ranges(per_match_arrays(A, mids[(se, tid)]), lg, n, rng))
        lines = summaries(TF, TA, lg)
        teams[f"{se}|{tid}"] = {"season": se, "team_id": tid, "team": names.get(tid), "matches": n, "for": TF, "against": TA,
                                "summary": lines, "summary_none": None if lines else CFG["summary_rules"]["none"],
                                "penalties_for": pen["teams_for"].get(f"{se}|{tid}", [0, 0]), "penalties_against": pen["teams_against"].get(f"{se}|{tid}", [0, 0])}
    tc = totals_check(s)
    tc["teams_vs_xg_v12_team_season"] = team_season_npxg_check(s)
    from collections import Counter
    nl = Counter(len(t["summary"]) for t in teams.values())
    tc["summary_lines"] = {"team_seasons": len(teams), "with_no_line": nl.get(0, 0), "lines_total": sum(len(t["summary"]) for t in teams.values()),
                           "by_rule": dict(Counter(ln["rule"] for t in teams.values() for ln in t["summary"]))}
    tc["n_shots"] = int(len(s))
    tc["n_penalties"] = int(len(pens))
    tc["for_equals_against"] = {"for_total_npxg": float(s.xg.sum()), "against_total_npxg": float(sum(t["against"]["total"]["npxg"] for t in teams.values())),
                                "for_total_shots": int(len(s)), "against_total_shots": int(sum(t["against"]["total"]["shots"] for t in teams.values()))}
    meta = {"version": "v6.5", "config": "config/shot_zones_v1.json", "config_sha256": file_hash(CFG_PATH), "xg_model": "xg-v1.2",
            "seasons": SEASONS, "zones": CFG["zones"], "situations": CFG["situations"]["categories"], "k": K, "bootstrap": {"B": B, "seed": SEED}}
    w = lambda name, obj: (OUT / name).write_text(json.dumps(c.clean(obj), ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    w("players.json", {"meta": meta, "players": players})
    w("teams.json", {"meta": meta, "teams": teams})
    w("league.json", {"meta": meta, "league": league})
    w("penalties.json", pen)
    (OUT / "totals_check.json").write_text(json.dumps(c.clean(tc), indent=1), encoding="utf-8")
    log(json.dumps(c.clean(tc), indent=1))
    log(f"done in {time.time() - t0:.0f}s: {len(players)} players, {len(teams)} team-seasons")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
