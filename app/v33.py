"""App v3.3: position profiles, position-based compare, the players table and club-specific values (read-only).

Sources (nothing here is a model output; everything is read from existing files):
  metric list per position  app/data/positions_v31/relevance_final.json (used / noisy per group)
  per-player values         app/data/positions_v31/unit_metrics_v31.parquet (+ aerial_win_pct from data/positions/player_season_metrics.parquet)
  labels                    app/content/metric_labels.json (src/metric_labels_v33.py; the one label map)
  hybrids                   data/positions_v2/units.parquet (share of minutes in the primary group)
  GK goals prevented range  app/data/v2/gk_intervals.parquet
  club-specific values      app/data/club_value/amendment2/club_value.parquet (the same file as the simulator and club pages)

Percentile (G4): 100 x (peers below + 0.5 x peers equal) / peers, among the player's PRIMARY group in the same season with 900+ minutes.
"Higher is bad" measures are flipped (bar = 100 - percentile) so a long bar is always good; context measures have no good/bad colour.
"""
import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import HTTPException, Query

APP = Path(__file__).resolve().parent
ROOT = APP.parent
srv = None
v3 = None
PEER_MIN = 900
POOL_MIN = 20                                                           # v3.4 (L2): fewer peers -> values only, no percentiles or bars
CLUBS_BIG6 = {"Arsenal", "Chelsea", "Liverpool", "Man City", "Man United", "Tottenham"}


def _f(x):
    return None if x is None or (isinstance(x, float) and math.isnan(x)) or pd.isna(x) else float(x)


class D33:
    def __init__(self):
        pr = APP / "data" / "positions_v31"
        self.rel = json.loads((pr / "relevance_final.json").read_text(encoding="utf-8"))
        lab = json.loads((APP / "content" / "metric_labels.json").read_text(encoding="utf-8"))
        self.labels, self.cats = lab["metrics"], lab["categories"]
        U = pd.read_parquet(pr / "unit_metrics_v31.parquet")
        M = pd.read_parquet(ROOT / "data" / "positions" / "player_season_metrics.parquet", columns=["season", "player_id", "team_id", "aerial_win_pct"])
        U = U.merge(M, on=["season", "player_id", "team_id"], how="left")
        un = pd.read_parquet(ROOT / "data" / "positions_v2" / "units.parquet", columns=["season", "player_id", "team_id", "share", "second_group", "second_share"])
        U = U.merge(un, on=["season", "player_id", "team_id"], how="left")
        ages = srv.store().ages[["player_id", "age"]].drop_duplicates("player_id")
        self.U = U.merge(ages, on="player_id", how="left")
        self.gk = pd.read_parquet(APP / "data" / "v2" / "gk_intervals.parquet").set_index(["season", "player_id", "team_id"])
        P = srv.store_par()
        self.par = P.par.set_index(["season", "player_id", "team_id"])
        self.ratings = P.ratings.set_index(["season", "player_id", "team_id"])


@lru_cache(maxsize=1)
def d33() -> D33:
    return D33()


# ---------------------------------------------------------------------------------------------- labels and formatting
def label(k: str) -> str:
    e = d33().labels.get(k)
    return e["label"] if e else k.replace("_", " ")


def meaning(k: str) -> str:
    e = d33().labels.get(k)
    return e["meaning"] if e else ""


def unit(k: str) -> str:
    e = d33().labels.get(k)
    return e["unit"] if e else "per90"


def fmt(v, k: str) -> str:
    if v is None:
        return "no data"
    u = unit(k)
    if u == "pct":
        return f"{v:.0f}%"
    a = abs(v)
    s = f"{v:.3f}" if a < 0.1 else f"{v:.2f}" if a < 10 else f"{v:.1f}"
    return s


def rel_word(r) -> str:
    if r is None:
        return "reliability not measured"
    if r >= 0.8:
        return "very reliable"
    if r >= 0.6:
        return "reliable"
    if r >= 0.4:
        return "fairly reliable"
    return "noisy"


def category(k: str, role: str) -> str:
    if role == "risk":
        return "Risks"
    if role == "context":
        return "Context"
    c = d33().labels.get(k, {}).get("category", "Context")
    return "Context" if c in ("Risks",) else c


def pctile(vals: np.ndarray, x: float) -> float:
    vals = vals[~np.isnan(vals)]
    if not len(vals):
        return None
    return float(100.0 * ((vals < x).sum() + 0.5 * (vals == x).sum()) / len(vals))


# ---------------------------------------------------------------------------------------------- units and pools
def unit_row(pid: int, season: str | None = None):
    U = d33().U
    r = U[U.player_id == pid]
    if r.empty:
        return None, sorted(U.season.unique())
    seasons = sorted(r.season.unique())
    if season is None or season not in seasons:
        season = "2025-26" if "2025-26" in seasons else seasons[-1]
    x = r[r.season == season].sort_values("minutes").iloc[-1]
    return x, seasons


def pool(season: str, group: str) -> pd.DataFrame:
    U = d33().U
    return U[(U.season == season) & (U.group == group) & (U.minutes >= PEER_MIN)]


def pool_text(season: str, group: str, n: int) -> str:
    noun = v3.GROUP_PLURAL[group]
    s = "2026-27 (rounds 1-10)" if season == "2026-27" else season
    return f"Compared with {n} {noun} with 900+ minutes in {s}"


def small_pool(n: int) -> bool:
    return n < POOL_MIN


def small_pool_text(group: str, n: int) -> str:
    return f"Too few {v3.GROUP_PLURAL[group]} with 900+ minutes this season to rank fairly ({n})"


def gk_range(x) -> dict | None:
    k = (x.season, int(x.player_id), int(x.team_id))
    G = d33().gk
    if k not in G.index:
        return None
    g = G.loc[k]
    return {"value": _f(g.goals_prevented_p90), "lo90": _f(g.gp_p90_lo90), "hi90": _f(g.gp_p90_hi90),
            "text": f"90% likely range {g.gp_p90_lo90:+.2f} to {g.gp_p90_hi90:+.2f} per 90; noisy over one season"}


def measure(x, k: str, spec: dict, peers: pd.DataFrame, noisy: bool = False) -> dict:
    v = _f(x.get(k)) if k in x.index else None
    p = pctile(peers[k].to_numpy(dtype=float), v) if (v is not None and k in peers and not small_pool(len(peers))) else None
    role, direction = spec.get("role", "context"), spec.get("direction", "neutral")
    flip = direction == "higher is bad"
    good = None if p is None else (100.0 - p if flip else p)
    r = spec.get("reliability")
    r = None if r is None or (isinstance(r, float) and math.isnan(r)) else float(r)
    reason = spec.get("reason", "")
    one = reason.split(": ", 1)[1] if ": " in reason else (meaning(k) or reason)
    m = {"key": k, "label": label(k), "value": v, "value_text": fmt(v, k), "unit": unit(k), "percentile": p, "bar": good,
         "role": role, "direction": direction, "flipped": flip, "context": role == "context",
         "category": category(k, role), "reliability": r, "reliability_word": rel_word(r),
         "meaning": one[:1].upper() + one[1:] if one else ""}
    if flip:
        m["flip_note"] = "higher is bad: the bar is flipped, so a long bar is good"
    if noisy:
        m["noisy"] = True
        m["why"] = spec.get("why", "")
        m["noisy_text"] = f"Noisy: {spec.get('why', 'not reliable over one season')}"
    return m


@lru_cache(maxsize=1)
def ovr_cfg() -> dict | None:
    f = APP / "data" / "ovr_v2" / "ovr_v2_config.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else None


@lru_cache(maxsize=1)
def ovr43() -> dict | None:
    """v4.3: OVR v2 amendment 1 config and the per-group adopt/keep decision (app/data/ovr_v43/)."""
    d = APP / "data" / "ovr_v43"
    if not (d / "checks.json").exists():
        return None
    chk = json.loads((d / "checks.json").read_text(encoding="utf-8"))
    return {"config": json.loads((d / "ovr_v2_amendment_1_config.json").read_text(encoding="utf-8")),
            "decision": {r["group"]: r for r in chk["decision"]}, "corr": {r["group"]: r.get("par_corr_final") for r in chk["decision"]}}


import ovr_v2_read  # noqa: E402  (src/, on the path via server.py)
GK_NOTE, ST_NOTE = ovr_v2_read.GK_NOTE, ovr_v2_read.ST_NOTE
ST_CORR_MIN = 0.5


def ovr_version(group: str) -> dict:
    """v4.3: which OVR version a position group uses, and why (the amendment's acceptance rule, applied per group)."""
    A = ovr43()
    if A is None:
        return {"key": "v2", "name": "OVR v2", "line": None}
    d = A["decision"][group]
    noun = v3.GROUP_PLURAL[group][:1].upper() + v3.GROUP_PLURAL[group][1:]
    if d["adopt"]:
        return {"key": "v2-a1", "name": "OVR v2 amendment 1",
                "line": (f"{noun} use OVR v2 amendment 1 (post-hoc): defending, aerial, claiming and pressing areas use only context-free measures "
                         f"(success rates, above expected per duel, per 1,000 opponent touches). Adopted. Acceptance test: {d['reason']}.")}
    return {"key": "v2", "name": "OVR v2",
            "line": (f"{noun} keep OVR v2: the post-hoc amendment 1 (context-free defending measures) was not adopted. Acceptance test: {d['reason']}.")}


def st_note_applies() -> bool:
    A = ovr43()
    c = A["corr"].get("ST") if A else None
    return c is not None and c < ST_CORR_MIN


def ovr_explain(x) -> dict | None:
    """v4.2: OVR = OVR v2 (position-specific areas, config/ovr_v2.json); the old OVR is the 'On-ball value rating'.
    v4.3: per group, the adopted version (OVR v2 amendment 1 where it passed its acceptance rule)."""
    R = d33().ratings
    k = (x.season, int(x.player_id), int(x.team_id))
    C = ovr_cfg()
    if k not in R.index or C is None or "onball_ovr" not in R.columns:
        return None
    r = R.loc[k]
    if pd.isna(r.ovr) or small_pool(int(r.ovr_n_peers)):
        return None
    noun = v3.GROUP_PLURAL[x.group]
    ver = ovr_version(x.group)
    G = (ovr43()["config"] if ver["key"] == "v2-a1" else C)["rules"]["groups"][x.group]
    areas = [{"key": a["key"], "label": a["label"], "weight": a["weight"], "score": _f(r.get(f"area::{a['key']}")),
              "measures": [v3.metric_name(m["metric"]) if m["metric"] != "value_p90" else "Value per 90 (pv-v1.2)" for m in a["measures"]],
              "risk": a["key"] == "risks",
              "note": ("every keeper scores 50: goals prevented is shrunk to zero because differences between keepers are smaller than the "
                       "noise, so this area does not change the ranking" if a["key"] == "shot_stopping" else None)} for a in G["areas"]]
    onball = None
    if pd.notna(r.onball_ovr):
        onball = {"name": "On-ball value rating", "rating": int(r.onball_ovr), "lo90": _f(r.onball_ovr_lo90), "hi90": _f(r.onball_ovr_hi90),
                  "value_p90": _f(r.value_p90), "peer_season": r.onball_ovr_peer_season, "n_peers": int(r.onball_ovr_n_peers),
                  "rule": (f"On-ball value rating (the earlier OVR) = his percentile for total value per 90 (every on-ball action valued by pv-v1.2) "
                           f"among {int(r.onball_ovr_n_peers)} {noun} with 900+ minutes in {r.onball_ovr_peer_season}: value {r.value_p90:.4f} per 90.")}
    parts = "; ".join(f"{a['label']} {a['weight']}" for a in areas)
    return {"ovr": int(r.ovr), "ovr_pct": _f(r.ovr_pct), "n_peers": int(r.ovr_n_peers), "peer_season": x.season,
            "lo90": _f(r.ovr_lo90), "hi90": _f(r.ovr_hi90), "version": ver["key"], "version_name": ver["name"], "version_line": ver["line"],
            "label": C["rules"]["label"], "card_line": C["rules"]["names"]["card_line"], "areas": areas, "onball": onball,
            "gk_note": GK_NOTE if x.group == "GK" else None, "st_note": ST_NOTE if x.group == "ST" and st_note_applies() else None,
            "rule": (f"OVR = weighted mean of his area scores ({parts}), ranked among {int(r.ovr_n_peers)} {noun} with 900+ minutes in {x.season}, "
                     "rounded and capped at 99. Each area score is the mean percentile of its measures (risk measures flipped so higher = better); "
                     "only measures that repeat reliably for his position are used, with the version adjusted for opponent touches where there is one. "
                     f"90% range ({int(r.ovr_lo90)}-{int(r.ovr_hi90)}) from resampling his matches. Descriptive rating; weights are a design choice set "
                     "before results (config/ovr_v2.json" + ("; amendment 1, post-hoc: config/ovr_v2_amendment_1.json" if ver["key"] == "v2-a1" else "") + ").")}


def hybrid_note(x) -> str | None:
    sh = _f(x.get("share"))
    if sh is None or sh >= 0.5 or not isinstance(x.get("second_group"), str):
        return None
    return (f"Hybrid: {round(100 * sh)}% of his minutes as a {v3.GROUP_NOUN[x.group]}; also plays {v3.GROUP_NOUN[x.second_group]} "
            f"({round(100 * float(x.second_share))}%). Judged on {v3.GROUP_NOUN[x.group]} measures.")


def profile(pid: int, season: str | None = None) -> dict:
    x, seasons = unit_row(pid, season)
    if x is None:
        raise HTTPException(404, "no position unit for this player")
    g = x.group
    G = d33().rel["groups"][g]
    peers = pool(x.season, g)
    used = [measure(x, k, s, peers) for k, s in G["used"].items()]
    noisy = [measure(x, k, s, peers, noisy=True) for k, s in G["noisy"].items()]
    gkr = None
    if g == "GK":
        gkr = gk_range(x)
        for m in used + noisy:
            if m["key"] == "gk_goals_prevented_p90":
                m["range"] = gkr
                m["noisy_season"] = "noisy over one season"
                m["reliability_word"] = "noisy over one season"
    judged = [m for m in used if m["bar"] is not None and not m["context"]]
    strengths = sorted([m for m in judged if m["role"] == "strength"], key=lambda m: -m["bar"])[:5]
    risks = sorted([m for m in judged if m["role"] == "risk"], key=lambda m: m["bar"])[:2]
    cats = []
    for c in d33().cats:
        ms = [m for m in used if m["category"] == c]
        if ms:
            cats.append({"category": c, "measures": ms})
    small = float(x.minutes) < PEER_MIN
    return {"player_id": int(pid), "name": x.player_name, "team": x.team, "team_id": int(x.team_id), "season": x.season, "seasons": seasons,
            "group": g, "noun": v3.GROUP_NOUN[g], "plural": v3.GROUP_PLURAL[g], "minutes": float(x.minutes), "age": _f(x.get("age")),
            "small_sample": small, "small_sample_text": "small sample: under 900 minutes" if small else None,
            "pool_n": int(len(peers)), "pool_text": pool_text(x.season, g, len(peers)),
            "small_pool": small_pool(len(peers)), "small_pool_text": small_pool_text(g, len(peers)) if small_pool(len(peers)) else None,
            "title": f"Position profile – {v3.GROUP_NOUN[g]}", "hybrid_note": hybrid_note(x),
            "strengths": strengths, "risks": risks, "categories": cats, "used": used, "noisy": noisy,
            "counts": {"used": len(used), "noisy": len(noisy)}, "gk_goals_prevented": gkr, "ovr": ovr_explain(x),
            "rule": "percentile = 100 x (peers below + half of peers equal) / peers; peers = same position group, same season, 900+ minutes"}


# ---------------------------------------------------------------------------------------------- compare (G5)
def compare(ids: list[int], season: str | None = None) -> dict:
    ids = [i for i in ids if i][:3]
    if not ids:
        raise HTTPException(400, "no players")
    x0, _ = unit_row(ids[0], season)
    if x0 is None:
        raise HTTPException(404, "no position unit for the first player")
    season, g = x0.season, x0.group
    G = d33().rel["groups"][g]
    peers = pool(season, g)
    cols, warns = [], []
    for pid in ids:
        U = d33().U
        r = U[(U.player_id == pid) & (U.season == season)]
        if r.empty:
            nm = srv.store().player_name.get(pid, str(pid))
            cols.append({"player_id": pid, "name": nm, "short": nm.split()[-1], "missing": True,
                         "note": f"No {season} unit", "values": {}})
            continue
        x = r.sort_values("minutes").iloc[-1]
        vals = {k: measure(x, k, s, peers) for k, s in G["used"].items()}
        c = {"player_id": int(pid), "name": x.player_name, "short": x.player_name.split()[-1], "team": x.team, "team_id": int(x.team_id),
             "group": x.group, "minutes": float(x.minutes), "small_sample": float(x.minutes) < PEER_MIN, "values": vals}
        if x.group != g:
            c["warning"] = f"{x.player_name.split()[-1]} is compared using {v3.GROUP_NOUN[g]} measures (his position: {v3.GROUP_NOUN[x.group]})."
            warns.append(c["warning"])
        cols.append(c)
    rows, leads = [], {c["player_id"]: 0 for c in cols}
    for k, s in G["used"].items():
        cells = [c["values"].get(k) for c in cols]
        lead = None
        if s.get("role") != "context":
            bars = [(m["bar"], c["player_id"]) for m, c in zip(cells, cols) if m and m["bar"] is not None]
            if len(bars) >= 2:
                best = max(b for b, _ in bars)
                top = [p for b, p in bars if b == best]
                if len(top) == 1:
                    lead = top[0]
                    leads[lead] += 1
        any_m = next((m for m in cells if m), None) or measure(x0, k, s, peers)
        rows.append({"key": k, "label": label(k), "category": any_m["category"], "context": s.get("role") == "context",
                     "flipped": s.get("direction") == "higher is bad", "reliability": any_m["reliability"], "reliability_word": any_m["reliability_word"],
                     "leader": lead, "cells": [None if m is None else {"value_text": m["value_text"], "value": m["value"], "percentile": m["percentile"],
                                                                         "bar": m["bar"]} for m in cells]})
    judged = sum(1 for r in rows if not r["context"])
    present = [c for c in cols if not c.get("missing")]
    summary = "; ".join(f"{c['short']} leads on {leads[c['player_id']]} of {judged} measures" for c in present)
    if small_pool(len(peers)):
        summary = f"{small_pool_text(g, len(peers))}: values only, no leader."
    for c in cols:
        c.pop("values", None)
    return {"season": season, "group": g, "noun": v3.GROUP_NOUN[g], "players": cols, "rows": rows, "leads": {str(k): v for k, v in leads.items()},
            "judged": judged, "n_context": len(rows) - judged, "summary": summary, "warnings": warns,
            "pool_text": pool_text(season, g, len(peers)),
            "small_pool_text": small_pool_text(g, len(peers)) if small_pool(len(peers)) else None,
            "note": f"Measures for a {v3.GROUP_NOUN[g]} (the first player's position). Context measures have no leader."}


# ---------------------------------------------------------------------------------------------- players table (G6)
def players_table(group: str = "DM/CM", season: str = "2025-26", age_min: int | None = None, age_max: int | None = None,
                  min_minutes: int = 0) -> dict:
    R = d33().rel
    if group not in R["groups"]:
        raise HTTPException(400, "unknown position group")
    U = d33().U
    seasons = sorted(U.season.unique())
    if season not in seasons:
        raise HTTPException(400, "unknown season")
    G = R["groups"][group]
    peers = pool(season, group)
    d = U[(U.season == season) & (U.group == group) & (U.minutes >= min_minutes)]
    if age_min is not None:
        d = d[d.age >= age_min]
    if age_max is not None:
        d = d[d.age <= age_max]
    keys = list(G["used"])
    cols = [{"key": k, "label": label(k), "flipped": G["used"][k].get("direction") == "higher is bad", "context": G["used"][k].get("role") == "context",
             "card": k in R["card_attributes"].get(group, [])} for k in keys]
    rows = []
    P = d33().par
    for x in d.sort_values("minutes", ascending=False).drop_duplicates("player_id").itertuples(index=False):
        xs = pd.Series(x._asdict())
        k3 = (season, int(x.player_id), int(x.team_id))
        par = _f(P.PAR.get(k3)) if k3 in P.index else None
        cells = {}
        for k in keys:
            m = measure(xs, k, G["used"][k], peers)
            cells[k] = {"v": m["value"], "t": m["value_text"], "p": m["percentile"], "b": m["bar"]}
        Rt = d33().ratings                                             # v4.2: OVR = OVR v2 (no value in a small pool)
        ovr = _f(Rt.ovr.get(k3)) if k3 in Rt.index and not small_pool(len(peers)) else None
        rows.append({"player_id": int(x.player_id), "name": x.player_name, "team": x.team, "team_id": int(x.team_id), "age": _f(x.age),
                     "minutes": float(x.minutes), "small_sample": float(x.minutes) < PEER_MIN, "par": par, "ovr": ovr, "cells": cells})
    return {"group": group, "noun": v3.GROUP_NOUN[group], "plural": v3.GROUP_PLURAL[group], "season": season, "seasons": seasons,
            "groups": list(R["groups"]), "columns": cols, "default_columns": R["card_attributes"].get(group, []), "rows": rows,
            "n": len(rows), "pool_text": pool_text(season, group, len(peers)),
            "small_pool_text": small_pool_text(group, len(peers)) if small_pool(len(peers)) else None,
            "par_label": "PAR: points above a fringe player (league standard), this season, at his club"}


# ---------------------------------------------------------------------------------------------- club-specific values (H3)
def club_values(pid: int) -> dict:
    V = v3.v3()
    if V.cv is None or pid not in V.cv.index.get_level_values(0):
        return {"player_id": pid, "rows": [], "note": "No club-specific values: they need a 2025-26 unit with 900+ minutes."}
    d = V.cv.loc[pid].reset_index()
    noun = v3.GROUP_NOUN[d.group.iloc[0]]
    rows = []
    for r in d.itertuples(index=False):
        takes = json.loads(r.takes) if isinstance(r.takes, str) else []
        gap = bool(r.formation_gap)
        role = "current club" if r.is_current else ("no slot" if gap else r.label)
        disp = ", ".join(t["name"] for t in takes) if takes else ""
        rows.append({"team_id": int(r.team_id), "team": r.team, "is_current": bool(r.is_current), "formation_gap": gap,
                     "points": None if (gap or r.is_current) else _f(r.club_points), "lo90": None if gap or r.is_current else _f(r.club_points_lo90),
                     "hi90": None if gap or r.is_current else _f(r.club_points_hi90), "ppg": _f(r.ppg), "minutes": None if gap else _f(r.minutes),
                     "role": role, "displaces": disp,
                     "text": (f"No {noun} slot in their formation" if gap else "his current club" if r.is_current
                              else f"{r.label}; takes minutes from {disp}" if disp else r.label)})
    key = lambda e: (0 if e["points"] is not None else 1 if e["is_current"] else 2, -(e["points"] or 0))  # noqa: E731
    rows.sort(key=key)
    vals = [e["points"] for e in rows if e["points"] is not None]
    return {"player_id": pid, "noun": noun, "rows": rows, "n": len(rows), "best": rows[0] if vals else None,
            "source": "club value v1, post-hoc amendment 2 (app/data/club_value/amendment2/club_value.parquet); the simulator and club pages read the same file",
            "verdict": "DESCRIPTIVE", "copy": v3.CLUB_VALUE_COPY,
            "unit": "extra league points a season at that club (club points per goal x goals he adds over who he displaces)"}


def register(app, server_module):
    global srv, v3
    srv = server_module
    import v3 as _v3
    v3 = _v3
    js = server_module.js

    @app.get("/v33/profile/{pid}")
    def _profile(pid: int, season: str | None = None):
        return js(profile(pid, season))

    @app.get("/v33/compare")
    def _compare(ids: str = Query(..., max_length=60), season: str | None = None):
        try:
            L = [int(t) for t in ids.split(",") if t.strip()]
        except ValueError:
            raise HTTPException(400, "ids must be player ids")
        return js(compare(L, season))

    @app.get("/v33/players")
    def _players(group: str = "DM/CM", season: str = "2025-26", age_min: int | None = None, age_max: int | None = None, min_minutes: int = 0):
        return js(players_table(group, season, age_min, age_max, min_minutes))

    @app.get("/v33/club-values/{pid}")
    def _cv(pid: int):
        return js(club_values(pid))
