"""v6.4: spending bands (config/club_budgets_v1.json) and Signing Scores (config/signing_score_v1.json).

Reads only existing outputs (club value amendment 2, the market file, v6 tactic fit and team tactics, OVR v3 key measures, the PAR club
tables). Writes app/data/v64/budgets.json, app/data/v64/shortlists.json and the override template
data/market/club_budgets_override_template.csv. Nothing is fetched from the internet; no model output is changed.

    python app/build_data_v64.py
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

APP = Path(__file__).resolve().parent
ROOT = APP.parent
sys.path.insert(0, str(APP))

import v3 as V3M  # noqa: E402
import server as srv  # noqa: E402

DST = APP / "data" / "v64"
BUD = json.loads((ROOT / "config" / "club_budgets_v1.json").read_text(encoding="utf-8"))
SIG = json.loads((ROOT / "config" / "signing_score_v1.json").read_text(encoding="utf-8"))
HASHES = json.loads((ROOT / "config" / "v6_4_config_hashes.json").read_text(encoding="utf-8"))
OVERRIDE = ROOT / BUD["overrides"]["file"]
TEMPLATE = ROOT / "data" / "market" / "club_budgets_override_template.csv"
GROUPS = ["GK", "CB", "FB", "DM/CM", "AM", "W", "ST"]
TACTICS = ["HIGH_PRESS_433", "LOW_BLOCK_541", "COUNTER_442"]          # tie order (config)
TACTIC_LABEL = {"HIGH_PRESS_433": "High press 4-3-3", "LOW_BLOCK_541": "Low block 5-4-1", "COUNTER_442": "Counter-attacking (style only)"}
SLOT_LABEL = {"GK": "goalkeeper", "CB": "centre-back", "FB": "full-back", "WB": "wing-back", "CM": "central midfielder", "W": "winger",
              "WM": "wide midfielder", "ST": "striker"}
STYLE_LABEL = {"def_height_m": "defensive height", "press_share": "share of defending in the attacking third", "pass_length_m": "pass length",
               "long_pass_share": "share of long passes", "pass_forward_m": "directness (forward distance per pass)", "cross_share": "share of crosses",
               "carry_share": "share of carries", "aerial_share": "share of aerial duels", "tempo_s": "time on the ball",
               "own_third_share": "share of actions in his own third", "final_third_share": "share of actions in the final third",
               "box_share": "share of actions in the box"}


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def f(x, d=None):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return d
    return d if np.isnan(x) else x


def pct_rank(vals: list) -> list:
    """config: 100 x (others below + half of others equal) / others; a lone candidate scores 50; None stays None"""
    idx = [i for i, v in enumerate(vals) if v is not None]
    out = [None] * len(vals)
    n = len(idx)
    for i in idx:
        if n == 1:
            out[i] = 50.0
            continue
        v = vals[i]
        below = sum(1 for j in idx if j != i and vals[j] < v)
        eq = sum(1 for j in idx if j != i and vals[j] == v)
        out[i] = 100.0 * (below + 0.5 * eq) / (n - 1)
    return out


# --------------------------------------------------------------------------------------------------------------- inputs
def load():
    V = V3M.v3()
    M = V3M.market_data()
    CV = pd.read_parquet(APP / "data" / "club_value" / "amendment2" / "club_value.parquet")
    units = pd.read_parquet(ROOT / "data" / "positions" / "units.parquet")
    m2526 = units[units.season == "2025-26"].groupby("player_id").minutes.sum()
    P = srv.store_par()
    clubs = P.clubs
    pl2526 = set(clubs[clubs.season == "2025-26"].team_id)
    tbl = clubs[clubs.season == "2026-27"].set_index("team_id")["rank"].astype(int).to_dict()
    TF = pd.read_parquet(ROOT / "data" / "v6" / "tactic_fit_a2.parquet")
    teams6 = json.loads((APP / "data" / "v6" / "teams.json").read_text(encoding="utf-8"))
    ovr = pd.read_parquet(APP / "data" / "ovr_v3" / "ovr_v3.parquet")
    km = json.loads((APP / "data" / "ovr_v3" / "key_measures_v1.json").read_text(encoding="utf-8"))["rules"]["groups"]
    labels = json.loads((APP / "content" / "metric_labels.json").read_text(encoding="utf-8"))["metrics"]
    return V, M, CV, m2526, P, pl2526, tbl, TF, teams6, ovr, km, labels


# --------------------------------------------------------------------------------------------------------------- bands
def bands(V, M, CV, m2526, pl2526, tbl):
    names = {int(t): str(n) for t, n in CV[["team_id", "team"]].drop_duplicates().itertuples(index=False)}
    out = {}
    for tid, team in sorted(names.items(), key=lambda x: x[1]):
        rows = CV[CV.team_id == tid]
        squad = set(int(p) for p in rows[rows.is_current].player_id)
        for d in rows.depth:
            squad |= {int(x["player_id"]) for x in json.loads(d)}
        promoted = tid not in pl2526
        use = sorted(p for p in squad if promoted or float(m2526.get(p, 0.0)) >= 900)
        vals, wages = [], []
        for p in use:
            e = M["players"].get(str(p))
            if e and e.get("market_value_gbp") is not None:
                vals.append(e["market_value_gbp"] / 1e6)
                if e.get("weekly_wage") is not None and not e.get("wage_missing"):
                    wages.append(float(e["weekly_wage"]))
        q = BUD["fee_ceiling"]["percentile"]
        fee = BUD["fee_ceiling"]["multiplier"] * float(np.percentile(vals, q)) if len(vals) >= BUD["min_squad_values"] else None
        wag = BUD["wage_ceiling"]["multiplier"] * float(np.percentile(wages, BUD["wage_ceiling"]["percentile"])) if len(wages) >= BUD["min_squad_values"] else None
        out[tid] = {"team_id": tid, "team": team, "promoted": promoted, "league_position": tbl.get(tid), "squad": sorted(squad),
                    "squad_used": use, "n_values": len(vals), "n_wages": len(wages),
                    "p90_value_gbp_m": float(np.percentile(vals, q)) if vals else None,
                    "p90_wage_gbp_week": float(np.percentile(wages, BUD["wage_ceiling"]["percentile"])) if wages else None,
                    "fee_ceiling_gbp_m": fee, "wage_ceiling_gbp_week": wag, "fee_method": "derived" if fee is not None else None,
                    "wage_method": "derived" if wag is not None else None}
    # fallback: median of same-third clubs (none expected; kept for the rule)
    third = lambda r: 0 if r <= 7 else 1 if r <= 14 else 2  # noqa: E731
    for k, meth in (("fee_ceiling_gbp_m", "fee_method"), ("wage_ceiling_gbp_week", "wage_method")):
        for b in out.values():
            if b[k] is None:
                peers = [o[k] for o in out.values() if o[meth] == "derived" and o["league_position"] and third(o["league_position"]) == third(b["league_position"])]
                b[k], b[meth] = float(np.median(peers)), "fallback"
    derived = {tid: (b["fee_ceiling_gbp_m"], b["wage_ceiling_gbp_week"]) for tid, b in out.items()}
    # user overrides
    if OVERRIDE.exists():
        with OVERRIDE.open(encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                b = next((o for o in out.values() if o["team"] == r["club"].strip()), None)
                if b is None:
                    continue
                if f(r.get("fee_ceiling_gbp_m")) is not None:
                    b["fee_ceiling_gbp_m"], b["fee_method"] = f(r["fee_ceiling_gbp_m"]), "user"
                if f(r.get("wage_ceiling_gbp_week")) is not None:
                    b["wage_ceiling_gbp_week"], b["wage_method"] = f(r["wage_ceiling_gbp_week"]), "user"
                b["override"] = {"source": r.get("source") or None, "date": r.get("date") or None}
    order = sorted(out.values(), key=lambda b: -b["fee_ceiling_gbp_m"])
    for i, b in enumerate(order, 1):
        b["band_rank"] = i
        b["top_third"] = i <= BUD["fee_floor"]["top_third_ranks"]
        b["fee_floor_gbp_m"] = BUD["fee_floor"]["share_of_fee_ceiling"] * b["fee_ceiling_gbp_m"] if b["top_third"] else None
        b["method_label"] = ("set by user" if "user" in (b["fee_method"], b["wage_method"]) else
                             BUD["fallback"]["label"] if "fallback" in (b["fee_method"], b["wage_method"]) else BUD["labels"]["derived"])
    return out, derived


def write_template(out, derived):
    TEMPLATE.parent.mkdir(parents=True, exist_ok=True)
    with TEMPLATE.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(BUD["overrides"]["columns"])
        for tid, b in sorted(out.items(), key=lambda x: x[1]["team"]):
            fee, wag = derived[tid]
            w.writerow([b["team"], f"{fee:.1f}", f"{wag:.0f}", "derived (template: replace with your own figure)", ""])


# --------------------------------------------------------------------------------------------------------------- per player
def main_tactic(teams6, tid):
    c = {t: 0 for t in TACTICS}
    for s in ("2025-26", "2026-27"):
        e = teams6.get(f"{s}:{tid}", {}).get("tactics") or {}
        for t in TACTICS:
            c[t] += int((e.get("counts") or {}).get(t, 0))
    best = max(TACTICS, key=lambda t: (c[t], -TACTICS.index(t)))
    return {"tactic": best, "label": TACTIC_LABEL[best], "counts": c, "matches": sum(c.values())}


def fit_row(TFi, pid, team0, tactic):
    """his 2025-26 row at his main (pool) club, else his latest season (most minutes); best slot for the tactic"""
    x = TFi.get((pid, tactic))
    if x is None or not len(x):
        return None
    a = x[(x.season == "2025-26") & (x.team_id == team0)] if team0 is not None else x[x.season == "2025-26"].sort_values("minutes", ascending=False).head(1)
    if not len(a):
        last = x.season.max()
        a = x[x.season == last].sort_values("minutes", ascending=False).head(1)
    r = a.iloc[0]
    if bool(r.too_few) or f(r.fit) is None:
        return None
    hd = lambda z: [{"measure": y["measure"], "label": STYLE_LABEL.get(y["measure"], y["measure"]), "z": round(y["z"], 2),  # noqa: E731
                     "template_z": round(y["template_z"], 2)} for y in json.loads(z)]
    return {"fit": round(float(r.fit), 1), "fit_lo": f(r.fit_lo), "fit_hi": f(r.fit_hi), "slot": r.slot, "slot_label": SLOT_LABEL.get(r.slot, r.slot),
            "season": r.season, "team": r.team, "helps": hd(r.helps), "hurts": hd(r.hurts)}


def ovr_row(OV, pid, group):
    x = OV.get(pid)
    if x is None:
        return None
    for s in ("2025-26", "2026-27", "2024-25"):
        a = x[(x.season == s) & (x.group == group)]
        if not len(a):
            a = x[x.season == s]
        if len(a):
            return a.sort_values("minutes", ascending=False).iloc[0]
    return None


def measures(OV, km, labels, pid, group, takes):
    """his key measures vs the players he'd replace (minutes-weighted over 'takes'), 2025-26 rows; direction-adjusted"""
    me = ovr_row(OV, pid, group)
    if me is None or not takes:
        return None
    them = [(t, ovr_row(OV, int(t["player_id"]), group)) for t in takes if t.get("minutes", 0) > 0]
    them = [(t, r) for t, r in them if r is not None]
    if not them:
        return None
    dirs = {k["metric"]: k for k in km.get(group, [])}
    rows = []
    for i in range(6):
        m = me.get(f"k{i}::metric")
        if not isinstance(m, str) or m not in dirs or f(me.get(f"k{i}::value")) is None:
            continue
        num = {"v": 0.0, "lo": 0.0, "hi": 0.0}
        wsum = 0.0
        for t, r in them:
            j = next((j for j in range(6) if r.get(f"k{j}::metric") == m and f(r.get(f"k{j}::value")) is not None), None)
            if j is None:
                continue
            w = float(t["minutes"])
            num["v"] += w * float(r[f"k{j}::value"])
            num["lo"] += w * f(r[f"k{j}::lo90"], float(r[f"k{j}::value"]))
            num["hi"] += w * f(r[f"k{j}::hi90"], float(r[f"k{j}::value"]))
            wsum += w
        if wsum <= 0:
            continue
        sign = -1.0 if ("bad" in dirs[m]["direction"] or "lower is good" in dirs[m]["direction"]) else 1.0
        sd = f(me.get(f"k{i}::ref_sd")) or 1.0
        hv, hlo, hhi = float(me[f"k{i}::value"]), f(me[f"k{i}::lo90"], float(me[f"k{i}::value"])), f(me[f"k{i}::hi90"], float(me[f"k{i}::value"]))
        tv, tlo, thi = num["v"] / wsum, num["lo"] / wsum, num["hi"] / wsum
        z = sign * (hv - tv) / sd
        better = z > 0
        clearly = (hlo > thi) if (better and sign > 0) or (not better and sign < 0) else (hhi < tlo)
        lab = labels.get(m, {})
        rows.append({"metric": m, "label": lab.get("label") or dirs[m]["named"], "named": dirs[m]["named"], "unit": lab.get("unit"),
                     "direction": dirs[m]["direction"], "role": dirs[m]["role"], "his": hv, "his_lo": hlo, "his_hi": hhi, "their": tv, "their_lo": tlo,
                     "their_hi": thi, "diff_sd": z, "clearly": bool(clearly), "his_season": str(me.season)})
    if not rows:
        return None
    rows.sort(key=lambda r: -r["diff_sd"])
    return {"better": [r for r in rows if r["diff_sd"] > 0][:3], "weaker": sorted([r for r in rows if r["diff_sd"] < 0], key=lambda r: r["diff_sd"])[:2],
            "n": len(rows), "replaced": [{"player_id": int(t["player_id"]), "name": t["name"], "minutes": float(t["minutes"])} for t, _ in them]}


def risk_parts(e, mins_2526, age, no_min):
    R = {}
    R["age"] = 100 if age is not None and age <= 29 else 60 if age is not None and age <= 31 else 20 if age is not None else None
    if not e.get("contract_expiry"):
        R["contract"] = 70
    elif e.get("contract_status") == "contract date out of date" or (e.get("contract_months") is not None and e["contract_months"] <= 12):
        R["contract"] = 40
    else:
        R["contract"] = 100
    R["sample"] = 100 if mins_2526 >= 1800 else 70 if mins_2526 >= 900 else 30
    R["no_2026_27_minutes"] = 0 if no_min else 100
    vals = [v for v in R.values() if v is not None]
    return R, float(np.mean(vals))


def afford(fee_m: float, wage_week, fee_ceiling: float, wage_ceiling: float) -> str | None:
    """config: 'within' (both under the ceilings), 'stretch' (both under 1.25 x), else None (not recommended); a missing wage: fee only"""
    sm = BUD["affordability"]["stretch_multiplier"]
    if fee_m <= fee_ceiling and (wage_week is None or wage_week <= wage_ceiling):
        return "within"
    if fee_m <= sm * fee_ceiling and (wage_week is None or wage_week <= sm * wage_ceiling):
        return "stretch"
    return None


def floor_ok(band: dict, total_cost_gbp: float, label: str) -> bool:
    """config: top-third clubs only get players costing at least 10% of their fee ceiling (fee + a year's wages) or who would start"""
    return (not band["top_third"]) or total_cost_gbp / 1e6 >= band["fee_floor_gbp_m"] or label == "starter"


def build():
    V, M, CV, m2526, P, pl2526, tbl, TF, teams6, ovr, km, labels = load()
    B, derived = bands(V, M, CV, m2526, pl2526, tbl)
    write_template(B, derived)
    pool = V.pool.set_index("player_id")
    TFi = {k: g for k, g in TF[TF.best_slot].groupby(["player_id", "tactic"])}
    OV = {int(k): g for k, g in ovr.groupby("player_id")}
    big6 = set(V.cfg["big_six"])
    W = SIG["weights"]
    pos = P.pos
    flags = {int(x["player_id"]): x for x in M.get("flags_table", [])}
    # per player facts (club independent)
    facts = {}
    for pid in pool.index:
        e = M["players"].get(str(int(pid)))
        if not e or e.get("market_value_gbp") is None:
            continue
        r = pool.loc[pid]
        now = V3M.club_now(int(pid), r.team)
        no_min = V3M.current_club(int(pid)) is None
        age = f(e.get("age"), f(r.age))
        mins = float(m2526.get(int(pid), 0.0))
        wage = None if e.get("wage_missing") or e.get("weekly_wage") is None else float(e["weekly_wage"])
        fee = float(e["market_value_gbp"])
        total = fee + (52 * wage if wage is not None else 0.0)
        R, risk = risk_parts(e, mins, age, no_min)
        cc = V3M.contract_cell(e)
        fl = flags.get(int(pid))
        facts[int(pid)] = {"player_id": int(pid), "name": r.player_name, "initials": V3M.initials(r.player_name), "group": r.group,
                           "team_2025_26": r.team, "team_id_2025_26": int(r.team_id), "club_now": now["club"], "club_now_source": now["source"],
                           "age": age, "minutes_2025_26": mins, "fee_gbp": fee, "weekly_wage_gbp": wage, "annual_wage_gbp": 52 * wage if wage is not None else None,
                           "total_cost_gbp": total, "wage_missing": wage is None, "value_source": e.get("value_source"), "value_date": e.get("value_date"),
                           "wage_source": e.get("wage_source"), "contract_until": cc["contract_until"], "contract_year": cc["contract_year"],
                           "contract_months": cc["contract_months"], "contract_expiry": e.get("contract_expiry"),
                           "contract_out_of_date": e.get("contract_status") == "contract date out of date",
                           "no_2026_27_minutes": no_min, "no_minutes_text": V3M.no_minutes_text(fl) if (fl and no_min) else ("No 2026-27 minutes" if no_min else None),
                           "market_flag": fl["flags"] if fl else None, "risk_parts": R, "risk": risk}
    clubs_out = {}
    for tid, b in B.items():
        team = b["team"]
        tac = main_tactic(teams6, tid)
        C = CV[(CV.team_id == tid)]
        seasons = sorted(pos[pos.team_id == tid].season.unique())
        season = "2025-26" if "2025-26" in seasons else seasons[-1]
        pp = pos[(pos.team_id == tid) & (pos.season == season)].set_index("group")
        gaps = set(C[C.formation_gap].group)
        ranked = pp[pp.ranked & ~pp.index.isin(gaps)].sort_values("points_per38")
        weakest = list(ranked.index[:3])
        rest = [g for g in ranked.index if g not in weakest] + [g for g in GROUPS if g not in ranked.index]
        sections = []
        for g in weakest + rest:
            gp = f(pp.points_per38.get(g)) if g in pp.index else None
            rows = C[(C.group == g) & ~C.is_current & ~C.formation_gap]
            cands, excluded = [], {"no_value": 0, "at_club": 0, "beyond": 0, "fee_floor": 0}
            for x in rows.itertuples():
                pid = int(x.player_id)
                fa = facts.get(pid)
                if fa is None:
                    excluded["no_value"] += 1
                    continue
                if pid in b["squad"] or fa["club_now"] == team:
                    excluded["at_club"] += 1
                    continue
                aff = afford(fa["fee_gbp"] / 1e6, fa["weekly_wage_gbp"], b["fee_ceiling_gbp_m"], b["wage_ceiling_gbp_week"])
                if aff is None:
                    excluded["beyond"] += 1
                    continue
                if not floor_ok(b, fa["total_cost_gbp"], x.label):
                    excluded["fee_floor"] += 1
                    continue
                takes = json.loads(x.takes)
                fit = None if g == "GK" else fit_row(TFi, pid, fa["team_id_2025_26"], tac["tactic"])
                if fit:
                    rf = [(t, fit_row(TFi, int(t["player_id"]), None, tac["tactic"])) for t in takes if t.get("minutes", 0) > 0]
                    rf = [(t, r_) for t, r_ in rf if r_]
                    wsum = sum(float(t["minutes"]) for t, _ in rf)
                    fit["replaced"] = [{"player_id": int(t["player_id"]), "name": t["name"], "minutes": float(t["minutes"]), "fit": r_["fit"],
                                        "slot_label": r_["slot_label"]} for t, r_ in rf]
                    fit["replaced_fit"] = (sum(float(t["minutes"]) * r_["fit"] for t, r_ in rf) / wsum) if wsum > 0 else None
                cp = float(x.club_points)
                cands.append({**{k: fa[k] for k in fa}, "affordability": aff, "club_points": cp, "club_points_lo90": float(x.club_points_lo90),
                              "club_points_hi90": float(x.club_points_hi90), "minutes_here": float(x.minutes), "minutes_here_lo90": f(x.minutes_lo90),
                              "minutes_here_hi90": f(x.minutes_hi90), "role": x.label,
                              "takes": [{"player_id": int(t["player_id"]), "name": t["name"], "minutes": float(t["minutes"]),
                                         "ranked_above": bool(t.get("ranked_above"))} for t in takes if t.get("minutes", 0) > 0],
                              "fit": fit, "fit_note": "no style fit for goalkeepers" if g == "GK" else (None if fit else "no style fit available"),
                              "vfm": cp / (fa["total_cost_gbp"] / 1e7), "measures": measures(OV, km, labels, pid, g, takes)})
            pi = pct_rank([c["club_points"] for c in cands])
            ps = pct_rank([c["fit"]["fit"] if c["fit"] else None for c in cands])
            pv = pct_rank([c["vfm"] for c in cands])
            pr = pct_rank([c["risk"] for c in cands])
            for c, a, s_, v_, r_ in zip(cands, pi, ps, pv, pr):
                comp = {"impact": a, "style_fit": s_, "value_for_money": v_, "risk": r_}
                ws = {k: W[k] for k in W if comp[k] is not None}
                c["components"] = {k: (round(v, 1) if v is not None else None) for k, v in comp.items()}
                c["weights_used"] = {k: ws[k] / sum(ws.values()) for k in ws}
                c["score"] = sum(comp[k] * ws[k] for k in ws) / sum(ws.values())
            cands.sort(key=lambda c: (-c["score"], -c["club_points"], c["name"]))
            for i, c in enumerate(cands, 1):
                c["rank"] = i
            el = cands
            lists = {
                "bargains": [c["player_id"] for c in sorted(el, key=lambda c: (-c["vfm"], c["name"]))[:3]],
                "hidden_gems": [c["player_id"] for c in sorted([c for c in el if c["age"] is not None and c["age"] < 25 and c["club_now"] not in big6],
                                                               key=lambda c: (-c["club_points"], c["name"]))[:2]],
                "most_points": [c["player_id"] for c in sorted(el, key=lambda c: (-c["club_points"], c["name"]))[:3]]}
            sections.append({"group": g, "weakest": g in weakest, "formation_gap": g in gaps, "ranked": bool(g in pp.index and pp.ranked.get(g)),
                             "points_per38": gp, "gap_season": season, "candidates": cands, "lists": lists, "excluded": excluded,
                             "n_rows": int(len(rows))})
        clubs_out[str(tid)] = {"team_id": tid, "team": team, "band": {k: v for k, v in b.items() if k not in ("squad", "squad_used")},
                               "squad_n": len(b["squad"]), "squad_used_n": len(b["squad_used"]), "main_tactic": tac, "gap_season": season,
                               "weakest": weakest, "sections": sections}
    DST.mkdir(parents=True, exist_ok=True)
    meta = {"config_hashes": {"club_budgets_v1.json": sha(ROOT / "config" / "club_budgets_v1.json"),
                              "signing_score_v1.json": sha(ROOT / "config" / "signing_score_v1.json")},
            "market_sha256": sha(APP / "data" / "market" / "bargains.json"), "override_used": OVERRIDE.exists(),
            "label": SIG["label"], "weights": SIG["weights"], "budget_rule": BUD["fee_ceiling"]["rule"] + "; " + BUD["wage_ceiling"]["rule"],
            "big_six": sorted(big6)}
    assert meta["config_hashes"]["club_budgets_v1.json"] == HASHES["sha256"]["config/club_budgets_v1.json"], "budget config changed"
    assert meta["config_hashes"]["signing_score_v1.json"] == HASHES["sha256"]["config/signing_score_v1.json"], "signing score config changed"
    (DST / "budgets.json").write_text(json.dumps({"meta": meta, "clubs": {str(k): {kk: vv for kk, vv in b.items()} for k, b in B.items()}},
                                                 ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    (DST / "shortlists.json").write_text(json.dumps({"meta": meta, "clubs": clubs_out}, ensure_ascii=False, separators=(",", ":"), default=float),
                                         encoding="utf-8")
    return B, clubs_out


if __name__ == "__main__":
    B, S = build()
    print(f"{'club':20s} pos rank  n_val n_wag  P90val  fee_ceil  P90wage  wage_ceil  floor   method")
    for b in sorted(B.values(), key=lambda b: b["band_rank"]):
        print(f"{b['team']:20s} {b['league_position']!s:>3} {b['band_rank']:>4} {b['n_values']:>6} {b['n_wages']:>5} {b['p90_value_gbp_m']:7.1f} "
              f"{b['fee_ceiling_gbp_m']:9.1f} {b['p90_wage_gbp_week']:8.0f} {b['wage_ceiling_gbp_week']:10.0f} "
              f"{(b['fee_floor_gbp_m'] or 0):6.1f}   {b['method_label']}{' (promoted: whole squad)' if b['promoted'] else ''}")
    for tid, c in S.items():
        print(c["team"], c["main_tactic"]["label"], [(s["group"], len(s["candidates"]), s["excluded"]) for s in c["sections"]][:3])
    print("size", (DST / "shortlists.json").stat().st_size)
