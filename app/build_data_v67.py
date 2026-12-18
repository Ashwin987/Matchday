"""v6.7: every player x club record for the "At another club" panels, club role profiles and club role fit (config/club_role_fit_v1.json).

Reads only existing outputs: club value amendment 2, the v6.4 bands and shortlists (app/data/v64, unchanged), the market file, v6.1 style
measures and tactic fit (data/v6), OVR v3 key measures, PAR and the club pages' style tags. Points, Signing Scores, affordability, tactic fit
and key-measure comparisons use the v6.4 code (app/build_data_v64.py functions). Writes app/data/v67/ only:
    clubs.json          per club: main tactic, style cluster and tags, role profiles per position group with the players behind them
    players/<pid>.json  per player: his style profile and one record per club (20)
    check.json          counts and the club role fit distribution
Nothing is fetched; no model output is changed.

    python app/build_data_v67.py
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

APP = Path(__file__).resolve().parent
ROOT = APP.parent
sys.path.insert(0, str(APP))
sys.path.insert(0, str(ROOT / "src"))

import build_data_v64 as B64  # noqa: E402
import v3 as V3M  # noqa: E402
from v6_amend2 import SUMS, measures_from_sums, shape_fit  # noqa: E402

DST = APP / "data" / "v67"
CFG_FILE = ROOT / "config" / "club_role_fit_v1.json"
HASHES = json.loads((ROOT / "config" / "v6_7_config_hashes.json").read_text(encoding="utf-8"))
FULL = ["2025-26", "2024-25"]                       # most recent full season first


def canon(o) -> bytes:
    return json.dumps(o, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def config() -> dict:
    d = json.loads(CFG_FILE.read_text(encoding="utf-8"))
    got = hashlib.sha256(canon(d["rules"])).hexdigest()
    exp = HASHES["rules_hash"]["config/club_role_fit_v1.json [rules]"]
    if got != d["settings_sha256"] or got != exp:
        raise SystemExit(f"config/club_role_fit_v1.json rules hash mismatch: {got}")
    return d["rules"]


R = config()
MG = R["measures"]["measures_by_group"]
MIN_MIN = R["club_role_profile"]["min_minutes"]
TZ = R["measure_comparison"]["threshold_z"]


def verdict(score_rounded: int) -> str:
    for b in R["club_role_fit"]["verdict_bands"]:
        if b["min"] <= score_rounded <= b["max"]:
            return b["verdict"]
    raise ValueError(score_rounded)


def compare(z_his: float, z_club: float) -> str:
    """config: 'matches' if same sign and |difference| < 0.75; otherwise more / less"""
    if np.sign(z_his) == np.sign(z_club) and abs(z_his - z_club) < TZ:
        return "matches"
    return "more" if z_his > z_club else "less"


def role_fit(zp: np.ndarray, prof: np.ndarray) -> float | None:
    v = shape_fit(zp[None, :], prof)[0]
    return None if not np.isfinite(v) else float(v)


# --------------------------------------------------------------------------------------------------------------- style inputs
class Style:
    def __init__(self):
        self.ref = json.loads((ROOT / "data" / "v6" / "tactic_templates_a2.json").read_text(encoding="utf-8"))["reference"]
        U = pd.read_parquet(ROOT / "data" / "positions" / "unit_metrics_v31.parquet", columns=["season", "player_id", "team_id", "group", "minutes",
                                                                                                "player_name", "team"])
        self.U = U.astype({"player_id": "int64", "team_id": "int64"})
        SM = pd.read_parquet(ROOT / "data" / "v6" / "style_unit_matches.parquet")
        self.SM = {k: g for k, g in SM.groupby(["season", "player_id", "team_id"])}

    def z(self, M: pd.DataFrame, g: str) -> np.ndarray:
        return np.column_stack([(M[m].to_numpy(float) - self.ref[g][m]["mean"]) / self.ref[g][m]["sd"] for m in MG[g]])

    def pooled(self, units: pd.DataFrame, g: str):
        """sums over the matches of these units -> (z vector, minutes)"""
        parts = [self.SM[k] for k in zip(units.season, units.player_id, units.team_id) if k in self.SM]
        if not parts:
            return None, 0.0
        S = pd.concat(parts)[SUMS].sum().to_frame().T
        return self.z(measures_from_sums(S), g)[0], float(units.minutes.sum())

    def squad_member(self, pid: int, g: str):
        """config: most recent full season with a v6.1 unit in group g; units of that season and group pooled; 450+ minutes"""
        for s in FULL:
            u = self.U[(self.U.player_id == pid) & (self.U.season == s) & (self.U.group == g)]
            if len(u):
                zv, mins = self.pooled(u, g)
                if zv is None or mins < MIN_MIN:
                    return None
                return {"player_id": pid, "season": s, "minutes": mins, "z": zv, "teams": sorted(set(u.team))}
        return None

    def player_unit(self, pid: int, team0: int | None):
        """the unit the v6.1 tactic fit uses: his 2025-26 unit at his main club, else his latest season (most minutes); 450+ minutes"""
        x = self.U[(self.U.player_id == pid) & (self.U.minutes >= MIN_MIN)]
        if not len(x):
            return None
        a = x[(x.season == "2025-26") & (x.team_id == team0)] if team0 is not None else x[x.season == "2025-26"].sort_values("minutes", ascending=False).head(1)
        if not len(a):
            a = x[x.season == x.season.max()].sort_values("minutes", ascending=False).head(1)
        return a.iloc[0]


def wavg(members: list, g: str) -> np.ndarray:
    Z = np.array([m["z"] for m in members], float)
    w = np.array([m["minutes"] for m in members], float)
    ok = np.isfinite(Z)
    num = np.where(ok, Z, 0.0) * w[:, None]
    den = (ok * w[:, None]).sum(0)
    return np.where(den > 0, num.sum(0) / np.where(den > 0, den, 1.0), np.nan)


def profile(St: Style, members: list, extra: list, g: str) -> dict:
    """members: squad players who qualify; extra: the club's 2025-26 players (fallback)"""
    used, label = list(members), None
    if len(used) < 2:
        have = {m["player_id"] for m in used}
        add = [m for m in extra if m["player_id"] not in have]
        if add:
            used += add
            label = R["club_role_profile"]["fallback_label"]
    if len(used) < 2:
        return {"ok": False, "message": R["club_role_profile"]["too_few_message"], "players": [_pub(m) for m in used], "label": label}
    prof = wavg(used, g)
    return {"ok": True, "z": {m: (None if not np.isfinite(v) else float(v)) for m, v in zip(MG[g], prof)}, "players": [_pub(m) for m in used],
            "label": label, "n": len(used), "minutes": float(sum(m["minutes"] for m in used))}


def _pub(m: dict) -> dict:
    return {"player_id": int(m["player_id"]), "name": m.get("name"), "season": m["season"], "minutes": round(float(m["minutes"]), 1),
            "fallback": bool(m.get("fallback")), "z": {k: (None if not np.isfinite(v) else round(float(v), 4)) for k, v in zip(m["measures"], m["z"])}}


# --------------------------------------------------------------------------------------------------------------- v6.4 facts (same code)
def player_facts(V, M, m2526):
    """the v6.4 per-player facts (app/build_data_v64.py build(), copied loop; checked against the saved candidates below)"""
    pool = V.pool.set_index("player_id")
    flags = {int(x["player_id"]): x for x in M.get("flags_table", [])}
    facts = {}
    for pid in pool.index:
        e = M["players"].get(str(int(pid)))
        if not e or e.get("market_value_gbp") is None:
            continue
        r = pool.loc[pid]
        now = V3M.club_now(int(pid), r.team)
        no_min = V3M.current_club(int(pid)) is None
        age = B64.f(e.get("age"), B64.f(r.age))
        mins = float(m2526.get(int(pid), 0.0))
        wage = None if e.get("wage_missing") or e.get("weekly_wage") is None else float(e["weekly_wage"])
        fee = float(e["market_value_gbp"])
        total = fee + (52 * wage if wage is not None else 0.0)
        Rk, risk = B64.risk_parts(e, mins, age, no_min)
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
                           "market_flag": fl["flags"] if fl else None, "risk_parts": Rk, "risk": risk}
    return facts


def jf(x):
    """JSON-safe float"""
    v = B64.f(x)
    return None if v is None else float(v)


# --------------------------------------------------------------------------------------------------------------- build
def build():
    V, M, CV, m2526, P, pl2526, tbl, TF, teams6, ovr, km, labels = B64.load()
    S64 = json.loads((APP / "data" / "v64" / "shortlists.json").read_text(encoding="utf-8"))
    B = {int(k): v for k, v in json.loads((APP / "data" / "v64" / "budgets.json").read_text(encoding="utf-8"))["clubs"].items()}
    St = Style()
    pool = V.pool.set_index("player_id")
    names = pool.player_name.to_dict()
    TFi = {k: g for k, g in TF[TF.best_slot].groupby(["player_id", "tactic"])}
    OV = {int(k): g for k, g in ovr.groupby("player_id")}
    facts = player_facts(V, M, m2526)
    # the copied facts equal the v6.4 candidates' facts
    nchk = 0
    for c in S64["clubs"].values():
        for s in c["sections"]:
            for x in s["candidates"]:
                fa = facts[x["player_id"]]
                for k in fa:
                    a, b = fa[k], x[k]
                    assert (a == b) or (isinstance(a, float) and isinstance(b, (int, float)) and abs(a - b) < 1e-9), (x["player_id"], k, a, b)
                nchk += 1
    unit_names = {(int(p)): n for p, n in zip(St.U.player_id, St.U.player_name)}
    names_all = {**unit_names, **names}

    # ---- clubs: tactic, style tags, role profiles
    clubs = {}
    for tid in sorted(B):
        b = B[tid]
        c64 = S64["clubs"][str(tid)]
        tac = B64.main_tactic(teams6, tid)
        cl = P.clubs[P.clubs.team_id == tid]
        cs = "2025-26" if (cl.season == "2025-26").any() else sorted(cl.season)[-1]
        crow = cl[cl.season == cs].iloc[0]
        tags = [p for p in [crow.axis1_phrase, crow.axis2_phrase, crow.axis3_phrase, crow.axis4_phrase, crow.axis5_phrase] if isinstance(p, str)]
        C = CV[CV.team_id == tid]
        prof = {}
        for g in B64.GROUPS:
            sec = next(s for s in c64["sections"] if s["group"] == g)
            depth = []
            for d in C[C.group == g].depth:
                for e in json.loads(d):
                    if int(e["player_id"]) not in [x[0] for x in depth]:
                        depth.append((int(e["player_id"]), e["name"]))
            entry = {"group": g, "formation_gap": bool(sec["formation_gap"]), "points_per38": sec["points_per38"], "gap_season": sec["gap_season"],
                     "depth": [{"player_id": p, "name": n} for p, n in depth]}
            if g != "GK":
                mem = []
                for p, n in depth:
                    m = St.squad_member(p, g)
                    if m:
                        mem.append({**m, "name": n, "measures": MG[g]})
                ex = []
                u = St.U[(St.U.team_id == tid) & (St.U.season == "2025-26") & (St.U.group == g) & (St.U.minutes >= MIN_MIN)]
                for r in u.itertuples(index=False):
                    zv, mins = St.pooled(pd.DataFrame([r._asdict()]), g)
                    if zv is not None and mins >= MIN_MIN:
                        ex.append({"player_id": int(r.player_id), "season": "2025-26", "minutes": mins, "z": zv, "teams": [r.team],
                                   "name": r.player_name, "measures": MG[g], "fallback": True})
                entry["members"], entry["extra"] = mem, ex
                entry["profile"] = profile(St, mem, ex, g)
            prof[g] = entry
        clubs[tid] = {"team_id": tid, "team": b["team"], "main_tactic": tac, "style_season": cs, "cluster": crow.archetype, "tags": tags,
                      "style_plain": crow.style_plain if isinstance(crow.style_plain, str) else None, "band": {k: v for k, v in b.items() if k not in ("squad", "squad_used")},
                      "squad": b["squad"], "gap_season": c64["gap_season"], "weakest": c64["weakest"], "groups": prof}

    # ---- players x clubs
    (DST / "players").mkdir(parents=True, exist_ok=True)
    n_rec, dist, kinds, reasons = 0, {}, {}, {}
    par = P.par
    for pid in sorted(int(p) for p in CV.player_id.unique()):
        rows = CV[CV.player_id == pid]
        g = rows.group.iloc[0]
        fa = facts.get(pid)
        team0 = int(pool.team_id.get(pid)) if pid in pool.index else None
        unit = St.player_unit(pid, team0) if g != "GK" else None
        his = None
        Zb = None
        if unit is not None:
            key = (unit.season, int(unit.player_id), int(unit.team_id))
            d = St.SM.get(key)
            if d is not None:
                zv = St.z(measures_from_sums(d[SUMS].sum().to_frame().T), g)[0]
                his = {"season": unit.season, "team": unit.team, "team_id": int(unit.team_id), "minutes": float(unit.minutes),
                       "unit_group": unit.group, "z": {m: (None if not np.isfinite(v) else float(v)) for m, v in zip(MG[g], zv)}}
                if len(d) >= 2:
                    rng = np.random.default_rng(67)
                    arr = d[SUMS].to_numpy(float)
                    idx = rng.integers(0, len(arr), size=(200, len(arr)))
                    Zb = St.z(measures_from_sums(pd.DataFrame(arr[idx].sum(1), columns=SUMS)), g)
        recs = []
        for x in rows.itertuples(index=False):
            tid = int(x.team_id)
            cl = clubs[tid]
            team = cl["team"]
            c64 = S64["clubs"][str(tid)]
            sec = next(s for s in c64["sections"] if s["group"] == g)
            cand = next((y for y in sec["candidates"] if y["player_id"] == pid), None)
            status = "current" if x.is_current else "gap" if x.formation_gap else "other"
            takes = [{"player_id": int(t["player_id"]), "name": t["name"], "minutes": float(t["minutes"]), "ranked_above": bool(t.get("ranked_above"))}
                     for t in json.loads(x.takes) if t.get("minutes", 0) > 0] if isinstance(x.takes, str) else []
            # shortlist: the v6.4 exclusion that applies (config order)
            aff = None if fa is None else (B64.afford(fa["fee_gbp"] / 1e6, fa["weekly_wage_gbp"], cl["band"]["fee_ceiling_gbp_m"],
                                                      cl["band"]["wage_ceiling_gbp_week"]) or "beyond")
            if cand is not None:
                reason = None
            elif status == "current":
                reason = "current"
            elif status == "gap":
                reason = "gap"
            elif fa is None:
                reason = "no_value"
            elif pid in set(cl["squad"]) or fa["club_now"] == team:
                reason = "in_squad"
            elif aff == "beyond":
                reason = "beyond"
            elif not B64.floor_ok(cl["band"], fa["total_cost_gbp"], x.label):
                reason = "fee_floor"
            else:
                raise AssertionError(f"{pid} at {team}: not a v6.4 candidate but no exclusion applies")
            if cand is not None:
                assert aff in ("within", "stretch") and aff == cand["affordability"], (pid, tid)
            reasons[reason or "candidate"] = reasons.get(reason or "candidate", 0) + 1
            rec = {"team_id": tid, "team": team, "group": g, "status": status, "label": x.label, "shortlist_reason": reason, "affordability": aff}
            if status != "gap":
                rec["cv"] = {"points": jf(x.club_points), "lo90": jf(x.club_points_lo90), "hi90": jf(x.club_points_hi90), "minutes": jf(x.minutes),
                             "minutes_lo90": jf(x.minutes_lo90), "minutes_hi90": jf(x.minutes_hi90), "ppg": jf(x.ppg), "takes": takes}
            if cand is not None:
                rec["score"] = {"score": cand["score"], "rank": cand["rank"], "of": len(sec["candidates"]), "components": cand["components"],
                                "weights_used": cand["weights_used"]}
            if fa is not None and status == "other" and x.club_points is not None:
                rec["vfm"] = float(x.club_points) / (fa["total_cost_gbp"] / 1e7)
            if status == "other":
                rec["measures"] = cand["measures"] if cand is not None else B64.measures(OV, km, labels, pid, g, json.loads(x.takes))
            # v6.1 tactic fit for the club's main tactic (v6.4 code)
            tac = cl["main_tactic"]["tactic"]
            if g != "GK" and status != "gap":
                fit = B64.fit_row(TFi, pid, team0, tac)
                if fit and takes and status == "other":
                    rf = [(t, B64.fit_row(TFi, int(t["player_id"]), None, tac)) for t in takes]
                    rf = [(t, r_) for t, r_ in rf if r_]
                    wsum = sum(t["minutes"] for t, _ in rf)
                    fit["replaced"] = [{"player_id": t["player_id"], "name": t["name"], "minutes": t["minutes"], "fit": r_["fit"], "slot_label": r_["slot_label"]}
                                       for t, r_ in rf]
                    fit["replaced_fit"] = (sum(t["minutes"] * r_["fit"] for t, r_ in rf) / wsum) if wsum > 0 else None
                rec["tactic_fit"] = fit
            # current club: PAR at that club
            if status == "current":
                pr = par[(par.player_id == pid) & (par.team_id == tid)]
                pick = None
                for s in ("2025-26", "2026-27"):
                    a = pr[pr.season == s]
                    if len(a):
                        pick = a.sort_values("minutes", ascending=False).iloc[0]
                        break
                rec["par"] = None if pick is None else {"season": pick.season, "par": jf(pick.PAR), "lo90": jf(pick.PAR_lo), "hi90": jf(pick.PAR_hi),
                                                        "minutes": jf(pick.minutes)}
            # club role fit
            if g != "GK" and status != "gap":
                cg = cl["groups"][g]
                if status == "current":
                    mem = [m for m in cg["members"] if m["player_id"] != pid]
                    ex = [m for m in cg["extra"] if m["player_id"] != pid]
                    pf = profile(St, mem, ex, g)
                else:
                    pf = cg["profile"]
                rf_ = {"profile_ok": pf["ok"], "profile_players": pf["players"], "profile_label": pf.get("label"), "teammates": status == "current"}
                if pf["ok"] and his is not None:
                    prof = np.array([np.nan if pf["z"][m] is None else pf["z"][m] for m in MG[g]])
                    zp = np.array([np.nan if his["z"][m] is None else his["z"][m] for m in MG[g]])
                    v = role_fit(zp, prof)
                    rf_["profile_z"] = pf["z"]
                    if v is not None:
                        lo = hi = None
                        if Zb is not None:
                            fb = shape_fit(Zb, prof)
                            fb = fb[np.isfinite(fb)]
                            if len(fb) >= 100:
                                lo, hi = (float(q) for q in np.percentile(fb, [5, 95]))
                                lo, hi = float(np.floor(min(lo, v) + 0.5)), float(np.floor(max(hi, v) + 0.5))
                        sr = int(np.floor(v + 0.5))
                        comp = []
                        for j, m in enumerate(MG[g]):
                            if np.isfinite(zp[j]) and np.isfinite(prof[j]):
                                comp.append({"measure": m, "his_z": float(zp[j]), "club_z": float(prof[j]), "result": compare(zp[j], prof[j])})
                        rf_.update({"fit": v, "fit_rounded": sr, "lo90": lo, "hi90": hi, "verdict": verdict(sr), "comparison": comp,
                                    "n_measures": len(comp)})
                        dist[verdict(sr)] = dist.get(verdict(sr), 0) + 1
                        kinds[status] = kinds.get(status, 0) + 1
                    else:
                        rf_["message"] = "Too few style measures to compare."
                elif not pf["ok"]:
                    rf_["message"] = pf["message"]
                else:
                    rf_["message"] = "No style profile for him (needs a unit with 450+ minutes)."
                rec["role_fit"] = rf_
            recs.append(rec)
            n_rec += 1
        out = {"player_id": pid, "name": names_all.get(pid), "group": g, "facts": fa, "team_id_2025_26": team0, "style": his,
               "measures": MG.get(g), "records": recs}
        (DST / "players" / f"{pid}.json").write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":"), default=float), encoding="utf-8")

    cl_out = {}
    for tid, c in clubs.items():
        cg = {}
        for g, e in c["groups"].items():
            cg[g] = {k: v for k, v in e.items() if k not in ("members", "extra")}
        cl_out[str(tid)] = {**{k: v for k, v in c.items() if k not in ("groups", "squad")}, "groups": cg}
    meta = {"config_rules_sha256": hashlib.sha256(canon(R)).hexdigest(), "config_file_sha256": hashlib.sha256(CFG_FILE.read_bytes()).hexdigest(),
            "v64_shortlists_sha256": hashlib.sha256((APP / "data" / "v64" / "shortlists.json").read_bytes()).hexdigest(),
            "club_value_sha256": hashlib.sha256((APP / "data" / "club_value" / "amendment2" / "club_value.parquet").read_bytes()).hexdigest(),
            "label": R["label"]}
    (DST / "clubs.json").write_text(json.dumps({"meta": meta, "clubs": cl_out}, ensure_ascii=False, indent=None, default=float), encoding="utf-8")
    check = {"meta": meta, "records": n_rec, "players": int(CV.player_id.nunique()), "clubs": len(clubs), "facts_checked_against_v64": nchk,
             "role_fit_distribution": dist, "role_fit_by_status": kinds, "shortlist_reasons": reasons,
             "role_fit_shown": int(sum(dist.values()))}
    (DST / "check.json").write_text(json.dumps(check, ensure_ascii=False, indent=1), encoding="utf-8")
    return check


if __name__ == "__main__":
    print(json.dumps(build(), indent=1))
