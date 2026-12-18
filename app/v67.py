"""v6.7: the "At another club" panels: what a player would add at each club, how that club plays, and club role fit.

Reads app/data/v67 (app/build_data_v67.py) and the v6.4 helpers (app/v64.py); every sentence is built by rules from those numbers.

Endpoint
    /v67/player/{player_id}      one panel per club (20), Scout and Analyst content together (the page hides Analyst parts in Scout view)
Helpers: models_patch(M) adds "Club role fit" to the v6 tactic fit card and a glossary entry (/v6/models).
"""
from __future__ import annotations

import copy
import json
import math
from functools import lru_cache
from pathlib import Path

from fastapi import HTTPException

import v64 as V64

APP = Path(__file__).resolve().parent
ROOT = APP.parent
D67 = APP / "data" / "v67"
GROUP_NOUN, GROUP_PLURAL = V64.GROUP_NOUN, V64.GROUP_PLURAL
TACTIC_LABEL = {"HIGH_PRESS_433": "High press 4-3-3", "LOW_BLOCK_541": "Low block 5-4-1", "COUNTER_442": "Counter-attacking (style only)"}
TACTIC_ORDER = ["HIGH_PRESS_433", "LOW_BLOCK_541", "COUNTER_442"]
ROLE_AS = {"starter": "a starter", "rotation": "a rotation player", "squad player": "a squad player"}
AFF_TEXT = {"within": "within budget", "stretch": "stretch (up to 25% above a ceiling)", "beyond": "beyond budget"}
REASON = {"current": "his current club", "gap": "no {noun} slot in its formation", "no_value": "no estimated value",
          "in_squad": "already in its squad", "beyond": "beyond budget", "fee_floor": "below the fee floor"}
SOURCES = {**V64.SOURCES,
           "club role fit": "app/data/v67 (app/build_data_v67.py; config/club_role_fit_v1.json): v6.1 style measures data/v6/style_units.parquet "
                            "and style_unit_matches.parquet, reference data/v6/tactic_templates_a2.json",
           "club style": "PAR club table (style cluster and style tags, as on the club page)",
           "PAR": "PAR at the club (points above a fringe player), as on the player page"}


@lru_cache(maxsize=1)
def cfg() -> dict:
    return json.loads((ROOT / "config" / "club_role_fit_v1.json").read_text(encoding="utf-8"))["rules"]


@lru_cache(maxsize=1)
def clubs() -> dict | None:
    f = D67 / "clubs.json"
    if not f.exists():
        return None
    return json.loads(f.read_text(encoding="utf-8"))["clubs"]


@lru_cache(maxsize=512)
def player_file(pid: int) -> dict | None:
    f = D67 / "players" / f"{int(pid)}.json"
    if not f.exists():
        return None
    return json.loads(f.read_text(encoding="utf-8"))


def available() -> bool:
    return clubs() is not None


# ---------------------------------------------------------------------------------------------- formatting
def sg1(x) -> str:
    return V64.sg1(x)


def n1(x) -> str:
    return f"{x:.1f}"


def bar(z) -> int:
    """the app's game scale: 75 + 8 z, clamped 55-97 (75 = average for the position group)"""
    return int(max(55, min(97, math.floor(75 + 8 * z + 0.5))))


def r10(m) -> str:
    return f"{int(round(m / 10.0) * 10):,}"


def join_and(xs: list) -> str:
    xs = [x for x in xs if x]
    if len(xs) <= 1:
        return "".join(xs)
    return ", ".join(xs[:-1]) + " and " + xs[-1]


def cap(t: str) -> str:
    return t[:1].upper() + t[1:] if t else t


def ph(m: str, key: str, who: str | None = None) -> str:
    P = cfg()["phrases"][m]
    return P[key][who] if who else P[key]


STYLE_LABEL = {"def_height_m": "Defensive height", "press_share": "Pressing high (share of defending in the attacking third)", "pass_length_m": "Pass length",
               "long_pass_share": "Long-pass share", "pass_forward_m": "Directness (forward distance per pass)", "cross_share": "Crossing share",
               "carry_share": "Carry share", "aerial_share": "Aerial share", "tempo_s": "Time on the ball (tempo)",
               "own_third_share": "Own-third share of actions", "final_third_share": "Final-third share of actions", "box_share": "Box share of actions"}


# ---------------------------------------------------------------------------------------------- club blocks
def tactic_block(c: dict) -> dict:
    tac = c["main_tactic"]
    tot = max(1, tac["matches"])
    share = round(100 * tac["counts"][tac["tactic"]] / tot)
    return {"key": tac["tactic"], "label": tac["label"], "matches": tac["matches"], "share": share,
            "shares": [{"key": k, "label": TACTIC_LABEL[k], "share": round(100 * tac["counts"][k] / tot), "matches": tac["counts"][k]} for k in TACTIC_ORDER],
            "text": f"Main tactic: {tac['label']}, {share}% of {tac['matches']} league matches (2025-26 and 2026-27 rounds 1-10).",
            "verb": "mostly play" if share >= 50 else "most often play"}


def uses_line(team: str, g: str, z: dict | None, label: str | None) -> tuple[str | None, list, list]:
    """config club_role_line: up to 3 measures with z >= +0.5 (high phrases), then up to 2 with z <= -0.5 (low phrases)"""
    if not z:
        return None, [], []
    t = cfg()["club_role_line"]["threshold_z"]
    hi = sorted([(m, v) for m, v in z.items() if v is not None and v >= t], key=lambda x: -x[1])[:3]
    lo = sorted([(m, v) for m, v in z.items() if v is not None and v <= -t], key=lambda x: x[1])[:2]
    who = f"{team}'s {GROUP_PLURAL[g]}"
    if not hi and not lo:
        return f"{who} have {cfg()['club_role_line']['none']}.", [], []
    parts = []
    if hi:
        parts.append(join_and([ph(m, "high", "they") for m, _ in hi]))
    s = f"{who} " + (parts[0] if parts else join_and([ph(m, "low", "they") for m, _ in lo]))
    if hi and lo:
        s += "; they " + join_and([ph(m, "low", "they") for m, _ in lo])
    return s + ".", [m for m, _ in hi], [m for m, _ in lo]


# ---------------------------------------------------------------------------------------------- the panel
def suit_block(P: dict, r: dict, c: dict, g: str) -> dict:
    team = c["team"]
    if g == "GK":
        return {"gk": True, "text": V64.GK_STYLE, "label": cfg()["label"]}
    RF = r.get("role_fit")
    if RF is None:
        return {"available": False, "text": f"No {GROUP_NOUN[g]} slot in {team}'s formation, so there is no role to compare with.", "label": cfg()["label"]}
    who = "his team-mates in that role" if RF["teammates"] else (f"their {GROUP_PLURAL[g]}" if RF.get("profile_label") else f"their current {GROUP_PLURAL[g]}")
    players = [{"player_id": x["player_id"], "name": x["name"], "season": x["season"], "minutes": x["minutes"], "fallback": x["fallback"],
                "text": f"{x['name']} ({x['season']}, {r10(x['minutes'])} min)"} for x in RF["profile_players"]]
    base = {"available": False, "label": cfg()["label"], "who": who, "players": players, "profile_label": RF.get("profile_label"),
            "teammates": RF["teammates"]}
    if RF.get("fit") is None:
        return {**base, "text": RF.get("message") or "No club role fit available."}
    v = RF["fit_rounded"]
    rows = []
    res_label = cfg()["measure_comparison"]["labels"]
    for x in RF["comparison"]:
        m = x["measure"]
        rows.append({"measure": m, "label": STYLE_LABEL[m], "his_z": round(x["his_z"], 2), "club_z": round(x["club_z"], 2), "his_bar": bar(x["his_z"]),
                     "club_bar": bar(x["club_z"]), "result": x["result"], "result_label": res_label[x["result"]],
                     "his_phrase": ph(m, "high" if x["his_z"] >= 0 else "low", "he"), "club_phrase": ph(m, "high" if x["club_z"] >= 0 else "low", "they")})
    matches = sorted([x for x in rows if x["result"] == "matches"], key=lambda x: -abs(x["club_z"]))[:3]
    diffs = sorted([x for x in rows if x["result"] != "matches"], key=lambda x: -abs(x["his_z"] - x["club_z"]))[:3]
    suits = (f"Suits: {join_and([ph(x['measure'], 'high' if x['club_z'] >= 0 else 'low', 'he') for x in matches])} like {who}." if matches else
             f"Suits: no measure where his style matches {who}.")
    differs = (f"Different: {join_and([ph(x['measure'], x['result']) for x in diffs])}." if diffs else "Different: no clear difference on any measure.")
    lo, hi = RF.get("lo90"), RF.get("hi90")
    out = {**base, "available": True, "fit": v, "fit_exact": RF["fit"], "lo90": lo, "hi90": hi, "verdict": RF["verdict"],
           "text": (f"Club role fit {v} ({RF['verdict'].lower()}) with {who}" + (f", 90% range {int(lo)} to {int(hi)}" if lo is not None else "") + "."),
           "rows": rows, "suits": suits, "different": differs, "suits_measures": [x["measure"] for x in matches],
           "different_measures": [x["measure"] for x in diffs], "n_measures": RF["n_measures"],
           "scale_note": "Bars: 75 = average for the position group (75 + 8 × z, 55–97). His bar and theirs side by side.",
           "rule": cfg()["measure_comparison"]["rule"], "formula": cfg()["club_role_fit"]["score"], "range_rule": cfg()["club_role_fit"]["range"],
           "bands": "70+ Strong style match; 55–69 Partial match; below 55 Different style."}
    return out


NOT_RANKED = "Not ranked: no estimated value available for this player."     # v6.8 wording
DIVERGENCE_MIN = 20                                                          # v6.8 brief: points between the two (rounded) fits


def divergence(c: dict, SB: dict, TF: dict | None) -> dict | None:
    """v6.8: one line when his tactic fit for the club's main tactic and his club role fit differ by 20+ points (as shown, rounded):
    'He fits how <Club> aim to play (<tactic> fit X) better|worse than he matches their current <plural> (Y): he <2 biggest differences>.'"""
    if not SB.get("available") or not TF or TF.get("fit") is None:
        return None
    x, y = int(TF["fit"]), int(SB["fit"])
    if abs(x - y) < DIVERGENCE_MIN:
        return None
    tac = c["main_tactic"]["tactic"]
    rows = {r_["measure"]: r_ for r_ in SB["rows"]}
    d = [rows[m] for m in SB["different_measures"][:2]]
    t = (f"He fits how {c['team']} aim to play ({V64.TACTIC_PHRASE[tac]} fit {x}) {'better' if x > y else 'worse'} than he matches {SB['who']} ({y})"
         + (": he " + join_and([ph(r_["measure"], r_["result"]) for r_ in d]) + "." if d else "."))
    return {"text": t, "tactic_fit": x, "role_fit": y, "gap": abs(x - y), "measures": [r_["measure"] for r_ in d]}


def tactic_fit_line(r: dict, c: dict, g: str) -> dict | None:
    if g == "GK":
        return {"text": V64.GK_STYLE}
    F = r.get("tactic_fit")
    if r["status"] == "gap":
        return None
    tac = c["main_tactic"]
    if not F:
        return {"text": f"No tactic fit for him for {tac['label']} (no tactic-fit row)."}
    out = {"fit": round(F["fit"]), "slot": F["slot_label"], "tactic": tac["label"],
           "text": f"His tactic fit for {tac['label']} ({c['team']}'s main tactic) as a {F['slot_label']}: {round(F['fit'])} (0–100; 50 = an unrelated style).",
           "analyst": {"fit": F["fit"], "range": [F["fit_lo"], F["fit_hi"]], "season": F["season"], "team": F["team"]}}
    rf = F.get("replaced_fit")
    if rf is not None:
        out["vs_replaced"] = (f"The players he'd replace fit {round(rf)} on average.")
    return out


def summary(P: dict, r: dict, c: dict, g: str, T: dict, SB: dict, use: str | None, use_hi: list) -> str:
    name, team = P["name"], c["team"]
    st = r["status"]
    if st == "gap":
        t = f"{team}'s formation has no {GROUP_NOUN[g]} slot, so {name} would not play his position there."
    elif st == "current":
        p = r.get("par")
        if p and p["par"] is not None:
            t = (f"{team} is {name}'s current club: he was worth {sg1(p['par'])} points above a fringe player there in {p['season']}"
                 + (f" (likely {sg1(p['lo90'])} to {sg1(p['hi90'])})" if p.get("lo90") is not None else "") + ".")
        else:
            t = f"{team} is {name}'s current club."
    else:
        cv = r["cv"]
        pts = cv["points"]
        role = ROLE_AS.get(r["label"], "a squad player")
        tk = sorted(cv["takes"], key=lambda x: -x["minutes"])[:2]
        rep = f", replacing {join_and([x['name'] for x in tk])}" if tk else " in an open slot"
        if pts >= 0.05:
            t = f"{name} would add about {n1(pts)} points a season at {team} as {role}{rep}."
        else:
            t = f"{name} would add no points at {team} on our estimate ({sg1(pts)} a season as {role}{rep})."
    t += f" {team} {T['verb']} a {V64.TACTIC_PHRASE[T['key']]}" if T["key"] != "COUNTER_442" else f" {team} {T['verb']} counter-attacking football"
    if use_hi and g != "GK" and st != "gap":
        t += f" and their {GROUP_PLURAL[g]} {join_and([ph(m, 'high', 'they') for m in use_hi[:2]])}"
    if g == "GK" or st == "gap":
        return t + "."
    if SB.get("available"):
        word = {"Strong style match": "a strong match", "Partial match": "a partial match", "Different style": "different"}[SB["verdict"]]
        t += f"; his style is {word}" + (" with his team-mates in that role" if st == "current" else "") + f" (fit {SB['fit']})"
        d = [next(x for x in SB["rows"] if x["measure"] == m) for m in SB["different_measures"][:1]]
        if d:
            t += f", though he {ph(d[0]['measure'], d[0]['result'])} than {SB['who']}"
        return t + "."
    return t + "."


def panel(P: dict, r: dict) -> dict:
    C = clubs()
    tid = r["team_id"]
    c = C[str(tid)]
    g = P["group"]
    team, name = c["team"], P["name"]
    T = tactic_block(c)
    cg = c["groups"][g]
    RF = r.get("role_fit") or {}
    prof_z = RF.get("profile_z") if RF.get("profile_ok") else (cg.get("profile") or {}).get("z") if (cg.get("profile") or {}).get("ok") else None
    use, use_hi, use_lo = uses_line(team, g, prof_z, RF.get("profile_label")) if g != "GK" else (None, [], [])
    SB = suit_block(P, r, c, g)
    st = r["status"]
    S = V64.data()
    out = {"team_id": tid, "team": team, "status": st, "title": f"What {name} would add to {team}",
           "row_status": "His current club" if st == "current" else (f"No {GROUP_NOUN[g]} slot in {team}'s formation" if st == "gap" else None),
           "links": {"club": {"href": f"/club/{tid}", "text": "Club page →"}, "full": {"href": f"/player/{P['player_id']}?for={tid}", "text": "Open as a full section ↗"}},
           "label": cfg()["label"]}
    out["summary"] = summary(P, r, c, g, T, SB, use, use_hi)
    # b) signing score or not on the shortlist
    if r.get("score"):
        s_ = r["score"]
        sc = {"score": s_["score"], "rank": s_["rank"], "of": s_["of"], "weights_used": s_["weights_used"], "components_raw": s_["components"]}
        x = {"club_points": r["cv"]["points"], "fit": {"fit": r["tactic_fit"]["fit"]} if r.get("tactic_fit") else None, "vfm": r["vfm"],
             "risk": P["facts"]["risk"], "components": s_["components"], "weights_used": s_["weights_used"], "group": g, "risk_parts": P["facts"]["risk_parts"]}
        out["score"] = {"value": round(s_["score"]), "rank": s_["rank"], "of": s_["of"], "components": V64.comp_block(x, "analyst"),
                        "text": f"Signing Score {round(s_['score'])} for {team} ({s_['rank']} of {s_['of']} affordable {GROUP_PLURAL[g]}).",
                        "label": S["sig"]["label"], "exact": s_["score"], "context": V64.score_context(s_["rank"], s_["of"], team)}
    else:
        why = REASON[r["shortlist_reason"]].format(noun=GROUP_NOUN[g])
        out["not_shortlisted"] = {"reason": r["shortlist_reason"],
                                  "text": (NOT_RANKED if r["shortlist_reason"] == "no_value" else f"Not on {team}'s shortlist: {why}.")}   # v6.8 wording
    # c) what he adds
    if st == "other":
        cv = r["cv"]
        tk = sorted(cv["takes"], key=lambda x: -x["minutes"])
        out["adds"] = {"points": cv["points"], "lo90": cv["lo90"], "hi90": cv["hi90"], "role": r["label"],
                       "text": f"{sg1(cv['points'])} points a season (likely {sg1(cv['lo90'])} to {sg1(cv['hi90'])})",
                       "role_text": f"Role: {r['label']}.",
                       "takes": [{"player_id": x["player_id"], "name": x["name"], "minutes": x["minutes"]} for x in tk],
                       "takes_text": V64.takes_text({"takes": cv["takes"]}),
                       "minutes_text": f"About {r10(cv['minutes'])} league minutes a season here.",
                       "gap_text": V64.gap_text(g, cg["points_per38"]),
                       "analyst": {"club_points": cv["points"], "lo90": cv["lo90"], "hi90": cv["hi90"], "minutes": cv["minutes"],
                                   "minutes_lo90": cv["minutes_lo90"], "minutes_hi90": cv["minutes_hi90"], "club_points_per_goal": cv["ppg"]}}
    elif st == "current":
        p = r.get("par")
        out["adds"] = {"current": True, "text": (f"{sg1(p['par'])} points above a fringe player in {p['season']} (PAR, likely {sg1(p['lo90'])} to {sg1(p['hi90'])}), "
                                                 f"over {r10(p['minutes'])} minutes." if p and p["par"] is not None else "No PAR at this club."),
                       "gap_text": V64.gap_text(g, cg["points_per38"]), "analyst": p}
    else:
        out["adds"] = {"gap": True, "text": f"No {GROUP_NOUN[g]} slot in {team}'s formation (formation gap), so no points are estimated."}
    # d) how the club plays
    out["play"] = {"tactic": T, "cluster": c["cluster"], "tags": c["tags"], "style_season": c["style_season"],
                   "cluster_text": f"Style cluster ({c['style_season']}): {c['cluster']}.", "tags_text": "Team style: " + ", ".join(c["tags"]) + "." if c["tags"] else None,
                   "uses": use, "profile_z": prof_z}
    # e) would his style suit it?
    out["suit"] = SB
    out["tactic_fit"] = tactic_fit_line(r, c, g)
    SB["divergence"] = divergence(c, SB, out["tactic_fit"])      # v6.8: tactic fit vs club role fit, when they differ by 20+
    # f) where he improves them
    M = r.get("measures")
    if st == "other":
        if M:
            def ml(y, better):
                word = "Clearly" if y["clearly"] else "Slightly"
                return {"text": f"{word} {'better' if better else 'weaker'} at {V64.short_named(y['named'])}: {' vs '.join(V64.fmt_pair(y['his'], y['their'], y['unit']))}",
                        "metric": y["metric"], "clearly": y["clearly"], "his": y["his"], "their": y["their"],
                        "analyst": {"his_range": [y["his_lo"], y["his_hi"]], "their_range": [y["their_lo"], y["their_hi"]], "diff_sd": y["diff_sd"], "season": y["his_season"]}}
            out["improves"] = {"better": [ml(y, True) for y in M["better"]], "weaker": [ml(y, False) for y in M["weaker"]],
                               "against": ", ".join(f"{x['name']} ({r10(x['minutes'])} min)" for x in M["replaced"]),
                               "note": f"Key measures of {GROUP_PLURAL[g]} only; the players he'd replace are weighted by the minutes he would take from them. "
                                       "'Clearly' = his 90% range is entirely above (or below) theirs; otherwise 'slightly'."}
        else:
            out["improves"] = {"better": [], "weaker": [], "text": "No key-measure comparison is available for him or the players he'd replace."}
    # g) cost
    fa = P.get("facts")
    if fa is None:
        out["cost"] = {"available": False, "text": "No estimated value or wage, so no cost or affordability."}
    else:
        band = c["band"]
        cost = {"available": True, "fee": V64.money_m(fa["fee_gbp"]),
                "wages": (f"{V64.money_m(fa['annual_wage_gbp'])} a year ({V64.wage_w(fa['weekly_wage_gbp'])})" if fa["annual_wage_gbp"] is not None else "wage not available"),
                "total": V64.money_m(fa["total_cost_gbp"]), "contract": fa["contract_until"], "affordability": r["affordability"],
                "affordability_text": AFF_TEXT.get(r["affordability"], "not judged"),
                "band": f"Spending band: fees up to {V64.money_m(band['fee_ceiling_gbp_m'] * 1e6)} and wages up to {V64.wage_w(band['wage_ceiling_gbp_week'])} ({band['method_label']}).",
                "source": f"{fa['value_source']} ({fa['value_date']}); wages: {fa['wage_source'] or 'not available'}"}
        if r.get("vfm") is not None:
            cost["per10m"] = f"{r['vfm']:.2f} points per £10m at {team}"
        cost["analyst"] = {"fee_gbp": fa["fee_gbp"], "weekly_wage_gbp": fa["weekly_wage_gbp"], "total_cost_gbp": fa["total_cost_gbp"],
                           "points_per_10m": r.get("vfm"), "fee_ceiling_gbp_m": band["fee_ceiling_gbp_m"], "wage_ceiling_gbp_week": band["wage_ceiling_gbp_week"]}
        out["cost"] = cost
    # h) risks (as v6.4)
    out["risks"] = risks(P)
    return out


@lru_cache(maxsize=512)
def _risks(pid: int) -> tuple:
    import v3
    V = v3.v3()
    return (v3.risk_beat(int(pid))["scout"],) if int(pid) in set(V.pool.player_id) else ()


def risks(P: dict) -> list:
    out = list(_risks(P["player_id"]))
    fa = P.get("facts") or {}
    if fa.get("no_minutes_text"):
        out.append(fa["no_minutes_text"] + ".")
    if fa.get("market_flag") and "out of date" in str(fa["market_flag"]):
        out.append("Contract date out of date in the source (treated as unknown).")
    return out + V64.CAVEATS


def player(pid: int) -> dict:
    if not available():
        raise HTTPException(404, "no v6.7 data")
    P = player_file(pid)
    if P is None:
        raise HTTPException(404, "No club-specific values for this player: they need a 2025-26 unit with 900+ minutes.")
    g = P["group"]
    st = P.get("style")
    out = {"player_id": P["player_id"], "name": P["name"], "group": g, "noun": GROUP_NOUN[g], "plural": GROUP_PLURAL[g], "label": cfg()["label"],
           "gk": g == "GK",
           "style_unit": ({"season": st["season"], "team": st["team"], "minutes": st["minutes"],
                           "text": f"His style profile: {st['team']}, {st['season']} ({r10(st['minutes'])} minutes)."} if st else None),
           "panels": {str(r["team_id"]): panel(P, r) for r in P["records"]},
           "analyst": {"formula": cfg()["club_role_fit"]["score"], "range": cfg()["club_role_fit"]["range"], "profile": cfg()["club_role_profile"]["what"],
                       "squad": cfg()["club_role_profile"]["squad"], "season_used": cfg()["club_role_profile"]["season_used"],
                       "standardisation": cfg()["measures"]["standardisation"], "comparison": cfg()["measure_comparison"]["rule"],
                       "bars": cfg()["measure_comparison"]["bars"], "sources": SOURCES}}
    return out


# ---------------------------------------------------------------------------------------------- /models and glossary
def models_patch(M: dict) -> dict:
    if not available():
        return M
    M = copy.deepcopy(M)
    R = cfg()
    for c in M.get("cards", []):
        if c.get("id") == "v6-fit":
            c["role_fit"] = {"title": "Club role fit (v6.7)",
                             "scout": ["On a player's 'At another club' tab, each club's panel compares his style with how that club's current players in his "
                                       "position play (the club's role profile).",
                                       "Strong style match: 70 or more. Partial match: 55–69. Different style: below 55.", R["label"]],
                             "analyst": [f"Club role profile: {R['club_role_profile']['what']}. Squad: {R['club_role_profile']['squad']}. "
                                         f"Season: {R['club_role_profile']['season_used']}. {R['club_role_profile']['min_minutes_rule']}. "
                                         f"Fallback: {R['club_role_profile']['fallback']}.",
                                         f"Score: {R['club_role_fit']['score']}. Range: {R['club_role_fit']['range']}.",
                                         f"Measure by measure: {R['measure_comparison']['rule']}.",
                                         "Set before any result (config/club_role_fit_v1.json; hashes in config/v6_7_config_hashes.json). Descriptive: no score, "
                                         "list or Signing Score uses it."]}
    M["glossary"] = list(M.get("glossary", [])) + GLOSSARY
    return M


GLOSSARY = [{"term": "Club role fit", "plain": "How closely a player's style matches the way a club's current players in his position play. Describes style, not "
                                              "quality or future performance.",
             "technical": "50 × (1 + r), r = correlation of his standardised v6.1 style profile with the club's role profile (minutes-weighted average of its "
                          "squad players' profiles in that position group); 90% range from 200 bootstrap resamples of his matches (config/club_role_fit_v1.json).",
             "good": "70+ Strong style match; 55–69 Partial match; below 55 Different style."}]


def register(api, server_module):
    js = server_module.js

    @api.get("/v67/player/{pid}")
    def _player(pid: int):
        return js(player(pid))
