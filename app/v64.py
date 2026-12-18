"""v6.4: budget-aware recommendations. Reads app/data/v64 (app/build_data_v64.py); every sentence is built by rules from those numbers.

Endpoints
    /v64/shortlist/{team_id}?view=scout|analyst     the club's Full shortlist (7 position groups, top 3 cards, full list)
    /v64/why/{player_id}?for=<team_id>&view=...      "Why he's recommended for <Club>" (player page, only with ?for=)
Helpers used by app/v3.py club(): dashboard_lists(team_id, group), budget_note(team_id).
"""
from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path

from fastapi import HTTPException, Query

APP = Path(__file__).resolve().parent
ROOT = APP.parent
D64 = APP / "data" / "v64"
GROUPS = ["GK", "CB", "FB", "DM/CM", "AM", "W", "ST"]
GROUP_NOUN = {"GK": "goalkeeper", "CB": "centre-back", "FB": "full-back", "DM/CM": "central midfielder", "AM": "attacking midfielder", "W": "winger",
              "ST": "striker"}
GROUP_PLURAL = {"GK": "goalkeepers", "CB": "centre-backs", "FB": "full-backs", "DM/CM": "central midfielders", "AM": "attacking midfielders",
                "W": "wingers", "ST": "strikers"}
TACTIC_PHRASE = {"HIGH_PRESS_433": "high-press 4-3-3", "LOW_BLOCK_541": "low-block 5-4-1", "COUNTER_442": "counter-attacking"}
CATEGORY_PHRASE = {"Creation": "chance creation", "Shooting": "shooting", "Progression": "progression", "Ball-winning": "ball-winning",
                   "Aerial & box defending": "aerial and box defending", "Dribbling": "dribbling", "Goalkeeping": "goalkeeping",
                   "Risks": "fewer costly mistakes"}
COMP_LABEL = {"impact": "Impact", "style_fit": "Style fit", "value_for_money": "Value", "risk": "Risk"}
ROLE_WORD = {"starter": "a starting", "rotation": "a rotation", "squad player": "a squad"}
EMPTY = "No affordable option for this position."
GK_STYLE = "Tactic fit isn't available for goalkeepers: too few distinct style measures to build a reliable profile."   # the v6.2 message
CAVEATS = ["The minutes estimate is only as good as the assumption that his minutes stay the same.",
           "Tactic fit describes style, not performance."]
SENTENCE = "Lists only include players this club could realistically afford (its spending band is based on its current squad's values and wages)."
SOURCES = {"club value": "data/club_value/amendment2/club_value.parquet (post-hoc amendment 2)",
           "market": "app/data/market/bargains.json (FootballTransfers ETV; Salary Sport wage estimates)",
           "tactic fit": "data/v6/tactic_fit_a2.parquet (v6.1 style-shape fit, amendment 2)",
           "team tactics": "app/data/v6/teams.json (v6 tactic counts)",
           "key measures": "app/data/ovr_v3/ovr_v3.parquet + key_measures_v1.json (OVR v3)",
           "bands and scores": "config/club_budgets_v1.json, config/signing_score_v1.json (app/build_data_v64.py)"}


def plain_cfg(t: str) -> str:
    """config text for the page: column names in words"""
    return (t.replace("club value (club_points, ", "club value (points added at the club, ").replace("club_points / ", "points added / ")
            .replace("(club_points, ", "(points added, "))


@lru_cache(maxsize=1)
def data() -> dict | None:
    f = D64 / "shortlists.json"
    if not f.exists():
        return None
    S = json.loads(f.read_text(encoding="utf-8"))
    S["budgets"] = json.loads((D64 / "budgets.json").read_text(encoding="utf-8"))["clubs"]
    S["sig"] = json.loads((ROOT / "config" / "signing_score_v1.json").read_text(encoding="utf-8"))
    S["bud"] = json.loads((ROOT / "config" / "club_budgets_v1.json").read_text(encoding="utf-8"))
    S["fits_min"] = int(json.loads((ROOT / "config" / "v6_amendment_2_settings.json").read_text(encoding="utf-8"))["rules"]["fits_tactic_threshold"]["value"])
    S["labels"] = json.loads((APP / "content" / "metric_labels.json").read_text(encoding="utf-8"))["metrics"]
    for c in S["clubs"].values():
        for s in c["sections"]:
            s["by_id"] = {x["player_id"]: x for x in s["candidates"]}
    return S


def club_data(tid: int) -> dict | None:
    S = data()
    return None if S is None else S["clubs"].get(str(int(tid)))


# ---------------------------------------------------------------------------------------------- formatting
def n1(x) -> str:
    return f"{x:.1f}"


def sg1(x) -> str:
    return f"{'+' if x >= 0.05 else '−' if x <= -0.05 else ''}{abs(x):.1f}"


def money_m(x) -> str:
    return f"£{x / 1e6:.1f}m"


def wage_w(x) -> str:
    return f"£{int(round(x)):,} a week"


def age_txt(a) -> str:
    return str(int(math.floor(a))) if a is not None else "not available"


def gap_text(g: str, p) -> str:
    if p is None:
        return f"{GROUP_PLURAL[g].capitalize()}: not ranked this season."
    return f"{GROUP_PLURAL[g].capitalize()}: {n1(abs(p))} points a season {'below' if p < 0 else 'above'} a league-average group."


def band_block(c: dict, view: str) -> dict:
    b = c["band"]
    m = b["method_label"]
    out = {"fee_ceiling": money_m(b["fee_ceiling_gbp_m"] * 1e6), "wage_ceiling": wage_w(b["wage_ceiling_gbp_week"]), "method": m,
           "set_by_user": m == "set by user", "rank": b["band_rank"], "n_clubs": 20, "top_third": b["top_third"],
           "text": f"Spending band: fees up to {money_m(b['fee_ceiling_gbp_m'] * 1e6)} and wages up to {wage_w(b['wage_ceiling_gbp_week'])} ({m}).",
           "stretch_text": "Stretch = up to 25% above either ceiling.",
           "floor_text": (f"As one of the seven biggest spenders, {c['team']} is only shown players costing at least {money_m(b['fee_floor_gbp_m'] * 1e6)} "
                          "including a year's wages, or who would start." if b["top_third"] else None)}
    if view == "analyst":
        out["analyst"] = {"fee_ceiling_gbp_m": b["fee_ceiling_gbp_m"], "wage_ceiling_gbp_week": b["wage_ceiling_gbp_week"],
                          "p90_value_gbp_m": b["p90_value_gbp_m"], "p90_wage_gbp_week": b["p90_wage_gbp_week"], "squad_values": b["n_values"],
                          "squad_wages": b["n_wages"], "promoted_whole_squad": b["promoted"], "band_rank": b["band_rank"],
                          "fee_floor_gbp_m": b["fee_floor_gbp_m"], "league_position_2026_27": b["league_position"],
                          "rule": "fee ceiling = 1.5 × P90 of squad values (players with 900+ 2025-26 minutes; promoted clubs: whole squad); "
                                  "wage ceiling = 1.25 × P90 of weekly wages"}
    return out


def score_line(S) -> str:
    w = S["sig"]["weights"]
    return (f"Signing Score (0–100): Impact {round(100 * w['impact'])}%, Style fit {round(100 * w['style_fit'])}%, Value for money "
            f"{round(100 * w['value_for_money'])}%, Risk {round(100 * w['risk'])}%, each a percentile among this club's affordable candidates "
            "for the position. " + S["sig"]["label"])


def score_context(rank: int, n: int, team: str) -> str:
    """v6.8: shown next to every Signing Score (tooltip in Scout view, visible in Analyst view)"""
    return f"Rank {rank} of {n} options for {team}. Compared within this club's options; don't compare scores between clubs."


def takes_text(x: dict) -> str:
    t = sorted(x["takes"], key=lambda t: -t["minutes"])
    if not t:
        return "He would not take anyone's minutes (an open slot)."
    parts = [f"{y['name']} ({int(round(y['minutes'] / 10.0) * 10):,})" for y in t[:3]]
    more = f" and {len(t) - 3} more" if len(t) > 3 else ""
    return f"Takes minutes from {', '.join(parts)}{more}."


def fit_text(x: dict, c: dict) -> str:
    if x["group"] == "GK":
        return "No style fit for goalkeepers."
    if not x.get("fit"):
        return "No style fit available."
    return f"Fit {round(x['fit']['fit'])} for {c['main_tactic']['label']} as a {x['fit']['slot_label']}."


def short_named(named: str) -> str:
    for suf in (" per 90", " per 1,000 opponent touches", " per 100", " (risk)", " per duel"):
        named = named.replace(suf, "")
    return named


def reason(x: dict) -> str:
    M = x.get("measures")
    if not M or not M["better"]:
        return (f"Adds {sg1(x['club_points'])} points a season here as a {x['role']}." if M is None or not M.get("n") else
                "Not ahead of the players he'd replace on any key measure; his points come from extra minutes.")
    b = M["better"][0]
    return (f"{'Clearly' if b['clearly'] else 'Slightly'} better than the players he'd replace at {short_named(b['named'])} "
            f"({' vs '.join(fmt_pair(b['his'], b['their'], b['unit']))}).")


def fmt_pair(a, b, unit) -> tuple[str, str]:
    """both values at the same precision; one more decimal when they would otherwise print the same"""
    x, y = fmt_measure(a, unit), fmt_measure(b, unit)
    if x == y and a != b:
        if unit in ("pct", "percent", "%"):
            k = 100 if max(abs(a), abs(b)) <= 1.5 else 1
            x, y = f"{k * a:.1f}%", f"{k * b:.1f}%"
        else:
            x, y = f"{a:.3f}", f"{b:.3f}"
    return x, y


def fmt_measure(v, unit) -> str:
    if unit in ("pct", "percent", "%"):
        return f"{v:.0f}%" if v > 1.5 else f"{100 * v:.0f}%"
    return f"{v:.2f}" if abs(v) < 10 else f"{v:.1f}"


def badges(x: dict) -> list:
    out = []
    if x["affordability"] == "stretch":
        out.append({"key": "stretch", "text": "stretch"})
    if x["wage_missing"]:
        out.append({"key": "wage", "text": "wage not available"})
    if x.get("no_minutes_text"):
        out.append({"key": "minutes", "text": x["no_minutes_text"]})
    return out


def comp_block(x: dict, view: str) -> list:
    raw = {"impact": f"{sg1(x['club_points'])} points a season", "style_fit": (f"fit {round(x['fit']['fit'])}" if x.get("fit") else None),
           "value_for_money": f"{x['vfm']:.2f} points per £10m", "risk": f"risk sub-scores mean {x['risk']:.0f}"}
    out = []
    for k in ("impact", "style_fit", "value_for_money", "risk"):
        v = x["components"][k]
        e = {"key": k, "label": COMP_LABEL[k], "value": None if v is None else round(v), "raw": raw[k],
             "weight": round(100 * x["weights_used"].get(k, 0.0)),
             "missing": None if v is not None else ("no style fit for goalkeepers" if x["group"] == "GK" else "no style fit available")}
        if view == "analyst" and k == "risk":
            e["parts"] = x["risk_parts"]
        out.append(e)
    return out


def card(x: dict, c: dict, view: str) -> dict:
    out = {"player_id": x["player_id"], "name": x["name"], "initials": x["initials"], "club": x["club_now"], "age": age_txt(x["age"]),
           "rank": x["rank"], "score": round(x["score"]), "components": comp_block(x, view),
           "points": {"value": x["club_points"], "lo90": x["club_points_lo90"], "hi90": x["club_points_hi90"],
                      "text": f"{sg1(x['club_points'])} points a season here (likely {sg1(x['club_points_lo90'])} to {sg1(x['club_points_hi90'])})"},
           "role": x["role"], "takes": takes_text(x),
           "fee": money_m(x["fee_gbp"]), "wages": (f"{money_m(x['annual_wage_gbp'])} a year" if x["annual_wage_gbp"] is not None else "wage not available"),
           "total": money_m(x["total_cost_gbp"]), "affordability": x["affordability"],
           "affordability_text": "within budget" if x["affordability"] == "within" else "stretch",
           "contract": x["contract_until"], "fit": fit_text(x, c), "reason": reason(x), "badges": badges(x),
           "href": f"/player/{x['player_id']}?for={c['team_id']}&from=shortlist"}
    if view == "analyst":
        out["analyst"] = {"club_points": x["club_points"], "club_points_lo90": x["club_points_lo90"], "club_points_hi90": x["club_points_hi90"],
                          "minutes_here": x["minutes_here"], "points_per_10m": x["vfm"], "fee_gbp": x["fee_gbp"], "weekly_wage_gbp": x["weekly_wage_gbp"],
                          "total_cost_gbp": x["total_cost_gbp"], "fit": x["fit"]["fit"] if x.get("fit") else None, "risk_mean": x["risk"],
                          "score": x["score"], "minutes_2025_26": x["minutes_2025_26"]}
    return out


def row(x: dict, c: dict) -> dict:
    C = x["components"]
    return {"player_id": x["player_id"], "rank": x["rank"], "name": x["name"], "club": x["club_now"], "age": int(math.floor(x["age"])) if x["age"] is not None else None,
            "score": round(x["score"], 1), "impact": C["impact"], "style": C["style_fit"], "value": C["value_for_money"], "risk": C["risk"],
            "points": round(x["club_points"], 2), "points_lo90": round(x["club_points_lo90"], 2), "points_hi90": round(x["club_points_hi90"], 2),
            "role": x["role"], "fee_m": round(x["fee_gbp"] / 1e6, 1), "wages_m": round(x["annual_wage_gbp"] / 1e6, 1) if x["annual_wage_gbp"] is not None else None,
            "total_m": round(x["total_cost_gbp"] / 1e6, 1), "contract": x["contract_until"], "contract_year": x["contract_year"],
            "affordability": x["affordability"], "starter": x["role"] == "starter", "href": f"/player/{x['player_id']}?for={c['team_id']}&from=shortlist"}


# ---------------------------------------------------------------------------------------------- endpoints
def shortlist(tid: int, view: str = "scout") -> dict:
    S = data()
    c = club_data(tid)
    if S is None or c is None:
        raise HTTPException(404, "No shortlist: this club is not in the 2026-27 Premier League, so it has no current squad or spending band.")
    import v3
    cols = v3.v3().clubs.get(int(tid), {})
    tac = c["main_tactic"]
    tot = max(1, tac["matches"])
    secs = []
    for s in c["sections"]:
        g = s["group"]
        secs.append({"group": g, "noun": GROUP_NOUN[g], "plural": GROUP_PLURAL[g], "weakest": s["weakest"], "formation_gap": s["formation_gap"],
                     "gap": s["points_per38"], "gap_text": gap_text(g, s["points_per38"]) if not s["formation_gap"] else
                     f"{GROUP_PLURAL[g].capitalize()}: not a position {c['team']} plays (formation gap), so no suggestions.",
                     "n": len(s["candidates"]), "empty": EMPTY if not s["candidates"] else None,
                     "top3": [{**card(x, c, view), "context": score_context(x["rank"], len(s["candidates"]), c["team"])} for x in s["candidates"][:3]],
                     "rows": [{**row(x, c), "context": score_context(x["rank"], len(s["candidates"]), c["team"])} for x in s["candidates"]],
                     "context_rule": "Compared within this club's options; don't compare scores between clubs.",
                     "analyst": {"excluded": s["excluded"], "club_value_rows": s["n_rows"]} if view == "analyst" else None})
    out = {"team_id": c["team_id"], "team": c["team"], "colours": cols, "band": band_block(c, view),
           "main_tactic": {"key": tac["tactic"], "label": tac["label"], "matches": tac["matches"],
                           "shares": {k: round(100 * v / tot) for k, v in tac["counts"].items()},
                           "text": f"Main tactic: {tac['label']}, {round(100 * tac['counts'][tac['tactic']] / tot)}% of {tac['matches']} league matches (2025-26 and 2026-27 rounds 1-10)."},
           "score_line": score_line(S), "label": S["sig"]["label"], "gap_season": c["gap_season"],
           "gap_note": f"Gaps are positional strength in {c['gap_season']} (as on the club page); candidates and points use the current 2026-27 squad.",
           "sections": secs, "sentence": SENTENCE}
    if view == "analyst":
        out["analyst"] = {"formulas": {k: plain_cfg(v) for k, v in S["sig"]["components"].items()}, "percentile": S["sig"]["percentile"], "goalkeepers": S["sig"]["goalkeepers"]["rule"],
                          "eligible": S["sig"]["eligible"], "budget": {k: S["bud"][k]["rule"] for k in ("fee_ceiling", "wage_ceiling", "fee_floor")},
                          "sources": SOURCES}
    return out


def why_unavailable(pid: int, tid: int) -> str:
    import v3
    V = v3.v3()
    c = club_data(tid)
    name = V.pool.set_index("player_id").player_name.get(int(pid), "This player")
    if c is None:
        team = (V.clubs.get(int(tid)) or {}).get("team", "This club")
        return f"{team} is not in the 2026-27 Premier League, so it has no current squad or spending band."
    return (f"{name} is not on {c['team']}'s shortlist: he is already there, has no estimated value or club value for {c['team']}, "
            "is outside its spending band, or is below its fee floor.")


def find(pid: int, tid: int):
    c = club_data(tid)
    if c is None:
        return None, None, None
    for s in c["sections"]:
        x = s["by_id"].get(int(pid))
        if x:
            return c, s, x
    return c, None, None


def summary(x: dict, s: dict, c: dict, S: dict) -> tuple[str, dict]:
    team, g = c["team"], s["group"]
    nums = {}
    p = x["club_points"]
    nums["points"] = round(p, 1)
    role = ROLE_WORD.get(x["role"], "a")
    if p >= 0.05:
        t = f"{x['name']} would add about {n1(p)} points a season at {team} as {role} {GROUP_NOUN[g]}"
    else:
        t = f"{x['name']} would add no points at {team} on our estimate ({sg1(p)} a season as {role} {GROUP_NOUN[g]})"
    M = x.get("measures")
    if M and M["better"]:
        b = ([y for y in M["better"] if y["role"] == "strength"] or M["better"])[:2]     # strengths first; a risk measure only if nothing else
        if len(b) == 2 and S["labels"].get(b[1]["metric"], {}).get("category") != S["labels"].get(b[0]["metric"], {}).get("category") and b[1]["role"] != b[0]["role"]:
            b = b[:1]
        cats = [S["labels"].get(y["metric"], {}).get("category") for y in b]
        cat = CATEGORY_PHRASE.get(cats[0], "his key measures")
        names = ", ".join(short_named(y["named"]) for y in b)
        weak = s["weakest"]
        t += (f", mainly through {cat} ({names}), where he is ahead of the {GROUP_PLURAL[g]} whose minutes he would take"
              + (f" in one of {team}'s three weakest positions." if weak else "."))
    else:
        t += "."
    if g != "GK" and x.get("fit"):
        f = x["fit"]["fit"]
        nums["fit"] = round(f)
        verb = "fits" if f >= S["fits_min"] else "partly fits" if f >= 50 else "is not a natural fit for"
        t += f" His style {verb} {team}'s {TACTIC_PHRASE[c['main_tactic']['tactic']]} approach (fit {round(f)})."
    nums["total_m"] = round(x["total_cost_gbp"] / 1e6, 1)
    cost = (f"about {money_m(x['total_cost_gbp'])} including a year's wages" if not x["wage_missing"] else f"about {money_m(x['total_cost_gbp'])} (fee only; wage not available)")
    t += (f" At {cost} he is within {team}'s budget." if x["affordability"] == "within" else
          f" At {cost} he would be a stretch for {team}'s budget (up to 25% above its ceiling).")
    cav = []
    if x["age"] is not None and x["age"] >= 30:
        cav.append(f"age {age_txt(x['age'])}")
        nums["age"] = int(math.floor(x["age"]))
    if x["contract_out_of_date"]:
        cav.append("his contract date is out of date")
    elif x["contract_months"] is not None and x["contract_months"] <= 12:
        cav.append(f"{x['contract_months']} months left on his contract")
    if x["no_2026_27_minutes"]:
        cav.append("no 2026-27 Premier League minutes so far")
    if x["minutes_2025_26"] < 900:
        cav.append(f"a small 2025-26 sample ({int(round(x['minutes_2025_26'] / 10.0) * 10):,} minutes)")
    lo, hi = x["minutes_here_lo90"], x["minutes_here_hi90"]
    if lo is not None and hi is not None and hi - lo >= 1710:
        cav.append("the minutes estimate is uncertain")
    if x["club_points_lo90"] < 0 < x["club_points_hi90"] and p >= 0.05:
        cav.append("his points range includes zero")
    if cav:
        t += " Caveats: " + "; ".join(cav) + "."
    return t, nums


def why(pid: int, tid: int | None, view: str = "scout") -> dict:
    S = data()
    if S is None or tid is None:
        raise HTTPException(404, "no recommendation data")
    c, s, x = find(pid, tid)
    import v3
    V = v3.v3()
    team = c["team"] if c else (V.clubs.get(int(tid)) or {}).get("team", "this club")
    links = {"club": {"href": f"/club/{tid}", "text": f"Back to {team}"}, "shortlist": {"href": f"/club/{tid}/shortlist", "text": "Back to shortlist"}}
    if x is None:
        return {"available": False, "player_id": int(pid), "team_id": int(tid), "team": team, "title": f"Why he's recommended for {team}",
                "message": why_unavailable(pid, tid), "links": links}
    g = s["group"]
    text, nums = summary(x, s, c, S)
    M = x.get("measures")

    def mline(y, better):
        word = "Clearly" if y["clearly"] else "Slightly"
        rel = "better" if better else "weaker"
        out = {"text": f"{word} {rel} at {short_named(y['named'])}: {' vs '.join(fmt_pair(y['his'], y['their'], y['unit']))}",
               "metric": y["metric"], "label": y["label"], "clearly": y["clearly"], "his": y["his"], "their": y["their"]}
        if view == "analyst":
            out["analyst"] = {"his_range": [y["his_lo"], y["his_hi"]], "their_range": [y["their_lo"], y["their_hi"]], "diff_sd": y["diff_sd"],
                              "direction": y["direction"], "season": y["his_season"]}
        return out
    improves = None
    if M:
        improves = {"better": [mline(y, True) for y in M["better"]], "weaker": [mline(y, False) for y in M["weaker"]],
                    "against": ", ".join(f"{r['name']} ({int(round(r['minutes'] / 10.0) * 10):,} min)" for r in M["replaced"]),
                    "note": f"Key measures of {GROUP_PLURAL[g]} only; the players he'd replace are weighted by the minutes he would take from them. "
                            "'Clearly' = his 90% range is entirely above (or below) theirs; otherwise 'slightly'."}
    tac = c["main_tactic"]
    tot = max(1, tac["matches"])
    if g == "GK":
        style = {"gk": True, "text": GK_STYLE}
    elif x.get("fit"):
        F = x["fit"]
        rf = F.get("replaced_fit")
        style = {"gk": False, "tactic": tac["label"], "shares": [{"label": {"HIGH_PRESS_433": "High press 4-3-3", "LOW_BLOCK_541": "Low block 5-4-1",
                                                                            "COUNTER_442": "Counter-attacking (style only)"}[k], "share": round(100 * v / tot)}
                                                                 for k, v in tac["counts"].items()],
                 "fit": round(F["fit"]), "slot": F["slot_label"],
                 "text": f"{team}'s most played tactic is {tac['label']}: {round(100 * tac['counts'][tac['tactic']] / tot)}% of {tac['matches']} league matches. "
                         f"His fit for it as a {F['slot_label']}: {round(F['fit'])} (0–100; 50 = an unrelated style).",
                 "helps": [f"{y['label'].capitalize()} helps" for y in F["helps"][:3]], "hurts": [f"{y['label'].capitalize()} hurts" for y in F["hurts"][:3]],
                 "vs_replaced": (f"The players he'd replace fit {round(rf)} on average, so his style is "
                                 + ("closer to" if F["fit"] > rf + 2 else "further from" if F["fit"] < rf - 2 else "about as close to")
                                 + f" what {team} play.") if rf is not None else "No tactic fit for the players he'd replace.",
                 "note": "Tactic fit describes style, not performance."}
        if view == "analyst":
            style["analyst"] = {"fit": F["fit"], "fit_range": [F["fit_lo"], F["fit_hi"]], "season": F["season"], "team": F["team"], "helps": F["helps"],
                                "hurts": F["hurts"], "replaced": F.get("replaced"), "replaced_fit": rf, "counts": tac["counts"]}
    else:
        style = {"gk": False, "text": "No style fit available for this player (no tactic-fit row)."}
    risks = [v3.risk_beat(int(pid))["scout"]] if int(pid) in set(V.pool.player_id) else []
    if x.get("no_minutes_text"):
        risks.append(x["no_minutes_text"] + ".")
    if x.get("market_flag") and "out of date" in str(x["market_flag"]):
        risks.append("Contract date out of date in the source (treated as unknown).")
    risks += CAVEATS
    adds = {"points": f"{sg1(x['club_points'])} points a season (likely {sg1(x['club_points_lo90'])} to {sg1(x['club_points_hi90'])})",
            "role": x["role"], "takes": takes_text(x), "gap": gap_text(g, s["points_per38"]),
            "minutes": f"About {int(round(x['minutes_here'] / 10.0) * 10):,} league minutes a season here."}
    cost = {"fee": money_m(x["fee_gbp"]), "wages": (f"{money_m(x['annual_wage_gbp'])} a year ({wage_w(x['weekly_wage_gbp'])})" if x["annual_wage_gbp"] is not None
                                                    else "wage not available"),
            "total": money_m(x["total_cost_gbp"]), "contract": x["contract_until"], "per10m": f"{x['vfm']:.2f} points per £10m at {team}",
            "affordability": x["affordability"], "affordability_text": ("within budget" if x["affordability"] == "within" else "stretch (up to 25% above a ceiling)"),
            "band": band_block(c, "scout")["text"], "source": f"{x['value_source']} ({x['value_date']}); wages: {x['wage_source'] or 'not available'}"}
    out = {"available": True, "player_id": int(pid), "team_id": int(tid), "team": team, "group": g, "title": f"Why he's recommended for {team}",
           "summary": text, "summary_numbers": nums, "score": {"value": round(x["score"]), "rank": x["rank"], "of": len(s["candidates"]),
                                                               "components": comp_block(x, view), "label": S["sig"]["label"],
                                                               "text": f"Signing Score {round(x['score'])} for {team} ({x['rank']} of {len(s['candidates'])} affordable {GROUP_PLURAL[g]}).",
                                                               "context": score_context(x["rank"], len(s["candidates"]), team)},
           "adds": adds, "improves": improves, "style": style, "cost": cost, "risks": risks, "badges": badges(x), "links": links}
    if view == "analyst":
        out["analyst"] = {"score": x["score"], "weights_used": x["weights_used"], "components": x["components"], "risk_parts": x["risk_parts"],
                          "club_points": x["club_points"], "club_points_lo90": x["club_points_lo90"], "club_points_hi90": x["club_points_hi90"],
                          "minutes_here": x["minutes_here"], "minutes_here_lo90": x["minutes_here_lo90"], "minutes_here_hi90": x["minutes_here_hi90"],
                          "points_per_10m": x["vfm"], "fee_gbp": x["fee_gbp"], "weekly_wage_gbp": x["weekly_wage_gbp"], "total_cost_gbp": x["total_cost_gbp"],
                          "formulas": {k: plain_cfg(v) for k, v in S["sig"]["components"].items()}, "sources": SOURCES}
    return out


# ---------------------------------------------------------------------------------------------- /models (club value card) and glossary
def models_block() -> dict | None:
    S = data()
    if S is None:
        return None
    w = S["sig"]["weights"]
    B = S["bud"]
    return {"title": "Spending bands and the Signing Score (v6.4)",
            "scout": ["Club lists and the Full shortlist only include players a club could realistically afford: its spending band comes from its current squad's "
                      "estimated values and wages.",
                      f"The Signing Score (0–100) ranks affordable players for a club and position: Impact {round(100 * w['impact'])}%, Style fit "
                      f"{round(100 * w['style_fit'])}%, Value for money {round(100 * w['value_for_money'])}%, Risk {round(100 * w['risk'])}%.",
                      S["sig"]["label"]],
            "analyst": [f"Fee ceiling: {B['fee_ceiling']['rule']}; wage ceiling: {B['wage_ceiling']['rule']}. Squad: {B['squad']['minutes_filter']} "
                        f"{B['squad']['promoted_clubs']}",
                        f"Within budget: {B['affordability']['within_budget']}. Stretch: {B['affordability']['stretch']}. {B['fee_floor']['rule']}",
                        plain_cfg(f"Components (percentiles among a club's eligible candidates for the position): impact = {S['sig']['components']['impact']}; "
                                  f"style fit = {S['sig']['components']['style_fit']}; value for money = {S['sig']['components']['value_for_money']}; "
                                  f"risk = {S['sig']['components']['risk']}."), S["sig"]["goalkeepers"]["rule"],
                        "Set before any band, list or score was computed (config/club_budgets_v1.json, config/signing_score_v1.json; hashes in "
                        "config/v6_4_config_hashes.json). A design choice, not a tested model: weights are not tuned."]}


GLOSSARY = [
    {"term": "Spending band", "plain": "What a club could realistically pay: a fee ceiling and a weekly-wage ceiling based on its current squad's estimated values and wages.",
     "technical": "Fee ceiling = 1.5 × the 90th percentile of squad values (players with 900+ 2025-26 minutes; promoted clubs: whole squad); wage ceiling = 1.25 × the 90th percentile of weekly wages (config/club_budgets_v1.json).",
     "good": "Not a score: a filter on who is shown."},
    {"term": "Within budget", "plain": "The player's estimated fee and weekly wage are both at or below the club's ceilings.",
     "technical": "fee ≤ fee ceiling and weekly wage ≤ wage ceiling (a missing wage is judged on the fee alone, with a badge).",
     "good": "Within budget is the safer case; 'stretch' means a club would have to go above its usual spending."},
    {"term": "Stretch", "plain": "Not within budget, but no more than 25% above the club's fee or wage ceiling.",
     "technical": "fee ≤ 1.25 × fee ceiling and weekly wage ≤ 1.25 × wage ceiling; beyond that a player is not recommended.",
     "good": "Shown with a small 'stretch' badge."},
    {"term": "Signing Score", "plain": "A 0–100 ranking of affordable players for one club and position, combining impact, style fit, value for money and risk. "
                                       "A recommendation tool, not a prediction of performance.",
     "technical": "Weighted mean of four percentiles among the club's eligible candidates for the position: impact 40%, style fit 25%, value for money 20%, "
                  "risk 15% (goalkeepers: the other three re-weighted) (config/signing_score_v1.json).",
     "good": "Higher is a better fit for that club's needs and budget; compare within a club and position only."}]


# ---------------------------------------------------------------------------------------------- dashboard (app/v3.py club())
def dashboard_lists(tid: int, group: str) -> dict | None:
    """the three dashboard lists for one weakest position, in the fields club.js already reads (plus 'stretch' and 'href')"""
    c = club_data(tid)
    if c is None:
        return None
    s = next((s for s in c["sections"] if s["group"] == group), None)
    if s is None:
        return {"bargains": [], "diamonds": [], "best_value": []}
    import v3
    pool = v3.v3().pool.set_index("player_id")

    def base(x):
        return {"player_id": x["player_id"], "name": x["name"], "team": x["club_now"], "initials": x["initials"], "stretch": x["affordability"] == "stretch",
                "href": f"/player/{x['player_id']}?for={tid}&from=club",
                "club_value": {"club_points": x["club_points"], "club_points_lo90": x["club_points_lo90"], "club_points_hi90": x["club_points_hi90"],
                               "minutes": x["minutes_here"], "label": x["role"]}}
    B = s["by_id"]
    bargains = [{**base(B[p]), "market_value_gbp": B[p]["fee_gbp"], "value_source": B[p]["value_source"], "value_date": B[p]["value_date"],
                 "total_cost_gbp": B[p]["total_cost_gbp"], "club_value_per_10m": B[p]["vfm"]} for p in s["lists"]["bargains"]]
    gems = [{**base(B[p]), "age": int(math.floor(B[p]["age"])), "score_par38": float(pool.score_par38.get(p)) if p in pool.index else None,
             "price_note": None} for p in s["lists"]["hidden_gems"]]
    best = [{**base(B[p]), "club_points": B[p]["club_points"], "club_points_lo90": B[p]["club_points_lo90"], "club_points_hi90": B[p]["club_points_hi90"],
             "minutes": B[p]["minutes_here"], "label": B[p]["role"]} for p in s["lists"]["most_points"]]
    return {"bargains": bargains, "diamonds": gems, "best_value": best}


def register(api, server_module):
    js = server_module.js

    @api.get("/v64/shortlist/{team_id}")
    def _shortlist(team_id: int, view: str = "scout"):
        return js(shortlist(team_id, view))

    @api.get("/v64/why/{pid}")
    def _why(pid: int, view: str = "scout", for_: int | None = Query(None, alias="for")):
        return js(why(pid, for_, view))
