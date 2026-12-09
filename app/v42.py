"""App v4.2: the player's Contract tab (value, contract, wage, total cost, value for money, status). Read-only; data from
app/data/market/bargains.json (src/bargains.py). Registered under /api/v42/ by app/server.py. Players by player_id.

Every missing item says so ("Value not available", "Contract not available", "Wage not available"); nothing is shown as 0.
"""
import v3

NA_VALUE, NA_CONTRACT, NA_WAGE = "Value not available", "Contract not available", "Wage not available"


def gbp(x: float) -> str:
    return f"£{x / 1e6:.1f}m"


def contract(pid: int) -> dict:
    M = v3.market_data() or {}
    e = (M.get("players") or {}).get(str(int(pid))) or {}
    src = M.get("sources", {})
    vdate = (src.get("value_date") or [None])[-1]
    out = {"player_id": int(pid), "has_data": bool(e)}
    # estimated value
    if e.get("market_value_gbp"):
        v = {"available": True, "gbp": e["market_value_gbp"], "text": gbp(e["market_value_gbp"]), "source": e.get("value_source") or src.get("value"),
             "date": e.get("value_date") or vdate}
        if e.get("currency") == "EUR" and e.get("market_value"):
            v.update({"eur": e["market_value"], "eur_text": f"€{e['market_value'] / 1e6:.1f}m", "rate": M.get("eur_to_gbp"), "rate_date": M.get("rate_date")})
        v["line"] = (f"{v['text']}" + (f" (€{e['market_value'] / 1e6:.1f}m at {M.get('eur_to_gbp')} €→£, rate of {M.get('rate_date')})" if "eur" in v else "")
                     + f" · {v['source']}, {v['date']}")
    else:
        v = {"available": False, "text": NA_VALUE, "line": NA_VALUE}
    out["value"] = v
    # contract
    if e.get("contract_status") == "contract date out of date":
        c = {"available": False, "text": "contract date out of date", "expiry": e.get("contract_expiry"),
             "line": f"Contract date out of date (source lists {e.get('contract_expiry')}; treated as unknown)"}
    elif e.get("contract_expiry"):
        mo = e.get("contract_months")
        c = {"available": True, "expiry": e["contract_expiry"], "months_left": mo, "expiring": bool(e.get("expiring")),
             "line": f"Contract to {e['contract_expiry']}" + (f": {mo} months left" + (" (expiring)" if e.get("expiring") else "") if mo is not None else "")}
    else:
        c = {"available": False, "text": NA_CONTRACT, "line": NA_CONTRACT}
    out["contract"] = c
    # wage
    if e.get("annual_wage_gbp"):
        a = float(e["annual_wage_gbp"])
        w = {"available": True, "per_week_gbp": a / 52, "per_year_gbp": a, "source": e.get("wage_source") or src.get("wage"), "date": e.get("value_date") or vdate,
             "line": f"about £{a / 52:,.0f} a week, {gbp(a)} a year · {e.get('wage_source') or src.get('wage')}, {e.get('value_date') or vdate}"}
    else:
        w = {"available": False, "text": NA_WAGE, "line": NA_WAGE}
    out["wage"] = w
    # total one-season cost
    tot = e.get("total_cost_gbp")
    if tot is None and v["available"] and w["available"]:
        tot = v["gbp"] + w["per_year_gbp"]
    out["total_cost"] = ({"available": True, "gbp": tot, "line": f"{gbp(tot)} (estimated value + one season's wage)"} if tot else
                         {"available": False, "line": "Total cost not available" + ("" if v["available"] else " (no estimated value)")})
    # value for money
    if e.get("value_for_money_total") is not None:
        out["value_for_money"] = {"available": True, "points_per_10m": e["value_for_money_total"], "tier": e.get("tier_total"),
                                  "fee_only": e.get("value_for_money"), "fee_only_tier": e.get("tier"),
                                  "line": (f"{e['value_for_money_total']:.1f} league points a season per £10m of total cost" +
                                           (f" · {e['tier_total']}" if e.get("tier_total") else "")),
                                  "fee_only_line": (f"Fee only: {e['value_for_money']:.1f} points per £10m" + (f" · {e['tier']}" if e.get("tier") else ""))
                                  if e.get("value_for_money") is not None else None}
    else:
        out["value_for_money"] = {"available": False, "line": "Value for money not available" + (" (no forecast for him)" if v["available"] else "")}
    # status
    fl = v3.market_flag(pid)
    out["status"] = ({"text": v3.no_minutes_text(fl), "detail": "Not in the bargain or hidden-gem lists; this could be injury.", "excluded": True}
                     if fl and fl["excluded"] else ({"text": fl["flags"], "excluded": False} if fl else None))
    out["sources_note"] = "Estimates from public sources, entered by hand; not official club figures."
    return out


def register(api, server_module):
    js = server_module.js

    @api.get("/v42/contract/{pid}")
    def _contract(pid: int):
        return js(contract(pid))
