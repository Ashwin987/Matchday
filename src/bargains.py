"""Bargains v1: value for money, contracts and wages from hand-entered market data. Rules: config/bargains.json (verified on every run).

    python src/bargains.py            runs only if data/market/market_values.csv exists, the check passes and the EUR->GBP rate is set;
                                      archives app/data/market/ (sha256) to app/data_archive/pre_bargains/<UTC>/ and writes app/data/market/bargains.json

DESCRIPTIVE: no validation claim. Players by player_id. Registered rule: wages are cost context only. v3.3 user setting
(config/bargains.json user_settings.total_cost, outside settings_sha256): also ranks by total cost = fee + weekly wage x 52 (tier_total,
value_for_money_total); the fee-only figures (tier, value_for_money) are still written.
"""
import datetime as dt
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import market_check as mc  # noqa: E402

CFG = ROOT / "config" / "bargains.json"
FILE = mc.MARKET / "market_values.csv"
APP_OUT = ROOT / "app" / "data" / "market"
ARCHIVE = ROOT / "app" / "data_archive" / "pre_bargains"
TEN_M = 10_000_000
REFERENCE_DATE = "2026-12-07"                                       # rows without a value_date: contract months counted from the values' date


class Refused(SystemExit):
    pass


def canon(o):
    return json.dumps(o, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def config(path: Path = CFG) -> dict:
    body = json.loads(path.read_text(encoding="utf-8"))
    if hashlib.sha256(canon(body["rules"])).hexdigest() != body["settings_sha256"]:
        raise ValueError("config/bargains.json rules changed after they were written")
    return body


def rate(body: dict) -> tuple[float, str]:
    u = body["user_settings"]
    try:
        r = float(u["eur_to_gbp"])
    except (TypeError, ValueError):
        raise Refused("refused: the EUR->GBP rate in config/bargains.json user_settings.eur_to_gbp is not set ('[RATE]'); set it with its date first")
    if not r > 0:
        raise Refused("refused: the EUR->GBP rate must be a positive number")
    if mc._date(u.get("rate_date", "")) is None:
        raise Refused("refused: user_settings.rate_date must be a valid YYYY-MM-DD date")
    return r, u["rate_date"]


def months_between(a: dt.date, b: dt.date) -> int:
    m = (b.year - a.year) * 12 + (b.month - a.month)
    return m - (1 if b.day < a.day else 0)


def forecasts() -> pd.DataFrame:
    """forecast PAR per 38 (M0, as for hidden gems) with the PAR v2 replacement level and the amended k x b."""
    pool = pd.read_parquet(ROOT / "data" / "par" / "diamonds_pool_2025_26.parquet", columns=["player_id", "group", "forecast_p90", "m0_ok"])
    lv = pd.read_csv(ROOT / "data" / "par_v2" / "levels_v2.csv").set_index("group").replacement_v2_p90
    B = json.loads((ROOT / "app" / "data" / "par" / "departure_bk.json").read_text(encoding="utf-8"))["B"]
    pool["par38"] = (pool.forecast_p90 - pool.group.map(lv)) * 38 * B["k"] * B["b"]
    return pool.set_index("player_id")


def load_flags() -> dict:
    """derived flags (src/market_flags.py): player_id -> {flags, exclude}; empty if not built"""
    p = mc.MARKET / "market_flags.csv"
    if not p.exists():
        return {}
    F = pd.read_csv(p, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    return {int(r["player_id"]): {"flags": r["flags"], "exclude": r["exclude_from_lists"] == "True"} for r in F.to_dict("records")}


def score(df: pd.DataFrame, body: dict, flags: dict | None = None) -> dict:
    """Tiers and value for money from a validated market table (rows with a market value)."""
    flags = load_flags() if flags is None else flags
    R = body["rules"]
    r, rdate = rate(body)
    F = forecasts()
    exp_m = R["contract"]["expiring_if_months_at_most"]
    g = lambda x: (str(x).strip() if x is not None and str(x) != "nan" else "")  # noqa: E731
    out = {}
    for x in df.to_dict("records"):
        pid = int(x["player_id"])
        e = {"player_id": pid, "player_name": g(x.get("player_name"))}
        mv = mc._num(g(x.get("market_value"))) if g(x.get("market_value")) else None
        if mv:
            cur = g(x["currency"])
            e.update({"market_value": mv, "currency": cur, "market_value_gbp": mv * (r if cur == "EUR" else 1.0), "value_source": g(x["value_source"]),
                      "value_date": g(x["value_date"])})
        e.update({"club": g(x.get("club")), "group": g(x.get("position_group")), "age": mc._num(g(x.get("age"))) if g(x.get("age")) else None})
        fl = flags.get(pid, {})
        if fl:
            e["flags"] = fl["flags"]
            e["excluded"] = bool(fl["exclude"])
        if g(x.get("contract_expiry")):
            e["contract_expiry"] = g(x["contract_expiry"])
            ref = dt.date.fromisoformat(g(x["value_date"])) if g(x.get("value_date")) else dt.date.fromisoformat(REFERENCE_DATE)
            m = months_between(ref, dt.date.fromisoformat(e["contract_expiry"]))
            if m <= 0:                                                    # v3.2: an expired date is out of date -> unknown, not a free agent
                e.update({"contract_months": None, "expiring": None, "contract_status": "contract date out of date"})
            else:
                e.update({"contract_months": m, "expiring": m <= exp_m})
        if g(x.get("weekly_wage")):
            w = mc._num(g(x["weekly_wage"]))
            wc = g(x["wage_currency"])
            e.update({"weekly_wage": w, "wage_currency": wc, "annual_wage_gbp": w * 52 * (r if wc == "EUR" else 1.0), "wage_source": g(x["wage_source"]),
                      "wage_label": "estimate"})
        if g(x.get("notes")):
            e["notes"] = g(x["notes"])
        if pid in F.index:
            e["par38"] = float(F.loc[pid, "par38"])
            e["forecast_basis"] = "M0 forecast" if bool(F.loc[pid, "m0_ok"]) and F.loc[pid, "group"] != "GK" else "shrunk own value (no M0 forecast)"
            if mv:
                e["value_for_money"] = e["par38"] / (e["market_value_gbp"] / TEN_M)
                wage = e.get("annual_wage_gbp")                           # v3.3 user setting: total cost = fee + weekly wage x 52 (gross)
                e["total_cost_gbp"] = e["market_value_gbp"] + (wage or 0.0)
                e["wage_missing"] = not wage
                e["value_for_money_total"] = e["par38"] / (e["total_cost_gbp"] / TEN_M)
        out[pid] = e
    tierable = [e for e in out.values() if "value_for_money" in e and e["par38"] > 0 and not e.get("excluded")]   # v3.2: left the PL -> not ranked
    for e in out.values():
        if "market_value_gbp" in e and "par38" in e and e["par38"] <= 0 and not e.get("excluded"):
            e["tier"] = e["tier_total"] = "Not recommended on performance"

    def tiers_by(field, tier_key):
        if not tierable:
            return None, None
        v = np.array([e[field] for e in tierable])
        q25, q75 = float(np.percentile(v, 25)), float(np.percentile(v, 75))
        for e in tierable:
            gbp = e["market_value_gbp"]                                 # the GBP 40m / 80m price limits stay on the fee
            if e[field] <= q25 or gbp > 80 * 1_000_000:
                e[tier_key] = "Premium"
            elif e[field] >= q75 and gbp <= 40 * 1_000_000:
                e[tier_key] = "Bargain"
            else:
                e[tier_key] = "Fair price"
        return q25, q75

    q25, q75 = tiers_by("value_for_money", "tier")                     # registered rule: fee only
    tq25, tq75 = tiers_by("value_for_money_total", "tier_total")       # v3.3 user setting: fee + 52 x weekly wage
    for e in out.values():
        if "value_for_money" in e:
            e["plain"] = f"about {e['value_for_money']:.1f} league points a season for every £10m"
    tiers = {}
    for e in out.values():
        if "tier" in e:
            tiers[e["tier"]] = tiers.get(e["tier"], 0) + 1
    tiers_total = {}
    for e in out.values():
        if "tier_total" in e:
            tiers_total[e["tier_total"]] = tiers_total.get(e["tier_total"], 0) + 1
    tc = body["user_settings"].get("total_cost", {})
    return {"settings_sha256": body["settings_sha256"], "eur_to_gbp": r, "rate_date": rdate, "quartiles": {"q25": q25, "q75": q75},
            "quartiles_total": {"q25": tq25, "q75": tq75}, "tiers_total": tiers_total,
            "include_wages_default": bool(tc.get("include_wages_default", False)), "total_cost_rule": tc.get("rule"), "total_cost_label": tc.get("label"),
            "tiers": tiers, "n_with_value": sum(1 for e in out.values() if "market_value_gbp" in e), "verdict": "DESCRIPTIVE",
            "n_excluded_left_pl": sum(1 for e in out.values() if e.get("excluded")),
            "sources": {"value": "Estimated value (FootballTransfers ETV)", "wage": "Estimated wage (Salary Sport)",
                        "value_date": sorted({e["value_date"] for e in out.values() if e.get("value_date")})},
            "players": {str(k): v for k, v in out.items()}}


def sha_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def run(file: Path = FILE, out: Path = APP_OUT, archive: Path = ARCHIVE, cfg: Path = CFG, template: Path = mc.TEMPLATE, today=None) -> dict:
    body = config(cfg)
    if not file.exists():
        raise Refused(f"refused: {file} does not exist (fill a copy of {template.name} and save it as {file.name})")
    rate(body)
    chk = mc.validate(file, template, today)
    if chk["errors"]:
        raise Refused(f"refused: the market check found {len(chk['errors'])} error(s); run python src/market_check.py check {file}")
    df = pd.read_csv(file, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    flags, Fl = {}, None
    if file == FILE:                                                       # the real market file: derived flags first (src/market_flags.py)
        import market_flags
        Fl = market_flags.main(quiet=True)
        flags = {int(r["player_id"]): {"flags": r["flags"], "exclude": bool(r["exclude_from_lists"])} for r in Fl.to_dict("records")}
    res = score(df, body, flags)
    if Fl is not None:
        res["flags_table"] = json.loads(Fl.to_json(orient="records", force_ascii=False))
    res["source_file"] = file.name
    res["source_file_sha256"] = sha_file(file)
    res["built_utc"] = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    if out.exists() and any(out.iterdir()):                                # archive the previous copy first, with hashes
        stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        dst = archive / stamp
        dst.mkdir(parents=True, exist_ok=False)
        hashes = {}
        for f in sorted(out.iterdir()):
            shutil.copy2(f, dst / f.name)
            hashes[f.name] = sha_file(f)
            assert sha_file(dst / f.name) == hashes[f.name]
        (dst / "hashes.json").write_text(json.dumps(hashes, indent=1), encoding="utf-8")
    out.mkdir(parents=True, exist_ok=True)
    (out / "bargains.json").write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(f"bargains: {res['n_with_value']} players with a market value; tiers {res['tiers']}")
    return res


if __name__ == "__main__":
    try:
        run()
    except Refused as e:
        print(e.code)
        sys.exit(1)
