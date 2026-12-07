"""Writes config/bargains.json (rules + settings sha256 over "rules"; "user_settings" holds the EUR->GBP rate the user sets). Run once,
before any market data exists."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

RULES = {
    "name": "Bargains v1: market values, contracts and wages (value for money; descriptive)",
    "written": "2026-12-06",
    "status": "written and committed BEFORE any market data existed (data/market/ has only the blank template)",
    "data": {
        "file": "data/market/market_values.csv (a filled copy of data/market/market_values_template.csv; entered by hand, never downloaded)",
        "check": "python src/market_check.py check FILE must pass before scoring",
        "players": "matched by player_id"
    },
    "currency": {
        "base": "GBP",
        "rule": "EUR values (market value and wages) are converted to GBP at the fixed rate user_settings.eur_to_gbp (GBP per 1 EUR) dated user_settings.rate_date",
        "refuse": "scoring refuses to run while user_settings.eur_to_gbp is '[RATE]' or not a positive number, or rate_date is not a valid YYYY-MM-DD date"
    },
    "value_for_money": {
        "general": "forecast PAR per 38 matches (M0 forecast, as for hidden gems: (forecast value/90 - PAR v2 replacement/90 of his group) x 38 x k x b; data/par/diamonds_pool_2025_26.parquet + data/par_v2/levels_v2.csv, k and b from app/data/par/departure_bk.json B) per GBP 10m of market value = par38 / (market_value_gbp / 10,000,000)",
        "club": "at a specific club: club value (club-value v1, amendment 1: extra league points a season) per GBP 10m of market value",
        "no_forecast": "players without a 2025-26 pool row (no forecast) show their price and contract but no value for money and no tier"
    },
    "contract": {"months_remaining": "whole months from value_date to contract_expiry (calendar months, rounded down)", "expiring_if_months_at_most": 18},
    "tiers": {
        "population": "players with a market value AND a forecast; players with forecast PAR per 38 <= 0 are tiered 'Not recommended on performance' and excluded from the quartiles",
        "quartiles": "value for money quartiles among the remaining players (numpy percentile, linear): top 25% = value for money >= 75th percentile; bottom 25% = <= 25th percentile",
        "Premium": "bottom 25% for value for money OR market value > GBP 80m (checked first)",
        "Bargain": "top 25% for value for money AND market value <= GBP 40m",
        "Fair price": "everyone else (the middle 50%, and top-25% players above GBP 40m)",
        "Not recommended on performance": "forecast PAR per 38 <= 0"
    },
    "wages": "if entered: cost context only, shown as an annual figure (weekly x 52, converted to GBP) and labelled 'estimate'; never part of the score",
    "display": {"source": "every market value shows its source and date; every wage shows its source and the word 'estimate'",
                "plain_words": "about X league points a season for every GBP 10m (X = value for money, one decimal)",
                "verdict": "DESCRIPTIVE ('Description' in Scout view): no validation claim"},
    "export": "python src/bargains.py: runs only when data/market/market_values.csv exists and the check passes; archives the previous app/data/market/ copy with sha256 hashes to app/data_archive/pre_bargains/<UTC timestamp>/ first, then writes app/data/market/bargains.json; until then the app shows 'price not entered'"
}
USER = {"eur_to_gbp": "[RATE]", "rate_date": "[RATE DATE]", "note": "[RATE] to be set by the user: GBP per 1 EUR, with the date (YYYY-MM-DD) the rate was taken. Editing these two fields does not change settings_sha256."}


def canon(o):
    return json.dumps(o, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


if __name__ == "__main__":
    out = ROOT / "config" / "bargains.json"
    if out.exists():
        raise SystemExit(f"{out} exists; never overwritten")
    assert not (ROOT / "data" / "market" / "market_values.csv").exists(), "market data exists: the rules must come first"
    body = {"rules": RULES, "user_settings": USER, "settings_sha256": hashlib.sha256(canon(RULES)).hexdigest()}
    out.write_text(json.dumps(body, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(body["settings_sha256"])
