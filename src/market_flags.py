"""Derived flags for the hand-entered market data (app v3.2). Never edits data/market/market_values.csv.

    python src/market_flags.py        -> data/market/market_flags.csv (src/bargains.py runs it first and copies the table into bargains.json)

1. Moved players: rows whose notes say the value source "lists him at <club>" or "shows no current club". With 2026-27 Premier League minutes
   (rounds 1-10) for the club in our data -> "source club mismatch - keep" (kept in every list). Without 2026-27 minutes -> "left the
   Premier League": excluded from the bargain and hidden-gem lists; his card and PAR stay, with the flag shown.
2. Contracts: contract_expiry on or before 2026-12-07 (the value date) -> "contract date out of date" (treated as unknown, not as a free agent).
Players by player_id.
"""
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MARKET = ROOT / "data" / "market"
SRC = MARKET / "market_values.csv"
OUT = MARKET / "market_flags.csv"
REFERENCE_DATE = "2026-12-07"                                    # the values' date (value_date of every filled row)
KEEP, LEFT, CONTRACT = "source club mismatch – keep", "left the Premier League", "contract date out of date"


def minutes_2026_27() -> pd.DataFrame:
    S = pd.read_parquet(ROOT / "app" / "data" / "player_seasons.parquet", columns=["season", "player_id", "team", "minutes"])
    S = S[(S.season == "2026-27") & (S.minutes > 0)]
    return S.groupby("player_id").agg(minutes_2026_27=("minutes", "sum"), club_2026_27=("team", lambda x: ", ".join(sorted(set(x)))))


def club_per_notes(note: str) -> str | None:
    if re.search(r"no current club", note, re.I):
        return "no current club"
    m = re.search(r"lists him at ([^;]+)", note)
    return m.group(1).strip() if m else None


def build() -> pd.DataFrame:
    M = pd.read_csv(SRC, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    mins = minutes_2026_27()
    rows = []
    for r in M.to_dict("records"):
        pid = int(r["player_id"])
        note = r.get("notes", "")
        cn = club_per_notes(note) if re.search(r"lists him at|no current club", note, re.I) else None
        ce = r.get("contract_expiry", "").strip()
        flags = []
        if cn:
            has = pid in mins.index
            flags.append(KEEP if has else LEFT)
        if ce and ce <= REFERENCE_DATE:
            flags.append(CONTRACT)
        if not flags:
            continue
        rows.append({"player_id": pid, "player_name": r["player_name"], "club_in_our_data": r["club"], "club_per_notes": cn or "",
                     "minutes_2026_27_r1_10": round(float(mins.minutes_2026_27.get(pid, 0.0)), 1),
                     "club_2026_27": mins.club_2026_27.get(pid, ""), "contract_expiry": ce, "flags": "; ".join(flags),
                     "exclude_from_lists": LEFT in flags, "source_note": note})
    return pd.DataFrame(rows)


def main(quiet=False):
    F = build()
    F.to_csv(OUT, index=False, encoding="utf-8-sig")
    if quiet:
        return F
    print(f"{len(F)} flagged rows -> {OUT}")
    print(F[["player_name", "club_in_our_data", "club_per_notes", "minutes_2026_27_r1_10", "club_2026_27", "flags"]].to_string(index=False))
    return F


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
