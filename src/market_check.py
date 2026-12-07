"""Market values, contracts and wages: the blank template and the checker for a filled copy (never changes the file it checks).

    python src/market_check.py template      write data/market/market_values_template.csv (UTF-8 with BOM, opens in Excel)
    python src/market_check.py check FILE    validate a filled copy: ids, numbers, currencies, dates, sources; blanks by priority; every error

Template rows (no duplicates, players by player_id): priority 1 = every hidden-gem-eligible player for 2025-26 (v2 rule); 2 = the top 50
players by PAR v2 in 2025-26; 3 = every player in the current top 2 of each position group at every 2026-27 club (by 2026-27 minutes, so
club pages can show prices). Sorted by priority, then club, then name. Value columns are blank: values are entered by hand, never downloaded.
"""
import csv
import datetime as dt
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MARKET = ROOT / "data" / "market"
TEMPLATE = MARKET / "market_values_template.csv"
COLUMNS = ["priority", "player_id", "player_name", "club", "position_group", "age", "minutes_2025_26", "par_v2_2025_26", "market_value", "currency",
           "value_source", "value_date", "contract_expiry", "weekly_wage", "wage_currency", "wage_source", "notes"]
CURRENCIES = {"GBP", "EUR"}
TOP_PAR = 50
TOP_PER_GROUP = 2


def template_frame() -> pd.DataFrame:
    P = pd.read_parquet(ROOT / "data" / "par_v2" / "par_v2.parquet", columns=["season", "player_id", "team_id", "player_name", "team", "minutes", "group", "PAR"])
    gems = pd.read_parquet(ROOT / "data" / "par_v2" / "diamonds_2025_26_v2.parquet", columns=["player_id", "eligible"])
    p1 = set(gems[gems.eligible].player_id.astype(int))
    s25 = P[P.season == "2025-26"]
    top = s25.groupby("player_id").PAR.max().sort_values(ascending=False)
    top50 = [int(p) for p in top.index[:TOP_PAR]]
    cur = P[P.season == "2026-27"].sort_values(["team_id", "group", "minutes"], ascending=[True, True, False])
    p3 = set(cur.groupby(["team_id", "group"]).head(TOP_PER_GROUP).player_id.astype(int))
    prio = {}
    for p in p1:
        prio[p] = 1
    for p in top50:
        prio.setdefault(p, 2)
    for p in p3:
        prio.setdefault(p, 3)
    last = P.groupby("player_id").season.max().rename("last")
    L = P.merge(last, on="player_id")
    L = L[L.season == L["last"]].sort_values("minutes").groupby("player_id").tail(1).set_index("player_id")
    A = pd.read_parquet(ROOT / "data" / "par" / "ages_end_of_season.parquet", columns=["season", "player_id", "age"])
    A = A[A.season == "2025-26"].astype({"player_id": "int64"}).drop_duplicates("player_id").set_index("player_id").age
    m25 = s25.groupby("player_id").minutes.sum()
    par25 = s25.groupby("player_id").PAR.sum()
    rows = []
    for p, pr in prio.items():
        x = L.loc[p]
        rows.append({"priority": pr, "player_id": p, "player_name": x.player_name, "club": x.team, "position_group": x.group,
                     "age": int(A[p]) if p in A.index else "", "minutes_2025_26": round(float(m25[p]), 1) if p in m25.index else "",
                     "par_v2_2025_26": round(float(par25[p]), 2) if p in par25.index else "",
                     **{c: "" for c in COLUMNS[8:]}})
    T = pd.DataFrame(rows, columns=COLUMNS).sort_values(["priority", "club", "player_name"], kind="stable").reset_index(drop=True)
    return T


def write_template():
    MARKET.mkdir(parents=True, exist_ok=True)
    T = template_frame()
    with open(TEMPLATE, "w", encoding="utf-8-sig", newline="") as fh:
        T.to_csv(fh, index=False)
    print(f"{TEMPLATE.relative_to(ROOT).as_posix()}: {len(T)} rows; by priority {T.priority.value_counts().sort_index().to_dict()}")
    return T


# ------------------------------------------------------------------------------------------------ check
def _num(s):
    try:
        return float(str(s).replace(",", "").strip())
    except ValueError:
        return None


def _date(s):
    try:
        return dt.date.fromisoformat(str(s).strip()) if len(str(s).strip()) == 10 else None
    except ValueError:
        return None


def validate(path: Path, template: Path = TEMPLATE, today: dt.date | None = None) -> dict:
    """Read-only validation. Returns {"rows", "errors": [(row, column, message)], "warnings": [...], "blanks_by_priority", "filled_by_priority"}.
    Blank market_value / weekly_wage / contract_expiry mean "not available" (v3.2); an expired contract date is a warning, not an error."""
    today = today or dt.date.today()
    with open(template, encoding="utf-8-sig", newline="") as fh:
        tmpl = {int(r["player_id"]): r for r in csv.DictReader(fh)}
    with open(path, encoding="utf-8-sig", newline="") as fh:
        rd = csv.DictReader(fh)
        header = rd.fieldnames or []
        rows = list(rd)
    errors, warnings = [], []
    missing = [c for c in COLUMNS if c not in header]
    if missing:
        errors.append((1, ",".join(missing), "missing columns"))
        return {"rows": len(rows), "errors": errors, "warnings": warnings, "blanks_by_priority": {}, "filled_by_priority": {}}
    seen = set()
    blanks, filled = {}, {}
    for i, r in enumerate(rows, start=2):                       # row 1 = header
        g = lambda c: (r.get(c) or "").strip()                    # noqa: E731
        pid = _num(g("player_id"))
        if pid is None or pid != int(pid) or int(pid) not in tmpl:
            errors.append((i, "player_id", f"unknown player_id '{g('player_id')}' (not in the template)"))
            continue
        pid = int(pid)
        if pid in seen:
            errors.append((i, "player_id", f"duplicate player_id {pid}"))
        seen.add(pid)
        t = tmpl[pid]
        if g("player_name") and g("player_name") != t["player_name"]:
            errors.append((i, "player_name", f"'{g('player_name')}' does not match player_id {pid} ('{t['player_name']}')"))
        pr = t["priority"]
        mv, wage = g("market_value"), g("weekly_wage")
        if mv:
            filled[pr] = filled.get(pr, 0) + 1
            v = _num(mv)
            if v is None or v <= 0:
                errors.append((i, "market_value", f"'{mv}' is not a positive number"))
            if g("currency") not in CURRENCIES:
                errors.append((i, "currency", f"'{g('currency')}' is not GBP or EUR"))
            if not g("value_source"):
                errors.append((i, "value_source", "a market value needs a source"))
            if not g("value_date"):
                errors.append((i, "value_date", "a market value needs a date"))
        else:
            blanks[pr] = blanks.get(pr, 0) + 1
            if g("currency") or g("value_source"):
                errors.append((i, "market_value", "currency or source given without a market value"))
        vd, ce = g("value_date"), g("contract_expiry")
        d1 = _date(vd) if vd else None
        d2 = _date(ce) if ce else None
        if vd and d1 is None:
            errors.append((i, "value_date", f"'{vd}' is not a valid YYYY-MM-DD date"))
        if ce and d2 is None:
            errors.append((i, "contract_expiry", f"'{ce}' is not a valid YYYY-MM-DD date"))
        if d1 and d1 > today:
            errors.append((i, "value_date", f"{vd} is in the future"))
        # v3.2: blanks mean "not available"; an expired contract date is out of date (treated as unknown, not as a free agent)
        if d2 and (d2 <= (d1 or today) or d2 < today):
            warnings.append((i, "contract_expiry", f"{ce}: contract date out of date (on or before {(d1 or today).isoformat() if d2 <= (d1 or today) else today.isoformat()}); "
                                                   f"treated as unknown, not as a free agent"))
        elif ce and not vd:
            warnings.append((i, "value_date", "contract_expiry without a value_date (no market value): months remaining counted from the check date"))
        if wage:
            w = _num(wage)
            if w is None or w <= 0:
                errors.append((i, "weekly_wage", f"'{wage}' is not a positive number"))
            if g("wage_currency") not in CURRENCIES:
                errors.append((i, "wage_currency", f"'{g('wage_currency')}' is not GBP or EUR"))
            if not g("wage_source"):
                errors.append((i, "wage_source", "a wage needs a source"))
        elif g("wage_currency") or g("wage_source"):
            errors.append((i, "weekly_wage", "wage currency or source given without a wage"))
    return {"rows": len(rows), "errors": errors, "warnings": warnings, "blanks_by_priority": dict(sorted(blanks.items())),
            "filled_by_priority": dict(sorted(filled.items()))}


def main_check(path: str) -> int:
    p = Path(path)
    if not p.exists():
        print(f"no such file: {path}")
        return 2
    r = validate(p)
    print(f"{p.name}: {r['rows']} rows")
    print("market values filled by priority: " + (", ".join(f"{k}: {v}" for k, v in r["filled_by_priority"].items()) or "none"))
    print("market values blank by priority:  " + (", ".join(f"{k}: {v}" for k, v in r["blanks_by_priority"].items()) or "none"))
    if r["warnings"]:
        print(f"{len(r['warnings'])} warning(s):")
        for row, col, msg in r["warnings"]:
            print(f"  row {row}, {col}: {msg}")
    if r["errors"]:
        print(f"{len(r['errors'])} error(s):")
        for row, col, msg in r["errors"]:
            print(f"  row {row}, {col}: {msg}")
        return 1
    print("no errors")
    return 0


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "template":
        write_template()
    elif cmd == "check" and len(sys.argv) > 2:
        sys.exit(main_check(sys.argv[2]))
    else:
        print(__doc__)
