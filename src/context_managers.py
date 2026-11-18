"""Manager table (context-v1): a template to fill by hand, and a loader that validates a filled copy.

    python src/context_managers.py template     writes data/context/managers_template.csv (never filled in)
    python src/context_managers.py check FILE   validates a filled file; exits 1 with every problem listed

Template: one row per team and season with the team's first and last match date in the data, and empty
manager, start_date, end_date and notes. Names are never filled in by code.

Filling it in: one row per manager spell within the season. A team with a mid-season change gets one row
per manager (copy the team / season row). start_date / end_date are the spell's dates WITHIN the season:
for a manager already in charge before the season, use a date on or before the first match date (but not
before 1 July); for one still in charge at the end, use a date on or after the last match date (but not
after 30 June). Dates are YYYY-MM-DD. notes is optional (e.g. 'interim').

The loader fails unless: every team-season of the template has at least one row; manager, start_date and
end_date are filled; dates parse and start <= end; dates are inside the season (1 July - 30 June); spells
of the same team-season do not overlap; and every match of the team in that season falls in exactly one
spell.
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from context_layer import CLEAN, CONTEXT_VERSION, OUT, data_version, season_f  # noqa: E402

TEMPLATE = OUT / "managers_template.csv"
COLUMNS = ["context_version", "data_version", "team", "season", "first_match_date", "last_match_date", "manager",
           "start_date", "end_date", "notes"]


class ManagerTableError(ValueError):
    """Raised with every problem found, one per line."""


def team_matches() -> pd.DataFrame:
    m = pd.read_parquet(CLEAN / "matches_all.parquet", columns=["match_id", "season", "start_date", "home_team", "away_team"])
    m["season"] = m.season.map(season_f)
    m["date"] = pd.to_datetime(m.start_date).dt.normalize()
    return pd.concat([m[["match_id", "season", "date", "home_team"]].rename(columns={"home_team": "team"}),
                      m[["match_id", "season", "date", "away_team"]].rename(columns={"away_team": "team"})], ignore_index=True)


def write_template(path: Path = TEMPLATE) -> Path:
    tm = team_matches()
    t = (tm.groupby(["team", "season"]).date.agg(["min", "max"]).reset_index()
         .rename(columns={"min": "first_match_date", "max": "last_match_date"}))
    for c in ("first_match_date", "last_match_date"):
        t[c] = t[c].dt.strftime("%Y-%m-%d")
    t["manager"] = t["start_date"] = t["end_date"] = t["notes"] = ""
    t["context_version"], t["data_version"] = CONTEXT_VERSION, data_version()
    path.parent.mkdir(parents=True, exist_ok=True)
    t.sort_values(["season", "team"])[COLUMNS].to_csv(path, index=False)
    return path


def season_window(season: str) -> tuple[pd.Timestamp, pd.Timestamp]:
    y = int(season[:4])
    return pd.Timestamp(y, 7, 1), pd.Timestamp(y + 1, 6, 30)


def load_managers(path, matches: pd.DataFrame | None = None) -> pd.DataFrame:
    """Read and validate a filled manager table; returns it with parsed dates. Raises ManagerTableError."""
    path = Path(path)
    if not path.exists():
        raise ManagerTableError(f"{path} does not exist")
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = [c for c in ("team", "season", "manager", "start_date", "end_date") if c not in df.columns]
    if missing:
        raise ManagerTableError(f"{path}: missing columns {missing}")
    tm = team_matches() if matches is None else matches
    problems = []
    need = set(zip(tm.team, tm.season))
    have = set(zip(df.team, df.season))
    for t, s in sorted(need - have):
        problems.append(f"{t} {s}: no row")
    for t, s in sorted(have - need):
        problems.append(f"{t} {s}: not a team-season in the data")
    for i, r in df.iterrows():
        where = f"row {i + 2} ({r.team} {r.season})"
        for c in ("manager", "start_date", "end_date"):
            if not str(r[c]).strip():
                problems.append(f"{where}: {c} is empty")
    df["start"] = pd.to_datetime(df.start_date.str.strip(), format="%Y-%m-%d", errors="coerce")
    df["end"] = pd.to_datetime(df.end_date.str.strip(), format="%Y-%m-%d", errors="coerce")
    for i, r in df.iterrows():
        where = f"row {i + 2} ({r.team} {r.season}, {r.manager or 'no name'})"
        for c, v in (("start_date", r.start), ("end_date", r.end)):
            if str(r[c]).strip() and pd.isna(v):
                problems.append(f"{where}: {c} '{r[c]}' is not a YYYY-MM-DD date")
        if pd.notna(r.start) and pd.notna(r.end):
            if r.start > r.end:
                problems.append(f"{where}: start_date is after end_date")
            if (r.team, r.season) in need:
                lo, hi = season_window(r.season)
                if r.start < lo or r.end > hi:
                    problems.append(f"{where}: dates must be inside the season ({lo.date()} to {hi.date()})")
    ok = df.dropna(subset=["start", "end"])
    for (t, s), g in ok.groupby(["team", "season"]):
        g = g.sort_values("start")
        for a, b in zip(g.itertuples(), list(g.itertuples())[1:]):
            if b.start <= a.end:
                problems.append(f"{t} {s}: spells overlap ({a.manager} to {a.end.date()}, {b.manager} from {b.start.date()})")
        for d in tm[(tm.team == t) & (tm.season == s)].date:
            n = int(((g.start <= d) & (d <= g.end)).sum())
            if n != 1:
                problems.append(f"{t} {s}: match on {d.date()} is covered by {n} spells (needs exactly 1)")
    if problems:
        raise ManagerTableError(f"{path}: {len(problems)} problem(s)\n" + "\n".join(problems))
    return df


def main() -> int:
    if len(sys.argv) > 1 and sys.argv[1] == "check":
        try:
            df = load_managers(sys.argv[2])
        except ManagerTableError as e:
            print(e)
            return 1
        print(f"OK: {len(df)} spells")
        return 0
    print(write_template())
    return 0


if __name__ == "__main__":
    sys.exit(main())
