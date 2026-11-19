"""Manager table: a template to fill by hand, a loader that validates a filled copy, and a match-by-match
cross-check against the manager named on every saved match page.

    python src/context_managers.py template      writes data/context/managers_template.csv (never filled in)
    python src/context_managers.py check FILE    validates a filled file; exits 1 with every problem listed
    python src/context_managers.py crosscheck    validates data/context/managers_filled.csv, reads the pages,
                                                 writes manager_by_match.parquet and the disagreement list

Filled file: one row per manager spell (several per team-season are expected). Columns team, season, manager,
start_date, end_date (others, e.g. role and notes, are kept). Blank start_date = the team's first match of
that season; blank end_date = its last match. Team names may be the full club name; they are mapped to the
data's names (exact, or TEAM_ALIASES) and every mapping is written out.

The loader fails (listing every problem) unless: every team name maps; every team-season in the data has a
row; manager is filled; given dates parse and lie inside the season (1 July - 30 June); start <= end; spells
of a team-season do not overlap; and every match of the team in that season is covered by exactly one
spell. A same-day handover (one spell ends and the next starts on the same date, with no match of that team
on that date) is not an overlap; it is recorded in the 'handover_day' column.

Names are never filled in by code; the input files are never modified.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from context_layer import CLEAN, CONTEXT_VERSION, OUT, ROOT, data_version, season_f  # noqa: E402

TEMPLATE = OUT / "managers_template.csv"
FILLED = OUT / "managers_filled.csv"
COLUMNS = ["context_version", "data_version", "team", "season", "first_match_date", "last_match_date", "manager",
           "start_date", "end_date", "notes"]
CROSS_VERSION = "context-v1.1"
# Full club names (as written in a filled table) -> the team names in our data. Exact names map to themselves.
TEAM_ALIASES = {
    "Brighton & Hove Albion": "Brighton", "Ipswich Town": "Ipswich", "Leicester City": "Leicester",
    "Manchester City": "Man City", "Manchester United": "Man Utd", "Newcastle United": "Newcastle",
    "Tottenham Hotspur": "Tottenham", "West Ham United": "West Ham", "Wolverhampton Wanderers": "Wolves",
    "Leeds United": "Leeds", "Coventry City": "Coventry", "Hull City": "Hull",
}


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


def team_ids() -> dict:
    m = pd.read_parquet(CLEAN / "matches_all.parquet", columns=["home_team_id", "home_team", "away_team_id", "away_team"])
    pairs = pd.concat([m[["home_team", "home_team_id"]].set_axis(["team", "team_id"], axis=1),
                       m[["away_team", "away_team_id"]].set_axis(["team", "team_id"], axis=1)]).drop_duplicates()
    assert pairs.team.is_unique and pairs.team_id.is_unique, "team names and ids must be one-to-one"
    return dict(zip(pairs.team, pairs.team_id.astype(int)))


def map_team(name: str, known: set) -> str | None:
    name = str(name).strip()
    if name in known:
        return name
    alias = TEAM_ALIASES.get(name)
    return alias if alias in known else None


def load_managers(path, matches: pd.DataFrame | None = None, strict: bool = True) -> pd.DataFrame:
    """Read and validate a manager table (rules in the module docstring). Returns one row per spell with the
    data's team name, the name in the file, filled-in dates (YYYY-MM-DD) and flags for filled dates.
    strict=False (cross-check only) returns the spells anyway, with the problems in df.attrs["problems"]."""
    path = Path(path)
    if not path.exists():
        raise ManagerTableError(f"{path} does not exist")
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = [c for c in ("team", "season", "manager", "start_date", "end_date") if c not in df.columns]
    if missing:
        raise ManagerTableError(f"{path}: missing columns {missing}")
    tm = team_matches() if matches is None else matches
    known = set(tm.team)
    problems = []
    df["team_in_file"] = df.team
    df["team"] = [map_team(t, known) for t in df.team_in_file]
    for i, r in df[df.team.isna()].iterrows():
        problems.append(f"row {i + 2}: team '{r.team_in_file}' does not map to a team in the data")
    df = df[df.team.notna()].copy()
    need = set(zip(tm.team, tm.season))
    have = set(zip(df.team, df.season))
    for t, s in sorted(need - have):
        problems.append(f"{t} {s}: no row")
    for t, s in sorted(have - need):
        problems.append(f"{t} {s}: not a team-season in the data")
    for i, r in df.iterrows():
        if not str(r.manager).strip():
            problems.append(f"row {i + 2} ({r.team_in_file} {r.season}): manager is empty")
    span = tm.groupby(["team", "season"]).date.agg(["min", "max"])
    df["start"] = pd.to_datetime(df.start_date.str.strip(), format="%Y-%m-%d", errors="coerce")
    df["end"] = pd.to_datetime(df.end_date.str.strip(), format="%Y-%m-%d", errors="coerce")
    for i, r in df.iterrows():
        where = f"row {i + 2} ({r.team_in_file} {r.season}, {r.manager or 'no name'})"
        for c, v in (("start_date", r.start), ("end_date", r.end)):
            if str(r[c]).strip() and pd.isna(v):
                problems.append(f"{where}: {c} '{r[c]}' is not a YYYY-MM-DD date")
            if pd.notna(v) and (r.team, r.season) in need:
                lo, hi = season_window(r.season)
                if v < lo or v > hi:
                    problems.append(f"{where}: {c} {v.date()} is outside the season ({lo.date()} to {hi.date()}): "
                                    "dates must be inside the season")
    key = list(zip(df.team, df.season))
    df["start_filled"] = df.start_date.str.strip() == ""
    df["end_filled"] = df.end_date.str.strip() == ""
    df["start"] = [s if not f else span["min"].get(k, pd.NaT) for s, f, k in zip(df.start, df.start_filled, key)]
    df["end"] = [e if not f else span["max"].get(k, pd.NaT) for e, f, k in zip(df.end, df.end_filled, key)]
    for i, r in df.iterrows():
        if pd.notna(r.start) and pd.notna(r.end) and r.start > r.end:
            problems.append(f"row {i + 2} ({r.team_in_file} {r.season}, {r.manager}): start {r.start.date()} is after end "
                            f"{r.end.date()}")
    df["handover_day"] = None
    ok = df.dropna(subset=["start", "end"])
    for (t, s), g in ok.groupby(["team", "season"]):
        g = g.sort_values(["start", "end"])
        dates = tm[(tm.team == t) & (tm.season == s)].date
        rows = list(g.itertuples())
        for a, b in zip(rows, rows[1:]):
            if b.start < a.end or (b.start == a.end and (dates == a.end).any()):
                problems.append(f"{t} {s}: spells overlap ({a.manager} to {a.end.date()}, {b.manager} from {b.start.date()})")
            elif b.start == a.end:
                df.loc[[a.Index, b.Index], "handover_day"] = str(a.end.date())
        for d in dates:
            n = int(((g.start <= d) & (d <= g.end)).sum())
            if n != 1:
                problems.append(f"{t} {s}: match on {d.date()} is covered by {n} spells (needs exactly 1)")
    if problems and strict:
        raise ManagerTableError(f"{path}: {len(problems)} problem(s)\n" + "\n".join(problems))
    df = df.dropna(subset=["start", "end"]).copy()
    df["start_date"] = df.start.dt.strftime("%Y-%m-%d")
    df["end_date"] = df.end.dt.strftime("%Y-%m-%d")
    df = df.drop(columns=["start", "end"])
    df.attrs["problems"] = problems
    return df


# ------------------------------------------------------------------------------------- page cross-check
def page_managers(match_ids=None) -> pd.DataFrame:
    """managerName of both teams, read from every saved match page (read-only). The matchCentreData object is
    decoded with json's raw_decode from its opening brace (the same object extract.extract_object returns)."""
    import json
    import extract
    m = pd.read_parquet(CLEAN / "matches_all.parquet", columns=["match_id", "home_team_id", "away_team_id"])
    if match_ids is not None:
        m = m[m.match_id.isin(set(match_ids))]
    from concurrent.futures import ThreadPoolExecutor

    def read(mid):                                   # disk-bound (about 2 s per cold page), so read in threads
        p = extract.find_page(int(mid))
        text = extract.read_text(p)
        d, _ = json.JSONDecoder().raw_decode(text, text.find("{", text.find(extract.KEY)))
        return p, {"home": d["home"], "away": d["away"]}

    with ThreadPoolExecutor(max_workers=12) as pool:
        pages = list(pool.map(read, m.match_id))
    rows = []
    for r, (p, d) in zip(m.itertuples(), pages):
        if {d["home"]["teamId"], d["away"]["teamId"]} != {r.home_team_id, r.away_team_id}:
            raise ValueError(f"page {p} has other teams than match {r.match_id}")
        for side in ("home", "away"):
            rows.append({"match_id": int(r.match_id), "team_id": int(d[side]["teamId"]), "side": side,
                         "page_manager": d[side].get("managerName"), "page_file": p.relative_to(ROOT).as_posix()})
    return pd.DataFrame(rows)


def norm_name(s) -> list:
    import unicodedata
    s = unicodedata.normalize("NFKD", "" if s is None or (isinstance(s, float) and np.isnan(s)) else str(s))
    s = s.encode("ascii", "ignore").decode().lower()
    return [w for w in s.replace("-", " ").replace("'", "").replace(".", " ").split() if w]


def same_person(a, b) -> bool:
    """Names agree if, without accents and case, every word of the shorter name is in the longer one (pages
    often give full names: 'Marco Alexandre Saraiva da Silva' = 'Marco Silva')."""
    x, y = norm_name(a), norm_name(b)
    if not x or not y:
        return False
    short, long_ = (x, y) if len(x) <= len(y) else (y, x)
    return all(w in long_ for w in short)


def league_team_matches() -> pd.DataFrame:
    ids = team_ids()
    m = pd.read_parquet(CLEAN / "matches_all.parquet", columns=["match_id", "season", "start_date", "home_team",
                                                                 "away_team"])
    m["season"] = m.season.map(season_f)
    m["date"] = pd.to_datetime(m.start_date).dt.normalize()
    tm = pd.concat([m.assign(team=m.home_team, opponent=m.away_team, home=True),
                    m.assign(team=m.away_team, opponent=m.home_team, home=False)], ignore_index=True)
    tm["team_id"] = tm.team.map(ids)
    return tm.drop(columns=["home_team", "away_team", "start_date"])


def manager_by_match(spells: pd.DataFrame, pages: pd.DataFrame, tm: pd.DataFrame | None = None,
                     version: str | None = None) -> pd.DataFrame:
    """One row per team and league match: the table's manager, the page's, and the value used: the table's
    when both agree ('both agree'), the page's where they disagree ('page', flagged), the table's where the
    page has no name ('table')."""
    tm = league_team_matches() if tm is None else tm.copy()
    sp = spells.assign(start=pd.to_datetime(spells.start_date), end=pd.to_datetime(spells.end_date))
    out, n_cover = [], []
    for r in tm.itertuples():
        g = sp[(sp.team == r.team) & (sp.season == r.season) & (sp.start <= r.date) & (r.date <= sp.end)]
        out.append(" / ".join(g.manager) if len(g) else None)
        n_cover.append(len(g))
    tm["manager_table"] = out
    tm["table_spells_covering"] = n_cover
    tm = tm.merge(pages[["match_id", "team_id", "page_manager"]], on=["match_id", "team_id"], how="left")
    has_page = tm.page_manager.notna() & (tm.page_manager.astype(str).str.strip() != "")
    # an ambiguous table value (a match covered by two spells, only in a table that failed validation) agrees
    # with the page if the page names one of its managers; the page value is then used and flagged
    amb = tm.table_spells_covering > 1
    agree = np.array([(not a_) and same_person(a, b) for a, b, a_ in zip(tm.manager_table, tm.page_manager, amb)])
    page_in_amb = np.array([a_ and any(same_person(x, b) for x in str(a).split(" / "))
                            for a, b, a_ in zip(tm.manager_table, tm.page_manager, amb)])
    tm["table_ambiguous"] = amb
    tm["source"] = np.where(agree, "both agree", np.where(has_page, "page", "table"))
    tm["manager"] = np.where(tm.source == "page", tm.page_manager, tm.manager_table)
    tm["disagreement"] = has_page & ~agree & ~page_in_amb
    tm["exact_name"] = tm.manager_table == tm.page_manager
    tm["date"] = pd.to_datetime(tm.date).dt.strftime("%Y-%m-%d")
    tm["context_version"], tm["data_version"] = CROSS_VERSION, version or data_version()
    cols = ["context_version", "data_version", "season", "match_id", "date", "team_id", "team", "opponent", "home",
            "manager", "source", "disagreement", "table_ambiguous", "manager_table", "page_manager", "exact_name"]
    return tm[cols].sort_values(["season", "date", "match_id", "team"]).reset_index(drop=True)


def run_cross_check(path=FILLED) -> dict:
    spells = load_managers(path, strict=False)       # problems are reported, never fixed here
    ids = team_ids()
    spells["team_id"] = spells.team.map(ids)
    pages = page_managers()
    pages.to_parquet(OUT / "page_managers.parquet", index=False)
    mbm = manager_by_match(spells, pages)
    mbm.to_parquet(OUT / "manager_by_match.parquet", index=False)
    spells.assign(context_version=CROSS_VERSION).to_csv(OUT / "managers_validated.csv", index=False)
    mapping = spells[["team_in_file", "team", "team_id"]].drop_duplicates().sort_values("team_in_file")
    mapping.to_csv(OUT / "manager_team_mapping.csv", index=False)
    dis = mbm[mbm.disagreement]
    dis.to_csv(OUT / "manager_disagreements.csv", index=False)
    problems = spells.attrs.get("problems", [])
    (OUT / "managers_validation.txt").write_text("\n".join(problems) or "OK", encoding="utf-8")
    return {"spells": spells, "pages": pages, "mbm": mbm, "mapping": mapping, "disagreements": dis, "problems": problems}


def main() -> int:
    if len(sys.argv) > 1 and sys.argv[1] == "check":
        try:
            df = load_managers(sys.argv[2])
        except ManagerTableError as e:
            print(e)
            return 1
        print(f"OK: {len(df)} spells")
        return 0
    if len(sys.argv) > 1 and sys.argv[1] == "crosscheck":
        try:
            r = run_cross_check()
        except ManagerTableError as e:
            print(e)
            return 1
        print(r["mapping"].to_string(index=False))
        print(f"{len(r['disagreements'])} disagreements; validation problems: {r['problems'] or 'none'}")
        return 0
    print(write_template())
    return 0


if __name__ == "__main__":
    sys.exit(main())
