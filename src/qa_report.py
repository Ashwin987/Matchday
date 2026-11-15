"""Read-only QA audit of the parsed WhoScored data.

Reads data/clean/ (manifest, combined tables of PASSING matches, per-match folders)
and the saved pages in data/raw/manual/ (for the embedded stats and incidents).
Changes nothing. Writes data/checks/qa_report_<season>.html, qa_report_all.html and qa_summary.csv.
Run after src/batch.py and src/build_tables.py:  python src/qa_report.py [--open]
"""
import argparse
import html
import json
import re
import sys
import webbrowser
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import accepted_issues  # noqa: E402
from extract import MANUAL, ROOT, load  # noqa: E402
from verify import STAT_KEY, metric_masks  # noqa: E402

CLEAN = ROOT / "data" / "clean"
CHECKS = ROOT / "data" / "checks"
L, W = 105.0, 68.0
POSTS = (W / 2 - 3.66, W / 2 + 3.66)
CROSSBAR_Z = 40.0   # goal_mouth_z is in source units; goals in this data reach 34.8
SHOTS = ["SavedShot", "MissedShots", "Goal", "ShotOnPost"]
EXPECTED_COMP = "Premier League"
CURRENT_SEASON = "2026-27"          # partial season; earlier seasons are complete (380 matches)
FULL_SEASON = {"matches": 380, "teams": 20, "per_team": 38, "home": 19, "away": 19, "rounds": 38}
EARLIER_SEASON_MATCHES = [1821376, 1903356, 1903449]
DIST_METRICS = ["passes", "shots", "touches", "tackles attempted", "clearances", "goals"]
DIST_THRESHOLD = 0.15
# Plain-language rule shown at the top of a section whenever it has INFO or accepted items.
RULES = {
    "3": "A gap of more than 10 days between rounds is INFO when it overlaps a listed international break "
         "({breaks}).",
    "11": "event_id reuse is INFO: the source gives some OffsideGiven events the event_id of another event. "
          "Both events are kept; event_uid (match_team_teamEventId) is the unique key.",
    "13": "Shots from the own half are INFO: long-range shots are rare but real, so they are listed, not errors.",
    "17": "A player with more than one team is INFO when each spell (a run of consecutive matches for one team) "
          "ends before the next begins: a transfer, or a loan and a return. Two teams on the same date would be a FAIL.",
    "18": "More than 100 minutes is INFO: full-match players in matches whose second half ran past 100' "
          "(long added time).",
    "19": "Shirt number changes are INFO: they happen with transfers and squad changes. A player listed as both "
          "goalkeeper and outfield would be a FAIL.",
    "21": "Information flags, not problems: goal_mouth_y_clamped = the goal-line crossing is within 1 m of a "
          "touchline, where the source pins the value to the edge of its scale; shot_from_own_half = a long-range "
          "shot; player_id_recovered = the fouled player was recovered from the partner foul.",
    "23": "A team that appears in one season only is INFO: promotion and relegation change the league each season.",
    "22": "Rounds of fewer than 10 and a round count other than 38 are INFO when the season is otherwise complete "
          "(380 matches, every pairing once each way, 19 home and 19 away per team, nothing quarantined): the missing "
          "matches of a short round were played as rearranged fixtures, which are listed by date.",
    "30": "{lim_plus}-{lim_max} substitutions in a match are INFO here: the league allows {lim} plus up to {extra} "
          "concussion substitutes, and the source does not mark concussion substitutes (check 6 lists them for review).",
    "30b": "A card after the half's End event is INFO: referees show cards after the whistle (for example for "
           "dissent at full time); the card is kept in the half it belongs to. Any other event after the whistle is WARN.",
    "31": "A rule component that is more or less common in one season is INFO while every verified stat still agrees "
          "with the page in every match of that season: the rule gives the page's own numbers, so the difference is "
          "in play or in tagging, not in parsing.",
    "32": "(match_id, event_id) is not unique: the source gives some OffsideGiven events the event_id of another event "
          "in the same match. INFO while every shared pair involves an OffsideGiven event; the unique key is "
          "event_uid (match_team_teamEventId), which has no duplicates.",
}
# Substitutions allowed per season (Premier League: 5 since 2022/23), plus permanent concussion substitutes.
SEASON_SUB_LIMIT = {"2024-25": 5, "2025-26": 5, "2026-27": 5}
CONCUSSION_EXTRA = 2
NO_PLAYER_OK = {"Start", "End", "FormationSet", "FormationChange"}
SUB_LIMIT = 5
# International breaks (inclusive). A gap between rounds that overlaps one is expected.
# FIFA international windows (2024/25 and 2025/26 from the FIFA match calendar).
INTERNATIONAL_BREAKS = [
    ("2024-09-02", "2024-09-10"), ("2024-10-07", "2024-10-15"), ("2024-11-11", "2024-11-19"), ("2025-03-17", "2025-03-25"),
    ("2025-09-01", "2025-09-09"), ("2025-10-06", "2025-10-14"), ("2025-11-10", "2025-11-18"), ("2026-03-23", "2026-03-31"),
    ("2026-09-21", "2026-10-06"), ("2026-11-09", "2026-11-17"), ("2027-03-22", "2027-03-30"),
]
# dq flags that are information, not data problems.
INFO_FLAGS = {"goal_mouth_y_clamped", "shot_from_own_half", "player_id_recovered"}
MAX_ROWS = 200


@dataclass
class Check:
    id: str
    section: str
    name: str
    status: str = "PASS"
    count: int = 0
    note: str = ""
    tables: list = field(default_factory=list)  # (caption, DataFrame)
    accepted: int = 0                            # items matched in accepted_issues.csv
    stale: list = field(default_factory=list)    # accepted keys no longer in the data
    rules: list = field(default_factory=list)    # plain-language rules behind INFO / accepted items

    def add(self, caption, df):
        self.tables.append((caption, df))


def qset(s):
    return {q["type"] for q in json.loads(s)}


def qval(s, name):
    for q in json.loads(s):
        if q["type"] == name:
            return q.get("value")
    return None


# INFO = worth knowing, not a data problem (expected behaviour or a deliberate choice).
STATUSES = ("PASS", "INFO", "WARN", "FAIL")


def worst(*statuses):
    return max(statuses, key=STATUSES.index)


def _key_match(key: str) -> int | None:
    """match_id at the start of an accepted-issue key (event_uid, match|team, match|team|metric)."""
    m = re.match(r"^(\d+)", str(key))
    return int(m.group(1)) if m else None


def triage(c, items: pd.DataFrame, D) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split a check's items (with a 'key' column) into open and accepted ones.

    Accepted = listed for this check in accepted_issues.csv. Accepted keys that no longer
    appear among the items are stale: listed on the check and in the report's stale table.
    """
    # Only accepted keys that belong to this run's matches (keys start with the match_id).
    acc = {k: v for k, v in D.accepted.get(c.id, {}).items() if _key_match(k) in D.match_ids}
    keys = items["key"] if len(items) else pd.Series(dtype=str)
    is_acc = keys.isin(list(acc))
    accepted = items[is_acc].assign(reason=keys[is_acc].map(acc)) if len(items) else items
    open_ = items[~is_acc] if len(items) else items
    stale = sorted(set(acc) - set(keys))
    c.accepted, c.stale = len(accepted), stale
    if len(accepted):
        for reason, n in accepted.reason.value_counts().items():
            c.rules.append(f"Accepted after review ({n} item{'s' if n > 1 else ''}, listed in "
                           f"accepted_issues.csv): {reason}.")
        c.add("Accepted (reviewed) items, counted as INFO", accepted)
    if stale:
        c.add("Stale accepted items: in accepted_issues.csv but no longer in the data",
              pd.DataFrame({"key": stale, "reason": [acc[k] for k in stale]}))
        D.stale.extend({"check": c.id, "key": k, "reason": acc[k]} for k in stale)
    return open_, accepted


def soft_status(open_, accepted, c) -> str:
    """WARN for open items or stale accepted keys; INFO if everything is accepted."""
    if len(open_) or c.stale:
        return "WARN"
    return "INFO" if len(accepted) else "PASS"


def infer_rounds(dates: pd.Series, gap_days: int = 4) -> pd.Series:
    """Round number per date: a new round starts after a gap of >= gap_days.

    4 days keeps a Friday-to-Monday round together (3 days) and splits Monday
    from the next Friday (4 days)."""
    uniq = sorted(pd.to_datetime(dates).dt.normalize().unique())
    rnd, out, prev = 0, {}, None
    for d in uniq:
        if prev is None or (d - prev).days >= gap_days:
            rnd += 1
        out[d] = rnd
        prev = d
    return pd.to_datetime(dates).dt.normalize().map(out)


def overlapping_break(last_date: str, next_date: str) -> str | None:
    """The international break that falls inside the gap (exclusive of match days), if any."""
    lo, hi = pd.Timestamp(last_date), pd.Timestamp(next_date)
    for a, b in INTERNATIONAL_BREAKS:
        if pd.Timestamp(a) < hi and pd.Timestamp(b) > lo:
            return f"{a} to {b}"
    return None


PERIOD_ORDER = {"PreMatch": 0, "FirstHalf": 1, "SecondHalf": 2, "FirstPeriodOfExtraTime": 3,
                "SecondPeriodOfExtraTime": 4, "PenaltyShootout": 5, "PostGame": 6}


def clock(period, minute, second):
    """Sortable match time: period first, then minute and second (a first-half 48:57 is before a second-half 48:12)."""
    per = (period.map(PERIOD_ORDER) if isinstance(period, pd.Series) else PERIOD_ORDER.get(period, 9))
    sec = second.fillna(0) if isinstance(second, pd.Series) else (0 if pd.isna(second) else second)
    return per * 100000 + minute * 60 + sec


def goals_from_events(ev: pd.DataFrame, home_id: int, away_id: int) -> tuple[int, int]:
    """Goal events credited to the scorer's team; own goals credited to the opponent."""
    g = ev[ev.type == "Goal"]
    own = g.qualifiers.map(lambda s: "OwnGoal" in qset(s))
    def for_team(tid, opp):
        return int(((g.team_id == tid) & ~own).sum() + ((g.team_id == opp) & own).sum())
    return for_team(home_id, away_id), for_team(away_id, home_id)


# --------------------------------------------------------------------------- data
class Data:
    """One season's data (season = folder name such as '2025-26'), or all seasons (season=None)."""

    def __init__(self, season: str | None = None, load_raw: bool = True):
        self.season = season
        self.current = season == CURRENT_SEASON
        man = pd.read_csv(CLEAN / "manifest.csv")
        self.manifest_all = man
        if season:
            src = CLEAN / f"season={season}"
            self.manifest = man[man.season_folder == season]
            names = ("events", "lineups", "formations", "matches")
        else:
            src = CLEAN
            self.manifest = man[man.status.isin(["pass", "quarantine", "error", "duplicate"])]
            names = ("events_all", "lineups_all", "formations_all", "matches_all")
        self.ev, self.lu, self.fm, self.mt = (pd.read_parquet(src / f"{n}.parquet") for n in names)
        self.season_label = (f"{season[:4]}/{int(season[:4]) + 1}" if season else "all seasons")
        self.match_ids = set(self.mt.match_id.astype(int))
        self.mt["date"] = pd.to_datetime(self.mt.start_date).dt.date
        self.mt["end_minute"] = self.mt.period_end_minutes.map(lambda s: json.loads(s).get("2"))
        self.mt["h1_end"] = self.mt.period_end_minutes.map(lambda s: json.loads(s).get("1"))
        self.label = {r.match_id: f"{r.home_team} {r.home_score}-{r.away_score} {r.away_team} ({r.date})"
                      for r in self.mt.itertuples()}
        self.passing = self.manifest[self.manifest.status == "pass"]
        self.raw = {}
        for r in (self.passing.itertuples() if load_raw else []):
            d, _ = load(ROOT / r.source_file)
            self.raw[int(r.match_id)] = {
                "home": d["home"], "away": d["away"],
                "incidents": d["home"].get("incidentEvents", []) + d["away"].get("incidentEvents", []),
            }
        self.ev["match"] = self.ev.match_id.map(self.label)
        self.q = self.ev.qualifiers.map(qset)
        self.accepted = accepted_issues.load()
        self.stale: list[dict] = []


def match_col(df, data, col="match_id"):
    return df.assign(match=df[col].map(data.label))


# --------------------------------------------------------------------------- checks
def c1(D):
    c = Check("1", "A. Completeness and duplicates", "Files vs manifest, errors, duplicates")
    folder = MANUAL / D.season if D.season else MANUAL
    files = sorted(p.relative_to(ROOT).as_posix() for p in folder.rglob("*") if p.is_file())
    m = D.manifest
    in_manifest = set(m.source_file)
    missing = [f for f in files if f not in in_manifest]
    errors = m[m.status == "error"]
    dup_id = m[m.duplicated("match_id", keep=False) & m.match_id.notna()]
    dup_hash = m[m.duplicated("content_hash", keep=False)]
    c.count = len(missing) + len(errors) + len(dup_id) + len(dup_hash)
    c.status = "FAIL" if c.count else "PASS"
    q = (m.status == "quarantine").sum()
    c.note = (f"{len(files)} files, {len(m)} manifest rows; {len(missing)} unprocessed, {len(errors)} errors, "
              f"{len(dup_id)} duplicate match_id rows, {len(dup_hash)} duplicate hashes. "
              f"{(m.status == 'pass').sum()} pass, {q} quarantined (listed separately).")
    c.add("Status counts", m.status.value_counts().rename_axis("status").reset_index(name="matches"))
    if missing:
        c.add("Files not in the manifest", pd.DataFrame({"file": missing}))
    if len(errors):
        c.add("Errors", errors[["source_file", "error"]])
    if len(dup_id):
        c.add("Duplicate match_id", dup_id[["match_id", "source_file", "status"]])
    if len(dup_hash):
        c.add("Duplicate content hash", dup_hash[["match_id", "source_file", "content_hash"]])
    return c


def c2(D):
    c = Check("2", "A. Completeness and duplicates", "Competition and season")
    m = D.manifest[D.manifest.status.isin(["pass", "quarantine", "error"])]
    bad = m[(m.competition != EXPECTED_COMP) | (m.season != D.season_label)]
    missing = m[m.season.isna() | m.competition.isna()]
    no_season_rows = int(D.ev.season.isna().sum()) if "season" in D.ev else len(D.ev)
    wrong_rows = int((D.ev.season != D.season_label).sum()) if "season" in D.ev else 0
    c.count = len(bad) + len(missing) + no_season_rows + wrong_rows
    c.status = "FAIL" if c.count else "PASS"
    c.note = (f"Every page in the {D.season} folder should be {EXPECTED_COMP} {D.season_label}: {len(bad)} are not. "
              f"Season missing in the manifest: {len(missing)}; event rows without a season: {no_season_rows}; "
              f"event rows labelled with another season: {wrong_rows}. Source: page <title>, confirmed by the season "
              "link and canonical URL.")
    c.add(f"Pages in this folder that are not {EXPECTED_COMP} {D.season_label}",
          bad[["match_id", "date", "home", "away", "score", "competition", "season", "status"]])
    c.add("All matches by competition and season",
          m.groupby(["competition", "season", "status"]).size().reset_index(name="matches"))
    return c


def c3(D):
    c = Check("3", "A. Completeness and duplicates", "Matches per team and per round")
    m = D.manifest[D.manifest.status.isin(["pass", "quarantine"])].copy()
    m["date"] = pd.to_datetime(m.date)
    m = rounds_with_rearranged(m)   # same round inference as check 22
    rows = []
    teams = sorted(set(m.home) | set(m.away))
    for t in teams:
        p, qq = m[m.status == "pass"], m[m.status == "quarantine"]
        rows.append({"team": t,
                     "home (pass)": int((p.home == t).sum()), "away (pass)": int((p.away == t).sum()),
                     "total (pass)": int(((p.home == t) | (p.away == t)).sum()),
                     "quarantined": int(((qq.home == t) | (qq.away == t)).sum()),
                     "total (saved)": int(((m.home == t) | (m.away == t)).sum())})
    per_team = pd.DataFrame(rows).sort_values(["total (pass)", "team"])
    mx_pass, mx_saved = per_team["total (pass)"].max(), per_team["total (saved)"].max()
    short_pass = per_team[per_team["total (pass)"] < mx_pass]
    short_saved = per_team[per_team["total (saved)"] < mx_saved]

    rounds = (m.dropna(subset=["round"]).astype({"round": int}).groupby("round")
                .agg(first_date=("date", lambda s: str(s.min().date())), last_date=("date", lambda s: str(s.max().date())),
                     saved=("match_id", "size"), passing=("status", lambda s: int((s == "pass").sum())))
                .reset_index())
    rearranged = m[m["round"].isna()].assign(date=lambda d: d.date.dt.date)[["date", "match_id", "home", "away", "score", "status"]]
    short_rounds = rounds[(rounds.saved < 10) | (rounds.passing < 10)]
    # Same rule as check 22: in a completed season that is otherwise complete, short rounds are explained by
    # rearranged fixtures (INFO); otherwise they are a WARN.
    F = FULL_SEASON
    complete = (not D.current and len(m) == F["matches"] and (m.status == "pass").all() and len(teams) == F["teams"]
                and not m.duplicated(["home", "away"]).any()
                and all(per_team["home (pass)"] == F["home"]) and all(per_team["away (pass)"] == F["away"]))
    short_warn = short_rounds if not complete else short_rounds.iloc[0:0]
    gaps = []
    for a, b in zip(rounds.itertuples(), rounds.iloc[1:].itertuples()):
        days = (pd.Timestamp(b.first_date) - pd.Timestamp(a.last_date)).days
        if days > 10:
            brk = overlapping_break(a.last_date, b.first_date)
            gaps.append({"after round": a.round, "last date": a.last_date, "next date": b.first_date, "days": days,
                         "international break": brk or "-"})
    unexplained = [g for g in gaps if g["international break"] == "-"]
    c.count = len(short_pass) + len(short_warn) + len(unexplained)
    c.status = ("WARN" if len(short_pass) or len(short_warn) or unexplained
                else "INFO" if gaps or len(short_rounds) or len(rearranged) else "PASS")
    if gaps and not unexplained:
        c.rules.append(RULES["3"].format(breaks=", ".join(f"{a} to {b}" for a, b in INTERNATIONAL_BREAKS)))
    if complete and (len(short_rounds) or len(rearranged)):
        c.rules.append(RULES["22"])
    c.note = (f"{D.season_label} (pass + quarantine). Max per team: {mx_pass} passing, {mx_saved} saved. "
              f"{len(short_pass)} teams below the max in the passing set, {len(short_saved)} below the max of saved "
              f"pages. Rounds inferred from dates as in check 22 (a block of match days with no free day and no team "
              f"playing twice; 6+ matches = a round): {len(rounds)} rounds, {len(short_rounds)} with fewer than 10 "
              f"matches{' (INFO: the season is complete)' if complete and len(short_rounds) else ''}; "
              f"{len(rearranged)} rearranged fixtures; {len(gaps)} gaps longer than 10 days, "
              f"{len(gaps) - len(unexplained)} of them over an international break (INFO).")
    c.add("Teams with fewer matches than the maximum (passing set)", short_pass)
    if len(short_saved):
        c.add("Teams with fewer saved pages than the maximum (pass + quarantine)", short_saved)
    c.add("Inferred rounds with fewer than 10 matches", short_rounds)
    if len(rearranged):
        c.add("Rearranged fixtures (played outside a round)", rearranged)
    if gaps:
        c.add("Gaps between rounds longer than 10 days", pd.DataFrame(gaps))
    c.add("All teams", per_team)
    c.add("All inferred rounds", rounds)
    return c


def c4(D):
    c = Check("4", "A. Completeness and duplicates", "Each home-away pairing at most once")
    m = D.manifest[D.manifest.status.isin(["pass", "quarantine"])]
    for season, g in m.groupby("season"):
        dup = g[g.duplicated(["home", "away"], keep=False)]
        if len(dup):
            c.add(f"Repeated pairings in {season}", dup[["match_id", "date", "home", "away", "score", "status"]])
            c.count += len(dup)
    c.status = "FAIL" if c.count else "PASS"
    c.note = f"{c.count} rows in repeated home-away pairings within a season."
    return c


def c5(D):
    c = Check("5", "B. Match-level consistency", "Header score vs goals in events")
    og_all = D.ev[(D.ev.type == "Goal") & D.q.map(lambda s: "OwnGoal" in s)]
    rows, og_rows = [], []
    for r in D.mt.itertuples():
        ev = D.ev[D.ev.match_id == r.match_id]
        h, a = goals_from_events(ev, r.home_team_id, r.away_team_id)
        ok = (h, a) == (r.home_score, r.away_score)
        rows.append({"match_id": r.match_id, "match": D.label[r.match_id], "header": f"{r.home_score}-{r.away_score}",
                     "events": f"{h}-{a}", "ok": ok})
        for o in og_all[og_all.match_id == r.match_id].itertuples():
            g = ev[ev.type == "Goal"]
            naive = (int((g.team_id == r.home_team_id).sum()), int((g.team_id == r.away_team_id).sum()))
            og_rows.append({"match": D.label[r.match_id], "own goal by": f"{o.player_name} ({o.team})",
                            "minute": o.minute, "header": f"{r.home_score}-{r.away_score}",
                            "events, own goal to opponent": f"{h}-{a}",
                            "events, own goal to own team (wrong)": f"{naive[0]}-{naive[1]}", "agrees": ok})
    df, ogdf = pd.DataFrame(rows), pd.DataFrame(og_rows)
    bad = df[~df.ok]
    c.count = len(bad)
    c.status = "FAIL" if len(bad) else "PASS"
    c.note = (f"{len(df) - len(bad)} of {len(df)} passing matches agree. Own goals in the passing set: {len(og_all)} "
              f"in {og_all.match_id.nunique()} matches; with each credited to the opponent, "
              f"{int(ogdf.agrees.sum()) if len(ogdf) else 0} of {len(ogdf)} of those matches agree with the header.")
    c.add("Mismatches", bad)
    if len(ogdf):
        c.add("Own goals (credited to the opponent)", ogdf)
    return c


def c6(D):
    c = Check("6", "B. Match-level consistency", "Starters, formations, substitutions")
    lu, fm, mt = D.lu, D.fm, D.mt.set_index("match_id")
    st = lu.groupby(["match_id", "team"]).is_starter.sum().reset_index(name="starters")
    bad_st = match_col(st[st.starters != 11], D)
    nf = fm.groupby(["match_id", "team"]).size().reindex(st.set_index(["match_id", "team"]).index, fill_value=0)
    no_form = match_col(nf[nf == 0].reset_index(name="formations"), D)
    subs = lu[lu.sub_on_minute.notna()].groupby(["match_id", "team"]).size()
    subs = subs.reindex(st.set_index(["match_id", "team"]).index, fill_value=0).reset_index(name="subs")
    too_many = match_col(subs[subs.subs > SUB_LIMIT], D)
    end = lu.match_id.map(mt.end_minute)
    bad_min = lu[(lu.sub_on_minute < 0) | (lu.sub_on_minute > end) | (lu.sub_off_minute < 0) | (lu.sub_off_minute > end)]
    orphan_off = lu[lu.sub_off_minute.notna() & ~lu.is_starter & lu.sub_on_minute.isna()]
    on_without_off = []
    for (mid, team), g in lu.groupby(["match_id", "team"]):
        n_on, n_off = g.sub_on_minute.notna().sum(), g.sub_off_minute.notna().sum()
        if n_on != n_off:
            on_without_off.append({"match_id": mid, "match": D.label[mid], "team": team, "subs on": n_on, "subs off": n_off})
    # Concussion substitutes do not count against the limit, but only if the page marks them.
    sub_q = D.ev[D.ev.type == "SubstitutionOn"].qualifiers.map(qset)
    sub_qual_names = sorted(set().union(*sub_q)) if len(sub_q) else []
    concussion = [n for n in sub_qual_names if "concuss" in n.lower()]
    too_many = too_many.assign(key=too_many.match_id.astype(str) + "|" + too_many.team)
    open_many, acc_many = triage(c, too_many, D)
    hard = len(bad_st) + len(no_form) + len(bad_min) + len(orphan_off)
    c.count = hard + len(open_many) + len(on_without_off)
    c.status = "FAIL" if hard else ("WARN" if on_without_off else soft_status(open_many, acc_many, c))
    c.note = (f"{len(st)} team-matches. Not 11 starters: {len(bad_st)}; no formation: {len(no_form)}; "
              f"more than {SUB_LIMIT} subs: {len(too_many)}, {len(acc_many)} accepted (max seen {subs.subs.max()}; "
              + (f"concussion marker found: {concussion}" if concussion else
                 f"the page has no concussion-substitute marker, substitution qualifiers are only {', '.join(sub_qual_names)}")
              + f"); sub minute outside the match: "
              f"{len(bad_min)}; subbed off without being on the pitch: {len(orphan_off)}; on/off counts differ: "
              f"{len(on_without_off)}.")
    c.add("Substitutions per team-match (distribution)", subs.subs.value_counts().sort_index().rename_axis("subs").reset_index(name="team-matches"))
    for cap, df in (("Not exactly 11 starters", bad_st), ("No formation", no_form),
                    (f"More than {SUB_LIMIT} substitutions (open)", open_many),
                    ("Substitution minute outside the match", match_col(bad_min, D)[["match", "team", "player_name", "sub_on_minute", "sub_off_minute"]] if len(bad_min) else bad_min),
                    ("Subbed off without starting or coming on", match_col(orphan_off, D)[["match", "team", "player_name", "sub_off_minute"]] if len(orphan_off) else orphan_off),
                    ("Subs on and off counts differ", pd.DataFrame(on_without_off))):
        if len(df):
            c.add(cap, df)
    return c


def card_events(D):
    cards = D.ev[D.ev.type == "Card"].copy()
    q = cards.qualifiers.map(qset)
    cards["kind"] = np.where(q.map(lambda s: "SecondYellow" in s), "SecondYellow",
                             np.where(q.map(lambda s: "Red" in s), "Red",
                                      np.where(q.map(lambda s: "Yellow" in s), "Yellow", "Other")))
    return cards


def c7(D):
    c = Check("7", "B. Match-level consistency", "Red and yellow cards")
    cards = card_events(D)
    unknown = cards[cards.card_player_source == "unknown"]
    src = cards.card_player_source.value_counts().rename_axis("card_player_source").reset_index(name="cards")
    # An unknown recipient could hide a second yellow: list unknown cards next to the same
    # team's already-booked players so the gap is visible.
    hidden = []
    for r in unknown.itertuples():
        booked = cards[(cards.match_id == r.match_id) & (cards.team_id == r.team_id) & cards.player_id.notna()
                       & (cards.kind == "Yellow") & ((cards.minute * 60 + cards.second.fillna(0)) < r.minute * 60 + (r.second or 0))]
        hidden.append({"key": r.event_uid, "match": D.label[r.match_id], "team": r.team, "period": r.period,
                       "time": f"{r.minute}:{int(r.second):02d}" if pd.notna(r.second) else f"{r.minute}:",
                       "card": r.kind, "already booked on this team": ", ".join(booked.player_name) or "-"})
    reds = cards[cards.kind.isin(["Red", "SecondYellow"])]
    rows = []
    for r in D.mt.itertuples():
        inc = D.raw[r.match_id]["incidents"]
        inc_red = sum(1 for e in inc if e.get("cardType", {}).get("displayName") in ("Red", "SecondYellow"))
        ev_red = int((reds.match_id == r.match_id).sum())
        rows.append({"match_id": r.match_id, "match": D.label[r.match_id], "events": ev_red,
                     "match table": int(r.n_red_cards), "page incidents": inc_red})
    rc = pd.DataFrame(rows)
    bad_rc = rc[(rc.events != rc["match table"]) | (rc.events != rc["page incidents"])]

    after = []
    for r in reds.itertuples():
        t_card = clock(r.period, r.minute, r.second)
        pe = D.ev[(D.ev.match_id == r.match_id) & (D.ev.player_id == r.player_id) & (D.ev.type != "Card")]
        later = pe[clock(pe.period, pe.minute, pe.second) > t_card + 5]
        lu = D.lu[(D.lu.match_id == r.match_id) & (D.lu.player_id == r.player_id)]
        sub_off_after = bool(len(lu)) and pd.notna(lu.sub_off_minute.iloc[0]) and lu.sub_off_minute.iloc[0] >= r.minute
        if len(later) or sub_off_after:
            after.append({"match": D.label[r.match_id], "player": r.player_name, "card": r.kind,
                          "card minute": f"{r.minute}:{r.second:02d}", "events after card": len(later),
                          "subbed off after card": sub_off_after})
    red_list = reds.assign(match=reds.match_id.map(D.label))[["match", "team", "player_name", "minute", "second", "kind"]]

    y = cards[cards.kind == "Yellow"].groupby(["match_id", "player_id", "player_name"]).size().reset_index(name="yellows")
    double_y = y[y.yellows >= 2]
    sy = cards[cards.kind == "SecondYellow"]
    sy_no_first = [r for r in sy.itertuples()
                   if not ((cards.kind == "Yellow") & (cards.match_id == r.match_id) & (cards.player_id == r.player_id)).any()]
    unknown_items = pd.DataFrame(hidden, columns=["key", "match", "team", "period", "time", "card", "already booked on this team"])
    open_unknown, acc_unknown = triage(c, unknown_items, D)
    c.count = len(bad_rc) + len(after) + len(double_y) + len(sy_no_first) + len(open_unknown)
    c.status = ("FAIL" if (len(bad_rc) + len(after) + len(double_y))
                else "WARN" if sy_no_first else soft_status(open_unknown, acc_unknown, c))
    yc = cards[cards.kind == "Yellow"].groupby("match_id").size()
    c.note = (f"{len(cards)} cards; recipient found by: "
              + ", ".join(f"{r.card_player_source} {r.cards}" for r in src.itertuples())
              + f". {len(reds)} red cards ({(reds.kind == 'SecondYellow').sum()} second yellows) in {reds.match_id.nunique()} "
              f"matches. Events vs match table vs page incidents disagree in {len(bad_rc)} matches; sent-off players "
              f"with events or a substitution after the card: {len(after)}; two Yellow cards without a SecondYellow: "
              f"{len(double_y)}; SecondYellow without an earlier Yellow: {len(sy_no_first)}. Cards with unknown "
              f"recipient: {len(unknown)}, {len(acc_unknown)} accepted (counted for the team, not for any player; the "
              f"source has no player for them in the event or the incident list). Yellow cards per match: "
              f"mean {yc.mean():.1f}, max {yc.max()}.")
    c.add("How each card's recipient was found", src)
    if len(open_unknown):
        c.add("Cards with unknown recipient, open (could hide a second yellow)", open_unknown)
    c.add("Red cards (events)", red_list)
    for cap, df in (("Red-card counts disagree", bad_rc), ("Sent-off players active after the card", pd.DataFrame(after)),
                    ("Two Yellows without SecondYellow", match_col(double_y, D)),
                    ("SecondYellow without earlier Yellow", pd.DataFrame([{"match": D.label[r.match_id], "player": r.player_name, "minute": r.minute} for r in sy_no_first]))):
        if len(df):
            c.add(cap, df)
    return c


def c8(D):
    c = Check("8", "B. Match-level consistency", "Periods, minute ranges, order")
    ev = D.ev
    periods = ev.period.value_counts().rename_axis("period").reset_index(name="events")
    unexpected = ev[~ev.period.isin(["FirstHalf", "SecondHalf", "PreMatch", "PostGame"])]
    rng = ev[ev.period.isin(["FirstHalf", "SecondHalf"])].groupby("period").minute.agg(["min", "max"]).reset_index()
    mt = D.mt.assign(added_1=D.mt.h1_end - 45, added_2=D.mt.end_minute - 90)
    added = mt[["match_id", "added_1", "added_2", "max_period"]].assign(match=lambda d: d.match_id.map(D.label))
    odd_added = added[(added.added_1 < 0) | (added.added_1 > 15) | (added.added_2 < 0) | (added.added_2 > 20) | (added.max_period != 2)]
    end1 = ev.match_id.map(mt.set_index("match_id").h1_end)
    end2 = ev.match_id.map(mt.set_index("match_id").end_minute)
    out_rng = ev[((ev.period == "FirstHalf") & ((ev.minute < 0) | (ev.minute > end1))) |
                 ((ev.period == "SecondHalf") & ((ev.minute < 45) | (ev.minute > end2)))]
    inv = []
    for (mid, per), g in ev[ev.period.isin(["FirstHalf", "SecondHalf"])].groupby(["match_id", "period"], sort=False):
        t = (g.minute * 60 + g.second).to_numpy()
        for i in np.where(np.diff(t) < 0)[0]:
            inv.append({"match": D.label[mid], "period": per, "previous": f"{g.minute.iloc[i]}:{g.second.iloc[i]:02d}",
                        "this": f"{g.minute.iloc[i + 1]}:{g.second.iloc[i + 1]:02d}", "type": g.type.iloc[i + 1]})
    c.count = len(unexpected) + len(out_rng) + len(inv) + len(odd_added)
    c.status = "FAIL" if len(unexpected) + len(out_rng) else ("WARN" if inv or len(odd_added) else "PASS")
    c.note = (f"Periods seen: {', '.join(periods.period)}. Unexpected periods: {len(unexpected)} events. "
              f"Events outside their period's minute range: {len(out_rng)}. Out-of-order events: {len(inv)}. "
              f"Added time: first half {mt.added_1.min()}-{mt.added_1.max()} min, second half "
              f"{mt.added_2.min()}-{mt.added_2.max()} min; unusual: {len(odd_added)}.")
    c.add("Events per period", periods)
    c.add("Minute range per period", rng)
    c.add("Added time distribution (minutes)", pd.DataFrame({
        "half": ["first", "second"], "min": [mt.added_1.min(), mt.added_2.min()],
        "median": [mt.added_1.median(), mt.added_2.median()], "max": [mt.added_1.max(), mt.added_2.max()]}))
    for cap, df in (("Unexpected periods", unexpected[["match", "period", "minute", "type"]] if len(unexpected) else unexpected),
                    ("Unusual added time / extra periods", odd_added),
                    ("Events outside the period's minute range", out_rng[["match", "period", "minute", "second", "type"]] if len(out_rng) else out_rng),
                    ("Out-of-order events", pd.DataFrame(inv))):
        if len(df):
            c.add(cap, df)
    return c


def c9(D):
    c = Check("9", "B. Match-level consistency", "Events per match")
    n = D.ev.groupby("match_id").size()
    mu, sd = n.mean(), n.std()
    z = (n - mu) / sd
    out = pd.DataFrame({"match_id": n.index, "match": n.index.map(D.label), "events": n.values, "z": z.round(2).values})
    flag = out[out.z.abs() > 3].assign(key=lambda d: d.match_id.astype(str))
    open_, accepted = triage(c, flag, D)
    c.count = len(open_)
    c.status = soft_status(open_, accepted, c)
    c.note = (f"Mean {mu:.0f}, SD {sd:.0f}, min {n.min()}, max {n.max()} over {len(n)} matches; {len(flag)} beyond 3 SD, "
              f"{len(accepted)} accepted.")
    if len(open_):
        c.add("Matches beyond 3 SD (open)", open_)
    c.add("Lowest and highest five", pd.concat([out.nsmallest(5, "events"), out.nlargest(5, "events")]))
    return c


def team_metric_outliers(ev: pd.DataFrame, label: dict) -> pd.DataFrame:
    """Team-match values more than 3 SD from the mean, with a stable key per item."""
    masks = metric_masks(ev)
    allidx = ev.groupby(["match_id", "team"]).size().index
    rows = []
    for metric in ["passes", "shots", "touches", "tackles attempted", "clearances"]:
        s = ev[masks[metric]].groupby(["match_id", "team"]).size().reindex(allidx, fill_value=0)
        z = (s - s.mean()) / s.std()
        for (mid, team), v in s[z.abs() > 3].items():
            rows.append({"key": f"{mid}|{team}|{metric}", "match_id": mid, "metric": metric, "match": label[mid],
                         "team": team, "value": int(v), "mean": round(s.mean(), 1), "sd": round(s.std(), 1),
                         "z": round(z[(mid, team)], 2)})
    return pd.DataFrame(rows, columns=["key", "match_id", "metric", "match", "team", "value", "mean", "sd", "z"])


def c10(D):
    c = Check("10", "B. Match-level consistency", "Team metrics vs the distribution")
    df = team_metric_outliers(D.ev, D.label)
    open_, accepted = triage(c, df, D)
    c.count = len(open_)
    c.status = soft_status(open_, accepted, c)
    c.note = (f"{len(df)} team-match values beyond 3 SD (outliers are not necessarily errors): "
              f"{len(accepted)} accepted, {len(open_)} open.")
    if len(open_):
        c.add("Outliers", open_)
    return c


def c11(D):
    c = Check("11", "C. Event-level integrity", "Unique ids and required fields")
    ev = D.ev
    dup_uid = ev[ev.duplicated("event_uid", keep=False)]
    reuse = ev[ev.duplicated(["match_id", "event_id"], keep=False)]
    miss = ev[ev.minute.isna() | ev.period.isna() | ev.team_id.isna() | ev.team_event_id.isna()]
    no_sec = ev[ev.second.isna()]
    c.count = len(dup_uid) + len(miss)
    c.status = "FAIL" if c.count else ("INFO" if len(reuse) else "PASS")
    c.note = (f"{len(ev):,} events. Primary key event_uid = match_team_teamEventId: {len(dup_uid)} duplicates. "
              f"Missing minute/period/team_id/team_event_id: {len(miss)}. Information: event_id is reused by "
              f"{len(reuse)} events ({len(reuse) // 2} pairs, always an OffsideGiven event and another event); both "
              f"events are kept. Events without a second: {len(no_sec)} "
              f"({', '.join(f'{k} {v}' for k, v in no_sec.type.value_counts().items())}); left empty.")
    cols = ["match", "event_uid", "event_id", "team_event_id", "team", "period", "minute", "second", "type", "player_name"]
    for cap, df in (("Duplicate event_uid", dup_uid), ("Missing fields", miss),
                    ("event_id reuse (information)", reuse.sort_values(["match_id", "event_id"]))):
        if len(df):
            c.add(cap, df[cols])
    return c


def c12(D):
    c = Check("12", "C. Event-level integrity", "Coordinates in range")
    ev = D.ev
    off = ev[((ev.x_m < 0) | (ev.x_m > L) | (ev.y_m < 0) | (ev.y_m > W)) |
             ((ev.end_x_m < 0) | (ev.end_x_m > L) | (ev.end_y_m < 0) | (ev.end_y_m > W))]
    zero = ev[(ev.x_m == 0) & (ev.y_m == 0)]
    loc = ev[ev.x_m.notna()]
    rep = loc.groupby(["x_m", "y_m"]).agg(events=("type", "size"),
                                          types=("type", lambda s: ", ".join(f"{k} {v}" for k, v in s.value_counts().head(3).items())))
    rep = rep.sort_values("events", ascending=False).head(12).reset_index()
    c.count = len(off) + len(zero)
    c.status = "FAIL" if len(off) else ("WARN" if len(zero) else "PASS")
    c.note = (f"{len(loc):,} located events. Outside 105x68 (start or end): {len(off)}; exactly at (0, 0): {len(zero)}. "
              "Most repeated points are set-piece spots (corner flags, kick-off, penalty spot), listed for reference.")
    cols = ["match", "team", "minute", "second", "type", "player_name", "x_m", "y_m", "end_x_m", "end_y_m"]
    if len(off):
        c.add("Outside the pitch", off[cols])
    if len(zero):
        c.add("Events at exactly (0, 0)", zero[cols])
        c.add("(0, 0) events by type", zero.type.value_counts().rename_axis("type").reset_index(name="events"))
    c.add("Most repeated locations (metres)", rep)
    return c


def c13(D):
    c = Check("13", "C. Event-level integrity", "Shot locations and goal-mouth")
    own_goals = D.ev[D.ev.is_own_goal]
    sh = D.ev[D.ev.type.isin(SHOTS) & ~D.ev.is_own_goal].copy()
    q = D.q[sh.index]
    blocked = q.map(lambda s: "Blocked" in s)
    own_half = sh[sh.x_m < L / 2]
    _, acc_own = triage(c, own_half.assign(key=own_half.event_uid)[["key", "match", "team", "minute", "second", "player_name", "x_m", "y_m"]], D)
    near = (sh.x_m >= L - 35).mean()
    on_target = sh[(sh.type == "Goal") | ((sh.type == "SavedShot") & ~blocked)]
    frame_bad = on_target[(on_target.goal_mouth_y < POSTS[0]) | (on_target.goal_mouth_y > POSTS[1]) |
                          (on_target.goal_mouth_z > CROSSBAR_Z)]
    goals_no_gm = sh[(sh.type == "Goal") & sh.goal_mouth_y.isna()]
    c.count = len(frame_bad) + len(goals_no_gm)
    # Long-range shots from the own half are rare but real: information, not a data problem.
    c.status = ("FAIL" if len(goals_no_gm) else "WARN" if len(frame_bad) or c.stale else "INFO" if len(own_half) else "PASS")
    c.note = (f"{len(sh):,} shots (own goals excluded: {len(own_goals)}); {near:.1%} within 35 m of the attacked "
              f"goal line. From own half (information): {len(own_half)}, {len(acc_own)} in accepted_issues.csv; "
              f"on-target (goal or saved, not blocked) with goal-mouth outside the frame (posts {POSTS[0]:.2f}-{POSTS[1]:.2f} m, "
              f"z <= {CROSSBAR_Z:g} source units): {len(frame_bad)}; goals without a goal-mouth position: {len(goals_no_gm)}.")
    cols = ["match", "team", "minute", "second", "player_name", "type", "x_m", "y_m", "goal_mouth_y", "goal_mouth_z"]
    for cap, df in (("Shots from the own half", own_half), ("On-target shots outside the goal frame", frame_bad),
                    ("Goals without goal-mouth position", goals_no_gm)):
        if len(df):
            c.add(cap, df[cols])
    return c


def c14(D):
    c = Check("14", "C. Event-level integrity", "Pass length and end points")
    p = D.ev[D.ev.type == "Pass"].copy()
    p["length_q"] = p.qualifiers.map(lambda s: qval(s, "Length")).astype(float)
    p["length_xy"] = np.hypot(p.end_x_m - p.x_m, p.end_y_m - p.y_m).round(2)
    p["diff"] = (p.length_q - p.length_xy).round(2)
    big = p[p["diff"].abs() > 5]
    no_len = p[p.length_q.isna()]
    end_off = p[(p.end_x_m < 0) | (p.end_x_m > L) | (p.end_y_m < 0) | (p.end_y_m > W) | p.end_x_m.isna()]
    c.count = len(big) + len(end_off)
    c.status = "WARN" if c.count else "PASS"
    d = p["diff"].abs()
    c.note = (f"{len(p):,} passes. The Length qualifier is in metres on the same 105x68 scale (median |difference| "
              f"{d.median():.2f} m, 99th percentile {d.quantile(.99):.2f} m, max {d.max():.2f} m). Differences over 5 m: "
              f"{len(big)}; end point outside the pitch or missing: {len(end_off)}; no Length qualifier: {len(no_len)}.")
    cols = ["match", "team", "minute", "second", "player_name", "x_m", "y_m", "end_x_m", "end_y_m", "length_q", "length_xy", "diff"]
    for cap, df in (("Length disagreement > 5 m", big), ("End point outside the pitch or missing", end_off)):
        if len(df):
            c.add(cap, df[cols])
    c.add("Largest five disagreements", p.reindex(d.nlargest(5).index)[cols])
    return c


def c15(D):
    c = Check("15", "C. Event-level integrity", "Missing player_id")
    ev = D.ev
    miss = ev[ev.player_id.isna()]
    by = (ev.assign(missing=ev.player_id.isna()).groupby("type")
            .agg(events=("missing", "size"), missing=("missing", "sum")).reset_index())
    by = by[by.missing > 0].assign(share=lambda d: (d.missing / d.events).map("{:.1%}".format),
                                   expected=lambda d: d.type.isin(NO_PLAYER_OK))
    unexpected = miss[~miss.type.isin(NO_PLAYER_OK)]
    items = unexpected.assign(key=unexpected.event_uid)[
        ["key", "match", "team", "minute", "second", "type", "outcome", "x_m", "y_m", "dq_flags"]]
    open_, accepted = triage(c, items, D)
    c.count = len(open_)
    c.status = soft_status(open_, accepted, c)
    c.note = (f"{len(miss)} events without a player; {len(unexpected)} of them are of types that normally have one: "
              f"{len(accepted)} accepted, {len(open_)} open"
              + (f" ({', '.join(f'{k} {v}' for k, v in open_.type.value_counts().items())})" if len(open_) else "") + ".")
    c.add("Missing player_id by event type", by.sort_values("missing", ascending=False))
    if len(open_):
        c.add("Unexpected events without a player (open)", open_)
    return c


def c16(D):
    c = Check("16", "C. Event-level integrity", "Event players and teams belong to the match")
    ev = D.ev[D.ev.player_id.notna()]
    key = D.lu[["match_id", "player_id", "team_id"]].rename(columns={"team_id": "lineup_team_id"})
    j = ev.merge(key, on=["match_id", "player_id"], how="left")
    not_in = j[j.lineup_team_id.isna()]
    wrong_team = j[j.lineup_team_id.notna() & (j.lineup_team_id != j.team_id)]
    teams = D.mt.set_index("match_id")[["home_team_id", "away_team_id"]]
    t = D.ev.join(teams, on="match_id")
    bad_team = t[(t.team_id != t.home_team_id) & (t.team_id != t.away_team_id)]
    c.count = len(not_in) + len(wrong_team) + len(bad_team)
    c.status = "FAIL" if c.count else "PASS"
    c.note = (f"Event players not in that match's lineup: {len(not_in)}; player credited to the other team: "
              f"{len(wrong_team)}; team_id not in the match: {len(bad_team)}.")
    cols = ["match", "team", "minute", "second", "type", "player_name"]
    for cap, df in (("Player not in lineup", not_in), ("Player on the other team", wrong_team), ("Team not in match", bad_team)):
        if len(df):
            c.add(cap, df[cols])
    return c


def c17(D):
    c = Check("17", "D. Identity across matches", "Player names, ids and teams")
    lu = D.lu.merge(D.mt[["match_id", "date"]], on="match_id")
    names = lu.groupby("player_id").player_name.nunique()
    multi_name = lu[lu.player_id.isin(names[names > 1].index)].groupby(["player_id", "player_name"]).size().reset_index(name="matches")
    ids = lu.assign(n=lu.player_name.str.casefold()).groupby("n").player_id.nunique()
    multi_id = lu[lu.player_name.str.casefold().isin(ids[ids > 1].index)].groupby(["player_name", "player_id", "team"]).size().reset_index(name="matches")
    teams = lu.groupby("player_id").team.nunique()
    moves = []
    season_of = D.mt.set_index("match_id").season
    for pid in teams[teams > 1].index:
        # Spells = runs of consecutive matches for one team (a loan and a return are separate spells).
        g = lu[lu.player_id == pid].sort_values(["date", "match_id"])
        spell = (g.team != g.team.shift()).cumsum()
        spans = g.groupby(spell).agg(team=("team", "first"), first=("date", "min"), last=("date", "max"),
                                     matches=("match_id", "nunique"),
                                     seasons=("match_id", lambda s: ", ".join(sorted(season_of[s].unique()))))
        ok = not (g.groupby("date").team.nunique() > 1).any()   # never two teams on the same date
        for i, s in enumerate(spans.itertuples(), 1):
            moves.append({"player": g.player_name.iloc[0], "player_id": pid, "spell": i, "team": s.team,
                          "first": s.first, "last": s.last, "matches": s.matches, "seasons": s.seasons,
                          "dates consistent": ok})
    mv = pd.DataFrame(moves)
    bad_moves = mv[~mv["dates consistent"]] if len(mv) else mv
    in_season = lu[lu.match_id.isin(D.mt[D.mt.season == D.season_label].match_id)].groupby("player_id").team.nunique()
    in_season = in_season[in_season > 1]
    if len(mv):
        mv[f"moved within {D.season_label}"] = mv.player_id.isin(in_season.index)
        mv = mv.sort_values([f"moved within {D.season_label}", "player", "spell"], ascending=[False, True, True])
    c.count = len(multi_name) + len(multi_id) + (bad_moves.player_id.nunique() if len(mv) else 0)
    # Team changes with non-overlapping dates are transfers: information only.
    c.status = ("FAIL" if len(multi_name) or len(bad_moves) else "WARN" if len(multi_id)
                else "INFO" if len(mv) else "PASS")
    c.note = (f"{lu.player_id.nunique()} players. ids with more than one name: {names.gt(1).sum()}; names with more "
              f"than one id: {ids.gt(1).sum()}; players with more than one team: {teams.gt(1).sum()} "
              f"({len(in_season)} of them within {D.season_label}, the rest across seasons; "
              f"{bad_moves.player_id.nunique() if len(mv) else 0} with two teams on the same date).")
    for cap, df in (("Ids with several names", multi_name), ("Names with several ids", multi_id),
                    ("Players with more than one team", mv)):
        if len(df):
            c.add(cap, df)
    return c


def player_minutes(D):
    lu = D.lu.merge(D.mt[["match_id", "end_minute"]], on="match_id")
    reds = card_events(D)
    reds = reds[reds.kind.isin(["Red", "SecondYellow"])][["match_id", "player_id", "minute"]].rename(columns={"minute": "red_minute"})
    lu = lu.merge(reds, on=["match_id", "player_id"], how="left")
    played = lu[lu.is_starter | lu.sub_on_minute.notna()].copy()
    start = np.where(played.is_starter, 0, played.sub_on_minute)
    end = played.end_minute.astype(float)
    end = np.where(played.sub_off_minute.notna(), played.sub_off_minute, end)
    end = np.where(played.red_minute.notna(), np.minimum(end, played.red_minute), end)
    played["start"], played["end"] = start, end
    played["minutes"] = (played.end - played.start).astype(float)
    return played


def c18(D):
    c = Check("18", "D. Identity across matches", "Minutes per player per match")
    pm = player_minutes(D)
    over = pm[pm.minutes > 100]
    neg = pm[pm.minutes < 0]
    # Long added time is reviewed per match (key = match_id).
    long_matches = (over.groupby("match_id").agg(players=("player_id", "size"), max_minutes=("minutes", "max"))
                        .reset_index().assign(key=lambda d: d.match_id.astype(str), match=lambda d: d.match_id.map(D.label)))
    _, acc_long = triage(c, long_matches[["key", "match", "players", "max_minutes"]], D)
    c.count = len(neg)
    # Over 100 minutes is long added time, not an error: information only.
    c.status = "FAIL" if len(neg) else ("WARN" if c.stale else "INFO" if len(over) else "PASS")
    c.note = (f"{len(pm):,} player-matches. Minutes = clock minute on to off (or red card, or the final whistle incl. "
              f"added time). Over 100: {len(over)} (all full-match players in matches whose second half ran past 100'); "
              f"negative: {len(neg)}. Max {pm.minutes.max():.0f}. Matches with long added time: {len(long_matches)}, "
              f"{len(acc_long)} in accepted_issues.csv.")
    cols = ["match", "team", "player_name", "is_starter", "start", "end", "minutes"]
    if len(neg):
        c.add("Negative minutes", match_col(neg, D)[cols])
    if len(over):
        c.add("Over 100 minutes", match_col(over, D)[cols])
    return c


def c19(D):
    c = Check("19", "D. Identity across matches", "Shirt numbers and positions")
    lu = D.lu
    shirts = lu.groupby("player_id").agg(player=("player_name", "first"), team=("team", lambda s: ", ".join(sorted(set(s)))),
                                         shirts=("shirt_no", lambda s: ", ".join(str(int(x)) for x in sorted(set(s.dropna())))),
                                         n=("shirt_no", "nunique")).reset_index()
    sh = shirts[shirts.n > 1].drop(columns="n")
    pos = lu[lu.position != "Sub"].groupby("player_id").agg(
        player=("player_name", "first"), positions=("position", lambda s: ", ".join(f"{k} {v}" for k, v in s.value_counts().items())),
        gk=("position", lambda s: (s == "GK").any()), outfield=("position", lambda s: (s != "GK").any()),
        n=("position", "nunique")).reset_index()
    gk_switch = pos[pos.gk & pos.outfield]
    many = pos[pos.n >= 4]
    c.count = len(gk_switch)
    # Shirt number changes happen with transfers and squad changes: information only.
    c.status = "FAIL" if len(gk_switch) else ("INFO" if len(sh) else "PASS")
    c.note = (f"Players with more than one shirt number: {len(sh)}; listed as both GK and outfield: {len(gk_switch)}; "
              f"four or more starting positions: {len(many)} (information).")
    if len(sh):
        c.add("Shirt number changes", sh)
    if len(gk_switch):
        c.add("GK and outfield", gk_switch[["player", "positions"]])
    if len(many):
        c.add("Four or more starting positions (information)", many[["player", "positions"]])
    return c


EXTRA = [  # (label, page key, events rule); dribbles attempted and aerials are now verified (verify.py)
    ("dribbles won", "dribblesWon", lambda e, q: (e.type == "TakeOn") & (e.outcome == "Successful")),
    ("dribbled past", "dribbledPast", lambda e, q: e.type == "Challenge"),
    ("shots blocked (own shots blocked)", "shotsBlocked", lambda e, q: e.type.isin(SHOTS) & q.map(lambda s: "Blocked" in s)),
    ("loss of possession: dispossessed", "dispossessed", lambda e, q: e.type == "Dispossessed"),
    ("errors", "errors", lambda e, q: e.type == "Error"),
    ("saves (keeper Save events)", "totalSaves", lambda e, q: e.type == "Save"),
    ("high claims", "claimsHigh", lambda e, q: e.type == "Claim"),
    ("punches", "punches", lambda e, q: e.type == "Punch"),
    ("loss of possession (all)", "possessionLost", lambda e, q: e.type == "Dispossessed"),
    ("corners", "cornersTotal", lambda e, q: (e.type == "Pass") & q.map(lambda s: "CornerTaken" in s)),
    ("throw-ins", "throwInsTotal", lambda e, q: (e.type == "Pass") & q.map(lambda s: "ThrowIn" in s)),
]


def c20(D):
    c = Check("20", "E. Verification coverage", "Verification restated + extra metrics (information)")
    ver = pd.concat([pd.read_csv(ROOT / r.output_dir / "verification.csv").assign(match_id=r.match_id)
                     for r in D.passing.itertuples()])
    mism = ver[~ver.ok]
    c.count = len(mism)
    c.status = "FAIL" if len(mism) else "PASS"
    summary = ver.groupby(["metric", "level"]).agg(comparisons=("ok", "size"), mismatches=("ok", lambda s: int((~s).sum()))).reset_index()
    rows, presence = [], []
    for label, key, rule in EXTRA:
        team_keys = player_keys = 0
        agree = total = 0
        source = None
        for mid, raw in D.raw.items():
            evm = D.ev[D.ev.match_id == mid]
            qm = D.q[evm.index]
            mask = rule(evm, qm)
            for side in ("home", "away"):
                t = raw[side]
                if key in t["stats"]:
                    team_keys += 1
                    page = int(round(sum(t["stats"][key].values())))
                    source = "team stats"
                elif any(key in p.get("stats", {}) for p in t["players"]):
                    player_keys += 1
                    page = int(round(sum(sum(p["stats"].get(key, {}).values()) for p in t["players"])))
                    source = source or "sum of player stats"
                else:
                    continue
                total += 1
                if key == "totalSaves":  # count keeper saves only
                    gks = set(D.lu[(D.lu.match_id == mid) & (D.lu.position == "GK")].player_id)
                    parsed = int((mask & (evm.team_id == t["teamId"]) & evm.player_id.isin(gks)).sum())
                else:
                    parsed = int((mask & (evm.team_id == t["teamId"])).sum())
                agree += parsed == page
        presence.append({"metric": label, "page key": key,
                         "team-level key present (team-matches)": team_keys,
                         "player-level only (team-matches)": player_keys})
        if total:
            rows.append({"metric": label, "page key": key, "compared with": source, "team-matches": total,
                         "agree": agree, "agreement": f"{agree / total:.1%}"})
    c.note = (f"{len(ver):,} comparisons ({(ver.level == 'team').sum()} team, {(ver.level == 'player').sum()} player) "
              f"over {len(D.passing)} passing matches; mismatches: {len(mism)}. Verified metrics: "
              f"{', '.join(STAT_KEY)}. Extra metrics below are information only and never quarantine a match.")
    c.add("Verified metrics", summary)
    if len(mism):
        c.add("Mismatches", mism)
    c.add("Extra metrics: agreement with the page (information only)", pd.DataFrame(rows))
    c.add("Which page keys exist", pd.DataFrame(presence))
    return c


def c21(D):
    c = Check("21", "F. Data flags", "dq_flags")
    ev = D.ev
    fl = ev[ev.dq_flags.map(len) > 0].explode("dq_flags")
    by_flag = fl.dq_flags.value_counts().rename_axis("flag").reset_index(name="events")
    by_flag["level"] = by_flag.flag.map(lambda f: "INFO" if f in INFO_FLAGS else "WARN")
    problems = fl[~fl.dq_flags.isin(INFO_FLAGS)]
    # Triage per event: an accepted event_uid accepts all of that event's problem flags.
    items = (problems.assign(key=problems.event_uid)
             .groupby("key", as_index=False)
             .agg(match=("match", "first"), team=("team", "first"), minute=("minute", "first"),
                  second=("second", "first"), type=("type", "first"), flags=("dq_flags", ", ".join)))
    open_ev, acc_ev = triage(c, items, D)
    open_flags = problems[problems.event_uid.isin(open_ev["key"])]
    by_flag["accepted"] = by_flag.flag.map(problems[problems.event_uid.isin(acc_ev["key"])].dq_flags.value_counts()).fillna(0).astype(int)
    by_flag["open"] = by_flag.flag.map(open_flags.dq_flags.value_counts()).fillna(0).astype(int)
    by_match = open_flags.groupby(["match_id", "match"]).size().reset_index(name="flags").sort_values("flags", ascending=False)
    shots = ev[ev.type.isin(SHOTS) & (ev.dq_flags.map(len) > 0)].copy()
    shots["reasons"] = shots.dq_flags.map(", ".join)
    c.count = len(open_flags)
    c.status = soft_status(open_ev, acc_ev, c) if len(problems) or c.stale else ("INFO" if len(fl) else "PASS")
    if len(fl) > len(problems):
        c.rules.append(RULES["21"])
    c.note = (f"{len(fl)} flags on {ev.dq_flags.map(len).gt(0).sum()} events: {len(problems)} data-problem flags "
              f"({len(problems) - len(open_flags)} accepted, {len(open_flags)} open) and {len(fl) - len(problems)} "
              f"information flags ({', '.join(sorted(INFO_FLAGS))}). {len(shots)} flagged shots. "
              "Worst matches count open flags only.")
    c.add("By flag", by_flag)
    c.add("Worst 10 matches (open flags)", by_match.head(10)[["match", "flags"]])
    c.add("Every flagged shot", shots[["match", "team", "minute", "second", "player_name", "type", "x_m", "y_m",
                                       "blocked_x", "goal_mouth_y", "goal_mouth_z", "reasons"]])
    other = fl[~fl.type.isin(SHOTS)]
    if len(other):
        c.add("Other flagged events", other[["match", "team", "minute", "second", "player_name", "type", "dq_flags"]])
    return c


def quarantine_section(D):
    m = D.manifest[D.manifest.status != "pass"]
    rows = []
    for r in m.itertuples():
        if r.status == "quarantine":
            d = ROOT / r.output_dir
            mm = pd.read_csv(d / "mismatches.csv")
            ev = pd.read_parquet(d / "events.parquet")
            og = ev[(ev.type == "Goal") & ev.qualifiers.map(lambda s: "OwnGoal" in qset(s))]
            reason = "; ".join(f"{x.level} {x.team if x.level == 'team' else x.player_name}: {x.metric} {x.parsed} vs {x.page}"
                               for x in mm.itertuples())
            diag = ("own goal counted as a shot: " + ", ".join(f"{o.player_name} {o.minute}'" for o in og.itertuples())
                    if len(og) and set(mm.metric) == {"shots"} else "")
        else:
            reason, diag = (r.error if r.status == "error" else f"duplicate of {r.duplicate_of}"), ""
        rows.append({"match_id": r.match_id, "file": Path(r.source_file).name, "match": f"{r.home} {r.score} {r.away}",
                     "status": r.status, "mismatches": r.n_mismatches, "reason": reason, "diagnosis": diag})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- season checks (a)
def infer_rounds_by_team(m: pd.DataFrame) -> pd.Series:
    """Round per match: walk matches by date; a new round starts when a team would play twice
    in the current round or the round already has 10 matches. Robust to midweek rounds."""
    rnd, used, n, out = 1, set(), 0, {}
    for r in m.sort_values(["date", "match_id"]).itertuples():
        if r.home in used or r.away in used or n >= 10:
            rnd, used, n = rnd + 1, set(), 0
        used |= {r.home, r.away}
        n += 1
        out[r.Index] = rnd
    return pd.Series(out).reindex(m.index)


def rounds_with_rearranged(m: pd.DataFrame, min_round: int = 6) -> pd.DataFrame:
    """Round per match, inferred from dates, with rearranged fixtures set apart.

    1. Match days form a block until a day with no match (a gap of 2+ days).
    2. A block in which a team plays twice is split, in date order, where the repeat starts.
    3. A block of at least `min_round` matches is a round (numbered in order); the matches in smaller
       blocks are rearranged fixtures (round = NaN), e.g. a midweek catch-up game.
    Returns m with columns 'block' and 'round'."""
    m = m.sort_values(["date", "match_id"]).copy()
    days = pd.to_datetime(m.date).dt.normalize()
    block, used, prev, out = 0, set(), None, []
    for d, h, a in zip(days, m.home, m.away):
        if prev is None or (d - prev).days >= 2 or h in used or a in used:
            block, used = block + 1, set()
        used |= {h, a}
        prev = d
        out.append(block)
    m["block"] = out
    size = m.groupby("block").match_id.transform("size")
    regular = sorted(m.loc[size >= min_round, "block"].unique())
    m["round"] = m.block.map({b: i for i, b in enumerate(regular, 1)})
    return m


def c22(D):
    c = Check("22", "G. Season completeness", "Expected fixtures for the season")
    m = D.manifest[D.manifest.status.isin(["pass", "quarantine"])].copy()
    m["date"] = pd.to_datetime(m.date)
    teams = sorted(set(m.home) | set(m.away))
    per_team = pd.DataFrame([{"team": t, "home": int((m.home == t).sum()), "away": int((m.away == t).sum()),
                              "total": int(((m.home == t) | (m.away == t)).sum()),
                              "passing": int(((m.status == "pass") & ((m.home == t) | (m.away == t))).sum())}
                             for t in teams])
    if D.current:
        mx = per_team.total.max() if len(per_team) else 0
        short = per_team[per_team.total < mx]
        c.count = len(short)
        c.status = "WARN" if len(short) else "PASS"
        c.note = (f"Current season (partial): {len(m)} matches saved, {len(teams)} teams. Every team should have "
                  f"the same number of matches: max {mx}; {len(short)} teams below it.")
        if len(short):
            c.add("Teams with fewer matches than the others", short)
        c.add("Matches per team", per_team)
        return c
    F = FULL_SEASON
    present = set(zip(m.home, m.away))
    date_of = {(r.home, r.away): str(r.date.date()) for r in m.itertuples()}
    missing = pd.DataFrame([{"home": h, "away": a, "date": "not saved",
                             "reverse fixture": f"{a} v {h} on {date_of[(a, h)]}" if (a, h) in date_of else "also missing"}
                            for h in teams for a in teams if h != a and (h, a) not in present],
                           columns=["home", "away", "date", "reverse fixture"])
    extra = m[m.duplicated(["home", "away"], keep=False)].assign(date=lambda d: d.date.dt.date)[
        ["match_id", "date", "home", "away", "score", "status"]]
    off = per_team[(per_team.home != F["home"]) | (per_team.away != F["away"])]
    m = rounds_with_rearranged(m)
    rounds = (m.dropna(subset=["round"]).astype({"round": int}).groupby("round")
               .agg(first_date=("date", lambda s: str(s.min().date())), last_date=("date", lambda s: str(s.max().date())),
                    matches=("match_id", "size")).reset_index())
    odd_rounds = rounds[rounds.matches != 10]
    rearranged = m[m["round"].isna()].sort_values("date").assign(date=lambda d: d.date.dt.date)[
        ["date", "match_id", "home", "away", "score", "status"]]
    quarantined = m[m.status == "quarantine"][["match_id", "date", "home", "away", "score"]]
    unknown_teams = max(F["teams"] - len(teams), 0)
    complete = (len(m) == F["matches"] and len(teams) == F["teams"] and not len(off) and not len(missing)
                and not len(extra) and not unknown_teams)
    n_missing_pairs = F["matches"] - len(present)
    rounds_ok = len(odd_rounds) == 0 and len(rounds) == F["rounds"]
    c.count = max(n_missing_pairs, 0) + len(extra) + len(quarantined) + (0 if complete else len(odd_rounds))
    # A completed season is not complete while any of its matches is quarantined.
    c.status = ("WARN" if not complete or len(quarantined) else "PASS" if rounds_ok else "INFO")
    if c.status == "INFO":
        c.rules.append(RULES["22"])
    c.note = (f"Completed season: expected {F['matches']} matches, {F['teams']} teams, {F['per_team']} per team "
              f"({F['home']} home, {F['away']} away), every pairing once each way, {F['rounds']} rounds of 10. Found "
              f"{len(m)} matches ({(m.status == 'pass').sum()} passing, {len(quarantined)} quarantined), {len(teams)} "
              f"teams, {len(off)} teams off {F['home']}/{F['away']}, {max(n_missing_pairs, 0)} pairings missing"
              + (f" ({unknown_teams} teams never appear, so their pairings cannot be named)" if unknown_teams else "")
              + f", {len(extra)} rows in repeated pairings. Rounds inferred from dates (a block of match days with "
              f"no free day and no team playing twice; 6+ matches = a round, smaller blocks = rearranged "
              f"fixtures): {len(rounds)} rounds, {len(rounds) - len(odd_rounds)} of 10, {len(odd_rounds)} short "
              f"(their missing matches were played as rearranged fixtures or are not saved); {len(rearranged)} "
              f"rearranged fixtures. Season complete: "
              f"{'yes' if complete and not len(quarantined) else 'no'}.")
    if len(missing):
        c.add("Missing pairings among the teams seen (home v away)", missing)
    if len(extra):
        c.add("Extra (repeated) pairings", extra)
    if len(quarantined):
        c.add("Quarantined matches (the season is not complete until they pass)", quarantined)
    if len(off):
        c.add(f"Teams not at {F['home']} home / {F['away']} away", off)
    if len(rearranged):
        c.add("Rearranged fixtures (played outside a round)", rearranged)
    if len(odd_rounds):
        c.add("Inferred rounds without 10 matches", odd_rounds)
    c.add("All inferred rounds", rounds)
    c.add("Matches per team", per_team)
    return c


# --------------------------------------------------------------------------- cross-season checks (b-e)
def _team_long(mt: pd.DataFrame) -> pd.DataFrame:
    return pd.concat([mt[["match_id", "season", "home_team_id", "home_team"]].set_axis(["match_id", "season", "team_id", "team"], axis=1),
                      mt[["match_id", "season", "away_team_id", "away_team"]].set_axis(["match_id", "season", "team_id", "team"], axis=1)])


def c23(DA):
    c = Check("23", "H. Across seasons", "Teams per season")
    t = _team_long(DA.mt)
    pres = t.pivot_table(index=["team_id", "team"], columns="season", values="match_id", aggfunc="count", fill_value=0).reset_index()
    seasons = sorted(t.season.unique())
    per_team_seasons = t.groupby("team_id").season.nunique()
    one = pres[pres.team_id.isin(per_team_seasons[per_team_seasons == 1].index)]
    id_names = t.groupby("team_id").team.unique()
    id_names = id_names[id_names.map(len) > 1]
    name_ids = t.assign(n=t.team.str.casefold()).groupby("n").team_id.unique()
    name_ids = name_ids[name_ids.map(len) > 1]
    c.count = len(id_names) + len(name_ids)
    c.status = "WARN" if c.count else ("INFO" if len(one) else "PASS")
    c.note = (f"Teams per season: " + ", ".join(f"{s}: {t[t.season == s].team_id.nunique()}" for s in seasons)
              + f". Teams in one season only (promoted / relegated, or a season with few saved matches): {len(one)}. "
              f"team_id with several names: {len(id_names)}; names with several ids: {len(name_ids)}.")
    c.add("Matches per team per season", pres)
    if len(one):
        c.add("Teams that appear in one season only", one)
    if len(id_names):
        c.add("team_id with several names", pd.DataFrame({"team_id": id_names.index, "names": id_names.map(", ".join).values}))
    if len(name_ids):
        c.add("Names with several team ids", pd.DataFrame({"name": name_ids.index, "ids": name_ids.map(lambda a: ", ".join(map(str, a))).values}))
    return c


def c24(DA):
    c = Check("24", "H. Across seasons", "Player identity across seasons")
    lu = DA.lu
    seasons = lu.groupby("player_id").season.nunique()
    multi = seasons[seasons > 1]
    names = lu.groupby("player_id").agg(names=("player_name", lambda s: ", ".join(sorted(set(s)))),
                                        n=("player_name", "nunique"),
                                        seasons=("season", lambda s: ", ".join(sorted(set(s)))))
    id_names = names[names.n > 1].reset_index().drop(columns="n")
    by_name = lu.assign(key=lu.player_name.str.casefold()).groupby("key").agg(
        name=("player_name", "first"), ids=("player_id", lambda s: ", ".join(map(str, sorted(set(s))))),
        n=("player_id", "nunique"), teams=("team", lambda s: ", ".join(sorted(set(s)))),
        seasons=("season", lambda s: ", ".join(sorted(set(s)))))
    name_ids = by_name[by_name.n > 1].reset_index(drop=True).drop(columns="n")
    c.count = len(id_names) + len(name_ids)
    c.status = "WARN" if c.count else "PASS"
    c.note = (f"{lu.player_id.nunique()} players; {len(multi)} appear in more than one season with the same player_id. "
              f"player_id with different names: {len(id_names)}; names with different ids: {len(name_ids)}.")
    c.add("Players per number of seasons", seasons.value_counts().sort_index().rename_axis("seasons").reset_index(name="players"))
    if len(id_names):
        c.add("player_id with different names", id_names)
    if len(name_ids):
        c.add("Names with different player ids", name_ids)
    return c


def c25(DA):
    c = Check("25", "H. Across seasons", "Earlier-season matches filed once, in their own season")
    import pyarrow.parquet as pq
    man = DA.manifest_all
    season_dirs = sorted(CLEAN.glob("season=*"))
    in_tables = {d.name.split("=", 1)[1]: set(pd.read_parquet(d / "matches.parquet").match_id.astype(int)) for d in season_dirs}
    rows = []
    for mid in EARLIER_SEASON_MATCHES:
        r = man[man.match_id == mid]
        live = r[r.status.isin(["pass", "quarantine"])]
        seasons_found = [s for s, ids in in_tables.items() if mid in ids]
        src = live.source_file.iloc[0] if len(live) else ""
        want = season_folder_of(live.season.iloc[0]) if len(live) else ""
        ok = (len(live) == 1 and Path(src).parent.name == want and live.season_folder.iloc[0] == want
              and seasons_found == [want] and f"/{want}/" in str(live.output_dir.iloc[0]))
        rows.append({"match_id": mid, "match": f"{live.home.iloc[0]} {live.score.iloc[0]} {live.away.iloc[0]}" if len(live) else "-",
                     "season": live.season.iloc[0] if len(live) else "-", "file": src,
                     "manifest rows (pass/quarantine)": len(live), "other rows": len(r) - len(live),
                     "in season tables": ", ".join(seasons_found) or "-", "ok": ok})
    df = pd.DataFrame(rows)
    live = man[man.status.isin(["pass", "quarantine"])]
    dup_manifest = live[live.duplicated("match_id", keep=False)]
    dup_all = DA.mt[DA.mt.duplicated("match_id", keep=False)]
    in_two = [mid for mid in DA.match_ids if sum(mid in ids for ids in in_tables.values()) != 1]
    ev_season = sum(pq.ParquetFile(d / "events.parquet").metadata.num_rows for d in season_dirs)
    mt_season = sum(len(ids) for ids in in_tables.values())
    totals_ok = ev_season == len(DA.ev) and mt_season == len(DA.mt)
    c.count = int((~df.ok).sum()) + len(dup_manifest) + len(dup_all) + len(in_two) + (0 if totals_ok else 1)
    c.status = "FAIL" if c.count else "PASS"
    c.note = (f"The 3 earlier-season matches: {int(df.ok.sum())} of 3 sit in their own season folder and are counted "
              f"once, in their own season. Across all seasons: match_ids with two live manifest rows: "
              f"{dup_manifest.match_id.nunique()}; duplicated in matches_all: {dup_all.match_id.nunique()}; passing "
              f"matches not in exactly one season table: {len(in_two)}. Season tables add up to the combined tables: "
              f"{mt_season} matches vs {len(DA.mt)}, {ev_season:,} events vs {len(DA.ev):,}.")
    c.add("Earlier-season matches", df)
    c.add("Matches per season table", pd.DataFrame([{"season": s, "matches": len(ids)} for s, ids in in_tables.items()]))
    for cap, d in (("match_id with two live manifest rows", dup_manifest), ("Duplicated in matches_all", dup_all)):
        if len(d):
            c.add(cap, d)
    return c


def season_folder_of(label: str) -> str:
    a, b = label.split("/")
    return f"{a}-{b[-2:]}"


def team_match_metrics(DA) -> pd.DataFrame:
    """One row per (season, match, team) with the distribution metrics."""
    ev, mt = DA.ev, DA.mt
    masks = metric_masks(ev)
    t = _team_long(mt)
    base = t.set_index(["match_id", "team_id"])
    out = base.copy()
    for metric in DIST_METRICS[:-1]:
        s = ev[masks[metric]].groupby(["match_id", "team_id"]).size()
        out[metric] = s.reindex(base.index, fill_value=0).values
    goals = pd.concat([mt.set_index(["match_id", "home_team_id"]).home_score.rename_axis(["match_id", "team_id"]),
                       mt.set_index(["match_id", "away_team_id"]).away_score.rename_axis(["match_id", "team_id"])])
    out["goals"] = goals.reindex(base.index).values
    return out.reset_index()


def c26(DA):
    c = Check("26", "H. Across seasons", "Season-to-season distributions per team per match")
    tm = team_match_metrics(DA)
    seasons = sorted(tm.season.unique())
    rows, flagged = [], []
    for metric in DIST_METRICS:
        row = {"metric": metric}
        for s in seasons:
            v = tm.loc[tm.season == s, metric]
            others = tm.loc[tm.season != s, metric]
            diff = v.mean() / others.mean() - 1 if len(others) and others.mean() else np.nan
            row[f"{s} mean"] = round(v.mean(), 2)
            row[f"{s} sd"] = round(v.std(), 2) if len(v) > 1 else np.nan
            row[f"{s} vs others"] = f"{diff:+.1%}" if pd.notna(diff) else "-"
            if pd.notna(diff) and abs(diff) > DIST_THRESHOLD:
                flagged.append({"season": s, "metric": metric, "team-matches": len(v), "season mean": round(v.mean(), 2),
                                "other seasons mean": round(others.mean(), 2), "difference": f"{diff:+.1%}",
                                "note": "small sample" if len(v) < 40 else ""})
        rows.append(row)
    n = tm.groupby("season").size()
    dist = pd.DataFrame(rows)
    fl = pd.DataFrame(flagged)
    c.count = len(fl)
    c.status = "WARN" if len(fl) else "PASS"
    c.note = (f"Per team per match, by season (team-matches: " + ", ".join(f"{s} {n[s]}" for s in seasons)
              + f"). A season is flagged when its mean differs from the other seasons' pooled mean by more than "
              f"{DIST_THRESHOLD:.0%}: {len(fl)} flags"
              + (f", {int((fl.note == 'small sample').sum())} of them on a small sample (< 40 team-matches)" if len(fl) else "")
              + ". Metrics use the same definitions in every season (src/verify.py).")
    if len(fl):
        c.add("Flagged (difference > 15%)", fl)
    c.add("Mean (and sd) per team per match by season", dist)
    return c


# --------------------------------------------------------------------------- season checks (g-j)
def verification_rows(D) -> pd.DataFrame:
    """Every verification comparison for the season's passing and quarantined matches (cached on D)."""
    if getattr(D, "_ver", None) is None:
        m = D.manifest[D.manifest.status.isin(["pass", "quarantine"])]
        parts = [pd.read_csv(ROOT / r.output_dir / "verification.csv").assign(match_id=int(r.match_id), status=r.status)
                 for r in m.itertuples()]
        D._ver = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(
            columns=["level", "metric", "ok", "match_id", "status"])
    return D._ver


def c27(D):
    c = Check("27", "I. Parser verification", "Verification per season: matches passing, mismatches by stat")
    m = D.manifest[D.manifest.status.isin(["pass", "quarantine", "error"])]
    ver = verification_rows(D)
    ver = ver.assign(mismatch=~ver.ok.astype(bool))
    by = (ver.groupby(["metric", "level"]).agg(comparisons=("ok", "size"), mismatches=("mismatch", "sum"))
             .unstack("level").fillna(0).astype(int))
    by.columns = [f"{a} ({b})" for a, b in by.columns]
    by = by.reindex(list(STAT_KEY)).reset_index()
    # Page keys absent from a team's stats block: the page count is then 0 (verify.py), so a missing key
    # shows up as a mismatch, never as a skipped comparison. Listed so a season-specific gap is visible.
    absent = []
    for key_metric, key in STAT_KEY.items():
        n = sum(key not in raw[side]["stats"] for raw in D.raw.values() for side in ("home", "away"))
        absent.append({"metric": key_metric, "page key": key, "team-matches without the key": n})
    absent = pd.DataFrame(absent)
    q = m[m.status == "quarantine"]
    err = m[m.status == "error"]
    passing_mism = int(ver[(ver.status == "pass") & ver.mismatch].shape[0])
    c.count = passing_mism + len(q) + len(err)
    c.status = "FAIL" if passing_mism or len(err) else ("WARN" if len(q) else "PASS")
    c.note = (f"{D.season_label}: {(m.status == 'pass').sum()} matches pass, {len(q)} quarantined, {len(err)} errors. "
              f"{len(ver):,} comparisons ({(ver.level == 'team').sum():,} team, {(ver.level == 'player').sum():,} player) "
              f"on {len(STAT_KEY)} verified stats; {int(ver.mismatch.sum())} mismatches "
              f"({passing_mism} in passing matches). Page keys missing from a team's stats block: "
              f"{int(absent['team-matches without the key'].sum())}.")
    c.add("Comparisons and mismatches by stat", by)
    c.add("Page stat keys missing (team level)", absent)
    if int(ver.mismatch.sum()):
        c.add("Mismatches", ver[ver.mismatch])
    return c


def league_table(mt: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for side, opp in (("home", "away"), ("away", "home")):
        gf, ga = mt[f"{side}_score"].astype(int), mt[f"{opp}_score"].astype(int)
        rows.append(pd.DataFrame({"team": mt[f"{side}_team"], "W": (gf > ga).astype(int), "D": (gf == ga).astype(int),
                                  "L": (gf < ga).astype(int), "GF": gf, "GA": ga}))
    t = pd.concat(rows).groupby("team").sum()
    t.insert(0, "P", t.W + t.D + t.L)
    t["GD"] = t.GF - t.GA
    t["Pts"] = 3 * t.W + t.D
    t = t.reset_index().sort_values(["Pts", "GD", "GF", "team"], ascending=[False, False, False, True])
    t.insert(0, "pos", range(1, len(t) + 1))
    return t[["pos", "team", "P", "W", "D", "L", "GF", "GA", "GD", "Pts"]]


def c28(D):
    c = Check("28", "J. Season results", "Final league table (computed from our match results)")
    t = league_table(D.mt)
    q = int((D.manifest.status == "quarantine").sum())
    if D.current:
        c.status = "PASS"
        c.note = (f"{D.season_label} is in progress: standings so far from {len(D.mt)} passing matches, for "
                  "reference only. Not compared with any outside source.")
        c.add("Standings so far", t)
        return c
    F = FULL_SEASON
    short = t[t.P != F["per_team"]]
    c.count = len(short) + q + abs(len(t) - F["teams"])
    c.status = "WARN" if c.count else "PASS"
    c.note = (f"Computed from the header score of each of the {len(D.mt)} passing matches: 3 points for a win, 1 for a "
              f"draw; ordered by points, goal difference, goals for, then name (no head-to-head or play-off rules). "
              f"Total points {int(t.Pts.sum())}, wins {int(t.W.sum())}, draws {int(t.D.sum()) // 2}. "
              f"Teams not on {F['per_team']} played: {len(short)}; quarantined matches left out: {q}. "
              "Not compared with any outside source.")
    c.add("Final table", t)
    return c


def goal_scorers(ev: pd.DataFrame) -> pd.DataFrame:
    g = ev[(ev.type == "Goal") & ~ev.is_own_goal.astype(bool)]
    return g


def assists(ev: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Assist = the event named by a goal's RelatedEventId (same match and team, by team event id),
    for goals tagged Assisted. Returns (assisting events, goals tagged Assisted whose event is not found)."""
    g = goal_scorers(ev)
    g = g[g.qualifiers.map(lambda s: "Assisted" in qset(s))]
    rel = g.qualifiers.map(lambda s: qval(s, "RelatedEventId"))
    keys = pd.DataFrame({"match_id": g.match_id.values, "team_id": g.team_id.values,
                         "team_event_id": pd.to_numeric(rel, errors="coerce").values, "goal_uid": g.event_uid.values})
    j = keys.merge(ev[["match_id", "team_id", "team_event_id", "player_id", "player_name", "team", "type", "event_uid"]],
                   on=["match_id", "team_id", "team_event_id"], how="left")
    return j[j.player_id.notna()], int(j.player_id.isna().sum())


def _top(df: pd.DataFrame, col: str, n: int = 10) -> pd.DataFrame:
    extra = {"from a pass": ("type", lambda x: int((x == "Pass").sum()))} if "type" in df and col == "assists" else {}
    s = (df.groupby("player_id").agg(player=("player_name", "first"),
                                     team=("team", lambda x: ", ".join(dict.fromkeys(x))), **{col: ("player_id", "size")},
                                     **extra)
           .reset_index().sort_values([col, "player"], ascending=[False, True]))
    if not len(s):
        return s
    cut = s[col].iloc[min(n, len(s)) - 1]
    s = s[s[col] >= cut]  # ties at 10th place included
    s.insert(0, "rank", s[col].rank(method="min", ascending=False).astype(int))
    return s[["rank", "player", "team", col, *extra, "player_id"]]


def c29(D):
    c = Check("29", "J. Season results", "Season totals: goals, top scorers, top assisters")
    ev = D.ev
    goal_ev = ev[ev.type == "Goal"]
    header = int(D.mt.home_score.sum() + D.mt.away_score.sum())
    own = int(goal_ev.is_own_goal.sum())
    per_match = goal_ev.groupby("match_id").size().reindex(D.mt.match_id, fill_value=0)
    hdr_match = (D.mt.home_score + D.mt.away_score).set_axis(D.mt.match_id)
    bad = pd.DataFrame({"match_id": hdr_match.index, "match": hdr_match.index.map(D.label),
                        "header goals": hdr_match.values, "goal events": per_match.values})
    bad = bad[bad["header goals"] != bad["goal events"]]
    a, unresolved = assists(ev)
    assisted = int(goal_scorers(ev).qualifiers.map(lambda s: "Assisted" in qset(s)).sum())
    c.count = len(bad) + (header != len(goal_ev)) + unresolved
    c.status = "FAIL" if (len(bad) or header != len(goal_ev)) else ("WARN" if unresolved else "PASS")
    c.note = (f"Sum of match scores {header:,}; goal events {len(goal_ev):,} ({own} own goals, credited to the "
              f"opponent in the score): {'agree' if header == len(goal_ev) else 'DISAGREE'}; matches that disagree: "
              f"{len(bad)}. Scorers count goals excluding own goals. Assists: goals tagged Assisted "
              f"({assisted}) credited to the player of the event named by RelatedEventId (team event id); not found: "
              f"{unresolved}; assisting events: {', '.join(f'{k} {v}' for k, v in a.type.value_counts().items())}. "
              "Ties at 10th place are included.")
    c.add("Top 10 scorers", _top(goal_scorers(ev), "goals"))
    c.add("Top 10 assisters", _top(a, "assists"))
    c.add("Goal totals", pd.DataFrame([{"matches": len(D.mt), "sum of match scores": header,
                                        "goal events": len(goal_ev), "own goals": own,
                                        "goals per match": round(header / max(len(D.mt), 1), 2)}]))
    if len(bad):
        c.add("Matches where score and goal events disagree", bad)
    return c


def c30(D):
    c = Check("30", "B. Match-level consistency", "Match sanity: starters, subs, red cards, final whistle, minutes")
    lu, ev, mt = D.lu, D.ev, D.mt.set_index("match_id")
    st = lu.groupby(["match_id", "team"]).is_starter.sum().reset_index(name="starters")
    bad_st = match_col(st[st.starters != 11], D)
    subs = lu[lu.sub_on_minute.notna()].groupby(["match_id", "team"]).size()
    subs = subs.reindex(st.set_index(["match_id", "team"]).index, fill_value=0).reset_index(name="subs")
    lim = SEASON_SUB_LIMIT.get(D.season, SUB_LIMIT)
    over_hard = match_col(subs[subs.subs > lim + CONCUSSION_EXTRA], D)
    over_soft = match_col(subs[(subs.subs > lim) & (subs.subs <= lim + CONCUSSION_EXTRA)], D)
    # Red cards and player removals: a sent-off player on the pitch leaves it (no later events, no later
    # substitution off); the team ends with 11 minus its on-pitch red cards.
    cards = card_events(D)
    reds = cards[cards.kind.isin(["Red", "SecondYellow"])]
    red_rows = []
    for r in reds.itertuples():
        t = clock(r.period, r.minute, r.second)
        p = lu[(lu.match_id == r.match_id) & (lu.player_id == r.player_id)]
        if pd.isna(r.player_id) or not len(p):
            red_rows.append({"match": D.label[r.match_id], "team": r.team, "player": r.player_name, "minute": r.minute,
                             "on pitch": "-", "later events": 0, "subbed off later": False,
                             "problem": "recipient not in the lineup (unknown or staff)"})
            continue
        p = p.iloc[0]
        on = bool(p.is_starter) or (pd.notna(p.sub_on_minute) and p.sub_on_minute <= r.minute)
        off_before = pd.notna(p.sub_off_minute) and p.sub_off_minute < r.minute
        later = ev[(ev.match_id == r.match_id) & (ev.player_id == r.player_id) & (ev.type != "Card")
                   & (clock(ev.period, ev.minute, ev.second) > t + 5)]
        off_later = pd.notna(p.sub_off_minute) and p.sub_off_minute > r.minute
        problem = ("events after the red card" if len(later) else "substituted off after the red card" if off_later
                   else "")
        red_rows.append({"match": D.label[r.match_id], "team": r.team, "player": r.player_name, "minute": r.minute,
                         "on pitch": "yes" if on and not off_before else "no (bench)", "later events": len(later),
                         "subbed off later": off_later, "problem": problem})
    red_df = pd.DataFrame(red_rows, columns=["match", "team", "player", "minute", "on pitch", "later events",
                                             "subbed off later", "problem"])
    red_bad = red_df[red_df.problem.isin(["events after the red card", "substituted off after the red card"])]
    # No event after the final whistle: nothing in a half after that half's End event.
    ends = (ev[ev.type == "End"].assign(t=lambda d: d.minute * 60 + d.second.fillna(0))
              .groupby(["match_id", "period"]).t.max().rename("end_t"))
    play = ev[ev.period.isin(["FirstHalf", "SecondHalf"]) & (ev.type != "End")]
    play = play.join(ends, on=["match_id", "period"])
    after_all = play[(play.minute * 60 + play.second.fillna(0)) > play.end_t]
    after_cards = after_all[after_all.type == "Card"]   # cards shown after the whistle: expected
    after = after_all[after_all.type != "Card"]
    no_end = sorted(set(mt.index) - set(ends.reset_index().query("period == 'SecondHalf'").match_id))
    # Minutes per team: sum of player minutes vs 11 x match length, less minutes lost to on-pitch red cards.
    pm = player_minutes(D)
    team_min = pm.groupby(["match_id", "team"]).minutes.sum().rename("minutes played").reset_index()
    team_min["match length"] = team_min.match_id.map(mt.end_minute)
    red_pm = pm[pm.red_minute.notna()].assign(lost=lambda d: (d.end_minute - d.red_minute).clip(lower=0))
    team_min = team_min.merge(red_pm.groupby(["match_id", "team"]).lost.sum().rename("lost to red cards").reset_index(),
                              on=["match_id", "team"], how="left").fillna({"lost to red cards": 0.0})
    team_min["expected"] = 11 * team_min["match length"] - team_min["lost to red cards"]
    team_min["difference"] = team_min["minutes played"] - team_min["expected"]
    min_bad = match_col(team_min[team_min.difference.abs() > 2], D)
    hard = len(bad_st) + len(over_hard) + len(red_bad)
    soft = len(after) + len(min_bad) + len(no_end)
    c.count = hard + soft
    c.status = "FAIL" if hard else ("WARN" if soft else ("INFO" if len(over_soft) or len(after_cards) else "PASS"))
    if len(over_soft):
        c.rules.append(RULES["30"].format(lim=lim, extra=CONCUSSION_EXTRA, lim_plus=lim + 1, lim_max=lim + CONCUSSION_EXTRA))
    if len(after_cards):
        c.rules.append(RULES["30b"])
    c.note = (f"{len(st)} team-matches. Not 11 starters: {len(bad_st)}. Substitutions: allowed {lim} in {D.season_label}, "
              f"plus up to {CONCUSSION_EXTRA} concussion substitutes (the source has no concussion marker): "
              f"{len(over_soft)} team-matches with {lim + 1}-{lim + CONCUSSION_EXTRA} (see check 6), "
              f"{len(over_hard)} above {lim + CONCUSSION_EXTRA}. Red cards: {len(reds)}, "
              f"{int((red_df['on pitch'] == 'yes').sum())} to players on the pitch; sent-off players with events or a "
              f"substitution after the card: {len(red_bad)}. Events after the half's End event (final whistle): "
              f"{len(after)} (plus {len(after_cards)} cards shown after the whistle, INFO); matches without a second-half End event: {len(no_end)}. Minutes per team vs "
              f"11 x match length (less red-card minutes): {len(min_bad)} team-matches off by more than 2 minutes "
              f"(median difference {team_min.difference.median():.0f}).")
    c.add("Substitutions per team-match", subs.subs.value_counts().sort_index().rename_axis("subs").reset_index(name="team-matches"))
    cols_after = ["match", "team", "period", "minute", "second", "type", "player_name"]
    for cap, df in (("Not exactly 11 starters", bad_st),
                    (f"More than {lim + CONCUSSION_EXTRA} substitutions", over_hard),
                    (f"{lim + 1}-{lim + CONCUSSION_EXTRA} substitutions (possible concussion substitutes)", over_soft),
                    ("Red cards and removals", red_df),
                    ("Events after the final whistle of their half", after[cols_after] if len(after) else after),
                    ("Cards shown after the whistle (INFO)", after_cards[cols_after] if len(after_cards) else after_cards),
                    ("Matches without a second-half End event", pd.DataFrame({"match_id": no_end})),
                    ("Team minutes off by more than 2", min_bad)):
        if len(df):
            c.add(cap, df)
    c.add("Team minutes: difference from expected (distribution)",
          team_min.difference.round().value_counts().sort_index().rename_axis("difference").reset_index(name="team-matches"))
    return c


# --------------------------------------------------------------------------- cross-season (g, k)
RULE_PARTS = [  # (label, numerator mask, denominator mask) per verification rule; rate = share or per team-match
    ("Pass tagged Cross (excluded from passes)", lambda e, q: (e.type == "Pass") & q.map(lambda s: "Cross" in s), lambda e, q: e.type == "Pass"),
    ("Pass tagged ThrowIn (excluded from passes)", lambda e, q: (e.type == "Pass") & q.map(lambda s: "ThrowIn" in s), lambda e, q: e.type == "Pass"),
    ("Pass tagged KeeperThrow (excluded from passes)", lambda e, q: (e.type == "Pass") & q.map(lambda s: "KeeperThrow" in s), lambda e, q: e.type == "Pass"),
    ("Goal tagged OwnGoal (excluded from shots)", lambda e, q: (e.type == "Goal") & q.map(lambda s: "OwnGoal" in s), lambda e, q: e.type == "Goal"),
    ("Challenge share of tackles attempted", lambda e, q: e.type == "Challenge", lambda e, q: e.type.isin(["Tackle", "Challenge"])),
    ("Clearance tagged BlockedCross (excluded)", lambda e, q: (e.type == "Clearance") & q.map(lambda s: "BlockedCross" in s), lambda e, q: e.type == "Clearance"),
    ("Punch share of clearances", lambda e, q: e.type == "Punch", lambda e, q: e.type.isin(["Clearance", "Punch"])),
    ("Foul with outcome Unsuccessful (committed)", lambda e, q: (e.type == "Foul") & (e.outcome == "Unsuccessful"), lambda e, q: e.type == "Foul"),
    ("Foul tagged AerialFoul (counted as aerial)", lambda e, q: (e.type == "Foul") & q.map(lambda s: "AerialFoul" in s), lambda e, q: e.type == "Foul"),
    ("TakeOn tagged OverRun (excluded from dribbles)", lambda e, q: (e.type == "TakeOn") & q.map(lambda s: "OverRun" in s), lambda e, q: e.type == "TakeOn"),
    ("Events with isTouch", lambda e, q: e.is_touch.astype(bool), lambda e, q: e.type.notna()),
    ("Successful Aerial", lambda e, q: (e.type == "Aerial") & (e.outcome == "Successful"), lambda e, q: e.type == "Aerial"),
    ("Cards with unknown recipient", lambda e, q: (e.type == "Card") & (e.card_player_source == "unknown"), lambda e, q: e.type == "Card"),
    ("Events without a player (types that need one)", lambda e, q: e.player_id.isna() & ~e.type.isin(NO_PLAYER_OK), lambda e, q: ~e.type.isin(NO_PLAYER_OK)),
]


def c31(DA):
    c = Check("31", "I. Parser verification", "Rules and qualifiers by season (what behaves differently)")
    ev, q = DA.ev, DA.q
    seasons = sorted(ev.season.unique())
    rows, flags = [], []
    for label, num, den in RULE_PARTS:
        n, d = num(ev, q), den(ev, q)
        row = {"rule component": label}
        share = {}
        for s in seasons:
            ins = ev.season == s
            share[s] = (n & ins).sum() / max((d & ins).sum(), 1)
            row[s] = f"{share[s]:.2%} ({int((n & ins).sum()):,})"
        for s in seasons:
            o_n = sum(int((n & (ev.season == o)).sum()) for o in seasons if o != s)
            o_d = sum(int((d & (ev.season == o)).sum()) for o in seasons if o != s)
            other = o_n / max(o_d, 1)
            if other and abs(share[s] / other - 1) > DIST_THRESHOLD and int((d & (ev.season == s)).sum()) >= 20:
                flags.append({"season": s, "rule component": label, "season share": f"{share[s]:.2%}",
                              "other seasons": f"{other:.2%}", "relative difference": f"{share[s] / other - 1:+.0%}",
                              "base events in season": int((d & (ev.season == s)).sum())})
        rows.append(row)
    # Event types and qualifier names: present in one season, absent in another (>= 5 per 100 matches).
    nm = DA.mt.groupby("season").size()
    tcount = ev.groupby(["season", "type"]).size().unstack(0, fill_value=0)
    qx = pd.DataFrame({"season": ev.season, "q": q.map(sorted)}).explode("q").dropna()
    qcount = qx.groupby(["season", "q"]).size().unstack(0, fill_value=0)
    only = []
    for kind, tab in (("event type", tcount), ("qualifier", qcount)):
        for name, r in tab.iterrows():
            per100 = {s: r.get(s, 0) / nm[s] * 100 for s in seasons}
            if any(r.get(s, 0) == 0 for s in seasons) and max(per100.values()) >= 5:
                only.append({"kind": kind, "name": name,
                             **{f"{s} (per 100 matches)": f"{per100[s]:.1f} ({int(r.get(s, 0))})" for s in seasons}})
    only = pd.DataFrame(only)
    fl = pd.DataFrame(flags)
    ver_ok = all(DA.manifest_all[(DA.manifest_all.season_folder == s)].status.isin(["pass", "duplicate", "unreadable"]).all()
                 for s in DA.manifest_all.season_folder.dropna().unique())
    c.count = len(fl) + len(only)
    c.status = ("PASS" if not c.count else "INFO" if ver_ok else "WARN")
    if c.status == "INFO":
        c.rules.append(RULES["31"])
    first = seasons[0] if seasons else ""
    c.note = (f"Share of each rule's base events, per season. Flagged when a season differs from the other seasons "
              f"pooled by more than {DIST_THRESHOLD:.0%}: {len(fl)} ({int((fl.season == first).sum()) if len(fl) else 0} "
              f"on {first}). Event types / qualifiers seen in some seasons but not others: {len(only)}. Every verified "
              f"stat still agrees with the page in every match of every season: {ver_ok}.")
    if len(fl):
        c.add("Rule components that differ by more than 15%", fl)
    if len(only):
        c.add("Event types and qualifiers missing from a season", only)
    c.add("Rule components by season: share (count)", pd.DataFrame(rows))
    return c


def c32(DA):
    c = Check("32", "H. Across seasons", "Unique keys and lookups across all seasons")
    ev, lu, mt, man = DA.ev, DA.lu, DA.mt, DA.manifest_all
    dup_uid = ev[ev.duplicated("event_uid", keep=False)]
    pair = ev[ev.duplicated(["match_id", "event_id"], keep=False)]
    pair_types = pair.groupby(["match_id", "event_id"]).type.apply(lambda s: "OffsideGiven" in set(s))
    not_offside = pair_types[~pair_types]
    live = man[man.status.isin(["pass", "quarantine"])]
    m_seasons = live.groupby("match_id").season_folder.nunique()
    m_rows = live.groupby("match_id").size()
    multi_season = m_seasons[m_seasons != 1]
    multi_rows = m_rows[m_rows != 1]
    ev_season = ev.groupby("match_id").season.nunique()
    ev_multi = ev_season[ev_season != 1]
    players = pd.read_parquet(CLEAN / "players.parquet")
    teams = pd.read_parquet(CLEAN / "teams.parquet")
    pid, tid = set(players.player_id.dropna().astype(int)), set(teams.team_id.astype(int))
    lookups = []
    for name, ids, ref in (("events.player_id -> players", ev.player_id.dropna().astype(int), pid),
                           ("lineups.player_id -> players", lu.player_id.dropna().astype(int), pid),
                           ("events.team_id -> teams", ev.team_id.astype(int), tid),
                           ("lineups.team_id -> teams", lu.team_id.astype(int), tid),
                           ("matches.home_team_id -> teams", mt.home_team_id.astype(int), tid),
                           ("matches.away_team_id -> teams", mt.away_team_id.astype(int), tid),
                           ("events.match_id -> matches", ev.match_id.astype(int), set(mt.match_id.astype(int))),
                           ("lineups.match_id -> matches", lu.match_id.astype(int), set(mt.match_id.astype(int)))):
        miss = sorted(set(ids) - ref)
        lookups.append({"lookup": name, "distinct ids": ids.nunique(), "unresolved": len(miss),
                        "examples": ", ".join(map(str, miss[:5]))})
    lk = pd.DataFrame(lookups)
    hard = len(dup_uid) + len(not_offside) + len(multi_season) + len(multi_rows) + len(ev_multi) + int(lk.unresolved.sum())
    c.count = hard
    c.status = "FAIL" if hard else ("INFO" if len(pair) else "PASS")
    if c.status == "INFO":
        c.rules.append(RULES["32"])
    c.note = (f"{len(ev):,} events, {len(mt)} matches, {ev.season.nunique()} seasons. event_uid duplicates: {len(dup_uid)}. "
              f"(match_id, event_id) is NOT unique: {len(pair) // 2} pairs share one, "
              f"{len(pair_types) - len(not_offside)} of {len(pair_types)} involve an OffsideGiven event "
              f"(source behaviour, see check 11); pairs without one: {len(not_offside)}. match_ids in more than one "
              f"season: {len(multi_season)} (manifest), {len(ev_multi)} (events); match_ids with more than one live "
              f"manifest row: {len(multi_rows)}. Unresolved player_id / team_id / match_id lookups: "
              f"{int(lk.unresolved.sum())}.")
    c.add("Lookups", lk)
    if len(pair):
        c.add("(match_id, event_id) shared by two events: types",
              pair.groupby(["match_id", "event_id"]).type.apply(lambda s: " + ".join(sorted(s)))
                  .value_counts().rename_axis("types").reset_index(name="pairs"))
    for cap, df in (("Duplicate event_uid", dup_uid), ("match_id in several seasons", multi_season.reset_index()),
                    ("match_id with several live manifest rows", multi_rows.reset_index())):
        if len(df):
            c.add(cap, df)
    return c


def apply_rules(checks):
    """Attach the plain-language rule to every INFO check that has one (checks 3 and 21 add their own)."""
    for c in checks:
        if c.status == "INFO" and c.id in RULES and c.id not in ("3", "21", "22", "30", "31", "32") and RULES[c.id] not in c.rules:
            c.rules.append(RULES[c.id])


# --------------------------------------------------------------------------- output
CSS = """
:root { --bg:#f7f6f2; --surface:#fff; --ink:#1f1f1e; --ink2:#4d4c47; --muted:#6b6a63; --line:#e2e0d8;
  --pass:#1f7a3a; --pass-bg:#e3f2e6; --warn:#8a5a00; --warn-bg:#fdf0d2; --fail:#b3261e; --fail-bg:#fbe3e1; }
@media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) { --bg:#141413; --surface:#1a1a19; --ink:#f0efec;
  --ink2:#c3c2b7; --muted:#9a998f; --line:#2e2e2b; --pass:#6cc68a; --pass-bg:#1b2e20; --warn:#f0b54a; --warn-bg:#33280f;
  --fail:#f2867e; --fail-bg:#3a1c1a; } }
:root[data-theme="dark"] { --bg:#141413; --surface:#1a1a19; --ink:#f0efec; --ink2:#c3c2b7; --muted:#9a998f; --line:#2e2e2b;
  --pass:#6cc68a; --pass-bg:#1b2e20; --warn:#f0b54a; --warn-bg:#33280f; --fail:#f2867e; --fail-bg:#3a1c1a; }
* { box-sizing: border-box; }
body { margin:0; background:var(--bg); color:var(--ink); font:14px/1.45 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif; }
.wrap { max-width:1200px; margin:0 auto; padding:20px 16px 60px; }
h1 { font-size:22px; margin:0 0 4px; } h2 { font-size:17px; margin:32px 0 6px; } h3 { font-size:13px; margin:16px 0 6px; color:var(--ink2); }
.sub { color:var(--muted); margin:0 0 16px; }
.kpis { display:flex; gap:12px; flex-wrap:wrap; margin:16px 0; }
.kpi { background:var(--surface); border:1px solid var(--line); border-radius:10px; padding:10px 16px; min-width:120px; }
.kpi b { display:block; font-size:24px; } .kpi span { color:var(--muted); font-size:12px; }
.tbl { overflow-x:auto; background:var(--surface); border:1px solid var(--line); border-radius:10px; margin:6px 0 10px; }
table { border-collapse:collapse; width:100%; font-size:13px; font-variant-numeric:tabular-nums; }
th, td { padding:5px 10px; border-bottom:1px solid var(--line); text-align:left; vertical-align:top; }
th { color:var(--muted); font-weight:600; font-size:12px; background:var(--surface); position:sticky; top:0; }
tr:last-child td { border-bottom:0; }
.chip { display:inline-block; font-weight:700; font-size:11px; padding:2px 8px; border-radius:999px; letter-spacing:.04em; }
.PASS { color:var(--pass); background:var(--pass-bg); } .WARN { color:var(--warn); background:var(--warn-bg); }
.INFO { color:var(--ink2); background:var(--line); }
.FAIL { color:var(--fail); background:var(--fail-bg); }
.note { color:var(--ink2); margin:4px 0 8px; } .more { color:var(--muted); font-size:12px; margin:-4px 0 10px; }
.rules { background:var(--surface); border:1px solid var(--line); border-left:4px solid var(--muted); border-radius:8px;
  padding:8px 12px; margin:6px 0 10px; color:var(--ink2); }
.rules ul { margin:4px 0 0 18px; padding:0; }
a { color:inherit; }
"""


def table_html(df: pd.DataFrame) -> str:
    n = len(df)
    shown = df.head(MAX_ROWS).copy()
    for col in shown.columns:
        if shown[col].map(lambda v: isinstance(v, (list, np.ndarray))).any():
            shown[col] = shown[col].map(lambda v: ", ".join(map(str, v)) if isinstance(v, (list, np.ndarray)) else v)
        if pd.api.types.is_float_dtype(shown[col]):
            shown[col] = shown[col].map(lambda v: "" if pd.isna(v) else (f"{v:.0f}" if float(v).is_integer() else f"{v:.2f}"))
    out = '<div class="tbl">' + shown.to_html(index=False, escape=True, border=0, na_rep="") + "</div>"
    if n > MAX_ROWS:
        out += f'<p class="more">Showing the first {MAX_ROWS} of {n:,} rows.</p>'
    return out


def _page_head(title: str) -> str:
    return (f"<!doctype html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' "
            f"content='width=device-width, initial-scale=1'><title>{html.escape(title)}</title><style>{CSS}</style>"
            "</head><body><div class='wrap'>")


def _kpis(checks, extra: list[tuple]) -> str:
    counts = pd.Series([c.status for c in checks]).value_counts()
    return ("<div class='kpis'>" + "".join(f"<div class='kpi'><b>{counts.get(s, 0)}</b><span class='chip {s}'>{s}</span></div>"
                                          for s in STATUSES)
            + "".join(f"<div class='kpi'><b>{v}</b><span>{html.escape(k)}</span></div>" for k, v in extra) + "</div>")


def _summary_table(checks, href: str = "") -> str:
    e = html.escape
    rows = "".join(
        f'<tr><td>{e(c.id)}</td><td><a href="{e(href)}#c{e(c.id)}">{e(c.name)}</a></td>'
        f'<td><span class="chip {c.status}">{c.status}</span></td><td>{c.count:,}</td><td>{e(c.note)}</td></tr>'
        for c in checks)
    return ("<div class='tbl'><table><tr><th>#</th><th>Check</th><th>Status</th><th>Count</th><th>Note</th></tr>"
            + rows + "</table></div>")


def _sections(checks) -> list[str]:
    e = html.escape
    parts, section = [], None
    for c in checks:
        if c.section != section:
            section = c.section
            parts.append(f"<h2>{e(section)}</h2>")
        parts.append(f"<h3 id='c{e(c.id)}'>{e(c.id)}. {e(c.name)} <span class='chip {c.status}'>{c.status}</span></h3>")
        if c.rules:  # (f) the rule that made items INFO / accepted, in plain language, first
            parts.append("<div class='rules'><b>Why these items are INFO or accepted</b><ul>"
                         + "".join(f"<li>{e(r)}</li>" for r in c.rules) + "</ul></div>")
        parts.append(f"<p class='note'>{e(c.note)}</p>")
        for cap, df in c.tables:
            parts.append(f"<p class='note'><b>{e(cap)}</b> ({len(df):,} rows)</p>")
            parts.append(table_html(df) if len(df) else "<p class='more'>None.</p>")
    return parts


def render(checks, quarantine, D) -> str:
    """One season's report: every check in full."""
    e = html.escape
    parts = [_page_head(f"QA {D.season}"),
             f"<h1>Data QA report: {e(D.season_label)}</h1>",
             f"<p class='sub'>Read-only audit of the parsed WhoScored data for the {e(D.season)} season folder. Generated "
             f"{datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC. Audited set: {len(D.passing)} passing matches, "
             f"{len(D.ev):,} events. INFO = worth knowing but not a data problem; each INFO section starts with the "
             "rule that made it INFO. <a href='qa_report_all.html'>Back to all seasons</a>.</p>",
             _kpis(checks, [("passing matches", len(D.passing)), ("quarantined / error / duplicate", len(quarantine))]),
             "<h2>Summary</h2>", _summary_table(checks),
             "<h2 id='accepted'>Accepted (reviewed) items</h2>"
             f"<p class='note'>From {e(str(accepted_issues.PATH.relative_to(ROOT)))}: listed items count as INFO; only items "
             "not in the file make a check WARN. A stale item is in the file but no longer in this season's data (WARN "
             "until the file is updated).</p>",
             table_html(pd.DataFrame([{"check": c.id, "name": c.name, "accepted items": c.accepted,
                                       "stale": len(c.stale)} for c in checks if c.accepted or c.stale]))
             if any(c.accepted or c.stale for c in checks) else "<p class='note'>None.</p>",
             ("<p class='note'><b>Stale accepted items</b></p>" + table_html(pd.DataFrame(D.stale))) if D.stale else "",
             "<h2 id='q'>Quarantined, error and duplicate files</h2>"
             "<p class='note'>Excluded from every check below.</p>",
             table_html(quarantine) if len(quarantine) else "<p class='note'>None.</p>"]
    parts += _sections(checks)
    parts.append("</div></body></html>")
    return "\n".join(parts)


def render_combined(results, cross, DA, set_aside) -> str:
    """All seasons: one summary section per season (linking to its full report) + cross-season checks."""
    e = html.escape
    all_checks = [c for _, _, checks, _ in results for c in checks] + cross
    grid = pd.DataFrame([{"season": s, **{k: sum(c.status == k for c in checks) for k in STATUSES},
                          "passing": len(D.passing), "quarantined": int((D.manifest.status == "quarantine").sum()),
                          "error": int((D.manifest.status == "error").sum()),
                          "duplicate (set aside)": int((D.manifest.status == "duplicate").sum()),
                          "report": f"qa_report_{s}.html"} for s, D, checks, _ in results])
    parts = [_page_head("QA all seasons"),
             "<h1>Data QA report: all seasons</h1>",
             f"<p class='sub'>Generated {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC. One section per season (full detail in "
             "each season's own report), then checks across seasons. INFO = worth knowing but not a data problem.</p>",
             _kpis(all_checks, [("passing matches", len(DA.mt)), ("seasons", len(results))]),
             "<h2>Seasons</h2>", table_html(grid),
             "<p class='note'>Full reports: " + " · ".join(f"<a href='qa_report_{e(s)}.html'>{e(s)}</a>" for s, *_ in results) + "</p>",
             "<h2>Pages set aside (not in any season)</h2>",
             table_html(set_aside) if len(set_aside) else "<p class='note'>None.</p>"]
    for s, D, checks, _ in results:
        parts += [f"<h2 id='s{e(s)}'>Season {e(D.season_label)}</h2>", _summary_table(checks, f"qa_report_{s}.html")]
    parts += _sections(cross)
    parts.append("</div></body></html>")
    return "\n".join(parts)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--season", action="append", help="season folder, e.g. 2025-26 (repeatable); default: every season")
    ap.add_argument("--open", action="store_true")
    args = ap.parse_args()
    man = pd.read_csv(CLEAN / "manifest.csv")
    seasons = args.season or sorted(man.loc[man.status.isin(["pass", "quarantine"]), "season_folder"].dropna().unique())
    CHECKS.mkdir(parents=True, exist_ok=True)
    results, summary = [], []
    for s in seasons:
        D = Data(s)
        checks = [f(D) for f in SEASON_CHECKS]
        apply_rules(checks)
        quarantine = quarantine_section(D)
        (CHECKS / f"qa_report_{s}.html").write_text(render(checks, quarantine, D), encoding="utf-8")
        results.append((s, D, checks, quarantine))
        summary += [{"season": s, "check_id": c.id, "name": c.name, "status": c.status, "count": c.count, "note": c.note}
                    for c in checks]
        print(f"== {s}: " + ", ".join(f"{k} {sum(c.status == k for c in checks)}" for k in STATUSES))
        for c in checks:
            if c.status in ("WARN", "FAIL"):
                print(f"   {c.id:>3} {c.status} {c.count:>6}  {c.name}")
    target = CHECKS / f"qa_report_{seasons[0]}.html"
    if not args.season:  # every season: cross-season checks and the combined page
        DA = Data(None, load_raw=False)
        cross = [f(DA) for f in CROSS_CHECKS]
        apply_rules(cross)
        summary += [{"season": "all", "check_id": c.id, "name": c.name, "status": c.status, "count": c.count, "note": c.note}
                    for c in cross]
        set_aside = man[man.status.isin(["duplicate", "unreadable", "superseded"]) & man.source_file.str.contains("/_")][
            ["match_id", "season", "source_file", "status", "duplicate_of", "error"]].rename(columns={"error": "reason"})
        target = CHECKS / "qa_report_all.html"
        target.write_text(render_combined(results, cross, DA, set_aside), encoding="utf-8")
        print("== across seasons: " + ", ".join(f"{c.id} {c.status} ({c.count})" for c in cross))
    pd.DataFrame(summary, columns=["season", "check_id", "name", "status", "count", "note"]).to_csv(
        CHECKS / "qa_summary.csv", index=False)
    if args.open:
        webbrowser.open(target.as_uri())
    return 0


SEASON_CHECKS = [c1, c2, c3, c4, c5, c6, c7, c8, c9, c10, c11, c12, c13, c14, c15, c16, c17, c18, c19, c20, c21, c22,
                 c27, c28, c29, c30]
CROSS_CHECKS = [c23, c24, c25, c26, c31, c32]


if __name__ == "__main__":
    sys.exit(main())
