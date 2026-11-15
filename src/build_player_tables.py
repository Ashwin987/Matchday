"""Player tables from the passing matches of every season, rebuilt from scratch each run.

  python src/build_player_tables.py            build, verify, write data/checks/player_tables_report.csv
  python src/build_player_tables.py --season 2025-26

Outputs (every row carries the data version id from data_version.txt):
  data/clean/player_tables/{shots_all, own_goals_all, player_match, player_season, players}.parquet
  data/clean/season=<season>/player_tables/{shots, own_goals, player_match, player_season, players}.parquet
(in their own folder so they never overwrite data/clean/players.parquet written by build_tables.py).

Minutes use elapsed playing time, so first-half added time counts: the second half restarts at clock
45:00, so elapsed = clock time in the first half, and first-half length + (clock - 45) in the second.
A player is on from kick-off (starter) or his SubstitutionOn event, and off at his SubstitutionOff
event, a red card while on the pitch, or the final whistle (the second half's End event). A red card
shown after the final whistle still counts as a red card but costs no playing time.

Counts. The 11 metrics verified against every page (src/verify.py metric_masks) are used as they
are: shots, passes, tackles attempted, touches, interceptions, clearances, fouls committed, offsides,
dribbles attempted, aerials, aerials won. The others are defined from events and checked against the
page keys on a 20-match sample (not verified on every page):
  shots_on_target  Goal (not own goal) + SavedShot not tagged Blocked        page shotsOnTarget 99.0%
  key_passes       any event a shot (not an own goal) names in RelatedEventId page passesKey     99.8%
  passes_completed verified passes with outcome Successful                   page passesAccurate 100%
  tackles_won      Tackle events (a failed tackle is a Challenge)             page tackleSuccessful 100%
  dribbles_won     TakeOn with outcome Successful                            page dribblesWon   100%
  dispossessed     Dispossessed events                                        page dispossessed  100%
  assists          the player of the event named by RelatedEventId on a goal tagged Assisted
  crosses / long_balls / through_balls  Pass tagged Cross / Longball / Throughball
  blocks           BlockedPass + Save by an outfield player (a blocked shot)
  fouls_won        Foul with outcome Successful (the fouled player)
  ball_recoveries  BallRecovery; cards: Yellow; red = Red or SecondYellow
  thirds           by the event's start x in the team's own frame: defensive < 35 m <= middle < 70 m <= attacking
  defensive actions = tackles attempted + interceptions + clearances + blocks
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data_version import FILE as VERSION_FILE, read_recorded  # noqa: E402
from verify import STAT_KEY, metric_masks  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CLEAN = ROOT / "data" / "clean"
OUT = CLEAN / "player_tables"
REPORT = ROOT / "data" / "checks" / "player_tables_report.csv"
L, W = 105.0, 68.0
GOAL_C, POSTS = (L, W / 2), (W / 2 - 3.66, W / 2 + 3.66)
SHOT_TYPES = ["SavedShot", "MissedShots", "Goal", "ShotOnPost"]
SMALL_SAMPLE_MIN = 450
# QA report season totals (goals include own goals); checked in verification (v).
EXPECTED_GOALS = {"2024-25": (1115, 33), "2025-26": (1045, 40)}

# metric name in verify.py -> player_match column
VERIFIED = {"shots": "shots", "passes": "passes", "tackles attempted": "tackles_attempted", "touches": "touches",
            "interceptions": "interceptions", "clearances": "clearances", "fouls": "fouls_committed",
            "offsides": "offsides", "dribbles attempted": "dribbles_attempted", "aerial duels": "aerials",
            "aerial duels won": "aerials_won"}
COUNTS = ["shots", "shots_on_target", "goals", "non_penalty_goals", "penalty_goals", "own_goals", "assists",
          "key_passes", "passes", "passes_completed", "crosses", "long_balls", "through_balls",
          "tackles_attempted", "tackles_won", "interceptions", "clearances", "blocks", "aerials", "aerials_won",
          "aerials_lost", "dribbles_attempted", "dribbles_won", "fouls_committed", "fouls_won", "offsides",
          "touches", "dispossessed", "ball_recoveries", "yellow_cards", "red_cards",
          "passes_def_third", "passes_mid_third", "passes_att_third",
          "def_actions_def_third", "def_actions_mid_third", "def_actions_att_third"]


def data_version() -> str:
    v = read_recorded(VERSION_FILE).get("version")
    if not v:
        raise SystemExit(f"{VERSION_FILE} has no version id; run src/data_version.py first")
    return v


def qsets(ev: pd.DataFrame) -> pd.Series:
    return ev.qualifiers.map(lambda s: {q["type"] for q in json.loads(s)})


def qvalue(s: str, name: str):
    for q in json.loads(s):
        if q["type"] == name:
            return q.get("value")
    return None


# --------------------------------------------------------------------------- time
def clock(minute, second):
    return minute + (second.fillna(0) if isinstance(second, pd.Series) else (0 if pd.isna(second) else second)) / 60


def half_ends(ev: pd.DataFrame) -> pd.DataFrame:
    """Per match: first-half end (clock), second-half end (clock), elapsed match length."""
    e = ev[ev.type == "End"].assign(t=lambda d: clock(d.minute, d.second))
    h = e.pivot_table(index="match_id", columns="period", values="t", aggfunc="max")
    out = pd.DataFrame({"h1_end": h["FirstHalf"], "h2_end": h["SecondHalf"]})
    out["match_length"] = out.h1_end + (out.h2_end - 45)
    return out


def elapsed(period: pd.Series, t: pd.Series, h1_end: pd.Series) -> pd.Series:
    """Elapsed playing minutes for a clock time in a period (first-half added time included)."""
    first = np.minimum(t, h1_end)
    second = h1_end + (t - 45).clip(lower=0)
    return pd.Series(np.where(period == "FirstHalf", first, second), index=t.index)


def card_kinds(ev: pd.DataFrame, q: pd.Series) -> pd.Series:
    return pd.Series(np.select([q.map(lambda s: "SecondYellow" in s), q.map(lambda s: "Red" in s),
                                q.map(lambda s: "Yellow" in s)], ["SecondYellow", "Red", "Yellow"], "Other"),
                     index=ev.index)


def minutes_table(lu: pd.DataFrame, ev: pd.DataFrame, q: pd.Series | None = None) -> pd.DataFrame:
    """One row per lineup player: started, on/off clock minutes, elapsed minutes, why they went off."""
    q = qsets(ev) if q is None else q
    ends = half_ends(ev)
    base = lu[["match_id", "team_id", "team", "player_id", "player_name", "is_starter", "position"]].copy()
    base = base.join(ends, on="match_id")

    def event_time(kind):
        s = ev[ev.type == kind][["match_id", "player_id", "period", "minute", "second"]]
        s = s.join(ends.h1_end, on="match_id")
        s["el"] = elapsed(s.period, clock(s.minute, s.second), s.h1_end)
        return s.drop_duplicates(["match_id", "player_id"]).set_index(["match_id", "player_id"])

    on, off = event_time("SubstitutionOn"), event_time("SubstitutionOff")
    key = pd.MultiIndex.from_frame(base[["match_id", "player_id"]])
    base["sub_on_el"] = on.el.reindex(key).to_numpy()
    base["sub_on_clock"] = on.minute.reindex(key).to_numpy()
    base["sub_off_el"] = off.el.reindex(key).to_numpy()
    base["sub_off_clock"] = off.minute.reindex(key).to_numpy()
    base["on_el"] = np.where(base.is_starter, 0.0, base.sub_on_el)
    played = base.is_starter | base.sub_on_el.notna()
    # Red cards while on the pitch end a player's match.
    cards = ev[ev.type == "Card"].assign(kind=card_kinds(ev[ev.type == "Card"], q[ev.type == "Card"]))
    reds = cards[cards.kind.isin(["Red", "SecondYellow"]) & cards.player_id.notna()].join(ends.h1_end, on="match_id")
    reds = reds.assign(el=elapsed(reds.period, clock(reds.minute, reds.second), reds.h1_end))
    reds = reds.drop_duplicates(["match_id", "player_id"]).set_index(["match_id", "player_id"])
    base["red_el"] = reds.el.reindex(key).to_numpy()
    base["red_clock"] = reds.minute.reindex(key).to_numpy()
    on_pitch_red = (played & base.red_el.notna() & (base.red_el >= base.on_el)
                    & (base.sub_off_el.isna() | (base.red_el <= base.sub_off_el)))
    # A red card shown after the final whistle costs no playing time: the player played to full time.
    after_whistle = on_pitch_red & (base.red_el >= base.match_length)
    on_pitch_red = on_pitch_red & ~after_whistle
    off_el = np.where(on_pitch_red, base.red_el, np.where(base.sub_off_el.notna(), base.sub_off_el, base.match_length))
    base["off_reason"] = np.where(~played, "did not play", np.where(on_pitch_red, "red card",
                                  np.where(base.sub_off_el.notna(), "substituted",
                                           np.where(after_whistle, "full time (red card after the whistle)",
                                                    "full time"))))
    base["minutes"] = np.where(played, np.round(off_el - base.on_el, 2), 0.0)
    base["started"] = base.is_starter.astype(bool)
    base["played"] = played.astype(bool)
    base["minute_on"] = np.where(base.is_starter, 0, base.sub_on_clock)
    base["minute_off"] = np.where(~played, np.nan, np.where(on_pitch_red, base.red_clock, np.where(
        base.sub_off_el.notna(), base.sub_off_clock, np.floor(base.h2_end))))
    base["sent_off"] = (on_pitch_red | after_whistle).astype(bool)
    base["red_lost_minutes"] = np.where(on_pitch_red, np.round(base.match_length - base.red_el, 2), 0.0)
    return base


# --------------------------------------------------------------------------- counts
def event_masks(ev: pd.DataFrame, q: pd.Series, gk_ids: set) -> dict[str, pd.Series]:
    mk = metric_masks(ev)
    own = ev.is_own_goal.astype(bool)
    goal = (ev.type == "Goal") & ~own
    pen = q.map(lambda s: "Penalty" in s)
    passes = mk["passes"]
    blocks = (ev.type == "BlockedPass") | ((ev.type == "Save") & ~ev.player_id.isin(gk_ids))
    defa = mk["tackles attempted"] | mk["interceptions"] | mk["clearances"] | blocks
    third = pd.cut(ev.x_m, [-np.inf, 35, 70, np.inf], right=False, labels=["def", "mid", "att"])
    kinds = card_kinds(ev, q)
    m = {
        "shots": mk["shots"],
        "shots_on_target": goal | ((ev.type == "SavedShot") & ~q.map(lambda s: "Blocked" in s)),
        "goals": goal, "penalty_goals": goal & pen, "non_penalty_goals": goal & ~pen, "own_goals": mk["own_goals"],
        "passes": passes, "passes_completed": passes & (ev.outcome == "Successful"),
        "crosses": (ev.type == "Pass") & q.map(lambda s: "Cross" in s),
        "long_balls": (ev.type == "Pass") & q.map(lambda s: "Longball" in s),
        "through_balls": (ev.type == "Pass") & q.map(lambda s: "Throughball" in s),
        "tackles_attempted": mk["tackles attempted"], "tackles_won": ev.type == "Tackle",
        "interceptions": mk["interceptions"], "clearances": mk["clearances"], "blocks": blocks,
        "aerials": mk["aerial duels"], "aerials_won": mk["aerial duels won"],
        "aerials_lost": mk["aerial duels"] & ~mk["aerial duels won"],
        "dribbles_attempted": mk["dribbles attempted"], "dribbles_won": (ev.type == "TakeOn") & (ev.outcome == "Successful"),
        "fouls_committed": mk["fouls"], "fouls_won": (ev.type == "Foul") & (ev.outcome == "Successful"),
        "offsides": mk["offsides"], "touches": mk["touches"], "dispossessed": ev.type == "Dispossessed",
        "ball_recoveries": ev.type == "BallRecovery",
        "yellow_cards": (ev.type == "Card") & (kinds == "Yellow"),
        "red_cards": (ev.type == "Card") & kinds.isin(["Red", "SecondYellow"]),
    }
    for t in ("def", "mid", "att"):
        m[f"passes_{t}_third"] = passes & (third == t)
        m[f"def_actions_{t}_third"] = defa & (third == t)
    return m


def related_events(ev: pd.DataFrame, rows: pd.Series) -> pd.DataFrame:
    """For the given events (e.g. shots), the event named by RelatedEventId (same match and team)."""
    src = ev[rows]
    rel = pd.to_numeric(src.qualifiers.map(lambda s: qvalue(s, "RelatedEventId")), errors="coerce")
    keys = pd.DataFrame({"src_uid": src.event_uid.values, "match_id": src.match_id.values,
                         "team_id": src.team_id.values, "team_event_id": rel.values}).dropna(subset=["team_event_id"])
    keys["team_event_id"] = keys.team_event_id.astype(ev.team_event_id.dtype)
    return keys.merge(ev[["match_id", "team_id", "team_event_id", "event_uid", "player_id", "type"]],
                      on=["match_id", "team_id", "team_event_id"], how="inner")


# --------------------------------------------------------------------------- tables
def build_shots(ev: pd.DataFrame, q: pd.Series, version: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    own = ev.is_own_goal.astype(bool)
    is_shot = ev.type.isin(SHOT_TYPES) & ~own
    sh = ev[is_shot].copy()
    qs = q[sh.index]
    rel = related_events(ev, is_shot).set_index("src_uid")
    assisted = qs.map(lambda s: "Assisted" in s)
    blocked = qs.map(lambda s: "Blocked" in s)
    outcome = np.select([sh.type == "Goal", (sh.type == "SavedShot") & blocked, sh.type == "SavedShot",
                         sh.type == "ShotOnPost", sh.type == "MissedShots"],
                        ["goal", "blocked", "saved", "post", "off target"], "other")
    on_target = np.isin(outcome, ["goal", "saved"])

    def pick(s, options, default):
        for name, label in options:
            if name in s:
                return label
        return default

    body = qs.map(lambda s: pick(s, [("Head", "head"), ("RightFoot", "right foot"), ("LeftFoot", "left foot"),
                                     ("OtherBodyPart", "other")], "unknown"))
    situation = qs.map(lambda s: pick(s, [("Penalty", "penalty"), ("DirectFreekick", "free kick"),
                                          ("FromCorner", "corner"), ("SetPiece", "set piece"),
                                          ("ThrowinSetPiece", "set piece"), ("FastBreak", "counter")], "open play"))
    dx, dy = GOAL_C[0] - sh.x_m, GOAL_C[1] - sh.y_m
    a1 = np.arctan2(POSTS[0] - sh.y_m, L - sh.x_m)
    a2 = np.arctan2(POSTS[1] - sh.y_m, L - sh.x_m)
    out = pd.DataFrame({
        "data_version": version, "season": sh.season.values, "match_id": sh.match_id.values,
        "event_uid": sh.event_uid.values, "player_id": sh.player_id.astype("Int64").values,
        "player_name": sh.player_name.values, "team_id": sh.team_id.values, "team": sh.team.values,
        "period": sh.period.values, "minute": sh.minute.values, "second": sh.second.values,
        "x": sh.x_m.round(2).values, "y": sh.y_m.round(2).values,
        "distance_m": np.hypot(dx, dy).round(2).values,
        "angle_deg": np.degrees(np.abs(a2 - a1)).round(2).values,   # angle the goal mouth subtends
        "body_part": body.values, "situation": situation.values,
        "big_chance": qs.map(lambda s: "BigChance" in s).values, "assisted": assisted.values,
        "assist_event_type": sh.event_uid.map(rel.type).where(assisted.values).values,
        "assist_player_id": sh.event_uid.map(rel.player_id).where(assisted.values).astype("Int64").values,
        "outcome": outcome, "on_target": on_target,
        "goal_mouth_y": np.where(on_target, sh.goal_mouth_y, np.nan),
        "goal_mouth_z": np.where(on_target, sh.goal_mouth_z, np.nan),
        "dq_flags": sh.dq_flags.map(lambda f: ";".join(sorted(f))).values,
    })
    og = ev[(ev.type == "Goal") & own]
    own_goals = pd.DataFrame({
        "data_version": version, "season": og.season.values, "match_id": og.match_id.values,
        "event_uid": og.event_uid.values, "player_id": og.player_id.astype("Int64").values,
        "player_name": og.player_name.values, "team_id": og.team_id.values, "team": og.team.values,
        "period": og.period.values, "minute": og.minute.values, "second": og.second.values})
    return (out.sort_values(["season", "match_id", "event_uid"]).reset_index(drop=True),
            own_goals.sort_values(["season", "match_id", "event_uid"]).reset_index(drop=True))


def formation_slots(fm: pd.DataFrame, ev: pd.DataFrame, q: pd.Series) -> pd.Series:
    """Formation slot per (match, player): starters from the first formation, subs from FormationSlot."""
    rows = {}
    first = fm.sort_values("seq").drop_duplicates(["match_id", "team_id"])
    for r in first.itertuples():
        ids = r.player_ids if not isinstance(r.player_ids, str) else json.loads(r.player_ids)
        for i, pid in enumerate(list(ids)[:11], 1):
            rows[(r.match_id, int(pid))] = i
    son = ev[ev.type == "SubstitutionOn"]
    for mid, pid, s in zip(son.match_id, son.player_id, son.qualifiers):
        v = qvalue(s, "FormationSlot")
        if v is not None and pd.notna(pid):
            rows[(mid, int(pid))] = int(v)
    return pd.Series(rows, dtype="Int64")


def build_player_match(ev, lu, fm, mt, q, version) -> pd.DataFrame:
    mins = minutes_table(lu, ev, q)
    gk = set(lu[lu.position == "GK"].player_id)
    masks = event_masks(ev, q, gk)
    has_player = ev.player_id.notna()
    keys = ev.loc[has_player, ["match_id", "player_id"]]
    counts = pd.DataFrame({c: masks[c][has_player].astype(int) for c in COUNTS if c in masks}, index=keys.index)
    counts = pd.concat([keys, counts], axis=1).groupby(["match_id", "player_id"]).sum()
    # assists and key passes: credited to the player of the related event
    goal_rows = (ev.type == "Goal") & ~ev.is_own_goal.astype(bool) & qsets(ev).map(lambda s: "Assisted" in s)
    a = related_events(ev, goal_rows).groupby(["match_id", "player_id"]).size().rename("assists")
    kp = related_events(ev, ev.type.isin(SHOT_TYPES) & ~ev.is_own_goal.astype(bool)).drop_duplicates("event_uid")
    kp = kp.groupby(["match_id", "player_id"]).size().rename("key_passes")
    pm = mins.set_index(["match_id", "player_id"])
    pm = pm.join(counts, how="left").join(a, how="left").join(kp, how="left")
    # keep players who played or appear in the events (e.g. a booked substitute who never came on)
    pm = pm[pm.played | pm.index.isin(counts.index)]
    for c in COUNTS:
        pm[c] = pm[c].fillna(0).astype(int)
    # position: starters keep their lineup position; a sub takes the position of the player he replaced
    rep = lu.set_index(["match_id", "player_id"])
    repl = rep.replaced_player_id.reindex(pm.index)
    pos_of = rep.position
    sub_pos = [pos_of.get((mid, int(r)), None) if pd.notna(r) else None for (mid, _), r in zip(pm.index, repl)]
    pm["position"] = np.where(pm.started, pm.position, pd.Series(sub_pos, index=pm.index).fillna("Sub"))
    slots = formation_slots(fm, ev, q)
    pm["formation_slot"] = pd.array([slots.get(k, pd.NA) for k in pm.index], dtype="Int64")
    form = fm.sort_values("seq").drop_duplicates(["match_id", "team_id"]).set_index(["match_id", "team_id"]).formation
    pm = pm.reset_index()
    pm["formation"] = [form.get((m, t)) for m, t in zip(pm.match_id, pm.team_id)]
    dates = mt.set_index("match_id")
    pm["date"] = pm.match_id.map(pd.to_datetime(dates.start_date).dt.strftime("%Y-%m-%d"))
    pm["season"] = pm.match_id.map(dates.season)
    pm["data_version"] = version
    cols = (["data_version", "season", "match_id", "date", "player_id", "player_name", "team_id", "team", "started",
             "played", "minute_on", "minute_off", "off_reason", "sent_off", "minutes", "match_length",
             "red_lost_minutes", "position", "formation", "formation_slot"] + COUNTS)
    pm["player_id"] = pm.player_id.astype("int64")
    pm["minute_on"] = pm.minute_on.astype("Int64")
    pm["minute_off"] = pd.array(pm.minute_off, dtype="Int64")
    pm["match_length"] = pm.match_length.round(2)
    return pm[cols].sort_values(["season", "match_id", "team_id", "player_id"]).reset_index(drop=True)


def build_player_season(pm: pd.DataFrame, version: str) -> pd.DataFrame:
    agg = {"matches": ("played", "sum"), "starts": ("started", "sum"), "minutes": ("minutes", "sum"),
           "player_name": ("player_name", "last"), **{c: (c, "sum") for c in COUNTS}}
    pm = pm.sort_values(["date", "match_id"])
    per_team = pm.groupby(["season", "player_id", "team_id", "team"], as_index=False).agg(**agg)
    n_teams = per_team.groupby(["season", "player_id"]).team_id.transform("nunique")
    per_team["n_teams"] = n_teams
    movers = per_team[per_team.n_teams > 1]
    all_rows = (pm[pm.set_index(["season", "player_id"]).index.isin(movers.set_index(["season", "player_id"]).index)]
                .groupby(["season", "player_id"], as_index=False).agg(**agg))
    all_rows["team_id"], all_rows["team"] = pd.NA, "ALL"
    all_rows["n_teams"] = all_rows.set_index(["season", "player_id"]).index.map(
        movers.groupby(["season", "player_id"]).team_id.nunique()).values
    ps = pd.concat([per_team, all_rows], ignore_index=True)
    ps["team_id"] = ps.team_id.astype("Int64")
    ps["minutes"] = ps.minutes.round(2)
    for c in COUNTS:
        ps[f"{c}_p90"] = np.where(ps.minutes > 0, (ps[c] / ps.minutes * 90).round(4), np.nan)
    ps["small_sample"] = ps.minutes < SMALL_SAMPLE_MIN
    ps["data_version"] = version
    ps["is_all_row"] = ps.team == "ALL"
    cols = (["data_version", "season", "player_id", "player_name", "team_id", "team", "is_all_row", "n_teams",
             "matches", "starts", "minutes", "small_sample"] + COUNTS + [f"{c}_p90" for c in COUNTS])
    return ps[cols].sort_values(["season", "player_id", "is_all_row", "team"]).reset_index(drop=True)


def build_players(pm: pd.DataFrame, version: str) -> pd.DataFrame:
    pm = pm.sort_values(["date", "match_id"])
    current = pm.groupby("player_id").player_name.last()
    p = (pm.groupby(["player_id", "season", "team_id", "team"], as_index=False)
           .agg(first_match=("date", "min"), last_match=("date", "max"), matches=("played", "sum")))
    p.insert(1, "current_name", p.player_id.map(current))
    p.insert(0, "data_version", version)
    return p.sort_values(["player_id", "first_match", "team"]).reset_index(drop=True)


# --------------------------------------------------------------------------- inputs
def load_season(season: str, match_ids: set | None = None):
    src = CLEAN / f"season={season}"
    man = pd.read_csv(CLEAN / "manifest.csv")
    passing = set(man[(man.season_folder == season) & (man.status == "pass")].match_id.astype(int))
    if match_ids is not None:
        passing &= set(match_ids)
    tabs = {}
    for n in ("events", "lineups", "formations", "matches"):
        df = pd.read_parquet(src / f"{n}.parquet")
        tabs[n] = df[df.match_id.isin(passing)].reset_index(drop=True)
    tabs["events"]["season"] = season
    tabs["matches"]["season"] = season
    return tabs


def seasons_available() -> list[str]:
    man = pd.read_csv(CLEAN / "manifest.csv")
    return sorted(man[man.status == "pass"].season_folder.dropna().unique())


def build(seasons: list[str] | None = None, out: Path = OUT, match_ids: set | None = None,
          version: str | None = None) -> dict[str, pd.DataFrame]:
    version = version or data_version()
    seasons = seasons or seasons_available()
    parts = {k: [] for k in ("shots", "own_goals", "player_match", "player_season", "players")}
    for s in seasons:
        t = load_season(s, match_ids)
        ev = t["events"]
        q = qsets(ev)
        shots, og = build_shots(ev, q, version)
        pm = build_player_match(ev, t["lineups"], t["formations"], t["matches"], q, version)
        ps = build_player_season(pm, version)
        pl = build_players(pm, version)
        sdir = out.parent / f"season={s}" / "player_tables" if out == OUT else out / f"season={s}"
        sdir.mkdir(parents=True, exist_ok=True)
        for name, df in (("shots", shots), ("own_goals", og), ("player_match", pm), ("player_season", ps),
                         ("players", pl)):
            df.to_parquet(sdir / f"{name}.parquet", index=False)
            parts[name].append(df)
    out.mkdir(parents=True, exist_ok=True)
    tables = {k: pd.concat(v, ignore_index=True) for k, v in parts.items()}
    # players across all seasons: current name from the latest match overall
    allpm = tables["player_match"]
    tables["players"] = build_players(allpm, version)
    names = {"shots": "shots_all", "own_goals": "own_goals_all", "player_match": "player_match",
             "player_season": "player_season", "players": "players"}
    for k, df in tables.items():
        df.to_parquet(out / f"{names[k]}.parquet", index=False)
    return tables


# --------------------------------------------------------------------------- verification
def verify(tables: dict[str, pd.DataFrame], version: str) -> pd.DataFrame:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from qa_report import _top, assists as qa_assists, goal_scorers  # the QA report's own logic

    pm, ps, og = tables["player_match"], tables["player_season"], tables["own_goals"]
    man = pd.read_csv(CLEAN / "manifest.csv")
    man = man[(man.status == "pass") & man.match_id.isin(pm.match_id.unique())]
    rows = []

    def add(check, season, item, expected, actual, detail=""):
        rows.append({"data_version": version, "check": check, "season": season, "item": item,
                     "expected": expected, "actual": actual, "ok": bool(expected == actual), "detail": detail})

    # (i) player_match vs the page's own player stats, and (ii) summed players vs the page's team totals
    ver = pd.concat([pd.read_csv(ROOT / r.output_dir / "verification.csv").assign(match_id=int(r.match_id),
                                                                                   season=r.season_folder)
                     for r in man.itertuples()], ignore_index=True)
    pl = ver[ver.level == "player"].copy()
    pl["player_id"] = pl.player_id.astype("int64")
    long = pm.melt(id_vars=["match_id", "player_id"], value_vars=list(VERIFIED.values()), var_name="col", value_name="ours")
    inv = {v: k for k, v in VERIFIED.items()}
    long["metric"] = long.col.map(inv)
    j = pl.merge(long, on=["match_id", "player_id", "metric"], how="left")
    j["ours"] = j.ours.fillna(0).astype(int)   # a page player with no row here did not play and has no events
    j["page"] = j.page.astype(int)
    for (s, metric), g in j.groupby(["season", "metric"]):
        bad = g[g.ours != g.page]
        add("i player_match = page player stats", s, metric, len(g), len(g) - len(bad),
            "; ".join(f"{r.match_id}/{r.player_id}: ours {r.ours} page {r.page}" for r in bad.head(5).itertuples()))
    # events by players not on the page's player list
    extra = long.merge(pl[["match_id", "player_id"]].drop_duplicates(), how="left", indicator=True,
                       on=["match_id", "player_id"])
    extra = extra[(extra._merge == "left_only") & (extra.ours > 0)]
    add("i player_match = page player stats", "all", "players with verified counts but not on the page", 0, len(extra))
    # The page's team total also counts events the source gives no player (e.g. an unattributed foul
    # won is a touch): summed players + the team's events without a player must equal the page exactly.
    team = ver[ver.level == "team"]
    sums = pm.groupby(["match_id", "team"])[list(VERIFIED.values())].sum()
    unatt = {}
    for s in sorted(pm.season.unique()):
        ev = load_season(s, set(pm[pm.season == s].match_id))["events"]
        mk = metric_masks(ev)
        nop = ev.player_id.isna()
        for metric in VERIFIED:
            for (m, t), n in ev[mk[metric] & nop].groupby(["match_id", "team"]).size().items():
                unatt[(m, t, metric)] = int(n)
    for (s, metric), g in team.groupby(["season", "metric"]):
        ours = [int(sums.loc[(m, t), VERIFIED[metric]]) if (m, t) in sums.index else 0 for m, t in zip(g.match_id, g.team)]
        un = [unatt.get((m, t, metric), 0) for m, t in zip(g.match_id, g.team)]
        bad = [(m, t, o, u, p) for m, t, o, u, p in zip(g.match_id, g.team, ours, un, g.page) if o + u != p]
        add("ii summed players (+ team events without a player) = page team totals", s, metric, len(g), len(g) - len(bad),
            f"team events without a player: {sum(un)} in {sum(1 for u in un if u)} team-matches"
            + ("; " + "; ".join(f"{m} {t}: players {o} + {u} vs team {p}" for m, t, o, u, p in bad[:5]) if bad else ""))
    # (iii) season rows = sum of match rows; per-team rows add up to the ALL row
    num = ["matches", "starts", "minutes"] + COUNTS
    pm2 = pm.assign(matches=pm.played.astype(int), starts=pm.started.astype(int))
    by_team = pm2.groupby(["season", "player_id", "team_id"])[num].sum()
    team_rows = ps[~ps.is_all_row].astype({"team_id": "int64"}).set_index(["season", "player_id", "team_id"])[num]
    diff = (team_rows.reindex(by_team.index) - by_team).abs()
    bad = diff[(diff > 0.011).any(axis=1)]
    for s in sorted(ps.season.unique()):
        add("iii season rows = sum of match rows", s, "player-team rows", int((by_team.reset_index().season == s).sum()),
            int((by_team.reset_index().season == s).sum()) - int((bad.reset_index().season == s).sum()))
    allr = ps[ps.is_all_row].set_index(["season", "player_id"])[num]
    tsum = ps[~ps.is_all_row & (ps.n_teams > 1)].groupby(["season", "player_id"])[num].sum()
    d2 = (allr.reindex(tsum.index) - tsum).abs()
    bad2 = d2[(d2 > 0.011).any(axis=1)]
    for s in sorted(ps.season.unique()):
        n = int((tsum.reset_index().season == s).sum())
        add("iii team rows add up to ALL", s, "mid-season movers", n, n - int((bad2.reset_index().season == s).sum()))
    # (iv) team minutes = 11 x match length - red-card minutes, within 2 minutes
    tm = pm.groupby(["season", "match_id", "team"]).agg(minutes=("minutes", "sum"), length=("match_length", "first"),
                                                        lost=("red_lost_minutes", "sum")).reset_index()
    tm["expected"] = 11 * tm.length - tm.lost
    tm["diff"] = tm.minutes - tm.expected
    for s, g in tm.groupby("season"):
        bad = g[g["diff"].abs() > 2]
        add("iv team minutes = 11 x length - red-card minutes (+-2)", s, "team-matches", len(g), len(g) - len(bad),
            f"max |difference| {g['diff'].abs().max():.2f} min; "
            + "; ".join(f"{r.match_id} {r.team}: {r.minutes:.1f} vs {r.expected:.1f}" for r in bad.head(5).itertuples()))
    # (v) goals / assists vs the season totals, top 10 scorers vs the QA report's list
    for s in sorted(ps.season.unique()):
        t = load_season(s, set(pm[pm.season == s].match_id))
        ev, mt = t["events"], t["matches"]
        header = int(mt.home_score.sum() + mt.away_score.sum())
        goals = int(ps[(ps.season == s) & ~ps.is_all_row].goals.sum())
        ogs = int((og.season == s).sum())
        add("v goals = season total", s, "player goals + own goals vs sum of match scores", header, goals + ogs,
            f"{goals} + {ogs} own goals")
        if s in EXPECTED_GOALS:
            add("v goals = QA report total", s, "goals incl. own goals / own goals", EXPECTED_GOALS[s],
                (goals + ogs, ogs))
        a, unresolved = qa_assists(ev)
        add("v assists = QA report", s, "assists", len(a), int(ps[(ps.season == s) & ~ps.is_all_row].assists.sum()),
            f"QA report: {unresolved} unresolved")
        qa_top = _top(goal_scorers(ev), "goals")
        mine = (ps[(ps.season == s) & ~ps.is_all_row].groupby("player_id").goals.sum().reset_index()
                  .sort_values(["goals", "player_id"], ascending=[False, True]))
        cut = mine.goals.iloc[min(10, len(mine)) - 1] if len(mine) else 0
        mine = mine[mine.goals >= cut]
        add("v top 10 scorers = QA report", s, "player_id: goals",
            sorted(zip(qa_top.player_id.astype(int), qa_top.goals.astype(int))),
            sorted(zip(mine.player_id.astype(int), mine.goals.astype(int))))
    rep = pd.DataFrame(rows)
    rep["expected"], rep["actual"] = rep.expected.astype(str), rep.actual.astype(str)
    return rep


def minute_anomalies(pm: pd.DataFrame) -> pd.DataFrame:
    """Player-matches whose minutes look wrong."""
    on_ball = pm[COUNTS].drop(columns=["yellow_cards", "red_cards"]).sum(axis=1)
    checks = {
        "negative minutes": pm.minutes < 0,
        "more than the match length": pm.minutes > pm.match_length + 0.01,
        "on-ball events but 0 minutes": (pm.minutes == 0) & (on_ball > 0),
        "played but under 1 minute": pm.played & (pm.minutes < 1),
    }
    out = [pm[m].assign(problem=k) for k, m in checks.items() if m.any()]
    cols = ["season", "match_id", "player_id", "player_name", "team", "started", "minute_on", "minute_off",
            "off_reason", "minutes", "match_length", "problem"]
    return pd.concat(out)[cols] if out else pd.DataFrame(columns=cols)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--season", action="append")
    args = ap.parse_args()
    version = data_version()
    tables = build(args.season, version=version)
    for k, df in tables.items():
        print(f"{k}: {len(df):,} rows " + ", ".join(f"{s} {n:,}" for s, n in df.season.value_counts().sort_index().items()))
    rep = verify(tables, version)
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    rep.to_csv(REPORT, index=False)
    bad = rep[~rep.ok]
    print(f"verification: {len(rep) - len(bad)} of {len(rep)} checks pass -> {REPORT.relative_to(ROOT)}")
    for r in bad.itertuples():
        print(f"  FAIL [{r.check}] {r.season} {r.item}: expected {r.expected}, got {r.actual}. {r.detail}")
    return 1 if len(bad) else 0


if __name__ == "__main__":
    sys.exit(main())
