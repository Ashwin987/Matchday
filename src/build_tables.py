"""Combine per-match outputs of PASSING matches (per manifest.csv) into combined tables.

Writes both:
  data/clean/{events,lineups,formations,matches}_all.parquet, players.parquet, teams.parquet
      all seasons together, each with season and competition columns;
  data/clean/season=<YYYY-YY>/{events,lineups,formations,matches,players,teams}.parquet
      one folder per season.
Quarantined, duplicate, unreadable and errored pages are excluded.
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from extract import ROOT  # noqa: E402
from parse import CLEAN  # noqa: E402

TABLES = {"events": "events_all", "lineups": "lineups_all",
          "formations": "formations_all", "match": "matches_all"}
SEASON_NAMES = {"events_all": "events", "lineups_all": "lineups", "formations_all": "formations",
                "matches_all": "matches", "players": "players", "teams": "teams"}


def _abs(s: str) -> Path:
    p = Path(s)
    return p if p.is_absolute() else ROOT / p


def combine(dirs: list[Path]) -> dict[str, pd.DataFrame]:
    out = {}
    for src, dst in TABLES.items():
        parts = [pd.read_parquet(d / f"{src}.parquet") for d in dirs]
        out[dst] = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()

    lu, mt = out["lineups_all"], out["matches_all"]
    # Season and competition on every table so analyses can filter (older seasons are kept).
    if not mt.empty:
        tag = mt[["match_id", "competition", "season"]]
        for name in ("events_all", "lineups_all", "formations_all"):
            if not out[name].empty:
                out[name] = out[name].merge(tag, on="match_id", how="left")
        lu = out["lineups_all"]
    if not lu.empty:
        # One row per (player, team); name from the latest match.
        lu = lu.merge(mt[["match_id", "start_time"]], on="match_id", how="left")
        out["players"] = (lu.sort_values("start_time")
                            .groupby(["player_id", "team_id"], as_index=False)
                            .agg(player_name=("player_name", "last"), team=("team", "last"),
                                 n_matches=("match_id", "nunique"))
                            [["player_id", "player_name", "team_id", "team", "n_matches"]])
        teams = pd.concat([mt[["home_team_id", "home_team"]].set_axis(["team_id", "team"], axis=1),
                           mt[["away_team_id", "away_team"]].set_axis(["team_id", "team"], axis=1)])
        out["teams"] = (teams.groupby("team_id", as_index=False)
                             .agg(team=("team", "last"), n_matches=("team", "size")))
        # Own goals (information only; no page key to verify against), credited to the
        # player/team who put the ball in their own net.
        og = out["events_all"]
        og = og[og.is_own_goal] if "is_own_goal" in og else og.iloc[0:0]
        p_og = og.groupby(["player_id", "team_id"]).size().rename("own_goals")
        out["players"] = out["players"].join(p_og, on=["player_id", "team_id"])
        out["players"]["own_goals"] = out["players"]["own_goals"].fillna(0).astype(int)
        t_og = og.groupby("team_id").size().rename("own_goals")
        out["teams"] = out["teams"].join(t_og, on="team_id")
        out["teams"]["own_goals"] = out["teams"]["own_goals"].fillna(0).astype(int)
    else:
        out["players"] = out["teams"] = pd.DataFrame()
    return out


def build(clean: Path = CLEAN) -> dict[str, pd.DataFrame]:
    manifest = pd.read_csv(clean / "manifest.csv", dtype={"match_id": "Int64"})
    passing = manifest[(manifest.status == "pass") & manifest.output_dir.notna()]
    out = combine([_abs(d) for d in passing.output_dir])
    for name, df in out.items():
        df.to_parquet(clean / f"{name}.parquet", index=False)
    for sfolder, g in passing.groupby("season_folder"):
        sdir = clean / f"season={sfolder}"
        sdir.mkdir(parents=True, exist_ok=True)
        for name, df in combine([_abs(d) for d in g.output_dir]).items():
            df.to_parquet(sdir / f"{SEASON_NAMES[name]}.parquet", index=False)
    return out


def main() -> None:
    for name, df in build().items():
        print(f"{name}.parquet: {len(df)} rows")
    for d in sorted(CLEAN.glob("season=*")):
        print(f"{d.name}: {len(pd.read_parquet(d / 'matches.parquet'))} matches, "
              f"{len(pd.read_parquet(d / 'events.parquet')):,} events")


if __name__ == "__main__":
    main()
