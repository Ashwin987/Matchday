"""Reviewed QA items that are accepted as known source limitations.

data/checks/accepted_issues.csv, one row per item:
  check_ids  QA check numbers the item belongs to, ';'-separated (e.g. "7;15;21")
  key        stable key: event_uid for events, "match_id|team" for team-match items,
             "match_id" for match items, "match_id|team|metric" for check 10 outliers
  item       human-readable description (not used for matching)
  reason     why it is accepted
In the QA report an accepted item counts as INFO; only items not in the file make a
check WARN. An accepted key that no longer appears in the data is reported as stale.

`python src/accepted_issues.py --seed` writes the initial reviewed list from the
current data. It refuses to overwrite an existing file (the file is the review record).
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PATH = ROOT / "data" / "checks" / "accepted_issues.csv"
COLUMNS = ["check_ids", "key", "item", "reason"]


def load(path: Path = PATH) -> dict[str, dict[str, str]]:
    """{check_id: {key: reason}}; empty if the file does not exist."""
    if not path.exists():
        return {}
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    out: dict[str, dict[str, str]] = {}
    for r in df.itertuples():
        for cid in str(r.check_ids).split(";"):
            if cid.strip():
                out.setdefault(cid.strip(), {})[r.key] = r.reason
    return out


def seed_rows() -> pd.DataFrame:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from qa_report import Data, team_metric_outliers

    D = Data()
    ev = D.ev
    rows = [
        {"check_ids": "6", "key": "1983594|Hull", "item": D.label[1983594] + ", Hull: 6 substitutions",
         "reason": "6 substitutions; the source has no concussion-substitute marker"},
        {"check_ids": "6", "key": "1983600|Leeds", "item": D.label[1983600] + ", Leeds: 6 substitutions",
         "reason": "6 substitutions; the source has no concussion-substitute marker"},
        {"check_ids": "9", "key": "1983567", "item": D.label[1983567] + ": low event count",
         "reason": "reviewed: genuinely low event count, no parsing problem"},
    ]
    for r in ev[ev.card_player_source == "unknown"].itertuples():
        sec = "" if pd.isna(r.second) else f"{int(r.second):02d}"
        rows.append({"check_ids": "7;15;21", "key": r.event_uid,
                     "item": f"{r.match}, {r.team} {r.card_type} card {r.minute}:{sec}",
                     "reason": "card has no player in the event or the incident list; source has no player"})
    fw = ev[ev.dq_flags.map(lambda f: "foul_won_unattributed" in f)]
    for r in fw.itertuples():
        rows.append({"check_ids": "15;21", "key": r.event_uid,
                     "item": f"{r.match}, {r.team} foul won {r.minute}:{int(r.second):02d}",
                     "reason": "foul won has no player; the partner foul records only the fouler; source has no player"})
    for r in team_metric_outliers(ev, D.label).itertuples():
        rows.append({"check_ids": "10", "key": r.key, "item": f"{r.match}, {r.team}: {r.metric} {r.value} (z {r.z})",
                     "reason": "reviewed outlier: real match value, matches the page"})
    return pd.DataFrame(rows, columns=COLUMNS)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", action="store_true", help="write the initial reviewed list")
    args = ap.parse_args()
    if not args.seed:
        acc = load()
        print({k: len(v) for k, v in acc.items()} or f"{PATH} not found")
        return 0
    if PATH.exists():
        print(f"{PATH} already exists; not overwriting the review record.")
        return 1
    df = seed_rows()
    PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(PATH, index=False)
    print(f"wrote {PATH}: {len(df)} items")
    print(df.check_ids.value_counts().to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
