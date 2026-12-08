"""App v4 export: read-only copies of the Teams & styles / game-state bundles -> app/data/v4/ (+ meta.json with sha256).

    python app/build_data_v4.py

Inputs (built by src/game_state.py, src/game_state_teams.py, src/score_adjust.py, src/game_state_players.py, src/teams_v4.py):
data/teams_v4/{styles,team_pages,manager_changes,players_panel,v4_numbers,score_adjust_cv_scored}.json. Nothing else is touched.
"""
import hashlib
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "teams_v4"
DST = ROOT / "app" / "data" / "v4"
FILES = ["styles.json", "team_pages.json", "manager_changes.json", "players_panel.json", "v4_numbers.json", "score_adjust_cv_scored.json"]


def main() -> int:
    DST.mkdir(parents=True, exist_ok=True)
    meta = {"files": {}, "source": "data/teams_v4", "version": "game-state-v1"}
    for f in FILES:
        shutil.copyfile(SRC / f, DST / f)
        meta["files"][f] = hashlib.sha256((DST / f).read_bytes()).hexdigest()
    (DST / "meta.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    print(f"{len(FILES)} files -> {DST}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
