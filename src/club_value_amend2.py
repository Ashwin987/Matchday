"""Writes config/club_value_amendment2.json (POST-HOC amendment 2; written after the amendment-1 results were seen; the registered and
amendment-1 results are kept alongside). No further amendments after this one."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = json.loads((ROOT / "config" / "club_value.json").read_text(encoding="utf-8"))
A1 = json.loads((ROOT / "config" / "club_value_amendment1.json").read_text(encoding="utf-8"))

AMEND = {
    "name": "Club-specific transfer value amendment 2 (POST-HOC): primary-group depth charts, rotation minutes, formation gaps, current club",
    "label": "post-hoc amendment",
    "written": "2026-12-07",
    "amends": ["config/club_value.json", "config/club_value_amendment1.json"],
    "amends_settings_sha256": BASE["settings_sha256"],
    "amends_amendment1_sha256": A1["settings_sha256"],
    "status": "written AFTER the registered and amendment-1 results (value table, mover check) were seen. Labelled 'post-hoc amendment' everywhere. The registered and amendment-1 outputs are kept alongside. No further amendments after this one.",
    "what_was_seen": "(1) Depth charts used each squad row's own group, so a player with a few 2026-27 minutes in another group sat in that group (e.g. Sesko 58 minutes as DM/CM in rounds 1-10; Emegha 9 minutes as MC). (2) Amendment-1 mover check: pipeline MAE 0.270 vs 0.186 for 'same share as before'; 23 of 52 movers predicted at 0 minutes because they outranked no one or the destination had no player in the group. (3) A club with no player in his group showed 0 points. (4) His own club could be labelled 'rotation' from its 2026-27 rounds 1-10 group size.",
    "rule": {
        "primary_group": "a player's primary group = the positions v2 group of his most-minutes row in his latest season with >= 900 minutes (the PAR peer threshold); if he has no such season, his latest season with minutes. The same rule for the incoming player and for every squad player. (The literal 'latest season' rule leaves 2026-27 squads unchanged, because a 2026-27 row's group is by definition his group in that season; the 900-minute season is what identifies his usual position.)",
        "depth_chart": "a squad player belongs to group G at a club ONLY if G is his primary group. Squad = the club's rows in the squad season (2026-27 rounds 1-10; latest season for a club without 2026-27 minutes), each placed in his primary group; minutes shares within a group renormalised to sum to 1 over its members. Club slots (capacity) are unchanged (from the rows' own groups).",
        "minutes": "his expected share = the kept minutes model (the baseline: linear in his prior share; amendment 1: prior share = playing time / destination slots at a new club) applied to the new club's minutes in his primary group, capped at one full-time place (1 / club slots)",
        "taking": "the minutes he gains come from players ranked below him, lowest-ranked first; what is left (or all of it when he outranks no one) comes from the players ranked above him in proportion to their shares (rotation). His minutes are never set to 0 by the taking rule. Upgrade = sum over the players he takes from of (his v90 - their v90) x minutes taken / 90 x k (negative terms when he takes minutes from better players).",
        "formation_gap": "if the club has no slots in his primary group in the squad season (no squad member in that group), no minutes or points are computed: shown as '<Club> don't currently play with a <group>; he'd need a new role. We only model his usual position.' and excluded from his best/worst-club rankings and from 'Where to strengthen' suggestions",
        "current_club": "his own club is labelled 'current club' with his actual minutes (2026-27 rounds 1-10 so far, and his latest full season); never 'starter', 'rotation' or 'squad player'; club value 0 by definition",
        "mover_check": "re-run on the 52 movers labelled 'post-hoc amendment, previously used sample': same actuals, same 'same share as before' baseline, same paired bootstrap (2,000 resamples, seed 20602); primary group by the rule above (season before the move); destination squad members placed by their primary group; a destination with no player in his group uses the league slots (the registered fallback) and he takes from no one",
        "unchanged": "points per goal, the club value formula and intervals (200 draws), labels for other clubs (starter >= 2,200 minutes, rotation >= 1,000), the minutes model and its CV",
        "kept_alongside": "data/club_value/registered_run/ (registered), data/club_value/ amendment-1 files (club_value.parquet, mover_minutes_check.csv, value.json), amendment-2 files in data/club_value/amendment2/"
    }
}


def canon(o):
    return json.dumps(o, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


if __name__ == "__main__":
    out = ROOT / "config" / "club_value_amendment2.json"
    if out.exists():
        raise SystemExit(f"{out} exists; never overwritten")
    body = {"amendment": AMEND, "settings_sha256": hashlib.sha256(canon(AMEND)).hexdigest()}
    out.write_text(json.dumps(body, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(body["settings_sha256"])
