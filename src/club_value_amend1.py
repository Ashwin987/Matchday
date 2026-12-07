"""Writes config/club_value_amendment1.json (labelled amendment; written after the first value table and mover check were seen)."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = json.loads((ROOT / "config" / "club_value.json").read_text(encoding="utf-8"))

AMEND = {
    "name": "Club-specific transfer value amendment 1: playing time carried across clubs and a one-slot cap (labelled amendment; the registered rule's results are kept and reported)",
    "written": "2026-12-06",
    "amends": "config/club_value.json",
    "amends_settings_sha256": BASE["settings_sha256"],
    "status": "written AFTER the registered minutes CV, mover check and first value table were computed and seen; nothing else in config/club_value.json changes",
    "what_was_seen": "(1) Impossible minutes: the prior minutes share is a share of his OLD club's group capacity; applied unchanged at a club whose group has more slots it implies more than one player's season (e.g. a 2025-26 attacking midfielder with share 0.96 of an AM group of about 0.9 slots, inserted into an AM group of 2.5 slots: 3,958 minutes, 90% interval to 6,402; a 38-match season is about 3,796 on-pitch minutes). (2) Registered mover check: the full pipeline (model + taking rule) had MAE 0.261 vs 0.186 for 'same share as before' (difference +0.075, 95% [+0.023, +0.133]); 25 of 52 movers were capped by the taking rule, most of them to 0 because they outranked no one or the destination had no player in the group that season. (3) The minutes CV kept the baseline (HistGradientBoosting better in 2 of 5 folds).",
    "rule": {
        "carry_playing_time": "for a player inserted at a club other than the one his prior share was measured at (hypothetical transfers and the mover check), prior_share = his prior-season minutes / (prior matches x prior L_cs) / club_slots of the destination group = his prior playing time (fraction of a full-time slot) expressed in the destination group's capacity. For stayers (same club) this equals the registered prior share, so the training data, the CV and the kept model are unchanged",
        "one_slot_cap": "a player's predicted share (point, interval bounds and every draw) is capped at 1 / club_slots (one full-time slot = 38 x L minutes a season) before the taking rule",
        "unchanged": "the taking rule (only minutes of players he outranks; 0 when he outranks no one), the labels, points per goal, the club value formula, its intervals and everything else in config/club_value.json",
        "reporting": "the registered mover check and the amended mover check are both reported; the app and the technical report label minutes and club value 'amendment 1'"
    }
}


def canon(o):
    return json.dumps(o, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


if __name__ == "__main__":
    out = ROOT / "config" / "club_value_amendment1.json"
    if out.exists():
        raise SystemExit(f"{out} exists; never overwritten")
    body = {"amendment": AMEND, "settings_sha256": hashlib.sha256(canon(AMEND)).hexdigest()}
    out.write_text(json.dumps(body, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(body["settings_sha256"])
