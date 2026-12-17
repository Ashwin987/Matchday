"""v6.6: summary-line thresholds (shot zones amendment 1, post-hoc) and the outside-wide goals check.

    python app/build_data_v66.py

Rules: config/shot_zones_v1.json (v6.5, hash-checked by build_data_v65) + config/shot_zones_amendment_1.json (hash-checked against
config/v6_6_config_hashes.json). Reads the saved v6.5 outputs (app/data/v65: tables, league averages, 90% ranges); nothing in them is
recomputed or changed, and xG is read only. Writes:
    app/data/v66/summary_lines.json     per team-season: amended lines, the v6.5 lines, what was removed or changed
    app/data/v66/outside_wide.json      every non-penalty outside-wide goal with its event qualifiers and class
    app/data/v66/check.json             counts (lines before / after, by rule; outside-wide classes)
    reports/v6_6/summary_lines_v65.json the v6.5 lines, for the record
    reports/v6_6/summary_lines_v66.json the amended lines
    reports/v6_6/summary_lines.md       both versions side by side, and the outside-wide table
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))
import build_data_v65 as b65  # noqa: E402  (hash-checks config/shot_zones_v1.json on import)

D65 = ROOT / "app" / "data" / "v65"
OUT = ROOT / "app" / "data" / "v66"
REP = ROOT / "reports" / "v6_6"
AM_PATH = ROOT / "config" / "shot_zones_amendment_1.json"
SP = b65.SP
ZWORD, SWORD, fmt_pair = b65.ZWORD, b65.SWORD, b65.fmt_pair


def load_amendment() -> dict:
    H = json.loads((ROOT / "config" / "v6_6_config_hashes.json").read_text(encoding="utf-8"))
    got = hashlib.sha256(AM_PATH.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    want = H["sha256"]["config/shot_zones_amendment_1.json"]
    if got != want:
        raise SystemExit(f"config/shot_zones_amendment_1.json hash mismatch: {got} != {want}")
    D = json.loads(AM_PATH.read_text(encoding="utf-8"))
    canon = json.dumps(D["amendment"], sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    if hashlib.sha256(canon).hexdigest() != D["settings_sha256"]:
        raise SystemExit("amendment settings hash mismatch")
    return D["amendment"]


AM = load_amendment()
# thresholds (the numbers written in the amendment text)
N_MIN = int(AM["rule"]["a_min_shots"]["n"])          # 30
REL = 0.20
D_NPXG = 0.02
D_SPM = 0.3
D_PP = 5.0
NONE = b65.CFG["summary_rules"]["none"]
MAX_LINES = b65.CFG["summary_rules"]["max_lines"]


def rel_ok(team: float, league: float) -> bool:
    return bool(league) and abs(team - league) / league >= REL


# ------------------------------------------------------------------------------------------------ the rules
def summaries(F: dict, A: dict, lg: dict, matches: int, amended: bool) -> list[dict]:
    """v6.5 rules (amended=False reproduces app/data/v65/teams.json exactly); amended=True adds amendment 1's conditions
    to every candidate's eligibility before the v6.5 pick."""
    lines = []
    # 1 attack zone: npxG per shot
    cand = []
    for z, r in F["zones"].items():
        if not (r["shots"] >= 10 and r["clear"].get("npxg_per_shot") and r["range90"]["npxg_per_shot"][0] > 0):
            continue
        t, L = r["npxg_per_shot"], r["league"]["npxg_per_shot"]
        if amended and not (r["shots"] >= N_MIN and rel_ok(t, L) and t - L >= D_NPXG):
            continue
        cand.append((t / L, z))
    if cand:
        _, z = max(cand)
        r = F["zones"][z]
        a, b = fmt_pair(r["npxg_per_shot"], r["league"]["npxg_per_shot"], 2)
        lines.append({"rule": "attack_zone", "side": "for", "zone": z, "measure": "npxg_per_shot", "team": r["npxg_per_shot"],
                      "league": r["league"]["npxg_per_shot"], "range90": r["range90"]["npxg_per_shot"],
                      "shots_behind": r["shots"], "shots_behind_kind": "team shots in the zone",
                      "text": f"Most dangerous zone: {ZWORD[z]}, {a} npxG per shot vs league {b}"})
    # 2 goals source: share of goals by cell
    cand = []
    for cl, r in F["cells"].items():
        if not (r["goals"] >= 3 and r["clear"].get("share_of_goals") and r["range90"]["share_of_goals"][0] > 0):
            continue
        t, L = r["share_of_goals"], r["league"]["share_of_goals"]
        if amended and not (r["shots"] >= N_MIN and rel_ok(t, L) and t - L >= D_PP):
            continue
        cand.append((t - L, cl))
    if cand:
        _, cl = max(cand)
        r = F["cells"][cl]
        z, s_ = cl.split("|")
        a, b = fmt_pair(r["share_of_goals"], r["league"]["share_of_goals"], 0)
        lines.append({"rule": "goals_source", "side": "for", "cell": cl, "measure": "share_of_goals", "team": r["share_of_goals"],
                      "league": r["league"]["share_of_goals"], "range90": r["range90"]["share_of_goals"],
                      "shots_behind": r["shots"], "shots_behind_kind": "team shots in the zone x situation cell",
                      "text": f"Scores {a}% of its non-penalty goals from {ZWORD[z]} {SWORD[s_]}, vs league {b}%"})
    # 3 defence zone: shots against per match
    cand = []
    for z, r in A["zones"].items():
        L = r["league"]["shots_per_match"]
        if not (r["clear"].get("shots_per_match") and L):
            continue
        t = r["shots_per_match"]
        if amended:
            behind = r["shots"] if t >= L else L * matches
            if not (behind >= N_MIN and rel_ok(t, L) and abs(t - L) >= D_SPM):
                continue
        cand.append((abs(math.log(max(t, 1e-9) / L)), z))
    if cand:
        _, z = max(cand)
        r = A["zones"][z]
        a, b = fmt_pair(r["shots_per_match"], r["league"]["shots_per_match"], 1)
        low = r["shots_per_match"] < r["league"]["shots_per_match"]
        lines.append({"rule": "defence_zone", "side": "against", "zone": z, "measure": "shots_per_match", "team": r["shots_per_match"],
                      "league": r["league"]["shots_per_match"], "range90": r["range90"]["shots_per_match"],
                      "shots_behind": r["league"]["shots_per_match"] * matches if low else r["shots"],
                      "shots_behind_kind": "league rate x team matches" if low else "team shots against in the zone",
                      "text": f"Concedes {'few' if low else 'many'} shots from the {ZWORD[z]}: {a} per match vs league {b}"})
    # 4 set-piece reliance: share of npxG from set pieces, for / against
    parts, nums = [], {}
    lg_sp_shot_share = sum(lg["situations"][s]["share_of_shots"] for s in SP) / 100.0
    for side, T, tpl in (("for", F, "{team}% of its npxG comes from set pieces vs league {league}%"),
                         ("against", A, "{team}% of the npxG it concedes comes from set pieces vs league {league}%")):
        if not T["set_piece"]["clear"].get("npxg_share"):
            continue
        t, L = T["set_piece"]["npxg_share"], lg["set_piece"]["npxg_share"]
        sp_shots = sum(T["situations"][s]["shots"] for s in SP)
        behind = sp_shots if t >= L else lg_sp_shot_share * T["total"]["shots"]
        if amended and not (behind >= N_MIN and rel_ok(t, L) and abs(t - L) >= D_PP):
            continue
        a, b = fmt_pair(t, L, 0)
        parts.append(tpl.replace("{team}", a).replace("{league}", b))
        nums[side] = {"team": t, "league": L, "range90": T["set_piece"]["range90"]["npxg_share"], "shots_behind": behind,
                      "shots_behind_kind": "team set-piece shots" if t >= L else "league set-piece shot share x team shots"}
    if parts:
        lines.append({"rule": "set_piece_reliance", "side": "+".join(nums), "measure": "set_piece_npxg_share", "parts": nums,
                      "shots_behind": min(p["shots_behind"] for p in nums.values()), "text": "Set pieces: " + "; ".join(parts)})
    return lines[:MAX_LINES]


# ------------------------------------------------------------------------------------------------ outside-wide check
def qmap(qs: str) -> dict:
    return {q["type"]: q["value"] for q in json.loads(qs)} if isinstance(qs, str) and qs else {}


def outside_wide() -> dict:
    s = pd.read_parquet(D65 / "shots.parquet")
    ow = s[s.zone == "outside_wide"]
    g = ow[ow.goal == 1].sort_values(["season", "date", "match_id", "minute"])
    E = pd.read_parquet(ROOT / "data" / "clean" / "events_all.parquet",
                        columns=["match_id", "event_uid", "team_event_id", "team_id", "type", "player_name", "qualifiers"])
    shot_q = E[E.event_uid.isin(s.event_uid)]
    vocab = sorted({k for qs in shot_q.qualifiers for k in qmap(qs)})
    deflect_vocab = [k for k in vocab if "deflect" in k.lower()]
    Q = E.set_index("event_uid")
    rows = []
    for r in g.itertuples(index=False):
        q = qmap(Q.loc[r.event_uid, "qualifiers"])
        rel = q.get("RelatedEventId")
        assist = None
        if rel is not None:
            p = E[(E.match_id == r.match_id) & (E.team_id == r.team_id) & (E.team_event_id == int(rel))]
            if len(p):
                pq = qmap(p.iloc[0].qualifiers)
                assist = {"player": p.iloc[0].player_name, "type": p.iloc[0].type,
                          "qualifiers": sorted(k for k in pq if k not in ("Zone", "Angle", "Length", "PassEndX", "PassEndY", "RelatedEventId", "StandingSave"))}
        direct_corner = "DirectCorner" in q
        deflection = any("deflect" in k.lower() for k in q)
        deep = any(k in q for k in ("OutOfBoxDeepLeft", "OutOfBoxDeepRight"))
        assist_cross = bool(assist and "Cross" in assist["qualifiers"])
        cls = ("direct_corner" if direct_corner else "deflection" if deflection else "deep_wide" if deep else "other")
        rows.append({"season": r.season, "date": r.date, "match_id": int(r.match_id), "team": r.team, "opponent": r.opponent, "player": r.player_name,
                     "minute": int(r.minute), "x": round(float(r.x), 1), "y": round(float(r.y), 1), "situation": r.situation, "body_part": r.body_part,
                     "xg": float(r.xg), "assisted": "Assisted" in q, "assist": assist, "assist_cross": assist_cross, "direct_corner": direct_corner,
                     "deflection": deflection, "deep_wide": deep, "class": cls,
                     "qualifiers": sorted(k for k in q if k not in ("Zone", "RelatedEventId", "GoalMouthY", "GoalMouthZ", "StandingSave"))})
    C = Counter(x["class"] for x in rows)
    return {"shots": int(len(ow)), "goals": int(len(g)), "npxg": float(ow.xg.sum()), "npxg_per_shot": float(ow.xg.mean()),
            "conversion": 100 * len(g) / len(ow), "classes": dict(C),
            "look_like_crosses_or_deflections": {"confirmed_cross_direct_corner": C.get("direct_corner", 0), "tagged_deflection": C.get("deflection", 0),
                                                 "possible_cross_deep_wide": C.get("deep_wide", 0), "other": C.get("other", 0)},
            "assisted": sum(x["assisted"] for x in rows), "assisted_by_cross": sum(x["assist_cross"] for x in rows),
            "by_body_part": dict(Counter(x["body_part"] for x in rows)), "by_situation": dict(Counter(x["situation"] for x in rows)),
            "shot_qualifier_vocabulary": vocab, "deflection_qualifiers_in_vocabulary": deflect_vocab,
            "note": AM["outside_wide_check"]["note_under_zone_table"], "goals_list": rows}


# ------------------------------------------------------------------------------------------------ main
def main() -> int:
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    REP.mkdir(parents=True, exist_ok=True)
    T = json.loads((D65 / "teams.json").read_text(encoding="utf-8"))["teams"]
    L = json.loads((D65 / "league.json").read_text(encoding="utf-8"))["league"]
    out, v65_rec, v66_rec = {}, {}, {}
    mism = 0
    for k, t in T.items():
        lg = L[t["season"]]["teams"]
        old = summaries(t["for"], t["against"], lg, t["matches"], amended=False)
        if [ln["text"] for ln in old] != [ln["text"] for ln in t["summary"]]:
            mism += 1
        new = summaries(t["for"], t["against"], lg, t["matches"], amended=True)
        old_t, new_t = {ln["rule"]: ln["text"] for ln in t["summary"]}, {ln["rule"]: ln["text"] for ln in new}
        removed = [r for r in old_t if r not in new_t]
        changed = [r for r in old_t if r in new_t and new_t[r] != old_t[r]]
        added = [r for r in new_t if r not in old_t]
        out[k] = {"season": t["season"], "team_id": t["team_id"], "team": t["team"], "summary": new, "summary_none": None if new else NONE,
                  "summary_v65": t["summary"], "summary_v65_none": t["summary_none"], "removed_rules": removed, "changed_rules": changed, "added_rules": added}
        v65_rec[k] = {"team": t["team"], "season": t["season"], "lines": [ln["text"] for ln in t["summary"]] or [t["summary_none"]]}
        v66_rec[k] = {"team": t["team"], "season": t["season"], "lines": [ln["text"] for ln in new] or [NONE]}
    if mism:
        raise SystemExit(f"v6.5 rules re-applied to the saved tables do not reproduce {mism} team-seasons' saved lines")
    n_old = sum(len(x["summary_v65"]) for x in out.values())
    n_new = sum(len(x["summary"]) for x in out.values())
    check = {"team_seasons": len(out), "v65_reproduced": True,
             "lines_v65": n_old, "lines_v66": n_new,
             "lines_removed": sum(len(x["removed_rules"]) for x in out.values()),
             "lines_changed": sum(len(x["changed_rules"]) for x in out.values()),
             "lines_added": sum(len(x["added_rules"]) for x in out.values()),
             "lines_kept_same": sum(1 for x in out.values() for ln in x["summary"] if ln["rule"] not in x["changed_rules"] + x["added_rules"]),
             "by_rule_v65": dict(Counter(ln["rule"] for x in out.values() for ln in x["summary_v65"])),
             "by_rule_v66": dict(Counter(ln["rule"] for x in out.values() for ln in x["summary"])),
             "removed_by_rule": dict(Counter(r for x in out.values() for r in x["removed_rules"])),
             "changed_by_rule": dict(Counter(r for x in out.values() for r in x["changed_rules"])),
             "with_no_line_v65": sum(1 for x in out.values() if not x["summary_v65"]),
             "with_no_line_v66": sum(1 for x in out.values() if not x["summary"]),
             "min_shots_behind_v66": min((ln["shots_behind"] for x in out.values() for ln in x["summary"]), default=None)}
    check["thresholds"] = {"min_shots_behind": N_MIN, "relative_pct": round(100 * REL), "npxg_per_shot": D_NPXG, "shots_per_match": D_SPM, "share_points": D_PP}
    check["four_teams_2025_26"] = {}
    for tid, name in ((13, "Arsenal"), (167, "Man City"), (29, "West Ham"), (184, "Burnley")):
        x = out[f"2025-26|{tid}"]
        check["four_teams_2025_26"][name] = {"v65": [ln["text"] for ln in x["summary_v65"]] or [x["summary_v65_none"]],
                                             "v66": [ln["text"] for ln in x["summary"]] or [x["summary_none"]],
                                             "v65_n": len(x["summary_v65"]), "v66_n": len(x["summary"])}
    OW = outside_wide()
    check["outside_wide"] = {k: v for k, v in OW.items() if k not in ("goals_list", "shot_qualifier_vocabulary")}
    meta = {"version": "v6.6", "rules": "config/shot_zones_v1.json + config/shot_zones_amendment_1.json (post-hoc)",
            "amendment_file_sha256": hashlib.sha256(AM_PATH.read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
            "amendment_settings_sha256": json.loads(AM_PATH.read_text(encoding="utf-8"))["settings_sha256"]}
    w = lambda p, o: p.write_text(json.dumps(o, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")  # noqa: E731
    w(OUT / "summary_lines.json", {"meta": meta, "teams": out})
    w(OUT / "outside_wide.json", OW)
    w(OUT / "check.json", check)
    w(REP / "summary_lines_v65.json", {"rules": "config/shot_zones_v1.json (v6.5)", "teams": v65_rec})
    w(REP / "summary_lines_v66.json", {"rules": meta["rules"], "teams": v66_rec})
    # markdown record
    md = ["# v6.6 summary lines: v6.5 rules vs amendment 1 (post-hoc)", "",
          f"Lines: v6.5 {n_old} -> v6.6 {n_new} over {len(out)} team-seasons; removed {check['lines_removed']}, changed {check['lines_changed']}, "
          f"added {check['lines_added']}. Team-seasons with no line: {check['with_no_line_v65']} -> {check['with_no_line_v66']}.", ""]
    for k in sorted(out, key=lambda k: (out[k]["season"], out[k]["team"])):
        x = out[k]
        md += [f"## {x['team']}, {x['season']}", "", "v6.5:"] + [f"- {s}" for s in v65_rec[k]["lines"]] + ["", "v6.6:"] + [f"- {s}" for s in v66_rec[k]["lines"]] + [""]
    md += ["# Outside-wide goals", "", f"{OW['goals']} goals from {OW['shots']} shots ({OW['conversion']:.1f}%), npxG per shot {OW['npxg_per_shot']:.3f}.",
           f"Classes: {OW['classes']}. Deflection qualifiers in the shot vocabulary: {OW['deflection_qualifiers_in_vocabulary'] or 'none'}.", "",
           "| Season | Team | Player | Opponent | Min | x | y | Situation | Body | xG | Assist | Class | Qualifiers |", "|" + "---|" * 13]
    for r in OW["goals_list"]:
        a = f"{r['assist']['player']} ({', '.join(r['assist']['qualifiers'])})" if r["assist"] else "-"
        md.append(f"| {r['season']} | {r['team']} | {r['player']} | {r['opponent']} | {r['minute']} | {r['x']} | {r['y']} | {r['situation']} | {r['body_part']} | "
                  f"{r['xg']:.3f} | {a} | {r['class']} | {', '.join(r['qualifiers'])} |")
    (REP / "summary_lines.md").write_text("\n".join(md) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(check, indent=1, ensure_ascii=False))
    print(f"done in {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
