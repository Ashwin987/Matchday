"""App v3 ("Matchday") export: read-only copies of the inputs the story beats need, and the v3 plain-language content.

    python app/build_data_v3.py snapshot     hash every frozen file and app data file (data/app_v3/prior_file_hashes.json)
    python app/build_data_v3.py export       app/data/v3/ (copies + meta.json with sha256) and app/content/plain_language_v3.json
    python app/build_data_v3.py check        compare the hashes with the snapshot (nothing earlier may change)

Nothing is recomputed: the M0 forecasts are the PAR pipeline's own (data/par/diamonds_pool_2025_26.parquet) and the replacement
levels are PAR v2's (data/par_v2/levels_v2.csv). plain_language_v3.json = plain_language_v2.json + new v3 metric words + one
corrected finding (transitions_team_vs_player: v2's sentence was written before the results and said the opposite of its own
numbers; v3 generates it from the variance shares) + the v2-rule diamonds retro check.
"""
import hashlib
import json
import math
import os
import shutil
import sys
from pathlib import Path

APP = Path(__file__).resolve().parent
ROOT = APP.parent
OUT = APP / "data" / "v3"
SNAP = ROOT / "data" / "app_v3"
SNAP_DIRS = ["config", "data", "app/data", "app/data_archive", "reports", "docs", "app/content"]
SKIP = ("data/app_v3/", "app/data/v3/", "reports/app_screens/v3/")
COPIES = {ROOT / "data" / "par" / "diamonds_pool_2025_26.parquet": "diamonds_pool_2025_26.parquet",
          ROOT / "data" / "par_v2" / "levels_v2.csv": "levels_v2.csv"}
NEW_CONTENT = ["app/content/plain_language_v3.json", "app/content/clubs.json", "app/content/results_v3.json"]


def sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def hash_tree() -> dict:
    res = {}
    for top in SNAP_DIRS:
        p = ROOT / top
        if not p.exists():
            continue
        for dp, _, fn in os.walk(p):
            if "__pycache__" in dp:
                continue
            for f in fn:
                rel = (Path(dp) / f).relative_to(ROOT).as_posix()
                if rel.startswith(SKIP) or rel in NEW_CONTENT or rel == "config/app_v3.json":
                    continue
                res[rel] = sha_file(ROOT / rel)
    return res


def stage_snapshot():
    SNAP.mkdir(parents=True, exist_ok=True)
    f = SNAP / "prior_file_hashes.json"
    if f.exists():
        raise SystemExit(f"{f} exists; never overwritten")
    h = hash_tree()
    f.write_text(json.dumps(h, indent=0), encoding="utf-8")
    print(f"snapshot: {len(h)} files")


def stage_check() -> dict:
    prior = json.loads((SNAP / "prior_file_hashes.json").read_text(encoding="utf-8"))
    now = hash_tree()
    res = {"files": len(prior), "changed": sorted(k for k in prior if k in now and now[k] != prior[k]),
           "missing": sorted(k for k in prior if k not in now)}
    print(json.dumps(res))
    return res


# ------------------------------------------------------------------------------------------------ plain language v3
PLAIN_OUTCOME = {"regain5": "winning the ball back within 5 seconds", "progression_m": "how far the opponent gets",
                 "final_third": "the opponent reaching the final third", "box": "the opponent reaching the box",
                 "foul10": "fouls straight after", "scramble_x": "how deep the opponent's attack goes",
                 "shot_a": "shots conceded", "xg_a": "chances conceded (npxG)"}


def join_words(xs: list) -> str:
    return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]


def transitions_finding(TS: dict) -> dict:
    """Generated from the variance shares: which outcomes lean on the team, which on the player, and how much of the
    turnover-to-turnover variation the two explain together."""
    var, tr_, pr_ = TS["variance"], TS["units"]["team_reliability"], TS["units"]["player_reliability"]
    C = json.loads((ROOT / "config" / "app_v3.json").read_text(encoding="utf-8"))["transitions_finding"]
    team = [k for k, v in var.items() if v["team_share_of_between"] > C["team_led_above"]]
    player = [k for k, v in var.items() if v["team_share_of_between"] < C["player_led_below"]]
    even = [k for k in var if k not in team and k not in player]
    tot = max(v["share_team_season"] + v["share_player"] for v in var.values())
    cap = math.ceil(tot * 100)
    cap1 = lambda t: t[:1].upper() + t[1:]  # noqa: E731
    parts = []
    if team:
        parts.append(f"{cap1(join_words([PLAIN_OUTCOME[k] for k in team]))} lean{'s' if len(team) == 1 else ''} on the team")
    if even:
        parts.append(f"{join_words([PLAIN_OUTCOME[k] for k in even])} split{'s' if len(even) == 1 else ''} about evenly")
    if player:
        parts.append(f"{join_words([PLAIN_OUTCOME[k] for k in player])} lean{'s' if len(player) == 1 else ''} on the player, but too weakly to rate "
                     "players on")
    body = "; ".join(parts)
    scout = (f"What happens after a player loses the ball is almost all down to the situation: team and player together explain under "
             f"{cap}% of it. {cap1(body)}.")
    analyst = "; ".join(f"{k}: team {v['share_team_season']:.4f}, player {v['share_player']:.4f} of variance, team/(team+player) "
                        f"{v['team_share_of_between']:.2f}; split-half r team {tr_[k]['r']:.2f}, player {pr_[k]['r']:.2f}" for k, v in var.items()) + "."
    return {"id": "transitions_team_vs_player", "title": "After a turnover, it is mostly the situation", "verdict": "DESCRIPTIVE",
            "scout": scout, "analyst": analyst, "source": "app/data/par_v2/transitions_summary.json",
            "data": {"team_led": team, "even": even, "player_led": player, "bins": C, "max_total_share": tot, "cap_pct": cap},
            "correction": "v2 sentence ('depends more on his team's set-up than on him') was written before the results and contradicted "
                          "its own numbers for 5 of 8 outcomes; v3 generates the sentence from the shares."}


def retro_v2_finding(P2: dict) -> dict:
    rc = P2["d_diamonds"]["retro_check_v2"]
    d, n = rc["diamonds"], rc["non_diamonds"]
    return {"id": "diamonds_retro_v2", "title": "Did last season's diamonds shine? (current rule)", "verdict": "DESCRIPTIVE",
            "scout": (f"Under the current rule (outside the big six), {d['top20']} of {d['n_900_next']} of the 2024-25 diamonds who played regularly "
                      f"in 2025-26 were in their position's top 20%, against {n['top20']} of {n['n_900_next']} other eligible players."),
            "analyst": (f"Diamonds {d['share']:.3f} (Wilson 95% [{d['ci95'][0]:.3f}, {d['ci95'][1]:.3f}]); non-diamonds {n['share']:.3f} "
                        f"([{n['ci95'][0]:.3f}, {n['ci95'][1]:.3f}]); difference {rc['difference']['value']:+.3f}, Newcombe 95% "
                        f"[{rc['difference']['ci95_newcombe'][0]:+.3f}, {rc['difference']['ci95_newcombe'][1]:+.3f}]."),
            "source": "app/data/par_v2/par_v2.json d_diamonds.retro_check_v2", "data": rc}


NEW_METRICS = [
    {"key": "above_shot_a", "plain_name": "Shots conceded after losing the ball", "meaning": "Opponent shots in the rest of their possession after the team lost the ball, per 100 turnovers, minus what the turnover spots would predict.", "higher_is": "bad", "technical_name": "shot_a actual - expected per 100 turnovers (transitions-v1)"},
    {"key": "above_xg_a", "plain_name": "Chances conceded after losing the ball", "meaning": "Opponent npxG in the rest of their possession after a lost ball, per 100 turnovers, minus expected.", "higher_is": "bad", "technical_name": "xg_a actual - expected per 100 turnovers (transitions-v1)"},
    {"key": "risk_ratio", "plain_name": "Reward per unit of risk", "meaning": "Value he adds for every 1 of value his failed actions cost.", "higher_is": "good", "technical_name": "gains_p90 / |losses_p90| (pv-v1.2)"},
    {"key": "sim_par38", "plain_name": "Points above a fringe player per season (forecast)", "meaning": "What his forecast level would be worth over 38 matches compared with a fringe player of his position; the same at every club.", "higher_is": "good", "technical_name": "(M0 forecast/90 - PAR v2 replacement/90) x 38 x k x b"},
    {"key": "mismatch", "plain_name": "Job change", "meaning": "How differently the club's players in his role spread their actions compared with him (0 = the same).", "higher_is": "neutral", "technical_name": "zone-profile distance to the club's role template (scouting card)"},
    {"key": "displacement", "plain_name": "Share of the ball", "meaning": "His share of his team's on-ball actions minus that of the club's current top ball-user in his role.", "higher_is": "neutral", "technical_name": "usage - top user's usage (scouting card)"},
    {"key": "departure", "plain_name": "Points lost if he left", "meaning": "League points the club would lose over his minutes if someone else played them.", "higher_is": "neutral", "technical_name": "PAR / PAA / (his value - named value) x minutes/90 x k x b; 90% interval"},
]


def build_language():
    v2 = json.loads((APP / "content" / "plain_language_v2.json").read_text(encoding="utf-8"))
    TS = json.loads((APP / "data" / "par_v2" / "transitions_summary.json").read_text(encoding="utf-8"))
    P2 = json.loads((APP / "data" / "par_v2" / "par_v2.json").read_text(encoding="utf-8"))
    vw = v2["verdict_words"]
    have = {m["key"] for m in v2["metrics"]}
    metrics = v2["metrics"] + [{**m, "source": "app v3"} for m in NEW_METRICS if m["key"] not in have]
    findings = []
    for f in v2["findings"]:
        findings.append(transitions_finding(TS) if f["id"] == "transitions_team_vs_player" else f)
    findings.append(retro_v2_finding(P2))
    for f in findings:
        f["verdict_plain"] = vw[f["verdict"]]
    out = {**v2, "version": "plain-language-v3", "settings": v2["settings"] + " + config/app_v3.json", "metrics": metrics, "findings": findings,
           "built_from": {"app/content/plain_language_v2.json": sha_file(APP / "content" / "plain_language_v2.json")}}
    (APP / "content" / "plain_language_v3.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(f"plain language v3: {len(metrics)} metrics, {len(findings)} findings")


def stage_export():
    OUT.mkdir(parents=True, exist_ok=True)
    for a, b in COPIES.items():
        shutil.copy2(a, OUT / b)
        assert sha_file(a) == sha_file(OUT / b)
    build_language()
    inputs = {p.relative_to(ROOT).as_posix(): sha_file(p) for p in list(COPIES) + [APP / "content" / "plain_language_v2.json",
                                                                               APP / "data" / "scouting.json", ROOT / "config" / "app_v3.json"]}
    files = {p.relative_to(ROOT).as_posix(): sha_file(p) for p in sorted(OUT.glob("*")) if p.name != "meta.json"}
    files["app/content/plain_language_v3.json"] = sha_file(APP / "content" / "plain_language_v3.json")
    (OUT / "meta.json").write_text(json.dumps({"inputs_sha256": inputs, "files_sha256": files, "note": __doc__.strip().splitlines()[0]}, indent=1),
                                   encoding="utf-8")
    print(f"exported {len(files)} files")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    {"snapshot": stage_snapshot, "check": stage_check, "export": stage_export}.get(cmd, lambda: print(__doc__))()
