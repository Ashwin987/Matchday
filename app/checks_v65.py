"""v6.5 Part 4: checks on sense. Reads app/data/v65 only; writes reports/v6_5_sense_checks.md and .json.

    python app/checks_v65.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

APP = Path(__file__).resolve().parent
ROOT = APP.parent
sys.path.insert(0, str(ROOT / "src"))
import v6_common as c  # noqa: E402

D65 = APP / "data" / "v65"
SEASON = "2025-26"
PLAYERS = {"Erling Haaland": 315227, "Bukayo Saka": 367185, "Bruno Fernandes": 123761, "Marcos Senesi (CB)": 328330, "Declan Rice": 332325}
TEAMS = [("Arsenal", 13, ("for", "against")), ("Man City", 167, ("for",)), ("West Ham (18th)", 29, ("for", "against")), ("Burnley (19th)", 184, ("for", "against"))]
ZL = {"six_yard": "Six-yard box", "central_box": "Central box", "left_box": "Left box", "right_box": "Right box", "edge_central": "Edge central",
      "outside_central": "Outside central", "outside_wide": "Outside wide"}
SL = {"open_play": "Open play", "counter": "Counter", "set_piece": "Set piece", "direct_fk": "Direct free kick"}


def f(v, d=3):
    return "–" if v is None else f"{v:.{d}f}"


def pc(v, d=0):
    return "–" if v is None else f"{v:.{d}f}%"


def zone_md(X, team=False):
    head = "| Zone | Shots | Goals | npxG | npxG/shot | League npxG/shot | Share of shots | League share | Conversion (noisy) | Shrunk |" + (" Per match | League per match | 90% range (npxG/shot diff) |" if team else "")
    out = [head, "|" + "---|" * (head.count("|") - 1)]
    for z, r in X["zones"].items():
        L = r["league"]
        row = f"| {ZL[z]} | {r['shots']} | {r['goals']} | {f(r['npxg'], 2)} | {f(r['npxg_per_shot'])} | {f(L['npxg_per_shot'])} | {pc(r['share_of_shots'])} | {pc(L['share_of_shots'])} | {pc(r['conversion_raw'], 1)} | {pc(r['conversion_shrunk'] if r['shots'] else None, 1)} |"
        if team:
            rg = r.get("range90", {}).get("npxg_per_shot")
            row += f" {f(r['shots_per_match'], 2)} | {f(L['shots_per_match'], 2)} | {'–' if not rg else f'{rg[0]:+.3f} to {rg[1]:+.3f}' + (' (clear)' if r['clear']['npxg_per_shot'] else '')} |"
        out.append(row)
    return out


def sit_md(X):
    out = ["| Situation | Shots | Goals | npxG | npxG/shot | League npxG/shot | Share of shots | League share |", "|---|---|---|---|---|---|---|---|"]
    for s_, r in X["situations"].items():
        out.append(f"| {SL[s_]} | {r['shots']} | {r['goals']} | {f(r['npxg'], 2)} | {f(r['npxg_per_shot'])} | {f(r['league']['npxg_per_shot'])} | {pc(r['share_of_shots'])} | {pc(r['league']['share_of_shots'])} |")
    return out


def main() -> int:
    P = json.loads((D65 / "players.json").read_text(encoding="utf-8"))["players"]
    T = json.loads((D65 / "teams.json").read_text(encoding="utf-8"))["teams"]
    L = json.loads((D65 / "league.json").read_text(encoding="utf-8"))["league"]
    tc = json.loads((D65 / "totals_check.json").read_text(encoding="utf-8"))
    S = pd.read_parquet(D65 / "shots.parquet")
    md = ["# v6.5 checks on sense", "", f"Season shown: {SEASON} (the latest full season). Source: app/data/v65 (app/build_data_v65.py), config/shot_zones_v1.json.", ""]
    J = {"players": {}, "teams": {}}
    md += ["## 1.1 Totals", "", "```", json.dumps(tc, indent=1), "```", ""]
    md += ["## 4.1 Players", ""]
    for name, pid in PLAYERS.items():
        X = P[str(pid)]["seasons"][SEASON]
        md += [f"### {name} — compared with {X['group']} players", "",
               f"{X['total']['shots']} non-penalty shots, {X['total']['goals']} goals, {f(X['total']['npxg'], 2)} npxG ({f(X['total']['npxg_per_shot'])} per shot); box shot share {pc(X['box_shot_share'])}.", ""]
        md += zone_md(X) + [""] + sit_md(X) + [""]
        J["players"][name] = {"group": X["group"], "total": X["total"], "zones": {z: {k: r[k] for k in ("shots", "goals", "npxg", "npxg_per_shot", "share_of_shots")} for z, r in X["zones"].items()}}
    md += ["## 4.1 Teams", ""]
    for name, tid, sides in TEAMS:
        X = T[f"{SEASON}|{tid}"]
        md += [f"### {name}", "", "Summary lines:", ""] + ([f"- {ln['text']}" for ln in X["summary"]] or [f"- {X['summary_none']}"]) + [""]
        for side in sides:
            Y = X[side]
            md += [f"**Shots {side}**: {Y['total']['shots']} shots, {Y['total']['goals']} goals, {f(Y['total']['npxg'], 2)} npxG; "
                   f"set pieces {pc(Y['set_piece']['npxg_share'])} of npxG, {pc(Y['set_piece']['goals_share'])} of goals.", ""]
            md += zone_md(Y, team=True) + [""] + sit_md(Y) + [""]
        J["teams"][name] = {"summary": [ln["text"] for ln in X["summary"]] or [X["summary_none"]]}
    md += ["## League zone averages (all teams)", "", "| Zone | " + " | ".join(f"{se} npxG/shot | {se} share | {se} conversion" for se in L) + " |",
           "|---|" + "---|" * (3 * len(L))]
    for z in ZL:
        md.append(f"| {ZL[z]} | " + " | ".join(f"{f(L[se]['teams']['zones'][z]['npxg_per_shot'])} | {pc(L[se]['teams']['zones'][z]['share_of_shots'])} | "
                                              f"{pc(100 * L[se]['teams']['zones'][z]['conv'] if L[se]['teams']['zones'][z]['conv'] is not None else None, 1)}" for se in L) + " |")
    md.append("")
    # six-yard-box set pieces: top half vs bottom half
    ft = pd.read_parquet(ROOT / "data" / "v6" / "finishing_teams.parquet", columns=["season", "team_id", "rank"])
    ft["season"] = c.season_fix(ft.season)
    md += ["## Share of non-penalty goals from six-yard-box set pieces: top half vs bottom half", "",
           "Final table ranks from data/v6/finishing_teams.parquet (2026-27: after round 10). Pooled over the teams in each half.", "",
           "| Season | Top half (1-10) | Bottom half (11-20) |", "|---|---|---|"]
    J["six_yard_set_pieces"] = {}
    for se in L:
        r = ft[ft.season == se]
        out = []
        for lo, hi in ((1, 10), (11, 20)):
            ids = set(r[(r["rank"] >= lo) & (r["rank"] <= hi)].team_id)
            d = S[(S.season == se) & S.team_id.isin(ids)]
            g = int(d.goal.sum())
            sy = int(d[(d.zone == "six_yard") & (d.situation == "set_piece")].goal.sum())
            out.append((sy, g))
        md.append(f"| {se} | {out[0][0]} of {out[0][1]} ({100 * out[0][0] / out[0][1]:.1f}%) | {out[1][0]} of {out[1][1]} ({100 * out[1][0] / out[1][1]:.1f}%) |")
        J["six_yard_set_pieces"][se] = {"top": out[0], "bottom": out[1]}
    md.append("")
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / "v6_5_sense_checks.md").write_text("\n".join(md), encoding="utf-8")
    (ROOT / "reports" / "v6_5_sense_checks.json").write_text(json.dumps(J, indent=1, ensure_ascii=False), encoding="utf-8")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
