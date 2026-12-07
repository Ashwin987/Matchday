"""Club-value visuals (reports/visuals/club_value/): club points per goal with intervals; mover minutes check; three players at 20 clubs.

    python src/viz/build_club_value_visuals.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))
from viz import style  # noqa: E402

ROOT = SRC.parent
D = ROOT / "data" / "club_value"
OUT = ROOT / "reports" / "visuals" / "club_value"
MV = "club-value v1 (amendment 1)"


def dv() -> str:
    t = (ROOT / "data_version.txt").read_text(encoding="utf-8")
    for line in t.splitlines():
        if line.lower().startswith("version:"):
            return line.split(":", 1)[1].strip()
    return "data"


def ppg_chart():
    P = pd.read_csv(D / "club_ppg.csv").sort_values("ppg")
    b = json.loads((D / "ppg.json").read_text(encoding="utf-8"))["b"]
    fig = style.figure("doc_tall")
    ax = fig.add_subplot()
    c = style.palette()
    y = np.arange(len(P))
    col = [c[1] if isinstance(f, str) else c[0] for f in P.flag]
    ax.hlines(y, P.ppg_lo90, P.ppg_hi90, color=col, lw=2)
    ax.scatter(P.ppg, y, color=col, zorder=3, s=26)
    ax.axvline(b, color=style.THEMES["light"]["muted"], lw=1, ls="--")
    ax.text(b, len(P) - 0.4, f" league slope b = {b:.3f}", fontsize=8, color=style.THEMES["light"]["muted"], va="bottom")
    ax.set_yticks(y, [f"{t}{' (league slope)' if isinstance(f, str) else ''}" for t, f in zip(P.team, P.flag)])
    ax.set_xlabel("league points per extra goal of difference (shrunk toward b), 90% interval")
    ax.set_title("Points a goal is worth, by club (2026-27 clubs)")
    ax.grid(axis="y", visible=False)
    fig.subplots_adjust(left=0.25, top=0.95, bottom=0.07)
    return style.save(fig, OUT / "club_points_per_goal.png", style.footer_text(dv(), MV, "2024-25 + 2025-26", 20, "clubs"))


def mover_chart():
    C = pd.read_csv(D / "mover_minutes_check.csv")
    fig = style.figure("square")
    ax = fig.add_subplot()
    c = style.palette()
    ax.plot([0, 1], [0, 1], color=style.THEMES["light"]["axis"], lw=1)
    ax.scatter(C.prior_share, C.actual_share, color=c[1], s=22, label="same share as before", alpha=.85)
    ax.scatter(C.predicted_share, C.actual_share, color=c[0], s=22, label="our minutes rule", marker="s", alpha=.85)
    ax.set_xlabel("predicted share of the group's minutes")
    ax.set_ylabel("actual share after the move")
    ax.set_xlim(-0.03, 1.03)
    ax.set_ylim(-0.03, 1.03)
    ax.legend(loc="upper left")
    ax.set_title(f"Mover minutes check ({len(C)} movers, previously used sample)")
    return style.save(fig, OUT / "mover_minutes_check.png", style.footer_text(dv(), MV, "2024-25 to 2026-27 r1-10", len(C), "movers"))


def three_players():
    T = pd.read_parquet(D / "club_value.parquet")
    names = {123761: "Bruno Fernandes", 332325: "Declan Rice", 430774: "Adam Wharton"}
    clubs = pd.read_csv(D / "club_ppg.csv")[["team_id", "team"]]
    fig = style.figure("doc_tall")
    ax = fig.add_subplot()
    c = style.palette()
    order = clubs.sort_values("team", ascending=False).reset_index(drop=True)
    y0 = {t: i for i, t in enumerate(order.team_id)}
    for j, (pid, nm) in enumerate(names.items()):
        d = T[T.player_id == pid]
        y = np.array([y0[t] for t in d.team_id]) + (j - 1) * 0.25
        ax.hlines(y, d.club_points_lo90, d.club_points_hi90, color=c[j], lw=1.6)
        ax.scatter(d.club_points, y, color=c[j], s=18, zorder=3, label=nm, marker=["o", "s", "D"][j])
    ax.set_yticks(range(len(order)), order.team)
    ax.set_xlabel("club value: extra league points a season, 90% interval (0 = current club or replaces nobody)")
    ax.set_title("What three players would add at each club")
    ax.legend(loc="lower right")
    ax.grid(axis="y", visible=False)
    fig.subplots_adjust(left=0.25, top=0.95, bottom=0.07)
    return style.save(fig, OUT / "three_players_club_value.png", style.footer_text(dv(), MV, "2026-27 squads", 60, "player-club pairs"))


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    import matplotlib.pyplot as plt
    with plt.rc_context(style.rc()):
        for f in (ppg_chart, mover_chart, three_players):
            print(f())
