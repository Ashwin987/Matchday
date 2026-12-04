"""PAR, club data and diamonds visuals (reports/visuals/par/), added to the shared gallery (reports/visuals/index.html).

    python src/viz/build_par_visuals.py [--no-open]

1. Points vs goal difference (40 development team-seasons) with the OLS fit (b) and the 'points per goal' rule of thumb.
2. Team PAR + 20 vs actual points (amendment 1 k), per development season.
3. PAR leaderboard, top 20 per season, with 90% intervals.
4. PAR per club (2025-26 and 2024-25): each club's top five players.
5. Diamonds (Transfer Room) as game-style cards with initials badges (no photos).
PAR in league points, k = amendment 1 (with intercept); rankings are identical under the registered k.
"""
import csv
import json
import os
import sys
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))
import par  # noqa: E402
from viz import build_visuals as bv, style  # noqa: E402

OUT = bv.OUT / "par"
MV = "par-v1 (pv-v1.2, k amendment 1)"


def initials(name: str) -> str:
    parts = [p for p in name.replace("-", " ").split() if p[:1].isalpha()]
    s = (parts[0][0] + parts[-1][0]) if len(parts) > 1 else name[:2]
    return s.upper()


def fit_chart(dv):
    T = pd.read_csv(par.OUT / "team_seasons.csv")
    s1 = par.rjson("step1.json")
    b = s1["primary_ols"]
    t, pal = style.THEMES["light"], style.palette("light")
    fig = style.figure((8.6, 6.4))
    ax = fig.add_subplot(111)
    for i, (s, d) in enumerate(T.groupby("season")):
        ax.scatter(d.gd, d.points, s=30, color=pal[i], label=s, zorder=3)
    x = np.linspace(T.gd.min() - 3, T.gd.max() + 3, 50)
    ax.plot(x, b["intercept"] + b["slope"] * x, color=t["ink"], lw=1.6, zorder=2,
            label=f"fit: {b['slope']:.2f} points per goal (95% {b['ci95'][0]:.2f}-{b['ci95'][1]:.2f})")
    th = s1["rule_of_thumb"]["pooled"]["points_per_goal"]
    ax.plot(x, T.points.mean() + th * x, color=t["faint"], lw=1.2, ls="--", zorder=1,
            label=f"rule of thumb: league points / goals = {th:.2f}")
    po = s1["sensitivity_poisson"]
    big = T.reindex(T.gd.abs().sort_values().index[-6:])
    style.place_labels(ax, big.gd.values, big.points.values, [f"{r.team} {r.season[2:4]}/{r.season[5:]}" for r in big.itertuples()], fontsize=7.5)
    ax.set_xlabel("Goal difference (season)")
    ax.set_ylabel("League points")
    ax.set_title("How many points is a goal of difference worth?")
    ax.text(0.99, 0.03, f"Match-level Poisson check: +1 goal of expected difference = {po['mean']:.2f} points on average "
                        f"(range {po['min']:.2f} to {po['max']:.2f} across teams)", transform=ax.transAxes, ha="right", fontsize=8, color=t["muted"])
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    return style.save(fig, OUT / "points_vs_goal_difference.png", style.footer_text(dv, MV, "2024-25 + 2025-26", len(T), "team-seasons"))


def team_chart(dv):
    V = pd.read_csv(par.OUT / "validation_team.csv")
    s4 = par.rjson("step4.json")["amended"]["validation_i_team"]
    t, pal = style.THEMES["light"], style.palette("light")
    fig = style.figure((8.6, 6.6))
    ax = fig.add_subplot(111)
    lim = (min(V.pred_points.min(), V.points.min()) - 4, max(V.pred_points.max(), V.points.max()) + 4)
    ax.plot(lim, lim, color=t["faint"], ls="--", lw=1, zorder=1)
    for i, (s, d) in enumerate(V.groupby("season")):
        ax.scatter(d.pred_points, d.points, s=30, color=pal[i], zorder=3,
                   label=f"{s}: r {s4[s]['pearson_r']:.2f}, mean abs. error {s4[s]['mae']:.1f} points")
    ext = V.reindex((V.points - V.pred_points).abs().sort_values().index[-6:])
    style.place_labels(ax, ext.pred_points.values, ext.points.values, [f"{r.team} {r.season[2:4]}/{r.season[5:]}" for r in ext.itertuples()], fontsize=7.5)
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("Sum of the squad's PAR + 20 replacement-level points")
    ax.set_ylabel("Actual league points")
    ax.set_title("Does squad PAR add up to the table?")
    ax.legend(loc="upper left", fontsize=8)
    fig.text(0.01, 0.045, "Dashed line = prediction equals points. Points below the line on the left would mean PAR overstates weak squads; "
                         "points above the line mean PAR + 20 understates the club.", fontsize=7.5, color=t["muted"])
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    return style.save(fig, OUT / "team_par_vs_points.png", style.footer_text(dv, MV, "2024-25 + 2025-26", len(V), "team-seasons"))


def leaderboard(dv, season):
    T = pd.read_parquet(par.OUT / "par.parquet")
    d = T[T.season == season].sort_values("PAR", ascending=False).head(20).iloc[::-1]
    t, pal = style.THEMES["light"], style.palette("light")
    fig = style.figure((8.6, 7.6))
    ax = fig.add_subplot(111)
    y = np.arange(len(d))
    gcol = {g: pal[i % len(pal)] for i, g in enumerate(par.GROUPS)}
    ax.barh(y, d.PAR, color=[gcol[g] for g in d.group], height=0.62, zorder=2)
    ax.errorbar(d.PAR, y, xerr=[d.PAR - d.PAR_lo, d.PAR_hi - d.PAR], fmt="none", ecolor=t["ink"], lw=0.9, capsize=2, zorder=3)
    ax.set_yticks(y, [f"{r.player_name} ({r.team}, {r.group})" for r in d.itertuples()], fontsize=8)
    ax.axvline(0, color=t["faint"], lw=1)
    ax.set_xlabel("Points above replacement (league points; 90% interval)")
    lab = f"{season} rounds 1-10 (partial)" if season == par.CUR else season
    ax.set_title(f"Most valuable players to their clubs, {lab}")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=gcol[g], label=g) for g in par.GROUPS if g in set(d.group)], loc="lower right", fontsize=7.5, title="group")
    fig.tight_layout()
    return style.save(fig, OUT / f"par_top20_{season}.png", style.footer_text(dv, MV, lab, len(T[T.season == season]), "player-team-seasons"))


def per_club(dv, season):
    T = pd.read_parquet(par.OUT / "par.parquet")
    C = pd.read_parquet(par.OUT / "clubs.parquet")
    C = C[C.season == season].sort_values("rank")
    t, pal = style.THEMES["light"], style.palette("light")
    fig = style.figure((15, 14))
    axs = fig.subplots(5, 4)
    xmax = T[T.season == season].PAR.max() * 1.05
    xmin = min(0, T[T.season == season].groupby("team_id").PAR.nsmallest(1).min()) if False else -2
    for ax, c in zip(axs.ravel(), C.itertuples()):
        d = T[(T.season == season) & (T.team_id == c.team_id)].sort_values("PAR", ascending=False).head(5).iloc[::-1]
        y = np.arange(len(d))
        ax.barh(y, d.PAR, color=pal[0], height=0.6)
        ax.set_yticks(y, [style.short_name(n) for n in d.player_name], fontsize=7.5)
        ax.set_xlim(xmin, xmax)
        ax.axvline(0, color=t["faint"], lw=0.8)
        ax.set_title(f"{c.rank}. {c.team}: {c.points} pts, squad PAR {c.par_sum:+.1f}", fontsize=8.5)
        ax.tick_params(axis="x", labelsize=7)
    fig.suptitle(f"Top five PAR per club, {season} (league points above replacement)", x=0.01, ha="left", fontsize=13, fontweight="semibold")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    return style.save(fig, OUT / f"par_by_club_{season}.png", style.footer_text(dv, MV, season, len(C), "clubs"))


def diamond_cards(dv, season="2025-26"):
    from matplotlib.patches import Circle, FancyBboxPatch
    D = pd.read_parquet(par.OUT / f"diamonds_{season.replace('-', '_')}.parquet")
    R = pd.read_parquet(par.OUT / "ratings.parquet")
    D = D[D.diamond].sort_values("score_par38", ascending=False).reset_index(drop=True)
    ov = R.set_index(["season", "player_id", "team_id"]).ovr
    t, pal = style.THEMES["light"], style.palette("light")
    ncol = 5
    nrow = int(np.ceil(len(D) / ncol))
    fig = style.figure((15, 3.45 * nrow + 0.8))
    gcol = {g: pal[i % len(pal)] for i, g in enumerate(par.GROUPS)}
    for i, r in D.iterrows():
        ax = fig.add_axes([0.01 + (i % ncol) * 0.198, 1 - (0.8 / (3.45 * nrow + 0.8)) - (i // ncol + 1) * (3.45 / (3.45 * nrow + 0.8)),
                           0.19, 3.3 / (3.45 * nrow + 0.8)])
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.45)
        ax.axis("off")
        col = gcol[r.group]
        ax.add_patch(FancyBboxPatch((0.02, 0.02), 0.96, 1.41, boxstyle="round,pad=0.0,rounding_size=0.06", fc=t["surface"], ec=col, lw=2.2))
        ax.add_patch(FancyBboxPatch((0.02, 1.13), 0.96, 0.30, boxstyle="round,pad=0.0,rounding_size=0.06", fc=col, ec=col, lw=0))
        o = ov.get((season, r.player_id, r.team_id), np.nan)
        ax.text(0.08, 1.28, f"{int(o) if np.isfinite(o) else '–'}", fontsize=19, fontweight="bold", color="white", va="center")
        ax.text(0.08, 1.165, "OVR", fontsize=6.5, color="white", va="center")
        ax.text(0.93, 1.28, r.group, fontsize=12, fontweight="bold", color="white", ha="right", va="center")
        ax.text(0.93, 1.165, f"#{int(r.rank_overall)} overall · #{int(r.rank_in_group)} {r.group}", fontsize=6.5, color="white", ha="right", va="center")
        ax.add_patch(Circle((0.5, 0.88), 0.17, fc=t["mid"], ec=col, lw=1.6))
        ax.text(0.5, 0.88, initials(r.player_name), fontsize=17, fontweight="bold", color=t["ink"], ha="center", va="center")
        ax.text(0.5, 0.63, r.player_name, fontsize=9.5, fontweight="semibold", ha="center", color=t["ink"])
        ax.text(0.5, 0.55, f"{r.team} · age {int(r.age)} · {int(r.minutes):,} min", fontsize=7, ha="center", color=t["muted"])
        sc = f"{r.score_par38:+.1f}"
        rng = f" [{r.score_lo90:+.1f}, {r.score_hi90:+.1f}]" if np.isfinite(r.score_lo90) else ""
        ax.text(0.5, 0.45, f"Forecast PAR / 38: {sc}{rng}", fontsize=7.5, ha="center", color=t["ink"])
        ax.text(0.5, 0.37, f"Plays like: {r.plays_like or '–'}", fontsize=7, ha="center", color=t["muted"])
        u = "–" if not np.isfinite(r.unusualness_pct) else f"{r.unusualness_pct:.0f}"
        tv = "–" if not np.isfinite(r.turnovers_pct) else f"{r.turnovers_pct:.0f}"
        ax.text(0.5, 0.29, f"Risk: unusual {u}th · turnovers {tv}th pct", fontsize=7, ha="center", color=t["muted"])
        fl = list(r.reliability_flags)
        import textwrap
        ftxt = chr(10).join(textwrap.wrap(("Flags: " + "; ".join(fl)) if fl else "no reliability flags", 52)[:2])
        ax.text(0.5, 0.185, ftxt, fontsize=6.2, ha="center", va="center", color=t["muted"])
        ax.text(0.5, 0.07, "Market value: ________", fontsize=6.8, ha="center", color=t["faint"])
    fig.text(0.01, 1 - 0.35 / (3.45 * nrow + 0.8), f"Diamonds {season}: age <= 24, 900+ minutes, outside the top six; ranked by forecast PAR per 38 "
                                                    "(M0 shrinkage forecast). Top 10 overall + top 5 per position.", fontsize=11, fontweight="semibold")
    return style.save(fig, OUT / f"diamonds_cards_{season}.png", style.footer_text(dv, MV, season, len(D), "diamonds"))


def build(open_browser=True):
    from build_player_tables import data_version
    import matplotlib.pyplot as plt
    dv = data_version()
    OUT.mkdir(parents=True, exist_ok=True)
    new = []
    with style.theme("light"):
        new.append((fit_chart(dv), "League points vs goal difference, 40 development team-seasons: OLS fit (b) with its 95% interval, "
                                   "the league points-per-goal rule of thumb and the Poisson match-level check."))
        new.append((team_chart(dv), "Squad PAR + 20 replacement-level points vs actual points per development season (correlation and "
                                    "mean absolute error); k = amendment 1."))
        for s in ("2025-26", "2024-25", "2026-27"):
            new.append((leaderboard(dv, s), f"Top 20 points above replacement, {s}{' rounds 1-10 (partial)' if s == par.CUR else ''}, "
                                            "90% intervals (match bootstrap + uncertainty in b and k)."))
        for s in ("2025-26", "2024-25"):
            new.append((per_club(dv, s), f"Each club's top five PAR players, {s}, clubs in table order."))
        new.append((diamond_cards(dv), "Diamonds 2025-26 as game-style cards (initials badges): OVR, forecast PAR per 38 with 90% "
                                       "interval, plays-like role, risk percentiles, reliability flags, empty market-value field."))
    man = bv.Manifest(dv)
    with (bv.OUT / "manifest.csv").open(encoding="utf-8") as fh:
        old = [r for r in csv.DictReader(fh) if r["section"] != "par"]
    for p, cap in new:
        man.add(p, "static", "par", MV, cap, "2024-27 r1-10")
    man.rows = old + man.rows
    man.write()
    gallery = bv.write_gallery(man, dv, MV)
    if open_browser:
        try:
            os.startfile(str(gallery))
        except Exception:
            pass
    plt.close("all")
    return [Path(p).name for p, _ in new]


if __name__ == "__main__":
    print(build(open_browser="--no-open" not in sys.argv))
