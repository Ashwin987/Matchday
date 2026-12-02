"""Turnover danger visuals (reports/visuals/turnover_danger/), added to the shared gallery.

    python src/viz/build_turnover_danger_visuals.py [--no-open]

1. Bruno Fernandes' turnovers, coloured by what followed in the rest of the opponent's possession (no shot / shot / goal),
   size = npxG conceded (one map per season).
2. Actual vs expected npxG conceded after turnovers per 90, every player in Bruno's positions v2 group (named players labelled).
3. PV gap (actual npxG within 10 actions minus pv-v1.2 P(concede), per 100 turnovers) vs usage, development seasons.
Development seasons use out-of-fold expectations; 2026-27 rounds 1-10 are descriptive only.
"""
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))
import turnover_danger as td  # noqa: E402
from viz import build_visuals as bv, pitch, style  # noqa: E402

OUT = bv.OUT / "turnover_danger"
MV = "turnover-danger-v1"
BRUNO = 123761
SEASONS = ["2024-25", "2025-26", "2026-27"]


def season_label(s):
    return f"{s} rounds 1-10 (descriptive)" if s == td.TEST else s


def bruno_map(dv):
    T = td.counted()
    T = T[T.player_id == BRUNO]
    t = style.THEMES["light"]
    pal = style.palette("light")
    fig = style.figure((13, 4.9))
    axs = fig.subplots(1, 3)
    for ax, s in zip(axs, SEASONS):
        d = T[T.season == s]
        pitch.draw_pitch(ax, "full", "horizontal", "light")
        cat = np.where(d.goal_a == 1, "goal", np.where(d.shot_a == 1, "shot", "no shot"))
        for c, col, z, lab in (("no shot", t["axis"], 2, "no opponent shot"), ("shot", pal[0], 3, "opponent shot"),
                               ("goal", pal[7], 4, "opponent goal")):
            m = cat == c
            size = 10 if c == "no shot" else 18 + 900 * d.xg_a.values[m]
            ax.scatter(d.x.values[m], d.y.values[m], s=size, color=col, alpha=0.55 if c == "no shot" else 0.85, lw=0.4,
                       edgecolor=t["surface"], zorder=z, label=f"{lab} ({int(m.sum())})")
        ax.set_title(f"{season_label(s)}: {len(d)} turnovers", fontsize=10)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=3, fontsize=7.2, handletextpad=0.2, columnspacing=0.8,
                  markerscale=0.8)
    fig.suptitle("Bruno Fernandes: his turnovers and what the opponent did with the ball (rest of their possession)",
                 x=0.01, ha="left", fontsize=12, fontweight="semibold")
    fig.text(0.01, 0.905, "Dot size = non-penalty xG of the opponent's shots after the turnover. Attacking left to right. "
                          "Turnovers: failed passes and take-ons, dispossessions, miscontrols, errors.", fontsize=8.5, color=t["muted"])
    fig.subplots_adjust(left=0.01, right=0.99, top=0.84, bottom=0.12, wspace=0.05)
    return style.save(fig, OUT / "bruno_fernandes_turnover_map.png", style.footer_text(dv, MV, "2024-25 to 2026-27 r1-10", len(T), "turnovers"))


def group_scatter(dv, season="2025-26"):
    P = pd.read_parquet(td.OUT / "player_season.parquet")
    grp = P[(P.player_id == BRUNO) & (P.season == season)].group.iloc[0]
    d = P[(P.season == season) & (P.group == grp)]
    t = style.THEMES["light"]
    pal = style.palette("light")
    fig = style.figure((8.6, 7.0))
    ax = fig.add_subplot(111)
    x, y = d.exp_xg_a_p90.values, d.xg_a_p90.values
    lim = (0, max(x.max(), y.max()) * 1.08)
    ax.plot(lim, lim, color=t["faint"], lw=1, ls="--", zorder=1)
    ax.text(lim[1] * 0.97, lim[1] * 0.99, "actual = expected", ha="right", va="top", fontsize=7.5, color=t["faint"], rotation=0)
    named = d.player_id.isin(td.NAMED).values
    ax.scatter(x[~named], y[~named], s=22, color=t["axis"], zorder=2, label=f"{grp} players, {season} (900+ min)")
    ax.scatter(x[named], y[named], s=40, color=pal[0], zorder=3, label="named players")
    b = d.player_id.values == BRUNO
    ax.scatter(x[b], y[b], s=70, facecolor="none", edgecolor=pal[7], lw=1.6, zorder=4, label="Bruno Fernandes")
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("Expected opponent npxG after his turnovers, per 90 (model of location, type, phase, state, styles)")
    ax.set_ylabel("Actual opponent npxG after his turnovers, per 90")
    ax.set_title(f"Actual vs expected danger after turnovers: {grp} group, {season}")
    style.place_labels(ax, x[named], y[named], [style.short_name(td.NAMED[p]) for p in d.player_id.values[named]], fontsize=8)
    ax.legend(loc="upper left", fontsize=8)
    fig.text(0.01, 0.03, "Window: the rest of the opponent's possession after the turnover. Above the line = more danger than expected "
                          "(out-of-fold expectation).", fontsize=7.5, color=t["muted"])
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    return style.save(fig, OUT / f"actual_vs_expected_{grp.replace('/', '_').lower()}_{season}.png",
                      style.footer_text(dv, MV, season, len(d), "player-seasons"))


def pvgap_chart(dv):
    G = pd.read_parquet(td.OUT / "pv_gap_player_season.parquet")
    res = json.loads((td.OUT / "pv_gap.json").read_text(encoding="utf-8"))
    d = G[G.season.isin(td.DEV)].dropna(subset=["usage"])
    t = style.THEMES["light"]
    pal = style.palette("light")
    fig = style.figure((8.6, 6.4))
    ax = fig.add_subplot(111)
    named = d.player_id.isin(td.NAMED).values
    ax.axhline(0, color=t["faint"], lw=1, zorder=1)
    ax.scatter(d.usage[~named] * 100, d.gap_npxg_per100[~named], s=14, color=t["axis"], zorder=2, label="player-season, 900+ min")
    ax.scatter(d.usage[named] * 100, d.gap_npxg_per100[named], s=36, color=pal[0], zorder=3, label="named players")
    # binned means by usage decile
    q = pd.qcut(d.usage, 10, labels=False, duplicates="drop")
    bm = d.groupby(q).agg(u=("usage", "mean"), g=("gap_npxg_per100", "mean"))
    ax.plot(bm.u * 100, bm.g, color=pal[1], lw=2, marker="o", ms=4, zorder=4, label="mean by usage decile")
    ax.set_xlabel("Usage (% of the team's on-ball actions while on the pitch)")
    ax.set_ylabel("PV gap per 100 turnovers\n(actual npxG within 10 actions minus pv P(concede))")
    c = res["gap_vs_usage"]["development"]["gap_npxg_per100"]
    ax.set_title("Does possession value underprice turnovers for high-usage players?")
    ax.text(0.99, 0.98, f"Spearman {c['spearman']:+.2f}, 90% interval [{c['interval90'][0]:+.2f}, {c['interval90'][1]:+.2f}]\n"
                        f"n = {c['n']} player-seasons, 2024-25 and 2025-26", transform=ax.transAxes, ha="right", va="top", fontsize=8.5,
            color=t["muted"])
    lims = np.percentile(d.gap_npxg_per100, [0.5, 99.5])
    ax.set_ylim(lims[0] - 0.3, lims[1] + 0.6)
    style.place_labels(ax, (d.usage[named] * 100).values, d.gap_npxg_per100[named].values,
                       [f"{style.short_name(td.NAMED[p])} {s[2:4]}/{s[5:]}" for p, s in zip(d.player_id[named], d.season[named])], fontsize=7)
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    return style.save(fig, OUT / "pv_gap_vs_usage.png", style.footer_text(dv, MV, "2024-25 + 2025-26", len(d), "player-seasons"))


def build(open_browser=True):
    from build_player_tables import data_version
    import matplotlib.pyplot as plt
    dv = data_version()
    OUT.mkdir(parents=True, exist_ok=True)
    new = []
    with style.theme("light"):
        new.append((bruno_map(dv), "Bruno Fernandes' turnovers by season, coloured by what followed in the opponent's possession "
                                   "(no shot / shot / goal), size = npxG conceded."))
        for s in ("2025-26", "2024-25"):
            new.append((group_scatter(dv, s), f"Actual vs expected opponent npxG after turnovers per 90, Bruno's positions v2 group, {s}; "
                                              "named players labelled (expected out-of-fold)."))
        new.append((pvgap_chart(dv), "PV gap (actual npxG within 10 actions minus pv-v1.2 P(concede), per 100 turnovers) vs usage, "
                                     "development seasons, with the Spearman correlation and 90% interval."))
    man = bv.Manifest(dv)
    with (bv.OUT / "manifest.csv").open(encoding="utf-8") as fh:
        old = [r for r in csv.DictReader(fh) if r["section"] != "turnover_danger"]
    for p, cap in new:
        man.add(p, "static", "turnover_danger", MV, cap, "2024-27 r1-10")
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
