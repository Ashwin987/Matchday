"""pv-v1.1 visuals (reports/visuals/pv_v1_1/): the PV visuals that use player values, rebuilt on RATING values, plus
outcome-based (match) vs rating values for the top players. Added to the shared gallery (earlier sections kept).

    python src/viz/build_pv_v11_visuals.py [--no-open]

Game-description visuals (match timeline, goal build-up, value surface) stay in reports/visuals/pv/ (pv-v1 match values).
"""
import csv
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))
import pv_v11 as pv  # noqa: E402
from viz import build_pv_visuals as bpv, style  # noqa: E402
from viz import build_visuals as bv  # noqa: E402

OUT = bv.OUT / "pv_v1_1"
MV = pv.VERSION
SEASON = bpv.SEASON
GROUPS = ["centre-back", "full-back", "defensive midfield", "central midfield", "attacking midfield", "wide midfield",
          "winger", "forward", "goalkeeper"]


def load():
    av = pd.read_parquet(pv.OUT / "action_values.parquet")
    pl = pd.read_parquet(pv.OUT / "player_season_pv.parquet")
    return av, pl


def top_players(pl, dv):
    import matplotlib.pyplot as plt  # noqa: F401
    th, cols = style.THEMES["light"], style.palette("light")
    q = pl[(pl.season == SEASON) & ~pl.small_sample & (pl.position_group != "unknown")]
    groups = [g for g in GROUPS if g in set(q.position_group)]
    fig = style.figure((13.333, 7.4 if len(groups) <= 8 else 10.6))
    rows = int(np.ceil(len(groups) / 4))
    for i, g in enumerate(groups):
        ax = fig.add_axes([0.155 + (i % 4) * 0.245, 1 - 0.16 - (i // 4 + 1) * (0.78 / rows) + 0.06, 0.095, 0.78 / rows - 0.1])
        t = q[q.position_group == g].nlargest(8, "rating_value_per90").iloc[::-1]
        yy = np.arange(len(t))
        ax.errorbar(t.rating_value_per90, yy, xerr=[t.rating_value_per90 - t.rating_value_lo_per90,
                                                     t.rating_value_hi_per90 - t.rating_value_per90],
                    fmt="o", color=cols[0], ecolor=th["faint"], ms=4, lw=1.2, capsize=0)
        ax.set_yticks(yy, [f"{n} ({tm})" for n, tm in zip(t.player_name, t.team)], fontsize=7)
        ax.set_title(g, fontsize=9, loc="left")
        ax.tick_params(axis="x", labelsize=7)
        ax.axvline(0, color=th["axis"], lw=0.8)
    fig.text(0.02, 0.95, f"Top players by rating value per 90 (pv-v1.1), {SEASON} (900+ minutes), with 90% intervals",
             fontsize=11.5, fontweight="semibold", color=th["ink"])
    fig.text(0.02, 0.915, "Shots valued by xG, restarts against a dead-ball baseline, own goals excluded. Intervals: 50 refits "
             "on resampled development matches. Out-of-fold values.", fontsize=8.5, color=th["muted"])
    return style.save(fig, OUT / f"top_players_by_position_{SEASON}.png", style.footer_text(dv, MV, SEASON, None))


def match_vs_rating(pl, dv):
    th, cols = style.THEMES["light"], style.palette("light")
    q = pl[(pl.season == SEASON) & ~pl.small_sample & (pl.position_group != "unknown")]
    sel = pd.concat([q.nlargest(15, "rating_value_per90"), q.nlargest(15, "match_value_per90")]).drop_duplicates(
        ["player_id", "team_id"]).sort_values("rating_value_per90")
    fig = style.figure((11.5, 0.27 * len(sel) + 2.0))
    ax = fig.add_axes([0.30, 0.09, 0.66, 0.80])
    yy = np.arange(len(sel))
    ax.hlines(yy, sel.match_value_per90, sel.rating_value_per90, color=th["faint"], lw=1.2)
    ax.scatter(sel.match_value_per90, yy, color=cols[1], s=26, label="outcome-based (match) value, pv-v1", zorder=3)
    ax.scatter(sel.rating_value_per90, yy, color=cols[0], s=26, label="rating value, pv-v1.1", zorder=3)
    r_rank = q.rating_value_per90.rank(ascending=False)
    m_rank = q.match_value_per90.rank(ascending=False)
    lab = [f"{n} ({t}, {p}) · #{int(m_rank[i])} → #{int(r_rank[i])}" for i, n, t, p in
           zip(sel.index, sel.player_name, sel.team, sel.position_group)]
    ax.set_yticks(yy, lab, fontsize=7.6)
    ax.set_xlabel("value per 90", fontsize=8.5)
    ax.axvline(0, color=th["axis"], lw=0.8)
    ax.legend(fontsize=8, loc="upper left", frameon=False)
    fig.text(0.02, 0.965, f"Top players under outcome-based vs rating values, {SEASON} (900+ minutes)",
             fontsize=11.5, fontweight="semibold", color=th["ink"])
    fig.text(0.02, 0.935, "Players in either top 15. Labels give the rank under match values → rank under rating values.",
             fontsize=8.5, color=th["muted"])
    return style.save(fig, OUT / f"match_vs_rating_top_{SEASON}.png", style.footer_text(dv, MV, SEASON, len(sel), "players"))


def build(open_browser=True):
    from build_player_tables import data_version
    import matplotlib.pyplot as plt
    dv = data_version()
    OUT.mkdir(parents=True, exist_ok=True)
    av, pl = load()
    new = []
    with style.theme("light"):
        p = top_players(pl, dv)
        new.append((p, "static", f"Top players by rating value per 90 per position group, {SEASON}, with 90% intervals.", SEASON))
        p = match_vs_rating(pl, dv)
        new.append((p, "static", f"Top players under outcome-based (pv-v1) vs rating (pv-v1.1) values, {SEASON}.", SEASON))
    # the action explorer on rating values (same page builder as pv-v1)
    m = pd.read_parquet(bv.CLEAN / "matches_all.parquet", columns=["match_id", "home_team", "away_team", "home_score", "away_score"])
    a2 = av.rename(columns={"rating_value": "value", "rating_offensive": "offensive"})
    p2 = pl.rename(columns={"rating_value_per90": "value_per90", "rating_value_lo_per90": "value_lo_per90",
                            "rating_value_hi_per90": "value_hi_per90"})
    old_out, old_mv = bpv.OUT, bpv.MV
    bpv.OUT, bpv.MV = OUT, MV
    try:
        p = bpv.action_explorer(a2, p2, m, dv)
    finally:
        bpv.OUT, bpv.MV = old_out, old_mv
    html = p.read_text(encoding="utf-8").replace("pv-v1 value", "pv-v1.1 rating value")
    p.write_text(html, encoding="utf-8")
    new.append((p, "interactive", f"Action explorer ({SEASON}) on pv-v1.1 rating values.", SEASON))

    man = bv.Manifest(dv)
    with (bv.OUT / "manifest.csv").open(encoding="utf-8") as fh:
        old = [r for r in csv.DictReader(fh) if r["section"] != "pv_v1_1"]
    for p, kind, cap, season in new:
        man.add(p, kind, "pv_v1_1", MV, cap, season)
    man.rows = old + man.rows
    man.write()
    gallery = bv.write_gallery(man, dv, MV)
    if open_browser:
        try:
            os.startfile(str(gallery))
        except Exception:
            pass
    plt.close("all")
    return [Path(p).name for p, *_ in new]


if __name__ == "__main__":
    print(build(open_browser="--no-open" not in sys.argv))
