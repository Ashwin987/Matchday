"""PAR v2, transitions and promising-attacks visuals (reports/visuals/par_v2/), added to the shared gallery.

    python src/viz/build_par_v2_visuals.py [--no-open]

1. Team rest-defence table per development season (actual - expected per 100 turnovers; composite rank).
2. Bruno Fernandes' turnovers coloured by what happened next (shot conceded / opponent reached the final third / won back
   within 5 s / other), one panel per development season.
3. Bruno's promising attacks ended (threshold chosen by reliability): where his ending action was, size = P(scores) reached.
4. Actual vs expected scatters with named players labelled: counter-press regains and promising attacks ended.
Event data show on-ball actions only; the defending shape without the ball is not observed.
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
import par_v2  # noqa: E402
import promising as pr  # noqa: E402
import transitions as tr  # noqa: E402
from viz import build_visuals as bv, pitch, style  # noqa: E402

OUT = bv.OUT / "par_v2"
MV = "transitions-v1 / promising-v1 (pv-v1.2, xg-v1.2)"
BRUNO = 123761
NOTE = "On-ball events only: the defending team's shape without the ball is not observed."


def named_ids():
    U = pd.read_parquet(par_v2.ROOT / "data" / "positions_v2" / "units.parquet", columns=["player_id", "player_name"]).drop_duplicates("player_id")
    want = set(par_v2.rules()["step4_promising"]["named"])
    return {int(p): n for p, n in zip(U.player_id, U.player_name) if n in want}


def rest_table(dv, season):
    S = pd.read_parquet(tr.OUT / "team_season.parquet")
    d = S[S.season == season].sort_values("rest_defence_score", ascending=False).reset_index(drop=True)
    t = style.THEMES["light"]
    cols = ["#", "Team", "Score", "Won back 5 s", "Progression m", "Reached box", "npxG conceded", "Turnovers"]
    rows = [[str(i + 1), r.team, f"{r.rest_defence_score:+.2f}", f"{r.above_regain5:+.1f}", f"{r.above_progression_m * 1:+.0f}",
             f"{r.above_box:+.1f}", f"{r.above_xg_a:+.2f}", f"{int(r.n):,}"] for i, r in d.iterrows()]
    fig = style.figure((10.5, 0.3 * len(rows) + 1.6))
    ax = fig.add_axes((0.02, 0.1, 0.96, 0.8))
    ax.axis("off")
    tb = ax.table(cellText=rows, colLabels=cols, cellLoc="center", colLoc="center", bbox=(0, 0, 1, 1),
                  colWidths=[0.05, 0.2, 0.1, 0.12, 0.13, 0.12, 0.13, 0.1])
    tb.auto_set_font_size(False)
    tb.set_fontsize(8.5)
    for (i, j), c in tb.get_celld().items():
        c.set_edgecolor(t["grid"])
        if i == 0:
            c.set_text_props(fontweight="semibold")
            c.set_facecolor(t["mid"])
        if j == 1:
            c.set_text_props(ha="left")
    ax.set_title(f"Rest defence after own turnovers, {season}: actual minus expected per 100 turnovers", loc="left", fontsize=11)
    fig.text(0.01, 0.035, "Score = mean z of: won back within 5 s (+), opponent progression (-), reached box (-), npxG conceded (-). Progression in "
                         "metres per 100 turnovers. " + NOTE, fontsize=7.2, color=t["muted"])
    return style.save(fig, OUT / f"rest_defence_table_{season}.png", style.footer_text(dv, MV, season, len(d), "teams"))


def bruno_turnovers(dv):
    T = tr.with_expected()
    T = T[(T.player_id == BRUNO) & T.season.isin(tr.DEV)]
    t, pal = style.THEMES["light"], style.palette("light")
    cat = np.select([T.shot_a == 1, T.final_third == 1, T.regain5 == 1], ["shot conceded", "opponent reached final third", "won back within 5 s"], "other")
    cols = {"other": t["axis"], "won back within 5 s": pal[2], "opponent reached final third": pal[1], "shot conceded": pal[7]}
    fig = style.figure((12.5, 5.2))
    axs = fig.subplots(1, 2)
    for ax, s in zip(axs, tr.DEV):
        m0 = (T.season == s).values
        pitch.draw_pitch(ax, "full", "horizontal", "light")
        for c in ["other", "won back within 5 s", "opponent reached final third", "shot conceded"]:
            m = m0 & (cat == c)
            ax.scatter(T.x.values[m], T.y.values[m], s=14 if c == "other" else 22, color=cols[c], alpha=0.75, lw=0.3, edgecolor=t["surface"],
                       label=f"{c} ({int(m.sum())})", zorder=3 if c != "other" else 2)
        ax.set_title(f"{s}: {int(m0.sum())} turnovers followed by an opponent possession", fontsize=10)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=2, fontsize=7.5)
    fig.suptitle("Bruno Fernandes: what happened after he lost the ball (next 10 s or the opponent's possession)", x=0.01, ha="left",
                 fontsize=12, fontweight="semibold")
    fig.text(0.01, 0.9, "Precedence: shot conceded > opponent reached the final third > won back within 5 s > other. Attacking left to right. "
                        + NOTE, fontsize=8, color=t["muted"])
    fig.subplots_adjust(left=0.01, right=0.99, top=0.83, bottom=0.14, wspace=0.05)
    return style.save(fig, OUT / "bruno_turnovers_what_next.png", style.footer_text(dv, MV, "2024-25 + 2025-26", len(T), "turnovers"))


def bruno_promising(dv):
    th = json.loads((pr.OUT / "threshold.json").read_text(encoding="utf-8"))["chosen"]
    I = pd.read_parquet(pr.OUT / "involvements.parquet")
    I = I[(I.player_id == BRUNO) & (I.max_p >= th) & ~I.has_shot.astype(bool) & I.season.isin(pr.DEV)]
    t, pal = style.THEMES["light"], style.palette("light")
    fig = style.figure((12.5, 5.2))
    axs = fig.subplots(1, 2)
    for ax, s in zip(axs, pr.DEV):
        d = I[I.season == s]
        pitch.draw_pitch(ax, "full", "horizontal", "light")
        e = d[d.ended == 1]
        o = d[d.ended == 0]
        ax.scatter(o.x, o.y, s=8, color=t["axis"], alpha=0.6, label=f"his last action, attack went on ({len(o)})", zorder=2)
        ax.scatter(e.x, e.y, s=10 + 250 * e.max_p.clip(upper=0.4), color=pal[7], alpha=0.8, lw=0.3, edgecolor=t["surface"],
                   label=f"he ended it ({len(e)})", zorder=3)
        ax.set_title(f"{s}: {len(d)} promising possessions he was involved in", fontsize=10)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=2, fontsize=7.5)
    fig.suptitle(f"Bruno Fernandes: promising attacks ended (P(scores) reached {th}, no shot)", x=0.01, ha="left", fontsize=12, fontweight="semibold")
    fig.text(0.01, 0.9, "Red = his failed action or turnover was his team's last action of the possession; size = highest P(scores) the attack "
                        "reached. Attacking left to right.", fontsize=8, color=t["muted"])
    fig.subplots_adjust(left=0.01, right=0.99, top=0.83, bottom=0.14, wspace=0.05)
    return style.save(fig, OUT / "bruno_promising_attacks_ended.png", style.footer_text(dv, MV, "2024-25 + 2025-26", len(I), "involvements"))


def scatter(dv, P, x, y, xl, yl, title, fname, season="2025-26", unit="player-seasons"):
    d = P[P.season == season]
    nm = named_ids()
    t, pal = style.THEMES["light"], style.palette("light")
    fig = style.figure((8.6, 7.0))
    ax = fig.add_subplot(111)
    lim = (min(d[x].min(), d[y].min()), max(d[x].max(), d[y].max()))
    pad = (lim[1] - lim[0]) * 0.05
    lim = (lim[0] - pad, lim[1] + pad)
    ax.plot(lim, lim, color=t["faint"], ls="--", lw=1, zorder=1)
    isn = d.player_id.isin(nm).values
    ax.scatter(d[x][~isn], d[y][~isn], s=16, color=t["axis"], zorder=2, label=f"outfield players, {season} (900+ min)")
    ax.scatter(d[x][isn], d[y][isn], s=40, color=pal[0], zorder=3, label="named players")
    style.place_labels(ax, d[x][isn].values, d[y][isn].values, [style.short_name(nm[p]) for p in d.player_id[isn]], fontsize=8)
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel(xl)
    ax.set_ylabel(yl)
    ax.set_title(title)
    ax.legend(loc="upper left", fontsize=8)
    fig.text(0.01, 0.035, "Above the dashed line = more than expected (out-of-fold expectation). " + NOTE, fontsize=7.2, color=t["muted"])
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    return style.save(fig, OUT / fname, style.footer_text(dv, MV, season, len(d), unit))


def build(open_browser=True):
    from build_player_tables import data_version
    import matplotlib.pyplot as plt
    dv = data_version()
    OUT.mkdir(parents=True, exist_ok=True)
    Pt = pd.read_parquet(tr.OUT / "player_season.parquet")
    Pp = pd.read_parquet(pr.OUT / "player_season.parquet")
    new = []
    with style.theme("light"):
        for s in ("2025-26", "2024-25"):
            new.append((rest_table(dv, s), f"Rest defence table {s}: actual minus expected per 100 own turnovers (won back within 5 s, "
                                           "opponent progression, reached box, npxG conceded) and the composite rank."))
        new.append((bruno_turnovers(dv), "Bruno Fernandes' turnovers coloured by what happened next (shot conceded / opponent reached "
                                         "the final third / won back within 5 s / other)."))
        new.append((bruno_promising(dv), "Bruno Fernandes' promising attacks ended: his last actions in promising possessions; red = "
                                         "his failed action or turnover ended it."))
        new.append((scatter(dv, Pt, "exp_regain5_rate", "regain5_rate", "Expected regains within 5 s per 100 turnovers",
                            "Actual regains within 5 s per 100 turnovers", "Counter-press after his own turnovers: actual vs expected",
                            "transitions_regain_actual_vs_expected.png"),
                    "Regains within 5 s of the player's own turnovers, actual vs expected per 100 turnovers, 2025-26; named players labelled."))
        new.append((scatter(dv, Pp, "exp_p90", "ended_p90", "Expected promising attacks ended per 90", "Actual promising attacks ended per 90",
                            "Promising attacks ended: actual vs expected", "promising_actual_vs_expected.png"),
                    "Promising attacks ended per 90, actual vs expected, 2025-26; named players labelled."))
    man = bv.Manifest(dv)
    with (bv.OUT / "manifest.csv").open(encoding="utf-8") as fh:
        old = [r for r in csv.DictReader(fh) if r["section"] != "par_v2"]
    for p, cap in new:
        man.add(p, "static", "par_v2", MV, cap, "2024-25 + 2025-26")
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
