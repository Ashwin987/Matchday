"""Mover-test visuals (reports/visuals/movers/), added to the shared gallery.

    python src/viz/build_mover_visuals.py [--no-open]

M1 is EXPLORATORY (not pre-registered) everywhere it appears.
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
import system_fit_movers as smv  # noqa: E402
from viz import build_visuals as bv, style  # noqa: E402

OUT = bv.OUT / "movers"
MV = "system-fit-v1"
Y = "y1_rating_p90"
METHODS = ["M0 (kept)", "B1", "B2", "B3", "M1 (EXPLORATORY)"]
LABEL = {"M0 (kept)": "M0 (kept model)", "B1": "B1: pre-move per 90", "B2": "B2: new team's role average",
         "B3": "B3: movers-only regression", "M1 (EXPLORATORY)": "M1 + new team's style (EXPLORATORY)"}


def load():
    r = json.loads((smv.OUT / "results.json").read_text(encoding="utf-8"))
    d = pd.read_csv(smv.OUT / "per_mover.csv")
    return r, d[d.y == Y].reset_index(drop=True)


def rmse_chart(r, dv):
    th, cols = style.THEMES["light"], style.palette("light")
    scopes = [("pooled (PRIMARY, 52 movers)", r["primary"], r["exploratory_M1"][Y]["pooled_vs_baselines"]),
              ("2024-25 -> 2025-26 (30)", r["secondary"][Y]["2024-25 -> 2025-26"], r["exploratory_M1"][Y]["2024-25 -> 2025-26"]),
              ("2025-26 -> 2026-27 (22, UNDERPOWERED)", r["secondary"][Y]["2025-26 -> 2026-27"],
               r["exploratory_M1"][Y]["2025-26 -> 2026-27"])]
    fig = style.figure((13.333, 5.6))
    for k, (title, c, e) in enumerate(scopes):
        ax = fig.add_axes([0.16 + k * 0.29, 0.13, 0.22, 0.68])
        vals = {**c["rmse"], "M1 (EXPLORATORY)": e["rmse"]["M1 (EXPLORATORY)"]}
        ci = {**c["rmse_ci95"], "M1 (EXPLORATORY)": e["rmse_ci95"]["M1 (EXPLORATORY)"]}
        yy = np.arange(len(METHODS))[::-1]
        for i, m in zip(yy, METHODS):
            col = cols[0] if m == "M0 (kept)" else (cols[1] if m.startswith("M1") else th["muted"])
            ax.hlines(i, ci[m][0], ci[m][1], color=th["faint"], lw=1.6)
            ax.scatter(vals[m], i, s=30, color=col, zorder=3, marker="D" if m.startswith("M1") else "o")
            ax.annotate(f"{vals[m]:.4f}", (ci[m][1], i), xytext=(4, -3), textcoords="offset points", fontsize=7, color=th["muted"])
        ax.set_yticks(yy, [LABEL[m] for m in METHODS] if k == 0 else [""] * len(METHODS), fontsize=7.5)
        verdict = "SUCCESS" if c["success"] else "FAILURE"
        ax.set_title(f"{title}\nM0 - best ({c['best_baseline']}): {c['diff_vs_best']:+.4f} "
                     f"[{c['diff_ci95'][0]:+.4f}, {c['diff_ci95'][1]:+.4f}] -> {verdict}", fontsize=8, loc="left")
        ax.tick_params(axis="x", labelsize=7)
        ax.set_xlabel("minutes-weighted RMSE, rating value per 90", fontsize=7.5)
    fig.text(0.02, 0.955, "Mover test (pre-registered), outcome 1: RMSE by method with 95% bootstrap intervals", fontsize=11.5,
             fontweight="semibold", color=th["ink"])
    fig.text(0.02, 0.925, "2,000 resamples of movers (seed 20252). Registered rule: SUCCESS needs lower RMSE than B1, B2 and B3 AND "
             "the 95% interval of RMSE(M0) - RMSE(best baseline) entirely below 0. Diamond: M1, EXPLORATORY (not registered).",
             fontsize=8, color=th["muted"])
    return style.save(fig, OUT / "mover_rmse_by_method.png", style.footer_text(dv, MV, "movers 2025-26, 2026-27", 52, "movers"))


def pred_vs_actual(d, dv):
    th, cols = style.THEMES["light"], style.palette("light")
    fig = style.figure((13.333, 4.4))
    lo = min(d.actual.min(), d[METHODS].min().min()) - 0.02
    hi = max(d.actual.max(), d[METHODS].max().max()) + 0.02
    for k, m in enumerate(METHODS):
        ax = fig.add_axes([0.05 + k * 0.19, 0.15, 0.15, 0.62])
        for w, mk in [("2024-25 -> 2025-26", "o"), ("2025-26 -> 2026-27", "^")]:
            g = d[d.window == w]
            ax.scatter(g[m], g.actual, s=16, marker=mk, color=cols[1] if m.startswith("M1") else cols[0], alpha=0.8,
                       label=w if k == 0 else None)
        ax.plot([lo, hi], [lo, hi], color=th["axis"], lw=0.8)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_title(LABEL[m], fontsize=7.8, loc="left")
        ax.tick_params(labelsize=6.5)
        ax.set_xlabel("predicted", fontsize=7)
        if k == 0:
            ax.set_ylabel("actual post-move value per 90", fontsize=7)
    fig.axes[0].legend(fontsize=6.5, frameon=False, loc="upper left")
    fig.text(0.02, 0.93, "Mover test, outcome 1: predicted vs actual post-move rating value per 90, by method", fontsize=11.5,
             fontweight="semibold", color=th["ink"])
    fig.text(0.02, 0.88, "52 outfield movers (goalkeepers are outside the registered units). Diagonal = perfect prediction. "
             "M1 is EXPLORATORY.", fontsize=8, color=th["muted"])
    return style.save(fig, OUT / "mover_predicted_vs_actual.png", style.footer_text(dv, MV, "movers", len(d), "movers"))


def dumbbell(d, dv):
    th, cols = style.THEMES["light"], style.palette("light")
    q = d.sort_values(["window", "actual"]).reset_index(drop=True)
    wins = ["2024-25 -> 2025-26", "2025-26 -> 2026-27"]
    n = [int((q.window == w).sum()) for w in wins]
    H = 0.2 * len(q) + 3.0
    fig = style.figure((11.5, H))
    lo = min(q[["pre_move", "M0 (kept)", "actual"]].min()) - 0.02
    hi = max(q[["pre_move", "M0 (kept)", "actual"]].max()) + 0.02
    top, gap, bottom = 1 - 1.15 / H, 0.75 / H, 0.55 / H
    unit = (top - bottom - gap) / len(q)
    y0 = top
    for k, w in enumerate(wins):
        g = q[q.window == w].reset_index(drop=True)
        h = unit * len(g)
        ax = fig.add_axes([0.33, y0 - h, 0.63, h])
        y0 = y0 - h - gap
        yy = np.arange(len(g))[::-1]
        ax.hlines(yy, g[["pre_move", "M0 (kept)", "actual"]].min(1), g[["pre_move", "M0 (kept)", "actual"]].max(1),
                  color=th["faint"], lw=1.1)
        ax.scatter(g.pre_move, yy, s=18, color=th["muted"], label="pre-move value (B1)", zorder=3)
        ax.scatter(g["M0 (kept)"], yy, s=18, color=cols[0], label="M0 prediction", zorder=3)
        ax.scatter(g.actual, yy, s=22, color=cols[1], marker="D", label="actual post-move", zorder=3)
        ax.set_yticks(yy, [f"{a} ({o} → {t})" for a, o, t in zip(g.player_name, g.old_team, g.new_team)], fontsize=6.8)
        ax.set_ylim(-0.7, len(g) - 0.3)
        ax.set_xlim(lo, hi)
        ax.axvline(0, color=th["axis"], lw=0.6)
        ax.tick_params(axis="x", labelsize=7)
        title = w.replace("->", "→") + (" (rounds 1-10; UNDERPOWERED)" if k else "")
        ax.set_title(f"{title}: {len(g)} movers", fontsize=8.5, loc="left")
        if k == 1:
            ax.set_xlabel("rating value per 90", fontsize=8)
    h_, l_ = fig.axes[0].get_legend_handles_labels()
    fig.legend(h_, l_, fontsize=7.5, frameon=False, loc="upper right", ncol=3, bbox_to_anchor=(0.96, 1 - 0.45 / H))
    fig.text(0.02, 1 - 0.35 / H, "Each mover: pre-move value, M0 prediction and actual post-move value (outcome 1)", fontsize=11.5,
             fontweight="semibold", color=th["ink"])
    return style.save(fig, OUT / "mover_dumbbell.png", style.footer_text(dv, MV, "movers", len(q), "movers"))


def build(open_browser=True):
    from build_player_tables import data_version
    import matplotlib.pyplot as plt
    dv = data_version()
    OUT.mkdir(parents=True, exist_ok=True)
    r, d = load()
    new = []
    with style.theme("light"):
        new.append((rmse_chart(r, dv), "Mover test (pre-registered): RMSE by method with bootstrap intervals; M1 exploratory."))
        new.append((pred_vs_actual(d, dv), "Mover test: predicted vs actual post-move value, by method."))
        new.append((dumbbell(d, dv), "Mover test: pre-move value, M0 prediction and actual for each of the 52 movers."))
    man = bv.Manifest(dv)
    with (bv.OUT / "manifest.csv").open(encoding="utf-8") as fh:
        old = [row for row in csv.DictReader(fh) if row["section"] != "movers"]
    for p, cap in new:
        man.add(p, "static", "movers", MV, cap, "2025-27")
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
