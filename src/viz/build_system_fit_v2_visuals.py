"""System fit v2 visuals (reports/visuals/system_fit_v2/), added to the shared gallery. Development data only.

    python src/viz/build_system_fit_v2_visuals.py [--no-open]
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
import system_fit as sf  # noqa: E402
import system_fit_v2 as v2  # noqa: E402
from viz import build_visuals as bv, style  # noqa: E402

OUT = bv.OUT / "system_fit_v2"
MV = "system-fit-v2"
ROLE_NAMES = json.loads((sf.ROOT / "data" / "roles" / "role_names_draft.json").read_text(encoding="utf-8"))["names"]
AXN = {1: "possession vs direct", 2: "defensive height"}
Y1 = v2.Y1


def point():
    return json.loads((v2.OUT / "point.json").read_text())


def strength_tag(p, k):
    F = p["first_stage_F"][f"own{k}"][f"axis{k}_instruments"]
    return f"F = {F:.1f}, {'STRONG' if F >= 10 else 'WEAK'}"


def first_stage(dv):
    th, cols = style.THEMES["light"], style.palette("light")
    f = v2.load()
    spec = v2.Spec(f)
    p = point()
    fig = style.figure((13.333, 5.6))
    C, _ = spec.controls(f)
    for k in v2.AX:
        own, b = spec.z(f, f"axis{k}_lpo"), spec.z(f, f"b{k}")
        d = pd.DataFrame({"own": own, "b": b, "ts": f.team_season.values})
        d["own_w"] = d.own - d.groupby("ts").own.transform("mean")      # within team-season
        d["b_w"] = d.b - d.groupby("ts").b.transform("mean")
        d["own_p"] = own - C @ np.linalg.lstsq(C, own, rcond=None)[0]   # after ALL registered controls (what the F uses)
        d["b_p"] = b - C @ np.linalg.lstsq(C, b, rcond=None)[0]
        for j, (xc, yc, lab) in enumerate([("b", "own", "raw"), ("b_w", "own_w", "within team-season"),
                                           ("b_p", "own_p", "after all controls")]):
            ax = fig.add_axes([0.05 + (3 * (k - 1) + j) * 0.162, 0.14, 0.13, 0.6])
            d["bin"] = pd.qcut(d[xc], 20, labels=False, duplicates="drop")
            g = d.groupby("bin").agg(x=(xc, "mean"), y=(yc, "mean"), se=(yc, lambda s: s.std() / np.sqrt(len(s))))
            ax.errorbar(g.x, g.y, yerr=1.96 * g.se, fmt="o", ms=3.5, color=cols[0], ecolor=th["faint"], lw=1)
            c = np.polyfit(d[xc], d[yc], 1)
            xs = np.linspace(g.x.min(), g.x.max(), 10)
            ax.plot(xs, np.polyval(c, xs), color=cols[1], lw=1.2)
            ax.axhline(0, color=th["axis"], lw=0.6)
            ax.set_title(f"axis {k}: {AXN[k]}\n{lab} (slope {c[0]:+.3f})", fontsize=8.3, loc="left")
            ax.set_xlabel(f"opponent's pre-match b on axis {k} (SD)", fontsize=7.3)
            if j == 0:
                ax.set_ylabel("own team's in-match style (SD, player removed)", fontsize=7.3)
            ax.tick_params(labelsize=6.8)
    fig.text(0.02, 0.955, "First stage: does the opponent's 'effect on opponents' move the team's in-match style?", fontsize=11.5,
             fontweight="semibold", color=th["ink"])
    fig.text(0.02, 0.925, f"20 bins of the instrument, means with 95% intervals. The controls (above all the opponent's own style a) "
             f"absorb most of b: the registered rule gives axis 1 {strength_tag(p, 1)}; axis 2 {strength_tag(p, 2)}.",
             fontsize=8, color=th["muted"])
    return style.save(fig, OUT / "first_stage_strength.png", style.footer_text(dv, MV, "2024-25, 2025-26", len(f), "player-matches"))


def role_effects(dv):
    th, cols = style.THEMES["light"], style.palette("light")
    p = point()
    iv = pd.Series(p["point"][f"iv|{Y1}|slopes"])
    nv = pd.Series(p["point"][f"naive|{Y1}|slopes"])
    ci_iv = v2.intervals(f"iv|{Y1}|slopes", (2.5, 97.5))
    ci_nv = v2.intervals(f"naive|{Y1}|slopes", (2.5, 97.5))
    v1 = pd.read_csv(sf.OUT / "identification_check.csv")
    fig = style.figure((13.333, 6.4))
    for k in v2.AX:
        ax = fig.add_axes([0.17 + (k - 1) * 0.42, 0.1, 0.33, 0.74])
        yy = np.arange(8)[::-1] * 1.0
        g1 = v1[(v1.axis == k) & v1.role.notna()].sort_values("role")
        for off, est, lo, hi, col, mk, lab in [
                (0.25, g1.estimate_main.values, g1.lo95_main.values, g1.hi95_main.values, th["muted"], "s", "v1 (pre-match style, M1)"),
                (0.0, nv[[f"role{r}_axis{k}" for r in v2.ROLES]].values, ci_nv.loc[[f"role{r}_axis{k}" for r in v2.ROLES], "p2.5"].values,
                 ci_nv.loc[[f"role{r}_axis{k}" for r in v2.ROLES], "p97.5"].values, cols[0], "o", "naive (in-match style)"),
                (-0.25, iv[[f"role{r}_axis{k}" for r in v2.ROLES]].values, ci_iv.loc[[f"role{r}_axis{k}" for r in v2.ROLES], "p2.5"].values,
                 ci_iv.loc[[f"role{r}_axis{k}" for r in v2.ROLES], "p97.5"].values, cols[1], "D", "IV (control function)")]:
            ax.hlines(yy + off, lo, hi, color=col, lw=1.2, alpha=0.6)
            ax.scatter(est, yy + off, s=18, color=col, marker=mk, zorder=3, label=lab if k == 1 else None)
        ax.axvline(0, color=th["axis"], lw=0.8)
        ax.set_yticks(yy, [ROLE_NAMES[str(r)] for r in v2.ROLES] if k == 1 else [""] * 8, fontsize=7.4)
        ax.set_title(f"axis {k}: {AXN[k]} ({strength_tag(p, k)})", fontsize=8.8, loc="left")
        ax.set_xlabel("change in rating value per 90 for 1 SD more style", fontsize=7.5)
        ax.tick_params(axis="x", labelsize=7)
    fig.legend(fontsize=7.5, frameon=False, loc="upper right", ncol=3, bbox_to_anchor=(0.97, 0.935))
    fig.text(0.02, 0.955, "Role x own-team style effects on rating value per 90: v1 vs naive vs IV (95% intervals)", fontsize=11.5,
             fontweight="semibold", color=th["ink"])
    fig.text(0.02, 0.925, "Naive and IV: 200 match-bootstrap resamples. v1: Wald intervals; v1's SD is of pre-match style, "
             "the others' of in-match style.", fontsize=8, color=th["muted"])
    return style.save(fig, OUT / "role_style_v1_naive_iv.png", style.footer_text(dv, MV, "2024-25, 2025-26", None))


def fit_ranges(dv):
    th, cols = style.THEMES["light"], style.palette("light")
    p = point()
    fig = style.figure((11.5, 5.4))
    ax = fig.add_axes([0.24, 0.12, 0.72, 0.72])
    yy = np.arange(8)[::-1] * 1.0
    for off, kind, col, mk in [(0.15, "naive", cols[0], "o"), (-0.15, "iv", cols[1], "D")]:
        est = pd.Series(p["point"][f"{kind}|{Y1}|ranges"])
        ci = v2.intervals(f"{kind}|{Y1}|ranges", (5, 95))
        keys = [f"role{r}" for r in v2.ROLES]
        ax.hlines(yy + off, ci.loc[keys, "p5"], ci.loc[keys, "p95"], color=col, lw=1.4, alpha=0.6)
        ax.scatter(est[keys], yy + off, s=22, color=col, marker=mk, zorder=3, label="IV" if kind == "iv" else "naive")
    ax.set_yticks(yy, [ROLE_NAMES[str(r)] for r in v2.ROLES], fontsize=7.8)
    ax.set_xlabel("best minus worst of the 20 teams of 2025-26 (rating value per 90)", fontsize=8)
    ax.legend(fontsize=8, frameon=False, loc="lower right")
    ax.set_xlim(left=0)
    fig.text(0.02, 0.95, "Implied range of fit by role: the best minus the worst team's typical style", fontsize=11.5,
             fontweight="semibold", color=th["ink"])
    fig.text(0.02, 0.915, f"Typical style = each team's mean in-match axis 1-2 scores in 2025-26. 90% bootstrap intervals. Both "
             f"axes failed the registered strength rule (axis 1 {strength_tag(p, 1)}; axis 2 {strength_tag(p, 2)}): no causal claim.",
             fontsize=8, color=th["muted"])
    return style.save(fig, OUT / "fit_range_by_role.png", style.footer_text(dv, MV, "2025-26 teams", 8, "roles"))


def event_placebo(dv):
    th, cols = style.THEMES["light"], style.palette("light")
    es = json.loads((v2.OUT / "event_study.json").read_text())
    pl = pd.read_csv(v2.OUT / "placebo_distribution.csv")
    ys = list(v2.OUTCOMES)
    fig = style.figure((13.333, 6.6))
    for i, y in enumerate(ys):
        for k in (1, 2):
            ax = fig.add_axes([0.05 + i * 0.158, 0.55 - (k - 1) * 0.42, 0.13, 0.28])
            d = pl[pl.y == y][f"ds{k}"].dropna()
            r = es["vs_placebo"][f"{y}|ds{k}"]
            ax.hist(d, bins=30, color=th["faint"])
            ax.axvline(r["placebo_p2_5"], color=th["muted"], lw=0.8, ls="--")
            ax.axvline(r["placebo_p97_5"], color=th["muted"], lw=0.8, ls="--")
            ax.axvline(r["estimate"], color=cols[1] if r["evidence"] else cols[0], lw=2)
            ax.set_title(f"{y.split('_')[0]} x axis {k}: {r['estimate']:+.3f}" + (" EVIDENCE" if r["evidence"] else ""),
                         fontsize=7.6, loc="left")
            ax.tick_params(labelsize=6.3)
            ax.set_yticks([])
    fig.text(0.02, 0.955, f"Manager-change event study vs placebo breakpoints ({es['n_events']} events, {es['n_players']} players)",
             fontsize=11.5, fontweight="semibold", color=th["ink"])
    fig.text(0.02, 0.925, "Coefficient of the change in outcome on the change in team in-match style (axis 1 top row, axis 2 bottom). "
             "Grey: 500 placebo replicates; dashed: central 95%. y1 = rating value (primary), y2-y6 secondary.", fontsize=8,
             color=th["muted"])
    return style.save(fig, OUT / "event_study_vs_placebo.png", style.footer_text(dv, MV, "2024-25, 2025-26", es["n_events"], "events"))


def bruno(dv):
    th, cols = style.THEMES["light"], style.palette("light")
    f = v2.load()
    spec = v2.Spec(f)
    p = point()
    b = f[f.player_name == "Bruno Fernandes"].copy()
    role = int(b.role.mode().iloc[0])
    fig = style.figure((12.5, 5.2))
    for k in v2.AX:
        ax = fig.add_axes([0.07 + (k - 1) * 0.48, 0.14, 0.4, 0.66])
        x = spec.z(b, f"axis{k}_lpo")
        ax.scatter(x, b[Y1], s=14, color=th["muted"], alpha=0.7, label="match (raw)")
        xs = np.linspace(x.min(), x.max(), 20)
        m, xm = np.average(b[Y1], weights=b.minutes), np.average(x, weights=b.minutes)
        for kind, col, ls in [("iv", cols[1], "-"), ("naive", cols[0], "--")]:
            s_ = p["point"][f"{kind}|{Y1}|slopes"][f"role{role}_axis{k}"]
            ax.plot(xs, m + s_ * (xs - xm), color=col, lw=1.8, ls=ls,
                    label=f"{'IV' if kind == 'iv' else 'naive'}-implied (role slope {s_:+.3f}), through his mean")
        c = np.polyfit(x, b[Y1], 1, w=np.sqrt(b.minutes))
        ax.plot(xs, np.polyval(c, xs), color=th["ink"], lw=0.8, ls=":", label=f"his own raw fit ({c[0]:+.3f})")
        ax.axhline(0, color=th["axis"], lw=0.6)
        ax.set_xlabel(f"Man Utd in-match style, axis {k}: {AXN[k]} (SD, Bruno removed)", fontsize=7.8)
        ax.set_ylabel("rating value per 90 in the match", fontsize=7.8)
        ax.tick_params(labelsize=7)
        ax.legend(fontsize=6.8, frameon=False, loc="upper left")
    fig.text(0.02, 0.95, f"Bruno Fernandes: match-level output against Man Utd's in-match style ({len(b)} matches, 2024-25 and 2025-26)",
             fontsize=11.5, fontweight="semibold", color=th["ink"])
    fig.text(0.02, 0.915, f"Lines: slopes for his role ({ROLE_NAMES[str(role)]}) from the IV and naive models, drawn through his "
             f"minutes-weighted mean. Both axes were WEAK under the registered rule.", fontsize=8, color=th["muted"])
    return style.save(fig, OUT / "bruno_output_vs_team_style.png", style.footer_text(dv, MV, "2024-25, 2025-26", len(b), "matches"))


def build(open_browser=True):
    from build_player_tables import data_version
    import matplotlib.pyplot as plt
    dv = data_version()
    OUT.mkdir(parents=True, exist_ok=True)
    new = []
    with style.theme("light"):
        new.append((first_stage(dv), "First stage: team in-match style vs the opponent's pre-match effect on opponents, binned."))
        new.append((role_effects(dv), "Role x own-team style effects: v1 vs naive vs IV, with intervals."))
        new.append((fit_ranges(dv), "Implied range of fit by role (best minus worst 2025-26 team), naive and IV."))
        if (v2.OUT / "event_study.json").exists():
            new.append((event_placebo(dv), "Manager-change event study against 500 placebo breakpoints."))
        new.append((bruno(dv), "Bruno Fernandes: match output vs Man Utd's in-match style, raw and model-implied."))
    man = bv.Manifest(dv)
    with (bv.OUT / "manifest.csv").open(encoding="utf-8") as fh:
        old = [r for r in csv.DictReader(fh) if r["section"] != "system_fit_v2"]
    for p, cap in new:
        man.add(p, "static", "system_fit_v2", MV, cap, "2024-26")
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
