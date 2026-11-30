"""System fit v3 robustness visuals (reports/visuals/system_fit_v3_robust/), added to the shared gallery.

    python src/viz/build_system_fit_v3_robust_visuals.py [--no-open]

Every chart is an EXPLORATORY robustness check; the registered v3 verdicts are unchanged.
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
import system_fit_v3 as v3  # noqa: E402
import system_fit_v3_robust as rb  # noqa: E402
from viz import build_visuals as bv, style  # noqa: E402

OUT = bv.OUT / "system_fit_v3_robust"
MV = "system-fit-v3-robustness"
GL = {"full": "full profile", "zones": "zones", "action_mix": "action mix", "pass_profile": "pass profile"}
CARD_PLAYERS = ["Bruno Fernandes", "Bukayo Saka", "Florian Wirtz"]


def rd(n):
    return json.loads((rb.OUT / n).read_text(encoding="utf-8"))


def ci_bar(ax, x, y, ci, color, marker="o", label=None, ms=5):
    ax.errorbar(x, y, xerr=[[x - ci[0]], [ci[1] - x]], fmt=marker, color=color, ms=ms, lw=1.4, label=label)


# ---------------------------------------------------------------------------------------------- H-A
def h_a_chart(dv):
    th, cols = style.THEMES["light"], style.palette("light")
    A = rd("h_a_control_placebo.json")
    dr = pd.read_csv(rb.OUT / "h_a_placebo_draws.csv")
    fig = style.figure((13.333, 6.4))
    ax = fig.add_axes([0.07, 0.2, 0.33, 0.58])
    for i, g in enumerate(GL):
        c = A["control"][g]
        ci_bar(ax, c["P3_minus_P3_league"], i - 0.13, c["P3_minus_P3_league_ci95"], cols[2], "D",
               "new-team blend - league-template blend" if i == 0 else None)
        ci_bar(ax, c["P3_league_minus_P1"], i + 0.13, c["P3_league_minus_P1_ci95"], cols[0], "o",
               "league-template blend - P1 unchanged" if i == 0 else None, 4.5)
    ax.axvline(0, color=th["axis"], lw=0.8)
    ax.set_yticks(range(len(GL)), list(GL.values()), fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("paired difference in mean distance (below 0 = first is closer)", fontsize=8)
    ax.set_title("Shrinkage control, 95% intervals (2,000 mover resamples)", fontsize=9.5, loc="left")
    ax.legend(fontsize=7.3, loc="upper left", frameon=False, bbox_to_anchor=(-0.02, -0.1), ncol=1)
    for j, g in enumerate(GL):
        a = fig.add_axes([0.48 + (j % 2) * 0.26, 0.47 - (j // 2) * 0.35, 0.22, 0.24])
        pl = dr[f"{g}|P3"].to_numpy()
        p = A["placebo"][f"{g}|P3"]
        a.hist(pl, bins=30, color=th["faint"], edgecolor="white", lw=0.4)
        a.axvline(p["real_mean_d"], color=cols[2], lw=1.8)
        a.axvline(A["control"][g]["mean_d_P3_league"], color=cols[0], lw=1.4, ls="--")
        a.set_title(f"{GL[g]}: real {p['real_mean_d']:.3f}, placebo {p['placebo_mean_d']:.3f}; percentile "
                    f"{p['percentile_of_real']:.1f}", fontsize=7.4, loc="left", color=th["ink"])
        a.tick_params(labelsize=6.5)
        a.set_yticks([])
        if j >= 2:
            a.set_xlabel("mean distance of the blend (P3) to the actual profile", fontsize=7)
    fig.text(0.48, 0.80, "Random-team placebo: 500 draws of a random other team's same-role template (grey);\nsolid = the real new "
             "team's blend, dashed = the league-template blend", fontsize=7.6, color=th["muted"])
    c = A["control"]["full"]
    fig.text(0.02, 0.95, "H-A robustness: does the NEW team matter, or does any blend shrink the error?  (exploratory robustness check)",
             fontsize=11.5, fontweight="semibold", color=th["ink"])
    fig.text(0.02, 0.88, f"52 movers. New-team blend minus league-template blend (full profile) = {c['P3_minus_P3_league']:+.3f} "
             f"[{c['P3_minus_P3_league_ci95'][0]:+.3f}, {c['P3_minus_P3_league_ci95'][1]:+.3f}]: overall the league-wide role template "
             f"does at least as well as the new team's.\nBy group the league blend is clearly better on zones; the new team's blend is "
             f"better on action mix and pass profile (intervals include 0) and beats random single teams there.",
             fontsize=8, color=th["muted"])
    return style.save(fig, OUT / "h_a_control_and_placebo.png", style.footer_text(dv, MV, "movers 2024-25 to 2026-27 r1-10", 52, "movers"))


# ---------------------------------------------------------------------------------------------- H-B
def h_b_coef(dv):
    th, cols = style.THEMES["light"], style.palette("light")
    B = rd("h_b_confounding.json")
    order = [("registered (mismatch only)", "all 52"), ("a: relative + unusualness", "(a) + unusualness"),
             ("b: same movers, mismatch only", "42 with level change"), ("b: mismatch + level change", "(b) + level change"),
             ("d: combined", "(d) combined")]
    names = {"mismatch": "mismatch", "relative_mismatch": "relative mismatch", "unusualness": "unusualness",
             "level_change": "level change (per npxG diff/match)"}
    cmap = {"mismatch": cols[1], "relative_mismatch": cols[1], "unusualness": cols[0], "level_change": cols[2]}
    fig = style.figure((11.5, 6.6))
    ax = fig.add_axes([0.30, 0.11, 0.42, 0.72])
    yl, yt, i = [], [], 0
    for k, lab in order:
        f = B["fits"][k]
        for c, v in f["coef"].items():
            ci_bar(ax, v["slope"], i, v["ci95"], cmap[c], "D" if "mismatch" in c else "o")
            ax.text(1.02, i, f"{v['slope']:+.3f} [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]", fontsize=7, va="center",
                    color=th["ink"], transform=ax.get_yaxis_transform())
            yl.append(f"{lab}: {names[c]}"), yt.append(i)
            i += 1
        i += 0.6
    ax.axvline(0, color=th["axis"], lw=0.8)
    ax.set_yticks(yt, yl, fontsize=7.8)
    ax.invert_yaxis()
    ax.set_xlabel("coefficient on the rating-value-per-90 residual (95% interval, 2,000 resamples, seed 20282)", fontsize=8)
    pc = B["c: placebo"]
    fig.text(0.02, 0.95, "H-B robustness: the mismatch slope with and without controls  (exploratory robustness check)",
             fontsize=11.5, fontweight="semibold", color=th["ink"])
    fig.text(0.02, 0.905, f"Registered slope {B['registered_primary']['slope']:+.3f}. Relative mismatch = mismatch to the new team minus "
             f"the mover's mean mismatch to all teams (unusualness). Level change is missing for {52 - B['n_level_change_available']} "
             f"movers to/from promoted teams.\nRandom-team placebo: the real slope sits at the {pc['percentile_of_real']:.0f}th "
             f"percentile of 500 placebo slopes.", fontsize=8, color=th["muted"])
    return style.save(fig, OUT / "h_b_coefficients.png", style.footer_text(dv, MV, "movers", 52, "movers"))


def h_b_placebo(dv):
    th, cols = style.THEMES["light"], style.palette("light")
    B = rd("h_b_confounding.json")
    d = pd.read_csv(rb.OUT / "h_b_placebo_slopes.csv")
    fig = style.figure((11.5, 5.0))
    for j, (col, real, p, title) in enumerate((
            ("placebo_slope", B["c: placebo"]["real_slope"], B["c: placebo"]["percentile_of_real"], "residual ~ mismatch (all 52)"),
            ("placebo_relative_slope_combined", B["d: combined placebo"]["real_relative_slope"], B["d: combined placebo"]["percentile_of_real"],
             "combined model: relative-mismatch coefficient (42)"))):
        ax = fig.add_axes([0.06 + j * 0.48, 0.14, 0.42, 0.62])
        ax.hist(d[col], bins=35, color=th["faint"], edgecolor="white", lw=0.4)
        ax.axvline(real, color=cols[1], lw=2)
        ax.axvline(0, color=th["axis"], lw=0.7)
        ax.text(real, ax.get_ylim()[1] * 0.97, f"real {real:+.3f}\npercentile {p:.0f} ", color=cols[1], fontsize=7.8, va="top",
                ha="right", bbox=dict(facecolor=th["surface"], edgecolor="none", pad=1.5))
        ax.set_title(title, fontsize=9, loc="left")
        ax.set_xlabel("slope using a random other team's same-role template (500 draws)", fontsize=8)
        ax.set_yticks([])
    fig.text(0.02, 0.93, "H-B placebo: is the new team's mismatch special, or would any team's do?  (exploratory robustness check)",
             fontsize=11.5, fontweight="semibold", color=th["ink"])
    fig.text(0.02, 0.88, "Grey = slopes when each mover's new-team template is replaced by a random other team's (neither old nor new). "
             "A real effect of the new team's system would put the real slope far in the left tail.", fontsize=8, color=th["muted"])
    return style.save(fig, OUT / "h_b_placebo_slopes.png", style.footer_text(dv, MV, "movers", 52, "movers"))


# ---------------------------------------------------------------------------------------------- value change
def value_card(dv, name):
    th, cols = style.THEMES["light"], style.palette("light")
    t = pd.read_csv(rb.OUT / "fit_table.csv", encoding="utf-8")
    g = t[t.player == name].sort_values("pred_value_change_p90", ascending=False).reset_index(drop=True)
    r0 = g.iloc[0]
    fig = style.figure((12.5, 6.0))
    ax = fig.add_axes([0.07, 0.24, 0.9, 0.56])
    for i, r in g.iterrows():
        lg = r.template_source != "team"
        c = cols[1] if r.is_current_team else (th["faint"] if lg else cols[0])
        ax.bar(i, r.pred_value_change_p90, color=c, hatch="//" if lg else None, edgecolor="white", width=0.75)
        ax.plot([i, i], [r.pred_value_change_p90_lo90, r.pred_value_change_p90_hi90], color=th["ink"], lw=1)
        ax.plot(i, r.pred_value_change_p90, "o", ms=4, color=c if not lg else th["muted"], zorder=3)
    ax.axhline(0, color=th["axis"], lw=0.8)
    ax.set_xticks(range(len(g)), [f"{tm}{' *' if s != 'team' else ''}" for tm, s in zip(g.team, g.template_source)],
                  rotation=35, ha="right", fontsize=7.6)
    ax.set_ylabel("predicted change in rating value per 90\nvs his current team (90% interval)", fontsize=8)
    fig.text(0.02, 0.94, f"{name}: predicted value change at each current team  (exploratory robustness check)", fontsize=11.5,
             fontweight="semibold", color=th["ink"])
    cur = g[g.is_current_team].iloc[0]
    fig.text(0.02, 0.85, f"Profile {r0.profile_season} {r0.profile_team}; roles-v1 role {r0.role}: {r0.role_name} (listed {r0.listed_position}"
             f"{'; role and listed position disagree' if r0.role_position_flag else ''}).\nChange = registered H-B slope "
             f"{rd('fit_table_meta.json')['slope']:+.3f} x (mismatch at the team - mismatch at {r0.current_team}"
             f"{', itself a league-mean template' if cur.template_source != 'team' else ''}); 90% interval from the 2,000 registered "
             f"bootstrap slopes.\nOrange = current team; * hatched grey = fewer than 2 players in the role, so the league role mean "
             f"(identical values). Effects are small (at most a few hundredths of a rating point per 90), and the robustness\nchecks "
             f"suggest the slope reflects how unusual a player is rather than the specific team.", fontsize=7.8, color=th["muted"])
    slug = name.split()[-1].lower()
    return style.save(fig, OUT / f"value_change_{slug}.png", style.footer_text(dv, MV, "2025-26 + 2026-27 r1-10", 20, "teams"))


def build(open_browser=True):
    from build_player_tables import data_version
    import matplotlib.pyplot as plt
    dv = data_version()
    OUT.mkdir(parents=True, exist_ok=True)
    new = []
    with style.theme("light"):
        new.append((h_a_chart(dv), "H-A shrinkage control (league-template blend) and random-team placebo distributions (exploratory robustness check)."))
        new.append((h_b_coef(dv), "H-B slopes with and without controls: unusualness, level change, combined (exploratory robustness check)."))
        new.append((h_b_placebo(dv), "H-B placebo slopes with a random team's template, real slope marked (exploratory robustness check)."))
        for n in CARD_PLAYERS:
            new.append((value_card(dv, n), f"{n}: predicted value change at each of the 20 current teams, 90% intervals (exploratory robustness check)."))
    man = bv.Manifest(dv)
    with (bv.OUT / "manifest.csv").open(encoding="utf-8") as fh:
        old = [r for r in csv.DictReader(fh) if r["section"] != "system_fit_v3_robust"]
    for p, cap in new:
        man.add(p, "static", "system_fit_v3_robust", MV, cap, "2024-27 r1-10")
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
