"""System fit v3 visuals (reports/visuals/system_fit_v3/), added to the shared gallery.

    python src/viz/build_system_fit_v3_visuals.py [--no-open]

H-A and H-B charts show the registered results ("pre-registered, previously used sample"); example-mover maps and the
named-player mismatch cards are EXPLORATORY illustrations.
"""
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))
import roles as R  # noqa: E402
import system_fit_v3 as v3  # noqa: E402
from viz import build_visuals as bv, pitch as P, style  # noqa: E402

OUT = bv.OUT / "system_fit_v3"
MV = "system-fit-v3"
ROLE_NAMES = json.loads((v3.ROOT / "data" / "roles" / "role_names_draft.json").read_text(encoding="utf-8"))["names"]
GL = {"full": "full profile", "zones": "zones", "action_mix": "action mix", "pass_profile": "pass profile"}
METH = {"P1": "P1 unchanged", "P2": "P2 new team's role template", "P3": "P3 blend"}


def res():
    rd = lambda n: json.loads((v3.OUT / n).read_text(encoding="utf-8"))  # noqa: E731
    return rd("h_a.json"), rd("h_b.json"), rd("diagnostics_exploratory.json")


def grid(ax, shares, vmax, diverging=False, th=None):
    """6 x 3 on-ball shares on a horizontal pitch (attacking left to right; the team's left at the top)."""
    P.draw_pitch(ax, "full", "horizontal", "light", lw=0.6, pad=1.0)
    g = np.asarray(shares, float).reshape(R.NX, R.NY)
    cm = style.div_cmap("light") if diverging else style.seq_cmap("light")
    for ix in range(R.NX):
        for iy in range(R.NY):
            v = g[ix, iy]
            c = cm(float(0.5 + 0.5 * np.clip(v / vmax, -1, 1))) if diverging else cm(float(min(1.0, max(0.0, v) / vmax)))
            ax.add_patch(Rectangle((ix * 17.5, iy * R.W / 3), 17.5, R.W / 3, color=c, alpha=0.85, zorder=1, lw=0))
            txt = f"{v * 100:+.1f}" if diverging else f"{v:.0%}"
            dark = abs(v) > 0.6 * vmax
            ax.text(ix * 17.5 + 8.75, iy * R.W / 3 + R.W / 6, txt, ha="center", va="center", fontsize=5.6,
                    color="white" if dark else th["ink"], zorder=3)


# ---------------------------------------------------------------------------------------------- H-A
def h_a_chart(dv):
    th, cols = style.THEMES["light"], style.palette("light")
    A, _, D = res()
    pm = pd.read_csv(v3.OUT / "per_mover.csv")
    rng = np.random.default_rng(v3.SEED_A)
    idx = rng.integers(0, len(pm), size=(v3.N_BOOT, len(pm)))
    fig = style.figure((13.333, 5.4))
    ax = fig.add_axes([0.06, 0.13, 0.42, 0.66])
    for gi, g in enumerate(GL):
        for mi, m in enumerate(METH):
            d = pm[f"d_{m}_{g}"].to_numpy()
            b = d[idx].mean(1)
            y = gi + (mi - 1) * 0.24
            ax.errorbar(d.mean(), y, xerr=[[d.mean() - np.percentile(b, 2.5)], [np.percentile(b, 97.5) - d.mean()]],
                        fmt="o" if m != "P3" else "D", color=cols[mi], ms=5.5, lw=1.4, label=METH[m] if gi == 0 else None)
    ax.set_yticks(range(len(GL)), list(GL.values()))
    ax.invert_yaxis()
    ax.set_xlabel("mean distance to the actual post-move profile (standardised; lower = closer)", fontsize=8)
    ax.set_title("Mean distance by method, 95% bootstrap intervals", fontsize=9.5, loc="left")
    ax.legend(fontsize=7.5, loc="lower right", frameon=False)
    ax2 = fig.add_axes([0.62, 0.13, 0.35, 0.66])
    rows = [(f"{GL[g]}", A[g]["P3_minus_P1"], A[g]["P3_minus_P1_ci95"], A[g]["P2_minus_P1"], A[g]["P2_minus_P1_ci95"]) for g in GL]
    for w, f in A["by_window"].items():
        rows.append((f"window {w} (n={f['n']})", f["mean_distance"]["P3"] - f["mean_distance"]["P1"], f["P3_minus_P1_ci95"],
                     f["mean_distance"]["P2"] - f["mean_distance"]["P1"], f["P2_minus_P1_ci95"]))
    for i, (lab, d3, c3, d2, c2) in enumerate(rows):
        ax2.errorbar(d3, i - 0.13, xerr=[[d3 - c3[0]], [c3[1] - d3]], fmt="D", color=cols[2], ms=5, lw=1.4,
                     label="P3 - P1" if i == 0 else None)
        ax2.errorbar(d2, i + 0.13, xerr=[[d2 - c2[0]], [c2[1] - d2]], fmt="o", color=cols[1], ms=4.5, lw=1.2,
                     label="P2 - P1" if i == 0 else None)
    ax2.axvline(0, color=th["axis"], lw=0.8)
    ax2.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=7.8)
    ax2.invert_yaxis()
    ax2.set_xlabel("paired difference in mean distance (below 0 = closer than P1)", fontsize=8)
    ax2.set_title("Paired differences, 95% intervals (2,000 mover resamples)", fontsize=9.5, loc="left")
    ax2.legend(fontsize=7.5, loc="lower right", frameon=False)
    pl = D["H_A_placebo_other_team_template"]
    fig.text(0.02, 0.95, f"H-A: does a mover's profile follow the new system?  Primary (full profile): {A['verdict']}",
             fontsize=11.5, fontweight="semibold", color=th["ink"])
    fig.text(0.02, 0.905, f"Pre-registered, previously used sample (52 movers). P3 - P1 = {A['full']['P3_minus_P1']:+.3f} "
             f"[{A['full']['P3_minus_P1_ci95'][0]:+.3f}, {A['full']['P3_minus_P1_ci95'][1]:+.3f}]; leave-one-out w = "
             f"{A['w_i']['min']:.2f}-{A['w_i']['max']:.2f}. Exploratory placebo: a random other team's template does as well "
             f"as the real one in {pl['share_placebo_P3_at_least_as_close']:.1%} of 500 draws.", fontsize=8, color=th["muted"])
    return style.save(fig, OUT / "h_a_distances.png", style.footer_text(dv, MV, "movers 2024-25 to 2026-27 r1-10", 52, "movers"))


def example_movers(dv):
    th = style.THEMES["light"]
    pm = pd.read_csv(v3.OUT / "per_mover.csv")
    pr = pd.read_parquet(v3.OUT / "mover_profiles_std.parquet")
    Pf = v3.Profiles()
    pm["gain"] = pm.d_P1_full - pm.d_P3_full
    pick = pd.concat([pm.nlargest(3, "gain"), pm.nsmallest(3, "gain")])
    fig = style.figure((12.5, 11.2))
    for r, m in enumerate(pick.itertuples(index=False)):
        for j, (kind, lab) in enumerate((("pre_move", f"pre-move ({m.old_team})"), ("P3", "predicted (P3)"),
                                         ("actual", f"actual ({m.new_team})"))):
            z = pr[(pr.window == m.window) & (pr.player_id == m.player_id) & (pr.profile == kind)][v3.FEATURES].iloc[0]
            raw = Pf.unstd(z.to_numpy())[R.ON]
            ax = fig.add_axes([0.20 + j * 0.265, 0.80 - r * 0.152, 0.25, 0.125])
            grid(ax, raw.to_numpy(), 0.25, th=th)
            ax.set_title(lab, fontsize=7.4, color=th["muted"], pad=2)
        tag = "P3 closer" if m.gain > 0 else "P3 further"
        fig.text(0.01, 0.925 - r * 0.152, f"{m.player_name}", fontsize=9, fontweight="semibold", color=th["ink"], va="top")
        fig.text(0.01, 0.905 - r * 0.152, f"{m.old_team} -> {m.new_team}\n{m.window}\nrole {int(m.role)}: "
                 f"{ROLE_NAMES[str(int(m.role))]}\ndistance P1 {m.d_P1_full:.2f}, P3 {m.d_P3_full:.2f}\n({tag})",
                 fontsize=7.2, color=th["muted"], va="top")
    fig.text(0.01, 0.985, "Example movers: on-ball zone shares before the move, predicted (P3) and actual after the move",
             fontsize=11.5, fontweight="semibold", color=th["ink"], va="top")
    fig.text(0.01, 0.962, "EXPLORATORY illustration. Top 3: P3 improved most on P1; bottom 3: P3 did worst. Attacking left to right, "
             "team's left at the top; share of on-ball actions per zone.", fontsize=8, color=th["muted"], va="top")
    return style.save(fig, OUT / "example_movers_zone_maps.png", style.footer_text(dv, MV, "movers", 6, "movers"))


# ---------------------------------------------------------------------------------------------- H-B
def h_b_chart(dv):
    th, cols = style.THEMES["light"], style.palette("light")
    _, B, D = res()
    pm = pd.read_csv(v3.OUT / "per_mover.csv")
    x, y, w = pm.mismatch.to_numpy(), pm[f"resid_{v3.OUTCOMES[0]}"].to_numpy(), pm.resid_weight.to_numpy()
    rng = np.random.default_rng(v3.SEED_B)
    xs = np.linspace(x.min(), x.max(), 50)
    lines = []
    for _ in range(v3.N_BOOT):
        i = rng.integers(0, len(x), len(x))
        b = v3.wls(x[i], y[i], w[i])
        lines.append(b[0] + b[1] * xs)
    lines = np.array(lines)
    p = B["primary"]
    fig = style.figure((11, 6.2))
    ax = fig.add_axes([0.08, 0.12, 0.56, 0.7])
    ax.fill_between(xs, np.percentile(lines, 2.5, 0), np.percentile(lines, 97.5, 0), color=cols[1], alpha=0.15, lw=0)
    ax.plot(xs, p["intercept"] + p["slope"] * xs, color=cols[1], lw=2)
    ax.scatter(x, y, s=12 + w / 40, color=cols[0], alpha=0.75, edgecolor="white", lw=0.5, zorder=3)
    ax.axhline(0, color=th["axis"], lw=0.7)
    ext = np.argsort(-np.abs(y))[:6].tolist() + [int(np.argmax(x)), int(np.argmin(x))]
    style.place_labels(ax, x[ext], y[ext], [style.short_name(n) for n in pm.player_name.iloc[ext]], fontsize=7)
    ax.set_xlabel("mismatch: distance between pre-move profile and the new team's role template (pre-move)", fontsize=8.5)
    ax.set_ylabel("rating value per 90 after the move minus the mover-test M0 prediction", fontsize=8.5)
    ax2 = fig.add_axes([0.73, 0.12, 0.15, 0.7])
    keys = [f"{v3.OUTCOMES[0]}|{g}" for g in GL] + [f"{yv}|full" for yv in v3.OUTCOMES[1:]]
    labs = [f"(1) {GL[g]}" for g in GL] + ["(2) pass", "(3) carry", "(4) PCOE", "(5) npxG+xA", "(6) def adj"]
    for i, (k, lab) in enumerate(zip(keys, labs)):
        f = B["fits"][k]
        scale = 1.0 / max(abs(f["slope_ci95"][0]), abs(f["slope_ci95"][1]))
        c = cols[1] if i == 0 else th["muted"]
        ax2.errorbar(f["slope"] * scale, i, xerr=[[(f["slope"] - f["slope_ci95"][0]) * scale], [(f["slope_ci95"][1] - f["slope"]) * scale]],
                     fmt="o", color=c, ms=4.5, lw=1.3)
        ax2.text(1.05, i, f"{f['slope']:+.3f}\n[{f['slope_ci95'][0]:+.3f}, {f['slope_ci95'][1]:+.3f}]", fontsize=6.3,
                 va="center", color=th["ink"] if i == 0 else th["muted"], transform=ax2.get_yaxis_transform())
    ax2.axvline(0, color=th["axis"], lw=0.8)
    ax2.set_yticks(range(len(keys)), labs, fontsize=7.5)
    ax2.invert_yaxis()
    ax2.set_xlim(-1.1, 1.1)
    ax2.set_xticks([])
    ax2.set_title("Slopes, 95% intervals\n(each row scaled to its own interval)", fontsize=8.5, loc="left")
    inf = D["H_B_influence"]
    fig.text(0.02, 0.95, f"H-B: does a mismatch with the new team's role cost value?  Primary: {B['verdict']}", fontsize=11.5,
             fontweight="semibold", color=th["ink"])
    fig.text(0.02, 0.905, f"Pre-registered, previously used sample (52 movers; dot size = post-move minutes). Slope "
             f"{p['slope']:+.3f} per unit of mismatch [{p['slope_ci95'][0]:+.3f}, {p['slope_ci95'][1]:+.3f}]; band = 95% "
             f"bootstrap of the line. Exploratory: leave-one-out slopes {inf['leave_one_out_slope_min_max'][0]:+.3f} to "
             f"{inf['leave_one_out_slope_min_max'][1]:+.3f}.", fontsize=8, color=th["muted"])
    return style.save(fig, OUT / "h_b_mismatch_vs_residual.png", style.footer_text(dv, MV, "movers", 52, "movers"))


# ---------------------------------------------------------------------------------------------- cards
def card(dv, name):
    th, cols = style.THEMES["light"], style.palette("light")
    t = pd.read_csv(v3.OUT / "illustration_mismatch_tables.csv")
    pr = pd.read_parquet(v3.OUT / "illustration_profiles_raw.parquet")
    A, _, _ = res()
    g = t[t.player == name].sort_values("mismatch").reset_index(drop=True)
    fig = style.figure((13.333, 7.4))
    ax = fig.add_axes([0.06, 0.45, 0.9, 0.38])
    for i, r in g.iterrows():
        c = cols[1] if r.own_team else (th["faint"] if r.template_source != "team" else cols[0])
        ax.bar(i, r.mismatch, color=c, hatch="//" if r.template_source != "team" else None, edgecolor="white")
        ax.text(i, r.mismatch + 0.02, f"{r.mismatch:.2f}", ha="center", fontsize=6.5, color=th["muted"])
    ax.set_xticks(range(len(g)), g.team, rotation=35, ha="right", fontsize=7.5)
    ax.set_ylabel("mismatch with the team's role template", fontsize=8)
    sel = g[~g.own_team & (g.template_source == "team")]
    picks = list(sel.head(3).team) + list(sel.tail(3).team)
    on = pr[(pr.player == name) & (pr.profile == "now")][R.ON].iloc[0].to_numpy()
    ax0 = fig.add_axes([0.02, 0.04, 0.125, 0.22])
    grid(ax0, on, 0.25, th=th)
    ax0.set_title("now: on-ball shares", fontsize=7.4, color=th["muted"], pad=2)
    for j, team in enumerate(picks):
        pred = pr[(pr.player == name) & (pr.profile == "predicted") & (pr.team == team)][R.ON].iloc[0].to_numpy()
        a = fig.add_axes([0.165 + j * 0.138, 0.04, 0.125, 0.22])
        grid(a, pred - on, 0.03, diverging=True, th=th)
        m = g[g.team == team].mismatch.iloc[0]
        a.set_title(f"{'closest' if j < 3 else 'furthest'}: {team} ({m:.2f})", fontsize=7, color=th["muted"], pad=2)
    r0 = g.iloc[0]
    fig.text(0.02, 0.955, f"{name}: fit with each current team's role template (EXPLORATORY)", fontsize=11.5,
             fontweight="semibold", color=th["ink"])
    fig.text(0.02, 0.915, f"Profile = latest roles-v1 unit ({r0.season_of_profile}, {r0.player_team}); role {r0.role}: "
             f"{ROLE_NAMES[str(r0.role)]}. Template = the team's players in that role, 2025-26 and 2026-27 rounds 1-10 "
             f"(him excluded). Orange = his own team; hatched grey = no such player, league role mean.", fontsize=8, color=th["muted"])
    fig.text(0.02, 0.30, f"Predicted change in on-ball zone shares (percentage points; blue = more, red = less) at the 3 closest and 3 furthest other teams: "
             f"P3 = {A['w_all_movers']:.2f} x his profile + {1 - A['w_all_movers']:.2f} x the template (w from the 52 movers)",
             fontsize=8, color=th["ink"])
    slug = name.split()[-1].lower().replace("ø", "o")
    return style.save(fig, OUT / f"mismatch_card_{slug}.png", style.footer_text(dv, MV, "2025-26 + 2026-27 r1-10", 20, "teams"))


def build(open_browser=True):
    from build_player_tables import data_version
    import matplotlib.pyplot as plt
    dv = data_version()
    OUT.mkdir(parents=True, exist_ok=True)
    new = []
    with style.theme("light"):
        new.append((h_a_chart(dv), "H-A: distance to the post-move profile by method, with paired differences (pre-registered, previously used sample)."))
        new.append((example_movers(dv), "Six example movers: pre-move, predicted (P3) and actual on-ball zone maps (exploratory)."))
        new.append((h_b_chart(dv), "H-B: mismatch vs the M0 residual, fitted slope and interval (pre-registered, previously used sample)."))
        for n in v3.NAMED:
            new.append((card(dv, n), f"{n}: mismatch with each current team's role template and predicted zone change (exploratory)."))
    man = bv.Manifest(dv)
    with (bv.OUT / "manifest.csv").open(encoding="utf-8") as fh:
        old = [r for r in csv.DictReader(fh) if r["section"] != "system_fit_v3"]
    for p, cap in new:
        man.add(p, "static", "system_fit_v3", MV, cap, "2024-27 r1-10")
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
