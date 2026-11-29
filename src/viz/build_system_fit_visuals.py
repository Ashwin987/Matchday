"""System-fit visuals (reports/visuals/system_fit/): feature screen, risk profile and the system-fit model.
Added to the shared gallery (reports/visuals/index.html); earlier sections are kept.

    python src/viz/build_system_fit_visuals.py [--no-open]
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
from viz import build_visuals as bv, pitch as P, style  # noqa: E402

OUT = bv.OUT / "system_fit"
MV = "system-fit-v1"
SF = sf.OUT
ROLE_NAMES = json.loads((sf.ROOT / "data" / "roles" / "role_names_draft.json").read_text(encoding="utf-8"))["names"]
AXIS = {1: "possession vs direct", 2: "defensive height", 3: "space conceded deep", 4: "flank bias (L vs R)", 5: "verticality"}
NAMED = ["Bruno Fernandes", "Cole Palmer", "Martin Ødegaard", "Florian Wirtz", "Rayan Cherki", "James Maddison",
         "Mikkel Damsgaard", "Dominik Szoboszlai", "Morgan Gibbs-White", "Kevin De Bruyne"]
CARDS = ["Bruno Fernandes", "Cole Palmer", "Martin Ødegaard", "Florian Wirtz", "Bukayo Saka"]
FEAT_LABEL = {"own_axis1": "own style: possession vs direct", "own_axis2": "own style: defensive height",
              "own_axis3": "own style: space conceded deep", "own_axis4": "own style: flank bias",
              "own_axis5": "own style: verticality", "opp_axis1": "opp style: possession vs direct",
              "opp_axis2": "opp style: defensive height", "opp_axis3": "opp style: space conceded deep",
              "opp_axis4": "opp style: flank bias", "opp_axis5": "opp style: verticality",
              "mates_rating_p90": "teammates' rating in the match", "opp_strength": "opponent strength",
              "own_archetype": "own archetype", "own_tempo": "own tempo", "own_pressing": "own pressing (log PPDA)",
              "own_field_tilt": "own field tilt", "own_counter_share": "own counter share", "own_width": "own width",
              "own_crossing": "own crossing volume", "own_block_height": "own block height",
              "own_offside_trap": "own offside trap", "target_cf_started": "target CF started",
              "days_rest": "days of rest", "minutes_prev7": "minutes in previous 7 days",
              "since_manager_change": "matches since manager change", "man_up": "man up share",
              "man_down": "man down share", "leading": "leading share", "trailing": "trailing share"}


def lab(f):
    return FEAT_LABEL.get(f, f)


# ------------------------------------------------------------------------------------------ Part A
def screen_importance(dv):
    import system_fit_screen as sc
    th, cols = style.THEMES["light"], style.palette("light")
    s = sc.summary()
    fig = style.figure((13.333, 8.2))
    for i, (y, title) in enumerate(sc.OUTCOMES.items()):
        t = s["tables"][y].sort_values("mean_rf")
        ax = fig.add_axes([0.17 + i * 0.285, 0.08, 0.13, 0.78])
        yy = np.arange(len(t))
        new = [f in sc.NEW for f in t.index]
        ax.hlines(yy, t.min_rf, t.max_rf, color=th["faint"], lw=1.4)
        ax.scatter(t.mean_rf, yy, s=18, zorder=3, color=[cols[1] if n else cols[0] for n in new])
        ax.scatter(t.mean_hgb, yy, s=10, marker="x", color=th["muted"], zorder=3, lw=0.8)
        ax.axvline(0, color=th["axis"], lw=0.8)
        ax.set_yticks(yy, [lab(f) for f in t.index], fontsize=6.4)
        ax.tick_params(axis="x", labelsize=6.5)
        ax.set_title(title + f"\nheld-out R² {s['pooled'][y]['rf']:.3f}", fontsize=8.5, loc="left")
        for k, f in enumerate(t.index):
            if f in s["added"] and y == "y1_rating_p90":
                ax.annotate("added", (max(t.max_rf.iloc[k], t.mean_hgb.iloc[k]), k), xytext=(6, -2), textcoords="offset points", fontsize=6.3, color=cols[1])
    fig.text(0.02, 0.955, "Feature screen, 2024-25: permutation importance on held-out folds", fontsize=11.5,
             fontweight="semibold", color=th["ink"])
    fig.text(0.02, 0.928, "Dot: random-forest mean over 5 match-grouped folds; line: fold min to max; x: gradient-boosting "
             "mean. Orange = candidate not pre-registered; blue = pre-registered covariate. Target: deviation from the "
             "player's season average.", fontsize=8, color=th["muted"])
    return style.save(fig, OUT / "screen_importance_2024-25.png", style.footer_text(dv, MV, "2024-25", None))


def screen_pd(dv):
    import system_fit_screen as sc
    th, cols = style.THEMES["light"], style.palette("light")
    pdr = pd.read_csv(sc.OUT / "partial_dependence_by_role.csv")
    order = sc.summary()["tables"]["y1_rating_p90"].index
    npts = pdr.groupby("feature").x.nunique()
    feats = [f for f in order if f in npts.index and npts[f] >= 3][:8]
    fig = style.figure((13.333, 6.6))
    for i, f in enumerate(feats):
        ax = fig.add_axes([0.05 + (i % 4) * 0.24, 0.55 - (i // 4) * 0.41, 0.19, 0.3])
        g = pdr[pdr.feature == f]
        for r, gr in g.groupby("role"):
            ax.plot(gr.x, gr.pd, color=cols[(int(r) - 1) % len(cols)], lw=1.2, label=ROLE_NAMES[str(int(r))])
        ax.set_title(lab(f), fontsize=8.5, loc="left")
        ax.tick_params(labelsize=6.5)
        ax.axhline(0, color=th["axis"], lw=0.6)
    h, l = fig.axes[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=7, frameon=False, loc="lower center", ncol=8, bbox_to_anchor=(0.45, 0.025))
    fig.text(0.02, 0.955, "Partial dependence by role, top screened features (outcome 1, 2024-25)", fontsize=11.5,
             fontweight="semibold", color=th["ink"])
    fig.text(0.02, 0.928, "Predicted deviation from the player's season average (rating value per 90) as one feature moves "
             "and the rest stay as observed; held-out rows of each role, averaged over the 5 fold forests.",
             fontsize=8, color=th["muted"])
    return style.save(fig, OUT / "screen_partial_dependence_by_role.png", style.footer_text(dv, MV, "2024-25", None))


# ------------------------------------------------------------------------------------------ Part B
def _named_latest(R):
    n = R[R.player_name.isin(NAMED) & (R.label == "development")]
    return n.sort_values("minutes").groupby("player_name").tail(1)


def gains_losses(dv):
    th, cols = style.THEMES["light"], style.palette("light")
    R = pd.read_parquet(SF / "risk" / "risk_profile.parquet")
    d = R[R.label == "development"]
    fig = style.figure((11.5, 8.0))
    ax = fig.add_axes([0.08, 0.09, 0.88, 0.78])
    ax.scatter(-d.losses_p90, d.gains_p90, s=9, color=th["faint"], alpha=0.7, lw=0)
    lim = max(-d.losses_p90.min(), d.gains_p90.max()) * 1.05
    for net in (-0.1, 0.0, 0.1, 0.2, 0.3):
        xs = np.linspace(0, lim, 50)
        ax.plot(xs, xs + net, color=th["grid"], lw=0.8, zorder=0)
        if 0 < lim - net < lim:
            ax.text(lim - net if net > 0 else lim, lim if net > 0 else lim + net, f" net {net:+.1f}", fontsize=6.5, color=th["muted"])
    n = _named_latest(R)
    b = n.player_name == "Bruno Fernandes"
    ax.scatter(-n.losses_p90[~b], n.gains_p90[~b], s=26, color=cols[0], zorder=3)
    ax.scatter(-n.losses_p90[b], n.gains_p90[b], s=44, color=cols[1], zorder=4)
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    style.place_labels(ax, list(-n.losses_p90), list(n.gains_p90), [f"{p} {s}" for p, s in zip(n.player_name, n.season)], fontsize=7)
    ax.set_xlabel("losses per 90 (sum of negative rating values, sign flipped)", fontsize=8.5)
    ax.set_ylabel("gains per 90 (sum of positive rating values)", fontsize=8.5)
    fig.text(0.02, 0.955, "Gains vs losses, outfield player-seasons 2024-25 and 2025-26 (900+ minutes)", fontsize=11.5,
             fontweight="semibold", color=th["ink"])
    fig.text(0.02, 0.928, "pv-v1.1 rating values. Diagonals: equal net value per 90. Named players at their season with the "
             "most minutes; Bruno Fernandes in orange.", fontsize=8, color=th["muted"])
    return style.save(fig, OUT / "risk_gains_vs_losses.png", style.footer_text(dv, "pv-v1.1", "2024-25, 2025-26", len(d), "player-seasons"))


def turnover_map(dv, season="2025-26"):
    th, cols = style.THEMES["light"], style.palette("light")
    R = pd.read_parquet(SF / "risk" / "risk_profile.parquet")
    T = pd.read_parquet(SF / "risk" / "turnovers.parquet")
    me = R[(R.player_name == "Bruno Fernandes") & (R.season == season)].iloc[0]
    peers = R[(R.label == me.label) & (R.role == me.role) & ((R.depth - me.depth).abs() <= 0.5) & (R.player_id != me.player_id)]
    nx, ny = 6, 3
    def grid(t, minutes):
        h, _, _ = np.histogram2d(t.x.clip(0, 104.9), t.y.clip(0, 67.9) if "y" in t else np.full(len(t), 34), bins=[nx, ny],
                                 range=[[0, 105], [0, 68]])
        return h / minutes * 90
    T = T.merge(pd.read_parquet(sf.ROOT / "data" / "model" / "pv_v1_1" / "action_values.parquet", columns=["match_id", "action_seq", "y"]),
                on=["match_id", "action_seq"], how="left") if "y" not in T.columns else T
    T["y"] = T["y"].fillna(34.0)
    mine = T[(T.season == season) & (T.player_id == me.player_id) & (T.team_id == me.team_id)]
    gp = []
    for r in peers.itertuples(index=False):
        tp = T[(T.season == r.season) & (T.player_id == r.player_id) & (T.team_id == r.team_id)]
        gp.append(grid(tp, r.minutes))
    G0, Gp = grid(mine, me.minutes), np.mean(gp, axis=0)
    fig = style.figure((13.333, 5.6))
    for k, (M, title, cmap, vmax) in enumerate([(G0, f"Bruno Fernandes {season}: turnovers per 90 by zone", style.seq_cmap("light"), None),
                                                (G0 - Gp, f"minus role peers ({len(peers)} player-seasons, same role, depth within 0.5 SD)",
                                                 style.div_cmap("light"), None)]):
        ax = fig.add_axes([0.03 + k * 0.49, 0.1, 0.45, 0.72])
        P.draw_pitch(ax, "full", "horizontal", "light", lw=0.7, pad=1.0)
        v = np.abs(M).max() if k == 1 else M.max()
        im = ax.imshow(M.T, extent=[0, 105, 0, 68], origin="lower", cmap=cmap, vmin=-v if k == 1 else 0, vmax=v,
                       alpha=0.85, zorder=0, aspect="auto")
        for i in range(nx):
            for j in range(ny):
                ax.text((i + 0.5) * 105 / nx, (j + 0.5) * 68 / ny, f"{M[i, j]:+.2f}" if k else f"{M[i, j]:.2f}",
                        ha="center", va="center", fontsize=8, color=th["ink"])
        if k == 0:
            ax.scatter(mine.x, mine.y, s=5, color=th["ink"], alpha=0.35, lw=0, zorder=2)
        ax.set_title(title, fontsize=9, loc="left")
    fig.text(0.02, 0.955, "Where Bruno Fernandes loses the ball, against his role peers", fontsize=11.5,
             fontweight="semibold", color=th["ink"])
    fig.text(0.02, 0.925, "Failed open-play passes and crosses, failed take-ons, dispossessions and miscontrols. Attacking "
             "left to right. Peers: roles-v1 role and on-ball depth within 0.5 SD, development seasons.", fontsize=8, color=th["muted"])
    return style.save(fig, OUT / f"risk_turnover_map_bruno_{season}.png", style.footer_text(dv, "pv-v1.1", season, len(mine), "turnovers"))


def usage_value(dv):
    th, cols = style.THEMES["light"], style.palette("light")
    R = pd.read_parquet(SF / "risk" / "risk_profile.parquet")
    d = R[R.label == "development"]
    fig = style.figure((11.5, 7.6))
    ax = fig.add_axes([0.08, 0.09, 0.88, 0.78])
    ax.scatter(d.usage * 100, d.value_per100_actions, s=9, color=th["faint"], alpha=0.7, lw=0)
    n = _named_latest(R)
    ax.scatter(n.usage * 100, n.value_per100_actions, s=28, color=cols[0], zorder=3)
    ax.axhline(0, color=th["axis"], lw=0.8)
    ax.set_xlim(0, d.usage.max() * 105)
    style.place_labels(ax, list(n.usage * 100), list(n.value_per100_actions), [f"{p} {s}" for p, s in zip(n.player_name, n.season)], fontsize=7)
    ax.set_xlabel("usage: % of the team's on-ball actions while on the pitch", fontsize=8.5)
    ax.set_ylabel("rating value per 100 on-ball actions", fontsize=8.5)
    fig.text(0.02, 0.955, "Usage vs value per action, outfield player-seasons 2024-25 and 2025-26 (900+ minutes)",
             fontsize=11.5, fontweight="semibold", color=th["ink"])
    fig.text(0.02, 0.928, "pv-v1.1 rating values (net of losses) per 100 on-ball actions. Named players at their season with "
             "the most minutes.", fontsize=8, color=th["muted"])
    return style.save(fig, OUT / "risk_usage_vs_value.png", style.footer_text(dv, "pv-v1.1", "2024-25, 2025-26", len(d), "player-seasons"))


# ------------------------------------------------------------------------------------------ Part C
def fit_heatmap(dv):
    th = style.THEMES["light"]
    f = pd.read_parquet(SF / "fit_scores_outcome1.parquet")
    Pl = pd.read_parquet(SF / "fit_score_players.parquet")
    top = Pl.sort_values("minutes", ascending=False).head(40)
    teams = sorted(f.team.unique())
    M = f[f.player_id.isin(top.player_id)].pivot_table(index="player_id", columns="team", values="fit").reindex(index=top.player_id, columns=teams)
    fig = style.figure((13.333, 11.0))
    ax = fig.add_axes([0.25, 0.1, 0.69, 0.8])
    ax.grid(False)
    v = np.nanmax(np.abs(M.values)) or 1e-9
    im = ax.imshow(M.values, cmap=style.div_cmap("light"), vmin=-v, vmax=v, aspect="auto")
    ax.set_xticks(range(len(teams)), teams, rotation=55, ha="right", fontsize=7)
    names = top.set_index("player_id")
    ax.set_yticks(range(len(M)), [f"{names.player_name[p]} ({names.team[p]}, {ROLE_NAMES[str(int(names.role[p]))]})" for p in M.index], fontsize=6.8)
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
    cb.ax.tick_params(labelsize=7)
    cb.set_label("fit score (rating value per 90 vs league-average style)", fontsize=7.5)
    model, xm = f.model.iloc[0], f.explore_model.iloc[0]
    tag = f"EXPLORATORY {xm} (not kept; the kept {model} gives 0 for every cell)" if xm != model else model
    fig.text(0.02, 0.955, f"System-fit scores: the 40 players with most minutes x the 20 teams of 2026-27 ({tag})",
             fontsize=11.5, fontweight="semibold", color=th["ink"])
    fig.text(0.02, 0.93, "Predicted rating value per 90 in each team's system (its latest pre-match style, up to round 10) minus "
             "the prediction at league-average style; the player's own role and depth.", fontsize=8, color=th["muted"])
    return style.save(fig, OUT / "fit_heatmap_top40.png", style.footer_text(dv, MV, "2026-27 teams", 40, "players"))


def fit_cards(dv):
    th, cols = style.THEMES["light"], style.palette("light")
    f = pd.read_parquet(SF / "fit_scores_outcome1.parquet")
    fig = style.figure((13.333, 7.6))
    for i, name in enumerate(CARDS):
        g = f[f.player_name == name].sort_values("fit")
        ax = fig.add_axes([0.075 + i * 0.193, 0.08, 0.1, 0.78])
        if g.empty:
            ax.set_title(f"{name}\n(no roles-v1 unit)", fontsize=8.5, loc="left")
            ax.axis("off")
            continue
        yy = np.arange(len(g))
        ax.hlines(yy, g.lo90, g.hi90, color=th["faint"], lw=1.4)
        ax.scatter(g.fit, yy, s=16, color=[cols[1] if t == g.player_team.iloc[0] else cols[0] for t in g.team], zorder=3)
        ax.axvline(0, color=th["axis"], lw=0.8)
        ax.set_yticks(yy, g.team, fontsize=6.6)
        ax.tick_params(axis="x", labelsize=6.5)
        ax.set_title(f"{name}\n{ROLE_NAMES[str(int(g.role.iloc[0]))]}", fontsize=8.5, loc="left")
    model, xm = f.model.iloc[0], f.explore_model.iloc[0]
    tag = f" (EXPLORATORY {xm}; the kept {model} gives 0 everywhere)" if xm != model else ""
    fig.text(0.02, 0.955, "Fit cards: predicted rating value per 90 at each 2026-27 team, relative to league-average style" + tag,
             fontsize=11.5, fontweight="semibold", color=th["ink"])
    fig.text(0.02, 0.928, f"90% intervals from 200 match-bootstrap refits of {xm}. Orange: the player's current team.",
             fontsize=8, color=th["muted"])
    return style.save(fig, OUT / "fit_cards.png", style.footer_text(dv, MV, "2026-27 teams", len(CARDS), "players"))


def role_style(dv):
    th, cols = style.THEMES["light"], style.palette("light")
    t = pd.read_csv(SF / "identification_check.csv")
    fig = style.figure((13.333, 6.4))
    for a in range(1, 6):
        g = t[(t.axis == a) & t.role.notna()].sort_values("role")
        ax = fig.add_axes([0.13 + (a - 1) * 0.175, 0.1, 0.13, 0.74])
        yy = np.arange(len(g))[::-1]
        ax.hlines(yy, g.lo95_main, g.hi95_main, color=th["faint"], lw=1.4)
        ax.scatter(g.estimate_main, yy, s=16, color=cols[0], zorder=3, label="main fit (leave-player-out own style)")
        ax.scatter(g.estimate_oppinduced, yy - 0.25, s=12, marker="D", color=cols[1], zorder=3,
                   label="opponent-induced part only")
        ax.axvline(0, color=th["axis"], lw=0.8)
        ax.set_yticks(yy, [ROLE_NAMES[str(int(r))] for r in g.role] if a == 1 else [""] * len(g), fontsize=6.8)
        ax.set_title(f"axis {a}: {AXIS[a]}", fontsize=8.3, loc="left")
        ax.tick_params(axis="x", labelsize=6.5)
    fig.axes[0].legend(fontsize=7, frameon=False, loc="upper left", bbox_to_anchor=(0, -0.06), ncol=2)
    mlab = t.model.iloc[0].replace("M1 (M0 kept; check run on M1 for information)", "M1, not kept: M0 kept, shown for information")
    fig.text(0.02, 0.955, f"Role x own-team style effects on rating value per 90 ({mlab})", fontsize=11.5,
             fontweight="semibold", color=th["ink"])
    fig.text(0.02, 0.928, "Change in rating value per 90 for a 1 SD more of each style axis, by role, with 95% intervals; "
             "diamonds: the identification check.", fontsize=8, color=th["muted"])
    return style.save(fig, OUT / "role_x_style_effects.png", style.footer_text(dv, MV, "2024-25, 2025-26", None))


def slopes(dv):
    import pickle
    th, cols = style.THEMES["light"], style.palette("light")
    import system_fit_model as sm
    f = sm.load_fit(SF / "fits" / "y1_rating_p90_M2.pkl")
    if not f.get("ok"):
        return None
    U = np.array([v for v in f["re"].values()])
    fig = style.figure((11.5, 5.4))
    for k, (j, a) in enumerate([(1, 1), (2, 2)]):
        ax = fig.add_axes([0.07 + k * 0.47, 0.12, 0.42, 0.68])
        ax.hist(U[:, j], bins=40, color=cols[0], alpha=0.85)
        ax.axvline(0, color=th["axis"], lw=0.8)
        sd = np.sqrt(f["cov_re"][j, j])
        ax.set_title(f"player slopes on own axis {a} ({AXIS[a]}); model SD {sd:.4f}", fontsize=8.8, loc="left")
        ax.tick_params(labelsize=7)
        ax.set_xlabel("player-specific deviation from the role slope (rating value per 90 per SD of style)", fontsize=7.5)
    kept = json.loads((SF / "settings.json").read_text())["kept"]["y1_rating_p90"] if (SF / "settings.json").exists() else "?"
    fig.text(0.02, 0.955, "Distribution of player random slopes (M2, outcome 1)", fontsize=11.5, fontweight="semibold", color=th["ink"])
    fig.text(0.02, 0.925, f"Estimated (shrunken) player slopes from M2 fitted on all development data. Kept model for outcome 1: {kept}.",
             fontsize=8, color=th["muted"])
    return style.save(fig, OUT / "player_slopes_distribution.png", style.footer_text(dv, MV, "2024-25, 2025-26", len(U), "players"))


def build(open_browser=True, parts=("A", "B", "C")):
    from build_player_tables import data_version
    import matplotlib.pyplot as plt
    dv = data_version()
    OUT.mkdir(parents=True, exist_ok=True)
    new = []
    with style.theme("light"):
        if "A" in parts:
            new.append((screen_importance(dv), "Feature screen (2024-25): permutation importance with fold ranges, outcomes 1, 4, 5."))
            new.append((screen_pd(dv), "Feature screen: partial dependence by role for the top features (outcome 1)."))
        if "B" in parts:
            new.append((gains_losses(dv), "Risk profile: gains vs losses per 90, outfield player-seasons."))
            new.append((turnover_map(dv), "Risk profile: Bruno Fernandes' turnover locations against role peers."))
            new.append((usage_value(dv), "Risk profile: usage vs rating value per 100 on-ball actions."))
        if "C" in parts:
            new.append((fit_heatmap(dv), "System-fit scores, 40 players x 20 teams (exploratory M1; the kept M0 gives 0)."))
            new.append((fit_cards(dv), "Fit cards for five players across the 20 teams, 90% intervals (exploratory M1)."))
            new.append((role_style(dv), "Role x own-team style effects with the identification check."))
            p = slopes(dv)
            if p:
                new.append((p, "Distribution of player random slopes (M2)."))
    man = bv.Manifest(dv)
    with (bv.OUT / "manifest.csv").open(encoding="utf-8") as fh:
        old = [r for r in csv.DictReader(fh)]
    keep_names = {Path(p).name for p, _ in new}
    old = [r for r in old if not (r["section"] == "system_fit" and Path(r.get("file", r.get("path", ""))).name in keep_names)]
    for p, cap in new:
        model = "pv-v1.1" if Path(p).name.startswith("risk_") else MV      # risk charts are pv-v1.1 descriptives
        man.add(p, "static", "system_fit", model, cap, "2024-27")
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
    parts = [a for a in sys.argv[1:] if a in ("A", "B", "C")] or ["A", "B", "C"]
    print(build(open_browser="--no-open" not in sys.argv, parts=parts))
