"""Style ratings visuals (reports/visuals/style_ratings/), added to the shared gallery and manifest.

    python src/viz/build_style_visuals.py [--no-open]

Pre-match ratings (filter) for trajectories, the explorer and the animation; full-season smoothed ratings
(reporting only) for the opponent-effect chart; development validation for the baseline chart.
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
import context_layer as cl  # noqa: E402
import style_ratings as sr  # noqa: E402
from viz import animate, interactive, style  # noqa: E402
from viz import build_visuals as bv  # noqa: E402

OUT = bv.OUT / "style_ratings"
MV = sr.VERSION
TEAMS6 = ["Arsenal", "Man City", "Chelsea", "Man Utd", "Nottingham Forest", "Crystal Palace"]
LABEL = {"axis1": "possession vs direct (axis 1)", "axis2": "defensive height (axis 2)", "axis3": "space conceded deep (axis 3)",
         "axis4": "flank bias, left vs right (axis 4)", "axis5": "verticality (axis 5)", "possession_share": "possession share",
         "passes_per_possession": "passes per possession", "directness": "directness", "progression_speed_ms": "progression speed (m/s)",
         "long_ball_share": "long-ball share", "field_tilt": "field tilt", "log_ppda": "log PPDA (lower = more intense press)",
         "press_height_m": "pressing height (m)", "block_height_mix_m": "mix-adjusted block height (m)",
         "offside_trap_usage": "offside-trap usage (sqrt of count)", "recv_mean_x_m": "opponent reception depth (m)",
         "recv_share_behind_block": "receptions behind the block (share)", "crosses_per_entry": "crosses per entry"}
ARCH_NAME = {0: "control, high line", 1: "direct and vertical", 2: "measured, deeper block"}


def build(open_browser=True) -> dict:
    with style.theme("light"):
        return _build(open_browser)


def _build(open_browser=True) -> dict:
    dv = cl.data_version()
    pre = pd.read_parquet(cl.OUT / "style_ratings_prematch.parquet")
    full = pd.read_parquet(cl.OUT / "style_ratings_fullseason.parquet")
    arch = pd.read_parquet(cl.OUT / "archetypes.parquet")
    load = pd.read_parquet(cl.OUT / "style_axes_loadings.parquet")
    meta = json.loads((cl.OUT / "style_axes_meta.json").read_text())
    val = pd.read_csv(sr.RDIR / "validation_dev.csv")
    mbm = pd.read_parquet(cl.OUT / "manager_by_match.parquet", columns=["match_id", "team_id", "manager"])
    OUT.mkdir(parents=True, exist_ok=True)
    th, cols = style.THEMES["light"], style.palette("light")
    new = []
    foot = style.footer_text(dv, MV, "2024-25 to 2026-27", pre[pre.metric == "axis1"].shape[0], "team-matches")
    foot_dev = style.footer_text(dv, MV, "2024-25 + 2025-26", None)

    # 1. axis loadings
    axes = [c for c in load.columns if c.startswith("axis")]
    L = load.set_index("descriptor")[axes]
    fig = style.figure((9.5, 8.6))
    ax = fig.add_axes([0.3, 0.06, 0.6, 0.8])
    im = ax.imshow(L.values, cmap=style.div_cmap("light"), vmin=-1, vmax=1, aspect="auto")
    ax.set_yticks(range(len(L)), L.index, fontsize=8)
    import textwrap
    ax.set_xticks(range(len(axes)), [f"{a}\n" + "\n".join(textwrap.wrap(meta['axis_names'][a][0], 14)) for a in axes],
                  fontsize=7.6)
    ax.xaxis.tick_top()
    ax.grid(False)
    for i in range(L.shape[0]):
        for j in range(L.shape[1]):
            v = L.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6.8, color=th["ink"] if abs(v) < 0.6 else th["surface"])
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.ax.tick_params(labelsize=7)
    fig.text(0.02, 0.965, "Style axes: factor loadings (development seasons, varimax)", fontsize=11, fontweight="semibold",
             color=th["ink"])
    fig.text(0.02, 0.938, "Variance explained: " + ", ".join(f"axis{i + 1} {v:.0%}" for i, v in enumerate(meta["variance_explained"])),
             fontsize=8.5, color=th["muted"])
    p = style.save(fig, OUT / "axis_loadings.png", foot_dev)
    new.append((p, "static", "Factor loadings of the five style axes (development seasons).", "2024-25 + 2025-26"))

    # 2. team-season map on the first two axes, coloured by archetype
    a = arch.copy()
    fig = style.figure("slide")
    ax = fig.add_axes([0.07, 0.1, 0.9, 0.78])
    for k in sorted(a.archetype.unique()):
        e = a[a.archetype == k]
        ax.scatter(e.axis1, e.axis2, s=np.where(e.season == "2026-27", 26, 42), color=cols[k], edgecolor=th["surface"], lw=1,
                   zorder=3, label=f"archetype {k}: {ARCH_NAME.get(k, '')}")
    ax.axhline(0, color=th["axis"], lw=0.8, zorder=1)
    ax.axvline(0, color=th["axis"], lw=0.8, zorder=1)
    style.place_labels(ax, a.axis1.tolist(), a.axis2.tolist(), [f"{t} {s[2:4]}/{s[5:7]}" for t, s in zip(a.team, a.season)],
                       fontsize=6.5)
    ax.set_xlabel("axis 1: possession vs direct (right = more possession)")
    ax.set_ylabel("axis 2: defensive height (up = higher block and press)")
    ax.legend(loc="lower right", fontsize=8)
    fig.text(0.07, 0.955, "Team-season style map: the first two axes, coloured by archetype", fontsize=11.5,
             fontweight="semibold", color=th["ink"], va="center")
    fig.text(0.07, 0.917, "Mean team-match axis scores. Archetypes fitted on 2024-25 + 2025-26; 2026-27 (small dots, 10 "
             "matches) assigned with the fitted model.", fontsize=8.5, color=th["muted"], va="center")
    p = style.save(fig, OUT / "team_season_style_map.png", foot)
    new.append((p, "static", "Team-season map on axes 1 and 2, coloured by archetype, labelled.", "2024-25 to 2026-27"))

    # 3. rating trajectories with 80% bands, 6 teams, manager changes marked
    mets = ["axis1", "block_height_mix_m"]
    pm = pre.merge(mbm, on=["match_id", "team_id"], how="left")
    fig = style.figure((13.333, 13.0))
    for r_, team in enumerate(TEAMS6):
        for c_, m in enumerate(mets):
            ax = fig.add_axes([0.06 + c_ * 0.48, 0.92 - (r_ + 1) * 0.145, 0.42, 0.115])
            d = pm[(pm.team == team) & (pm.metric == m)].sort_values("date").reset_index(drop=True)
            x = np.arange(len(d))
            ax.fill_between(x, d.a_mean - 1.2816 * d.a_sd, d.a_mean + 1.2816 * d.a_sd, color=cols[0], alpha=0.18, lw=0)
            ax.plot(x, d.a_mean, color=cols[0], lw=1.8)
            ax.axhline(0, color=th["axis"], lw=0.8)
            n_lab = 0
            for k in range(1, len(d)):
                if d.season[k] != d.season[k - 1]:
                    ax.axvline(k - 0.5, color=th["faint"], lw=0.8, ls=":")
                elif d.manager[k] != d.manager[k - 1]:
                    ax.axvline(k - 0.5, color=cols[1], lw=1.3)
                    lo_, hi_ = ax.get_ylim()
                    ax.text(k - 0.3, hi_ - (hi_ - lo_) * 0.14 * (n_lab % 3), d.manager[k].split()[-1], fontsize=6.3,
                            color=cols[1], va="top")
                    n_lab += 1
            ax.set_xlim(-1, len(d))
            ax.tick_params(labelsize=7)
            ax.set_title(f"{team}: {LABEL[m]}", fontsize=8.8, loc="left")
            if r_ < 5:
                ax.set_xticklabels([])
    fig.text(0.06, 0.975, "Pre-match style ratings with 80% bands, 2024-25 to 2026-27 (rounds 1-10)", fontsize=11.5,
             fontweight="semibold", color=th["ink"])
    fig.text(0.06, 0.955, "a = the team's own style against an average opponent (0 = league average). Dotted: new season; "
             "orange: manager change (new manager's surname).", fontsize=8.5, color=th["muted"])
    p = style.save(fig, OUT / "rating_trajectories.png", foot)
    new.append((p, "static", "Rating trajectories with 80% bands for 6 teams, manager changes marked.", "2024-25 to 2026-27"))

    # 4. opponent effects per metric (smoothed, 2025-26 season averages, reporting only)
    om = ["log_ppda", "press_height_m", "long_ball_share", "passes_per_possession", "block_height_mix_m", "recv_mean_x_m"]
    f25 = full[(full.season == "2025-26") & full.metric.isin(om)].groupby(["metric", "team"]).b_mean.mean().reset_index()
    fig = style.figure((13.333, 9.6))
    for k, m in enumerate(om):
        ax = fig.add_axes([0.08 + (k % 3) * 0.33, 0.52 - (k // 3) * 0.45, 0.22, 0.36])
        d = f25[f25.metric == m].sort_values("b_mean")
        colr = [cols[0] if v > 0 else cols[1] for v in d.b_mean]
        ax.barh(range(len(d)), d.b_mean, color=colr, height=0.7)
        ax.set_yticks(range(len(d)), d.team, fontsize=6.8)
        ax.axvline(0, color=th["axis"], lw=0.8)
        ax.tick_params(axis="x", labelsize=7)
        ax.set_title(f"opponents' {LABEL[m]}", fontsize=8.6, loc="left")
    fig.text(0.02, 0.965, "Opponent effects, 2025-26: how each team changes what its opponents do", fontsize=11.5,
             fontweight="semibold", color=th["ink"])
    fig.text(0.02, 0.94, "b = the shift in the opponent's metric against this team vs an average team (season mean of "
             "smoothed ratings, reporting only). Blue: opponents show more of it; orange: less.", fontsize=8.5, color=th["muted"])
    p = style.save(fig, OUT / "opponent_effects.png", style.footer_text(dv, MV, "2025-26", None))
    new.append((p, "static", "Opponent effect per metric, 2025-26: which teams make opponents press less, play longer, etc.",
                "2025-26"))

    # 5. validation against the baselines (development, one-step-ahead)
    v = val.pivot(index="metric", columns="model", values="rmse")
    rel = v.div(v["league_mean"], axis=0)
    order = rel["filter"].sort_values().index
    fig = style.figure((11, 7.6))
    ax = fig.add_axes([0.25, 0.1, 0.72, 0.78])
    names = {"filter": "rating filter", "no_opponent": "filter, no opponent effect", "no_game_state": "filter, no game state",
             "season_mean": "team season-to-date mean", "last5_mean": "team last-5 mean", "league_mean": "league mean"}
    for k, mdl in enumerate(["filter", "no_opponent", "no_game_state", "season_mean", "last5_mean"]):
        ax.scatter(rel.loc[order, mdl], range(len(order)), s=36 if mdl == "filter" else 22, color=cols[k], zorder=3,
                   label=names[mdl], edgecolor=th["surface"], lw=0.8)
    ax.axvline(1, color=th["axis"], lw=1, ls="--")
    ax.set_yticks(range(len(order)), [LABEL[m] for m in order], fontsize=8)
    ax.set_xlabel("one-step-ahead RMSE relative to the league mean (left = better)")
    ax.legend(loc="upper left", fontsize=8)
    fig.text(0.02, 0.955, "Validation: predicting each match from pre-match information (development seasons)", fontsize=11.5,
             fontweight="semibold", color=th["ink"])
    fig.text(0.02, 0.925, "Every prediction uses earlier matches only. Dashed line: the league mean. Possession share and "
             "field tilt are zero-sum (no opponent term), so the filter's dot sits under 'no opponent effect'.",
             fontsize=8.5, color=th["muted"])
    p = style.save(fig, OUT / "validation_vs_baselines.png", foot_dev)
    new.append((p, "static", "One-step-ahead RMSE against the five baselines, per metric (development).", "2024-25 + 2025-26"))

    # 6. interactive explorer
    metrics = sr.metric_names(sr.load_frame())
    base = pre[pre.metric == metrics[0]].sort_values(["date", "match_id", "team"]).reset_index(drop=True)
    base = base.merge(mbm, on=["match_id", "team_id"], how="left")
    mt = pd.read_parquet(cl.CLEAN / "matches_all.parquet", columns=["match_id", "home_team_id", "home_score", "away_score"]).set_index("match_id")
    res = []
    for r in base.itertuples():
        h = mt.loc[r.match_id]
        gf, ga = (h.home_score, h.away_score) if r.home else (h.away_score, h.home_score)
        res.append(f"{'W' if gf > ga else 'L' if gf < ga else 'D'} {gf}-{ga}")
    teams = sorted(set(base.team))
    mgrs = sorted(set(base.manager.fillna("?")))
    seasons = sorted(set(base.season))
    key = list(zip(base.match_id, base.team_id))
    rows = {"t": [teams.index(x) for x in base.team], "o": [teams.index(x) for x in base.opponent],
            "s": [seasons.index(x) for x in base.season], "d": base.date.tolist(), "h": base.home.astype(int).tolist(),
            "res": res, "mg": [mgrs.index(x) for x in base.manager.fillna("?")], "lc": base.low_confidence.astype(int).tolist(),
            "a": [], "as": [], "b": [], "bs": [], "y": []}
    rnd = lambda s: [None if pd.isna(x) else round(float(x), 4) for x in s]  # noqa: E731
    meta_m = []
    for m in metrics:
        d = pre[pre.metric == m].set_index(["match_id", "team_id"]).loc[key]
        rows["a"].append(rnd(d.a_mean))
        rows["as"].append(rnd(d.a_sd))
        zs = bool(d.zero_sum.iloc[0])
        rows["b"].append(None if zs else rnd(d.b_mean))
        rows["bs"].append(None if zs else rnd(d.b_sd))
        rows["y"].append(rnd(d.observed))
        meta_m.append({"label": LABEL[m], "unit": "metric units" if not m.startswith("axis") else "axis score",
                       "note": ("Zero-sum: rating = own share above 0.5 against an average opponent. " if zs else "")
                       + "Ratings are deviations from the league average."})
    data = {"lk": {"teams": teams, "seasons": seasons, "managers": mgrs}, "metrics": meta_m, "rows": rows,
            "start": {"t": teams.index("Chelsea")}}
    p = interactive.style_ratings_explorer(OUT / "style_ratings_explorer.html", data, foot, "Style ratings explorer (style-ratings-v1)",
                                           "Pick a team and a metric: the pre-match rating with its 80% band, the opponent "
                                           "effect, results on hover and manager changes. Pre-match = earlier matches only.")
    new.append((p, "interactive", "Style ratings explorer: every metric's pre-match rating, band, opponent effect, results.",
                "2024-25 to 2026-27"))

    # 7. animated: the league style map through 2025-26 (pre-match axis 1 / axis 2 ratings), archetype colours
    s25 = pre[(pre.season == "2025-26") & pre.metric.isin(["axis1", "axis2"])]
    piv = s25.pivot_table(index=["date", "team"], columns="metric", values="a_mean").reset_index().sort_values("date")
    dates = sorted(piv.date.unique())
    arch25 = arch[arch.season == "2025-26"].set_index("team").archetype
    teams25 = sorted(arch25.index)
    xlim = (piv.axis1.min() - 0.1, piv.axis1.max() + 0.1)
    ylim = (piv.axis2.min() - 0.08, piv.axis2.max() + 0.08)
    frames_dates = dates[::1]

    def draw(fig, i):
        d = frames_dates[min(i, len(frames_dates) - 1)]
        cur = piv[piv.date <= d].groupby("team").last()
        ax = fig.add_axes([0.08, 0.12, 0.88, 0.74])
        ax.axhline(0, color=th["axis"], lw=0.8)
        ax.axvline(0, color=th["axis"], lw=0.8)
        for tm in teams25:
            if tm not in cur.index:
                continue
            k = int(arch25[tm])
            ax.scatter(cur.loc[tm, "axis1"], cur.loc[tm, "axis2"], s=46, color=cols[k], edgecolor=th["surface"], lw=1, zorder=3)
            ax.annotate(tm, (cur.loc[tm, "axis1"], cur.loc[tm, "axis2"]), xytext=(4, 3), textcoords="offset points",
                        fontsize=6.6, color=th["ink"])
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_xlabel("pre-match rating, axis 1: possession vs direct")
        ax.set_ylabel("axis 2: defensive height")
        for k, nm in ARCH_NAME.items():
            fig.text(0.62 + 0.0 * k, 0.905 - 0.028 * k, f"● archetype {k}: {nm}", color=cols[k], fontsize=8)
        fig.text(0.02, 0.955, "The league's style map through 2025-26 (pre-match ratings)", fontsize=10.5,
                 fontweight="semibold", color=th["ink"], va="center")
        fig.text(0.02, 0.915, f"as of {d}", fontsize=9, color=th["muted"], va="center")

    paths = animate.animate(draw, len(frames_dates), OUT / "style_map_2025_26", style.footer_text(dv, MV, "2025-26", None),
                            fps=6, size=(8.0, 6.0))
    for q in paths:
        new.append((q, "animated", f"The league's style map evolving match by match through 2025-26 ({q.suffix[1:].upper()}).",
                    "2025-26"))

    man = bv.Manifest(dv)
    with (bv.OUT / "manifest.csv").open(encoding="utf-8") as fh:
        old = [r for r in csv.DictReader(fh) if r["section"] != "style_ratings"]
    for p, kind, cap, season in new:
        man.add(p, kind, "style_ratings", MV, cap, season)
    man.rows = old + man.rows
    man.write()
    gallery = bv.write_gallery(man, dv, MV)
    if open_browser:
        try:
            os.startfile(str(gallery))
        except Exception:
            pass
    return {"files": [Path(p).name for p, *_ in new]}


if __name__ == "__main__":
    print(json.dumps(build(open_browser="--no-open" not in sys.argv), indent=1))
