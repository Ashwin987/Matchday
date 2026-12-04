"""Build reports/visuals/: data visuals, xG visuals (xg-v1.2, development seasons only), gallery and manifest.

    python -m viz.build_visuals            (run from src/) or  python src/viz/build_visuals.py
    python src/viz/build_visuals.py --no-open

Rules: xG visuals use xg-v1.2 out-of-fold predictions for 2024-25 and 2025-26 only; nothing compares 2026-27
goals with xG. reports/ holds data-derived files and is not committed.
"""
import csv
import html
import json
import os
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))
from viz import animate, interactive, pitch as P, style  # noqa: E402

ROOT = SRC.parent
OUT = ROOT / "reports" / "visuals"
CLEAN = ROOT / "data" / "clean"
DEV = ["2024-25", "2025-26"]
TEMPLATE = Path(__file__).with_name("gallery_template.html")
SECTIONS = [("data", "Data"), ("xg", "xG model (xg-v1.2, development seasons, out-of-fold)"),
            ("xpass", "xPass model (xpass-v1, no team context; development seasons, out-of-fold)"),
            ("context", "Team context (context-v1; descriptive, rebuilt from events, all seasons)"),
            ("style_ratings", "Style axes, archetypes and dynamic ratings (style-ratings-v1)"),
            ("xpass_v2", "xPass v2: xPass with pre-match team context (xpass-v2; development seasons, out-of-fold)"),
            ("pv", "Possession value (pv-v1, VAEP-style; development seasons out-of-fold)"),
            ("pv_v1_1", "Possession value v1.1 (rating values: xG shots, restart baseline; development seasons out-of-fold)"),
            ("roles", "Player roles (roles-v1; descriptive, no outcome columns; role names are drafts)"),
            ("system_fit", "System fit v1 (feature screen on 2024-25, risk profile, pre-registered system-fit model)"),
            ("movers", "Mover test (pre-registered, scored once; M1 comparisons are exploratory)"),
            ("system_fit_v2", "System fit v2 (pre-registered IV design and manager-change event study; development data only)"),
            ("system_fit_v3", "System fit v3 (pre-registered profile and mismatch tests on the previously used mover sample; illustrations exploratory)"),
            ("system_fit_v3_robust", "System fit v3 robustness (exploratory robustness checks; registered v3 verdicts unchanged)"),
            ("scouting", "Scouting cards (descriptive and exploratory; current data 2025-26 + 2026-27 rounds 1-10)"),
            ("positions", "Position cards (position-group percentiles with reliability; xDuel and PSxG baselines as pre-registered)"),
            ("positions_v2", "Position cards v2 (groups with hybrid flag, block quotas; v2 models CV-validated, test pending)"),
            ("turnover_danger", "Turnover danger (actual vs expected opponent chances after turnovers; development out-of-fold, 2026-27 r1-10 descriptive)"),
            ("par", "Value to the club: points above replacement, club data and diamonds (k = amendment 1; rankings identical under the registered k)"),
            ("par_v2", "Transitions after turnovers (rest defence) and promising attacks ended (on-ball events only; off-ball shape not observed)")]


class Manifest:
    def __init__(self, data_version):
        self.rows, self.dv = [], data_version

    def add(self, path, kind, section, model, caption, season=""):
        self.rows.append({"file": Path(path).relative_to(OUT).as_posix(), "type": kind, "section": section,
                          "data_version": self.dv, "model_version": model or "", "created": date.today().isoformat(),
                          "season": season, "caption": caption})

    def keep_other_sections(self, built: tuple) -> None:
        """Keep rows from the existing manifest for sections this run does not build (so builds compose)."""
        p = OUT / "manifest.csv"
        if p.exists():
            with p.open(encoding="utf-8") as fh:
                old = [r for r in csv.DictReader(fh) if r["section"] not in built]
            self.rows = old + [r for r in self.rows if r["section"] in built]

    def write(self) -> Path:
        p = OUT / "manifest.csv"
        with p.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(self.rows[0]))
            w.writeheader()
            w.writerows(self.rows)
        return p


# ------------------------------------------------------------------------------------------------ loading
def season_f(s):
    return s.replace("/20", "-") if "/" in s else s


def load_matches():
    m = pd.read_parquet(CLEAN / "matches_all.parquet")
    m["season_f"] = m.season.map(season_f)
    return m


def load_xg_dev(model_dir: Path):
    """xg-v1.2 shots for the development seasons only (out-of-fold), with features. Never 2026-27."""
    sys.path.insert(0, str(SRC))
    import xg_v12
    shots = xg_v12.load_shots()
    pred = pd.read_parquet(model_dir / "xg_shot_predictions.parquet")
    pred = pred[pred.season.isin(DEV)]
    assert not (pred.eval_status == "not evaluated").any()
    s = shots[shots.season.isin(DEV)].merge(pred[["event_uid", "xg", "xg_lo", "xg_hi", "xg_bigchance", "xg_context"]],
                                            on="event_uid", how="inner")
    sec = pd.read_parquet(CLEAN / "player_tables" / "shots_all.parquet", columns=["event_uid", "second"])
    s = s.merge(sec, on="event_uid", how="left")
    assert set(s.season) <= set(DEV)
    return s


def dev_only(df, col="season"):
    """Guard for every xG table that is drawn: development seasons only."""
    bad = set(df[col]) - set(DEV)
    if bad:
        raise ValueError(f"xG visuals are for development seasons only; got {sorted(bad)}")
    return df


# --------------------------------------------------------------------------------------------- data visuals
def league_table(m: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, r in m.iterrows():
        for side, opp in (("home", "away"), ("away", "home")):
            gf, ga = r[f"{side}_score"], r[f"{opp}_score"]
            rows.append({"team": r[f"{side}_team"], "P": 1, "W": int(gf > ga), "D": int(gf == ga), "L": int(gf < ga),
                         "GF": gf, "GA": ga})
    t = pd.DataFrame(rows).groupby("team").sum()
    t["GD"] = t.GF - t.GA
    t["Pts"] = 3 * t.W + t.D
    t = t.sort_values(["Pts", "GD", "GF"], ascending=False).reset_index()
    t.insert(0, "Pos", range(1, len(t) + 1))
    t = t.rename(columns={"team": "Team"})
    return t


def table_image(t: pd.DataFrame, path, title: str, footer: str, theme="light") -> Path:
    th = style.THEMES[theme]
    fig = style.figure((7.5, 8.2), theme)
    ax = fig.add_axes([0.03, 0.04, 0.94, 0.88])
    ax.axis("off")
    cols = list(t.columns)
    xs = [0.02, 0.09, 0.50, 0.57, 0.64, 0.71, 0.78, 0.85, 0.92, 0.99]
    n = len(t)
    for j, c in enumerate(cols):
        ax.text(xs[j], 1.0, c, ha="left" if c in ("Team", "Pos") else "right", va="bottom", fontsize=9,
                color=th["muted"], fontweight="semibold", transform=ax.transAxes)
    for i, (_, r) in enumerate(t.iterrows()):
        y = 1 - (i + 1) / (n + 0.5)
        if i % 2 == 0:
            ax.add_patch(__import__("matplotlib").patches.Rectangle((0, y - 0.45 / (n + 0.5)), 1, 0.9 / (n + 0.5),
                         transform=ax.transAxes, color=th["grid"], lw=0, zorder=0))
        for j, c in enumerate(cols):
            v = r[c]
            ax.text(xs[j], y, str(v) if c != "GD" else f"{v:+d}", ha="left" if c in ("Team", "Pos") else "right",
                    va="center", fontsize=9.5, color=th["ink"], fontweight="semibold" if c == "Pts" else "normal",
                    transform=ax.transAxes)
    ax.set_title(title, loc="left", pad=16)
    return style.save(fig, path, footer, theme)


def points_series(m: pd.DataFrame) -> dict:
    rows = []
    for _, r in m.sort_values("start_time").iterrows():
        for side, opp in (("home", "away"), ("away", "home")):
            gf, ga = r[f"{side}_score"], r[f"{opp}_score"]
            rows.append({"team": r[f"{side}_team"], "pts": 3 if gf > ga else (1 if gf == ga else 0), "t": r.start_time})
    d = pd.DataFrame(rows).sort_values("t")
    out = {}
    for team, g in d.groupby("team"):
        out[team] = (np.arange(0, len(g) + 1), np.concatenate([[0], g.pts.cumsum().values]))
    return out


def verification_summary(manifest: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for r in manifest[manifest.status == "pass"].itertuples():
        f = ROOT / r.output_dir / "verification.csv"
        v = pd.read_csv(f, usecols=["level", "metric", "ok"])
        g = v.groupby(["level", "metric"]).ok.agg(["size", lambda s: int((~s.astype(bool)).sum())])
        g.columns = ["comparisons", "mismatches"]
        g = g.reset_index()
        g["season"] = r.season_folder
        rows.append(g)
    return pd.concat(rows).groupby(["season", "level", "metric"])[["comparisons", "mismatches"]].sum().reset_index()


def verification_image(v: pd.DataFrame, path, footer, theme="light") -> Path:
    th = style.THEMES[theme]
    cols = style.palette(theme)
    seasons = sorted(v.season.unique())
    metrics = (v.groupby("metric").comparisons.sum().sort_values().index.tolist())
    fig = style.figure((9.5, 6.2), theme)
    for k, level in enumerate(["team", "player"]):
        ax = fig.add_axes([0.17 + k * 0.42, 0.1, 0.36, 0.74])
        sub = v[v.level == level]
        h = 0.8 / len(seasons)
        for j, s in enumerate(seasons):
            d = sub[sub.season == s].set_index("metric").reindex(metrics)
            ys = np.arange(len(metrics)) + (j - (len(seasons) - 1) / 2) * h
            ax.barh(ys, d.comparisons, height=h * 0.9, color=cols[j], label=s)
        mm = sub.groupby("metric").mismatches.sum().reindex(metrics)
        for i, (mname, val) in enumerate(mm.items()):
            ax.text(sub.comparisons.max() * 1.02, i, f"{int(val)} mismatches",
                    va="center", fontsize=7.5, color=th["muted"])
        ax.set_yticks(range(len(metrics)), metrics if k == 0 else [""] * len(metrics))
        ax.set_xlabel("comparisons (parsed events vs the page's own stats)")
        ax.set_title(f"{level.title()} level", loc="left")
        ax.set_xlim(0, sub.comparisons.max() * 1.35)
        ax.xaxis.set_major_formatter(__import__("matplotlib").ticker.FuncFormatter(lambda x, _: f"{x:,.0f}"))
        ax.grid(axis="y", visible=False)
        if k == 0:
            fig.legend(*ax.get_legend_handles_labels(), loc="upper right", ncol=3, fontsize=8.5, bbox_to_anchor=(0.98, 0.955))
    tot = v.groupby("season")[["comparisons", "mismatches"]].sum()
    sub = "; ".join(f"{s}: {int(r.comparisons):,} comparisons, {int(r.mismatches)} mismatches" for s, r in tot.iterrows())
    fig.suptitle("Verification: every verified stat, parsed events vs the page", x=0.02, ha="left", fontsize=12,
                 fontweight="semibold", color=th["ink"])
    fig.text(0.02, 0.92, sub, fontsize=8.5, color=th["muted"])
    return style.save(fig, path, footer, theme)


def distributions_image(pm: pd.DataFrame, path, footer, theme="light") -> Path:
    th = style.THEMES[theme]
    cols = style.palette(theme)
    stats = [("passes", "Passes"), ("shots", "Shots"), ("touches", "Touches"), ("tackles_attempted", "Tackles"),
             ("clearances", "Clearances"), ("goals", "Goals")]
    tm = pm.groupby(["season", "match_id", "team"])[[s for s, _ in stats]].sum().reset_index()
    seasons = sorted(tm.season.unique())
    fig = style.figure((10, 6.2), theme)
    for k, (c, label) in enumerate(stats):
        ax = fig.add_subplot(2, 3, k + 1)
        lo, hi = tm[c].min(), tm[c].max()
        bins = np.arange(lo, hi + 2) - 0.5 if c in ("shots", "goals") else np.linspace(lo, hi, 30)
        for j, s in enumerate(seasons):
            v = tm[tm.season == s][c]
            ax.hist(v, bins=bins, histtype="step", density=True, color=cols[j], lw=1.6, label=f"{s} (median {v.median():.0f})")
        ax.set_title(label, loc="left", fontsize=10)
        ax.set_yticks([])
        ax.legend(fontsize=6.8, loc="upper right")
        ax.grid(axis="y", visible=False)
    fig.suptitle("Per team per match, by season", x=0.02, ha="left", fontsize=12, fontweight="semibold", color=th["ink"])
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    return style.save(fig, path, footer, theme)


# ----------------------------------------------------------------------------------------------- xG helpers
def surface_frame(model, cfg: dict, xs, ys, med: dict) -> pd.DataFrame:
    import xg_features as xf
    X, Y = np.meshgrid(xs, ys)
    x, y = X.ravel(), Y.ravel()
    a1, a2 = np.arctan2(37.66 - y, 105 - x), np.arctan2(30.34 - y, 105 - x)
    df = pd.DataFrame({"distance_m": np.hypot(105 - x, 34 - y), "angle_rad": np.abs(a1 - a2)})
    df["shot_zone"] = [xf.shot_zone(set(), a, b) for a, b in zip(x, y)]
    for k, v in {**med, **cfg}.items():
        df[k] = v
    return df.assign(_x=x, _y=y)


def wilson(k, n, z=1.645):
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


PRETTY = {"distance_m": "distance", "angle_rad": "angle", "body_part": "body part", "situation_v12": "situation",
          "assist_type": "assist", "won_by": "possession won", "shot_zone": "zone", "poss_seconds_log": "possession time",
          "poss_passes": "passes in possession", "progress_10s": "progress (10 s)", "pressure_3s": "pressure",
          "first_time": "first-time", "volley": "volley", "individual_play": "individual play"}


def pretty(col: str) -> str:
    if col.startswith("prev_"):
        return "prev: " + col[5:].replace("_", " ")
    if "=" in col:
        f, l = col.split("=", 1)
        return f"{PRETTY.get(f, f)}: {l}"
    return PRETTY.get(col, col)


def contributions(model, df: pd.DataFrame, top=3) -> list:
    des = model.design
    c = des.transform(df) * model.lr.coef_[0]
    feats = []
    for n in des.names:
        base = n.split("=")[0].split("_ns")[0]
        feats.append("prev event" if base.startswith("prev_") else PRETTY.get(base, base))
    groups = sorted(set(feats))
    idx = {g: [i for i, f in enumerate(feats) if f == g] for g in groups}
    G = np.column_stack([c[:, idx[g]].sum(1) for g in groups])
    out = []
    for row in G:
        o = np.argsort(-np.abs(row))[:top]
        out.append("; ".join(f"{groups[i]} {row[i]:+.2f}" for i in o))
    return out


def elapsed(period, minute, second, h1_end):
    t = minute + np.nan_to_num(second, nan=0.0) / 60.0
    return np.where(period == "FirstHalf", t, h1_end + (t - 45))


# ----------------------------------------------------------------------------------------------------- build
def build(open_browser=True) -> dict:
    with style.theme("light"):
        return _build(open_browser)


def _build(open_browser=True) -> dict:
    sys.path.insert(0, str(SRC))
    import xg_model as v1
    import xg_v12
    from build_player_tables import data_version
    from model_config import current_xg
    dv = data_version()
    cfg = current_xg()
    mv = cfg["version"]
    assert mv == "xg-v1.2", "the visuals are specified for xg-v1.2"
    mdir = cfg["dir"]
    man = Manifest(dv)
    (OUT / "data").mkdir(parents=True, exist_ok=True)
    (OUT / "xg").mkdir(parents=True, exist_ok=True)
    th = style.THEMES["light"]
    cols = style.palette("light")

    # ---------------------------------------------------------------- data
    m = load_matches()
    for s in DEV:
        ms = m[m.season_f == s]
        t = league_table(ms)
        p = table_image(t, OUT / "data" / f"league_table_{s}.png", f"Premier League {s}: final table (computed from our match results)",
                        style.footer_text(dv, None, s, len(ms), "matches"))
        man.add(p, "static", "data", None, f"League table {s}, computed from the 380 verified match results.", s)
        series = points_series(ms)
        top = t.Team.head(3).tolist()
        paths = animate.line_race(series, OUT / "data" / f"points_race_{s}", style.footer_text(dv, None, s, len(ms), "matches"),
                                  f"Points race {s}: cumulative points by matchweek (top three highlighted)",
                                  "matchweek (each team's nth match)", "points", highlight=top, steps_per_x=3)
        for q in paths:
            man.add(q, "animated", "data", None, f"Points race {s}: all 20 teams, by matchweek ({q.suffix[1:].upper()}).", s)
    mf = pd.read_csv(CLEAN / "manifest.csv")
    vs = verification_summary(mf)
    p = verification_image(vs, OUT / "data" / "verification_summary.png",
                           style.footer_text(dv, None, "2024-25 to 2026-27", int(vs.comparisons.sum()), "comparisons"))
    man.add(p, "static", "data", None, "Verification: comparisons and mismatches per season and stat, team and player level.",
            "2024-25..2026-27")
    pm = pd.read_parquet(CLEAN / "player_tables" / "player_match.parquet")
    p = distributions_image(pm, OUT / "data" / "distributions_by_season.png",
                            style.footer_text(dv, None, "2024-25 to 2026-27", int(pm.groupby(["match_id", "team"]).ngroups), "team-matches"))
    man.add(p, "static", "data", None, "Passes, shots, touches, tackles, clearances and goals per team per match, by season.",
            "2024-25..2026-27")

    # ---------------------------------------------------------------- xG
    S = load_xg_dev(mdir)
    np_s = dev_only(S[~S.is_penalty].copy())
    settings = json.loads((mdir / "settings.json").read_text())
    spec = settings["features"]
    d, fold_of = xg_v12.dev_frame(xg_v12.load_shots())
    model = v1.LogitModel([spec]).fit(d)
    n_dev = len(np_s)
    foot_all = style.footer_text(dv, mv, "2024-25 + 2025-26", n_dev)

    # a) xG surfaces
    med = {"assist_type": "other pass", "won_by": "other regain", "poss_seconds_log": float(d.poss_seconds_log.median()),
           "poss_passes": float(d.poss_passes.median()), "progress_10s": float(d.progress_10s.median()), "pressure_3s": 0.0,
           "first_time": False, "volley": False, "individual_play": False, "situation_v12": "open play", "body_part": "right foot",
           **{b: False for b in xg_v12.PREV_BINS}}
    scen = [("Right foot, open play, after a pass", {}),
            ("Header from a cross", {"body_part": "head", "assist_type": "cross", "prev_cross": True}),
            ("Right foot after a high regain", {"won_by": "high regain", "prev_regain": True, "assist_type": "none"})]
    xs, ys = np.arange(60.25, 105, 0.5), np.arange(0.25, 68, 0.5)
    fig = style.figure((12, 5.6))
    cmap = style.seq_cmap()
    for k, (name, c) in enumerate(scen):
        ax = fig.add_axes([0.01 + k * 0.31, 0.12, 0.3, 0.74])
        g = surface_frame(model, c, xs, ys, med)
        z = model.predict(g).reshape(len(ys), len(xs))
        X, Y = np.meshgrid(xs, ys)
        ppx, ppy = P.to_plot(X, Y, "vertical")
        im = ax.pcolormesh(ppx, ppy, z, cmap=cmap, vmin=0, vmax=0.6, shading="auto", rasterized=True, zorder=0)
        P.draw_pitch(ax, "half", "vertical")
        ax.set_ylim(60, 107)
        ax.set_title(name, loc="left", fontsize=10)
    cax = fig.add_axes([0.94, 0.2, 0.012, 0.58])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("xG (capped at 0.6)", fontsize=8.5)
    fig.suptitle("xG surface: the model's xG for the same shot from every point (xg-v1.2, fitted on 2024-25 + 2025-26)",
                 x=0.01, ha="left", fontsize=12, fontweight="semibold", color=th["ink"])
    fig.text(0.01, 0.89, "Other features held at typical values: no pressure, median possession length, not first-time, "
             "not a volley. Shot zone follows the location.", fontsize=8.5, color=th["muted"])
    p = style.save(fig, OUT / "xg" / "xg_surface.png", style.footer_text(dv, mv, "2024-25 + 2025-26", len(d)))
    man.add(p, "static", "xg", mv, "xG surface for a right-foot shot, a header from a cross and a shot after a high regain.", "dev")

    # b) calibration
    y, pr = np_s.goal.values, np_s.xg.values
    b = np.minimum((pr * 10).astype(int), 9)
    cal = pd.DataFrame({"b": b, "y": y, "p": pr}).groupby("b").agg(n=("y", "size"), obs=("y", "mean"), pred=("p", "mean"))
    lo, hi = wilson(cal.obs * cal.n, cal.n)
    fig = style.figure((7, 7.6))
    ax = fig.add_axes([0.11, 0.33, 0.85, 0.57])
    axn = fig.add_axes([0.11, 0.08, 0.85, 0.17], sharex=ax)
    ax.axvspan(0.4, 0.8, color=style.DIVERGING_POLES["under"], alpha=0.07, lw=0)
    ax.text(0.6, 0.06, "0.4–0.8: over-predicted\n(about 10% in development)", ha="center", fontsize=8, color=style.DIVERGING_POLES["under"])
    ax.plot([0, 1], [0, 1], ls="--", color=th["faint"], lw=1.1)
    ax.text(0.03, 0.2, "dashed: perfect calibration", fontsize=8, color=th["muted"])
    ax.errorbar(cal.pred, cal.obs, yerr=[cal.obs - lo, hi - cal.obs], fmt="o-", color=cols[0], ms=6, mec=th["surface"],
                mew=1.4, elinewidth=1, capsize=0)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_ylabel("observed goal rate (90% interval)")
    ax.set_title("Calibration, out-of-fold (10 equal-width bins)", loc="left")
    axn.bar(cal.index / 10 + 0.05, cal.n, width=0.08, color=cols[0])
    for xv, n in zip(cal.index / 10 + 0.05, cal.n):
        axn.text(xv, n, f"{n:,}", ha="center", va="bottom", fontsize=7, color=th["muted"])
    axn.set_yscale("log")
    axn.set_ylim(1, cal.n.max() * 5)
    axn.set_ylabel("shots (log)")
    axn.set_xlabel("predicted xG")
    p = style.save(fig, OUT / "xg" / "calibration.png", foot_all)
    man.add(p, "static", "xg", mv, "Calibration with 90% intervals and counts; the 0.4–0.8 bins are over-predicted.", "dev")

    # c) ablation / candidates, log loss per fold
    r11 = json.loads((ROOT / "data" / "model" / "xg_v1.1" / "dev_results.json").read_text())
    r12 = json.loads((mdir / "dev_results.json").read_text())
    fw = r11["forward"]
    runs = [("BASE", r11["base"]["fold_ll"]),
            ("+G3", next(t for t in fw if t["candidate"] == "G3" and t["step"] == 1)["run"]["fold_ll"]),
            ("+G1", next(t for t in fw if t["candidate"] == "G1" and t["step"] == 2)["run"]["fold_ll"])]
    runs += [(f"{c['candidate']}" if c["candidate"] != "A" else "A (v1.2 main)", c["fold_ll"])
             for c in r12["candidates"] if c["candidate"] != "B"]
    oofc = pd.read_parquet(mdir / "oof_candidates.parquet")
    pv = pd.read_parquet(mdir / "xg_shot_predictions.parquet").set_index("event_uid")
    for var, label in (("xg_bigchance", "+ big chance"), ("xg_context", "+ context")):
        pp = pv.loc[oofc.event_uid, var].values
        runs.append((label, [v1.metrics(oofc.goal.values[oofc.fold == f], pp[oofc.fold == f])["log_loss"] for f in range(5)]))
    fig = style.figure((9.5, 5.2))
    ax = fig.add_axes([0.08, 0.14, 0.86, 0.72])
    arr = np.array([r[1] for r in runs])
    for f in range(5):
        ax.plot(range(len(runs)), arr[:, f], color=th["faint"], lw=0.9, marker="o", ms=3.5, zorder=2)
        ax.text(len(runs) - 0.9, arr[-1, f], f"fold {f + 1}", fontsize=7.5, color=th["muted"], va="center")
    ax.plot(range(len(runs)), arr.mean(1), color=cols[0], lw=2.2, marker="o", ms=6, zorder=3, label="mean of folds")
    ax.axvline(2.5, color=th["axis"], lw=0.8, ls=":")
    ax.set_ylim(arr.min() - 0.001, arr.max() + 0.003)
    ax.text(1, arr.max() + 0.0012, "v1.1 forward selection (before the free-kick fix)", ha="center", fontsize=8, color=th["muted"])
    ax.text(6, arr.max() + 0.0012, "v1.2 candidates and variants (after the fix)", ha="center", fontsize=8, color=th["muted"])
    ax.set_xticks(range(len(runs)), [r[0] for r in runs], fontsize=8.5)
    ax.set_xlim(-0.4, len(runs) - 0.2)
    ax.set_ylabel("log loss (lower is better)")
    ax.legend(loc="lower left", fontsize=8)
    ax.set_title("Log loss per fold: feature groups, candidate models and variants", loc="left")
    p = style.save(fig, OUT / "xg" / "ablation_per_fold.png", foot_all)
    man.add(p, "static", "xg", mv, "Log loss per fold for BASE, +G3, +G1, the v1.2 candidates and the big-chance/context variants.", "dev")

    # d) feature effects
    coefs = []
    for f in range(5):
        coefs.append(v1.LogitModel([spec]).fit(d[fold_of != f]).coefficients())
    C = pd.concat(coefs, axis=1)
    C = C[["_ns" not in c for c in C.index]]
    full = model.coefficients().reindex(C.index)
    eff = pd.DataFrame({"or": np.exp(full), "lo": np.exp(C.min(1)), "hi": np.exp(C.max(1))})
    eff = eff.iloc[::-1]
    H = 0.24 * len(eff) + 2.0
    fig = style.figure((7.5, H))
    ax = fig.add_axes([0.38, 1.0 / H, 0.58, 1 - 1.55 / H])
    yy = np.arange(len(eff))
    same = (np.sign(np.log(eff.lo)) == np.sign(np.log(eff.hi)))
    ax.hlines(yy, eff.lo, eff.hi, color=np.where(same, cols[0], th["faint"]), lw=2)
    ax.scatter(eff["or"], yy, color=np.where(same, cols[0], th["faint"]), s=22, zorder=3)
    ax.axvline(1, color=th["axis"], lw=1)
    ax.set_xscale("log")
    ax.set_yticks(yy, [pretty(c) for c in eff.index], fontsize=8)
    ticks = [0.25, 0.5, 1, 2, 4]
    ax.set_xticks(ticks, [f"{v:g}" for v in ticks])
    ax.minorticks_off()
    ax.set_xlabel("odds ratio, log scale\ndot: all development data · line: range over the 5 training folds", fontsize=8.5)
    ax.set_title("Feature effects (blue: same direction in every fold)", loc="left")
    p = style.save(fig, OUT / "xg" / "feature_effects.png", style.footer_text(dv, mv, "2024-25 + 2025-26", len(d)))
    man.add(p, "static", "xg", mv, "Odds ratios with fold ranges for every feature in the main model (splines not shown).", "dev")

    # e) player shot maps, f) finishing, g) team scatter
    ps = pd.read_parquet(mdir / "player_season_xg.parquet")
    ps = dev_only(ps[ps.season.isin(DEV)])
    for s in DEV:
        top = ps[(ps.season == s) & ~ps.is_all_row].nlargest(20, "npxg")
        fig = style.figure((12, 13.5))
        for k, r in enumerate(top.itertuples()):
            ax = fig.add_subplot(4, 5, k + 1)
            P.draw_pitch(ax, "half", "vertical", lw=0.7)
            sh = np_s[(np_s.season == s) & (np_s.player_id == r.player_id) & (np_s.team_id == r.team_id)].sort_values("xg")
            px, py = P.to_plot(sh.x, sh.y, "vertical")
            sz = 6 + 220 * sh.xg
            ax.scatter(px[sh.goal == 0], py[sh.goal == 0], s=sz[sh.goal == 0], facecolor="none", edgecolor=cols[0], lw=0.8)
            ax.scatter(px[sh.goal == 1], py[sh.goal == 1], s=sz[sh.goal == 1], color=cols[0], edgecolor=th["surface"], lw=0.4)
            ax.set_ylim(52, 107)
            ax.set_title(f"{r.player_name}\n{r.team} · {len(sh)} shots\nnpxG {r.npxg:.1f} ({r.npxg_lo:.1f}–{r.npxg_hi:.1f}) · "
                         f"{int(r.np_goals)} goals", fontsize=7.6, loc="left")
        fig.suptitle(f"Top 20 by npxG, {s}: dot size = xG, filled = goal", x=0.01, ha="left", fontsize=13,
                     fontweight="semibold", color=th["ink"])
        fig.tight_layout(rect=(0, 0.02, 1, 0.97))
        p = style.save(fig, OUT / "xg" / f"shot_maps_top20_{s}.png",
                       style.footer_text(dv, mv, s, int((np_s.season == s).sum())))
        man.add(p, "static", "xg", mv, f"Shot maps of the top 20 by npxG, {s}, with npxG interval and goals.", s)

        # finishing: players with 30+ non-penalty shots (one row per player-season; movers use their ALL row)
        cnt = np_s[np_s.season == s].groupby("player_id").size()
        sub = ps[ps.season == s]
        movers = set(sub[sub.is_all_row].player_id)
        sub = sub[(sub.is_all_row) | (~sub.player_id.isin(movers))]
        sub = sub[sub.player_id.map(cnt).fillna(0) >= 30].copy()
        sub["band_lo"], sub["band_hi"] = sub.np_goals_pred_lo - sub.npxg, sub.np_goals_pred_hi - sub.npxg
        sub["gap"] = sub.np_goals - sub.npxg
        sub = sub.sort_values("gap")
        beyond = (sub.np_goals < sub.np_goals_pred_lo) | (sub.np_goals > sub.np_goals_pred_hi)
        fig = style.figure((8, 0.15 * len(sub) + 1.8))
        ax = fig.add_axes([0.3, 0.05, 0.66, 1 - 1.2 / (0.15 * len(sub) + 1.8)])
        yy = np.arange(len(sub))
        ax.barh(yy, sub.band_hi - sub.band_lo, left=sub.band_lo, height=0.7, color=th["grid"], lw=0)
        colr = np.where(~beyond, th["muted"], np.where(sub.gap > 0, style.DIVERGING_POLES["over"], style.DIVERGING_POLES["under"]))
        ax.scatter(sub.gap, yy, color=colr, s=16, zorder=3)
        ax.axvline(0, color=th["axis"], lw=1)
        lab = [f"{n} ({t if not a else 'two clubs'}, {int(cnt[pid])})" for n, t, a, pid in
               zip(sub.player_name, sub.team, sub.is_all_row, sub.player_id)]
        ax.set_yticks(yy, lab, fontsize=6.6)
        ax.set_ylim(-1, len(sub))
        ax.set_xlabel("non-penalty goals minus npxG; grey band = 90% range that chance alone produces for these shots")
        ax.set_title(f"Finishing, {s}: players with 30+ non-penalty shots\nColoured = beyond chance "
                     f"({int(beyond.sum())} of {len(sub)}; blue above, red below)", loc="left", fontsize=10)
        ax.set_xlabel("non-penalty goals minus npxG\ngrey band = 90% range that chance alone produces for these shots",
                      fontsize=8.5)
        p = style.save(fig, OUT / "xg" / f"finishing_{s}.png", style.footer_text(dv, mv, s, len(sub), "players"))
        man.add(p, "static", "xg", mv, f"Goals minus xG with noise bands, every player with 30+ shots, {s}.", s)

    tmx = pd.read_parquet(mdir / "team_match_xg.parquet")
    tmx = dev_only(tmx[tmx.season.isin(DEV)])
    agg = tmx.groupby(["season", "team"])[["npxg_for", "npxg_against"]].sum().reset_index()
    fig = style.figure((12, 6))
    axes = []
    for k, s in enumerate(DEV):
        ax = fig.add_subplot(1, 2, k + 1)
        a = agg[agg.season == s]
        axes.append((ax, a))
        ax.scatter(a.npxg_for, a.npxg_against, color=cols[0], s=28, zorder=3)
        lo_, hi_ = min(a.npxg_for.min(), a.npxg_against.min()) - 3, max(a.npxg_for.max(), a.npxg_against.max()) + 3
        ax.plot([lo_, hi_], [lo_, hi_], ls="--", color=th["faint"], lw=1)
        ax.set_xlim(lo_, hi_)
        ax.set_ylim(hi_, lo_)
        ax.set_xlabel("npxG for")
        ax.set_ylabel("npxG against (axis reversed: better defence is higher)")
        ax.set_title(f"{s}: up and right is better", loc="left", fontsize=10)
    fig.suptitle("Team npxG for vs against", x=0.01, ha="left", fontsize=12, fontweight="semibold", color=th["ink"])
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    for ax, a in axes:                                   # after layout, so label boxes are final
        style.place_labels(ax, a.npxg_for.tolist(), a.npxg_against.tolist(), a.team.tolist())
    p = style.save(fig, OUT / "xg" / "team_xg_for_against.png", style.footer_text(dv, mv, "2024-25 + 2025-26", len(agg), "team-seasons"))
    man.add(p, "static", "xg", mv, "Team npxG for vs against per season, labelled.", "dev")

    # h) shot explorer, i) player comparison
    mm = m.set_index("match_id")
    np_s = np_s.sort_values(["season", "match_id", "event_uid"]).reset_index(drop=True)
    con = contributions(model, np_s)
    lk = {"seasons": DEV, "teams": sorted(np_s.team.unique()), "players": sorted(np_s.player_name.fillna("?").unique()),
          "bodies": sorted(np_s.body_part.unique()), "situations": sorted(np_s.situation_v12.unique())}
    mids = sorted(np_s.match_id.unique())
    lk["matches"] = [f"{mm.loc[i, 'home_team']} {mm.loc[i, 'home_score']}-{mm.loc[i, 'away_score']} {mm.loc[i, 'away_team']} "
                     f"({str(mm.loc[i, 'start_time'])[:10]})" for i in mids]
    ix = {k: {v: i for i, v in enumerate(lk[k])} for k in ("teams", "players", "bodies", "situations")}
    mix = {v: i for i, v in enumerate(mids)}
    shots_js = {"x": np_s.x.round(1).tolist(), "y": np_s.y.round(1).tolist(), "xg": np_s.xg.round(3).tolist(),
                "lo": np_s.xg_lo.round(3).tolist(), "hi": np_s.xg_hi.round(3).tolist(), "goal": np_s.goal.astype(int).tolist(),
                "s": np_s.season.map({s: i for i, s in enumerate(DEV)}).tolist(), "t": np_s.team.map(ix["teams"]).tolist(),
                "p": np_s.player_name.fillna("?").map(ix["players"]).tolist(), "b": np_s.body_part.map(ix["bodies"]).tolist(),
                "c": np_s.situation_v12.map(ix["situations"]).tolist(), "m": np_s.match_id.map(mix).tolist(),
                "min": np_s.minute.astype(int).tolist(), "con": con}
    p = interactive.shot_explorer(OUT / "xg" / "shot_explorer.html", {"shots": shots_js, "lk": lk}, foot_all,
                                  "Shot explorer (xg-v1.2)",
                                  "Every non-penalty shot of 2024-25 and 2025-26 with its out-of-fold xG. Filter, hover, click. "
                                  "Contributions are from the logistic regression fitted on all development data.")
    man.add(p, "interactive", "xg", mv, "Shot explorer: every shot, filters, xG interval and feature contributions.", "dev")
    players = []
    pr_rows = ps[~ps.is_all_row]
    for r in pr_rows.itertuples():
        ids = np_s.index[(np_s.season == r.season) & (np_s.player_id == r.player_id) & (np_s.team_id == r.team_id)].tolist()
        if len(ids) < 10:
            continue
        players.append({"name": r.player_name, "s": DEV.index(r.season), "t": ix["teams"][r.team], "minutes": float(r.minutes),
                        "npxg": round(float(r.npxg), 2), "npxg_lo": round(float(r.npxg_lo), 2), "npxg_hi": round(float(r.npxg_hi), 2),
                        "npxg90": round(float(r.npxg_p90), 3) if pd.notna(r.npxg_p90) else None, "goals": int(r.np_goals),
                        "gmx": round(float(r.np_goals_minus_xg), 2), "gmx_lo": float(r.gmx_lo), "gmx_hi": float(r.gmx_hi),
                        "beyond": bool(r.gap_beyond_noise), "xa": round(float(r.xa), 2), "shots": ids})
    p = interactive.player_comparison(OUT / "xg" / "player_comparison.html", {"shots": shots_js, "lk": lk, "players": players},
                                      style.footer_text(dv, mv, "2024-25 + 2025-26", len(players), "player-seasons"),
                                      "Player comparison (xg-v1.2)",
                                      "Pick two player-seasons (10+ non-penalty shots): shot maps side by side, npxG per 90 and "
                                      "finishing with its noise band.")
    man.add(p, "interactive", "xg", mv, "Player comparison: two shot maps side by side with npxG/90 and finishing.", "dev")

    # j) xG race for five matches
    chosen_matches = xg_races(S, m, dv, mv, man)
    # k) goal build-up replays
    chosen_goals = goal_replays(np_s, m, dv, mv, man)

    man.keep_other_sections(("data", "xg"))
    man.write()
    gallery = write_gallery(man, dv, mv)
    if open_browser:
        try:
            os.startfile(str(gallery))
        except Exception:
            pass
    return {"manifest": man.rows, "matches": chosen_matches, "goals": chosen_goals}


def xg_races(S, m, dv, mv, man) -> list:
    S = dev_only(S)
    og = pd.read_parquet(CLEAN / "player_tables" / "own_goals_all.parquet")
    og = og[og.season.isin(DEV)]
    mm = m.set_index("match_id")
    tot = S.groupby("match_id").xg.sum()
    rows = []
    for mid, g in S.groupby("match_id"):
        r = mm.loc[mid]
        hx = g[g.team == r.home_team].xg.sum()
        ax_ = g[g.team == r.away_team].xg.sum()
        rows.append({"match_id": mid, "home_xg": hx, "away_xg": ax_, "total_xg": hx + ax_, "hs": r.home_score, "as": r.away_score})
    T = pd.DataFrame(rows).set_index("match_id")
    T["goals"] = T.hs + T["as"]
    T["upset"] = np.where(T.hs > T["as"], T.away_xg - T.home_xg, np.where(T["as"] > T.hs, T.home_xg - T.away_xg, -9))
    picks, used = [], set()

    def pick(series, why):
        for mid in series.index:
            if mid not in used:
                used.add(mid)
                picks.append((mid, why))
                return

    pick(T.total_xg.sort_values(ascending=False), "highest combined xG")
    pick(T.upset.sort_values(ascending=False), "biggest xG upset (winner had far less xG)")
    pick(T.sort_values(["goals", "total_xg"], ascending=False).goals, "most goals")
    pick(T[(T.hs == 0) & (T["as"] == 0)].total_xg.sort_values(ascending=False), "goalless despite the most xG")
    late = []
    for mid in T.index:
        if T.loc[mid, "hs"] == T.loc[mid, "as"]:
            continue
        r = mm.loc[mid]
        h1 = json.loads(r.period_end_minutes)["1"] if isinstance(r.period_end_minutes, str) else 45
        g = S[(S.match_id == mid) & (S.goal == 1)]
        o = og[og.match_id == mid]
        ev = [(float(elapsed(np.array([p]), np.array([mi]), np.array([se], float), h1)[0]), tm == r.home_team)
              for p, mi, se, tm in zip(g.period, g.minute.astype(float), g.second.astype(float), g.team)]
        ev += [(float(elapsed(np.array([p]), np.array([mi]), np.array([se], float), h1)[0]), tm != r.home_team)
               for p, mi, se, tm in zip(o.period, o.minute.astype(float), o.second.astype(float), o.team)]
        ev.sort()
        h = a = 0
        for t_, home in ev:
            before = (h, a)
            h, a = h + home, a + (not home)
            if t_ >= 90 and before[0] == before[1] and (h, a) == (T.loc[mid, "hs"], T.loc[mid, "as"]):
                late.append(mid)
    pick(T.loc[late].total_xg.sort_values(ascending=False), "won by a goal from the 90th minute on")
    out = []
    for mid, why in picks:
        r = mm.loc[mid]
        pe = json.loads(r.period_end_minutes) if isinstance(r.period_end_minutes, str) else {"1": 45, "2": 90}
        h1, h2 = float(pe["1"]), float(pe["2"])
        end = h1 + (h2 - 45)
        g = S[S.match_id == mid]
        series, markers = {}, []
        for team in (r.home_team, r.away_team):
            gt = g[g.team == team]
            t = elapsed(gt.period.values, gt.minute.values.astype(float), gt.second.values.astype(float), h1)
            o = np.argsort(t)
            xs_ = np.concatenate([[0], t[o], [end]])
            ys_ = np.concatenate([[0], np.cumsum(gt.xg.values[o]), [gt.xg.sum()]])
            series[f"{team} {gt.xg.sum():.2f}"] = (xs_, ys_)
            for tt, xv, gl, pl in zip(t[o], np.cumsum(gt.xg.values[o]), gt.goal.values[o], gt.player_name.values[o]):
                if gl:
                    markers.append((f"{team} {gt.xg.sum():.2f}", tt, xv, f"{int(tt)}' {pl.split()[-1]}"))
        o_ = og[og.match_id == mid]
        for p_, mi, se, tm in zip(o_.period, o_.minute.astype(float), o_.second.astype(float), o_.team):
            ben = r.away_team if tm == r.home_team else r.home_team
            name = next(k for k in series if k.startswith(ben))
            tt = float(elapsed(np.array([p_]), np.array([mi]), np.array([se]), h1)[0])
            xs_, ys_ = series[name]
            yv = ys_[np.searchsorted(xs_, tt, side="right") - 1]
            markers.append((name, tt, yv, f"{int(tt)}' own goal"))
        season = r.season_f
        title = f"{r.home_team} {r.home_score}-{r.away_score} {r.away_team} ({str(r.start_time)[:10]}): cumulative xG"
        stem = OUT / "xg" / f"xg_race_{mid}"
        paths = animate.line_race(series, stem, style.footer_text(dv, mv, season, len(g)), title,
                                  "minutes played (incl. added time; HT at the dotted line)", "cumulative xG",
                                  highlight=list(series), markers=markers, steps_per_x=1, vlines=[(h1, "HT")])
        for q in paths:
            man.add(q, "animated", "xg", mv, f"xG race: {title.split(':')[0]} — {why} ({q.suffix[1:].upper()}).", season)
        out.append({"match_id": int(mid), "match": title.split(":")[0], "why": why, "files": [str(q.relative_to(OUT)) for q in paths],
                    "bytes": [q.stat().st_size for q in paths]})
    return out


def goal_replays(np_s, m, dv, mv, man) -> list:
    import xg_features as xf
    np_s = dev_only(np_s)
    goals = np_s[np_s.goal == 1].copy()
    picks, used = [], set()

    def pick(df, why):
        for r in df.itertuples():
            if r.event_uid not in used:
                used.add(r.event_uid)
                picks.append((r, why))
                return
    pick(goals.sort_values("xg", ascending=False), "highest-xG goal")
    pick(goals.sort_values("xg"), "lowest-xG goal")
    quick = goals[(goals.won_by == "high regain") & (goals.poss_seconds <= 12)]
    pick(quick.sort_values("progress_10s", ascending=False),
         "regain and score (won high, scored within 12 s, most ground gained)")
    pick(goals[(goals.situation_v12 == "corner") & goals.poss_passes.between(2, 6)].sort_values("xg", ascending=False),
         "corner (short routine, highest xG)")
    pick(goals.sort_values(["poss_passes", "poss_seconds"], ascending=False), "longest build-up (most passes)")
    mm = m.set_index("match_id")
    cols = ["match_id", "event_uid", "team_event_id", "period", "minute", "second", "team_id", "team", "type", "outcome",
            "x_m", "y_m", "is_own_goal", "player_name", "qualifiers"]
    out = []
    for r, why in picks:
        ev = pd.read_parquet(CLEAN / "events_all.parquet", columns=cols, filters=[("match_id", "==", int(r.match_id))])
        ev = ev.reset_index(drop=True)
        ev["q"] = ev.qualifiers.map(lambda s: {q["type"] for q in json.loads(s)})
        poss = xf.possessions(ev)
        ev = ev.join(poss)
        gi = ev.index[ev.event_uid == r.event_uid][0]
        pid = ev.loc[gi, "poss_id"]
        seq = ev[(ev.poss_id == pid) & (ev.index <= gi)]
        n_poss = len(seq)
        seq = seq.tail(30)
        # show the action that won the ball (a tackle or interception just before the possession starts)
        start = seq.index[0]
        prior = ev.loc[max(0, start - 3):start - 1]
        won = prior[(prior.team_id == r.team_id) & prior.type.isin(["Tackle", "Interception", "BlockedPass"])]
        if len(won) and len(seq) < 30:
            seq = pd.concat([won.tail(1), seq])
        steps = []
        for e in seq.itertuples():
            att = e.team_id == r.team_id
            x, y = (e.x_m, e.y_m) if att else (105 - e.x_m, 68 - e.y_m)
            if pd.isna(x):
                continue
            who = e.player_name if isinstance(e.player_name, str) else e.team
            steps.append({"x": float(x), "y": float(y), "attacking": bool(att), "shot": e.Index == gi,
                          "label": f"{int(e.minute)}' {who} — {e.type}" + ("" if att else f" ({e.team})")})
        mr = mm.loc[r.match_id]
        title = f"{mr.home_team} {mr.home_score}-{mr.away_score} {mr.away_team}: {r.player_name}, {int(r.minute)}'"
        shown = (f"last 30 of {n_poss} events in the possession" if n_poss > 30
                 else f"{n_poss} events in the possession" + (" + the ball-winning action" if len(seq) > n_poss else ""))
        final = f"Goal · xG {r.xg:.2f} (90% {r.xg_lo:.2f}–{r.xg_hi:.2f}) · {shown}"
        stem = OUT / "xg" / f"goal_replay_{r.event_uid}"
        paths = animate.pitch_sequence(steps, stem, style.footer_text(dv, mv, r.season, len(steps), "events"), title, final)
        for q in paths:
            man.add(q, "animated", "xg", mv, f"Goal build-up: {r.player_name} ({mr.home_team} v {mr.away_team}) — {why} "
                    f"({q.suffix[1:].upper()}).", r.season)
        out.append({"event_uid": r.event_uid, "goal": title, "why": why, "xg": float(r.xg), "events": len(steps),
                    "possession_events": n_poss,
                    "files": [str(q.relative_to(OUT)) for q in paths], "bytes": [q.stat().st_size for q in paths]})
    return out


def write_gallery(man: Manifest, dv: str, mv: str) -> Path:
    tpl = TEMPLATE.read_text(encoding="utf-8")
    parts = []
    for key, label in SECTIONS:
        rows = [r for r in man.rows if r["section"] == key and not r["file"].endswith(".mp4")]
        cards = []
        for r in rows:
            f = r["file"]
            mp4 = f[:-4] + ".mp4" if f.endswith(".gif") else None
            has_mp4 = mp4 and any(x["file"] == mp4 for x in man.rows)
            thumb = (f'<img src="{html.escape(f)}" alt="" loading="lazy">' if f.endswith((".png", ".gif"))
                     else '<span class="ph">Open interactive view</span>')
            extra = f' · <a href="{html.escape(mp4)}">MP4</a>' if has_mp4 else ""
            name = Path(f).stem.replace("_", " ")
            cards.append(f'<div class="card"><a class="thumb" href="{html.escape(f)}">{thumb}</a><div class="t">'
                         f'<a href="{html.escape(f)}">{html.escape(name)}</a><span class="tag">{r["type"]}</span>{extra}'
                         f'<div class="c">{html.escape(r["caption"])}</div></div></div>')
        parts.append(f"<h2>{html.escape(label)}</h2><div class=\"grid\">{''.join(cards)}</div>")
    models = sorted({r["model_version"] for r in man.rows if r["model_version"]})
    page = (tpl.replace("{{TITLE}}", "Visuals gallery")
            .replace("{{SUBTITLE}}", "Data and model visuals. Model visuals use out-of-fold predictions for 2024-25 and 2025-26; "
                                     "nothing compares 2026-27 outcomes with a model here.")
            .replace("{{SECTIONS}}", "\n".join(parts))
            .replace("{{FOOTER}}", f"{dv} · {' · '.join(models) or mv} · built {date.today().isoformat()} · {len(man.rows)} files"))
    p = OUT / "index.html"
    p.write_text(page, encoding="utf-8")
    return p


if __name__ == "__main__":
    res = build(open_browser="--no-open" not in sys.argv)
    print(json.dumps({"matches": res["matches"], "goals": res["goals"], "files": len(res["manifest"])}, indent=1, default=str))
