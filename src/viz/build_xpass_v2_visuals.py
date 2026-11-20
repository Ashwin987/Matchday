"""xPass v2 visuals (reports/visuals/xpass_v2/), added to the shared gallery and manifest (earlier sections kept).

    python src/viz/build_xpass_v2_visuals.py [--no-open]

Development seasons only for anything showing PCOE or out-of-fold xPass.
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
import xpass_model as xm  # noqa: E402
import xpass_v2_model as m2  # noqa: E402
from viz import animate, pitch as P, style  # noqa: E402
from viz import build_visuals as bv  # noqa: E402

OUT = bv.OUT / "xpass_v2"
MV = m2.MODEL_VERSION
DEV = xm.DEV


def build(open_browser=True) -> dict:
    with style.theme("light"):
        return _build(open_browser)


def _build(open_browser=True) -> dict:
    from build_player_tables import data_version
    dv = data_version()
    OUT.mkdir(parents=True, exist_ok=True)
    th, cols = style.THEMES["light"], style.palette("light")
    settings, h = m2.settings_and_hash()
    dev = json.loads((m2.OUT / "dev_results.json").read_text())
    new = []
    foot = style.footer_text(dv, MV, "2024-25 + 2025-26", None)

    # 1. surfaces: high press vs low block, and the difference
    s = np.load(m2.OUT / "surfaces.npz")
    tab = pd.read_csv(m2.OUT / "surface_high_press_vs_low_block.csv")
    xs, ys, hi, lo = s["xs"], s["ys"], s["high_press"], s["low_block"]
    fig = style.figure((13.333, 4.9))
    cmap = style.seq_cmap()
    for k, (name, z, cm, vmin, vmax) in enumerate([("against a high press (top 20% pressing height)", hi, cmap, 0, 1),
                                                  ("against a low block (bottom 20%)", lo, cmap, 0, 1),
                                                  ("difference: high press minus low block", hi - lo, style.div_cmap(), -0.08, 0.08)]):
        ax = fig.add_axes([0.01 + k * 0.33, 0.1, 0.29, 0.7])
        im = ax.pcolormesh(xs, ys, z, cmap=cm, vmin=vmin, vmax=vmax, shading="auto", rasterized=True, zorder=0)
        P.draw_pitch(ax, "full", "horizontal")
        ax.set_title(name, loc="left", fontsize=9.3)
        cax = fig.add_axes([0.01 + k * 0.33 + 0.295, 0.18, 0.008, 0.5])
        cb = fig.colorbar(im, cax=cax)
        cb.ax.tick_params(labelsize=7)
    whole = tab[tab.zone == "whole pitch"].iloc[0]
    fig.text(0.01, 0.95, "xPass v2: a short forward ground pass against a high press vs a low block (attacking left to right)",
             fontsize=11.5, fontweight="semibold", color=th["ink"])
    fig.text(0.01, 0.925, f"Mean completion probability: high press {whole.high_press:.3f}, low block {whole.low_block:.3f} "
             f"(difference {whole.difference:+.3f}). Other features at typical values; opponent = mean pre-match profile "
             "of each group." + ("" if set(xm.spec_features(settings["features"])) & {c for c in m2.f2.OPP["num"]} else
                                  "\nIDENTICAL BY CONSTRUCTION: no opponent (OPP) feature passed selection, so the chosen "
                                  "v2 model has no input describing the press; a zero difference is not evidence that "
                                  "pressing does not matter."), fontsize=8.5, color=th["muted"], va="top")
    p = style.save(fig, OUT / "surface_high_press_vs_low_block.png", foot)
    new.append((p, "static", "Completion surfaces for a short pass against a high press vs a low block, and the difference.", "dev"))

    # 2. PCOE v1 vs v2 by team style and by position
    st = pd.read_csv(m2.OUT / "pcoe_by_team_style_incl_path_b.csv").set_index("style")
    pos = pd.read_csv(m2.OUT / "pcoe_by_position_incl_path_b.csv").set_index("position_group")
    series = [("v1", "xpass-v1"), ("v2 (chosen)", "xpass-v2 (chosen: v1 features retuned)"),
              ("path (b) START, not chosen", "path (b): + START context (not chosen)")]
    fig = style.figure((13.333, 5.6))
    ax = fig.add_axes([0.06, 0.14, 0.36, 0.68])
    order = ["possession", "middle", "direct"]
    for k, (col, lab) in enumerate(series):
        v = st.loc[order, col]
        ax.bar(np.arange(3) + (k - 1) * 0.27, v, width=0.25, color=cols[k], label=lab)
        for i, val in enumerate(v):
            ax.text(i + (k - 1) * 0.27, val + (0.02 if val >= 0 else -0.02), f"{val:+.2f}", ha="center",
                    va="bottom" if val >= 0 else "top", fontsize=7.5, color=th["ink"])
    ax.axhline(0, color=th["axis"], lw=0.9)
    ax.set_xticks(range(3), ["possession-heavy", "middle", "direct"])
    ax.set_ylabel("team PCOE per 100 passes")
    ax.set_title("By team style (v1's tertiles of passes-so-far)", fontsize=9.5, loc="left")
    ax.legend(fontsize=7.5, loc="lower left")
    ax2 = fig.add_axes([0.58, 0.14, 0.4, 0.68])
    pv = pos.sort_values("v1")
    yy = np.arange(len(pv))
    for i, (g, r) in enumerate(pv.iterrows()):
        ax2.plot([r.min(), r.max()], [i, i], color=th["faint"], lw=1.2, zorder=1)
    for k, (col, lab) in enumerate(series):
        ax2.scatter(pv[col], yy, color=cols[k], s=40, zorder=3, label=lab, edgecolor=th["surface"])
    ax2.axvline(0, color=th["axis"], lw=0.9)
    ax2.set_yticks(yy, pv.index)
    ax2.set_xlabel("median open-play PCOE per 100 passes (players with 1,000+ open-play passes)")
    ax2.set_title("By position group", fontsize=9.5, loc="left")
    ax2.legend(fontsize=7.5, loc="lower right")
    fig.text(0.02, 0.95, "PCOE: xpass-v1, xpass-v2 and the START-context model of path (b) (development seasons, out-of-fold)",
             fontsize=11.5, fontweight="semibold", color=th["ink"])
    fig.text(0.02, 0.905, "No context group passed the rules, so the chosen v2 is v1's features retuned. Path (b) (base + START) "
             "was not chosen (it failed the through-ball calibration check); shown as point estimates for comparison.",
             fontsize=8.5, color=th["muted"])
    p = style.save(fig, OUT / "pcoe_v1_vs_v2_style_position.png", foot)
    new.append((p, "static", "PCOE by team style (team level) and by position (player medians): v1, chosen v2, and path (b) with START (not chosen).", "dev"))

    # 3. per-fold selection chart
    fig = style.figure((13.333, 5.4))
    gcol = {"START": cols[0], "OPP": cols[1], "OWN": cols[2]}
    allv = [r[f"fold{f}_delta_ll"] for p in ("a", "b") for r in dev["paths"][p]["selection"] for f in range(1, 6)]
    lim = (min(allv) * 1.15, max(allv) * 1.15)
    for k, (p, title) in enumerate([("a", "(a) strict: pooled ECE may not rise"),
                                    ("b", "(b) clarified: pooled ECE may rise by at most 0.002")]):
        ax = fig.add_axes([0.07 + k * 0.47, 0.14, 0.36, 0.66])
        for r in dev["paths"][p]["selection"]:
            dl = [r[f"fold{f}_delta_ll"] for f in range(1, 6)]
            on = "base+START" if p == "b" and r["group"] != "START" else "current set"
            ax.plot(range(1, 6), dl, marker="o", color=gcol[r["group"]], lw=1.8,
                    label=f"+{r['group']} on {on}: {'kept' if r['kept'] else 'not kept'} (ECE {r['pooled_ece']:.5f})")
        ax.axhline(0, color=th["axis"], lw=1)
        ax.set_ylim(*lim)
        ax.set_xticks(range(1, 6))
        ax.set_xlabel("fold")
        if k == 0:
            ax.set_ylabel("change in out-of-fold log loss (below 0 = better)")
        ax.set_title(title, fontsize=9.5, loc="left")
        ax.legend(fontsize=7.3, loc="center left")
    fig.text(0.02, 0.95, "xPass v2 selection: each context group added in turn (kept only if better in all 5 folds)",
             fontsize=11, fontweight="semibold", color=th["ink"])
    fig.text(0.02, 0.905, f"Chosen path ({dev['chosen_path']}); groups kept: {', '.join(settings['groups_kept']) or 'none'}. "
             f"v2 vs v1: better in {dev['folds_v2_better']}/5 folds; decision: "
             f"{'v2 replaces v1' if settings['replaces_v1'] else 'v1 stays'}. The ECE tolerance was clarified after +START tied.",
             fontsize=8.5, color=th["muted"])
    p = style.save(fig, OUT / "selection_per_fold.png", foot)
    new.append((p, "static", "Per-fold change in log loss as START, OPP and OWN are added in turn: (a) strict ECE rule and (b) the clarified 0.002 tolerance.", "dev"))

    # 4. animation: one possession against a high-pressing opponent, v1 and v2 xPass side by side
    for q, why, season in possession_replay(dv):
        new.append((q, "animated", f"Possession replay against a high press, v1 vs v2 xPass per pass: {why} ({q.suffix[1:].upper()}).",
                    season))

    man = bv.Manifest(dv)
    with (bv.OUT / "manifest.csv").open(encoding="utf-8") as fh:
        old = [r for r in csv.DictReader(fh) if r["section"] != "xpass_v2"]
    for p, kind, cap, season in new:
        man.add(p, kind, "xpass_v2", MV, cap, season)
    man.rows = old + man.rows
    man.write()
    gallery = bv.write_gallery(man, dv, MV)
    if open_browser:
        try:
            os.startfile(str(gallery))
        except Exception:
            pass
    return {"files": [Path(p).name for p, *_ in new]}


def possession_replay(dv) -> list:
    import xg_features as xf
    df = m2.load()
    pred = pd.read_parquet(m2.OUT / "xpass_v2_predictions.parquet")
    pred = pred[pred.season.isin(DEV) & (pred.eval_status == "out-of-fold")]
    d = df[df.season.isin(DEV)].merge(pred[["event_uid", "xpass_v1", "xpass_v2"]], on="event_uid")
    q80 = d.opp_press_h_mean.quantile(0.8)
    d["diff"] = d.xpass_v2 - d.xpass_v1
    g = d[d.opp_press_h_mean >= q80].groupby(["match_id", "poss_seq"]).agg(n=("event_uid", "size"), md=("diff", lambda s: s.abs().mean()),
                                                                           x0=("x", "first"))
    g = g[(g.n >= 8) & (g.n <= 14) & (g.x0 < 40)].sort_values("md", ascending=False)
    mid, pseq = g.index[0]
    seq = d[(d.match_id == mid) & (d.poss_seq == pseq)].sort_values("event_uid", key=lambda s: s.str.split("_").str[1].astype(int)
                                                                      * 100000 + s.str.split("_").str[2].astype(int))
    cols = ["match_id", "event_uid", "minute", "player_name", "x_m", "y_m"]
    ev = pd.read_parquet(bv.CLEAN / "events_all.parquet", columns=cols, filters=[("match_id", "==", int(mid))]).set_index("event_uid")
    seq = seq.set_index("event_uid").loc[[u for u in ev.index if u in set(seq.event_uid)]].reset_index()
    steps = []
    for r in seq.itertuples():
        e = ev.loc[r.event_uid]
        mark = "" if r.completed else " — NOT completed"
        steps.append({"x": float(r.x), "y": float(r.y), "attacking": True,
                      "label": f"{int(e.minute)}' {e.player_name}: xPass v1 {r.xpass_v1:.2f} · v2 {r.xpass_v2:.2f}{mark}"})
    last = seq.iloc[-1]
    steps.append({"x": float(last.end_x), "y": float(last.end_y), "attacking": bool(last.completed),
                  "label": "ball received" if last.completed else "possession ends"})
    m = pd.read_parquet(bv.CLEAN / "matches_all.parquet", columns=["match_id", "home_team", "away_team", "home_score", "away_score"]).set_index("match_id").loc[mid]
    opp = m.away_team if seq.team.iloc[0] == m.home_team else m.home_team
    title = f"{m.home_team} {m.home_score}-{m.away_score} {m.away_team}: {seq.team.iloc[0]} vs {opp}'s high press"
    final = (f"{len(seq)} passes · mean xPass v1 {seq.xpass_v1.mean():.2f}, v2 {seq.xpass_v2.mean():.2f} · opponent pressing height "
             f"rating {seq.opp_press_h_mean.iloc[0]:+.1f} m (top 20%)")
    season = seq.season.iloc[0]
    paths = animate.pitch_sequence(steps, OUT / "possession_v1_vs_v2_high_press", style.footer_text(dv, MV, season, len(seq), "passes"),
                                   title, final, sub=4)
    (m2.OUT / "replay_choice.json").write_text(json.dumps({"match_id": int(mid), "poss_seq": int(pseq), "title": title,
                                                            "final": final}, indent=1), encoding="utf-8")
    return [(q, "the possession with the largest mean |v2 - v1| among 8-14-pass build-ups from the own 40 m", season) for q in paths]


if __name__ == "__main__":
    print(json.dumps(build(open_browser="--no-open" not in sys.argv), indent=1))
