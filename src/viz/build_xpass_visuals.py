"""xPass visuals (reports/visuals/xpass/), added to the shared gallery and manifest.

    python src/viz/build_xpass_visuals.py [--no-open]

Uses xpass-v1 out-of-fold predictions for the development seasons only (anything showing PCOE is
2024-25 / 2025-26). Same toolkit, style and footer as the xG visuals.
"""
import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))
from viz import animate, interactive, pitch as P, style  # noqa: E402
from viz import build_visuals as bv  # noqa: E402

OUT = bv.OUT / "xpass"
DEV = bv.DEV
MV = "xpass-v1"


def dev_only(df, col="season"):
    bad = set(df[col]) - set(DEV)
    if bad:
        raise ValueError(f"PCOE visuals are for development seasons only; got {sorted(bad)}")
    return df


def load():
    import xpass_model as xm
    df = xm.load()
    pred = pd.read_parquet(xm.OUT / "xpass_predictions.parquet")
    pred = pred[pred.season.isin(DEV)]
    assert (pred.eval_status == "out-of-fold").all()
    d = df[df.season.isin(DEV)].merge(pred[["event_uid", "xpass", "xpass_full", "xpass_context"]], on="event_uid")
    players = dev_only(pd.read_parquet(xm.OUT / "player_season_xpass.parquet"))
    dev = json.loads((xm.OUT / "dev_results.json").read_text())
    settings = json.loads((xm.OUT / "settings.json").read_text())
    class _Unpickler(pickle.Unpickler):            # saved while xpass_model ran as __main__
        def find_class(self, module, name):
            return getattr(xm, name) if module == "__main__" else super().find_class(module, name)
    import io
    model = _Unpickler(io.BytesIO((xm.OUT / "main_model.pkl").read_bytes())).load()
    return xm, dev_only(d), players, dev, settings, model


def surface_frame(d, xs, ys, cfg: dict, xpf):
    X, Y = np.meshgrid(xs, ys)
    x, y = X.ravel(), Y.ravel()
    ang = cfg.pop("angle_fn")(x, y)
    f = pd.DataFrame({"x": x, "y": y, "dir_cos": np.cos(ang), "dir_sin_abs": np.abs(np.sin(ang)),
                      "direction": xpf.direction(ang), "start_zone": xpf.zone(x, y),
                      "poss_seconds_log": float(d.poss_seconds_log.median()), "poss_passes": float(d.poss_passes.median()),
                      "pressure_3s": 0.0, "set_piece": "none", "body": "foot", "prev_event": "pass", "won_by": "other regain",
                      "keeper": False, "cross": False, "long_ball": False, "through_ball": False, "chipped": False,
                      "head_pass": False, "lay_off": False})
    for k, v in cfg.items():
        f[k] = v
    return f


def build(open_browser=True) -> dict:
    with style.theme("light"):
        return _build(open_browser)


def _build(open_browser=True) -> dict:
    import xpass_features as xpf
    from build_player_tables import data_version
    dv = data_version()
    xm, d, players, dev, settings, model = load()
    OUT.mkdir(parents=True, exist_ok=True)
    man = bv.Manifest(dv)
    th, cols = style.THEMES["light"], style.palette("light")
    foot = style.footer_text(dv, MV, "2024-25 + 2025-26", len(d), "passes")
    elig = players[players.passes_open_play >= 1000].copy()

    # 1. completion surface by start location
    xs, ys = np.arange(1, 105, 1.0), np.arange(0.5, 68, 1.0)
    scen = [("Short ground pass, played forward", {"angle_fn": lambda x, y: np.zeros_like(x)}, None),
            ("Long ball, played forward", {"angle_fn": lambda x, y: np.zeros_like(x), "long_ball": True}, None),
            ("Cross, aimed at the goal centre (attacking third)", {"angle_fn": lambda x, y: np.arctan2(34 - y, 105 - x) % (2 * np.pi),
                                                                   "cross": True}, 70)]
    fig = style.figure((13, 4.9))
    cmap = style.seq_cmap()
    for k, (name, cfg, xmin) in enumerate(scen):
        ax = fig.add_axes([0.01 + k * 0.315, 0.1, 0.3, 0.72])
        f = surface_frame(d, xs, ys, dict(cfg), xpf)
        z = model.predict(f).reshape(len(ys), len(xs))
        if xmin:
            z = np.where(np.meshgrid(xs, ys)[0] >= xmin, z, np.nan)
        im = ax.pcolormesh(xs, ys, z, cmap=cmap, vmin=0, vmax=1, shading="auto", rasterized=True, zorder=0)
        P.draw_pitch(ax, "full", "horizontal")
        ax.set_title(name, loc="left", fontsize=9.5)
    cax = fig.add_axes([0.955, 0.18, 0.01, 0.56])
    fig.colorbar(im, cax=cax).set_label("completion probability", fontsize=8.5)
    fig.suptitle("xPass by start location (xpass-v1, START-ONLY; attacking left to right)", x=0.01, ha="left", fontsize=12,
                 fontweight="semibold", color=th["ink"])
    fig.text(0.01, 0.875, "Other features at typical values: no pressure, after a pass, median possession length, open play, "
             "foot. The model does not know where the pass was aimed beyond its direction.", fontsize=8.3, color=th["muted"])
    p = style.save(fig, OUT / "xpass_surface.png", foot)
    man.add(p, "static", "xpass", MV, "Completion probability by start location: short ground pass, long ball, cross.", "dev")

    # 2. calibration by pass type
    groups = ["open play", "cross", "long ball", "through ball", "set pieces", "keeper passes"]
    fig = style.figure((11, 6.6))
    for k, g in enumerate(groups):
        ax = fig.add_subplot(2, 3, k + 1)
        s = d[d.calib_group == g]
        b = np.minimum((s.xpass.values * 10).astype(int), 9)
        t = pd.DataFrame({"b": b, "y": s.completed.values, "p": s.xpass.values}).groupby("b").agg(n=("y", "size"), o=("y", "mean"),
                                                                                                    pr=("p", "mean"))
        t = t[t.n >= 30]
        lo, hi = bv.wilson(t.o * t.n, t.n)
        ax.plot([0, 1], [0, 1], ls="--", color=th["faint"], lw=1)
        ax.errorbar(t.pr, t.o, yerr=[t.o - lo, hi - t.o], fmt="o-", color=cols[0], ms=4.5, mec=th["surface"], elinewidth=1)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_title(f"{g}: {len(s):,} passes; observed {s.completed.mean():.3f}, predicted {s.xpass.mean():.3f}",
                     loc="left", fontsize=8.6)
        if k % 3 == 0:
            ax.set_ylabel("observed completion")
        if k >= 3:
            ax.set_xlabel("predicted xPass (bins with 30+ passes)")
    fig.suptitle("Calibration by pass type (out-of-fold, development seasons; 90% intervals; dashed = perfect)", x=0.01,
                 ha="left", fontsize=12, fontweight="semibold", color=th["ink"])
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    p = style.save(fig, OUT / "calibration_by_type.png", foot)
    man.add(p, "static", "xpass", MV, "Calibration by pass type: open play, cross, long ball, through ball, set pieces, keeper passes.", "dev")

    # 3. log loss per fold, both candidates x both feature sets (+ context)
    names = ["START-ONLY LR", "START-ONLY GBM", "FULL LR", "FULL GBM", "context"]
    arr = np.array([dev["runs"][n]["fold"]["log_loss"] for n in names])
    fig = style.figure((9, 5))
    ax = fig.add_axes([0.09, 0.13, 0.84, 0.72])
    for f in range(5):
        ax.plot(range(len(names)), arr[:, f], color=th["faint"], lw=0.9, marker="o", ms=3.5)
        ax.text(len(names) - 0.88, arr[-1, f], f"fold {f + 1}", fontsize=7.5, color=th["muted"], va="center")
    ax.plot(range(len(names)), arr.mean(1), color=cols[0], lw=2.2, marker="o", ms=6, label="mean of folds")
    ax.set_xticks(range(len(names)), ["START-ONLY\nlogistic", "START-ONLY\nboosting", "FULL\nlogistic", "FULL\nboosting",
                                      f"context\n({settings['main_model']})"], fontsize=8.5)
    ax.set_xlim(-0.4, len(names) - 0.3)
    ax.set_ylabel("log loss (lower is better)")
    ax.legend(loc="upper right", fontsize=8)
    ax.set_title("Log loss per fold. FULL uses the end point, which partly encodes the outcome (optimistic)", loc="left", fontsize=10)
    p = style.save(fig, OUT / "log_loss_per_fold.png", foot)
    man.add(p, "static", "xpass", MV, "Log loss per fold for logistic vs boosting, START-ONLY vs FULL, and the context variant.", "dev")

    # 4. PCOE per 100 vs difficulty
    fig = style.figure((12, 5.8))
    axes = []
    for k, s in enumerate(DEV):
        ax = fig.add_subplot(1, 2, k + 1)
        e = elig[elig.season == s]
        ax.scatter(e.difficulty_open_play, e.pcoe_per100_open_play, s=14, color=cols[0], alpha=0.75, lw=0)
        ax.axhline(0, color=th["axis"], lw=1)
        ax.set_xlabel("difficulty: mean (1 − xPass), open play")
        ax.set_ylabel("open-play PCOE per 100 passes")
        ax.set_title(f"{s}: {len(e)} players with 1,000+ open-play passes", loc="left", fontsize=10)
        axes.append((ax, e))
    fig.suptitle("Completing more than expected vs attempting harder passes", x=0.01, ha="left", fontsize=12,
                 fontweight="semibold", color=th["ink"])
    fig.tight_layout(rect=(0, 0.03, 1, 0.94))
    for ax, e in axes:
        lab = pd.concat([e.nlargest(4, "pcoe_per100_open_play"), e.nsmallest(4, "pcoe_per100_open_play"),
                         e.nlargest(2, "difficulty_open_play"), e.nsmallest(2, "difficulty_open_play")]).drop_duplicates("player_id")
        style.place_labels(ax, lab.difficulty_open_play.tolist(), lab.pcoe_per100_open_play.tolist(),
                           [style.short_name(n) for n in lab.player_name], fontsize=7)
    p = style.save(fig, OUT / "pcoe_vs_difficulty.png", style.footer_text(dv, MV, "2024-25 + 2025-26", len(elig), "player-seasons"))
    man.add(p, "static", "xpass", MV, "PCOE per 100 vs pass difficulty, one dot per player-season (1,000+ open-play passes).", "dev")

    # 5. PCOE by position group
    order = elig.groupby("position_group").pcoe_per100_open_play.median().sort_values().index.tolist()
    fig = style.figure((8.5, 5))
    ax = fig.add_axes([0.25, 0.12, 0.7, 0.75])
    rng = np.random.default_rng(0)
    for i, g in enumerate(order):
        v = elig[elig.position_group == g].pcoe_per100_open_play
        ax.scatter(v, i + rng.uniform(-0.18, 0.18, len(v)), s=10, color=cols[0], alpha=0.55, lw=0)
        ax.plot([v.median()] * 2, [i - 0.3, i + 0.3], color=th["ink"], lw=2)
        ax.text(v.max() + 0.2, i, f"n={len(v)}, median {v.median():+.1f}", fontsize=7.5, color=th["muted"], va="center")
    ax.axvline(0, color=th["axis"], lw=1)
    ax.set_yticks(range(len(order)), order)
    ax.set_xlabel("open-play PCOE per 100 passes (dot = player-season; bar = median)")
    ax.set_title("PCOE by position group: does the top just reward easy passes?", loc="left", fontsize=10)
    p = style.save(fig, OUT / "pcoe_by_position.png", style.footer_text(dv, MV, "2024-25 + 2025-26", len(elig), "player-seasons"))
    man.add(p, "static", "xpass", MV, "Open-play PCOE per 100 by position group (1,000+ open-play passes).", "dev")

    # 6-7. interactive: pass explorer and passing profile
    m = pd.read_parquet(bv.CLEAN / "matches_all.parquet", columns=["match_id", "home_team", "away_team", "home_score", "away_score",
                                                                   "start_time"])
    chosen = []
    for s in DEV:
        ps = players[players.season == s]
        chosen.append(ps.nlargest(40, "passes"))
        e = elig[elig.season == s]
        chosen += [e.nlargest(5, "pcoe_per100_open_play"), e.nsmallest(5, "pcoe_per100_open_play")]
    sel = pd.concat(chosen).drop_duplicates(["season", "player_id", "team_id"]).reset_index(drop=True)
    key = d.season + "|" + d.player_id.astype("Int64").astype(str) + "|" + d.team_id.astype(str)
    sel_key = sel.season + "|" + sel.player_id.astype(str) + "|" + sel.team_id.astype(str)
    sub = d[key.isin(set(sel_key))].copy()
    sub["k"] = key[key.isin(set(sel_key))].values
    kix = {k: i for i, k in enumerate(sel_key)}
    types = groups
    mids = sorted(sub.match_id.unique())
    mm = m.set_index("match_id")
    lk = {"seasons": DEV, "types": types,
          "matches": [f"{mm.loc[i, 'home_team']} {mm.loc[i, 'home_score']}-{mm.loc[i, 'away_score']} {mm.loc[i, 'away_team']} "
                      f"({str(mm.loc[i, 'start_time'])[:10]})" for i in mids]}
    mix = {v: i for i, v in enumerate(mids)}
    passes = {"x": (sub.x * 10).round().astype(int).tolist(), "y": (sub.y * 10).round().astype(int).tolist(),
              "ex": (sub.end_x * 10).round().astype(int).tolist(), "ey": (sub.end_y * 10).round().astype(int).tolist(),
              "xp": (sub.xpass * 1000).round().astype(int).tolist(), "ok": sub.completed.astype(int).tolist(),
              "ty": sub.calib_group.map({t: i for i, t in enumerate(types)}).tolist(), "mi": sub.minute.astype(int).tolist(),
              "m": sub.match_id.map(mix).tolist(), "p": sub.k.map(kix).tolist()}
    ids_of = pd.Series(range(len(sub))).groupby(sub.k.values).apply(list)
    plist = []
    for r, k in zip(sel.itertuples(), sel_key):
        def t(sfx):
            n = getattr(r, f"passes{sfx}")
            return {"n": int(n), "v": float(getattr(r, f"pcoe_per100{sfx}")) if n else 0.0,
                    "lo": float(getattr(r, f"pcoe_lo{sfx}") / n * 100) if n else 0.0,
                    "hi": float(getattr(r, f"pcoe_hi{sfx}") / n * 100) if n else 0.0}
        plist.append({"name": r.player_name, "team": r.team, "season": r.season, "pos": r.position_group, "passes": int(r.passes),
                      "pcoe100": float(r.pcoe_per100), "lo100": float(r.pcoe_lo / r.passes * 100), "hi100": float(r.pcoe_hi / r.passes * 100),
                      "difficulty": float(r.difficulty), "ids": ids_of.get(k, []),
                      "types": {"op": t("_open_play"), "cr": t("_crosses"), "lb": t("_long_balls"), "pr": t("_progressive")}})
    data = {"passes": passes, "players": plist, "lk": lk}
    fx = style.footer_text(dv, MV, "2024-25 + 2025-26", len(sub), "passes")
    p = interactive.pass_explorer(OUT / "pass_explorer.html", data, fx, "Pass explorer (xpass-v1)",
                                  f"Every pass of a chosen player-season ({len(plist)} player-seasons: the 40 with most passes per "
                                  "season plus the PCOE extremes), coloured by out-of-fold xPass. Filter by season, type and outcome.")
    man.add(p, "interactive", "xpass", MV, "Pass explorer: every pass of a chosen player, coloured by xPass, with filters.", "dev")
    p = interactive.passing_profile(OUT / "passing_profile.html", data, fx, "Player passing profile (xpass-v1)",
                                    "Two player-seasons side by side: pass maps, PCOE per 100 by type with 90% intervals, difficulty.")
    man.add(p, "interactive", "xpass", MV, "Passing profile: two players side by side, PCOE by type and difficulty.", "dev")

    # 8. possessions replayed pass by pass, 9. hardest completed passes
    chosen_poss = possessions_replays(d, m, dv, man)
    hard = d[d.completed == 1].nsmallest(10, "xpass")
    reel = [{"x": r.x, "y": r.y, "end_x": r.end_x, "end_y": r.end_y,
             "caption": f"{r.player_name} ({r.team}), {mm.loc[r.match_id, 'home_team']} v {mm.loc[r.match_id, 'away_team']}, "
                        f"{int(r.minute)}' · {r.ptype}",
             "value_label": f"Completed · xPass {r.xpass:.3f}"} for r in hard.itertuples()]
    paths = animate.pass_reel(reel, OUT / "hardest_completed_passes", style.footer_text(dv, MV, "2024-25 + 2025-26", 10, "passes"),
                              "The 10 hardest completed passes (lowest out-of-fold xPass)")
    for q in paths:
        man.add(q, "animated", "xpass", MV, f"Highlight reel: the 10 hardest completed passes ({q.suffix[1:].upper()}).", "dev")

    man.keep_other_sections(("xpass",))
    man.write()
    gallery = bv.write_gallery(man, dv, MV)
    if open_browser:
        try:
            os.startfile(str(gallery))
        except Exception:
            pass
    rows = [r for r in man.rows if r["section"] == "xpass"]
    return {"files": [(r["file"], r["type"], (bv.OUT / r["file"]).stat().st_size) for r in rows], "possessions": chosen_poss,
            "hardest": hard[["player_name", "team", "match_id", "minute", "ptype", "xpass"]].to_dict("records")}


def possessions_replays(d, m, dv, man) -> list:
    import xg_features as xf
    shots = pd.read_parquet(bv.ROOT / "data" / "model" / "xg_shots.parquet")
    shots = shots[shots.season.isin(DEV)]
    mm = m.set_index("match_id")
    picks = []
    lb = d.loc[d.poss_passes.idxmax()]
    picks.append((lb.match_id, lb.event_uid, "long build-up (most passes in one possession)", None))
    direct = shots[(shots.poss_passes.between(1, 4)) & (shots.poss_seconds <= 12)].sort_values("progress_10s", ascending=False).iloc[0]
    picks.append((direct.match_id, direct.event_uid, "direct attack (shot within 12 s, at most 4 passes, most ground gained)", "shot"))
    risky = d[(d.completed == 0) & (d.xpass < 0.3) & (d.poss_passes >= 8) & (d.x >= 52.5)].sort_values(
        ["poss_passes", "xpass"], ascending=[False, True]).iloc[0]
    picks.append((risky.match_id, risky.event_uid, "breaks down on a risky pass (xPass below 0.3 after a long move)", None))
    xp = d.set_index("event_uid")
    cols = ["match_id", "event_uid", "period", "minute", "second", "team_id", "team", "type", "outcome", "x_m", "y_m",
            "end_x_m", "end_y_m", "player_name", "qualifiers"]
    out = []
    for k, (mid, uid, why, kind) in enumerate(picks):
        ev = pd.read_parquet(bv.CLEAN / "events_all.parquet", columns=cols, filters=[("match_id", "==", int(mid))]).reset_index(drop=True)
        ev["q"] = ev.qualifiers.map(lambda s: {q["type"] for q in json.loads(s)})
        ev = ev.join(xf.possessions(ev))
        gi = ev.index[ev.event_uid == uid][0]
        team = ev.loc[gi, "team_id"]
        seq = ev[(ev.poss_id == ev.loc[gi, "poss_id"]) & (ev.index <= gi) & (ev.team_id == team) &
                 ev.event_uid.isin(xp.index)]
        steps = []
        for e in seq.itertuples():
            r = xp.loc[e.event_uid]
            mark = "" if r.completed else " — NOT completed"
            steps.append({"x": float(e.x_m), "y": float(e.y_m), "attacking": True,
                          "label": f"{int(e.minute)}' {e.player_name}: {r.ptype}, xPass {r.xpass:.2f}{mark}"})
        if kind == "shot":
            sh = ev.loc[gi]
            steps.append({"x": float(sh.x_m), "y": float(sh.y_m), "attacking": True, "shot": True,
                          "label": f"{int(sh.minute)}' {sh.player_name}: shot ({sh.type})"})
        else:
            last = xp.loc[seq.event_uid.iloc[-1]]
            steps.append({"x": float(last.end_x), "y": float(last.end_y), "attacking": bool(last.completed),
                          "label": "possession ends" if not last.completed else "ball received"})
        mr = mm.loc[mid]
        xps = [xp.loc[u, "xpass"] for u in seq.event_uid]
        title = f"{mr.home_team} {mr.home_score}-{mr.away_score} {mr.away_team}: {seq.team.iloc[0]}, {int(seq.minute.iloc[0])}'"
        final = (f"{len(seq)} passes · mean xPass {np.mean(xps):.2f} · lowest {np.min(xps):.2f}"
                 + (" · ends with a shot" if kind == "shot" else ""))
        season = d.loc[d.match_id == mid, "season"].iloc[0]
        stem = OUT / f"possession_{['long_buildup', 'direct_attack', 'risky_pass'][k]}"
        paths = animate.pitch_sequence(steps, stem, style.footer_text(dv, MV, season, len(seq), "passes"), title, final, sub=4)
        for q in paths:
            man.add(q, "animated", "xpass", MV, f"Possession replay, pass by pass with xPass: {why} ({q.suffix[1:].upper()}).", season)
        out.append({"match": title, "why": why, "passes": len(seq), "files": [q.name for q in paths],
                    "bytes": [q.stat().st_size for q in paths]})
    return out


if __name__ == "__main__":
    res = build(open_browser="--no-open" not in sys.argv)
    print(json.dumps(res, indent=1, default=str))
