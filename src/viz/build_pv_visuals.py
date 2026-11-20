"""pv-v1 visuals (reports/visuals/pv/), added to the shared gallery and manifest (earlier sections kept).

    python src/viz/build_pv_visuals.py [--no-open]

value surface (learned model vs xT), top players per position with intervals, a match timeline of cumulative value,
an animated goal build-up with each action's value, and an interactive action explorer.
"""
import csv
import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))
import pv_features as pf  # noqa: E402
import pv_model as pm  # noqa: E402
import xpass_v2_features as f2  # noqa: E402
from viz import animate, interactive, pitch as P, style  # noqa: E402
from viz import build_visuals as bv  # noqa: E402

OUT = bv.OUT / "pv"
MV = pm.MODEL_VERSION
SEASON = "2025-26"


def load():
    av = pd.read_parquet(pm.OUT / "action_values.parquet")
    pl = pd.read_parquet(pm.OUT / "player_season_pv.parquet")
    return av, pl


def synthetic_surface(xs, ys) -> np.ndarray:
    """P(scores) - P(concedes) after a successful open-play pass ending at each (x, y), from 12 m behind, after two
    successful passes by the same team; typical state; mean opponent / own ratings."""
    fm = pickle.loads((pm.OUT / "final_models.pkl").read_bytes())
    spec = fm["spec"]
    ref = pm.load(pm.ORDER, pm.DEV)
    X, Y = np.meshgrid(xs, ys)
    n = X.size
    rows = []
    for k, back in ((2, 39.0), (1, 24.0), (0, 12.0)):
        x0 = np.clip(X.ravel() - back, 0.5, None)
        x1 = np.clip(X.ravel() - (back - 12.0 if k else 0.0), 0.5, None) if k else X.ravel()
        rows.append(pd.DataFrame({"match_id": np.arange(n), "period": 1, "team_id": 1, "type": "pass", "result": "success",
                                  "body": "foot", "x": x0, "y": Y.ravel(), "end_x": x1, "end_y": Y.ravel(),
                                  "t": 600.0 - 3 * k, "_k": k}))
    a = pd.concat(rows, ignore_index=True).sort_values(["match_id", "_k"], ascending=[True, False]).reset_index(drop=True)
    f = pf.base_features(a)[a._k.values == 0].reset_index(drop=True)
    f["xg0"] = np.nan
    for c, v in {"score_diff": 0, "minute": 45, "home": 1, "players_for": 11, "players_against": 11, "start_open_play": 1,
                 "regain_x": float(ref.regain_x.median()), "secs_since_regain": float(ref.secs_since_regain.median()),
                 "in_possession": 1, "restart_type": "none"}.items():
        f[c] = v
    for c in f2.OPP["num"] + f2.OWN["num"]:
        if c in ref:
            f[c] = float(ref[c].mean())
    Xs, _ = pm.design_like(f, spec, ref)
    ps = fm["models"]["scores"].predict_proba(Xs)[:, 1]
    pc = fm["models"]["concedes"].predict_proba(Xs)[:, 1]
    return (ps - pc).reshape(X.shape)


def build(open_browser=True) -> dict:
    with style.theme("light"):
        return _build(open_browser)


def _build(open_browser=True) -> dict:
    from build_player_tables import data_version
    import matplotlib.pyplot as plt
    dv = data_version()
    OUT.mkdir(parents=True, exist_ok=True)
    th, cols = style.THEMES["light"], style.palette("light")
    av, pl = load()
    new = []

    # 1. value surface: learned model vs xT
    xs, ys = np.arange(1, 105, 2.0), np.arange(1, 68, 2.0)
    z = synthetic_surface(xs, ys)
    xt = np.array(json.loads((pm.OUT / "xt_grid.json").read_text())["all_development"]).reshape(pm.XT_NX, pm.XT_NY)
    fig = style.figure((13.333, 4.9))
    for k, (name, zz, ex) in enumerate([("pv-v1: P(scores) - P(concedes) after a successful pass ending here", z,
                                         [0, 105, 0, 68]),
                                        ("xT grid (16 x 12, development data)", xt.T, [0, 105, 0, 68])]):
        ax = fig.add_axes([0.02 + k * 0.5, 0.1, 0.42, 0.7])
        im = ax.imshow(zz, origin="lower", extent=ex, cmap=style.seq_cmap(), aspect="auto", zorder=0,
                       vmin=0, vmax=np.nanpercentile(zz, 99.5))
        P.draw_pitch(ax, "full", "horizontal")
        ax.set_title(name, loc="left", fontsize=9.3)
        cb = fig.colorbar(im, cax=fig.add_axes([0.02 + k * 0.5 + 0.425, 0.18, 0.008, 0.5]))
        cb.ax.tick_params(labelsize=7)
    fig.text(0.02, 0.95, "Where the ball is worth most: the learned value model vs expected threat (attacking left to right)",
             fontsize=11.5, fontweight="semibold", color=th["ink"])
    fig.text(0.02, 0.905, "Left: the frozen pv-v1 models for a successful pass ending at each point (from 12 m behind, after "
             "two successful passes; level score, minute 45, average opponent). Right: the xT baseline grid.",
             fontsize=8.5, color=th["muted"])
    p = style.save(fig, OUT / "value_surface_pv_vs_xt.png", style.footer_text(dv, MV, "2024-25 + 2025-26", None))
    new.append((p, "static", "Value surface: pv-v1 (after a successful pass ending at each point) vs the xT grid.", "dev"))

    # 2. top players by value per 90 with intervals, per position group
    q = pl[(pl.season == SEASON) & ~pl.small_sample & (pl.position_group != "unknown")]
    groups = [g for g in ["centre-back", "full-back", "defensive midfield", "central midfield", "attacking midfield",
                          "wide midfield", "winger", "forward"] if g in set(q.position_group)]
    fig = style.figure((13.333, 7.4))
    for i, g in enumerate(groups):
        ax = fig.add_axes([0.155 + (i % 4) * 0.245, 0.53 - (i // 4) * 0.43, 0.095, 0.33])
        t = q[q.position_group == g].nlargest(8, "value_per90").iloc[::-1]
        yy = np.arange(len(t))
        ax.errorbar(t.value_per90, yy, xerr=[t.value_per90 - t.value_lo_per90, t.value_hi_per90 - t.value_per90],
                    fmt="o", color=cols[0], ecolor=th["faint"], ms=4, lw=1.2, capsize=0)
        ax.set_yticks(yy, [f"{n} ({tm})" for n, tm in zip(t.player_name, t.team)], fontsize=7)
        ax.set_title(g, fontsize=9, loc="left")
        ax.tick_params(axis="x", labelsize=7)
        ax.axvline(0, color=th["axis"], lw=0.8)
    fig.text(0.02, 0.95, f"Top players by possession value per 90, {SEASON} (900+ minutes), with 90% intervals",
             fontsize=11.5, fontweight="semibold", color=th["ink"])
    fig.text(0.02, 0.91, "Intervals: 50 refits on resampled development matches. Out-of-fold values.", fontsize=8.5,
             color=th["muted"])
    p = style.save(fig, OUT / f"top_players_by_position_{SEASON}.png", style.footer_text(dv, MV, SEASON, None))
    new.append((p, "static", f"Top players by value per 90 per position group, {SEASON}, with 90% intervals.", SEASON))

    # 3. match timeline of cumulative value
    m = pd.read_parquet(bv.CLEAN / "matches_all.parquet", columns=["match_id", "season", "home_team", "away_team",
                                                                    "home_team_id", "away_team_id", "home_score", "away_score"])
    m["season"] = m.season.str.replace("/20", "-", regex=False)
    mm = m[m.season == SEASON].assign(g=lambda x: x.home_score + x.away_score).sort_values(["g", "match_id"], ascending=[False, True]).iloc[0]
    a = av[av.match_id == mm.match_id].sort_values("action_seq")
    a = a.assign(tm=a.minute + (a.period - 1) * 0.0)
    fig = style.figure((12.0, 5.2))
    ax = fig.add_axes([0.07, 0.13, 0.9, 0.68])
    for k, (tid, name) in enumerate(((mm.home_team_id, mm.home_team), (mm.away_team_id, mm.away_team))):
        s = a[a.team_id == tid]
        ax.step(s.minute + s.period.map({1: 0, 2: 0}).values, s.value.cumsum(), where="post", color=cols[k], lw=2, label=name)
        gl = s[(s.type == "shot") & (s.result == "success")]
        cs = s.value.cumsum()
        ax.scatter(gl.minute, cs.loc[gl.index], color=cols[k], s=60, zorder=4, edgecolor=th["surface"])
    ax.set_xlabel("minute")
    ax.set_ylabel("cumulative possession value")
    ax.legend(fontsize=9, loc="upper left")
    ax.axhline(0, color=th["axis"], lw=0.8)
    fig.text(0.02, 0.94, f"{mm.home_team} {mm.home_score}-{mm.away_score} {mm.away_team} ({SEASON}): cumulative value by team",
             fontsize=11.5, fontweight="semibold", color=th["ink"])
    fig.text(0.02, 0.895, "Dots = goals (a scored shot adds its own value); an own goal shows as a drop for the team that scored it. "
             "The highest-scoring match of the season.",
             fontsize=8.5, color=th["muted"])
    p = style.save(fig, OUT / "match_timeline_cumulative_value.png", style.footer_text(dv, MV, SEASON, len(a), "actions"))
    new.append((p, "static", "Match timeline: cumulative possession value for both teams, goals marked.", SEASON))

    # 4. animation: one goal's build-up with each action's value
    for q_, why in goal_buildup(av, m, dv):
        new.append((q_, "animated", f"Goal build-up with each action's value as it happens: {why} ({q_.suffix[1:].upper()}).", SEASON))

    # 5. interactive action explorer
    p = action_explorer(av, pl, m, dv)
    new.append((p, "interactive", f"Action explorer ({SEASON}): pick a player to see every action on the pitch coloured by value.",
                SEASON))

    man = bv.Manifest(dv)
    with (bv.OUT / "manifest.csv").open(encoding="utf-8") as fh:
        old = [r for r in csv.DictReader(fh) if r["section"] != "pv"]
    for p, kind, cap, season in new:
        man.add(p, kind, "pv", MV, cap, season)
    man.rows = old + man.rows
    man.write()
    gallery = bv.write_gallery(man, dv, MV)
    if open_browser:
        try:
            os.startfile(str(gallery))
        except Exception:
            pass
    plt.close("all")
    return {"files": [Path(p).name for p, *_ in new]}


def goal_buildup(av, m, dv) -> list:
    """The SEASON open-play goal whose build-up (8-14 actions by the scoring team since the possession's last change)
    carries the most value before the shot."""
    names = pd.read_parquet(bv.CLEAN / "player_tables" / "player_season.parquet", columns=["season", "player_id", "player_name"]
                            ).drop_duplicates(["season", "player_id"]).set_index(["season", "player_id"]).player_name
    a = av[av.season == SEASON].sort_values(["match_id", "action_seq"]).reset_index(drop=True)
    goals = a.index[(a.type == "shot") & (a.result == "success")]
    best, best_v = None, -1.0
    for gi in goals:
        tm, mid = a.team_id[gi], a.match_id[gi]
        j = gi
        while j - 1 >= 0 and a.match_id[j - 1] == mid and a.team_id[j - 1] == tm and a.period[j - 1] == a.period[gi]:
            j -= 1
        n = gi - j + 1
        if 8 <= n <= 14 and a.type[j] not in pm.pf.pa.RESTARTS:
            v = a.value[j:gi].sum()
            if v > best_v:
                best, best_v = (j, gi), v
    j, gi = best
    seq = a.iloc[j:gi + 1]
    steps = []
    for r in seq.itertuples():
        nm = names.get((r.season, r.player_id), "?") if pd.notna(r.player_id) else "?"
        steps.append({"x": float(r.x), "y": float(r.y), "attacking": True, "shot": r.type == "shot",
                      "label": f"{r.minute}' {nm}: {r.type.replace('_', ' ')} · value {r.value:+.3f} "
                               f"(P score {r.p_scores:.2f})"})
    mm = m.set_index("match_id").loc[seq.match_id.iloc[0]]
    title = f"{mm.home_team} {mm.home_score}-{mm.away_score} {mm.away_team}: goal build-up, value per action"
    final = f"{len(seq)} actions · total value before the shot {best_v:+.3f} · the shot {seq.value.iloc[-1]:+.3f}"
    paths = animate.pitch_sequence(steps, OUT / "goal_buildup_values", style.footer_text(dv, MV, SEASON, len(seq), "actions"),
                                   title, final, sub=4)
    return [(p, "the open-play goal with the most value in an 8-14-action build-up") for p in paths]


EXPLORER_BODY = """
<div class="controls"><label>Player<select id="fp"></select></label><label>Actions<select id="ff"></select></label>
<label>Show<select id="fv"><option value="0">All</option><option value="1">Positive value</option>
<option value="-1">Negative value</option></select></label><div class="stats" id="st"></div></div>
<div class="card"><div id="pitch"></div><div class="legend">Colour = value (blue positive, red negative; stronger = larger);
lines = moves (passes, crosses, carries, set pieces), dots = other actions; open = failed. Attacking left to right.
Hover for details.</div></div><div class="card" id="side" style="margin-top:16px"></div>
"""

EXPLORER_JS = r"""
function pitchF(){let s=`<rect class="pl" x="0" y="0" width="105" height="68"/>`+
  `<line class="pl" x1="52.5" y1="0" x2="52.5" y2="68"/><circle class="pl" cx="52.5" cy="34" r="9.15"/>`;
  for(const d of [1,-1]){const bx=d>0?0:105-16.5,s6=d>0?0:105-5.5;
    s+=`<rect class="pl" x="${bx}" y="13.84" width="16.5" height="40.32"/><rect class="pl" x="${s6}" y="24.84" width="5.5" height="18.32"/>`;}
  return s;}
const A=D.a,PL=D.players,LK=D.lk;const fp=document.getElementById('fp'),ff=document.getElementById('ff'),fv=document.getElementById('fv');
opts(fp,PL.map((p,i)=>[i,`${p.name} (${p.team}, ${p.pos}) · ${p.v90>=0?'+':''}${p.v90.toFixed(3)} per 90`]));
opts(ff,LK.families.map((s,i)=>[i,s]),'All actions');
function col(v){const a=Math.min(1,Math.abs(v)/0.03);return v>=0?`rgba(37,99,235,${(0.15+0.85*a).toFixed(2)})`:`rgba(200,40,40,${(0.15+0.85*a).toFixed(2)})`;}
function mark(i){const x=A.x[i]/10,y=68-A.y[i]/10,ex=A.ex[i]/10,ey=68-A.ey[i]/10,v=A.v[i]/1e4,c=col(v),ok=A.ok[i];
  if(LK.moves[A.ty[i]])return `<g data-i="${i}"><line x1="${x}" y1="${y}" x2="${ex}" y2="${ey}" stroke="${c}" stroke-width=".4" `+
    `${ok?'':'stroke-dasharray="1.2 .8"'} stroke-linecap="round"/><circle cx="${ex}" cy="${ey}" r=".5" fill="${ok?c:'none'}" stroke="${c}" stroke-width=".25"/>`+
    `<line x1="${x}" y1="${y}" x2="${ex}" y2="${ey}" stroke="transparent" stroke-width="1.6"/></g>`;
  return `<circle data-i="${i}" cx="${x}" cy="${y}" r=".9" fill="${ok?c:'none'}" stroke="${c}" stroke-width=".35"/>`;}
function tip(i){return `<b>${esc(LK.types[A.ty[i]])}</b> ${A.ok[i]?'':'(failed)'} · ${esc(LK.matches[A.m[i]])} · ${A.mi[i]}'<br>`+
  `value <b>${(A.v[i]/1e4>=0?'+':'')}${(A.v[i]/1e4).toFixed(4)}</b> (offensive ${(A.o[i]/1e4).toFixed(4)}, defensive ${((A.v[i]-A.o[i])/1e4).toFixed(4)})`;}
function draw(){const p=PL[+fp.value],f=+ff.value,s=+fv.value,ids=[];
  for(const i of p.ids){if((f<0||LK.fam[A.ty[i]]===f)&&(s===0||(s>0?A.v[i]>0:A.v[i]<0)))ids.push(i);}
  ids.sort((a,b)=>Math.abs(A.v[a])-Math.abs(A.v[b]));
  const tot=ids.reduce((t,i)=>t+A.v[i]/1e4,0);
  document.getElementById('st').textContent=`${ids.length.toLocaleString()} actions · total value ${tot>=0?'+':''}${tot.toFixed(2)}`;
  document.getElementById('pitch').innerHTML=`<svg viewBox="-2 -2 109 72" role="img" aria-label="pitch">`+pitchF()+ids.map(mark).join('')+'</svg>';
  const svg=document.querySelector('#pitch svg');
  svg.addEventListener('mousemove',e=>{const g=e.target.closest('[data-i]');if(g)showTip(e,tip(+g.dataset.i));else hideTip();});
  svg.addEventListener('mouseleave',hideTip);
  const fams={};for(const i of p.ids){const k=LK.families[LK.fam[A.ty[i]]];fams[k]=(fams[k]||0)+A.v[i]/1e4;}
  document.getElementById('side').innerHTML=`<div class="kv"><span>Player</span><span>${esc(p.name)}, ${esc(p.team)}, ${esc(p.pos)}</span>`+
   `<span>Minutes</span><span>${Math.round(p.min).toLocaleString()}</span><span>Value per 90 (90% interval)</span><span>`+
   `${p.v90.toFixed(3)} (${p.lo90.toFixed(3)} to ${p.hi90.toFixed(3)})</span>`+
   Object.entries(fams).sort((a,b)=>b[1]-a[1]).map(([k,v])=>`<span>${esc(k)}</span><span>${v>=0?'+':''}${v.toFixed(2)}</span>`).join('')+'</div>';}
[fp,ff,fv].forEach(x=>x.addEventListener('change',draw));
window.matchMedia('(prefers-color-scheme: dark)').addEventListener('change',draw);draw();
"""


def action_explorer(av, pl, m, dv) -> Path:
    import pv_outputs as po
    q = pl[(pl.season == SEASON) & (pl.minutes.fillna(0) >= 900)].nlargest(150, "minutes")
    a = av[(av.season == SEASON)].merge(q[["player_id", "team_id"]], on=["player_id", "team_id"])
    types = sorted(a.type.unique())
    fams = sorted(set(po.FAMILY.values()))
    mids = sorted(a.match_id.unique())
    mi = {x: i for i, x in enumerate(mids)}
    lab = m.set_index("match_id")
    a = a.reset_index(drop=True)
    data = {"a": {"x": (a.x * 10).round().astype(int).tolist(), "y": (a.y * 10).round().astype(int).tolist(),
                  "ex": (a.end_x * 10).round().astype(int).tolist(), "ey": (a.end_y * 10).round().astype(int).tolist(),
                  "v": (a.value * 1e4).round().astype(int).tolist(), "o": (a.offensive * 1e4).round().astype(int).tolist(),
                  "ok": (a.result == "success").astype(int).tolist(), "ty": a.type.map({t: i for i, t in enumerate(types)}).tolist(),
                  "mi": a.minute.astype(int).tolist(), "m": a.match_id.map(mi).tolist()},
            "lk": {"types": [t.replace("_", " ") for t in types], "families": fams,
                   "fam": [fams.index(po.FAMILY[t]) for t in types],
                   "moves": [int(t in pm.MOVES) for t in types],
                   "matches": [f"{lab.home_team[x]} {lab.home_score[x]}-{lab.away_score[x]} {lab.away_team[x]}" for x in mids]},
            "players": []}
    for r in q.sort_values("value_per90", ascending=False).itertuples():
        ids = a.index[(a.player_id == r.player_id) & (a.team_id == r.team_id)].tolist()
        data["players"].append({"name": r.player_name, "team": r.team, "pos": r.position_group, "min": float(r.minutes),
                                "v90": float(r.value_per90), "lo90": float(r.value_lo_per90), "hi90": float(r.value_hi_per90),
                                "ids": ids})
    return interactive.page(OUT / f"action_explorer_{SEASON}.html", f"Possession value: action explorer ({SEASON})",
                            f"The {len(q)} players with the most minutes; every action coloured by its pv-v1 value "
                            "(out-of-fold).", style.footer_text(dv, MV, SEASON, len(a), "actions"), EXPLORER_BODY,
                            EXPLORER_JS, data)


if __name__ == "__main__":
    print(json.dumps(build(open_browser="--no-open" not in sys.argv), indent=1))
