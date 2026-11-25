"""roles-v1 visuals (reports/visuals/roles/), added to the shared gallery and manifest (earlier sections kept).

    python src/viz/build_roles_visuals.py [--no-open]

pitch maps of each role's average on-ball and defensive grids; an interactive 2D map of all player-seasons coloured
by role; a heatmap of role vs listed position; match-level role shifts against the opponent's pre-match style.
Role names are DRAFTS for review (data/roles/role_names_draft.json).
"""
import csv
import json
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import to_hex

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))
import roles as R  # noqa: E402
from viz import interactive, pitch as P, style  # noqa: E402
from viz import build_visuals as bv  # noqa: E402

OUT = bv.OUT / "roles"
MV = R.VERSION
EXTRA = ["#7a5c3e", "#0f8f8f", "#a0a0a0", "#b8336a", "#3d5a80", "#9c6ade"]


def colours(k: int, theme="light") -> list:
    return (style.palette(theme) + EXTRA)[:k]


def load():
    s = pd.read_parquet(R.OUT / "season_memberships.parquet")
    m = pd.read_parquet(R.OUT / "match_memberships.parquet")
    c = pd.read_parquet(R.OUT / "centroids_raw.parquet")
    st = json.loads((R.OUT / "settings.json").read_text(encoding="utf-8"))
    names = json.loads((R.OUT / "role_names_draft.json").read_text(encoding="utf-8"))["names"]
    return s, m, c, st, {int(k): v for k, v in names.items()}


def grid_image(ax, shares, theme, vmax):
    """Draw 6 x 3 shares on a horizontal pitch (attacking left to right; the team's left at the top)."""
    P.draw_pitch(ax, "full", "horizontal", theme, lw=0.6, pad=1.0)
    g = np.asarray(shares).reshape(R.NX, R.NY)              # [ix, iy]
    cm = style.seq_cmap(theme)
    for ix in range(R.NX):
        for iy in range(R.NY):
            v = g[ix, iy]
            ax.add_patch(plt.Rectangle((ix * 17.5, iy * R.W / 3), 17.5, R.W / 3, color=cm(min(1, v / vmax)), alpha=0.85,
                                       zorder=1, lw=0))
            ax.text(ix * 17.5 + 8.75, iy * R.W / 3 + R.W / 6, f"{v:.0%}", ha="center", va="center", fontsize=6.2,
                    color=style.THEMES[theme]["ink"] if v < 0.6 * vmax else "white", zorder=3)


def pitch_maps(s, c, names, dv, theme="light"):
    k = len(names)
    raw = c[c.kind == "raw_mean"].set_index("role")
    cols = 2
    rows = int(np.ceil(k / cols))
    fig = style.figure((11.5, 1.9 * rows + 0.8), theme)
    th = style.THEMES[theme]
    for j in range(1, k + 1):
        r, q = divmod(j - 1, cols)
        for side, (cols_, lab) in enumerate(((R.ON, "on-ball"), (R.DF, "defensive"))):
            left = 0.02 + q * 0.495 + side * 0.24
            ax = fig.add_axes([left, 1 - (r + 1) * (1 - 0.05) / rows + 0.005, 0.23, (1 - 0.05) / rows * 0.78])
            grid_image(ax, raw.loc[j, cols_].to_numpy(), theme, vmax=0.35)
            ax.set_title(f"{lab}", fontsize=7.5, color=th["muted"], pad=2)
        n = int((s[~s.projected].role == j).sum())
        fig.text(0.02 + q * 0.495, 1 - r * (1 - 0.05) / rows - 0.004, f"Role {j}: {names[j]} (draft) · {n} player-seasons",
                 fontsize=9, fontweight="bold", va="top", color=th["ink"])
    fig.text(0.5, 0.995, "", ha="center")
    return style.save(fig, OUT / "role_pitch_maps.png",
                      style.footer_text(dv, MV, "2024-25 + 2025-26", int((~s.projected).sum()), "player-seasons")
                      + " · attacking left to right, team's left at the top · shares of each role's actions per zone")


def position_heatmap(s, names, dv, theme="light"):
    d = s[~s.projected]
    order = ["centre-back", "full-back", "wing-back / wide DM", "defensive midfield", "central midfield", "wide midfield",
             "attacking midfield", "winger", "forward"]
    t = pd.crosstab(d.role, d.position_group).reindex(columns=[o for o in order if o in set(d.position_group)], fill_value=0)
    share = t.div(t.sum(1), axis=0)
    fig = style.figure((10, 0.42 * len(t) + 2.2), theme)
    ax = fig.add_axes([0.30, 0.20, 0.66, 0.72])
    ax.imshow(share.to_numpy(), cmap=style.seq_cmap(theme), vmin=0, vmax=1, aspect="auto")
    th = style.THEMES[theme]
    for i in range(t.shape[0]):
        for j in range(t.shape[1]):
            v = t.iat[i, j]
            if v:
                ax.text(j, i, str(v), ha="center", va="center", fontsize=8,
                        color="white" if share.iat[i, j] > 0.55 else th["ink"])
    ax.set_xticks(range(t.shape[1]), t.columns, rotation=30, ha="right", fontsize=8.5)
    ax.set_yticks(range(t.shape[0]), [f"{r}. {names[r]}" for r in t.index], fontsize=8.5)
    ax.grid(False)
    ax.set_title("Role (draft names) vs listed position: player-seasons; colour = share of the role's row",
                 fontsize=10, loc="left")
    return style.save(fig, OUT / "role_vs_position.png",
                      style.footer_text(dv, MV, "2024-25 + 2025-26", len(d), "player-seasons"))


def shift_chart(m, dv, theme="light"):
    sh = pd.read_csv(R.OUT / "role_shift_vs_opponent.csv")
    th = style.THEMES[theme]
    fig = style.figure((12, 5.4), theme)
    labels = {"switched": "match role differs from season role", "away_from_season_role": "1 - membership of season role",
              "x_shift_m": "mean on-ball x minus season mean (m)"}
    pal = style.palette(theme)
    ax = fig.add_axes([0.20, 0.30, 0.30, 0.60])
    axes = sh.drop_duplicates("opponent_axis")[["opponent_axis", "axis_name"]].values.tolist()
    for oi, (o, lab) in enumerate(labels.items()):
        d = sh[sh.outcome == o].reset_index(drop=True)
        yy = np.arange(len(d)) + (oi - 1) * 0.22
        ax.errorbar(d.r, yy, xerr=[d.r - d.ci_lo, d.ci_hi - d.r], fmt="o", ms=4, color=pal[oi], label=lab, lw=1.2)
    ax.axvline(0, color=th["faint"], lw=0.8)
    ax.set_yticks(range(len(axes)), [f"opp. {a[1]}" for a in axes], fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlabel("correlation with 95% interval (match bootstrap)", fontsize=8.5)
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(-0.55, -0.13), ncol=1, frameon=False)
    ax.set_title("Match-level shifts vs opponent's pre-match style", fontsize=10, loc="right")
    # right: x shift by opponent defensive-height decile
    ax2 = fig.add_axes([0.60, 0.30, 0.37, 0.60])
    d = m.dropna(subset=["season_role", "opp_axis2"]).copy()
    d["bin"] = pd.qcut(d.opp_axis2, 10, labels=False)
    g = d.groupby("bin").agg(x=("opp_axis2", "mean"), shift=("x_shift_m", "mean"), sw=("switched", "mean"),
                             n=("x_shift_m", "size"), sd=("x_shift_m", "std")).reset_index()
    se = g.sd / np.sqrt(g.n)
    ax2.errorbar(g.x, g["shift"], yerr=1.96 * se, fmt="o-", color=pal[0], ms=4, lw=1.2)
    ax2.axhline(0, color=th["faint"], lw=0.8)
    ax2.set_xlabel("opponent's pre-match defensive height (axis 2), decile means", fontsize=8.5)
    ax2.set_ylabel("on-ball mean x vs own season mean (m)", fontsize=8.5)
    ax2.set_title("On-ball depth vs opponent's defensive height (95% intervals)", fontsize=10, loc="left")
    return style.save(fig, OUT / "role_shift_vs_opponent_style.png",
                      style.footer_text(dv, MV, "all seasons (2026-27 rounds 1-10)", len(d), "player-matches"))


MAP_BODY = """
<div class="controls"><label>Season<select id="fs"></select></label><label>Role<select id="fr"></select></label>
<label>Find player<input id="fq" placeholder="name" style="font:inherit;padding:5px 8px;border-radius:6px;
border:1px solid var(--border);background:var(--panel);color:var(--ink)"></label><div class="stats" id="st"></div></div>
<div class="grid"><div class="card"><div id="map"></div></div><div class="card"><div id="lg"></div><div id="side" class="muted"
style="margin-top:10px">Hover a dot for the player; click it to list the player's seasons.</div></div></div>
"""

MAP_JS = r"""
const U=D.u,L=D.lk,N=U.x.length;const fs=document.getElementById('fs'),fr=document.getElementById('fr'),fq=document.getElementById('fq');
opts(fs,L.seasons.map((s,i)=>[i,s]),'All seasons');opts(fr,L.roles.map((s,i)=>[i,`${i+1}. ${s}`]),'All roles');
const xs=U.x,ys=U.y,minx=Math.min(...xs),maxx=Math.max(...xs),miny=Math.min(...ys),maxy=Math.max(...ys);
const X=v=>4+92*(v-minx)/(maxx-minx),Y=v=>4+62*(1-(v-miny)/(maxy-miny));
function tipU(i){return `<b>${esc(L.players[U.p[i]])}</b> <span class="m">${esc(L.teams[U.t[i]])} · ${esc(L.seasons[U.s[i]])}</span><br>`+
 `Role ${U.r[i]+1}: ${esc(L.roles[U.r[i]])} (draft) · membership ${fmt(U.m[i])}<br><span class="m">listed ${esc(L.pos[U.l[i]])} · ${U.min[i]} min`+
 `${U.pr[i]?' · 2026-27 projected':''}</span>`;}
function draw(){const s=+fs.value,r=+fr.value,q=fq.value.trim().toLowerCase();let g='',n=0;
 for(let i=0;i<N;i++){if((s>=0&&U.s[i]!==s)||(r>=0&&U.r[i]!==r))continue;const hit=q&&L.players[U.p[i]].toLowerCase().includes(q);n++;
  g+=`<circle data-i="${i}" cx="${X(xs[i]).toFixed(2)}" cy="${Y(ys[i]).toFixed(2)}" r="${hit?1.5:0.85}" fill="${L.col[U.r[i]]}" `+
  `fill-opacity="${q&&!hit?0.18:0.8}" stroke="${hit?'var(--ink)':'none'}" stroke-width=".3"/>`;}
 document.getElementById('st').textContent=`${n} player-seasons`;
 document.getElementById('map').innerHTML=`<svg viewBox="0 0 100 70" role="img" aria-label="role map">${g}</svg>`;
 const svg=document.querySelector('#map svg');
 svg.addEventListener('mousemove',e=>{const t=e.target;if(t.dataset&&t.dataset.i!==undefined)showTip(e,tipU(+t.dataset.i));else hideTip();});
 svg.addEventListener('mouseleave',hideTip);
 svg.addEventListener('click',e=>{const t=e.target;if(t.dataset.i===undefined)return;const p=U.p[+t.dataset.i];const rows=[];
  for(let j=0;j<N;j++)if(U.p[j]===p)rows.push(j);document.getElementById('side').innerHTML=`<h3 style="font-size:14px;margin:4px 0">${esc(L.players[p])}</h3>`+
  `<table><tr><th>Season</th><th>Team</th><th>Role (draft)</th><th class="n">Memb.</th></tr>`+rows.map(j=>`<tr><td>${esc(L.seasons[U.s[j]])}</td>`+
  `<td>${esc(L.teams[U.t[j]])}</td><td>${U.r[j]+1}. ${esc(L.roles[U.r[j]])}</td><td class="n">${fmt(U.m[j])}</td></tr>`).join('')+'</table>';});}
document.getElementById('lg').innerHTML='<div class="legend">'+L.roles.map((s,i)=>`<div><span style="display:inline-block;width:10px;height:10px;`+
 `border-radius:50%;background:${L.col[i]};margin-right:6px"></span>${i+1}. ${esc(s)} <span class="muted">(${L.n[i]})</span></div>`).join('')+
 '<p>Axes: first two principal components of the role space (no units). Names are drafts for review.</p></div>';
[fs,fr].forEach(x=>x.addEventListener('change',draw));fq.addEventListener('input',draw);draw();
"""


def role_map(s, names, dv):
    xy = np.load(R.OUT / "space_2d.npy")
    k = len(names)
    lk = {"seasons": sorted(s.season.unique()), "teams": sorted(s.team.unique()), "players": sorted(s.player_name.unique()),
          "pos": sorted(s.listed_position.fillna("?").unique()), "roles": [names[j] for j in range(1, k + 1)],
          "col": colours(k), "n": [int(((s.role == j) & ~s.projected).sum()) for j in range(1, k + 1)]}
    ix = {key: {v: i for i, v in enumerate(vals)} for key, vals in lk.items() if key in ("seasons", "teams", "players", "pos")}
    u = {"x": np.round(xy[:, 0], 3).tolist(), "y": np.round(xy[:, 1], 3).tolist(),
         "s": s.season.map(ix["seasons"]).tolist(), "t": s.team.map(ix["teams"]).tolist(),
         "p": s.player_name.map(ix["players"]).tolist(), "l": s.listed_position.fillna("?").map(ix["pos"]).tolist(),
         "r": (s.role - 1).astype(int).tolist(), "m": np.round(s.role_membership, 3).tolist(),
         "min": s.minutes.round().astype(int).tolist(), "pr": s.projected.astype(int).tolist()}
    foot = style.footer_text(dv, MV, "2024-25, 2025-26 (+ 2026-27 rounds 1-10 projected)", len(s), "player-seasons")
    return interactive.page(OUT / "role_map.html", "Player roles map (roles-v1, draft names)",
                            "Every player-season with 900+ outfield minutes, placed by what they do and where; colour = role.",
                            foot, MAP_BODY, MAP_JS, {"u": u, "lk": lk})


def build(open_browser=True):
    OUT.mkdir(parents=True, exist_ok=True)
    s, m, c, st, names = load()
    dv = R.DATA_VERSION
    new = []
    with style.theme("light"):
        p = pitch_maps(s, c, names, dv)
        new.append((p, "static", "Each role's average on-ball and defensive zone shares (6 x 3 grid; draft role names).",
                    "2024-25 + 2025-26"))
        p = position_heatmap(s, names, dv)
        new.append((p, "static", "Role vs listed position (player-seasons, 900+ outfield minutes).", "2024-25 + 2025-26"))
        p = shift_chart(m, dv)
        new.append((p, "static", "Match-level role shifts vs the opponent's pre-match style, with 95% intervals.", "all"))
    p = role_map(s, names, dv)
    new.append((p, "interactive", "Interactive role map: every player-season coloured by role; hover for name, team and season.",
                "all"))
    man = bv.Manifest(dv)
    with (bv.OUT / "manifest.csv").open(encoding="utf-8") as fh:
        old = [r for r in csv.DictReader(fh) if r["section"] != "roles"]
    for p, kind, cap, season in new:
        man.add(p, kind, "roles", MV, cap, season)
    man.rows = old + man.rows
    man.write()
    gallery = bv.write_gallery(man, dv, MV)
    if open_browser:
        try:
            os.startfile(str(gallery))
        except Exception:
            pass
    plt.close("all")
    return [Path(p).name for p, *_ in new]


if __name__ == "__main__":
    print(build(open_browser="--no-open" not in sys.argv))
