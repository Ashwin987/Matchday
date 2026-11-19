"""Self-contained interactive HTML: inline SVG + vanilla JavaScript, no CDN, no external files, no URLs.

Light / dark follows the system setting (prefers-color-scheme). Every page carries the footer.
Builders take data in and return the path written:
    shot_explorer(path, data, footer, title, subtitle)
    player_comparison(path, data, footer, title, subtitle)
`data` is columnar (see each builder) so a season of shots stays small.
"""
import json
from pathlib import Path

from . import style

CSS = """
:root{--surface:%(ls)s;--ink:%(li)s;--muted:%(lm)s;--faint:%(lf)s;--grid:%(lg)s;--line:%(lp)s;--accent:#2a78d6;
--accent2:#eb6834;--panel:#ffffff;--border:#e2e1dc}
@media (prefers-color-scheme: dark){:root{--surface:%(ds)s;--ink:%(di)s;--muted:%(dm)s;--faint:%(df)s;--grid:%(dg)s;
--line:%(dp)s;--accent:#3987e5;--accent2:#d95926;--panel:#232321;--border:#3a3a37}}
*{box-sizing:border-box}html,body{margin:0;background:var(--surface);color:var(--ink);
font:14px/1.45 "Segoe UI",Calibri,system-ui,sans-serif}
main{max-width:1200px;margin:0 auto;padding:16px}
h1{font-size:20px;margin:4px 0 2px;font-weight:600}.sub{color:var(--muted);margin:0 0 12px}
.controls{display:flex;flex-wrap:wrap;gap:10px;align-items:end;margin:8px 0 12px}
label{display:flex;flex-direction:column;font-size:12px;color:var(--muted);gap:3px}
select,button{font:inherit;color:var(--ink);background:var(--panel);border:1px solid var(--border);border-radius:6px;
padding:5px 8px;min-width:120px}button{cursor:pointer}button.on{border-color:var(--accent);color:var(--accent)}
.stats{color:var(--muted);font-size:13px;margin-left:auto}
.grid{display:grid;grid-template-columns:minmax(0,1.2fr) minmax(0,1fr);gap:16px}
.two{display:grid;grid-template-columns:1fr 1fr;gap:16px}
@media (max-width:820px){.grid,.two{grid-template-columns:1fr}}
.card{background:var(--panel);border:1px solid var(--border);border-radius:10px;padding:10px}
svg{width:100%%;height:auto;display:block}
.pl{fill:none;stroke:var(--line);stroke-width:.3}
.tip{position:fixed;pointer-events:none;background:var(--panel);border:1px solid var(--border);border-radius:8px;
padding:8px 10px;font-size:12.5px;max-width:330px;box-shadow:0 4px 14px rgba(0,0,0,.15);display:none;z-index:9}
.tip b{font-weight:600}.tip .m{color:var(--muted)}
table{border-collapse:collapse;width:100%%;font-size:12.5px}th,td{text-align:left;padding:4px 6px;
border-bottom:1px solid var(--border)}th{color:var(--muted);font-weight:600}td.n,th.n{text-align:right}
.list{max-height:520px;overflow:auto}.muted{color:var(--muted)}
.kv{display:grid;grid-template-columns:auto auto;gap:2px 14px;font-size:13px}.kv span:nth-child(odd){color:var(--muted)}
.legend{font-size:12px;color:var(--muted);margin-top:6px}
footer{color:var(--faint);font-size:11.5px;margin:18px 0 6px;text-align:right}
""" % {"ls": style.THEMES["light"]["surface"], "li": style.THEMES["light"]["ink"], "lm": style.THEMES["light"]["muted"],
       "lf": style.THEMES["light"]["faint"], "lg": style.THEMES["light"]["grid"], "lp": style.THEMES["light"]["pitch_line"],
       "ds": style.THEMES["dark"]["surface"], "di": style.THEMES["dark"]["ink"], "dm": style.THEMES["dark"]["muted"],
       "df": style.THEMES["dark"]["faint"], "dg": style.THEMES["dark"]["grid"], "dp": style.THEMES["dark"]["pitch_line"]}

# Shared JS: a vertical attacking-half pitch in metres (goal at the top). sx = 68 - y, sy = 105 - x.
JS_LIB = r"""
const D = JSON.parse(document.getElementById('data').textContent);
const SEQ_LIGHT = %(seq)s, SEQ_DARK = %(seqd)s;
const dark = () => window.matchMedia('(prefers-color-scheme: dark)').matches;
function seq(v){const s=dark()?SEQ_DARK:SEQ_LIGHT;const i=Math.max(0,Math.min(s.length-1,Math.round(v*(s.length-1))));return s[i];}
function esc(s){return String(s).replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));}
function fmt(v,d){return (v===null||v===undefined||isNaN(v))?'–':Number(v).toFixed(d===undefined?2:d);}
function sx(y){return 68-y;} function sy(x){return 105-x;}
function pitchHalf(){
  const a=Math.sqrt(9.15*9.15-5.5*5.5);
  return `<rect class="pl" x="0" y="0" width="68" height="52.5"/>`+
   `<rect class="pl" x="13.84" y="0" width="40.32" height="16.5"/>`+
   `<rect class="pl" x="24.84" y="0" width="18.32" height="5.5"/>`+
   `<rect class="pl" x="30.34" y="-1.5" width="7.32" height="1.5"/>`+
   `<circle cx="34" cy="11" r=".25" fill="var(--line)"/>`+
   `<path class="pl" d="M ${34-a} 16.5 A 9.15 9.15 0 0 0 ${34+a} 16.5"/>`+
   `<path class="pl" d="M 24.85 52.5 A 9.15 9.15 0 0 1 43.15 52.5"/>`;
}
function svgOpen(){return `<svg viewBox="-2 -3 72 57.5" role="img" aria-label="attacking half of the pitch">`;}
const tip=document.createElement('div');tip.className='tip';document.body.appendChild(tip);
function showTip(e,html){tip.innerHTML=html;tip.style.display='block';const w=tip.offsetWidth,h=tip.offsetHeight;
  let x=e.clientX+14,y=e.clientY+14;if(x+w>innerWidth-8)x=e.clientX-w-14;if(y+h>innerHeight-8)y=e.clientY-h-14;
  tip.style.left=x+'px';tip.style.top=y+'px';}
function hideTip(){tip.style.display='none';}
function opts(sel,items,all){sel.innerHTML=(all?`<option value="-1">${all}</option>`:'')+
  items.map(([v,t])=>`<option value="${v}">${esc(t)}</option>`).join('');}
function shotTip(i){const S=D.shots,L=D.lk;
  return `<b>${esc(L.players[S.p[i]])}</b> <span class="m">${esc(L.teams[S.t[i]])}</span><br>`+
   `${esc(L.matches[S.m[i]])} · ${S.min[i]}' · ${esc(L.seasons[S.s[i]])}<br>`+
   `xG <b>${fmt(S.xg[i])}</b> <span class="m">(90%% ${fmt(S.lo[i])}–${fmt(S.hi[i])})</span> · ${S.goal[i]?'<b>goal</b>':'no goal'}<br>`+
   `<span class="m">${esc(L.bodies[S.b[i]])} · ${esc(L.situations[S.c[i]])}</span>`+
   (S.con&&S.con[i]?`<br><span class="m">Main contributions (log-odds): ${esc(S.con[i])}</span>`:'');}
function dot(i,cls){const S=D.shots,r=0.55+2.6*Math.sqrt(S.xg[i]);
  return `<circle class="${cls||'shot'}" data-i="${i}" cx="${sx(S.y[i]).toFixed(2)}" cy="${sy(S.x[i]).toFixed(2)}" r="${r.toFixed(2)}" `+
   `fill="${S.goal[i]?'var(--accent)':'none'}" stroke="var(--accent)" stroke-width=".35" fill-opacity=".85"/>`;}
function bindTips(svg){svg.addEventListener('mousemove',e=>{const t=e.target;if(t.dataset&&t.dataset.i!==undefined){showTip(e,shotTip(+t.dataset.i));}
  else if(t.dataset&&t.dataset.z!==undefined){showTip(e,t.dataset.tip);}else hideTip();});svg.addEventListener('mouseleave',hideTip);}
function shotTable(ids,title){ids=ids.slice().sort((a,b)=>D.shots.xg[b]-D.shots.xg[a]);const S=D.shots,L=D.lk;
  return `<h3 style="font-size:14px;margin:4px 0 6px">${esc(title)} <span class="muted">(${ids.length} shots, `+
   `${ids.reduce((a,i)=>a+S.goal[i],0)} goals, xG ${fmt(ids.reduce((a,i)=>a+S.xg[i],0),1)})</span></h3>`+
   `<div class="list"><table><tr><th>Player</th><th>Match</th><th class="n">Min</th><th class="n">xG</th><th class="n">90%%</th><th>Result</th></tr>`+
   ids.slice(0,400).map(i=>`<tr><td>${esc(L.players[S.p[i]])}</td><td>${esc(L.matches[S.m[i]])}</td><td class="n">${S.min[i]}</td>`+
   `<td class="n">${fmt(S.xg[i])}</td><td class="n">${fmt(S.lo[i])}–${fmt(S.hi[i])}</td><td>${S.goal[i]?'goal':''}</td></tr>`).join('')+
   `</table>${ids.length>400?'<p class="muted">First 400 by xG.</p>':''}</div>`;}
"""


def _lib() -> str:
    seq = style.SEQUENTIAL
    return JS_LIB % {"seq": json.dumps(seq[2:]), "seqd": json.dumps(list(reversed(seq))[:-2])}


def page(path, title: str, subtitle: str, footer: str, body: str, script: str, data: dict) -> Path:
    """Write one self-contained HTML file and return its path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    blob = json.dumps(data, separators=(",", ":"), ensure_ascii=False).replace("</", "<\\/")
    html = (f"<!doctype html>\n<html lang=\"en\"><head><meta charset=\"utf-8\">"
            f"<meta name=\"viewport\" content=\"width=device-width,initial-scale=1\"><title>{title}</title>"
            f"<style>{CSS}</style></head><body><main><h1>{title}</h1><p class=\"sub\">{subtitle}</p>{body}"
            f"<footer>{footer}</footer></main>"
            f"<script type=\"application/json\" id=\"data\">{blob}</script>"
            f"<script>{_lib()}\n{script}</script></body></html>\n")
    path.write_text(html, encoding="utf-8")
    return path


SHOT_EXPLORER_BODY = """
<div class="controls">
 <label>Season<select id="fs"></select></label><label>Team<select id="ft"></select></label>
 <label>Player<select id="fp"></select></label><label>Body part<select id="fb"></select></label>
 <label>Situation<select id="fc"></select></label>
 <label>View<span><button id="vs" class="on">Shots</button> <button id="vz">Zones</button></span></label>
 <div class="stats" id="st"></div></div>
<div class="grid"><div class="card"><div id="pitch"></div>
<div class="legend" id="lg"></div></div><div class="card" id="side"><p class="muted">Click a shot to list the
shots of that team in that match; in zone view, click a zone to list its shots.</p></div></div>
"""

SHOT_EXPLORER_JS = r"""
const S=D.shots,L=D.lk,N=S.x.length;let mode='shots';
const fs=document.getElementById('fs'),ft=document.getElementById('ft'),fp=document.getElementById('fp'),
 fb=document.getElementById('fb'),fc=document.getElementById('fc');
opts(fs,L.seasons.map((s,i)=>[i,s]),'All seasons');opts(ft,L.teams.map((s,i)=>[i,s]).sort((a,b)=>a[1].localeCompare(b[1])),'All teams');
opts(fb,L.bodies.map((s,i)=>[i,s]),'All');opts(fc,L.situations.map((s,i)=>[i,s]),'All');
fs.value=String(L.seasons.length-1);
function playersFor(){const t=+ft.value,s=+fs.value,seen=new Map();for(let i=0;i<N;i++){if((t<0||S.t[i]===t)&&(s<0||S.s[i]===s))
  seen.set(S.p[i],(seen.get(S.p[i])||0)+S.xg[i]);}
  opts(fp,[...seen.entries()].sort((a,b)=>b[1]-a[1]).map(([p,x])=>[p,`${L.players[p]} (${x.toFixed(1)} xG)`]),'All players');}
function sel(){const s=+fs.value,t=+ft.value,p=+fp.value,b=+fb.value,c=+fc.value,out=[];
  for(let i=0;i<N;i++){if((s<0||S.s[i]===s)&&(t<0||S.t[i]===t)&&(p<0||S.p[i]===p)&&(b<0||S.b[i]===b)&&(c<0||S.c[i]===c))out.push(i);}return out;}
let zones={};
function draw(){const ids=sel();let g='';
  const xg=ids.reduce((a,i)=>a+S.xg[i],0),gl=ids.reduce((a,i)=>a+S.goal[i],0);
  document.getElementById('st').textContent=`${ids.length.toLocaleString()} shots · ${gl} goals · ${xg.toFixed(1)} xG`;
  if(mode==='shots'){ids.sort((a,b)=>S.xg[a]-S.xg[b]);g=ids.map(i=>dot(i)).join('');
    document.getElementById('lg').textContent='Dot size = xG; filled = goal. Hover for details.';}
  else{zones={};const Z=4;for(const i of ids){if(S.x[i]<52.5)continue;const zx=Math.floor((105-S.x[i])/Z),zy=Math.floor(S.y[i]/Z),k=zx+'_'+zy;
      (zones[k]=zones[k]||{zx,zy,ids:[]}).ids.push(i);}
    for(const k in zones){const z=zones[k],n=z.ids.length,m=z.ids.reduce((a,i)=>a+S.xg[i],0)/n,gg=z.ids.reduce((a,i)=>a+S.goal[i],0);
      const tipz=`<b>${n} shots</b> · ${gg} goals<br>mean xG ${fmt(m)} · total ${fmt(m*n,1)}`;
      g+=`<rect data-z="${k}" data-tip="${esc(tipz)}" x="${(68-(z.zy+1)*4).toFixed(1)}" y="${(z.zx*4).toFixed(1)}" width="4" height="4" `+
        `fill="${seq(Math.min(1,m/0.4))}" fill-opacity="${Math.min(1,0.25+Math.log10(n+1)/2.2).toFixed(2)}" stroke="var(--surface)" stroke-width=".2"/>`;}
    document.getElementById('lg').textContent='4 m zones: colour = mean xG per shot (darker = higher, scale tops out at 0.4); stronger = more shots.';}
  document.getElementById('pitch').innerHTML=svgOpen()+pitchHalf()+g+'</svg>';
  const svg=document.querySelector('#pitch svg');bindTips(svg);
  svg.addEventListener('click',e=>{const t=e.target;const side=document.getElementById('side');
    if(t.dataset.i!==undefined){const i=+t.dataset.i;const ids2=[];for(let j=0;j<N;j++)if(S.m[j]===S.m[i]&&S.t[j]===S.t[i])ids2.push(j);
      side.innerHTML=shotTable(ids2,`${L.teams[S.t[i]]} in ${L.matches[S.m[i]]}`);}
    else if(t.dataset.z!==undefined){side.innerHTML=shotTable(zones[t.dataset.z].ids,'Shots in this zone');}});}
[fs,ft].forEach(x=>x.addEventListener('change',()=>{playersFor();draw();}));[fp,fb,fc].forEach(x=>x.addEventListener('change',draw));
document.getElementById('vs').onclick=()=>{mode='shots';vs.classList.add('on');vz.classList.remove('on');draw();};
document.getElementById('vz').onclick=()=>{mode='zones';vz.classList.add('on');vs.classList.remove('on');draw();};
const vs=document.getElementById('vs'),vz=document.getElementById('vz');
window.matchMedia('(prefers-color-scheme: dark)').addEventListener('change',draw);
playersFor();draw();
"""


def shot_explorer(path, data: dict, footer: str, title: str, subtitle: str) -> Path:
    """data = {"shots": {x, y, xg, lo, hi, goal, s, t, p, b, c, m, min, con}, "lk": {seasons, teams, players,
    bodies, situations, matches}}; the short keys index into the lookup lists."""
    return page(path, title, subtitle, footer, SHOT_EXPLORER_BODY, SHOT_EXPLORER_JS, data)


PLAYER_BODY = """
<div class="controls"><label>Player A<select id="pa"></select></label><label>Player B<select id="pb"></select></label>
<label>Season<select id="ps"></select></label></div>
<div class="two"><div class="card" id="ca"></div><div class="card" id="cb"></div></div>
<div class="card" id="list" style="margin-top:16px"><p class="muted">Click a shot to list that player's shots.</p></div>
"""

PLAYER_JS = r"""
const P=D.players,L=D.lk;const pa=document.getElementById('pa'),pb=document.getElementById('pb'),ps=document.getElementById('ps');
opts(ps,L.seasons.map((s,i)=>[i,s]),'All seasons');
function fill(){const s=+ps.value;const items=P.map((p,i)=>[i,p]).filter(([i,p])=>s<0||p.s===s).sort((a,b)=>b[1].npxg-a[1].npxg)
   .map(([i,p])=>[i,`${p.name} — ${L.teams[p.t]} — ${L.seasons[p.s]} (${p.npxg.toFixed(1)} npxG)`]);
  const a=pa.value,b=pb.value;opts(pa,items);opts(pb,items);
  pa.value=items.some(x=>String(x[0])===a)?a:String(items[0][0]);pb.value=items.some(x=>String(x[0])===b)?b:String(items[1][0]);}
function card(el,i,accent){const p=P[i];const beyond=p.beyond?`<b style="color:${accent}">beyond chance</b>`:'within chance';
  el.innerHTML=`<h3 style="font-size:15px;margin:2px 0">${esc(p.name)} <span class="muted">${esc(L.teams[p.t])} · ${esc(L.seasons[p.s])}</span></h3>`+
   svgOpen()+pitchHalf()+p.shots.slice().sort((a,b)=>D.shots.xg[a]-D.shots.xg[b]).map(j=>dot(j)).join('')+'</svg>'+
   `<div class="kv"><span>Minutes</span><span>${Math.round(p.minutes).toLocaleString()}</span>`+
   `<span>Non-penalty shots</span><span>${p.shots.length}</span><span>npxG (90% interval)</span><span>${fmt(p.npxg,1)} (${fmt(p.npxg_lo,1)}–${fmt(p.npxg_hi,1)})</span>`+
   `<span>npxG per 90</span><span>${fmt(p.npxg90,2)}</span><span>Non-penalty goals</span><span>${p.goals}</span>`+
   `<span>Goals − xG (noise band)</span><span>${p.gmx>=0?'+':''}${fmt(p.gmx,1)} (${fmt(p.gmx_lo,0)} to ${fmt(p.gmx_hi,0)}): ${beyond}</span>`+
   `<span>xA</span><span>${fmt(p.xa,1)}</span></div>`;
  const svg=el.querySelector('svg');bindTips(svg);svg.addEventListener('click',e=>{if(e.target.dataset.i!==undefined)
    document.getElementById('list').innerHTML=shotTable(p.shots,`${p.name}, ${L.seasons[p.s]}`);});}
function draw(){card(document.getElementById('ca'),+pa.value,'var(--accent)');card(document.getElementById('cb'),+pb.value,'var(--accent)');}
ps.addEventListener('change',()=>{fill();draw();});[pa,pb].forEach(x=>x.addEventListener('change',draw));
window.matchMedia('(prefers-color-scheme: dark)').addEventListener('change',draw);fill();draw();
"""


def player_comparison(path, data: dict, footer: str, title: str, subtitle: str) -> Path:
    """data = {"shots": as in shot_explorer, "lk": lookups, "players": [{name, s, t, minutes, npxg, npxg_lo, npxg_hi,
    npxg90, goals, gmx, gmx_lo, gmx_hi, beyond, xa, shots: [shot indices]}]}."""
    return page(path, title, subtitle, footer, PLAYER_BODY, PLAYER_JS, data)



# ------------------------------------------------------------------------------------------- pass maps
# Full horizontal pitch in metres: sx = x, sy = 68 - y (attacking left to right).
PASS_LIB = r"""
function pitchFull(){let s=`<rect class="pl" x="0" y="0" width="105" height="68"/>`+
  `<line class="pl" x1="52.5" y1="0" x2="52.5" y2="68"/><circle class="pl" cx="52.5" cy="34" r="9.15"/>`;
  for(const [g,d] of [[0,1],[105,-1]]){const bx=d>0?0:105-16.5,sx6=d>0?0:105-5.5;
    s+=`<rect class="pl" x="${bx}" y="13.84" width="16.5" height="40.32"/><rect class="pl" x="${sx6}" y="24.84" width="5.5" height="18.32"/>`+
       `<circle cx="${g+d*11}" cy="34" r=".3" fill="var(--line)"/>`;}
  return s;}
function svgFull(){return `<svg viewBox="-2 -2 109 72" role="img" aria-label="pitch, attacking left to right">`;}
const PS=D.passes,PL=D.players,LK=D.lk;
function passLine(i,w){const x=PS.x[i]/10,y=68-PS.y[i]/10,ex=PS.ex[i]/10,ey=68-PS.ey[i]/10,xp=PS.xp[i]/1000;
  const c=seq(Math.min(1,(1-xp)/0.8));
  return `<g data-i="${i}"><line x1="${x}" y1="${y}" x2="${ex}" y2="${ey}" stroke="${c}" stroke-width="${w||.35}" `+
   `${PS.ok[i]?'':'stroke-dasharray="1.2 .8"'} stroke-linecap="round" opacity=".9"/>`+
   `<circle cx="${ex}" cy="${ey}" r=".45" fill="${PS.ok[i]?c:'none'}" stroke="${c}" stroke-width=".2"/>`+
   `<line x1="${x}" y1="${y}" x2="${ex}" y2="${ey}" stroke="transparent" stroke-width="1.6"/></g>`;}
function passTip(i){const p=PL[PS.p[i]];return `<b>${esc(p.name)}</b> <span class="m">${esc(p.team)} · ${esc(p.season)}</span><br>`+
  `${esc(LK.matches[PS.m[i]])} · ${PS.mi[i]}'<br>xPass <b>${(PS.xp[i]/1000).toFixed(2)}</b> · ${PS.ok[i]?'completed':'<b>not completed</b>'}`+
  `<br><span class="m">${esc(LK.types[PS.ty[i]])}</span>`;}
function bindPassTips(svg){svg.addEventListener('mousemove',e=>{const g=e.target.closest('[data-i]');if(g)showTip(e,passTip(+g.dataset.i));else hideTip();});
  svg.addEventListener('mouseleave',hideTip);}
"""

PASS_EXPLORER_BODY = """
<div class="controls"><label>Season<select id="fs"></select></label><label>Player<select id="fp"></select></label>
<label>Type<select id="ft"></select></label><label>Outcome<select id="fo"><option value="-1">All</option>
<option value="1">Completed</option><option value="0">Not completed</option></select></label>
<label>xPass below<select id="fx"><option value="1">any</option><option value="0.8">0.8</option><option value="0.5">0.5</option>
<option value="0.3">0.3</option></select></label><div class="stats" id="st"></div></div>
<div class="card"><div id="pitch"></div><div class="legend">Line colour = difficulty (darker = lower xPass); dashed with an open
end = not completed. Attacking left to right. Hover a pass for details.</div></div>
<div class="card" id="side" style="margin-top:16px"></div>
"""

PASS_EXPLORER_JS = r"""
const fs=document.getElementById('fs'),fp=document.getElementById('fp'),ft=document.getElementById('ft'),fo=document.getElementById('fo'),fx=document.getElementById('fx');
opts(fs,LK.seasons.map(s=>[s,s]));opts(ft,LK.types.map((s,i)=>[i,s]),'All types');
function players(){const s=fs.value;opts(fp,PL.map((p,i)=>[i,p]).filter(([i,p])=>p.season===s).sort((a,b)=>b[1].passes-a[1].passes)
  .map(([i,p])=>[i,`${p.name} (${p.team}, ${p.passes.toLocaleString()} passes)`]));}
function draw(){const p=+fp.value,t=+ft.value,o=+fo.value,x=+fx.value;const ids=[];
  for(const i of PL[p].ids){if((t<0||PS.ty[i]===t)&&(o<0||PS.ok[i]===o)&&(PS.xp[i]/1000<x))ids.push(i);}
  ids.sort((a,b)=>PS.xp[b]-PS.xp[a]);
  const ok=ids.reduce((a,i)=>a+PS.ok[i],0),ex=ids.reduce((a,i)=>a+PS.xp[i]/1000,0);
  document.getElementById('st').textContent=`${ids.length.toLocaleString()} passes · ${ok.toLocaleString()} completed · ${ex.toFixed(1)} expected · `+
    `${ids.length?((ok-ex)/ids.length*100).toFixed(1):'–'} over expected per 100`;
  document.getElementById('pitch').innerHTML=svgFull()+pitchFull()+ids.map(i=>passLine(i)).join('')+'</svg>';
  bindPassTips(document.querySelector('#pitch svg'));
  const q=PL[p];document.getElementById('side').innerHTML=`<div class="kv"><span>Player</span><span>${esc(q.name)}, ${esc(q.team)}, ${esc(q.season)} (${esc(q.pos)})</span>`+
   `<span>All passes</span><span>${q.passes.toLocaleString()}</span><span>PCOE per 100 (90% interval)</span><span>${fmt(q.pcoe100,1)} `+
   `(${fmt(q.lo100,1)} to ${fmt(q.hi100,1)})</span><span>Difficulty (mean 1 − xPass)</span><span>${fmt(q.difficulty,3)}</span></div>`;}
fs.addEventListener('change',()=>{players();draw();});[fp,ft,fo,fx].forEach(x=>x.addEventListener('change',draw));
window.matchMedia('(prefers-color-scheme: dark)').addEventListener('change',draw);players();draw();
"""

PROFILE_BODY = """
<div class="controls"><label>Player A<select id="pa"></select></label><label>Player B<select id="pb"></select></label>
<label>Season<select id="ps"></select></label><label>Show<select id="sh"><option value="hard">Passes with xPass below 0.6</option>
<option value="all">All passes</option></select></label></div>
<div class="two"><div class="card" id="ca"></div><div class="card" id="cb"></div></div>
"""

PROFILE_JS = r"""
const pa=document.getElementById('pa'),pb=document.getElementById('pb'),ps=document.getElementById('ps'),sh=document.getElementById('sh');
opts(ps,LK.seasons.map(s=>[s,s]),'Both seasons');
function fill(){const s=ps.value;const items=PL.map((p,i)=>[i,p]).filter(([i,p])=>s==='-1'||p.season===s).sort((a,b)=>b[1].passes-a[1].passes)
  .map(([i,p])=>[i,`${p.name} — ${p.team} — ${p.season}`]);const a=pa.value,b=pb.value;opts(pa,items);opts(pb,items);
  pa.value=items.some(x=>String(x[0])===a)?a:String(items[0][0]);pb.value=items.some(x=>String(x[0])===b)?b:String(items[1][0]);}
function bars(q){const rows=[['Open play','op'],['Crosses','cr'],['Long balls','lb'],['Progressive','pr']];
  const W=300,H=rows.length*26+24,mx=8,X=v=>W/2+Math.max(-mx,Math.min(mx,v))/mx*(W/2-20);
  let s=`<svg viewBox="0 0 ${W} ${H}" style="max-width:420px"><line x1="${W/2}" y1="4" x2="${W/2}" y2="${H-18}" stroke="var(--faint)" stroke-width="1"/>`;
  rows.forEach(([lab,k],j)=>{const t=q.types[k];const y=16+j*26;if(!t||!t.n){s+=`<text x="4" y="${y}" font-size="11" fill="var(--muted)">${lab}: none</text>`;return;}
    s+=`<line x1="${X(t.lo)}" y1="${y}" x2="${X(t.hi)}" y2="${y}" stroke="var(--faint)" stroke-width="5" stroke-linecap="round" opacity=".45"/>`+
       `<circle cx="${X(t.v)}" cy="${y}" r="4.5" fill="var(--accent)"/><text x="4" y="${y-7}" font-size="10.5" fill="var(--muted)">${lab} · ${t.n} passes · `+
       `${t.v>=0?'+':''}${t.v.toFixed(1)} per 100</text>`;});
  return s+`<text x="${W/2}" y="${H-4}" font-size="10" fill="var(--muted)" text-anchor="middle">PCOE per 100 passes (bar: 90% interval; axis ±8)</text></svg>`;}
function card(el,i){const q=PL[i];const show=sh.value;const ids=q.ids.filter(j=>show==='all'||PS.xp[j]<600);
  el.innerHTML=`<h3 style="font-size:15px;margin:2px 0">${esc(q.name)} <span class="muted">${esc(q.team)} · ${esc(q.season)} · ${esc(q.pos)}</span></h3>`+
   svgFull()+pitchFull()+ids.map(j=>passLine(j,.3)).join('')+'</svg>'+
   `<div class="kv"><span>Passes</span><span>${q.passes.toLocaleString()} (${ids.length.toLocaleString()} shown)</span>`+
   `<span>PCOE per 100 (90%)</span><span>${fmt(q.pcoe100,1)} (${fmt(q.lo100,1)} to ${fmt(q.hi100,1)})</span>`+
   `<span>Difficulty</span><span>${fmt(q.difficulty,3)} (mean 1 − xPass)</span></div>`+bars(q);
  bindPassTips(el.querySelector('svg'));}
function draw(){card(document.getElementById('ca'),+pa.value);card(document.getElementById('cb'),+pb.value);}
ps.addEventListener('change',()=>{fill();draw();});[pa,pb,sh].forEach(x=>x.addEventListener('change',draw));
window.matchMedia('(prefers-color-scheme: dark)').addEventListener('change',draw);fill();draw();
"""


def pass_explorer(path, data: dict, footer: str, title: str, subtitle: str) -> Path:
    """data = {"passes": {x, y, ex, ey (decimetres), xp (xPass x 1000), ok, ty, mi, m, p}, "players": [{name, team,
    season, pos, passes, pcoe100, lo100, hi100, difficulty, types, ids}], "lk": {seasons, types, matches}}."""
    return page(path, title, subtitle, footer, PASS_EXPLORER_BODY, PASS_LIB + PASS_EXPLORER_JS, data)


def passing_profile(path, data: dict, footer: str, title: str, subtitle: str) -> Path:
    """Two players side by side: pass maps, PCOE per 100 by type with intervals, difficulty (data as pass_explorer)."""
    return page(path, title, subtitle, footer, PROFILE_BODY, PASS_LIB + PROFILE_JS, data)


# ------------------------------------------------------------------------------------------- team style
TEAM_STYLE_BODY = """
<div class="controls"><label>Team<select id="tt"></select></label><label>Season<select id="ss"></select></label>
<label>Match-by-match line<select id="dd"></select></label><div class="stats" id="st"></div></div>
<div class="grid"><div class="card"><h3 style="font-size:14px;margin:2px 0 6px" id="h1"></h3><div id="tab"></div>
<div class="legend">Percentile among the season's 20 teams (0 = lowest value, 100 = highest). Click a row to draw it
match by match.</div></div>
<div class="card"><h3 style="font-size:14px;margin:2px 0 6px" id="h2"></h3><div id="line"></div>
<div class="legend" id="lg2"></div></div></div>
"""

TEAM_STYLE_JS = r"""
const L=D.lk,DS=D.desc,TS=D.ts,M=D.m;
const tt=document.getElementById('tt'),ss=document.getElementById('ss'),dd=document.getElementById('dd');
opts(tt,L.teams.map((t,i)=>[i,t]).sort((a,b)=>a[1].localeCompare(b[1])));
opts(dd,DS.map((d,i)=>[i,`${d.label} (${d.family})`]));
function seasonsFor(){const t=+tt.value;const items=TS.map((x,i)=>[i,x]).filter(([i,x])=>x.t===t).map(([i,x])=>[x.s,L.seasons[x.s]]);
  const keep=ss.value;opts(ss,items);ss.value=items.some(x=>String(x[0])===keep)?keep:String(items[items.length-1][0]);}
function tsIndex(){const t=+tt.value,s=+ss.value;return TS.findIndex(x=>x.t===t&&x.s===s);}
function bar(p){const w=120;return `<svg viewBox="0 0 ${w} 12" style="width:${w}px;height:12px;display:inline-block;vertical-align:middle">`+
  `<rect x="0" y="5" width="${w}" height="2" fill="var(--grid)"/><line x1="${w/2}" x2="${w/2}" y1="2" y2="10" stroke="var(--faint)" stroke-width="1"/>`+
  `<circle cx="${(p/100*(w-8)+4).toFixed(1)}" cy="6" r="4" fill="var(--accent)" stroke="var(--panel)" stroke-width="1.5"/></svg>`;}
function table(k){const x=TS[k];let fam='',h='<table><tr><th>Descriptor</th><th class="n">Value</th><th>Percentile</th><th class="n"></th></tr>';
  DS.forEach((d,i)=>{if(d.family!==fam){fam=d.family;h+=`<tr><td colspan="4" class="muted" style="padding-top:8px"><b>${esc(fam)}</b></td></tr>`;}
    const p=x.pct[i];h+=`<tr data-d="${i}" style="cursor:pointer${+dd.value===i?';background:var(--grid)':''}"><td title="${esc(d.note)}">${esc(d.label)}</td>`+
      `<td class="n">${fmt(x.v[i],d.dec)}</td><td>${p===null?'–':bar(p)}</td><td class="n">${p===null?'':Math.round(p)}</td></tr>`;});
  return h+'</table>';}
function lineChart(k,di){const ids=[];for(let j=0;j<M.ts.length;j++)if(M.ts[j]===k)ids.push(j);
  const d=DS[di],vals=ids.map(j=>M.v[di][j]),ok=vals.filter(v=>v!==null);if(!ok.length)return '<p class="muted">No values.</p>';
  const med=D.med[TS[k].s][di];let lo=Math.min(...ok,med),hi=Math.max(...ok,med);const pad=(hi-lo)*0.1||1;lo-=pad;hi+=pad;
  const Wd=560,Ht=300,l=46,r=12,t=12,b=34,n=ids.length;const X=i=>l+(n>1?i/(n-1):0.5)*(Wd-l-r),Y=v=>t+(1-(v-lo)/(hi-lo))*(Ht-t-b);
  let g=`<svg viewBox="0 0 ${Wd} ${Ht}" role="img" aria-label="${esc(d.label)} match by match">`;
  for(let q=0;q<=4;q++){const v=lo+(hi-lo)*q/4,y=Y(v);g+=`<line x1="${l}" x2="${Wd-r}" y1="${y}" y2="${y}" stroke="var(--grid)"/>`+
    `<text x="${l-6}" y="${y+4}" font-size="11" text-anchor="end" fill="var(--muted)">${fmt(v,d.dec)}</text>`;}
  g+=`<line x1="${l}" x2="${Wd-r}" y1="${Y(med)}" y2="${Y(med)}" stroke="var(--faint)" stroke-dasharray="4 3"/>`+
     `<text x="${Wd-r}" y="${Y(med)-5}" font-size="11" text-anchor="end" fill="var(--muted)">league median per match</text>`;
  let path='';ids.forEach((j,i)=>{const v=M.v[di][j];if(v===null)return;path+=(path?'L':'M')+X(i).toFixed(1)+' '+Y(v).toFixed(1);});
  g+=`<path d="${path}" fill="none" stroke="var(--accent)" stroke-width="2"/>`;
  ids.forEach((j,i)=>{const v=M.v[di][j];if(v===null)return;g+=`<circle data-j="${j}" data-n="${i+1}" cx="${X(i).toFixed(1)}" cy="${Y(v).toFixed(1)}" r="4.5" `+
    `fill="var(--accent)" stroke="var(--panel)" stroke-width="2"/><circle data-j="${j}" data-n="${i+1}" cx="${X(i).toFixed(1)}" cy="${Y(v).toFixed(1)}" r="10" fill="transparent"/>`;});
  for(let i=0;i<n;i+=Math.max(1,Math.round(n/10)))g+=`<text x="${X(i)}" y="${Ht-b+16}" font-size="11" text-anchor="middle" fill="var(--muted)">${i+1}</text>`;
  g+=`<text x="${(l+Wd-r)/2}" y="${Ht-4}" font-size="11" text-anchor="middle" fill="var(--muted)">match (date order)</text></svg>`;return g;}
function draw(){const k=tsIndex();if(k<0)return;const x=TS[k],di=+dd.value;
  document.getElementById('h1').textContent=`${L.teams[x.t]} · ${L.seasons[x.s]} · ${x.n} matches`;
  document.getElementById('st').textContent=`season values pool every match (sums of components, then the ratio)`;
  document.getElementById('tab').innerHTML=table(k);
  document.getElementById('h2').textContent=`${DS[di].label}, match by match`;
  document.getElementById('line').innerHTML=lineChart(k,di);
  document.getElementById('lg2').textContent=DS[di].note+' Hover a point for the opponent and score.';
  document.querySelectorAll('#tab tr[data-d]').forEach(r=>r.onclick=()=>{dd.value=r.dataset.d;draw();});
  const svg=document.querySelector('#line svg');if(svg){svg.addEventListener('mousemove',e=>{const t=e.target;if(t.dataset&&t.dataset.j!==undefined){
    const j=+t.dataset.j;showTip(e,`<b>Match ${t.dataset.n}</b> · ${esc(M.date[j])}<br>${M.home[j]?'v':'at'} <b>${esc(L.teams[M.opp[j]])}</b> · ${esc(M.score[j])}<br>`+
    `${esc(DS[di].label)}: <b>${fmt(M.v[di][j],DS[di].dec)}</b>`);}else hideTip();});svg.addEventListener('mouseleave',hideTip);}}
tt.addEventListener('change',()=>{seasonsFor();draw();});[ss,dd].forEach(x=>x.addEventListener('change',draw));
tt.value=String(D.start.t);seasonsFor();ss.value=String(D.start.s);draw();
"""


def team_style_explorer(path, data: dict, footer: str, title: str, subtitle: str) -> Path:
    """data = {"lk": {teams, seasons}, "desc": [{key, label, family, note, dec}], "ts": [{t, s, n, v: [..], pct: [..]}],
    "m": {ts, date, opp, home, score, v: [[per descriptor, per match]]}, "med": {season idx: [median per descriptor]},
    "start": {t, s}}."""
    return page(path, title, subtitle, footer, TEAM_STYLE_BODY, TEAM_STYLE_JS, data)


# ------------------------------------------------------------------------------------------ style ratings
STYLE_RATINGS_BODY = """
<div class="controls"><label>Team<select id="tt"></select></label><label>Metric<select id="mm"></select></label>
<label>Show<span><button id="sa" class="on">All seasons</button></span></label><div class="stats" id="st"></div></div>
<div class="card"><h3 style="font-size:14px;margin:2px 0 6px" id="h1"></h3><div id="c1"></div>
<div class="legend" id="lg1"></div></div>
<div class="card" style="margin-top:16px"><h3 style="font-size:14px;margin:2px 0 6px" id="h2"></h3><div id="c2"></div>
<div class="legend" id="lg2"></div></div>
"""

STYLE_RATINGS_JS = r"""
const L=D.lk,M=D.metrics,R=D.rows;
const tt=document.getElementById('tt'),mm=document.getElementById('mm');
opts(tt,L.teams.map((t,i)=>[i,t]).sort((a,b)=>a[1].localeCompare(b[1])));opts(mm,M.map((m,i)=>[i,m.label]));
tt.value=String(D.start.t);mm.value='0';
function rowsFor(t){const out=[];for(let i=0;i<R.t.length;i++)if(R.t[i]===t)out.push(i);return out;}
function chart(ids,get,lo,hi,obs,title,unit,changes,zero){
  const W=1100,H=300,l=56,r=12,t=14,b=34,n=ids.length;if(!n)return '<p class="muted">No matches.</p>';
  let vmin=Infinity,vmax=-Infinity;ids.forEach((i,k)=>{[get(i),lo(i),hi(i),obs?obs(i):null].forEach(v=>{if(v!==null&&!isNaN(v)){vmin=Math.min(vmin,v);vmax=Math.max(vmax,v);}});});
  if(zero){vmin=Math.min(vmin,0);vmax=Math.max(vmax,0);}const pad=(vmax-vmin)*0.08||1;vmin-=pad;vmax+=pad;
  const X=k=>l+(n>1?k/(n-1):0.5)*(W-l-r),Y=v=>t+(1-(v-vmin)/(vmax-vmin))*(H-t-b);
  let g=`<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc(title)}">`;
  for(let q=0;q<=4;q++){const v=vmin+(vmax-vmin)*q/4;g+=`<line x1="${l}" x2="${W-r}" y1="${Y(v)}" y2="${Y(v)}" stroke="var(--grid)"/>`+
    `<text x="${l-6}" y="${Y(v)+4}" font-size="11" text-anchor="end" fill="var(--muted)">${fmt(v,2)}</text>`;}
  if(zero)g+=`<line x1="${l}" x2="${W-r}" y1="${Y(0)}" y2="${Y(0)}" stroke="var(--faint)"/>`;
  let prev=null;ids.forEach((i,k)=>{const s=R.s[i];if(prev!==null&&s!==prev)g+=`<line x1="${X(k-0.5)}" x2="${X(k-0.5)}" y1="${t}" y2="${H-b}" stroke="var(--faint)" stroke-dasharray="2 3"/>`+
    `<text x="${X(k-0.5)+4}" y="${t+11}" font-size="11" fill="var(--muted)">${esc(L.seasons[s])}</text>`;prev=s;});
  if(prev!==null)g+=`<text x="${l+4}" y="${t+11}" font-size="11" fill="var(--muted)">${esc(L.seasons[R.s[ids[0]]])}</text>`;
  changes.forEach(k=>{g+=`<line x1="${X(k)}" x2="${X(k)}" y1="${t}" y2="${H-b}" stroke="var(--accent2)" stroke-width="1.5"/>`+
    `<text x="${X(k)+3}" y="${H-b-4}" font-size="10.5" fill="var(--accent2)">${esc(L.managers[R.mg[ids[k]]])}</text>`;});
  let band='',top='',bot='';ids.forEach((i,k)=>{top+=(k?'L':'M')+X(k).toFixed(1)+' '+Y(hi(i)).toFixed(1);});
  for(let k=n-1;k>=0;k--)bot+='L'+X(k).toFixed(1)+' '+Y(lo(ids[k])).toFixed(1);
  g+=`<path d="${top}${bot}Z" fill="var(--accent)" fill-opacity=".15" stroke="none"/>`;
  let line='';ids.forEach((i,k)=>{line+=(k?'L':'M')+X(k).toFixed(1)+' '+Y(get(i)).toFixed(1);});
  g+=`<path d="${line}" fill="none" stroke="var(--accent)" stroke-width="2"/>`;
  if(obs)ids.forEach((i,k)=>{const v=obs(i);if(v!==null&&!isNaN(v))g+=`<circle cx="${X(k).toFixed(1)}" cy="${Y(v).toFixed(1)}" r="2.6" fill="var(--faint)" fill-opacity=".7"/>`;});
  ids.forEach((i,k)=>{g+=`<rect data-i="${i}" x="${(X(k)-Math.max(2,(W-l-r)/n/2)).toFixed(1)}" y="${t}" width="${Math.max(4,(W-l-r)/n).toFixed(1)}" height="${H-t-b}" fill="transparent"/>`;});
  g+=`<text x="${(l+W-r)/2}" y="${H-6}" font-size="11" text-anchor="middle" fill="var(--muted)">matches in date order (dashed: new season; orange: manager change)</text></svg>`;return g;}
function tipFor(i,m){return `<b>${esc(R.d[i])}</b> · ${R.h[i]?'v':'at'} <b>${esc(L.teams[R.o[i]])}</b> · ${esc(R.res[i])}<br>`+
  `manager: ${esc(L.managers[R.mg[i]])}<br>pre-match rating a: <b>${fmt(R.a[m][i],3)}</b> (80%: ${fmt(R.a[m][i]-1.2816*R.as[m][i],3)} to ${fmt(R.a[m][i]+1.2816*R.as[m][i],3)})`+
  (R.b[m]?`<br>opponent effect b: ${fmt(R.b[m][i],3)}`:'')+`<br>observed: ${fmt(R.y[m][i],3)}${R.lc[i]?'<br><span class="m">low confidence (first 5 matches)</span>':''}`;}
function draw(){const t=+tt.value,m=+mm.value,met=M[m],ids=rowsFor(t);const changes=[];
  ids.forEach((i,k)=>{if(k&&R.mg[i]!==R.mg[ids[k-1]]&&R.s[i]===R.s[ids[k-1]])changes.push(k);});
  document.getElementById('h1').textContent=`${L.teams[t]}: ${met.label}, pre-match rating a (own style, vs an average opponent) with 80% band`;
  document.getElementById('c1').innerHTML=chart(ids,i=>R.a[m][i],i=>R.a[m][i]-1.2816*R.as[m][i],i=>R.a[m][i]+1.2816*R.as[m][i],null,met.label,'',changes,true);
  document.getElementById('lg1').textContent=met.note+' Hover a match for the opponent, result and values.';
  const has=!!R.b[m];document.getElementById('h2').textContent=has?`${L.teams[t]}: opponent effect b (what ${L.teams[t]} does to its opponents' ${met.label}) with 80% band; grey dots: observed ${met.label}`:`${met.label} is zero-sum: no separate opponent effect (the opponent enters as minus its own rating)`;
  document.getElementById('c2').innerHTML=has?chart(ids,i=>R.b[m][i],i=>R.b[m][i]-1.2816*R.bs[m][i],i=>R.b[m][i]+1.2816*R.bs[m][i],null,met.label,'',changes,true):'';
  document.getElementById('lg2').textContent=has?'b > 0: opponents show more of this metric against this team than against an average team.':'';
  document.getElementById('st').textContent=`${ids.length} matches · rating units: ${met.unit}`;
  document.querySelectorAll('#c1 svg,#c2 svg').forEach(svg=>{svg.addEventListener('mousemove',e=>{const x=e.target;if(x.dataset&&x.dataset.i!==undefined)showTip(e,tipFor(+x.dataset.i,m));else hideTip();});svg.addEventListener('mouseleave',hideTip);});}
[tt,mm].forEach(x=>x.addEventListener('change',draw));draw();
"""


def style_ratings_explorer(path, data: dict, footer: str, title: str, subtitle: str) -> Path:
    """data = {"lk": {teams, seasons, managers}, "metrics": [{label, note, unit}], "rows": {t, o, s, d, h, res, mg, lc,
    a: [[per metric]], as: [[...]], b: [[...] or null], bs: [...], y: [[...]]}, "start": {t}}; rows in date order."""
    return page(path, title, subtitle, footer, STYLE_RATINGS_BODY, STYLE_RATINGS_JS, data)
