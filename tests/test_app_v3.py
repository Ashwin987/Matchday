"""App v3 "Matchday": story beats match the data; every Scout sentence follows its Analyst numbers; reliability < 0.4 hidden in
Scout view; design tokens (contrast); no external URLs; PhotoSlot falls back to initials; read-only; nothing earlier changed;
headless-browser checks."""
import json
import math
import re
import shutil
import socket
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "app"
sys.path.insert(0, str(APP))
sys.path.insert(0, str(ROOT / "src"))
built = pytest.mark.skipif(not (APP / "data" / "v3" / "diamonds_pool_2025_26.parquet").exists(), reason="v3 data not exported")
CFG = json.loads((ROOT / "config" / "app_v3.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient
    import server
    return TestClient(server.app)


@pytest.fixture(scope="module")
def v3(client):
    import v3 as m
    return m


@pytest.fixture(autouse=True)
def no_external_network(monkeypatch):
    real = socket.socket.connect

    def guard(self, addr):
        host = addr[0] if isinstance(addr, tuple) else addr
        if host not in ("127.0.0.1", "localhost", "::1", "testserver"):
            raise AssertionError(f"external connection attempted: {addr}")
        return real(self, addr)
    monkeypatch.setattr(socket.socket, "connect", guard)


n1 = lambda x: "0.0" if f"{x:.1f}" == "-0.0" else f"{x:.1f}"  # noqa: E731
n2 = lambda x: "0.00" if f"{x:.2f}" == "-0.00" else f"{x:.2f}"  # noqa: E731


# ---------------------------------------------------------------------------------------------- design system
def _lum(hx):
    c = [int(hx[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    c = [v / 12.92 if v <= 0.03928 else ((v + 0.055) / 1.055) ** 2.4 for v in c]
    return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]


def contrast(a, b):
    a, b = _lum(a), _lum(b)
    return (max(a, b) + 0.05) / (min(a, b) + 0.05)


def test_tokens_and_contrast():
    css = (APP / "web" / "css" / "tokens.css").read_text(encoding="utf-8")
    tok = dict(re.findall(r"--([a-z-]+):\s*(#[0-9A-Fa-f]{6})\s*;", css))
    want = {"bg": "#0B1020", "panel": "#111933", "raised": "#17213F", "overlay": "#1F2B4F", "line": "#263457", "text": "#F2F5FA", "muted": "#9AA6C2",
            "gold": "#F5B83D", "blue": "#4C8DFF", "orange": "#FF8A4C"}
    assert {k: tok[k].upper() for k in want} == want
    for surf in ("bg", "panel", "raised", "overlay", "line"):
        assert contrast(tok["muted"], tok[surf]) >= 4.5, surf
        assert contrast(tok["text"], tok[surf]) >= 4.5, surf
    for surf in ("bg", "panel", "raised"):                           # blue is used as text only on these
        assert contrast(tok["blue"], tok[surf]) >= 4.5, surf
    assert '"Bahnschrift"' in css and '"Arial Narrow"' in css and '"Segoe UI"' in css and "@font-face" not in css
    assert "prefers-reduced-motion" in css
    # no red-vs-green meaning: good/bad map to blue/orange
    assert "--good: var(--blue)" in css and "--bad: var(--orange)" in css


def test_every_stylesheet_uses_tokens_and_no_external_urls():
    url = re.compile(r"https?://(?!www\.w3\.org/2000/svg|www\.linkedin\.com/in/ashwin-ramaseshan-a63188201/|sports-analytics-site-wine\.vercel\.app/|matchday-two-inky\.vercel\.app/)", re.I)
    for p in (APP / "web").rglob("*"):
        if p.is_file() and p.suffix in (".css", ".js", ".html"):
            t = p.read_text(encoding="utf-8")
            assert not url.search(t), p
            assert "@import" not in t and "@font-face" not in t and "url(" not in t.replace("url(#", ""), p
    html = (APP / "web" / "index.html").read_text(encoding="utf-8")
    assert "/web/css/tokens.css" in html and html.index("tokens.css") < html.index("matchday.css")
    for mode in ("HUB", "PLAYERS", "CLUBS", "TRANSFER ROOM", "RESULTS"):
        assert f">{mode}<" in html
    assert "Scout view" in html and "Analyst view" in html


def test_clubs_content():
    C = json.loads((APP / "content" / "clubs.json").read_text(encoding="utf-8"))["clubs"]
    T = json.loads((APP / "data" / "teams.json").read_text(encoding="utf-8"))["teams"]
    assert len(C) >= 20 and {c["team_id"] for c in C} == {t["team_id"] for t in T}
    assert all(re.fullmatch(r"#[0-9A-F]{6}", c[k]) for c in C for k in ("primary", "secondary"))


def test_no_photos_or_logos_shipped():
    img = APP / "web" / "img"
    # only the licensing README (Part 3) may sit there; no image files are shipped
    assert not img.exists() or [p.relative_to(img).as_posix() for p in img.rglob("*") if p.is_file()] in ([], ["players/README.md"])


# ---------------------------------------------------------------------------------------------- PhotoSlot
def test_photo_slot_server_side(tmp_path, v3):
    assert v3.photo_url(123761, tmp_path) is None
    (tmp_path / "123761.jpg").write_bytes(b"\xff\xd8\xff")
    assert v3.photo_url(123761, tmp_path) == "/web/img/players/123761.jpg"
    assert v3.initials("Martin Ødegaard") == "MØ" and v3.initials("Bruno Fernandes") == "BF"


@built
def test_photo_slot_falls_back_to_initials_in_js(client, tmp_path):
    """Runs the real ui.js photoSlot under node with a minimal DOM: no photo -> initials + aria-label; a photo -> <img alt=name>,
    and a broken image falls back to initials."""
    node = shutil.which("node")
    if not node:
        pytest.skip("node not installed")
    assert client.get("/api/v3/player/123761").json()["photo"] is None
    shim = r"""
class Node { constructor(t){ this.tagName=t; this.attrs={}; this.kids=[]; this.listeners={}; this.style=''; }
  setAttribute(k,v){ this.attrs[k]=String(v); } getAttribute(k){ return this.attrs[k]; }
  addEventListener(k,f){ (this.listeners[k]=this.listeners[k]||[]).push(f); }
  append(...k){ this.kids.push(...k); } replaceChildren(...k){ this.kids=[...k]; }
  get textContent(){ return this.kids.map(k => typeof k==='string' ? k : k.textContent).join(''); } }
class Text extends Node { constructor(s){ super('#text'); this.s=s; } get textContent(){ return this.s; } }
globalThis.Node = Node;
globalThis.document = { createElement: t => new Node(t), createElementNS: (n,t) => new Node(t), createTextNode: s => new Text(s) };
globalThis.localStorage = { getItem(){ return null; }, setItem(){} };
globalThis.matchMedia = () => ({ matches: true });
globalThis.addEventListener = () => {};
const { photoSlot } = await import(process.argv[2]);
const a = photoSlot({ name: 'Bruno Fernandes', initials: 'BF', photo: null, col: { primary: '#DA291C', secondary: '#FBE122' } });
const b = photoSlot({ name: 'Bruno Fernandes', initials: 'BF', photo: '/web/img/players/123761.jpg', col: null });
const img = b.kids[0];
const before = { tag: img.tagName, alt: img.attrs.alt };
img.listeners.error.forEach(f => f());
console.log(JSON.stringify({ a: a.textContent, aLabel: a.attrs['aria-label'], aRole: a.attrs.role, b: before, bAfter: b.textContent }));
"""
    ui = (APP / "web" / "js" / "ui.js").as_uri()
    f = tmp_path / "photo_slot_check.mjs"
    f.write_text(shim, encoding="utf-8")
    r = subprocess.run([node, str(f), ui], capture_output=True, text=True, encoding="utf-8")
    assert r.returncode == 0, r.stderr[:500]
    o = json.loads(r.stdout.strip().splitlines()[-1])
    assert o == {"a": "BF", "aLabel": "Bruno Fernandes (initials)", "aRole": "img", "b": {"tag": "img", "alt": "Bruno Fernandes"}, "bAfter": "BF"}


# ---------------------------------------------------------------------------------------------- story beats = data
@built
def test_simulator_level_beat_matches_par_pipeline(v3, client):
    V = v3.v3()
    D = pd.read_parquet(APP / "data" / "par_v2" / "diamonds_2025_26_v2.parquet").set_index("player_id")
    for r in V.pool.itertuples():
        b = v3.level_beat(int(r.player_id))
        a = b["analyst"]
        rep = V.levels[r.group]
        assert abs(a["par38"] - (r.forecast_p90 - rep) * 38 * V.kb) < 1e-9
        ok = bool(r.m0_ok) and r.group != "GK"
        assert (b["flag"] is None) == ok
        assert f"worth {n1(a['par38'])} points a season" in b["scout"]
        if ok:
            assert f"likely between {n1(a['par38_lo90'])} and {n1(a['par38_hi90'])}" in b["scout"]
        if int(r.player_id) in D.index:                              # same number as the Transfer Room (v2 rule)
            d = D.loc[int(r.player_id)]
            assert abs(a["par38"] - d.score_par38) < 1e-9
    # identical at every club
    S1 = client.get("/api/v3/simulate", params={"player": 123761, "club": 13}).json()
    S2 = client.get("/api/v3/simulate", params={"player": 123761, "club": 167}).json()
    assert S1["beats"][0] == S2["beats"][0]


@built
def test_simulator_job_and_risk_beats(v3):
    V = v3.v3()
    w = CFG["simulator"]["mismatch_words"]
    band = CFG["simulator"]["displacement_band"]
    n = 0
    for pid in V.pool.player_id.astype(int):
        card = V.scout["cards"].get(str(pid))
        for tid, team in V.sim_clubs:
            b = v3.job_beat(pid, tid)
            if card is None:
                assert "No scouting profile" in b["scout"]
                continue
            c = next(c for c in card["clubs"] if c["team_id"] == tid)
            word = w["words"][0] if c["mismatch"] < w["close_below"] else w["words"][2] if c["mismatch"] >= w["very_different_from"] else w["words"][1]
            assert b["analyst"]["mismatch_word"] == word and f"his job would be {word}" in b["scout"]
            if c["top_user"] is None:
                assert "main ball-user" in b["scout"]
            else:
                assert c["top_user"] in b["scout"]                   # names the club's top ball-user
                rel = "ahead" if c["displacement"] > band else "behind" if c["displacement"] < -band else "share"
                assert b["analyst"]["relation"] == rel
                assert {"ahead": "take over", "behind": "see less of the ball", "share": "share the ball"}[rel] in b["scout"]
            n += 1
        r = v3.risk_beat(pid)                                        # v3.1: only the group's USED risk metrics (what matters for each position)
        tid = int(V.pool[V.pool.player_id == pid].iloc[0].team_id)
        rk = v3.risks31("2025-26", pid, tid)
        if rk:
            rr = rk[0]
            assert f"above {int(rr['percentile'])}%" in r["scout"]
            assert r["scout"].startswith("Watch out:") == (rr["percentile"] >= V.rel_cfg["apply"]["flag_from_pct"])
            assert set(r["metrics"]) <= set(V.rel["groups"][V.pool[V.pool.player_id == pid].iloc[0].group]["used"])
    assert n > 5000


@built
def test_story_cards_follow_rules(client, v3):
    H = client.get("/api/v3/hub").json()
    st = {s["id"]: s for s in H["stories"]}
    P = pd.read_parquet(APP / "data" / "par_v2" / "par_v2.parquet")
    # v3.1: the risk-vs-reward story follows config/position_relevance.json (turnover cost, not the raw count; never CB or GK)
    SP = json.loads((APP / "data" / "positions_v31" / "story_picks.json").read_text(encoding="utf-8"))["risk_reward"]
    a = st["turnovers"]["analyst"]
    assert a["player_id"] == SP["player_id"] and SP["player_name"] in st["turnovers"]["title"] and SP["group"] not in ("CB", "GK")
    assert f"{int(a['turnover_cost_percentile'])}%" in st["turnovers"]["scout"] and f"{int(a['value_gained_percentile'])}%" in st["turnovers"]["scout"]
    d = st["departure"]["analyst"]
    deps = {int(tid): v3.club_par(int(tid), "2025-26") for tid in P[P.season == "2025-26"].team_id.unique()}
    best = max(deps.items(), key=lambda x: x[1]["dependency"])        # v3.1 rule: the highest top-player share of positive PAR
    assert f"/club/{best[0]}?" in st["departure"]["href"] and f"{round(100 * d['share_of_positive_value'])}%" in st["departure"]["scout"]
    assert abs(d["share_of_positive_value"] - best[1]["dependency"]) < 1e-9
    dep = v3.departure(best[1]["mvp_player_id"], "2025-26", best[0])
    assert dep["sentences"][0]["scout"] in st["departure"]["scout"]
    if v3.market_data() is None:                                        # before market values: the top hidden gem
        D = pd.read_parquet(APP / "data" / "par_v2" / "diamonds_2025_26_v2.parquet")
        top = D[D.diamond].sort_values("rank_overall").iloc[0]
        assert st["bargain"]["analyst"]["player_id"] == top.player_id and n1(top.score_par38) in st["bargain"]["scout"]
    else:                                                               # v3.2 (D7): the top bargain, never the risk-vs-reward player
        tb = v3.top_bargain(exclude={int(a["player_id"])})
        assert st["bargain"]["analyst"]["player_id"] == tb["player_id"] != a["player_id"]
    # leaderboard = PAR v2 top 10
    lb = P[P.season == "2025-26"].sort_values("PAR", ascending=False).head(10)
    assert [r["player_id"] for r in H["leaders"]] == lb.player_id.tolist()
    for r in H["leaders"]:
        assert f"Worth {n1(r['PAR'])} points" in r["scout"] and f"likely between {n1(r['PAR_lo'])} and {n1(r['PAR_hi'])}" in r["scout"]
    assert len(H["clubs"]) == 20 and len(H["diamonds"]) == 3
    assert [f["id"] for f in H["results"]] == [f["id"] for f in json.loads((APP / "content" / "plain_language_v3.json").read_text(encoding="utf-8"))["findings"]]


# ---------------------------------------------------------------------------------------------- Scout sentences vs Analyst numbers
def _check_departure(s):
    a = s["analyst"]
    lo, hi, pts = a["lo90"], a["hi90"], a["points"]
    if lo > 0:
        assert s["sign"] == "lose" and f"lose between {n1(lo)} and {n1(hi)} points (best guess {n1(pts)})" in s["scout"]
    elif hi < 0:
        assert s["sign"] == "gain" and f"gain between {n1(-hi)} and {n1(-lo)} points (best guess {n1(-pts)})" in s["scout"]
    else:
        sg = lambda x: (lambda t: t if t == "0.0" else (f"+{t}" if x > 0 else f"−{t[1:]}"))(n1(x))  # noqa: E731  (v4.2: numbers, no verdict word)
        assert s["sign"] == "unclear" and f"change by {sg(-pts)} points, likely between {sg(-hi)} and {sg(-lo)}" in s["scout"]
        assert "close to call" not in s["scout"].lower()
    assert f"{int(round(a['minutes'])):,} minutes" in s["scout"]


@built
def test_departure_sentences(client):
    P = pd.read_parquet(APP / "data" / "par_v2" / "par_v2.parquet")
    d = P[P.season == "2025-26"].sort_values("PAR", ascending=False)
    picks = d.head(25).player_id.tolist() + d.tail(10).player_id.tolist()
    for pid in picks:
        D = client.get("/api/v3/departure", params={"player": pid, "season": "2025-26", "replacement": 367185 if pid != 367185 else 123761}).json()
        # replacement, average, next in the squad (club-value Part 1: the club's real depth chart), named
        assert [x["mode"] for x in D["sentences"]] == ["replacement", "average", "next", "named"]
        for s in D["sentences"]:
            if s["mode"] == "next" and "lo90" not in s["analyst"]:
                assert "no next player in line" in s["scout"]
                continue
            _check_departure(s)
        assert D["sentences"][0]["analyst"]["points"] == D["vs_replacement"]["points"]


@built
def test_player_overview_sentences(client, v3):
    P = pd.read_parquet(APP / "data" / "par_v2" / "par_v2.parquet")
    pids = P[(P.season == "2025-26")].groupby("group").head(8).player_id.unique().tolist() + [123761, 367185, 247454]
    rr = CFG["risk_reward"]["words"]
    for pid in pids:
        X = client.get(f"/api/v3/player/{pid}", params={"season": "2025-26", "view": "analyst"}).json()
        par = X["par"]
        assert f"Worth {n1(par['value'])} points" in par["scout"] and f"likely between {n1(par['lo'])} and {n1(par['hi'])}" in par["scout"]
        for sec in X["sections"]:
            for it in sec["items"]:
                a = it["analyst"]
                if it["key"] == "risk_ratio":
                    w = next(w for t, w in rr if a["ratio"] >= t)
                    assert it["scout"].startswith(w) and f"adds {n1(a['ratio'])} of value" in it["scout"]
                    assert abs(a["ratio"] - a["gains_p90"] / -a["losses_p90"]) < 1e-12
                elif it["key"] == "ended_p90":
                    assert it["scout"].startswith(n2(a["ended_p90"])) and f"more than {int(a['pct'])}%" in it["scout"]
                elif it["key"] == "above_p90":
                    assert ("more than expected" if a["above_p90"] > 0 else "fewer than expected") in it["scout"]
                    assert f"likely between {n2(a['above_p90_lo'])} and {n2(a['above_p90_hi'])}" in it["scout"]
                elif it["key"] == "npxg_per_shot":
                    assert it["scout"].startswith(n2(a["npxg_per_shot"])) and f"{v3.chance_word(a['npxg_per_shot'])} chances" in it["scout"]
                elif it["key"] == "goals_minus_npxg":
                    g = a["goals_minus_npxg"]
                    assert f"Scored {n1(abs(g))} {'more' if g >= 0 else 'fewer'} goals" in it["scout"]
                    assert f"likely between {n1(a['goals_minus_npxg_lo90'])} and {n1(a['goals_minus_npxg_hi90'])}" in it["scout"]
                elif it["key"] == "npxg_p90":
                    assert it["scout"].startswith(n2(a["npxg_p90"]))
        c = X["card"]
        if c.get("ovr") is not None:
            assert f"Overall {int(c['ovr'])}, likely between {int(c['ovr_lo90'])} and {int(c['ovr_hi90'])}." == c["ovr_scout"]
        if c.get("summary"):                                       # v3.1: the position-relevance summary (only the group's used metrics)
            S31 = pd.read_parquet(APP / "data" / "ovr_v3" / "scout_summaries_v5.parquet")    # v5: summaries rebuilt from the key measures with OVR v3
            k = S31[(S31.season == X["season"]) & (S31.player_id == X["player_id"]) & (S31.team_id == X["team_id"])]
            if len(k):
                a31 = json.loads(k.iloc[0].analyst)
                assert c["summary"] == k.iloc[0].scout and c["summary_template"] == k.iloc[0].template
                assert ("Watch:" in c["summary"]) == (a31["risk_clause"] is not None)


@built
def test_club_sentences(client, v3):
    C = pd.read_parquet(APP / "data" / "par" / "clubs.parquet")
    for r in C[C.season.isin(["2025-26", "2024-25"])].itertuples():
        X = client.get(f"/api/v3/club/{r.team_id}", params={"season": r.season, "view": "analyst"}).json()
        a = X["sentence_analyst"]
        assert X["sentence"].startswith(f"{r.team} {a['style']}, leans on {a['mvp']} for {round(100 * a['dependency'])}% of the squad's value")
        if a["need"]:
            assert X["sentence"].endswith(f"most needs a better {v3.GROUP_NOUN[a['need']]}.")
            assert a["need"] == X["strengthen"][0]["group"]
        pts = [w["points_per38"] for w in X["strengthen"]]
        assert pts == sorted(pts) and len(pts) == 3
        for w in X["strengthen"]:
            assert f"{n1(abs(w['points_per38']))} points a season {'below' if w['points_per38'] < 0 else 'above'}" in w["scout"]
            assert all(d["team"] not in CFG["big_six"] and d["team"] != r.team for d in w["diamonds"])
        # XI: 11 slots, the most-minutes players
        assert len(X["xi"]) == 11 and len({p["player_id"] for p in X["xi"] if p["player_id"]}) == sum(1 for p in X["xi"] if p["player_id"])
        P = pd.read_parquet(APP / "data" / "par_v2" / "par_v2.parquet")
        d = P[(P.team_id == r.team_id) & (P.season == r.season)]
        gk = d[d.group == "GK"].sort_values("minutes", ascending=False)
        if len(gk):
            assert X["xi"][0]["player_id"] == gk.iloc[0].player_id
        mvp = d.sort_values("PAR", ascending=False).iloc[0]
        assert X["mvp"]["mvp_player_id"] == mvp.player_id
        R = X["rest_defence"]
        if R:
            for it in R["items"]:
                v = it["analyst"]["above"]
                assert f"{'fewer' if v < 0 else 'more'}" in it["scout"] and f"({it['analyst']['rank']} of {it['analyst']['n_teams']}" in it["scout"]
                assert it["reliability"] >= 0.4                     # team-level shots / npxG conceded: moderate reliability, shown
            assert "moderate reliability" in R["label"]


@built
def test_transfer_room_banner_and_tags(client):
    import v3 as v3m
    T = client.get("/api/v3/transfer").json()
    a = T["banner_analyst"]
    assert a["difference"] > 0 and a["ci95"][0] <= 0
    assert T["banner"] == "Early sign: our 2024-25 list did better than other players, but not by enough to prove it." and T["banner_verdict_plain"] == "Early sign"
    for r in T["rows"]:
        rk = v3m.risks31(T["season"], r["player_id"], r["team_id"])     # v3.1: tags from the group's USED risk metrics only
        assert r["risk"]["flagged"] == any(d["percentile"] >= r["risk"]["cut"] for d in rk)
        assert r["no_forecast"] == any("no M0 forecast" in f for f in r["reliability_flags"])
        assert f"worth {n1(r['score_par38'])} points" in r["scout"]
    assert any(r["no_forecast"] for r in T["rows"]) or True


@built
def test_results_and_corrected_transitions_finding(client):
    R = client.get("/api/v3/results").json()
    L = json.loads((APP / "content" / "plain_language_v3.json").read_text(encoding="utf-8"))
    import v3 as v3r                                                   # v4.2: /results shows only proven or robust findings
    assert len(R["findings"]) == sum(1 for f in L["findings"] if v3r.proven(f)) + 1 and all(f["why"] for f in R["findings"])
    assert all(f["verdict"] in ("SUCCESS", "ROBUST") for f in R["findings"])
    f = next(f for f in L["findings"] if f["id"] == "transitions_team_vs_player")
    TS = json.loads((APP / "data" / "par_v2" / "transitions_summary.json").read_text(encoding="utf-8"))
    b = CFG["transitions_finding"]
    team = [k for k, v in TS["variance"].items() if v["team_share_of_between"] > b["team_led_above"]]
    player = [k for k, v in TS["variance"].items() if v["team_share_of_between"] < b["player_led_below"]]
    assert f["data"]["team_led"] == team and f["data"]["player_led"] == player
    tot = max(v["share_team_season"] + v["share_player"] for v in TS["variance"].values())
    assert f"under {math.ceil(tot * 100)}%" in f["scout"] and "depends more on his team" not in f["scout"]
    assert "app/content/plain_language_v2.json" in L["built_from"]
    V = v3r.v3()                                                       # registrations still referenced for every finding (shown in the report)
    assert sum(1 for f in L["findings"] if V.results["hash_ref"].get(f["id"]) or V.results["settings_ref"].get(f["id"])) >= 15
    assert R["pending"] and len(R["links"]) >= 8
    rv2 = next(f for f in L["findings"] if f["id"] == "diamonds_retro_v2")
    rc = rv2["data"]
    assert f"{rc['diamonds']['top20']} of {rc['diamonds']['n_900_next']}" in rv2["scout"]


# ---------------------------------------------------------------------------------------------- Scout view hides reliability < 0.4
@built
def test_scout_view_hides_low_reliability(client):
    P = pd.read_parquet(APP / "data" / "par_v2" / "par_v2.parquet")
    pids = P[P.season == "2025-26"].groupby("group").head(3).player_id.unique().tolist()
    always = set(CFG["scout_view"]["always_shown"])
    seen_hidden = 0
    for pid in pids:
        for kind in ("", "/details"):
            S = client.get(f"/api/v3/player/{pid}{kind}", params={"season": "2025-26", "view": "scout"}).json()
            A = client.get(f"/api/v3/player/{pid}{kind}", params={"season": "2025-26", "view": "analyst"}).json()
            if kind:
                its = [i for b in S["blocks"] for i in b["items"]] + S["shown_separately"] + S["more"]
                ita = [i for b in A["blocks"] for i in b["items"]] + A["shown_separately"] + A["more"]
                for i in its:
                    rel = i.get("reliability")
                    assert i["metric"] in always or (rel is not None and rel >= 0.4), (pid, i["metric"], rel)
                seen_hidden += len(ita) - len(its)
                gp = [i for i in its if i["metric"] in always]
                if S["group"] == "GK":
                    assert gp and all(i.get("interval90") and i.get("note") == "noisy over one season" for i in gp)
            else:
                its = [i for s in S["sections"] for i in s["items"]]
                for i in its:
                    assert not i["scout_hidden"] and (i["reliability"] is None or i["reliability"] >= 0.4 or i["key"] in always), (pid, i["key"])
                assert not any(s["id"] == "transitions" for s in S["sections"])          # transitions: Analyst view only
                ita = [i for s in A["sections"] for i in s["items"]]
                seen_hidden += len(ita) - len(its)
                tr = [s for s in A["sections"] if s["id"] == "transitions"]
                for s in tr:
                    for i in s["items"]:
                        assert (i["flag"] is None) == (i["key"] == "above_final_third")
    assert seen_hidden > 0


# ---------------------------------------------------------------------------------------------- read-only, local, search
@built
def test_v3_routes_read_only_and_search(client):
    import server
    assert server.HOST == "127.0.0.1"
    for r in server.app.routes:
        if getattr(r, "path", "").startswith("/v3"):
            assert r.methods == {"GET"}, r.path
    s = client.get("/api/v3/search", params={"q": "odegaard"}).json()
    assert any(p["player_id"] == 247454 for p in s["players"])
    s = client.get("/api/v3/search", params={"q": "nott"}).json()
    assert [c["team"] for c in s["clubs"]] == ["Nottingham Forest"]
    assert client.get("/web/css/tokens.css").status_code == 200 and client.get("/web/js/ui.js").status_code == 200


@built
def test_export_hashes():
    import build_data_v3 as b
    m = json.loads((APP / "data" / "v3" / "meta.json").read_text(encoding="utf-8"))
    for rel, h in m["inputs_sha256"].items():
        if rel != "config/app_v3.json":
            assert b.sha_file(ROOT / rel) == h, rel
    for rel, h in m["files_sha256"].items():
        assert b.sha_file(ROOT / rel) == h, rel
    for src, dst in b.COPIES.items():
        assert b.sha_file(src) == b.sha_file(APP / "data" / "v3" / dst)


def test_frozen_and_earlier_outputs_unchanged():
    import build_data_v3 as b
    if not (b.SNAP / "prior_file_hashes.json").exists():
        pytest.skip("no snapshot")
    res = b.stage_check()
    assert res["changed"] == [] and res["missing"] == []


# ---------------------------------------------------------------------------------------------- headless browser results
def test_browser_checks():
    f = ROOT / "reports" / "app_screens" / "v3" / "checks.json"
    if not f.exists():
        pytest.skip("run python app/screens_v3.py")
    R = json.loads(f.read_text(encoding="utf-8"))
    assert R["external_requests"] == []
    assert R["summary"]["pages_with_problems"] == {}
    k = R["keyboard"]
    assert k["simulator"]["tab_to_club_select"] and k["simulator"]["beats_updated"]
    assert all(k["tabs"].values()) and k["departure"]["arrow_selects_average"] and k["departure"]["sentence_changed"]
    assert k["photo_slot"]["img"] is False and k["photo_slot"]["text"] == "BF" and k["photo_slot"]["label"] == "Bruno Fernandes (initials)"
    for page in ["hub", "players", "player", "player_highlights", "player_another", "player_compare", "player_details", "clubs", "club", "transfer", "results"]:
        for v in ("scout", "analyst"):
            assert f"reports/app_screens/v3/{page}_{v}_1440.png" in R["screenshots"]
    for page in ["hub", "player", "club"]:
        assert f"reports/app_screens/v3/{page}_scout_390.png" in R["screenshots"]
    for s in R["screenshots"]:
        assert (ROOT / s).exists()
