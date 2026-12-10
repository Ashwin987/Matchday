"""Technical report and homepage: every number matches its source (provenance check); no unresolved {{ }} / None; every figure and
table referenced; references only from the given list; no external requests; the print view has no dark backgrounds; served at
/report; the homepage stories follow their Analyst numbers (Scout-vs-Analyst consistency)."""
import importlib.metadata as md
import json
import math
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "report"))
sys.path.insert(0, str(ROOT / "app"))
sys.path.insert(0, str(ROOT / "src"))
OUT = ROOT / "reports" / "technical_report"
built = pytest.mark.skipif(not (OUT / "provenance.json").exists(), reason="report not built (python src/report/build_report.py)")


@pytest.fixture(scope="module")
def prov():
    return json.loads((OUT / "provenance.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def html():
    return (OUT / "technical_report.html").read_text(encoding="utf-8")


def body(h):
    return h[h.index('<main id="main">'):h.index("</main>")]


# ---------------------------------------------------------------------------------------------- provenance
@built
def test_every_number_matches_its_source(prov):
    import hashlib
    from core import agg_value, fmt_value, get_field, load_any
    cache, vals, bad = {}, {}, []

    def load(rel):
        if rel not in cache:
            cache[rel] = load_any(ROOT / rel)
        return cache[rel]
    log = subprocess.run(["git", "log", "--reverse", "--format=%h|%ad|%s", "--date=short"], capture_output=True, text=True, encoding="utf-8", cwd=ROOT).stdout.splitlines()
    for n in prov["numbers"]:
        k = n["kind"]
        if k == "read":
            field = n["field"].split(" (x ")[0]
            v = get_field(load(n["src"]), field)
            if n["scale"] != 1.0:
                v = float(v) * n["scale"]
            if n["fmt"] not in ("s", "sha12") and isinstance(v, str):
                v = float(v.replace(",", ""))
        elif k == "regex":
            m = re.search(n["pattern"], str(get_field(load(n["src"]), n["field0"])))
            v = m.group(n["group"]).replace(",", "")
            v = v if n["fmt"] == "s" else float(v)
        elif k == "agg":
            v = agg_value(load(n["src"]), n["col"], n["func"], n["where"], n["path"])
        elif k == "sha":
            v = hashlib.sha256((ROOT / n["src"]).read_bytes()).hexdigest()
        elif k == "derived":
            env = {name: (vals[x] if isinstance(x, str) and x in vals else x) for name, x in n["inputs"].items()}
            v = eval(n["expr"], {"math": math, "abs": abs, "min": min, "max": max, "len": len, "sum": sum}, env)
        elif k == "git":
            what = n["field"]
            if what.startswith("git rev-parse"):
                assert subprocess.run(["git", "cat-file", "-e", n["value"]], cwd=ROOT).returncode == 0
                v = n["value"]
            elif what.startswith("commit ") or what.startswith("date of commit ") or what.startswith("subject of commit "):
                i = int(what.rsplit(" ", 1)[1])
                parts = log[i].split("|", 2)
                v = parts[0] if what.startswith("commit ") else parts[1] if what.startswith("date") else parts[2]
            elif what.startswith("version of "):
                v = md.version(what.split(" ")[2])
            else:
                v = n["value"]                                       # python / OS / first-commit metadata (checked below where possible)
        else:
            raise AssertionError(k)
        vals[n["id"]] = v
        if fmt_value(v, n["fmt"]) != n["text"]:
            bad.append((n["id"], n["src"], n["field"], n["text"], fmt_value(v, n["fmt"])))
    assert not bad, bad[:10]
    assert len(prov["numbers"]) > 500


@built
def test_numbers_rendered_with_their_source(prov, html):
    b = body(html)
    spans = dict(re.findall(r'<span class="num" data-prov="(N\d+)"[^>]*>([^<]*)</span>', b))
    import html as H
    unesc = H.unescape
    for n in prov["numbers"]:
        if n["id"] in spans:
            assert unesc(spans[n["id"]]) == n["text"], n["id"]
    # every provenance id is used somewhere (body text, tables) and listed in the full provenance file (Appendix G is a summary)
    assert set(spans) <= {n["id"] for n in prov["numbers"]}
    assert len(spans) > 0.8 * len(prov["numbers"])
    import csv
    with open(OUT / "provenance_full.csv", encoding="utf-8-sig", newline="") as fh:
        full = {r["id"]: r for r in csv.DictReader(fh)}
    assert 'id="app-g"' in html and set(full) == {n["id"] for n in prov["numbers"]}
    assert all(full[n["id"]]["text"] == n["text"] and full[n["id"]]["source"] == n["src"] for n in prov["numbers"])
    g = b[b.index('id="app-g"'):]
    assert "provenance_full.csv" in g and g.count("<tr>") < 40          # compact: one row per chapter, not one per number


@built
def test_no_unresolved_tokens_none_or_bare_numbers(html):
    b = re.sub(r"<math.*?</math>", "", body(html), flags=re.S)
    text = re.sub(r"<[^>]+>", " ", b)
    assert "{{" not in text and "}}" not in text and "\x02" not in text
    assert not re.search(r"(?<![\w-])(None|nan|NaN)(?![\w-])", text)
    import build_report as br
    from core import Doc, Prov
    import content1
    import content2
    import content3
    P = Prov()
    doc = Doc(P)
    doc.refs = dict(content1.REFS)
    meta = {**br.META, "date": "x", "commit": "x"}
    for f in (lambda: content1.front(doc, P, meta), lambda: content1.abstract(doc, P), lambda: content1.ch1(doc, P), lambda: content1.ch2(doc, P),
              lambda: content1.ch3(doc, P), lambda: content1.ch4(doc, P), lambda: content2.ch5(doc, P), lambda: content2.ch6(doc, P),
              lambda: content2.ch7(doc, P), lambda: content2.ch8(doc, P), lambda: content2.ch9(doc, P), lambda: content3.ch10(doc, P),
              lambda: content3.ch11(doc, P)):
        f()
    assert br.lint(doc, P) == []


@built
def test_every_figure_and_table_is_referenced(html, prov):
    b = body(html)
    figs = re.findall(r'<figure id="([\w-]+)"', b)
    tabs = re.findall(r'<div class="tw" id="([\w-]+)"', b)
    refs = set(re.findall(r'<a class="xref" href="#([\w-]+)"', b))
    assert len(figs) >= 20 and len(figs) == prov["stats"]["figures"]
    assert [f for f in figs if f not in refs] == [] and [t for t in tabs if t not in refs] == []
    caps = re.findall(r"<figcaption><b>Figure (\d+)\.</b>", b)
    assert [int(c) for c in caps] == list(range(1, len(caps) + 1))
    assert all("Data:" in c for c in re.findall(r"<figcaption>(.*?)</figcaption>", b))


@built
def test_references_only_from_the_given_list(html, prov):
    allowed = {"decroos2019", "fernandez2021", "singh2018", "dixon1997", "koopman2015", "kalman1960", "pelechrinis2018", "andorra2024", "yurko2019",
               "altman", "guo2017", "efron1979", "staiger1997", "nosek2018", "spearman1910", "brown1910", "pedregosa2011", "seabold2010",
               "robberechts2020", "dinsdale2022"}                                   # v3.2 (Part E): references given by the user
    ids = set(re.findall(r'<li id="ref-([\w]+)">', html))
    assert ids <= allowed and ids == set(prov["stats"]["references"])
    for k in re.findall(r'href="#ref-(\w+)"', html):
        assert k in ids


@built
def test_structure_abstract_and_placeholders(html, prov):
    b = body(html)
    ab = re.sub(r"<[^>]+>", "", re.search(r'<p class="abstract">(.*?)</p>', b, re.S).group(1))
    assert 250 <= len(ab.split()) <= 300
    assert "pl-2024-27-v1" in html
    for x in ("[Describe the tools and assistance used, including AI coding assistants]", "Tools and assistance"):   # v5: removed
        assert x not in html, x
    front = re.search(r'<section class="titlepage" id="front">(.*?)</section>', b, re.S).group(1)
    assert "<h1>Technical Report</h1>" in front and "Ashwin Ramaseshan" in front
    assert "Matchday: Player Value and System Fit in the Premier League" in front and 'href="mailto:ashwin.ramases@gmail.com"' in front   # v5
    for x in ("[AFFILIATION]", "Date:", "Data version", "Repository commit", "read programmatically"):
        assert x not in front, x
    ch = prov["stats"]["chapters"]
    for t in ("Introduction", "Related work", "Data", "General methodology", "Action models", "Team context", "Player measurement", "System fit",
              "Value to the club", "Discussion", "Conclusion and future work"):
        assert t in ch
    for v in ("SUCCESS", "FAILURE", "NOT TESTABLE", "EXPLORATORY", "DESCRIPTIVE"):
        assert v in b
    assert prov["stats"]["equations"] >= 8 and "<math" in b and (ROOT / "docs" / "technical_report.md").exists()
    if (OUT / "technical_report.pdf").exists():
        assert (OUT / "technical_report.pdf").read_bytes()[:5] == b"%PDF-"


@built
def test_self_contained_and_print_view(html):
    assert not re.search(r"<(?:script|link|img)[^>]+(?:src|href)=[\"']https?://", html)
    body = re.sub(r'<ol class="refs">.*?</ol>', "", html, flags=re.S)             # v3.2: DOIs are printed (not loaded) in the reference list
    for u in ("https://www.linkedin.com/in/ashwin-ramaseshan-a63188201/", "https://sports-analytics-site-wine.vercel.app/"):   # v4.2 author links
        body, html = body.replace(f'<a href="{u}" target="_blank" rel="noopener noreferrer">', "<a>"), html.replace(f'<a href="{u}" target="_blank" rel="noopener noreferrer">', "<a>")
    assert not re.search(r"https?://(?!www\.w3\.org/1998/Math/MathML)", body)
    assert not re.search(r'(?:src|href)="https?://', html)
    assert "@import" not in html and "@font-face" not in html
    assert all(s.startswith("data:") for s in re.findall(r'<img[^>]+src="([^"]+)"', html))
    pr = re.search(r"@media print\{(.*?)\n\}", html, re.S).group(1)
    assert "--paper:#fff" in pr and "background:#fff!important" in pr and "break-before:page" in pr


@built
def test_report_served_at_report():
    from fastapi.testclient import TestClient
    import server
    c = TestClient(server.app)
    r = c.get("/report")
    assert r.status_code == 200 and r.content == (OUT / "technical_report.html").read_bytes()
    assert c.get("/hub").status_code == 200 and c.get("/").status_code == 200


# ---------------------------------------------------------------------------------------------- homepage stories (Scout vs Analyst)
@pytest.mark.skipif(not (ROOT / "app" / "data" / "v3" / "meta.json").exists(), reason="v3 data not exported")
def test_homepage_stories_follow_their_numbers():
    from fastapi.testclient import TestClient
    import server
    c = TestClient(server.app)
    H = c.get("/api/v3/home").json()
    n1 = lambda x: f"{x:.1f}"  # noqa: E731
    s1, s2, s3 = H["stories"]
    a = s1["analyst"]
    assert f"worth {n1(a['PAR'])} points" in s1["scout"].lower() and f"likely between {n1(a['PAR_lo'])} and {n1(a['PAR_hi'])}" in s1["scout"]
    import pandas as pd                                            # v3.1: story 1 is the risk-vs-reward pick (config/position_relevance.json)
    SP = json.loads((ROOT / "app" / "data" / "positions_v31" / "story_picks.json").read_text(encoding="utf-8"))["risk_reward"]
    assert a["player_id"] == SP["player_id"] and SP["group"] not in ("CB", "GK")
    P = pd.read_parquet(ROOT / "app" / "data" / "par_v2" / "par_v2.parquet")
    top = P[P.season == "2025-26"].sort_values("PAR", ascending=False).iloc[0]
    assert H["hero"]["top_player"] == top.player_id
    m = json.loads((ROOT / "app" / "data" / "models.json").read_text(encoding="utf-8"))
    vs = [x["verdict"] for x in m["models"] if x["id"] in ("sf_v1", "movers", "sf_v2_iv", "sf_v2_es")]
    words = {"FAILURE": "Not proven", "NOT TESTABLE": "Couldn't test", "SUCCESS": "Proven", "EXPLORATORY": "Early sign"}
    for v in set(vs):
        assert f"{vs.count(v)} {words[v]}" in s2["scout"]
    assert f"{len(vs)} pre-registered designs" in s2["scout"] and "SUCCESS" not in vs
    D = pd.read_parquet(ROOT / "app" / "data" / "par_v2" / "diamonds_2025_26_v2.parquet")
    import v3
    D = D[D.diamond].sort_values("rank_overall")
    top3 = D[[v3.gem_ok(int(p), t) for p, t in zip(D.player_id, D.team)]].head(3)   # v3.3: no player now at a big-six club (current club)
    assert [x["name"] for x in s3["analyst"]["top3"]] == top3.player_name.tolist() and all(n in s3["scout"] for n in top3.player_name)
    r = s3["analyst"]["retro"]
    if r["difference"] > 0 and r["ci95"][0] <= 0:
        assert "early sign, not proven" in s3["scout"]
    assert H["verdicts"] == ["Proven", "Not proven", "Couldn't test", "Early sign"]
    assert [t["label"] for t in H["try"]] == ["Bruno Fernandes", "Arsenal", "Adam Wharton"]


def test_homepage_assets_local_and_reduced_motion():
    js = (ROOT / "app" / "web" / "js" / "pages" / "home.js").read_text(encoding="utf-8")
    css = (ROOT / "app" / "web" / "css" / "matchday.css").read_text(encoding="utf-8")
    assert "KNOW WHAT A PLAYER IS " in js and "REALLY WORTH." in js and "Start scouting" in js and "Ready to scout?" in js
    ui = (ROOT / "app" / "web" / "js" / "ui.js").read_text(encoding="utf-8")
    assert "h(\"p\", {}, SOURCE_FOOTER)" in js and "Data: match event data from WhoScored (Opta)." in ui and "View technical report" in js   # v5
    assert "[DATA SOURCE & LICENCE]" not in js
    for t in ("Methods", "Results", "Technical report"):
        assert t in js
    assert ".home-title" in css and "var(--gold)" in css and "transition: transform var(--dur)" in css
    tok = (ROOT / "app" / "web" / "css" / "tokens.css").read_text(encoding="utf-8")
    assert "prefers-reduced-motion: reduce" in tok and "--dur: 0s" in tok
    idx = (ROOT / "app" / "web" / "index.html").read_text(encoding="utf-8")
    assert 'href="/report">Technical report<' in idx and 'href="/hub" data-mode="hub"' in idx


def test_browser_checks_home_and_report():
    f = ROOT / "reports" / "app_screens" / "v3" / "checks_home_report.json"
    if not f.exists():
        pytest.skip("run python app/screens_home_report.py")
    R = json.loads(f.read_text(encoding="utf-8"))
    assert R["external_requests"] == [] and R["summary"]["pages_with_problems"] == {}
    keys = set(R["pages"])
    for w in (1440, 390):
        for v in ("scout", "analyst"):
            assert f"home|{v}|{w}" in keys and f"hub|{v}|{w}" in keys
        for t in ("paper", "dark"):
            assert f"report|{t}|{w}" in keys and R["pages"][f"report|{t}|{w}"]["theme"] == t
    assert R["print"]["body_bg"] == "rgb(255, 255, 255)" and R["print"]["dark_elements"] == 0 and R["print"]["toc_display"] == "none"
    assert R["print"]["chapter_break"] == "page" and R["print"]["pages"] > 20
    assert R["keyboard"]["home_tabs"]["selected"] == R["keyboard"]["home_tabs"]["focus"] == "tab-system"
    assert R["keyboard"]["home_search"]["hash"].startswith("#/player/247454") and R["keyboard"]["report_theme_toggle"] == "dark"
    for s in R["screenshots"]:
        assert (ROOT / s).exists()
    names = {Path(s).name for s in R["screenshots"]}
    assert {"home_scout_1440.png", "home_analyst_1440.png", "home_scout_390.png", "home_analyst_390.png", "report_paper_1440.png",
            "report_dark_1440.png", "report_paper_390.png", "report_dark_390.png", "report_print_preview.png"} <= names
