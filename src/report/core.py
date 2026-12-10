"""Report engine: every number is read from a saved file through Prov.v() (or derived from such numbers through Prov.d()), and its
source is recorded, so the provenance table (Appendix G) and the provenance check can re-read and re-format each one.

Blocks -> three renderers: self-contained HTML (inline CSS, base64 figures, MathML), Markdown and PDF (reportlab, if installed).
Cross-references: [[fig:id]], [[tab:id]], [[eq:id]], [[sec:id]]; citations: [@key] or [@key1; @key2].
"""
import base64
import csv
import hashlib
import html
import io
import json
import math
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
TOK = re.compile("\x02(N\\d+)\x03")


# ---------------------------------------------------------------------------------------------- provenance
class Num:
    def __init__(self, pid, value, text, src, field):
        self.id, self.value, self.text, self.src, self.field = pid, value, text, src, field

    def __format__(self, spec):
        return f"\x02{self.id}\x03"

    def __str__(self):
        return f"\x02{self.id}\x03"


def fmt_value(v, fmt):
    if fmt == "s":
        return str(v)
    if fmt == "pct0":                                             # a fraction shown as a whole percentage
        return f"{float(v) * 100:.0f}%"
    if fmt == "pct1":
        return f"{float(v) * 100:.1f}%"
    if fmt == "sign1":
        return f"{float(v):+.1f}"
    if fmt == "sign2":
        return f"{float(v):+.2f}"
    if fmt == "sign3":
        return f"{float(v):+.3f}"
    if fmt == "sign4":
        return f"{float(v):+.4f}"
    if fmt == "int":
        return f"{int(round(float(v))):,}"
    if fmt == "sha12":
        return str(v)[:12]
    if fmt.endswith("d"):
        return format(int(round(float(v))), fmt)
    if isinstance(v, bool) or str(v) in ("True", "False"):
        return str(v)
    s = format(float(v), fmt)
    return "0" + s[2:] if s.startswith("-0") and float(s.replace(",", "")) == 0 else s


def load_any(path: Path):
    p = path
    if p.suffix == ".json":
        return json.loads(p.read_text(encoding="utf-8"))
    if p.suffix == ".csv":
        return pd.read_csv(p, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    if p.suffix == ".parquet":
        return pd.read_parquet(p)
    if p.suffix == ".txt":                                       # "key: value" lines (data_version.txt)
        out = {}
        for line in p.read_text(encoding="utf-8").splitlines():
            if ":" in line and not line.startswith("#") and not line.startswith(" "):
                k, v = line.split(":", 1)
                out[k.strip()] = v.strip()
        # indented sub-lines "  2024-25: 380 / 0 / 0" become key "parent/2024-25"
        parent = None
        for line in p.read_text(encoding="utf-8").splitlines():
            if line and not line.startswith(" ") and line.endswith(":"):
                parent = line[:-1].strip()
            elif line.startswith("  ") and parent and ":" in line:
                k, v = line.strip().split(":", 1)
                out[f"{parent}/{k.strip()}"] = v.strip()
        return out
    return p.read_text(encoding="utf-8")


def get_field(obj, field: str):
    """JSON: 'a/b/0/c' (list indices as integers). CSV / parquet: 'col@k1=v1&k2=v2' (one row) or 'col@#3' (row index)."""
    if isinstance(obj, pd.DataFrame):
        col, _, sel = field.partition("@")
        d = obj
        if sel.startswith("#"):
            return d.iloc[int(sel[1:])][col]
        for cond in filter(None, sel.split("&")):
            k, v = cond.split("=", 1)
            d = d[d[k].astype(str) == v]
        if len(d) != 1:
            raise KeyError(f"{field}: {len(d)} rows")
        return d.iloc[0][col]
    if isinstance(obj, dict) and field in obj:                   # whole-key match first (keys may contain "/")
        return obj[field]
    cur = obj
    parts = field.split("/")
    i = 0
    while i < len(parts):
        if isinstance(cur, list):
            cur = cur[int(parts[i])]
            i += 1
            continue
        j = i
        key = parts[i]
        while key not in cur and j + 1 < len(parts):               # keys may contain "/" (e.g. "DM/CM"): join greedily
            j += 1
            key = key + "/" + parts[j]
        cur = cur[key]
        i = j + 1
    return cur


def agg_value(obj, col, func, where="", path=None):
    if path is not None:
        obj = pd.DataFrame(get_field(obj, path)) if path else pd.DataFrame(obj)
    d = obj
    if where.startswith("q:"):                                     # pandas query on numeric-converted columns
        d = d.copy()
        for c in d.columns:
            conv = pd.to_numeric(d[c], errors="coerce")
            if conv.notna().all():
                d[c] = conv
        d = d.query(where[2:])
        where = ""
    for cond in filter(None, where.split("&")):
        if "!=" in cond:
            k, v = cond.split("!=", 1)
            d = d[d[k].astype(str) != v]
        else:
            k, v = cond.split("=", 1)
            d = d[d[k].astype(str) == v]
    if func in ("count", "len"):
        return int(len(d))
    x = pd.to_numeric(d[col], errors="coerce").dropna()
    return float({"mean": x.mean, "std": lambda: x.std(ddof=1), "min": x.min, "max": x.max, "sum": x.sum, "var": lambda: x.var(ddof=1)}[func]())


class Prov:
    def __init__(self):
        self.items: list[Num] = []
        self.cache = {}
        self.derived = {}

    def load(self, rel):
        if rel not in self.cache:
            self.cache[rel] = load_any(ROOT / rel)
        return self.cache[rel]

    def raw(self, rel, field):
        return get_field(self.load(rel), field)

    def v(self, rel, field, fmt=".3f", scale=1.0):
        val = self.raw(rel, field)
        if scale != 1.0:
            val = float(val) * scale
        if fmt not in ("s", "sha12") and isinstance(val, str):
            val = float(val.replace(",", ""))
        n = Num(f"N{len(self.items) + 1}", val, fmt_value(val, fmt), rel, field + (f" (x {scale:g})" if scale != 1.0 else ""))
        n.fmt, n.scale, n.kind = fmt, scale, "read"
        self.items.append(n)
        return n

    def d(self, expr: str, inputs: dict, fmt=".3f", note=""):
        """A number derived from read numbers: expr is evaluated on the inputs' raw values (recorded and re-evaluated by the check)."""
        env = {k: (x.value if isinstance(x, Num) else x) for k, x in inputs.items()}
        val = eval(expr, {"math": math, "abs": abs, "min": min, "max": max, "len": len, "sum": sum}, env)
        src = "; ".join(f"{k}={x.id}" for k, x in inputs.items() if isinstance(x, Num))
        n = Num(f"N{len(self.items) + 1}", val, fmt_value(val, fmt), "derived", f"{expr} [{src}]" + (f" ({note})" if note else ""))
        n.fmt, n.scale, n.kind, n.expr, n.inputs = fmt, 1.0, "derived", expr, {k: (x.id if isinstance(x, Num) else x) for k, x in inputs.items()}
        self.items.append(n)
        return n

    def sha(self, rel, fmt="sha12"):
        """sha256 of a file (computed at build time; the check recomputes it)."""
        h = hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()
        n = Num(f"N{len(self.items) + 1}", h, fmt_value(h, fmt), rel, "sha256(file)")
        n.fmt, n.scale, n.kind = fmt, 1.0, "sha"
        self.items.append(n)
        return n

    def rx(self, rel, field, pattern, group=1, fmt="int"):
        """A number extracted by a regular expression from a text field of a saved file (e.g. a QA note)."""
        s = str(self.raw(rel, field))
        m = re.search(pattern, s)
        if not m:
            raise KeyError(f"{rel}:{field}: /{pattern}/ not found")
        val = m.group(group).replace(",", "")
        val = val if fmt == "s" else float(val)
        n = Num(f"N{len(self.items) + 1}", val, fmt_value(val, fmt), rel, f"{field} ~ /{pattern}/ group {group}")
        n.fmt, n.scale, n.kind, n.pattern, n.group, n.field0 = fmt, 1.0, "regex", pattern, group, field
        self.items.append(n)
        return n

    def agg(self, rel, col, func, where="", fmt=".3f", path=None):
        """An aggregate over rows of a saved table (csv/parquet, or a JSON list at `path`): func in count/mean/std/min/max/sum/len."""
        val = agg_value(self.load(rel), col, func, where, path)
        n = Num(f"N{len(self.items) + 1}", val, fmt_value(val, fmt), rel, f"{func}({col or 'rows'}){' where ' + where if where else ''}{' in ' + path if path else ''}")
        n.fmt, n.scale, n.kind, n.col, n.func, n.where, n.path = fmt, 1.0, "agg", col, func, where, path
        self.items.append(n)
        return n

    def git(self, what, value, fmt="s"):
        n = Num(f"N{len(self.items) + 1}", value, fmt_value(value, fmt), "git", what)
        n.fmt, n.scale, n.kind = fmt, 1.0, "git"
        self.items.append(n)
        return n

    def by_id(self):
        return {n.id: n for n in self.items}


# ---------------------------------------------------------------------------------------------- document model
class Doc:
    def __init__(self, prov: Prov):
        self.P = prov
        self.blocks = []
        self.refs = {}                                          # bibliography key -> entry dict
        self.labels = {}                                        # "fig:x" -> "Figure 3"

    def add(self, **b):
        self.blocks.append(b)

    def ch(self, title, sid=None, appendix=False):
        self.add(t="h1", text=title, id=sid, appendix=appendix)

    def sec(self, title, sid=None):
        self.add(t="h2", text=title, id=sid)

    def sub(self, title, sid=None):
        self.add(t="h3", text=title, id=sid)

    def p(self, text):
        self.add(t="p", text=text)

    def ul(self, items):
        self.add(t="ul", items=items)

    def table(self, tid, caption, head, rows, note=None, widths=None):
        self.add(t="table", id=tid, caption=caption, head=head, rows=rows, note=note, widths=widths)

    def fig(self, fid, file, caption):
        self.add(t="fig", id=fid, file=file, caption=caption)

    def eq(self, eid, mathml, tex, plain):
        self.add(t="eq", id=eid, mathml=mathml, tex=tex, plain=plain)

    # numbering: chapters (1..), appendices (A..), figures/tables/equations sequential
    def number(self):
        ch, sec, sub, app = 0, 0, 0, 0
        nf = nt = ne = 0
        for b in self.blocks:
            if b["t"] == "h1":
                if b.get("appendix"):
                    app += 1
                    b["num"] = chr(64 + app)
                    b["label"] = f"Appendix {b['num']}"
                elif b.get("id") in ("front", "abstract", "references"):
                    b["num"] = None
                    b["label"] = b["text"]
                else:
                    ch += 1
                    b["num"] = str(ch)
                    b["label"] = f"Chapter {ch}"
                sec = sub = 0
                cur = b["num"]
                if not b.get("id"):
                    b["id"] = f"ch-{b['num']}" if b["num"] else re.sub(r"\W+", "-", b["text"].lower())
            elif b["t"] == "h2":
                sec += 1
                sub = 0
                b["num"] = f"{cur}.{sec}" if cur else None
                b["label"] = f"Section {b['num']}"
            elif b["t"] == "h3":
                sub += 1
                b["num"] = f"{cur}.{sec}.{sub}" if cur else None
                b["label"] = f"Section {b['num']}"
            elif b["t"] == "fig":
                nf += 1
                b["num"] = nf
                b["label"] = f"Figure {nf}"
            elif b["t"] == "table":
                nt += 1
                b["num"] = nt
                b["label"] = f"Table {nt}"
            elif b["t"] == "eq":
                ne += 1
                b["num"] = ne
                b["label"] = f"Equation {ne}"
            if b.get("id"):
                key = {"fig": "fig", "table": "tab", "eq": "eq"}.get(b["t"], "sec")
                self.labels[f"{key}:{b['id']}"] = (b["label"], b["id"])
            if b["t"] in ("h2", "h3") and not b.get("id"):
                b["id"] = "s-" + b["num"].replace(".", "-") if b["num"] else None
        self.nf, self.nt, self.ne = nf, nt, ne

    def cited_keys(self):
        keys = []
        for t in self.all_text():
            for m in re.finditer(r"\[@([^\]]+)\]", t):
                for k in m.group(1).split(";"):
                    k = k.strip().lstrip("@")
                    if k not in keys:
                        keys.append(k)
        return keys

    def all_text(self):
        for b in self.blocks:
            if b["t"] in ("p", "h1", "h2", "h3"):
                yield b["text"]
            elif b["t"] == "ul":
                yield from b["items"]
            elif b["t"] in ("table", "fig"):
                yield b["caption"]
                if b.get("note"):
                    yield b["note"]

    def referenced(self):
        out = set()
        for t in self.all_text():
            out |= set(re.findall(r"\[\[((?:fig|tab|eq|sec):[\w-]+)\]\]", t))
        return out


# ---------------------------------------------------------------------------------------------- inline rendering
def cite_text(doc, keys, mode):
    parts = []
    for k in keys:
        r = doc.refs[k]
        lab = f"{r['short']}, {r['year']}"
        parts.append(f'<a href="#ref-{k}">{html.escape(lab)}</a>' if mode == "html" else lab)
    return "(" + "; ".join(parts) + ")"


def cite_narrative(doc, key, mode):
    r = doc.refs[key]
    lab = f"{r['short']} ({r['year']})"
    return f'<a href="#ref-{key}">{html.escape(lab)}</a>' if mode == "html" else lab


def inline(doc, text, mode):
    """Resolve numbers, cross-references, citations and light markup (**bold**, *italic*, `code`)."""
    P = doc.P.by_id()
    if mode == "html":
        t = html.escape(text, quote=False)
    else:
        t = text

    def num(m):
        n = P[m.group(1)]
        if mode == "html":
            return f'<span class="num" data-prov="{n.id}" title="{html.escape(n.src)}: {html.escape(n.field)}">{html.escape(n.text)}</span>'
        return n.text
    t = TOK.sub(num, t)

    def ref(m):
        key = m.group(1)
        if key not in doc.labels:
            raise KeyError(f"unresolved reference {key}")
        lab, bid = doc.labels[key]
        return f'<a class="xref" href="#{bid}">{lab}</a>' if mode == "html" else lab
    t = re.sub(r"\[\[((?:fig|tab|eq|sec):[\w-]+)\]\]", ref, t)
    t = re.sub(r"\[@@([^\]]+)\]", lambda m: cite_narrative(doc, m.group(1).strip(), mode), t)      # v3.2: narrative "Author (year)"
    t = re.sub(r"\[@([^\]]+)\]", lambda m: cite_text(doc, [k.strip().lstrip("@") for k in m.group(1).split(";")], mode), t)
    if mode == "html":
        t = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", t)
        t = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", r"<em>\1</em>", t)
        t = re.sub(r"`([^`]+)`", r"<code>\1</code>", t)
    elif mode == "pdf":
        t = html.escape(t, quote=False)
        t = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", t)
        t = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", r"<i>\1</i>", t)
        t = re.sub(r"`([^`]+)`", r'<font face="Courier">\1</font>', t)
    return t


# ---------------------------------------------------------------------------------------------- figures
def figure_bytes(rel, max_w=1400):
    from PIL import Image
    im = Image.open(ROOT / rel)
    if im.mode not in ("RGB", "RGBA"):
        im = im.convert("RGBA")
    if im.width > max_w:
        im = im.resize((max_w, round(im.height * max_w / im.width)), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="PNG", optimize=True)
    return buf.getvalue(), im.size


# ---------------------------------------------------------------------------------------------- HTML
CSS = r"""
:root{--paper:#fbfaf7;--ink:#1b1b1f;--muted:#55565e;--rule:#d9d6cf;--accent:#8a5a00;--link:#1f4e9c;--code:#f1efe9;--toc:#f4f2ec;--hl:#fff6dd}
:root[data-theme=dark]{--paper:#0B1020;--ink:#F2F5FA;--muted:#9AA6C2;--rule:#263457;--accent:#F5B83D;--link:#8FB4FF;--code:#17213F;--toc:#111933;--hl:#1F2B4F}
*{box-sizing:border-box}html{scroll-behavior:smooth}
body{margin:0;background:var(--paper);color:var(--ink);font:17px/1.62 Georgia,"Times New Roman",serif;font-variant-numeric:lining-nums}
a{color:var(--link)}code{font:14px Consolas,ui-monospace,monospace;background:var(--code);padding:1px 4px;border-radius:3px}
.bar{position:sticky;top:0;z-index:5;display:flex;gap:10px;align-items:center;justify-content:space-between;padding:8px 18px;background:var(--toc);border-bottom:1px solid var(--rule);font:14px "Segoe UI",system-ui,sans-serif}
.bar .t{font-weight:600}.bar button,.bar a.b{font:inherit;border:1px solid var(--rule);background:var(--paper);color:var(--ink);border-radius:6px;padding:5px 11px;cursor:pointer;text-decoration:none}
.wrap{display:grid;grid-template-columns:290px minmax(0,1fr);max-width:1320px;margin:0 auto}
nav.toc{position:sticky;top:44px;align-self:start;max-height:calc(100vh - 44px);overflow:auto;padding:18px 14px 30px 18px;border-right:1px solid var(--rule);font:13.5px/1.45 "Segoe UI",system-ui,sans-serif;background:var(--toc)}
nav.toc ol{list-style:none;margin:0;padding:0}nav.toc li{margin:3px 0}nav.toc li li{margin-left:14px;font-size:12.5px}
nav.toc a{color:var(--ink);text-decoration:none}nav.toc a:hover{color:var(--link);text-decoration:underline}
main{padding:26px 46px 80px;max-width:920px;min-width:0}
h1,h2,h3{font-family:"Segoe UI",system-ui,sans-serif;line-height:1.25}
h1.chapter{font-size:30px;margin:64px 0 14px;padding-top:10px;border-top:3px solid var(--ink)}
h1.chapter .n{color:var(--accent);margin-right:12px}h2{font-size:22px;margin:34px 0 8px}h3{font-size:18px;margin:24px 0 6px}
h2 .n,h3 .n{color:var(--accent);margin-right:8px}
p{margin:10px 0;text-align:justify;hyphens:auto;overflow-wrap:anywhere}li,figcaption,.tcap,.titlepage .meta{overflow-wrap:anywhere}
.titlepage{min-height:72vh;display:flex;flex-direction:column;justify-content:center;border-bottom:1px solid var(--rule);padding-bottom:40px}
.titlepage h1{font-size:40px;margin:0 0 18px}.titlepage .meta{font:15px/1.8 "Segoe UI",system-ui,sans-serif;color:var(--muted)}
.abstract{background:var(--hl);border-left:4px solid var(--accent);padding:12px 18px;margin:18px 0}
figure{margin:24px 0;break-inside:avoid}figure img{width:100%;height:auto;border:1px solid var(--rule);background:#fff}
figcaption,.tcap{font:14px/1.5 "Segoe UI",system-ui,sans-serif;color:var(--muted);margin-top:6px}figcaption b,.tcap b{color:var(--ink)}
.tw{overflow-x:auto;margin:18px 0;break-inside:avoid}
table{border-collapse:collapse;width:100%;font:13.5px/1.4 "Segoe UI",system-ui,sans-serif}
th,td{border-bottom:1px solid var(--rule);padding:5px 8px;text-align:left;vertical-align:top}th{border-bottom:2px solid var(--ink);font-weight:600}
td.r,th.r{text-align:right;font-variant-numeric:tabular-nums}
.tnote{font:12.5px "Segoe UI",system-ui,sans-serif;color:var(--muted)}
.eq{display:grid;grid-template-columns:minmax(0,1fr) auto;gap:8px;align-items:center;margin:16px 0;break-inside:avoid}.eq .no{font:14px "Segoe UI",sans-serif;color:var(--muted)}
math{font-size:19px}.mx{overflow-x:auto;min-width:0;padding:2px 0}
.bar{flex-wrap:wrap}
.num{border-bottom:1px dotted var(--muted)}
.refs li{margin:6px 0;font-size:15px}
.cn{background:#ffe4b3;color:#5a3a00;padding:0 4px;border-radius:3px;font:600 12px "Segoe UI",sans-serif}
.verdict{font:600 12px "Segoe UI",sans-serif;padding:1px 6px;border:1px solid currentColor;border-radius:4px}
@media (max-width:900px){.wrap{grid-template-columns:minmax(0,1fr)}nav.toc{position:static;max-height:none;border-right:0;border-bottom:1px solid var(--rule)}main{padding:18px 16px 60px}p{text-align:left}h1.chapter{font-size:25px}}
@media print{
 @page{size:A4;margin:20mm 18mm 20mm 18mm}
 :root,:root[data-theme=dark]{--paper:#fff;--ink:#000;--muted:#333;--rule:#bbb;--accent:#000;--link:#000;--code:#f2f2f2;--toc:#fff;--hl:#f5f5f5}
 html,body{background:#fff!important;color:#000!important}
 .bar,nav.toc{display:none!important}.wrap{display:block}main{padding:0;max-width:none}
 body{font-size:10.5pt;line-height:1.45}h1.chapter{break-before:page;border-top:none;margin-top:0}
 .titlepage{min-height:auto;break-after:page;border:none}
 figure,table,.eq,.tw{break-inside:avoid}a{color:#000;text-decoration:none}.num{border:none}
 figure img{max-height:190mm;object-fit:contain}
}
.cardlink{font-size:13px;margin:-2px 0 8px}.cardlink a{text-decoration:none}
"""

JS = r"""
(function(){var r=document.documentElement;r.dataset.theme='paper';try{var t=sessionStorage.getItem('report.theme');if(t)r.dataset.theme=t;}catch(e){}
var b=document.getElementById('theme');if(b){b.textContent=r.dataset.theme==='dark'?'Paper theme':'Dark theme';
b.addEventListener('click',function(){var d=r.dataset.theme==='dark'?'paper':'dark';r.dataset.theme=d;b.textContent=d==='dark'?'Paper theme':'Dark theme';try{sessionStorage.setItem('report.theme',d);}catch(e){}});}
var p=document.getElementById('print');if(p)p.addEventListener('click',function(){window.print();});})();
"""


def render_html(doc, meta, pdf_name=None):
    doc.number()
    out = []
    toc = []
    keys = doc.cited_keys()
    for b in doc.blocks:
        t = b["t"]
        if t == "front":
            out.append(b["html"])
        elif t == "h1":
            n = f'<span class="n">{b["num"]}</span>' if b.get("num") else ""
            if b.get("appendix"):
                n = f'<span class="n">Appendix {b["num"]}</span>'
            out.append(f'<h1 class="chapter" id="{b["id"]}">{n}{inline(doc, b["text"], "html")}</h1>')
            toc.append([b, []])
        elif t in ("h2", "h3"):
            n = f'<span class="n">{b["num"]}</span>' if b.get("num") else ""
            out.append(f'<{t} id="{b["id"]}">{n}{inline(doc, b["text"], "html")}</{t}>')
            for lab, href in getattr(doc, "card_links", {}).get(b.get("id"), []):       # v3.2: back to the app's model card
                out.append(f'<p class="cardlink"><a href="{html.escape(href)}">Model card in the app: {html.escape(lab)} →</a></p>')
            if t == "h2" and toc:
                toc[-1][1].append(b)
        elif t == "p":
            cls = ' class="abstract"' if b.get("abstract") else ""
            out.append(f"<p{cls}>{inline(doc, b['text'], 'html')}</p>")
        elif t == "ul":
            out.append("<ul>" + "".join(f"<li>{inline(doc, i, 'html')}</li>" for i in b["items"]) + "</ul>")
        elif t == "table":
            cl = lambda i: ' class="r"' if i else ""  # noqa: E731
            head = "".join(f'<th{cl(i)}>{inline(doc, str(c), "html")}</th>' for i, c in enumerate(b["head"]))
            rows = "".join("<tr>" + "".join(f'<td{cl(i)}>{inline(doc, str(c), "html")}</td>' for i, c in enumerate(r)) + "</tr>" for r in b["rows"])
            note = f'<div class="tnote">{inline(doc, b["note"], "html")}</div>' if b.get("note") else ""
            out.append(f'<div class="tw" id="{b["id"]}"><div class="tcap"><b>Table {b["num"]}.</b> {inline(doc, b["caption"], "html")}</div>'
                       f'<table><thead><tr>{head}</tr></thead><tbody>{rows}</tbody></table>{note}</div>')
        elif t == "fig":
            data, size = figure_bytes(b["file"])
            b["size"] = size
            alt = html.escape(re.sub(r"\[\[.*?\]\]|\[@.*?\]", "", TOK.sub(lambda m: doc.P.by_id()[m.group(1)].text, b["caption"])))
            out.append(f'<figure id="{b["id"]}"><img alt="{alt}" src="data:image/png;base64,{base64.b64encode(data).decode()}">'
                       f'<figcaption><b>Figure {b["num"]}.</b> {inline(doc, b["caption"], "html")}</figcaption></figure>')
        elif t == "eq":
            out.append(f'<div class="eq" id="{b["id"]}"><div class="mx">{b["mathml"]}</div><span class="no">({b["num"]})</span></div>')
        elif t == "refs":
            items = "".join(f'<li id="ref-{k}">{html.escape(doc.refs[k]["full"])}</li>' for k in doc.refs)
            out.append(f'<ol class="refs">{items}</ol>')
        elif t == "html":
            out.append(b["html"])
    tl = "".join(f'<li><a href="#{c["id"]}">{(c["num"] + " ") if c.get("num") and not c.get("appendix") else ("Appendix " + c["num"] + " ") if c.get("appendix") else ""}'
                 f'{html.escape(c["text"])}</a>' + ("<ol>" + "".join(f'<li><a href="#{s["id"]}">{s["num"]} {html.escape(s["text"])}</a></li>' for s in subs) + "</ol>" if subs else "")
                 + "</li>" for c, subs in toc)
    pdf_btn = (f'<a class="b" href="{pdf_name}" download>Download PDF</a>' if pdf_name else "")
    return f"""<!doctype html>
<html lang="en" data-theme="paper">
<head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{html.escape(meta['title'])}</title><link rel="icon" href="data:,"><style>{CSS}</style></head>
<body>
<div class="bar" role="toolbar" aria-label="Report tools"><span class="t">{html.escape(meta['title'])}</span>
<span><a class="b" href="/">Matchday</a> {pdf_btn} <button type="button" id="print">Download / print PDF</button> <button type="button" id="theme" aria-label="Switch theme">Dark theme</button></span></div>
<div class="wrap"><nav class="toc" aria-label="Contents"><strong>Contents</strong><ol>{tl}</ol></nav>
<main id="main">{''.join(out)}</main></div>
<script>{JS}</script>
</body></html>"""


# ---------------------------------------------------------------------------------------------- Markdown
def render_md(doc, meta):
    out = []
    for b in doc.blocks:
        t = b["t"]
        if t == "front":
            out.append(inline(doc, b["md"], "md"))
        elif t == "h1":
            pre = f"Appendix {b['num']}. " if b.get("appendix") else (f"{b['num']} " if b.get("num") else "")
            out.append(f"\n# {pre}{inline(doc, b['text'], 'md')}\n")
        elif t == "h2":
            out.append(f"\n## {(b['num'] + ' ') if b.get('num') else ''}{inline(doc, b['text'], 'md')}\n")
        elif t == "h3":
            out.append(f"\n### {(b['num'] + ' ') if b.get('num') else ''}{inline(doc, b['text'], 'md')}\n")
        elif t == "p":
            out.append(inline(doc, b["text"], "md") + "\n")
        elif t == "ul":
            out.append("\n".join(f"- {inline(doc, i, 'md')}" for i in b["items"]) + "\n")
        elif t == "table":
            cells = lambda r: "| " + " | ".join(inline(doc, str(c), "md").replace("|", "\\|") for c in r) + " |"  # noqa: E731
            out.append(f"\n**Table {b['num']}.** {inline(doc, b['caption'], 'md')}\n\n" + cells(b["head"]) + "\n|" + "---|" * len(b["head"]) + "\n"
                       + "\n".join(cells(r) for r in b["rows"]) + ("\n\n" + inline(doc, b["note"], "md") if b.get("note") else "") + "\n")
        elif t == "fig":
            out.append(f"\n![Figure {b['num']}](../reports/visuals/{b['file'].split('reports/visuals/', 1)[-1]})\n\n**Figure {b['num']}.** {inline(doc, b['caption'], 'md')}\n")
        elif t == "eq":
            out.append(f"\n$$ {b['tex']} \\qquad ({b['num']}) $$\n")
        elif t == "refs":
            out.append("\n".join(f"{i + 1}. {doc.refs[k]['full']}" for i, k in enumerate(doc.refs)) + "\n")
        elif t == "html":
            out.append(b.get("md", ""))
    return "\n".join(out)


# ---------------------------------------------------------------------------------------------- PDF (reportlab)
def render_pdf(doc, meta, path):
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_JUSTIFY
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import mm
    from reportlab.platypus import (Image, KeepTogether, LongTable, PageBreak, Paragraph, SimpleDocTemplate, Spacer, TableStyle)
    from reportlab.platypus.tableofcontents import TableOfContents
    ss = getSampleStyleSheet()
    nbm = [0]

    def plain(x):                                                  # heading text without markup (bookmarks and contents)
        return html.unescape(re.sub(r"<[^>]+>", "", x)).strip()

    def heading(text, style, level):
        """A heading paragraph that becomes a PDF bookmark (outline entry) and a linked contents entry."""
        nbm[0] += 1
        para = Paragraph(text, style)
        para._bm = (level, plain(text), f"bm{nbm[0]}")
        return para

    def pagebreak():                                               # never two page breaks in a row (no blank pages)
        if story and not isinstance(story[-1], PageBreak):
            story.append(PageBreak())
    body = ParagraphStyle("b", parent=ss["BodyText"], fontName="Times-Roman", fontSize=10.2, leading=13.6, alignment=TA_JUSTIFY, spaceAfter=5)
    h1 = ParagraphStyle("h1", parent=ss["Heading1"], fontName="Helvetica-Bold", fontSize=17, spaceBefore=4, spaceAfter=10)
    h2 = ParagraphStyle("h2", parent=ss["Heading2"], fontName="Helvetica-Bold", fontSize=12.5, spaceBefore=10, spaceAfter=4)
    h3 = ParagraphStyle("h3", parent=ss["Heading3"], fontName="Helvetica-Bold", fontSize=11, spaceBefore=8, spaceAfter=3)
    cap = ParagraphStyle("cap", parent=body, fontName="Helvetica", fontSize=8.6, leading=11, alignment=0, textColor=colors.HexColor("#333333"))
    cell = ParagraphStyle("cell", parent=body, fontName="Helvetica", fontSize=7.4, leading=9, alignment=0, spaceAfter=0)
    eqs = ParagraphStyle("eq", parent=body, fontName="Courier", fontSize=8.8, leading=11, alignment=0, leftIndent=12)
    W = A4[0] - 36 * mm
    story = []
    toc = TableOfContents(dotsMinLevel=0)
    toc.levelStyles = [ParagraphStyle("toc0", parent=body, fontName="Helvetica-Bold", fontSize=10, leading=13, alignment=0, spaceBefore=4,
                                      leftIndent=0, firstLineIndent=0, textColor=colors.HexColor("#1f4e9c")),
                       ParagraphStyle("toc1", parent=body, fontName="Helvetica", fontSize=8.8, leading=11, alignment=0, spaceAfter=0,
                                      leftIndent=14, firstLineIndent=0, textColor=colors.HexColor("#1f4e9c"))]
    for b in doc.blocks:
        t = b["t"]
        if t == "front":
            story.extend([Paragraph(inline(doc, x, "pdf"), body if i else h1) for i, x in enumerate(b["pdf"])])
            if b.get("pdf_links"):                                       # v4.2: title-page footer links (clickable; nothing is loaded)
                story.append(Paragraph(" · ".join(f'<link href="{html.escape(u)}" color="#1f4e9c">{html.escape(lab)}</link>' for lab, u in b["pdf_links"]), body))
            if b.get("pdf_foot"):                                        # v5: source footer on the title page
                story.append(Paragraph(html.escape(b["pdf_foot"]), body))
            pagebreak()
            story += [Paragraph("Contents", h1), toc]
            pagebreak()
        elif t == "h1":
            pre = f"Appendix {b['num']}. " if b.get("appendix") else (f"{b['num']} " if b.get("num") else "")
            pagebreak()
            story.append(heading(pre + inline(doc, b["text"], "pdf"), h1, 0))
        elif t == "h2":
            story.append(heading(((b["num"] + " ") if b.get("num") else "") + inline(doc, b["text"], "pdf"), h2, 1))
        elif t == "h3":
            story.append(Paragraph(((b["num"] + " ") if b.get("num") else "") + inline(doc, b["text"], "pdf"), h3))
        elif t == "p":
            story.append(Paragraph(inline(doc, b["text"], "pdf"), body))
        elif t == "ul":
            for i in b["items"]:
                story.append(Paragraph("• " + inline(doc, i, "pdf"), ParagraphStyle("li", parent=body, leftIndent=10)))
        elif t == "table":
            data = [[Paragraph("<b>" + inline(doc, str(c), "pdf") + "</b>", cell) for c in b["head"]]] + \
                   [[Paragraph(inline(doc, str(c), "pdf"), cell) for c in r] for r in b["rows"]]
            n = len(b["head"])
            cw = [W / n] * n
            if n > 2:
                cw = [W * 0.28] + [W * 0.72 / (n - 1)] * (n - 1)
            tb = LongTable(data, colWidths=cw, repeatRows=1)
            tb.setStyle(TableStyle([("LINEBELOW", (0, 0), (-1, 0), 0.8, colors.black), ("LINEBELOW", (0, 1), (-1, -1), 0.25, colors.HexColor("#bbbbbb")),
                                    ("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 3), ("RIGHTPADDING", (0, 0), (-1, -1), 3)]))
            story += [Spacer(1, 4), Paragraph(f"<b>Table {b['num']}.</b> " + inline(doc, b["caption"], "pdf"), cap), tb]
            if b.get("note"):
                story.append(Paragraph(inline(doc, b["note"], "pdf"), cap))
            story.append(Spacer(1, 6))
        elif t == "fig":
            data, (w, hh) = figure_bytes(b["file"], max_w=1600)
            iw = W
            ih = iw * hh / w
            if ih > 190 * mm:
                ih = 190 * mm
                iw = ih * w / hh
            story.append(KeepTogether([Image(io.BytesIO(data), width=iw, height=ih),
                                       Paragraph(f"<b>Figure {b['num']}.</b> " + inline(doc, b["caption"], "pdf"), cap), Spacer(1, 6)]))
        elif t == "eq":
            story.append(Paragraph(html.escape(b["plain"]) + f"    ({b['num']})", eqs))
        elif t == "refs":
            for i, k in enumerate(doc.refs):
                story.append(Paragraph(f"[{i + 1}] " + html.escape(doc.refs[k]["full"]), ParagraphStyle("ref", parent=body, fontSize=9.4, leading=12)))
        elif t == "html" and b.get("pdf"):
            for x in b["pdf"]:
                story.append(Paragraph(inline(doc, x, "pdf"), body))

    def footer(c, d):
        c.saveState()
        c.setFont("Helvetica", 8)
        c.drawString(18 * mm, 10 * mm, meta["title"][:90])
        c.drawRightString(A4[0] - 18 * mm, 10 * mm, f"{d.page}")
        c.restoreState()
    class Template(SimpleDocTemplate):
        def afterFlowable(self, f):
            bm = getattr(f, "_bm", None)
            if bm:
                level, text, key = bm
                self.canv.bookmarkPage(key)
                self.canv.addOutlineEntry(text, key, level=level, closed=level > 0)
                self.notify("TOCEntry", (level, html.escape(text), self.page, key))

    sd = Template(str(path), pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=18 * mm, bottomMargin=18 * mm,
                  title=meta["title"], author=meta["author"])
    sd.multiBuild(story, onFirstPage=footer, onLaterPages=footer)
    return sd.page
