"""Check the technical report PDF: page count, no blank pages, bookmarks for every chapter and section, and every contents entry links to
the page that carries its heading.  python src/report/check_pdf.py  (prints a JSON summary; exit 1 on a problem)"""
import json
import re
import sys
from pathlib import Path

from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[2]
PDF = ROOT / "reports" / "technical_report" / "technical_report.pdf"


def norm(s: str) -> str:
    return re.sub(r"\s+", "", s).lower()


def check(path=PDF) -> dict:
    r = PdfReader(str(path))
    pages = [p.extract_text() or "" for p in r.pages]
    blank = [i + 1 for i, t in enumerate(pages) if len(re.sub(r"\s+", "", re.sub(r"Technical Report\s*\d+\s*$", "", t.strip()))) < 20]

    def flat(o, lvl=0):
        for x in o:
            if isinstance(x, list):
                yield from flat(x, lvl + 1)
            else:
                yield lvl, x.title, r.get_destination_page_number(x)
    outline = list(flat(r.outline))
    bad_bm = [(t, p + 1) for _, t, p in outline if norm(t)[:40] not in norm(pages[p])]
    # contents pages: from the "Contents" heading to the page before the first bookmark
    first = min(p for _, _, p in outline)
    toc_pages = [i for i in range(first) if i > 0]
    links, bad_links, seq = 0, [], []
    for i in toc_pages:
        ann = [x.get_object() for x in (r.pages[i].get("/Annots", []) or [])]
        ann = [x for x in ann if x.get("/Subtype") == "/Link" and float(x["/Rect"][0]) < 200]      # the entry-text links (left column)
        for a in sorted(ann, key=lambda x: -float(x["/Rect"][1])):                                 # top to bottom
            if a.get("/Subtype") != "/Link":
                continue
            dest = a.get("/Dest")
            act = a.get("/A")
            if dest is None and act is not None:
                dest = act.get_object().get("/D")
            if dest is None:
                continue
            if isinstance(dest, str) or hasattr(dest, "startswith"):
                d = r.named_destinations.get(str(dest))
                target = r.get_destination_page_number(d) if d is not None else None
            else:
                target = r.get_page_number(dest[0].get_object()) if hasattr(dest, "__getitem__") else None
            links += 1
            seq.append((str(dest), target))
            if target is None:
                bad_links.append((i + 1, str(dest), None))
                continue
            # the link must land on a page that has a bookmarked heading
            if not any(p == target for _, _, p in outline):
                bad_links.append((i + 1, str(dest), target + 1))
    # entry by entry: the n-th contents entry must jump to the page of the n-th bookmarked heading
    order_wrong = [(k + 1, outline[k][1], (t + 1) if t is not None else None, outline[k][2] + 1)
                   for k, (_, t) in enumerate(seq[:len(outline)]) if t != outline[k][2]]
    bad_links += order_wrong if len(seq) == len(outline) else [("count", len(seq), len(outline))]
    chapters = [t for lvl, t, _ in outline if lvl == 0]
    out = {"pages": len(r.pages), "blank_pages": blank, "bookmarks": len(outline), "chapters_bookmarked": len(chapters),
           "bookmarks_not_on_their_page": bad_bm[:10], "contents_pages": [i + 1 for i in toc_pages], "contents_links": links, "contents_entries": len(seq),
           "contents_links_wrong": bad_links[:10], "page2_starts": pages[1][:40] if len(pages) > 1 else ""}
    out["ok"] = not blank and not bad_bm and not bad_links and links >= len(outline) and len(chapters) >= 12
    return out


if __name__ == "__main__":
    res = check()
    print(json.dumps(res, indent=1, ensure_ascii=False))
    sys.exit(0 if res["ok"] else 1)
