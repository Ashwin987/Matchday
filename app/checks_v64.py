"""v6.4 Part 4: sense checks (report only, nothing tuned). Calls the app in-process; writes reports/v6_4_sense_checks.md and .json.

    python app/checks_v64.py
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

APP = Path(__file__).resolve().parent
ROOT = APP.parent
sys.path.insert(0, str(APP))
from fastapi.testclient import TestClient  # noqa: E402

import server  # noqa: E402

C = TestClient(server.app)
CLUBS = {"Brentford": 189, "Man City": 167, "Arsenal": 13, "Sunderland": 16, "Burnley": 184}
BAD = re.compile(r"\b(None|null|NaN|undefined)\b")


def strings(o):
    if isinstance(o, str):
        yield o
    elif isinstance(o, dict):
        for v in o.values():
            yield from strings(v)
    elif isinstance(o, list):
        for v in o:
            yield from strings(v)


def g(u):
    r = C.get("/api" + u)
    return r.status_code, (r.json() if r.headers.get("content-type", "").startswith("application/json") else None)


def main():
    out, md = {"clubs": {}, "why": {}, "failures": []}, ["# v6.4 sense checks (Part 4; reported, not tuned)", ""]
    for name, tid in CLUBS.items():
        st, club = g(f"/v3/club/{tid}")
        st2, S = g(f"/v64/shortlist/{tid}?view=analyst")
        rec = {"budget": club.get("budget") if club else None, "dashboard": [], "shortlist": None}
        md.append(f"## {name} (id {tid})")
        if st2 != 200:
            md += [f"- Band: none. {club['budget']['note'] if club and club.get('budget') else S}", ""]
            for w in (club or {}).get("strengthen", []):
                md.append(f"- Dashboard {w['group']}: bargains {len(w['bargains'])}, hidden gems {len(w['diamonds'])}, most points {len(w['best_value'])} "
                          f"(shown: '{club['budget']['note']}')")
            out["clubs"][name] = rec
            md.append("")
            continue
        b = S["band"]
        md.append(f"- Band: {b['text']} Rank {b['rank']} of 20 by fee ceiling. {b['floor_text'] or 'No fee floor (not top third).'}")
        md.append(f"- Main tactic: {S['main_tactic']['text']}")
        for w in club["strengthen"]:
            line = (f"- Dashboard, {w['group']} ({w['scout']}) — bargains: " + "; ".join(f"{d['name']} ({d['team']}, £{d['market_value_gbp'] / 1e6:.1f}m, "
                                                                                       f"{d['club_value_per_10m']:.2f}/£10m{', stretch' if d['stretch'] else ''})" for d in w["bargains"])
                    + " | hidden gems: " + ("; ".join(f"{d['name']} ({d['team']}, {d['age']}, {d['club_value']['club_points']:+.1f}{', stretch' if d['stretch'] else ''})" for d in w["diamonds"]) or "none")
                    + " | most points: " + "; ".join(f"{d['name']} ({d['team']}, {d['club_points']:+.1f}, {d['label']}{', stretch' if d['stretch'] else ''})" for d in w["best_value"]))
            md.append(line)
            rec["dashboard"].append({"group": w["group"], "bargains": [d["name"] for d in w["bargains"]], "gems": [d["name"] for d in w["diamonds"]],
                                     "most": [d["name"] for d in w["best_value"]]})
        md.append("- Shortlist top 3 (score; impact / style / value / risk):")
        rec["shortlist"] = {}
        for s in S["sections"]:
            t3 = "; ".join(f"{x['name']} ({x['club']}) {x['score']} ({' / '.join(str(c['value']) if c['value'] is not None else 'n/a' for c in x['components'])})" for x in s["top3"])
            md.append(f"  - {s['group']}{' [Weakest]' if s['weakest'] else ''}: {s['gap_text']} {s['n']} candidates. {t3 or s['empty']}")
            rec["shortlist"][s["group"]] = [{"name": x["name"], "score": x["score"], "components": {c["key"]: c["value"] for c in x["components"]}} for x in s["top3"]]
        if name == "Man City":
            import v64
            c = v64.club_data(tid)
            bad = [(x["name"], s["group"]) for s in c["sections"] for x in s["candidates"]
                   if not (x["role"] == "starter" or x["total_cost_gbp"] / 1e6 >= c["band"]["fee_floor_gbp_m"])]
            murphy = any("Murphy" in x["name"] for s in c["sections"] for x in s["candidates"])
            md.append(f"- Fee-floor check: {len(bad)} candidates are neither starters nor above £{c['band']['fee_floor_gbp_m']:.1f}m; Jacob Murphy present: {murphy}.")
            rec["fee_floor_violations"], rec["murphy_present"] = bad, murphy
        out["clubs"][name] = rec
        md.append("")
    # 4.2 why sections
    import v64
    city = v64.club_data(167)
    w0 = next(s for s in city["sections"] if s["group"] == city["weakest"][0])
    gk_pick = next(s for s in v64.club_data(189)["sections"] if s["group"] == "GK")["candidates"][0]
    picks = {"Murphy → Brentford": (141486, 189), f"Man City #1 for its weakest position ({w0['group']})": (w0["candidates"][0]["player_id"], 167),
             "Burnley #1 hidden gem": (None, 184), f"Goalkeeper: {gk_pick['name']} → Brentford": (gk_pick["player_id"], 189)}
    md.append("## 4.2 Why he's recommended")
    for k, (pid, tid) in picks.items():
        md.append(f"### {k}")
        if pid is None:
            md.append("Not available: Burnley is not in the 2026-27 Premier League, so it has no current squad, spending band or club value; no hidden gem can be computed.")
            out["why"][k] = None
            continue
        st, W = g(f"/v64/why/{pid}?for={tid}&view=scout")
        out["why"][k] = W
        md += [W["summary"], "", f"- {W['score']['text']} " + ", ".join(f"{c['label']} {c['value'] if c['value'] is not None else 'n/a'}" for c in W["score"]["components"]),
               f"- What he adds: {W['adds']['points']}; {W['adds']['role']}; {W['adds']['takes']} {W['adds']['gap']}"]
        if W["improves"]:
            md.append("- Where he improves them: " + "; ".join(x["text"] for x in W["improves"]["better"] + W["improves"]["weaker"]))
        md += [f"- Style: {W['style']['text']} {W['style'].get('vs_replaced', '')}", f"- Cost: {W['cost']['fee']} + {W['cost']['wages']} = {W['cost']['total']}; "
               f"contract {W['cost']['contract']}; {W['cost']['per10m']}; {W['cost']['affordability_text']}", "- Risks: " + " ".join(W["risks"]), ""]
    # 4.3 every recommended player x club
    n = 0
    for tid, c in v64.data()["clubs"].items():
        for s in c["sections"]:
            for x in s["candidates"]:
                n += 1
                for view in ("scout", "analyst"):
                    st, W = g(f"/v64/why/{x['player_id']}?for={tid}&view={view}")
                    txt = " ".join(strings(W)) if W else ""
                    if st != 200 or not W or not W.get("available") or not W.get("summary") or W["score"]["value"] is None or BAD.search(txt):
                        out["failures"].append({"player_id": x["player_id"], "club": c["team"], "view": view, "status": st,
                                                "why": "no summary/score" if W else "error"})
    md += ["## 4.3 Summaries and scores that could not be generated",
           f"{n} recommended player × club pairs checked in both views; {len(out['failures'])} failures."
           + ("" if not out["failures"] else " " + "; ".join(f"{f['player_id']} → {f['club']} ({f['view']}): {f['why']}" for f in out["failures"][:20])),
           "Not generated by design: Burnley, West Ham and Wolves (not in the 2026-27 league: no squad, band or club value)."]
    out["pairs"] = n
    (ROOT / "reports" / "v6_4_sense_checks.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (ROOT / "reports" / "v6_4_sense_checks.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"pairs {n}, failures {len(out['failures'])}")


if __name__ == "__main__":
    main()
