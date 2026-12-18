"""v6.7 checks on sense (report, do not tune): the panels for named player x club pairs, the wingers' club role profiles of Tottenham,
Chelsea and Brentford with the players behind them, and the distribution of club role fit over all player x club pairs.

    python app/checks_v67.py      -> reports/v6_7/checks.json and reports/v6_7/checks.md
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

APP = Path(__file__).resolve().parent
ROOT = APP.parent
sys.path.insert(0, str(APP))
OUT = ROOT / "reports" / "v6_7"
CASES = [("Saka", 367185, 30), ("Saka", 367185, 15), ("Saka", 367185, 189), ("Rice", 332325, 16), ("Rice", 332325, 167), ("Wharton", 430774, 13),
         ("Haaland", 315227, 189)]
PROFILES = [30, 15, 189]


def main():
    from fastapi.testclient import TestClient
    import server
    c = TestClient(server.app)
    C = json.loads((APP / "data" / "v67" / "clubs.json").read_text(encoding="utf-8"))["clubs"]
    chk = json.loads((APP / "data" / "v67" / "check.json").read_text(encoding="utf-8"))
    out = {"panels": {}, "profiles": {}, "distribution": {}}
    md = ["# v6.7 checks on sense (reported, not tuned)", ""]
    for who, pid, tid in CASES:
        D = c.get(f"/api/v67/player/{pid}").json()
        X = D["panels"][str(tid)]
        S = X["suit"]
        k = f"{who} -> {X['team']}"
        out["panels"][k] = {"summary": X["summary"], "score_or_shortlist": (X.get("score") or {}).get("text") or X["not_shortlisted"]["text"],
                            "fit": S.get("fit"), "lo90": S.get("lo90"), "hi90": S.get("hi90"), "verdict": S.get("verdict"),
                            "suits": S.get("suits"), "different": S.get("different"), "tactic_fit": (X.get("tactic_fit") or {}).get("text"),
                            "uses": X["play"]["uses"], "profile": [p["text"] for p in S.get("players", [])]}
        md += [f"## {k}", "", X["summary"], "", f"- {out['panels'][k]['score_or_shortlist']}", f"- Club role fit {S.get('fit')} ({S.get('verdict')}), 90% range "
               f"{S.get('lo90')} to {S.get('hi90')}", f"- {S.get('suits')}", f"- {S.get('different')}", f"- {out['panels'][k]['tactic_fit']}", ""]
    import v67
    for tid in PROFILES:
        g = C[str(tid)]["groups"]["W"]
        P = g["profile"]
        use, _, _ = v67.uses_line(C[str(tid)]["team"], "W", P.get("z"), P.get("label"))
        out["profiles"][C[str(tid)]["team"]] = {"players": [{"name": p["name"], "season": p["season"], "minutes": p["minutes"]} for p in P["players"]],
                                                "z": {m: round(v, 2) for m, v in P["z"].items()}, "label": P.get("label"), "uses": use,
                                                "depth_chart": [d["name"] for d in g["depth"]]}
        md += [f"## {C[str(tid)]['team']} wingers (club role profile)", "", use or "", "",
               "Players: " + ", ".join(f"{p['name']} ({p['season']}, {p['minutes']:.0f} min)" for p in P["players"]),
               "", "Depth chart: " + ", ".join(d["name"] for d in g["depth"]), "",
               "| measure | z |", "|---|---|", *[f"| {m} | {v:+.2f} |" for m, v in P["z"].items()], ""]
    dist = chk["role_fit_distribution"]
    tot = sum(dist.values())
    out["distribution"] = {"counts": dist, "shown": tot, "records": chk["records"], "not_shown": chk["records"] - tot,
                           "share_pct": {k: round(100 * v / tot, 1) for k, v in dist.items()}, "by_status": chk["role_fit_by_status"],
                           "shortlist_reasons": chk["shortlist_reasons"]}
    md += ["## Club role fit distribution (all player x club pairs)", "",
           *[f"- {k}: {v} ({out['distribution']['share_pct'][k]}%)" for k, v in sorted(dist.items(), key=lambda x: -x[1])],
           f"- shown for {tot} of {chk['records']} records (not shown: goalkeepers, formation gaps, too few players behind a profile, or no style unit)", ""]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "checks.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    (OUT / "checks.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
