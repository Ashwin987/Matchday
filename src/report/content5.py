"""Technical report, app v3.1 additions: what matters for each position (Chapter 7) and club-value amendment 2 (Section 9.7). Every number via Prov."""
import json

import pandas as pd

from content1 import J
from core import ROOT

GROUPS = ["GK", "CB", "FB", "DM/CM", "AM", "W", "ST"]
NOUN = {"GK": "goalkeepers", "CB": "centre-backs", "FB": "full-backs", "DM/CM": "central midfielders", "AM": "attacking midfielders", "W": "wingers",
        "ST": "strikers"}
PLAYERS = [(123761, "Bruno Fernandes"), (332325, "Declan Rice"), (430774, "Adam Wharton")]


def _names():
    cat = json.loads((ROOT / "data" / "positions_v2_1" / "catalogue.json").read_text(encoding="utf-8"))
    cfg = json.loads((ROOT / "config" / "position_relevance.json").read_text(encoding="utf-8"))["rules"]
    out = {m: d["label"] for m, d in cat["metrics"].items()}
    out.update({m: (d if isinstance(d, str) else d.get("label", m)) for m, d in cat.get("model_based", {}).items()})
    out.update({m: d["label"] for m, d in cfg.get("new_metrics", {}).items()})
    return out


def relevance(doc, P):
    """Chapter 7: what matters for each position (config written before the data check; final matrix; turnover cost)."""
    S = J(P, "data/positions/summary.json")
    F = "data/positions/relevance_final.json"
    E = "data/positions/relevance_evidence.csv"
    C = "config/position_relevance.json"
    names = _names()
    final = P.load(F)
    doc.sec("What matters for each position", "relevance")
    doc.p(f"Earlier versions judged every player on every metric in his group's catalogue, so a centre-back could be flagged for failed take-ons and a "
          f"goalkeeper for turnovers. A table of what matters for each position was written first, from football reasoning alone "
          f"({P.sha(C)}…, committed before any data were read): for every group and metric it says whether the metric is a strength, a risk, context "
          f"or not relevant, and why. A data check then kept a relevant metric only if it repeats: split-half reliability (alternate matches, "
          f"Spearman-Brown corrected, development seasons, players with at least "
          f"{P.rx(C, 'rules/data_check/reliability', r'players >= ([\d,]+) minutes', fmt=',.0f')} minutes) of at least "
          f"{P.rx(C, 'rules/final_rule/used', r'reliability >= ([\d.]+)', fmt='.1f')}. Relevant metrics below the floor are labelled noisy and shown only in the Analyst view. "
          f"Goalkeepers' goals prevented is always used, as the one direct measure of shot-stopping. The spread of each metric and its rank "
          f"correlation with points above replacement per 90 are reported but do not enter the rule ([[tab:relcounts]]). [[tab:relrisk]] lists the risk metrics that survive the check.")
    rows = [[g, S(f"counts/{g}/used", "d"), S(f"counts/{g}/used_strength", "d"), S(f"counts/{g}/used_risk", "d"), S(f"counts/{g}/used_context", "d"),
             S(f"counts/{g}/noisy", "d"), S(f"counts/{g}/not_relevant", "d")] for g in GROUPS]
    doc.table("relcounts", "What matters for each position: metrics used (by role), relevant but too noisy (reliability below the floor), and not "
              "relevant, per position group.", ["Group", "Used", "Strengths", "Risks", "Context", "Noisy", "Not relevant"], rows)
    rows = []
    for g in GROUPS:
        for m, d in final["groups"][g]["used"].items():
            if d["role"] == "risk":
                rel = P.v(E, f"reliability@group={g}&metric={m}", ".2f") if d.get("reliability") is not None else "–"
                rows.append([g, names.get(m, m), d["direction"], rel])
    doc.table("relrisk", "Risk metrics used per position group, with split-half reliability. Turnover cost replaces the raw turnover count.",
              ["Group", "Risk metric", "Direction", "Reliability"], rows)
    RR = "data/positions/relevance_reliability.csv"
    doc.p(f"Centre-back defending value (possession value from defensive actions) has split-half reliability "
          f"{P.v(RR, 'reliability@metric=pv_defending_p90&group=CB', '.2f')}: at season level it is mostly noise, so it is not used to rank "
          f"centre-backs; their passing value repeats ({P.v(RR, 'reliability@metric=pv_passing_p90&group=CB', '.2f')}).")
    doc.sub("Turnover cost", "rel-turnover")
    doc.p(f"Turnover cost is the danger a player's lost balls hand the opponent: the sum over his turnovers of the expected non-penalty xG the "
          f"opponent creates in the following possession, taken from the kept turnover-danger expectation ([[sec:risk]]), per 90 and per 100 touches, "
          f"and split by zone (own third, middle third, own half). It ranks players differently from the raw count: the Spearman correlation between "
          f"turnover cost per 90 and turnovers per 90 is {S('rank_correlation_turnover_cost_vs_count/all_peers', '.3f')} over "
          f"{S('rank_correlation_turnover_cost_vs_count/n', 'd')} development player-seasons (within groups from "
          f"{S('rank_correlation_turnover_cost_vs_count/within_group/W', '.2f')} for wingers to "
          f"{S('rank_correlation_turnover_cost_vs_count/within_group/ST', '.2f')} for strikers). The turnover table covers outfield players only, so "
          f"goalkeepers have no turnover cost.")
    doc.sub("Where the matrix is used", "rel-apply")
    rows = [[g, "; ".join(names.get(m, m) for m in final["card_attributes"][g])] for g in GROUPS]
    doc.p(f"Panels, risk profiles, the plain-language summaries, the 'Watch out for' line, game-card attributes, stories and Transfer Room tags use "
          f"only the used metrics of a player's group. Game-card attributes are the four used strengths with the highest reliability ([[tab:relcards]]). "
          f"{S('scout_summaries/changed', 'd')} of {S('scout_summaries/n', 'd')} plain-language summaries changed; a typical change replaces "
          f"'loses the ball often' with where his lost balls are costly.")
    doc.table("relcards", "Game-card attributes per position group (four used strengths, highest reliability first).", ["Group", "Attributes"], rows)


def amendment2(doc, P):
    """Section 9.7 additions: post-hoc amendment 2 (primary-group depth charts, rotation minutes), mover check, formation gaps, three examples."""
    A = "config/club_value_amendment2.json"
    V = J(P, "data/club_value/amendment2/value.json")
    R = "data/club_value/amendment2/depth_chart_removals.csv"
    cv = "data/club_value/amendment2/club_value.parquet"
    vj = P.load("data/club_value/amendment2/value.json")
    doc.sub("Post-hoc amendment 2: primary-group depth charts and rotation minutes", "cv-a2")
    doc.p(f"This amendment was written after the results above were seen ({P.sha(A)}…) and is labelled post-hoc amendment throughout. Three problems "
          f"motivated it. First, depth charts placed a squad member in every group he had a row in, so a player could block minutes in a position he "
          f"rarely plays; each player now sits only in his primary group (the group of his most-minutes row in his latest season with at least "
          f"{P.rx(A, 'amendment/rule/primary_group', r'>= (\d+) minutes', fmt='d')} minutes, otherwise his latest season). This removed {V('removals', 'd')} squad entries; for example "
          f"{P.v(R, 'player_name@#0', 's')} moved from {P.v(R, 'removed_from@#0', 's')} to {P.v(R, 'placed_in@#0', 's')}. The full list is in "
          f"data/club_value/amendment2/depth_chart_removals.csv. Crystal Palace's Timber is Quinten Timber, a central midfielder; the Arsenal "
          f"defender is a different player and is not in Palace's squad. Second, a player who outranked nobody was given no minutes; he now takes "
          f"minutes from lower-ranked players first and the remainder in rotation from those above him, in proportion to their minutes, so no "
          f"evaluated player gets zero ({V('zero_minutes_non_gap', 'd')} such rows). Third, a club that has no player in a group (a formation gap) "
          f"cannot be valued for that group: those rows are labelled, excluded from rankings and from 'Where to strengthen'. The results of the "
          f"registered rule and of amendment 1 are kept unchanged alongside. [[tab:a2-123761]], [[tab:a2-332325]] and [[tab:a2-430774]] show the "
          f"amended club values of Bruno Fernandes, Declan Rice and Adam Wharton.")
    mc = "mover_check"
    rows = [[lab, V(f"{mc}/{k}/mae", ".3f"), V(f"{mc}/{k}/difference_vs_same_share", "+.3f"),
             f"{V(f'{mc}/{k}/difference_ci95/0', '+.3f')} to {V(f'{mc}/{k}/difference_ci95/1', '+.3f')}"]
            for lab, k in (("Registered", "registered"), ("Amendment 1", "amendment1"), ("Amendment 2 (post-hoc)", "amendment2"))]
    doc.table("movera2", f"Mover minutes check (post-hoc amendment, previously used sample, {V(f'{mc}/n', 'd')} movers): mean absolute error of the "
              f"predicted share of the group's minutes, difference from 'same share as before' ({V(f'{mc}/mae_baseline_same_share', '.3f')}) and "
              f"paired bootstrap 95% interval.", ["Rule", "MAE", "Difference", "95% interval"], rows)
    gaps = "; ".join(f"{club} ({', '.join(g)})" for club, g in vj["formation_gaps_by_club"].items())
    doc.p(f"With amendment 2 the minutes rule is no longer worse than assuming no change, but the improvement is not distinguishable from zero "
          f"([[tab:movera2]]); the sample was used to design the amendment, so this is not a test. Formation gaps in the 2026-27 squads: {gaps} "
          f"({V('formation_gap_rows', 'd')} player-club rows).")
    for pid, name in PLAYERS:
        rows = []
        T = pd.read_parquet(ROOT / cv)
        for _, r in T[T.player_id == pid].sort_values("team").iterrows():
            sel = f"@player_id={pid}&team_id={int(r.team_id)}"
            lab = P.v(cv, "label" + sel, "s")
            if r.label == "formation gap":
                rows.append([r.team, lab, "–", "–", "–"])
                continue
            mins = P.v(cv, "minutes" + sel, ",.0f")
            if r.label == "current club":
                rows.append([r.team, lab, mins, "–", "–"])
                continue
            takes = ", ".join(t["name"] for t in json.loads(r.takes)) if r.takes else "–"
            rows.append([r.team, lab, mins, f"{P.v(cv, 'club_points' + sel, '.1f')} ({P.v(cv, 'club_points_lo90' + sel, '.1f')} to "
                                            f"{P.v(cv, 'club_points_hi90' + sel, '.1f')})", takes])
        key = f"a2-{pid}"
        doc.table(key, f"{name}: club value at every 2026-27 club under post-hoc amendment 2: label, expected minutes a season (actual pace at his "
                  f"current club), extra league points with the 90% interval, and whose minutes he takes.",
                  ["Club", "Label", "Minutes", "Points (90% interval)", "Takes minutes from"], rows)
