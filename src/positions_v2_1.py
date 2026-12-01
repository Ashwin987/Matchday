"""Positions v2.1 (alongside v2; v2 outputs and config/position_templates_v2.json are never written). data/positions_v2_1/.

    python src/positions_v2_1.py build       new counts (open-play vs set-piece key passes), metric table v2.1, reliability of
                                             the new metrics, model-based v2 values (xDuel v2, PSxG v2; CV-validated, test pending)
    python src/positions_v2_1.py templates   config/position_templates_v2_1.json = v2 with the listed changes only
    python src/positions_v2_1.py settings    output hashes

Changes from v2 (and only these): DM/CM Defending replaces fouls with interceptions (or ball-winning value if interceptions
fail the >= 0.4 / |r| <= 0.85 rule); key passes split into open play (used in panels) and set pieces (shown separately);
a CB note on 1v1 defending.
"""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import positions as v1  # noqa: E402
import positions_v2 as v2  # noqa: E402

OUT = ROOT / "data" / "positions_v2_1"
TEMPLATES = ROOT / "config" / "position_templates_v2_1.json"
SET_PIECE_Q = ["CornerTaken", "FreekickTaken", "IndirectFreekickTaken"]
log = v1.log
NEW = [
    ("key_passes_open_p90", "Open-play key passes per 90", "creation", "key_passes_open", "90", 1, "good", ["FB", "DM/CM", "AM", "W", "ST"]),
    ("key_passes_setpiece_p90", "Set-piece key passes per 90 (corners and free kicks)", "creation", "key_passes_setpiece", "90", 1,
     "neutral", ["FB", "DM/CM", "AM", "W", "ST", "CB"]),
]
CATALOGUE = {**v2.CATALOGUE, **{c[0]: dict(zip(("key", "label", "category", "num", "den", "scale", "direction", "groups"), c)) for c in NEW}}
MODEL_BASED = {
    "aerial_above_exp_v2model_p90": "Aerials won above expected per 90 (xDuel v2 model; CV-validated, test pending)",
    "ground_above_exp_v2model_p90": "Ground duels won above expected per 90 (xDuel v2 model; CV-validated, test pending)",
    "gk_goals_prevented_v2model_p90": "Goals prevented per 90 (PSxG v2 model; CV-validated, test pending)",
}


def compute(S):
    out = v2.compute(S)
    for c in NEW:
        out[c[0]] = S[c[3]] / S.minutes.where(S.minutes > 0) * 90
    return out


def stage_build():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    C = pd.read_parquet(v2.OUT / "player_match_counts.parquet")
    ev = pd.read_parquet(ROOT / "data" / "clean" / "events_all.parquet", columns=["match_id", "player_id", "type", "qualifiers", "event_uid"])
    kp = ev[(ev.type == "Pass") & v1.has_q(ev.qualifiers, "KeyPass")].copy()
    sp = np.zeros(len(kp), bool)
    for qn in SET_PIECE_Q:
        sp |= v1.has_q(kp.qualifiers, qn).values
    kp["set_piece"] = sp
    K = ["match_id", "player_id"]
    for name, part in (("key_passes_open", kp[~kp.set_piece]), ("key_passes_setpiece", kp[kp.set_piece])):
        s = part.groupby(K).size().rename(name).reset_index()
        C = C.merge(s, on=K, how="left")
        C[name] = C[name].fillna(0.0)
    assert np.allclose(C.key_passes_open + C.key_passes_setpiece, C.key_passes)
    # model-based v2 values (development seasons only: out-of-fold predictions; the fresh-data test is pending)
    A = v2.aerial_pairs().merge(pd.read_parquet(v2.OUT / "oof_xDuel_aerial_v2.parquet"), on="event_uid")
    other = A[["match_id", "o_player", "y", "oof_model"]].rename(columns={"o_player": "player_id"})
    other = other.assign(r=(1 - other.y) - (1 - other.oof_model))
    mine = A.assign(r=A.y - A.oof_model)[["match_id", "player_id", "r"]]
    ar = pd.concat([mine, other[["match_id", "player_id", "r"]]]).dropna().astype({"player_id": "int64"}).groupby(K).r.sum()
    G = pd.read_parquet(v1.OUT / "duels_ground.parquet").merge(pd.read_parquet(v2.OUT / "oof_xDuel_ground_v2.parquet"), on="event_uid")
    gr = G.assign(r=G.y - G.oof_model).groupby(K).r.sum()
    S = pd.read_parquet(v1.OUT / "shots_on_target.parquet").merge(pd.read_parquet(v2.OUT / "oof_PSxG_v2.parquet"), on="event_uid")
    pm = v1.player_matches()
    gks = v1.gk_on_pitch(pm)
    m = pd.read_parquet(ROOT / "data" / "clean" / "matches_all.parquet", columns=["match_id", "home_team_id", "away_team_id"])
    S = S.merge(m, on="match_id")
    S["opp_id"] = np.where(S.team_id == S.home_team_id, S.away_team_id, S.home_team_id)
    mins = pd.read_parquet(ROOT / "data" / "clean" / "events_all.parquet", columns=["event_uid", "minute"])
    S = S.merge(mins, on="event_uid", how="left")
    S["gk"] = v1.assign_gk(S, gks, "opp_id")
    S = S.dropna(subset=["gk"]).astype({"gk": "int64"})
    gp = S.assign(r=S.oof_model - S.y).groupby(["match_id", "gk"]).r.sum().rename_axis(K)
    for name, s in (("aerial_model_v2", ar), ("ground_model_v2", gr), ("gk_gp_model_v2", gp)):
        s = s.rename(name).reset_index()
        C = C.merge(s, on=K, how="left")
        C[name] = np.where(C.season.isin(v1.DEV), C[name].fillna(0.0), np.nan)
    C.to_parquet(OUT / "player_match_counts.parquet", index=False)
    k = ["season", "player_id", "team_id"]
    num = [c for c in C.columns if c not in v2.META]
    Ssum = C.groupby(k)[num].sum(min_count=1)
    M = compute(Ssum)
    M["aerial_above_exp_v2model_p90"] = Ssum.aerial_model_v2 / Ssum.minutes * 90
    M["ground_above_exp_v2model_p90"] = Ssum.ground_model_v2 / Ssum.minutes * 90
    M["gk_goals_prevented_v2model_p90"] = Ssum.gk_gp_model_v2 / Ssum.minutes * 90
    U = pd.read_parquet(v2.OUT / "units.parquet")
    T = U.merge(M.reset_index(), on=k, how="left")
    for key in list(CATALOGUE) + list(MODEL_BASED):
        T[f"{key}_pct"] = np.nan
        for _, idx in T[T.peer].groupby(["season", "group"]).groups.items():
            T.loc[idx, f"{key}_pct"] = T.loc[idx, key].rank(pct=True) * 100
    T.to_parquet(OUT / "player_season_metrics.parquet", index=False)
    # reliability: v2 table + the two new metrics (same method)
    Cd = C[C.season.isin(v1.DEV)].sort_values(k + ["date", "match_id"]).copy()
    Cd["half"] = Cd.groupby(k).cumcount() % 2
    H = compute(Cd.groupby(k + ["half"])[num].sum()).reset_index()
    rng = np.random.default_rng(v2.SEED_REL + 1)
    uu = U[U.season.isin(v1.DEV) & (U.minutes >= v2.REL_MIN)][k + ["group"]]
    a0, b0 = H[H.half == 0].set_index(k), H[H.half == 1].set_index(k)
    rows = []
    for g in v1.GROUPS:
        ug = uu[uu.group == g].set_index(k).index
        for key in [c[0] for c in NEW]:
            ab = pd.DataFrame({"a": a0[key].reindex(ug), "b": b0[key].reindex(ug)}).dropna()
            n = len(ab)
            if n < 10 or ab.a.std() == 0 or ab.b.std() == 0:
                rows.append({"metric": key, "group": g, "n": n, "r": None, "r_lo90": None, "r_hi90": None, "reliability": None, "label": "low"})
                continue
            a, b = ab.a.values, ab.b.values
            r = float(np.corrcoef(a, b)[0, 1])
            bs = [np.corrcoef(a[i], b[i])[0, 1] for i in (rng.integers(0, n, n) for _ in range(v2.N_BOOT_REL))]
            sb = 2 * r / (1 + r) if r > 0 else None
            rows.append({"metric": key, "group": g, "n": n, "r": r, "r_lo90": float(np.nanpercentile(bs, 5)),
                         "r_hi90": float(np.nanpercentile(bs, 95)), "reliability": sb, "label": v2.rel_label(r, sb or 0)})
    R = pd.concat([pd.read_csv(v2.OUT / "reliability.csv"), pd.DataFrame(rows)], ignore_index=True)
    R.to_csv(OUT / "reliability.csv", index=False, encoding="utf-8")
    (OUT / "catalogue.json").write_text(json.dumps({"metrics": CATALOGUE, "model_based": MODEL_BASED,
                                                    "set_piece_key_pass": f"KeyPass with any of {SET_PIECE_Q} (throw-ins count as open play)"},
                                                   indent=1, ensure_ascii=False), encoding="utf-8")
    log(f"v2.1 build: {len(T)} units; new metrics {[c[0] for c in NEW]} ({time.time() - t0:.0f}s)")


def stage_templates():
    t2 = json.loads(v2.TEMPLATES.read_text(encoding="utf-8"))
    R = pd.read_csv(OUT / "reliability.csv")
    rel = {(r.metric, r.group): r for r in R.itertuples()}
    T = pd.read_parquet(OUT / "player_season_metrics.parquet")
    changes = []

    def item(metric, g, reason):
        r = rel[(metric, g)]
        c = CATALOGUE[metric]
        return {"metric": metric, "label": c["label"], "direction": c["direction"],
                "reliability": None if r.reliability != r.reliability else r.reliability, "r": r.r, "r_lo90": r.r_lo90, "r_hi90": r.r_hi90,
                "n": int(r.n), "reliability_label": r.label, "always_shown": False, "note": None, "reason": reason}

    def ok(metric, g, others):
        r = rel.get((metric, g))
        sb = None if r is None or r.reliability != r.reliability else r.reliability
        P = T[T.season.isin(v1.DEV) & (T.group == g) & T.peer]
        corr = {o: abs(P[metric].corr(P[o])) for o in others}
        return sb is not None and sb >= v2.REL_FLOOR and all(v <= v2.REDUNDANT for v in corr.values()), sb, corr

    out = {**t2, "version": "v2.1", "based_on": "config/position_templates_v2.json (unchanged)", "changes": changes}
    # 1. DM/CM Defending: fouls -> interceptions (or ball-winning value)
    g = "DM/CM"
    blocks = out["groups"][g]["blocks"]
    others = [m["metric"] for b in blocks for m in b["chosen"] if m["metric"] != "fouls_p90"]
    for cand in ("interceptions_p90", "ball_winning_value_p90"):
        good, sb, corr = ok(cand, g, others)
        if good:
            break
    d = next(b for b in blocks if b["block"] == "Defending")
    idx = next(i for i, m in enumerate(d["chosen"]) if m["metric"] == "fouls_p90")
    if good:
        d["chosen"][idx] = item(cand, g, f"v2.1: replaces fouls committed; reliability {sb:.2f}, max |r| with the panel "
                                         f"{max(corr.values()):.2f}")
        changes.append({"group": g, "block": "Defending", "removed": "fouls_p90", "added": cand,
                        "why": f"fouls committed is a discipline count, not ball winning; {cand} passes the rule (reliability "
                               f"{sb:.2f} >= 0.4, max |r| {max(corr.values()):.2f} <= 0.85)"})
    else:
        d["chosen"].pop(idx)
        d["unfilled"] = f"only {len(d['chosen'])} of {d['quota']}: interceptions and ball-winning value both fail the rule"
        changes.append({"group": g, "block": "Defending", "removed": "fouls_p90", "added": None,
                        "why": "neither interceptions nor ball-winning value passes the >= 0.4 / |r| <= 0.85 rule"})
    # 2. key passes: open play in panels, set pieces shown separately
    for g, v in out["groups"].items():
        for b in v["blocks"]:
            for i, m in enumerate(b["chosen"]):
                if m["metric"] == "key_passes_p90":
                    b["chosen"][i] = item("key_passes_open_p90", g, "v2.1: open-play key passes replace all key passes "
                                                                     "(set-piece key passes are shown separately)")
                    changes.append({"group": g, "block": b["block"], "removed": "key_passes_p90", "added": "key_passes_open_p90",
                                    "why": "chance creation split into open play (panel) and set pieces (shown separately)",
                                    "reliability_open_play": rel[("key_passes_open_p90", g)].reliability})
        if g != "GK":
            v["shown_separately"] = [item("key_passes_setpiece_p90", g, "set-piece key passes (corners and free kicks), shown "
                                                                        "separately from the open-play panel")]
    # 3. CB note
    out["groups"]["CB"]["note"] = ("1v1 defending (dribbled past per take-on faced) is unreliable from event data and is not shown "
                                   "by default.")
    changes.append({"group": "CB", "note_added": out["groups"]["CB"]["note"],
                    "why": "dribbled past per take-on faced has split-half r <= 0 for CB in v2"})
    out["model_based_in_more_drawer"] = {k: v for k, v in MODEL_BASED.items()}
    TEMPLATES.write_text(json.dumps(out, indent=1, ensure_ascii=False, default=v1._d) + "\n", encoding="utf-8", newline="\n")
    for c in changes:
        log(json.dumps(c, default=v1._d))


def stage_settings():
    import pv_v11 as pv
    rec = {p.relative_to(ROOT).as_posix(): pv.sha_file(p) for p in sorted(OUT.rglob("*")) if p.is_file() and p.name != "output_hashes.json"}
    rec[TEMPLATES.relative_to(ROOT).as_posix()] = pv.sha_file(TEMPLATES)
    out = {"files": rec, "manifest_sha256": hashlib.sha256(json.dumps(rec, sort_keys=True).encode()).hexdigest()}
    (OUT / "output_hashes.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    log(f"{len(rec)} files hashed; manifest {out['manifest_sha256']}")


if __name__ == "__main__":
    {"build": stage_build, "templates": stage_templates, "settings": stage_settings}.get(
        sys.argv[1] if len(sys.argv) > 1 else "", lambda: print(__doc__))()
