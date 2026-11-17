"""xG v1.2: free-kick fix and a model comparison on development data only. 2026-27 is NOT scored.

    python src/xg_v12.py select    steps 1-3 (free-kick fix, candidates A-D, choice); development seasons only
    python src/xg_v12.py final     steps 4-6 (variants, bootstrap, outputs, sense checks, card, config)

2026-27 has been used twice (v1, v1.1). xg-v1.2 writes predictions for it (for the app) but never compares
them with goals. `score_test` refuses any 2026-27 match from rounds 1-10 (and any 2026-27 match whose round
cannot be established); a clean test is pending on matches from round 11 onwards.
v1 and v1.1 code and outputs are not modified; v1.2 writes only to data/model/xg_v1.2/, its section of
docs/model_card_xg.md and (if a new candidate is chosen) config/xg_model.json.
"""
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parent))
import xg_model as v1  # noqa: E402
import xg_v11 as v11  # noqa: E402
from build_player_tables import data_version  # noqa: E402
from xg_features import MODEL_DIR  # noqa: E402

MODEL_VERSION = "xg-v1.2"
OUT = MODEL_DIR / "xg_v1.2"
CONFIG = v1.ROOT / "config" / "xg_model.json"
CARD = v1.CARD
CARD_MARKER = "\n---\n\n# xG v1.2"
TEST_SEASON = "2026-27"
BLOCKED_ROUNDS = 10
TEST_STATUS = "pending: clean test on 2026-27 matches from round 11 onwards, not yet saved"
INNER_FRAC = 0.2
GBM_GRID = [{"max_iter": it, "max_leaf_nodes": lv, "min_samples_leaf": ms, "learning_rate": lr}
            for it in (200, 400, 800) for lv in (4, 8, 12) for ms in (30, 100) for lr in (0.03, 0.1)]
CLOSER = 0.5        # "clearly closer": the distance from goals to the 90% interval is at most half of A's

# --------------------------------------------------------------------------------------- features
def _slug(s):
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")


# Previous event: one indicator per level; "other" (= foul won + none) and "pass" together are the reference
# level, so the merged level has no column of its own and cannot duplicate the free-kick flag. Tried first, on
# development data: (1) "other" as its own level: 99.8% fouls before free kicks, r = 0.97 with the free-kick
# flag, VIF 17.8; (2) "other" alone as the reference (3% of shots): the indicators then sum to "not a free
# kick" (VIF up to 177). With pass + other as the reference every VIF is below 10.
PREV_LEVELS = ["cross", "opp clearance/duel", "opp keeper", "own shot", "own touch/aerial", "regain",
               "set piece pass", "take-on"]                      # reference: pass and other
PREV_BINS = [f"prev_{_slug(l)}" for l in PREV_LEVELS]
FEATURES = {"spline": ["distance_m", "angle_rad"],
            "cat": ["body_part", "situation_v12", "assist_type", "won_by", "shot_zone"],
            "num": ["poss_seconds_log", "poss_passes", "progress_10s", "pressure_3s"],
            "bin": ["first_time", "volley", "individual_play"] + PREV_BINS}
BIG_CHANCE = {"bin": ["big_chance"]}
CONTEXT = {"num": ["minute", "players_for", "players_against"], "bin": ["home"], "cat": ["score_state"]}
BODY_LEVELS = ["head", "left foot", "other"]                     # reference: right foot


INTERACTIONS = {
    "distance x body part": [f"dist_x_body_{_slug(l)}" for l in BODY_LEVELS],
    "distance x previous event": [f"dist_x_prev_{_slug(l)}" for l in PREV_LEVELS],
    "distance x volley": ["dist_x_volley"],
    "six-yard box x pressure": ["sixyard_x_pressure"],
}


def define_free_kick(situation: pd.Series, qsets: pd.Series, prev_event: pd.Series) -> pd.DataFrame:
    """v1.2 free-kick definition. A direct free kick is a shot with the DirectFreekick qualifier, and nothing
    else decides it. 'foul won' (and the one-off 'none') are merged into 'other' in the previous-event
    feature, because a foul before the shot duplicates the free-kick flag."""
    dfk = qsets.map(lambda q: "DirectFreekick" in q).astype(bool)
    sit = situation.where(situation != "direct free kick", "other set piece")
    sit = sit.where(~dfk, "direct free kick")
    prev = prev_event.replace({"foul won": "other", "none": "other"})
    return pd.DataFrame({"direct_free_kick": dfk.values, "situation_v12": sit.values, "prev_event_v12": prev.values},
                        index=situation.index)


def add_interactions(df: pd.DataFrame) -> pd.DataFrame:
    d = df.distance_m.astype(float)
    for l in PREV_LEVELS:
        df[f"prev_{_slug(l)}"] = (df.prev_event_v12 == l)
    for l in BODY_LEVELS:
        df[f"dist_x_body_{_slug(l)}"] = d * (df.body_part == l)
    for l in PREV_LEVELS:
        df[f"dist_x_prev_{_slug(l)}"] = d * (df.prev_event_v12 == l)
    df["dist_x_volley"] = d * df.volley.astype(float)
    df["sixyard_x_pressure"] = (df.shot_zone == "six-yard box") * df.pressure_3s.astype(float)
    return df


def load_shots() -> pd.DataFrame:
    """v1's shot dataset plus the v1.2 free-kick columns and interaction columns (v1's file is not changed)."""
    s = v1.load_shots()
    ev = pd.read_parquet(v1.CLEAN / "events_all.parquet", columns=["event_uid", "qualifiers"],
                         filters=[("event_uid", "in", list(s.event_uid))]).set_index("event_uid")
    q = s.event_uid.map(ev.qualifiers).map(lambda x: {t["type"] for t in json.loads(x)})
    s = pd.concat([s, define_free_kick(s.situation, q, s.prev_event)], axis=1)
    return add_interactions(s)


def dev_frame(s):
    d = s[s.season.isin(v1.DEV) & ~s.is_penalty].reset_index(drop=True)
    return d, d.match_id.map(v1.make_folds(d.match_id)).values


def with_extra(spec: dict, extra: list) -> dict:
    out = {k: list(v) for k, v in spec.items()}
    out.setdefault("num", [])
    out["num"] = out["num"] + [c for c in extra if c not in out["num"]]
    return out


# ------------------------------------------------------------------------------------ test-season guard
class TestSeasonGuard(RuntimeError):
    pass


def blocked_test_matches() -> tuple[set, set]:
    """(blocked, known) 2026-27 match ids: rounds 1-10 plus any rearranged match dated on or before the
    end of round 10. Rounds are inferred from dates as in the QA report."""
    from qa_report import rounds_with_rearranged
    m = pd.read_parquet(v1.CLEAN / "matches_all.parquet", columns=["match_id", "season", "start_time", "home_team", "away_team"])
    m = m[m.season == TEST_SEASON.replace("-", "/20")].rename(columns={"start_time": "date", "home_team": "home",
                                                                        "away_team": "away"})
    r = rounds_with_rearranged(m)
    end10 = pd.to_datetime(r.loc[r["round"] <= BLOCKED_ROUNDS, "date"]).max()
    early = (r["round"] <= BLOCKED_ROUNDS) | (r["round"].isna() & (pd.to_datetime(r.date) <= end10))
    return set(r.loc[early, "match_id"].astype(int)), set(r.match_id.astype(int))


def guard(match_ids, seasons) -> None:
    """Raise if any 2026-27 match is from rounds 1-10, or its round cannot be established."""
    ids = {int(m) for m, s in zip(match_ids, seasons) if s == TEST_SEASON}
    if not ids:
        return
    blocked, known = blocked_test_matches()
    bad = ids & blocked
    unknown = ids - known
    if bad or unknown:
        raise TestSeasonGuard(f"{MODEL_VERSION} may not be scored on 2026-27 rounds 1-{BLOCKED_ROUNDS}: "
                              f"{len(bad)} blocked and {len(unknown)} unknown matches. Test status: {TEST_STATUS}")


def score_test(y, p, match_ids, seasons) -> dict:
    """The only way to compute metrics on 2026-27 for xg-v1.2; guarded."""
    guard(match_ids, seasons)
    return v1.metrics(y, p)


def score_dev(y, p, seasons) -> dict:
    if set(seasons) - set(v1.DEV):
        raise TestSeasonGuard("score_dev is for development seasons only")
    return v1.metrics(y, p)


# ------------------------------------------------------------------------------------------- models
def inner_split(df: pd.DataFrame, seed: int) -> np.ndarray:
    """True for rows of the inner validation matches (20% of the training matches, grouped)."""
    m = np.array(sorted(df.match_id.unique()))
    rng = np.random.default_rng(seed)
    val = set(m[rng.permutation(len(m))[: max(1, int(round(len(m) * INNER_FRAC)))]])
    return df.match_id.isin(val).values


_TUNE_CACHE: dict = {}


def tune_gbm(df: pd.DataFrame, spec, grid=GBM_GRID, seed=v1.SEED + 11) -> tuple[dict, list]:
    """Pick GBM settings on an inner split of `df` only (df must be training data)."""
    key = (hash(tuple(sorted(df.match_id.unique()))), json.dumps(spec, sort_keys=True), len(grid))
    if key in _TUNE_CACHE:
        return _TUNE_CACHE[key]
    val = inner_split(df, seed)
    tr, va = df[~val], df[val]
    rows = []
    for p in grid:
        m = v1.GBMModel([spec], **p).fit(tr)
        rows.append({**p, "inner_log_loss": v1.metrics(va.goal.values, m.predict(va))["log_loss"]})
    best = min(rows, key=lambda r: (r["inner_log_loss"], r["max_iter"], r["max_leaf_nodes"]))
    out = ({k: best[k] for k in grid[0]}, rows)
    _TUNE_CACHE[key] = out
    return out


class TunedGBM:
    """C: monotonic HistGradientBoosting, settings tuned on an inner split of the training data."""
    kind = "gradient boosting, tuned inside each training fold"

    def __init__(self, spec, params=None, calibrate=None, seed=v1.SEED + 11):
        self.spec, self.params, self.calibrate, self.seed = spec, params, calibrate, seed

    def fit(self, df):
        self.seen_matches = set(df.match_id)
        if self.params is None:
            self.params_used, _ = tune_gbm(df, self.spec, seed=self.seed)
        else:
            self.params_used = self.params
        self.cal = None
        if self.calibrate:
            val = inner_split(df, self.seed)
            self.cal_matches = set(df.match_id[val])
            m = v1.GBMModel([self.spec], **self.params_used).fit(df[~val])
            raw = m.predict(df[val])
            if self.calibrate == "isotonic":
                self.cal = IsotonicRegression(y_min=1e-3, y_max=1 - 1e-3, out_of_bounds="clip").fit(raw, df.goal.values[val])
            else:
                self.cal = LogisticRegression(C=1e6, max_iter=1000).fit(v1.logit(raw)[:, None], df.goal.values[val])
        self.model = v1.GBMModel([self.spec], **self.params_used).fit(df)
        return self

    def predict(self, df):
        p = self.model.predict(df)
        if self.cal is None:
            return p
        if self.calibrate == "isotonic":
            return self.cal.predict(p)
        return self.cal.predict_proba(v1.logit(p)[:, None])[:, 1]


# ---------------------------------------------------------------------------------------- reporting
def summary(name, per_fold, oof, d) -> dict:
    s = score_dev(d.goal.values, oof, d.season)
    return {"candidate": name, "fold_ll": per_fold.sort_values("fold").log_loss.tolist(), "pooled_ll": s["log_loss"],
            "brier": s["brier"], "auc": s["auc"], "pooled_ece": s["ece"]}


def gap(row) -> float:
    """Distance of goals from the 90% interval (0 if inside)."""
    return max(row["lo90"] - row["goals"], row["goals"] - row["hi90"], 0.0)


def choose(cands: list, highs: dict) -> tuple[str, list]:
    """Best pooled log loss among candidates meeting (i) better than A in >= 4 of 5 folds, (ii) pooled
    ECE no worse than A's, (iii) 0.4-0.6 and 0.6-0.8 goals inside the 90% interval or at most half as far
    from it as A's. Otherwise A."""
    A = next(c for c in cands if c["candidate"] == "A")
    hA = highs["A"]
    rows = []
    for c in cands:
        if c["candidate"] == "A":
            continue
        folds = int((np.array(c["fold_ll"]) < np.array(A["fold_ll"])).sum())
        h = highs[c["candidate"]]
        iii = []
        for b in ("0.4-0.6", "0.6-0.8"):
            rc = h[(h.bin == b) & (h.split == "all")].iloc[0]
            ra = hA[(hA.bin == b) & (hA.split == "all")].iloc[0]
            iii.append(gap(rc) == 0 or gap(rc) <= CLOSER * gap(ra))
        r = {"candidate": c["candidate"], "folds_better_than_A": folds, "i": folds >= 4,
             "ii": c["pooled_ece"] <= A["pooled_ece"], "iii": all(iii), "pooled_ll": c["pooled_ll"]}
        r["meets_all"] = r["i"] and r["ii"] and r["iii"]
        rows.append(r)
    ok = [r for r in rows if r["meets_all"]]
    best = min(ok, key=lambda r: r["pooled_ll"])["candidate"] if ok else "A"
    return best, rows


# ------------------------------------------------------------------------------------- stage: select
def stage_select() -> dict:
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    version = data_version()
    shots = load_shots()
    d, fold_of = dev_frame(shots)
    y = d.goal.values

    def cv(name, factory):
        pf, oof, trained = v1.cross_validate(factory, d, fold_of)
        print(f"  {name}: pooled LL {score_dev(y, oof, d.season)['log_loss']:.5f} ({time.time() - t0:.0f}s)", flush=True)
        return summary(name, pf, oof, d), oof

    # step 1: free-kick fix
    v11_oof = pd.read_parquet(MODEL_DIR / "xg_v1.1" / "oof_dev.parquet").set_index("event_uid").xg_oof
    A_sum, A_oof = cv("A", lambda: v1.LogitModel([FEATURES]))
    odd = d[d.direct_free_kick & (d.prev_event != "foul won")].copy()
    odd["xg_v1.1"] = odd.event_uid.map(v11_oof).values
    odd["xg_v1.2_A"] = A_oof[odd.index]
    n_odd_all = int((shots.direct_free_kick & (shots.prev_event != "foul won") & ~shots.is_penalty).sum())
    pairs, vif = v11.overlap(FEATURES, d)

    # step 2B: interactions, each kept only if log loss falls in all 5 folds
    spec_B, cur, inter_log = dict(FEATURES), A_sum, []
    for name, cols in INTERACTIONS.items():
        trial = with_extra(spec_B, cols)
        s, oof = cv(f"B + {name}", lambda t=trial: v1.LogitModel([t]))
        delta = np.array(s["fold_ll"]) - np.array(cur["fold_ll"])
        keep = bool((delta < 0).all())
        inter_log.append({"interaction": name, "fold_delta": delta.tolist(), "folds_better": int((delta < 0).sum()),
                          "pooled_ll": s["pooled_ll"], "pooled_ece": s["pooled_ece"], "kept": keep})
        if keep:
            spec_B, cur = trial, s
    B_sum, B_oof = cv("B", lambda: v1.LogitModel([spec_B]))
    # step 2C/D: nested tuning per outer fold
    C_sum, C_oof = cv("C", lambda: TunedGBM(FEATURES))
    fold_params = {}
    for f in range(v1.N_FOLDS):
        p, rows = tune_gbm(d[fold_of != f], FEATURES)
        fold_params[f] = {"params": p, "best_inner_log_loss": min(r["inner_log_loss"] for r in rows)}
    D1_sum, D1_oof = cv("D-isotonic", lambda: TunedGBM(FEATURES, calibrate="isotonic"))
    D2_sum, D2_oof = cv("D-Platt", lambda: TunedGBM(FEATURES, calibrate="platt"))
    for s, n in ((B_sum, "B"), (C_sum, "C"), (D1_sum, "D-isotonic"), (D2_sum, "D-Platt")):
        s["candidate"] = n
    cands = [A_sum, B_sum, C_sum, D1_sum, D2_sum]
    oofs = {"A": A_oof, "B": B_oof, "C": C_oof, "D-isotonic": D1_oof, "D-Platt": D2_oof}
    highs = {k: v11.high_xg_check(d, v) for k, v in oofs.items()}
    chosen, checks = choose(cands, highs)
    if chosen == "A":
        failed = {r["candidate"]: [c for c in ("i", "ii", "iii") if not r[c]] for r in checks}
        reason = "No candidate met all three conditions; kept A. Failed: " + "; ".join(
            f"{k}: {', '.join(v)}" for k, v in failed.items()) + "."
    else:
        r = next(r for r in checks if r["candidate"] == chosen)
        reason = (f"Chose {chosen}: best pooled log loss among candidates meeting all three conditions "
                  f"(better than A in {r['folds_better_than_A']}/5 folds, pooled ECE no worse, high-xG bins inside or"
                  f" clearly closer to the interval).")
    print("  " + reason, flush=True)
    settings = {"model_version": MODEL_VERSION, "data_version": version, "seed": v1.SEED, "chosen": chosen,
                "features": spec_B if chosen == "B" else FEATURES, "test_status": TEST_STATUS}
    if chosen.startswith(("C", "D")):
        settings["gbm_params"], _ = tune_gbm(d, FEATURES)                    # final settings: inner split of all dev
        settings["calibrate"] = {"C": None, "D-isotonic": "isotonic", "D-Platt": "platt"}[chosen]
    pd.DataFrame({"event_uid": d.event_uid, "season": d.season, "match_id": d.match_id, "fold": fold_of, "goal": y,
                  **{f"xg_{k}": v for k, v in oofs.items()}}).to_parquet(OUT / "oof_candidates.parquet", index=False)
    res = {"settings": settings, "n_dev_shots": len(d), "free_kick": {
               "n_dfk_dev": int(d.direct_free_kick.sum()), "n_odd_dev": len(odd), "n_odd_all_seasons": n_odd_all,
               "odd": odd[["event_uid", "season", "match_id", "minute", "player_name", "team", "prev_event", "prev_event_v12",
                           "situation_v12", "distance_m", "goal", "xg_v1.1", "xg_v1.2_A"]].to_dict("records"),
               "overlap_pairs": pairs.to_dict("records"), "vif": vif.to_dict("records")},
           "interactions": inter_log, "spec_B": spec_B, "candidates": cands, "fold_params": fold_params,
           "high_xg": {k: v.to_dict("records") for k, v in highs.items()}, "checks": checks, "chosen": chosen,
           "reason": reason, "seconds": round(time.time() - t0, 1)}
    (OUT / "settings.json").write_text(json.dumps(settings, indent=1, sort_keys=True, default=str), encoding="utf-8")
    (OUT / "dev_results.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    return res


# -------------------------------------------------------------------------------------- stage: final
def factory(settings, extra=None):
    spec = settings["features"]
    if extra:
        spec = {k: list(v) for k, v in spec.items()}
        for k, v in extra.items():
            spec[k] = spec.get(k, []) + v
    if settings["chosen"] in ("A", "B"):
        return lambda: v1.LogitModel([spec])
    return lambda: TunedGBM(spec, params=settings["gbm_params"], calibrate=settings.get("calibrate"))


def oof_factory(settings, extra=None):
    """Out-of-fold variants: for boosting, settings are re-tuned inside each training fold (on the main
    features), exactly as the main candidate was evaluated."""
    if settings["chosen"] in ("A", "B"):
        return factory(settings, extra)
    spec = {k: list(v) for k, v in settings["features"].items()}
    for k, v in (extra or {}).items():
        spec[k] = spec.get(k, []) + v

    class Fold(TunedGBM):
        def fit(self, df):
            self.params, _ = tune_gbm(df, settings["features"])
            return super().fit(df)
    return lambda: Fold(spec, calibrate=settings.get("calibrate"))


def bootstrap(d, allnp, make, pens, n=v1.N_BOOT, seed=v1.SEED + 1):
    rng = np.random.default_rng(seed)
    mids = np.array(sorted(d.match_id.unique()))
    rows_of = {m: np.flatnonzero(d.match_id.values == m) for m in mids}
    pos = d.match_id.map({m: i for i, m in enumerate(mids)}).values
    pen_rows = {m: g.goal.values for m, g in pens.groupby("match_id")}
    boot, oob, pen_boot = np.empty((n, len(allnp))), np.zeros((n, len(d)), bool), np.empty(n)
    for b in range(n):
        pick = rng.integers(0, len(mids), len(mids))
        idx = np.concatenate([rows_of[mids[j]] for j in pick])
        boot[b] = make().fit(d.iloc[idx]).predict(allnp)
        drawn = np.zeros(len(mids), bool)
        drawn[pick] = True
        oob[b] = ~drawn[pos]
        pg = [pen_rows[mids[j]] for j in pick if mids[j] in pen_rows]
        pen_boot[b] = np.concatenate(pg).mean() if pg else 0.0
        if b % 20 == 19:
            print(f"    bootstrap {b + 1}/{n}", flush=True)
    return boot, oob, pen_boot


def stage_final() -> dict:
    t0 = time.time()
    version = data_version()
    settings = json.loads((OUT / "settings.json").read_text(encoding="utf-8"))
    dev = json.loads((OUT / "dev_results.json").read_text(encoding="utf-8"))
    shots = load_shots()
    d, fold_of = dev_frame(shots)
    test = shots[shots.season == TEST_SEASON].pipe(lambda s: s[~s.is_penalty]).reset_index(drop=True)
    cand = pd.read_parquet(OUT / "oof_candidates.parquet")
    assert (cand.event_uid.values == d.event_uid.values).all()
    xg_oof = cand[f"xg_{settings['chosen']}"].values

    # variants, out-of-fold on development data
    _, bc_oof, _ = v1.cross_validate(oof_factory(settings, BIG_CHANCE), d, fold_of)
    _, cx_oof, _ = v1.cross_validate(oof_factory(settings, CONTEXT), d, fold_of)
    print(f"  variants out-of-fold ({time.time() - t0:.0f}s)", flush=True)
    # final models on all development data; 2026-27 predicted for the app, NOT scored
    main = factory(settings)().fit(d)
    bcm = factory(settings, BIG_CHANCE)().fit(d)
    cxm = factory(settings, CONTEXT)().fit(d)
    pt, pbc, pcx = main.predict(test), bcm.predict(test), cxm.predict(test)

    pens = shots[shots.season.isin(v1.DEV) & shots.is_penalty]
    pen_rate = pens.goal.mean()
    allnp = pd.concat([d, test], ignore_index=True)
    boot, oob, pen_boot = bootstrap(d, allnp, factory(settings), pens)
    print(f"  bootstrap done ({time.time() - t0:.0f}s)", flush=True)
    point = np.concatenate([xg_oof, pt])
    nd = len(d)
    lo, hi = np.empty(len(allnp)), np.empty(len(allnp))
    for i in range(nd):
        lo[i], hi[i] = np.percentile(boot[oob[:, i], i], [5, 95])
    lo[nd:], hi[nd:] = np.percentile(boot[:, nd:], [5, 95], axis=0)
    lb = v1.logit(boot)
    draws_p = 1 / (1 + np.exp(-(v1.logit(point) + lb - lb.mean(0))))
    status = np.where(allnp.season == TEST_SEASON, "not evaluated", "out-of-fold")
    pen_rows = shots[shots.is_penalty]
    pen_lo, pen_hi = np.percentile(pen_boot, [5, 95])
    pred = pd.concat([
        pd.DataFrame({"event_uid": allnp.event_uid, "season": allnp.season, "xg": point, "xg_lo": lo, "xg_hi": hi,
                      "xg_bigchance": np.concatenate([bc_oof, pbc]), "xg_context": np.concatenate([cx_oof, pcx]),
                      "eval_status": status}),
        pd.DataFrame({"event_uid": pen_rows.event_uid, "season": pen_rows.season, "xg": pen_rate, "xg_lo": pen_lo,
                      "xg_hi": pen_hi, "xg_bigchance": pen_rate, "xg_context": pen_rate,
                      "eval_status": np.where(pen_rows.season == TEST_SEASON, "not evaluated", "penalty: training rate")})],
        ignore_index=True)
    pred["model_version"], pred["data_version"] = MODEL_VERSION, version
    pred = pred.sort_values(["season", "event_uid"]).reset_index(drop=True)
    pred.to_parquet(OUT / "xg_shot_predictions.parquet", index=False)

    # tables; for 2026-27 every goals-vs-xG column is blank ("not evaluated")
    sims = v1.simulate(draws_p, np.random.default_rng(v1.SEED + 2))
    player = v11.finishing_table(shots, allnp, point, draws_p, sims, pred, version)
    team_season = v11.add_bigchance_totals(v1.team_season_xg(allnp, point, draws_p, sims, shots, pred, version),
                                           allnp, pred, ["season", "team_id"], "npxg_bigchance")
    team_match = v11.add_team_match_bigchance(v1.team_match_xg(shots, pred, version), shots, pred)
    blank = ["np_goals_minus_xg", "gmx_lo", "gmx_hi", "gap_beyond_noise"]
    for t in (player, team_season, team_match):
        t["model_version"] = MODEL_VERSION
        t["eval_status"] = np.where(t.season == TEST_SEASON, "not evaluated", "development")
        for c in blank:
            if c in t:
                t[c] = t[c].astype(object).where(t.season != TEST_SEASON, None)
    player.to_parquet(OUT / "player_season_xg.parquet", index=False)
    team_season.to_parquet(OUT / "team_season_xg.parquet", index=False)
    team_match.to_parquet(OUT / "team_match_xg.parquet", index=False)

    # explainability for a tree model
    expl = None
    if settings["chosen"] not in ("A", "B"):
        gb = main.model.gb
        X, _ = main.model._X(d)
        names = [c for k in ("spline", "num", "bin") for c in settings["features"].get(k, [])] + settings["features"].get("cat", [])
        pi = permutation_importance(gb, X, d.goal.values, scoring="neg_log_loss", n_repeats=5, random_state=v1.SEED)
        expl = pd.DataFrame({"feature": names, "importance_mean": pi.importances_mean, "importance_sd": pi.importances_std}
                            ).sort_values("importance_mean", ascending=False)
        expl.to_parquet(OUT / "feature_importance.parquet", index=False)

    # sense checks, development seasons only
    dev_pred = pred[pred.season.isin(v1.DEV)]
    dev_shots = shots[shots.season.isin(v1.DEV)]
    sense = v1.sense_checks(dev_shots, dev_pred, player[player.season.isin(v1.DEV)])
    sense = sense.replace("# xG sense checks (reported, not tuned on)",
                          "# xG v1.2 sense checks (development seasons only; reported, not tuned on)")
    sense = sense.replace("(non-penalty, all seasons)", "(non-penalty, development seasons)")
    changes = biggest_changes(d, xg_oof, settings)
    sense += "\n## 10 shots whose xG changed most from v1.1 (development, out-of-fold)\n\n" + v1._md(changes, 3) + "\n"
    (OUT / "sense_checks.md").write_text(sense, encoding="utf-8")
    final = {"test_status": TEST_STATUS, "variants_dev": {
                 "main": score_dev(d.goal.values, xg_oof, d.season), "bigchance": score_dev(d.goal.values, bc_oof, d.season),
                 "context": score_dev(d.goal.values, cx_oof, d.season)},
             "calibration_dev": v1.calibration_table(d.goal, xg_oof).reset_index().to_dict("records"),
             "biggest_changes": changes.to_dict("records"), "seconds": round(time.time() - t0, 1)}
    PLOTS = OUT / "plots"
    PLOTS.mkdir(exist_ok=True)
    v1.calibration_plot(d.goal, xg_oof, f"v1.2 ({settings['chosen']}), development seasons, out-of-fold",
                        PLOTS / "calibration_dev_oof.png")
    (OUT / "final_results.json").write_text(json.dumps(final, indent=1, default=float), encoding="utf-8")
    switched = update_config(settings)
    write_card_section(dev, final, settings, switched, expl)
    return final


def biggest_changes(d, xg_oof, settings) -> pd.DataFrame:
    """The 10 development shots whose out-of-fold xG moved most from v1.1, with the features whose logit
    contributions moved most. Both contributions come from the models that actually scored the shot: v1.1's
    and v1.2's logistic models fitted on the four other folds."""
    old = pd.read_parquet(MODEL_DIR / "xg_v1.1" / "oof_dev.parquet").set_index("event_uid").xg_oof
    m = pd.read_parquet(v1.CLEAN / "matches_all.parquet", columns=["match_id", "home_team", "away_team"])
    fold_of = d.match_id.map(v1.make_folds(d.match_id)).values
    t = d.assign(xg_old=d.event_uid.map(old).values, xg_new=xg_oof, fold=fold_of)
    t["change"] = t.xg_new - t.xg_old
    top = t.reindex(t.change.abs().sort_values(ascending=False).index).head(10).copy()
    v11_spec = json.loads((MODEL_DIR / "xg_v1.1" / "settings.json").read_text())["features"]
    new_spec = settings["features"] if settings["chosen"] in ("A", "B") else FEATURES

    def contrib(model, rows):
        c = pd.DataFrame(model.design.transform(rows) * model.lr.coef_[0], columns=model.design.names, index=rows.index)
        alias = {"situation": "situation_v12", "prev_event": "prev_event_v12"}
        grp = {n: alias.get(n.split("=")[0].split("_ns")[0], n.split("=")[0].split("_ns")[0]) for n in c.columns}
        grp = {n: ("prev_event_v12" if g in PREV_BINS else g) for n, g in grp.items()}
        grp = {n: ("interactions" if g.startswith(("dist_x", "sixyard_x")) else g) for n, g in grp.items()}
        return c.T.groupby(grp).sum().T
    reasons = {}
    for f, rows in top.groupby("fold"):
        tr = d[fold_of != f]
        co = contrib(v1.LogitModel([v11_spec]).fit(tr), rows)
        cn = contrib(v1.LogitModel([new_spec]).fit(tr), rows)
        diff = cn.sub(co, fill_value=0)
        for i in rows.index:
            r = diff.loc[i].sort_values(key=abs, ascending=False).head(3)
            txt = f"fold {f + 1}: " + "; ".join(f"{k} {v:+.2f}" for k, v in r.items())
            if settings["chosen"] not in ("A", "B"):
                txt = "boosting replaces the logistic model; logistic refit shows " + txt
            reasons[i] = txt
    top["moved_by (logit change, scoring fold models)"] = [reasons[i] for i in top.index]
    top["match"] = top.match_id.map(dict(zip(m.match_id, m.home_team + " v " + m.away_team)))
    return top[["season", "match", "minute", "player_name", "team", "situation_v12", "prev_event", "body_part", "distance_m",
                "xg_old", "xg_new", "change", "moved_by (logit change, scoring fold models)"]].rename(
        columns={"xg_old": "xg_v1.1", "xg_new": "xg_v1.2"}).reset_index(drop=True)


def update_config(settings) -> bool:
    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    cfg["models"][MODEL_VERSION] = {**cfg["models"].get(MODEL_VERSION, {}),
        "dir": "data/model/xg_v1.2", "predictions": "data/model/xg_v1.2/xg_shot_predictions.parquet",
        "player_season": "data/model/xg_v1.2/player_season_xg.parquet",
        "team_match": "data/model/xg_v1.2/team_match_xg.parquet", "team_season": "data/model/xg_v1.2/team_season_xg.parquet",
        "card": "docs/model_card_xg.md#xg-v12", "finishing_column": "xg", "analysis_only_columns": ["xg_bigchance"],
        "chosen_candidate": settings["chosen"], "test_status": TEST_STATUS}
    switched = settings["chosen"] != "A"
    if switched:
        cfg["current"] = MODEL_VERSION
    CONFIG.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8", newline="\n")
    return switched


def write_card_section(dev, final, settings, switched, expl):
    md = v1._md
    fk = dev["free_kick"]
    odd = pd.DataFrame(fk["odd"])
    odd_t = odd[["season", "minute", "player_name", "team", "prev_event", "prev_event_v12", "distance_m", "goal", "xg_v1.1",
                 "xg_v1.2_A"]]
    vif = pd.DataFrame(fk["vif"])
    inter = pd.DataFrame(dev["interactions"])
    inter_t = pd.DataFrame({"interaction": inter.interaction,
                            **{f"fold {i + 1} Δ": inter.fold_delta.map(lambda v, i=i: f"{v[i]:+.5f}") for i in range(5)},
                            "folds better": inter.folds_better.map(lambda v: f"{v}/5"),
                            "kept": inter.kept.map({True: "yes", False: "no"})})
    c = pd.DataFrame(dev["candidates"])
    cand_t = pd.DataFrame({"candidate": c.candidate, **{f"fold {i + 1} LL": c.fold_ll.map(lambda v, i=i: v[i]) for i in range(5)},
                           "pooled LL": c.pooled_ll, "Brier": c.brier, "AUC": c.auc, "pooled ECE": c.pooled_ece})
    chk = pd.DataFrame(dev["checks"])
    fp = pd.DataFrame([{"fold": int(k) + 1, **v["params"], "inner LL": v["best_inner_log_loss"]} for k, v in dev["fold_params"].items()])
    lines = ["", "---", "", "# xG v1.2", "",
             f"- **Model version:** {MODEL_VERSION}; v1 and v1.1 above and their outputs are unchanged.",
             f"- **Data version:** {settings['data_version']}",
             f"- **Test status:** {TEST_STATUS}. 2026-27 was scored for v1 and again for v1.1, so it is not used here.",
             f"  src/xg_v12.py refuses to score any 2026-27 match from rounds 1-{BLOCKED_ROUNDS} for {MODEL_VERSION}."
             " 2026-27 predictions are stored for the app and marked \"not evaluated\".",
             "- **Every choice below was made on development data** (2024-25 and 2025-26), same 5 grouped folds and seed.", "",
             "## Free-kick fix", "",
             "- A direct free kick is defined only by the DirectFreekick qualifier on the shot. (The situation feature"
             " already matched the qualifier exactly; the definition is now explicit in code and tested.)",
             "- \"foul won\" is no longer a level of the previous-event feature: it is merged into \"other\" (with the single",
             "  \"none\" case), because a foul just before the shot duplicates the free-kick flag (v1.1: r = 0.97, VIF 17.8).",
             "  Merging alone did not help: \"other\" then held 99.8% fouls before free kicks and kept its own column, so the",
             "  pair stayed at r = 0.97 / VIF 17.8 and the free-kick coefficient still swung between folds (-1.9 to +1.5,",
             "  offset by +2.7 to -0.6 on \"other\"). Making \"other\" alone the reference level was tried next: it is only 3% of",
             "  shots, so the remaining indicators sum to \"not a free kick\" and their VIFs reach 177. So \"other\" is merged",
             "  into the reference level together with \"pass\": the previous event is coded as one indicator per level",
             "  except pass/other (v1's design code is not changed). A free kick after a foul now carries only the",
             "  free-kick flag; its coefficient is +0.72 to +1.17 across the 5 training folds.",
             f"- {fk['n_odd_dev']} development shots ({fk['n_odd_all_seasons']} in all seasons) are direct free kicks that follow"
             " a pass or touch, not a foul. They stay direct free kicks; their previous event keeps its own level. In",
             "  v1.1 the unstable free-kick coefficient, offset by \"foul won\", gave some of them xG near zero:", "",
             md(odd_t, 3), "",
             "VIF after the fix (design with raw distance and angle; top 8):", "", md(vif.head(8), 2), "",
             ("No pair of columns has |r| > 0.8." if not fk["overlap_pairs"] else md(pd.DataFrame(fk["overlap_pairs"]), 3)), "",
             "## Candidates (development, out-of-fold)", "",
             "- **A**: v1.1's logistic regression, refitted after the fix (BASE + G3 + G1 without rebound).",
             "- **B**: A plus interactions, each added only if it lowers log loss in all 5 folds:", "", md(inter_t), "",
             "- **C**: HistGradientBoosting (xG non-increasing in distance), settings tuned inside each outer training fold on",
             f"  an inner split (20% of the training matches held out), over {len(GBM_GRID)} settings: 200/400/800 trees,",
             "  4/8/12 leaves, minimum leaf 30/100, learning rate 0.03/0.1. The outer fold is never seen by tuning.", "",
             md(fp, 4), "",
             "- **D**: C with calibration fitted inside each training fold: the tuned model is fitted on the inner",
             "  training part, the calibrator (isotonic, or Platt on the logit) on its inner validation part, then the",
             "  model is refitted on the whole training fold and the calibrator applied.", "",
             md(cand_t, 5), "",
             "## High-xG check per candidate (90% interval of goals from the predicted probabilities)", ""]
    for k, rows in dev["high_xg"].items():
        h = pd.DataFrame(rows)
        lines += [f"**{k}**", "", md(h, 2), ""]
    lines += ["## Decision", "",
              "Rule: the best pooled log loss among candidates that (i) beat A in at least 4 of 5 folds, (ii) have pooled",
              "ECE no worse than A's, and (iii) have goals inside the 90% interval in the 0.4-0.6 and 0.6-0.8 bins, or at",
              f"most {CLOSER:.0%} of A's distance from it (\"clearly closer\"). Otherwise A.", "",
              md(chk.assign(**{c: chk[c].map({True: "yes", False: "no"}) for c in ("i", "ii", "iii", "meets_all")}), 5), "",
              f"**Decision: {dev['chosen']}.** {dev['reason']}", "",
              "Note: with the first free-kick coding (\"other\" as its own column, VIF 17.8), C beat A in 4 of 5 folds and",
              "met all three conditions (pooled log loss 0.27992 vs 0.28145). After the fix, A improves in every fold and",
              "C beats it in only 3 of 5, so the decision changed to A. Part of C's earlier advantage was the collinear",
              "free-kick pair, which trees are not hurt by.", "",
              current_line(switched), "",
              "## Variants (development, out-of-fold)", "",
              "- xg (main); xg_bigchance: main + the big-chance label, analysis only and never used for finishing ratings (a",
              "  human judgment that may be influenced by how the chance ended); xg_context: main + CONTEXT.", "",
              md(pd.DataFrame([{"variant": k, **v} for k, v in final["variants_dev"].items()]), 5), "",
              f"Intervals: {v1.N_BOOT} bootstrap refits by match with the chosen settings (no re-tuning per refit).", ""]
    if expl is not None:
        lines += ["Explainability: SHAP is not installed (no network), so permutation importance (log loss, 5 repeats) of",
                  "the final model is saved in data/model/xg_v1.2/feature_importance.parquet. It is global, not per shot.", "",
                  md(expl, 5), ""]
    lines += ["Development calibration (pooled out-of-fold):", "",
              md(pd.DataFrame(final["calibration_dev"]).rename(columns={"index": "bin"}), 3), "",
              "## Outputs", "",
              "- data/model/xg_v1.2/xg_shot_predictions.parquet: development seasons out-of-fold; 2026-27 from the final model",
              "  fitted on all development data, eval_status \"not evaluated\" (stored for the app, not compared with goals)",
              "- player_season_xg, team_match_xg, team_season_xg as in v1.1; for 2026-27 the goals-minus-xG columns are blank",
              "- sense checks (development seasons only): data/model/xg_v1.2/sense_checks.md", ""]
    lines += known_limits_and_preregistration(dev)
    head = CARD.read_text(encoding="utf-8").split(CARD_MARKER)[0].rstrip("\n").removesuffix("\n---").rstrip("\n")
    CARD.write_text(head + "\n" + "\n".join(lines), encoding="utf-8", newline="\n")


def current_line(switched) -> str:
    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    if cfg["current"] == MODEL_VERSION:
        return (f"config/xg_model.json: current = {MODEL_VERSION} (candidate {cfg['models'][MODEL_VERSION]['chosen_candidate']},"
                f" since {cfg.get('current_since', '?')}). Reason: {cfg.get('current_reason', '')}. The step 3 rule alone"
                " kept A without switching (A is not a new candidate); the switch was decided afterwards on this reason.")
    return f"config/xg_model.json: current = {cfg['current']}; {MODEL_VERSION} is listed but not current."


def known_limits_and_preregistration(dev) -> list:
    """Known limits from the development high-xG check, and the pre-registered test (config/xg_preregistration.json)."""
    h = pd.DataFrame(dev["high_xg"]["A"])
    h = h[(h.split == "all") & h.bin.isin(["0.4-0.6", "0.6-0.8"])]
    g, p = h.goals.sum(), h.predicted.sum()
    per = "; ".join(f"{r.bin}: {r.goals:.0f} goals vs {r.predicted:.1f} predicted" for r in h.itertuples())
    pre = json.loads((v1.ROOT / "config" / "xg_preregistration.json").read_text(encoding="utf-8"))
    dp = pre["candidates"]["D-Platt"]["gbm_params"]
    at = pre["data_at_registration"]
    return [
        "## Known limits (v1.2)", "",
        f"- Shots rated 0.4-0.8 are over-predicted by about 10% in development (out-of-fold, candidate A): {per};",
        f"  together {g:.0f} goals vs {p:.1f} predicted, {(p - g) / g * 100:.0f}% more than scored ({(p - g) / p * 100:.0f}% of the",
        "  predicted total). Both bins are outside their 90% intervals; the 0.8-1.0 bin is within. Mostly right-foot and",
        "  non-rebound shots. Calibrated boosting (D-Platt) fixes these bins but beat A in only 3 of 5 folds.",
        "- Unchanged from v1 and v1.1: no defender or goalkeeper positions; big chance is a human label (analysis only).", "",
        "## Pre-registered test", "",
        f"**Registered {pre['registered']}**, before any 2026-27 match from round 11 onwards existed in this project: the",
        f"data ({at['data_version']}) then held {at['season_2026_27_matches_saved']} matches of 2026-27, rounds {at['rounds_saved']},"
        f" the last on {at['last_match_date']}. The machine-readable record is config/xg_preregistration.json.", "",
        "- **Test set:** 2026-27 matches from round 11 onwards (rounds inferred from dates as in the QA report;",
        "  rearranged matches dated after the end of round 10 included), saved and passing verification; non-penalty",
        "  shots, own goals excluded. The xg-v1.2 guard refuses rounds 1-10.",
        "- **When:** once, as soon as at least 50 such matches are saved. Not before, and never again.",
        "- **Candidates**, each fitted once on all development data (2024-25 and 2025-26), settings fixed now:",
        f"  - A: xg-v1.2 as in data/model/xg_v1.2/settings.json (SHA-256 {pre['candidates']['A']['settings_sha256'][:16]}...).",
        f"  - D-Platt: the same features; HistGradientBoosting with xG non-increasing in distance, {dp['max_iter']} trees,"
        f" {dp['max_leaf_nodes']} leaves, minimum leaf {dp['min_samples_leaf']}, learning rate {dp['learning_rate']} (tuned on",
        "    an inner split of the development data, 20% of matches, seed 20252); Platt calibration fitted on that inner",
        "    validation split; the model then refitted on all development data.",
        "- **Rule** (step 3's three conditions, on one test set): the test matches are split into 5 groups by match",
        "  (seeded as the development folds, seed 20241). D-Platt becomes current only if (i) its log loss is lower than",
        "  A's in at least 4 of the 5 groups, (ii) its pooled ECE (10 equal-width bins) is no worse than A's, and (iii) in",
        "  the 0.4-0.6 and 0.6-0.8 bins its goals are inside the 90% interval, or at most half as far from it as A's.",
        "  Otherwise A stays current. The result is reported whichever way it goes.",
        "- **Frozen:** no change to features, settings, code paths or this rule before the test; any change voids the",
        "  registration and it must be made again before new data is seen.", ""]


def main() -> int:
    stage = sys.argv[1] if len(sys.argv) > 1 else ""
    if stage == "select":
        r = stage_select()
        print(json.dumps({"chosen": r["chosen"], "reason": r["reason"]}, indent=1))
    elif stage == "final":
        stage_final()
    else:
        print(__doc__)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
