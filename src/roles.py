"""Player roles (roles-v1): what a player does and where, not how well.

    python src/roles.py counts    player-match counts (on-ball / defensive grids, action mix, pass profile)
    python src/roles.py select    k = 6..14: BIC and stability over 50 match-bootstrap resamples (saved per resample)
    python src/roles.py final     chosen k: season and match memberships, centroids, report, settings + hash
    python src/roles.py check     frozen model files unchanged (hashes recorded before this work)

UNITS: player x season x team with >= 900 outfield minutes. Goalkeepers (most minutes listed GK) are their own fixed
role and are not clustered. The space and the mixture are fitted on the development seasons (2024-25, 2025-26);
2026-27 units (rounds 1-10 only) are projected into it.

NO value or outcome columns: nothing from possession value, xG, xPass/PCOE, goals or results is read. Inputs are the
pv-v1 action table (types, locations; carries inferred), the xPass pass table (pass flags and coordinates only, never
predictions), Aerial events and touches from events_all, and minutes and positions from player_match.

COORDINATES: metres, 105 x 68, in the acting team's attacking frame (the team attacks left to right; y = 68 is the
team's left touchline, y = 0 its right).

FEATURES per unit (from summed counts):
  (a) on-ball grid: share of on-ball actions (pass, cross, carry start, take-on, non-penalty shot, throw-in, free kick,
      corner) in a 6 x 3 grid (x bins of 17.5 m; y thirds right / centre / left);
  (b) defensive grid: share of tackles (incl. challenges), interceptions, ball recoveries, blocks and clearances in
      the same grid;
  (c) action mix per 90: short passes (open play, not long, not cross), long passes, open-play crosses, through
      balls, inferred carries, take-ons, non-penalty shots, aerial duels; defensive actions per 1,000 opponent
      touches while the player was on the pitch (possession-adjusted);
  (d) pass profile (open-play passes): share played forward; mean forward progression of completed passes (m, end
      x minus start x, floored at 0); share completed into the final third (end x >= 70); share completed into the
      box. End points are used for completed passes only (a failed pass's end point is where it was stopped).
METHOD: grids are shares (already on one scale) -> NMF each (components: the smallest n in 2..10 reaching R^2 >= 0.90
against the column-mean model); (c)+(d) standardised -> PCA keeping 90% of variance; all components standardised ->
Gaussian mixture (diagonal covariance, 10 initialisations, seed 20241), k = 6..14.
K RULE: the smallest k whose BIC is within 1% of the best BIC (BIC_k - BIC_min <= 0.01 |BIC_min|) AND whose mean
adjusted Rand index over 50 match-bootstrap resamples is >= 0.75. A resample draws development matches with
replacement (match-count weights), recomputes every unit's features from the weighted counts, refits the whole
pipeline (NMF, PCA, scaling, mixture with k) and labels the units; ARI is against the full-data labels.
"""
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import NMF, PCA
from sklearn.metrics import adjusted_rand_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
CLEAN = ROOT / "data" / "clean"
OUT = ROOT / "data" / "roles"
BOOT = OUT / "boot"
VERSION = "roles-v1"
DATA_VERSION = "pl-2024-27-v1"
DEV = ["2024-25", "2025-26"]
TEST_SEASON = "2026-27"
MAX_ROUND_2026 = 10
SEED = 20241
KS = list(range(6, 15))
N_BOOT = 50
MIN_UNIT = 900
MIN_MATCH = 45
BIC_TOL = 0.01
ARI_MIN = 0.75
NX, NY, L, W = 6, 3, 105.0, 68.0

ONBALL = ["pass", "cross", "carry", "take_on", "shot", "throw_in", "free_kick", "corner"]
DEFENSIVE = ["tackle", "interception", "ball_recovery", "block", "clearance"]
ON = [f"on_{i:02d}" for i in range(NX * NY)]
DF = [f"def_{i:02d}" for i in range(NX * NY)]
MIX_COUNTS = ["n_short", "n_long", "n_cross", "n_through", "n_carry", "n_take_on", "n_shot", "n_aerial"]
PROF_COUNTS = ["n_op", "n_op_fwd", "n_op_cmp", "sum_prog", "n_op_ft", "n_op_box"]
COUNT_COLS = ON + DF + MIX_COUNTS + ["n_def", "opp_touches"] + PROF_COUNTS + ["minutes"]
MIX = [c.replace("n_", "") + "_p90" for c in MIX_COUNTS] + ["def_per_1000_opp_touches"]
PROF = ["fwd_share", "fwd_progression_m", "final_third_share", "box_share"]
RAW = ON + DF + MIX + PROF
FORBIDDEN = ("value", "xg", "xa", "pcoe", "xpass", "goal", "assist", "score", "concede", "pv")
Y_NAMES = ["right", "centre", "left"]


def cell(x, y):
    ix = np.clip(np.floor(np.asarray(x, float) / (L / NX)), 0, NX - 1).astype(int)
    iy = np.clip(np.floor(np.asarray(y, float) / (W / NY)), 0, NY - 1).astype(int)
    return ix * NY + iy


def cell_label(i: int) -> str:
    ix, iy = divmod(i, NY)
    return f"x {ix * 17.5:.0f}-{(ix + 1) * 17.5:.0f} m, {Y_NAMES[iy]}"


def feature_label(c: str) -> str:
    if c.startswith("on_"):
        return "on-ball share, " + cell_label(int(c[3:]))
    if c in DF:
        return "defensive share, " + cell_label(int(c[4:]))
    return {"short_p90": "short passes / 90", "long_p90": "long passes / 90", "cross_p90": "crosses / 90",
            "through_p90": "through balls / 90", "carry_p90": "carries / 90", "take_on_p90": "take-ons / 90",
            "shot_p90": "shots / 90", "aerial_p90": "aerial duels / 90",
            "def_per_1000_opp_touches": "defensive actions / 1,000 opp. touches", "fwd_share": "share of passes forward",
            "fwd_progression_m": "forward progression per completed pass (m)",
            "final_third_share": "share completed into final third", "box_share": "share completed into box"}[c]


def sha(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()


def save_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=1, sort_keys=True, default=str), encoding="utf-8", newline="\n")


# ------------------------------------------------------------------------------------------------- matches
def allowed_matches() -> pd.DataFrame:
    """Development matches plus 2026-27 rounds 1-10 (rounds inferred as in qa_report). Nothing later."""
    from qa_report import rounds_with_rearranged
    m = pd.read_csv(CLEAN / "manifest.csv")
    m = m[m.status == "pass"].copy()
    m["season"] = m.season.str.replace(r"(\d{4})/\d{2}(\d{2})", r"\1-\2", regex=True)
    t = m[m.season == TEST_SEASON][["match_id", "date", "home", "away"]]
    r = rounds_with_rearranged(t)
    end10 = pd.to_datetime(r.loc[r["round"] == MAX_ROUND_2026, "date"]).max()
    keep_t = r[(r["round"] <= MAX_ROUND_2026) | (r["round"].isna() & (pd.to_datetime(r.date) <= end10))].match_id
    keep = m[m.season.isin(DEV) | m.match_id.isin(keep_t)]
    return keep[["match_id", "season", "date"]].assign(match_id=lambda d: d.match_id.astype("int64"))


# ------------------------------------------------------------------------------------------------- counts
def build_counts() -> pd.DataFrame:
    am = allowed_matches()
    ids = set(am.match_id)
    pm = pd.read_parquet(CLEAN / "player_tables" / "player_match.parquet",
                         columns=["season", "match_id", "player_id", "player_name", "team_id", "team", "position",
                                  "minutes", "minute_on", "minute_off", "played"])
    pm = pm[pm.match_id.isin(ids) & (pm.minutes > 0)].copy()
    key = ["match_id", "player_id"]

    a = pd.read_parquet(ROOT / "data" / "model" / "pv_v1" / "actions.parquet",
                        columns=["match_id", "player_id", "team_id", "type", "x", "y", "penalty"])
    a = a[a.match_id.isin(ids) & a.player_id.notna()].copy()
    a["player_id"] = a.player_id.astype("int64")
    a["cell"] = cell(a.x, a.y)
    onb = a[a.type.isin(ONBALL) & ~((a.type == "shot") & a.penalty.fillna(False).astype(bool))]
    on = pd.crosstab([onb.match_id, onb.player_id], onb.cell).reindex(columns=range(NX * NY), fill_value=0)
    on.columns = ON
    de = a[a.type.isin(DEFENSIVE)]
    dfc = pd.crosstab([de.match_id, de.player_id], de.cell).reindex(columns=range(NX * NY), fill_value=0)
    dfc.columns = DF
    simple = a.assign(n_carry=a.type.eq("carry"), n_take_on=a.type.eq("take_on"),
                      n_shot=a.type.eq("shot") & ~a.penalty.fillna(False).astype(bool),
                      n_def=a.type.isin(DEFENSIVE)).groupby(key)[["n_carry", "n_take_on", "n_shot", "n_def"]].sum()

    p = pd.read_parquet(ROOT / "data" / "model" / "xpass_passes.parquet",
                        columns=["match_id", "player_id", "completed", "x", "y", "end_x", "end_y", "direction",
                                 "set_piece", "keeper", "cross", "long_ball", "through_ball"])
    p = p[p.match_id.isin(ids) & p.player_id.notna()].copy()
    p["player_id"] = p.player_id.astype("int64")
    op = p.set_piece.eq("none")
    cmp_ = p.completed.astype(bool)
    box = (p.end_x >= L - 16.5) & ((p.end_y - W / 2).abs() <= 20.16)
    pp = p.assign(n_short=op & ~p.keeper.astype(bool) & ~p.long_ball.astype(bool) & ~p.cross.astype(bool),
                  n_long=p.long_ball.astype(bool), n_cross=op & p.cross.astype(bool),
                  n_through=p.through_ball.astype(bool), n_op=op, n_op_fwd=op & p.direction.eq("forward"),
                  n_op_cmp=op & cmp_, sum_prog=np.where(op & cmp_, np.clip(p.end_x - p.x, 0, None), 0.0),
                  n_op_ft=op & cmp_ & (p.end_x >= 70), n_op_box=op & cmp_ & box)
    pas = pp.groupby(key)[["n_short", "n_long", "n_cross", "n_through"] + PROF_COUNTS].sum()

    ev = pd.read_parquet(CLEAN / "events_all.parquet", columns=["match_id", "team_id", "player_id", "type", "minute",
                                                                 "is_touch"],
                         filters=[("match_id", "in", sorted(ids))])
    aer = ev[(ev.type == "Aerial") & ev.player_id.notna()].assign(player_id=lambda d: d.player_id.astype("int64"))
    aer = aer.groupby(key).size().rename("n_aerial")

    # opponent touches while the player was on the pitch
    tch = ev[ev.is_touch.astype(bool)][["match_id", "team_id", "minute"]]
    touch_min = {k: np.sort(g.minute.to_numpy()) for k, g in tch.groupby(["match_id", "team_id"])}
    teams = pm.groupby("match_id").team_id.unique()
    opp_t = []
    for r in pm.itertuples(index=False):
        tt = [t for t in teams[r.match_id] if t != r.team_id]
        arr = touch_min.get((r.match_id, tt[0]), np.array([])) if tt else np.array([])
        on_m = 0.0 if pd.isna(r.minute_on) else float(r.minute_on)
        off_m = 1e9 if pd.isna(r.minute_off) else float(r.minute_off)
        opp_t.append(int(np.searchsorted(arr, off_m, "left") - np.searchsorted(arr, on_m, "left")))
    pm["opp_touches"] = opp_t

    c = pm.set_index(key)
    for t in (on, dfc, simple, pas, aer):
        c = c.join(t, how="left")
    for col in COUNT_COLS:
        c[col] = c[col].fillna(0.0).astype(float) if col in c else 0.0
    c = c.reset_index()
    c["is_gk"] = c.position.eq("GK")
    c = c.drop(columns=["season"]).merge(am[["match_id", "season", "date"]], on="match_id")
    return c


# ------------------------------------------------------------------------------------------------- features
def features(C: pd.DataFrame) -> pd.DataFrame:
    """Raw features from summed counts (one row per unit or per player-match)."""
    C = C.astype(float)
    f = pd.DataFrame(index=C.index)
    on = C[ON].to_numpy()
    s = on.sum(1, keepdims=True)
    f[ON] = np.where(s > 0, on / np.where(s > 0, s, 1), 1.0 / len(ON))
    d = C[DF].to_numpy()
    s = d.sum(1, keepdims=True)
    f[DF] = np.where(s > 0, d / np.where(s > 0, s, 1), 1.0 / len(DF))
    mins = C.minutes.clip(lower=1.0)
    for cnt, name in zip(MIX_COUNTS, MIX[:-1]):
        f[name] = C[cnt] * 90.0 / mins
    f["def_per_1000_opp_touches"] = C.n_def * 1000.0 / C.opp_touches.clip(lower=1.0)
    nop = C.n_op.clip(lower=1.0)
    f["fwd_share"] = C.n_op_fwd / nop
    f["fwd_progression_m"] = C.sum_prog / C.n_op_cmp.clip(lower=1.0)
    f["final_third_share"] = C.n_op_ft / nop
    f["box_share"] = C.n_op_box / nop
    return f[RAW]


def nmf_components(X: np.ndarray, r2: float = 0.90) -> int:
    tot = ((X - X.mean(0)) ** 2).sum()
    for n in range(2, 11):
        m = NMF(n_components=n, init="nndsvda", max_iter=3000, random_state=SEED)
        Wm = m.fit_transform(X)
        if 1 - ((X - Wm @ m.components_) ** 2).sum() / tot >= r2:
            return n
    return 10


class Space:
    """NMF (grids) + PCA (mix and profile) + standardisation; fitted on units' raw features."""

    def __init__(self, n_on: int, n_def: int, var: float = 0.90):
        self.n_on, self.n_def, self.var = n_on, n_def, var

    def fit(self, F: pd.DataFrame):
        self.nmf_on = NMF(self.n_on, init="nndsvda", max_iter=3000, random_state=SEED).fit(F[ON].to_numpy())
        self.nmf_def = NMF(self.n_def, init="nndsvda", max_iter=3000, random_state=SEED).fit(F[DF].to_numpy())
        self.sc_rest = StandardScaler().fit(F[MIX + PROF].to_numpy())
        self.pca = PCA(random_state=SEED).fit(self.sc_rest.transform(F[MIX + PROF].to_numpy()))
        self.n_pca = int(np.searchsorted(np.cumsum(self.pca.explained_variance_ratio_), self.var) + 1)
        self.sc_out = StandardScaler().fit(self._raw(F))
        return self

    def _raw(self, F):
        return np.hstack([self.nmf_on.transform(F[ON].to_numpy()), self.nmf_def.transform(F[DF].to_numpy()),
                          self.pca.transform(self.sc_rest.transform(F[MIX + PROF].to_numpy()))[:, :self.n_pca]])

    def transform(self, F: pd.DataFrame) -> np.ndarray:
        return self.sc_out.transform(self._raw(F))


def gmm(k: int) -> GaussianMixture:
    return GaussianMixture(k, covariance_type="diag", n_init=10, random_state=SEED, max_iter=1000, reg_covar=1e-4)


def choose_k(table: pd.DataFrame) -> int | None:
    """Smallest k with BIC within BIC_TOL of the best and mean bootstrap ARI >= ARI_MIN; None if no k qualifies."""
    best = table.bic.min()
    ok = table[(table.bic - best <= BIC_TOL * abs(best)) & (table.ari_mean >= ARI_MIN)]
    return int(ok.k.min()) if len(ok) else None


# ------------------------------------------------------------------------------------------------- units
def units(C: pd.DataFrame):
    """Player-season-team units. Goalkeepers: most minutes in matches listed GK. Outfield minutes >= MIN_UNIT."""
    key = ["season", "player_id", "team_id"]
    gk_min = C[C.is_gk].groupby(key).minutes.sum()
    all_min = C.groupby(key).minutes.sum()
    is_gk = (gk_min.reindex(all_min.index, fill_value=0) > all_min / 2)
    out = C[~C.is_gk]
    U = out.groupby(key)[COUNT_COLS].sum()
    U = U[(U.minutes >= MIN_UNIT) & ~is_gk.reindex(U.index, fill_value=False)]
    info = out.groupby(key).agg(player_name=("player_name", "last"), team=("team", "last"), matches=("match_id", "nunique"))
    pos = (out[out.position != "Sub"].groupby(key + ["position"]).minutes.sum().reset_index()
           .sort_values("minutes").drop_duplicates(key, keep="last").set_index(key).position.rename("listed_position"))
    U = U.join(info).join(pos)
    gks = all_min[is_gk & (all_min >= MIN_UNIT)].reset_index().rename(columns={"minutes": "minutes"})
    return U.reset_index(), gks


POS_GROUP = {"DC": "centre-back", "DL": "full-back", "DR": "full-back", "DML": "wing-back / wide DM",
             "DMR": "wing-back / wide DM", "DMC": "defensive midfield", "MC": "central midfield", "ML": "wide midfield",
             "MR": "wide midfield", "AMC": "attacking midfield", "AML": "winger", "AMR": "winger", "FW": "forward",
             "FWL": "forward", "FWR": "forward"}


# ------------------------------------------------------------------------------------------------- stages
def load_counts() -> pd.DataFrame:
    return pd.read_parquet(OUT / "player_match_counts.parquet")


def stage_counts():
    t0 = time.time()
    c = build_counts()
    assert not any(any(f in col.lower() for f in FORBIDDEN) for col in COUNT_COLS)
    c.to_parquet(OUT / "player_match_counts.parquet", index=False)
    print(f"counts: {len(c):,} player-matches, {c.match_id.nunique()} matches, {time.time() - t0:.0f}s")


def dev_space(C):
    U, _ = units(C)
    Ud = U[U.season.isin(DEV)].reset_index(drop=True)
    F = features(Ud[COUNT_COLS])
    n_on, n_def = nmf_components(F[ON].to_numpy()), nmf_components(F[DF].to_numpy())
    return Ud, F, n_on, n_def


def stage_select():
    C = load_counts()
    Ud, F, n_on, n_def = dev_space(C)
    sp = Space(n_on, n_def).fit(F)
    Z = sp.transform(F)
    full = {}
    rows = []
    for k in KS:
        g = gmm(k).fit(Z)
        full[k] = g.predict(Z)
        rows.append({"k": k, "bic": g.bic(Z), "aic": g.aic(Z), "loglik_per_unit": g.score(Z),
                     "smallest_role": int(np.bincount(full[k], minlength=k).min())})
    # bootstrap over development matches, saved per resample
    BOOT.mkdir(exist_ok=True)
    Cd = C[C.season.isin(DEV) & ~C.is_gk]
    key = ["season", "player_id", "team_id"]
    uidx = pd.MultiIndex.from_frame(Ud[key])
    matches = np.sort(Cd.match_id.unique())
    rng = np.random.default_rng(SEED)
    draws = [rng.choice(matches, len(matches), replace=True) for _ in range(N_BOOT)]
    for b in range(N_BOOT):
        f = BOOT / f"boot_{b:02d}.json"
        if f.exists():
            continue
        w = pd.Series(np.bincount(np.searchsorted(matches, draws[b]), minlength=len(matches)), index=matches)
        Cw = Cd.copy()
        ww = Cw.match_id.map(w).to_numpy(float)
        Cw[COUNT_COLS] = Cw[COUNT_COLS].to_numpy(float) * ww[:, None]
        Ub = Cw.groupby(key)[COUNT_COLS].sum().reindex(uidx)
        keep = (Ub.minutes > 0).to_numpy()
        Fb = features(Ub[keep].reset_index(drop=True))
        spb = Space(n_on, n_def).fit(Fb)
        Zb = spb.transform(Fb)
        ari = {}
        for k in KS:
            lab = gmm(k).fit(Zb).predict(Zb)
            ari[str(k)] = adjusted_rand_score(full[k][keep], lab)
        save_json(f, {"b": b, "units_kept": int(keep.sum()), "ari": ari})
        print(f"boot {b + 1}/{N_BOOT}: " + " ".join(f"{k}:{v:.2f}" for k, v in ari.items()), flush=True)
    boots = [json.loads((BOOT / f"boot_{b:02d}.json").read_text()) for b in range(N_BOOT)]
    t = pd.DataFrame(rows)
    A = np.array([[bb["ari"][str(k)] for k in KS] for bb in boots])
    t["ari_mean"], t["ari_p05"], t["ari_p95"] = A.mean(0), np.percentile(A, 5, 0), np.percentile(A, 95, 0)
    best = t.bic.min()
    t["bic_gap_pct"] = 100 * (t.bic - best) / abs(best)
    t["bic_ok"] = t.bic - best <= BIC_TOL * abs(best)
    t["stable"] = t.ari_mean >= ARI_MIN
    k = choose_k(t)
    t["chosen"] = t.k == k
    t.to_csv(OUT / "k_table.csv", index=False)
    save_json(OUT / "select.json", {"units_dev": len(Ud), "n_nmf_onball": n_on, "n_nmf_defensive": n_def,
                                    "n_pca": sp.n_pca, "dims": int(Z.shape[1]), "chosen_k": k,
                                    "rule": f"smallest k with BIC within {BIC_TOL:.0%} of best and mean ARI >= {ARI_MIN}"})
    print(t.round(4).to_string(index=False))
    print("chosen k:", k)


def membership_frame(base: pd.DataFrame, P: np.ndarray, order: np.ndarray, prefix="p_role_") -> pd.DataFrame:
    P = P[:, order]
    out = base.copy()
    for j in range(P.shape[1]):
        out[f"{prefix}{j + 1}"] = P[:, j]
    out["role"] = P.argmax(1) + 1
    out["role_membership"] = P.max(1)
    return out


def corr_ci(x, y, groups, n=200, seed=SEED):
    x, y, groups = np.asarray(x, float), np.asarray(y, float), np.asarray(groups)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y, groups = x[ok], y[ok], groups[ok]
    r = float(np.corrcoef(x, y)[0, 1])
    ug, inv = np.unique(groups, return_inverse=True)
    rng = np.random.default_rng(seed)
    rs = []
    for _ in range(n):
        w = np.bincount(rng.integers(0, len(ug), len(ug)), minlength=len(ug))[inv].astype(float)
        mx, my = np.average(x, weights=w), np.average(y, weights=w)
        cov = np.average((x - mx) * (y - my), weights=w)
        rs.append(cov / math.sqrt(np.average((x - mx) ** 2, weights=w) * np.average((y - my) ** 2, weights=w)))
    return r, float(np.percentile(rs, 2.5)), float(np.percentile(rs, 97.5)), int(len(x))


# Recorded deviation: no k in 6..14 met the rule (select.json chosen_k = null). The project owner chose k = 8 on
# 2026-11-24 after seeing the k table: the only k meeting the stability condition (mean ARI 0.768); BIC was still
# falling at the range edge (k = 14), so "within 1% of the best" was measured against a boundary value.
K_OVERRIDE = {"k": 8, "date": "2026-11-24", "by": "project owner",
              "reason": "no k met both conditions; k = 8 is the only k with mean bootstrap ARI >= 0.75 (0.768); its BIC "
                        "is 6.6% above the best, which sits at the edge of the range (k = 14)"}


def stage_final():
    sel = json.loads((OUT / "select.json").read_text())
    k = sel["chosen_k"] if sel["chosen_k"] is not None else K_OVERRIDE["k"]
    C = load_counts()
    U, gks = units(C)
    Ud, F, n_on, n_def = dev_space(C)
    assert (n_on, n_def) == (sel["n_nmf_onball"], sel["n_nmf_defensive"])
    sp = Space(n_on, n_def).fit(F)
    Z = sp.transform(F)
    g = gmm(k).fit(Z)
    # order roles by the mean x of their on-ball actions, then by their y
    P = g.predict_proba(Z)
    xc = np.array([(i // NY) * 17.5 + 8.75 for i in range(NX * NY)])
    yc = np.array([(i % NY) * W / NY + W / 6 for i in range(NX * NY)])
    mx = (P.T @ (F[ON].to_numpy() @ xc)) / P.sum(0)
    my = (P.T @ (F[ON].to_numpy() @ yc)) / P.sum(0)
    order = np.lexsort((my, np.round(mx, 0)))

    Ut = U[U.season == TEST_SEASON].reset_index(drop=True)
    meta = ["season", "player_id", "team_id", "player_name", "team", "minutes", "matches", "listed_position"]
    sd = membership_frame(Ud[meta], P, order).assign(projected=False)
    st = membership_frame(Ut[meta], g.predict_proba(sp.transform(features(Ut[COUNT_COLS]))), order).assign(projected=True)
    seas = pd.concat([sd, st], ignore_index=True)
    seas["position_group"] = seas.listed_position.map(POS_GROUP).fillna("other")
    seas["onball_mean_x"] = np.r_[F[ON].to_numpy() @ xc, features(Ut[COUNT_COLS])[ON].to_numpy() @ xc]
    gks = gks.assign(role="goalkeeper (fixed)")
    for c in ("version", "data_version"):
        pass
    seas["model_version"], seas["data_version"] = VERSION, DATA_VERSION
    seas.to_parquet(OUT / "season_memberships.parquet", index=False)
    gks.to_parquet(OUT / "goalkeepers.parquet", index=False)

    # centroids: in the reduced space and as membership-weighted means of the raw features (and their z-scores)
    Pd = sd[[f"p_role_{j + 1}" for j in range(k)]].to_numpy()
    raw_mean = (Pd.T @ F.to_numpy()) / Pd.sum(0)[:, None]
    zF = (F - F.mean()) / F.std()
    raw_z = (Pd.T @ zF.to_numpy()) / Pd.sum(0)[:, None]
    cent = pd.DataFrame(raw_mean, columns=RAW).assign(role=np.arange(1, k + 1), kind="raw_mean")
    centz = pd.DataFrame(raw_z, columns=RAW).assign(role=np.arange(1, k + 1), kind="z_mean")
    red = pd.DataFrame(g.means_[order], columns=[f"dim_{i + 1}" for i in range(Z.shape[1])]).assign(role=np.arange(1, k + 1))
    pd.concat([cent, centz], ignore_index=True).to_parquet(OUT / "centroids_raw.parquet", index=False)
    red.to_parquet(OUT / "centroids_reduced.parquet", index=False)
    np.save(OUT / "space_2d.npy", np.r_[PCA(2, random_state=SEED).fit(Z).transform(Z),
                                        PCA(2, random_state=SEED).fit(Z).transform(sp.transform(features(Ut[COUNT_COLS])))])

    # match level: players with >= 45 outfield minutes, projected into the same space
    Cm = C[~C.is_gk & (C.minutes >= MIN_MATCH)].reset_index(drop=True)
    Pm = g.predict_proba(sp.transform(features(Cm[COUNT_COLS])))
    mm = membership_frame(Cm[["season", "match_id", "date", "player_id", "team_id", "player_name", "team", "position",
                              "minutes"]], Pm, order)
    mm["onball_mean_x"] = features(Cm[COUNT_COLS])[ON].to_numpy() @ xc
    key = ["season", "player_id", "team_id"]
    s_ = seas[key + ["role", "onball_mean_x"] + [f"p_role_{j + 1}" for j in range(k)]].rename(
        columns={"role": "season_role", "onball_mean_x": "season_onball_mean_x",
                 **{f"p_role_{j + 1}": f"s_p_{j + 1}" for j in range(k)}})
    mm = mm.merge(s_, on=key, how="left")
    has = mm.season_role.notna()
    mm["switched"] = np.where(has, (mm.role != mm.season_role).astype(float), np.nan)
    mm["p_season_role"] = np.nan
    for j in range(1, k + 1):
        sel_ = has & (mm.season_role == j)
        mm.loc[sel_, "p_season_role"] = mm.loc[sel_, f"p_role_{j}"]
    mm["away_from_season_role"] = 1 - mm.p_season_role
    mm["x_shift_m"] = mm.onball_mean_x - mm.season_onball_mean_x
    mm = mm.drop(columns=[f"s_p_{j}" for j in range(1, k + 1)])
    # opponent pre-match style (5 axes, the opponent's own pre-match rating a_mean)
    sr = pd.read_parquet(ROOT / "data" / "context" / "style_ratings_prematch.parquet",
                         columns=["match_id", "team_id", "metric", "a_mean"])
    sr = sr[sr.metric.isin([f"axis{i}" for i in range(1, 6)])].pivot_table(index=["match_id", "team_id"],
                                                                         columns="metric", values="a_mean")
    sr.columns = [f"opp_{c}" for c in sr.columns]
    teams = C[["match_id", "team_id"]].drop_duplicates()
    opp = teams.merge(teams, on="match_id", suffixes=("", "_opp"))
    opp = opp[opp.team_id != opp.team_id_opp]
    opp = opp.merge(sr.reset_index().rename(columns={"team_id": "team_id_opp"}), on=["match_id", "team_id_opp"])
    mm = mm.merge(opp.drop(columns="team_id_opp"), on=["match_id", "team_id"], how="left")
    mm["model_version"], mm["data_version"] = VERSION, DATA_VERSION
    mm.to_parquet(OUT / "match_memberships.parquet", index=False)

    axes = json.loads((ROOT / "data" / "context" / "style_axes_meta.json").read_text())["axis_names"]
    shifts = []
    base = mm[has.values]
    for y in ("switched", "away_from_season_role", "x_shift_m"):
        for i in range(1, 6):
            r, lo, hi, n = corr_ci(base[f"opp_axis{i}"], base[y], base.match_id)
            shifts.append({"outcome": y, "opponent_axis": f"axis{i}", "axis_name": axes[f"axis{i}"][0], "r": r,
                           "ci_lo": lo, "ci_hi": hi, "n": n, "excludes_0": (lo > 0) or (hi < 0)})
    pd.DataFrame(shifts).to_csv(OUT / "role_shift_vs_opponent.csv", index=False)
    by_role = base.groupby("season_role").agg(player_matches=("switched", "size"), switch_rate=("switched", "mean"),
                                              mean_membership=("p_season_role", "mean")).reset_index()
    by_role.to_csv(OUT / "role_switching_by_role.csv", index=False)

    settings = {"version": VERSION, "data_version": DATA_VERSION, "seed": SEED, "ks": KS, "n_boot": N_BOOT,
                "min_unit_minutes": MIN_UNIT, "min_match_minutes": MIN_MATCH, "grid": [NX, NY], "onball_types": ONBALL,
                "defensive_types": DEFENSIVE, "raw_features": RAW, "n_nmf_onball": n_on, "n_nmf_defensive": n_def,
                "n_pca": sp.n_pca, "covariance": "diag", "chosen_k": k, "chosen_k_by_rule": sel["chosen_k"],
                "k_deviation": None if sel["chosen_k"] is not None else K_OVERRIDE, "fit_seasons": DEV,
                "projected": f"{TEST_SEASON} rounds 1-{MAX_ROUND_2026}", "bic_tol": BIC_TOL, "ari_min": ARI_MIN,
                "role_order": "by mean x of on-ball actions (rounded to 1 m), then mean y",
                "gmm_weights": g.weights_[order].tolist()}
    save_json(OUT / "settings.json", settings)
    (OUT / "settings.sha256").write_text(sha(settings) + "\n", encoding="utf-8", newline="\n")
    import pickle
    (OUT / "model.pkl").write_bytes(pickle.dumps({"space": sp, "gmm": g, "order": order, "settings": settings}))
    print(f"final: k={k}, {len(sd)} dev units, {len(st)} projected, {len(gks)} goalkeepers, {len(mm):,} player-matches")


def md(df: pd.DataFrame, floatfmt=3) -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for r in df.itertuples(index=False):
        out.append("| " + " | ".join(f"{v:.{floatfmt}f}" if isinstance(v, float) else str(v) for v in r) + " |")
    return "\n".join(out)


def stage_report():
    st = json.loads((OUT / "settings.json").read_text(encoding="utf-8"))
    names = {int(k): v for k, v in json.loads((OUT / "role_names_draft.json").read_text(encoding="utf-8"))["names"].items()}
    k = st["chosen_k"]
    t = pd.read_csv(OUT / "k_table.csv")
    s = pd.read_parquet(OUT / "season_memberships.parquet")
    d = s[~s.projected]
    c = pd.read_parquet(OUT / "centroids_raw.parquet")
    z = c[c.kind == "z_mean"].set_index("role")[RAW]
    raw = c[c.kind == "raw_mean"].set_index("role")[RAW]
    mm = pd.read_parquet(OUT / "match_memberships.parquet")
    b = mm.dropna(subset=["season_role"])
    sh = pd.read_csv(OUT / "role_shift_vs_opponent.csv")
    gk = pd.read_parquet(OUT / "goalkeepers.parquet")
    L_ = [f"# Player roles (roles-v1)", "",
          f"- **Model version:** {VERSION} · **Data version:** {DATA_VERSION} · **Settings sha256:** "
          f"`{(OUT / 'settings.sha256').read_text().strip()}`",
          "- **Code:** src/roles.py (`counts`, `select`, `final`, `report`), visuals src/viz/build_roles_visuals.py",
          "- **What it is:** a description of what each outfield player does and where (zones, action mix, pass profile), "
          "with NO value or outcome columns (no possession value, xG, xPass/PCOE, goals or results).",
          f"- **Units:** player x season x team with >= {MIN_UNIT} outfield minutes; fitted on {', '.join(DEV)} "
          f"({len(d)} units); 2026-27 rounds 1-10 projected ({int(s.projected.sum())} units). Goalkeepers are their own "
          f"fixed role ({len(gk)} goalkeeper units, not clustered).",
          f"- **Space:** on-ball grid NMF {st['n_nmf_onball']} components, defensive grid NMF {st['n_nmf_defensive']}, "
          f"action mix + pass profile PCA {st['n_pca']} components (90% of variance); {st['n_nmf_onball'] + st['n_nmf_defensive'] + st['n_pca']}"
          " standardised dimensions; Gaussian mixture, diagonal covariance.",
          "- **Role names are drafts for review** (data/roles/role_names_draft.json).", "",
          "## Choosing k (development units; 50 match-bootstrap resamples)", "",
          f"Rule: {json.loads((OUT / 'select.json').read_text())['rule']}.", "",
          md(t[["k", "bic", "bic_gap_pct", "bic_ok", "ari_mean", "ari_p05", "ari_p95", "stable", "smallest_role"]], 3), "",
          "**No k met the rule.** BIC was still falling at k = 14 (the edge of the range) and stability falls as k grows; "
          "only k = 8 is stable (mean ARI >= 0.75), and only k = 12-14 are within 1% of the best BIC.", "",
          f"**Deviation (recorded):** k = {k}, chosen by the {st['k_deviation']['by']} on {st['k_deviation']['date']} "
          f"after seeing this table. Reason: {st['k_deviation']['reason']}.", "",
          "## Roles", "",
          "Top features = the largest membership-weighted mean z-scores across development units (raw value in brackets). "
          "Coordinates: attacking left to right; 'left' = the team's left touchline.", ""]
    for j in range(1, k + 1):
        top = z.loc[j].abs().sort_values(ascending=False).head(6).index
        ex = d[d.role == j].sort_values(f"p_role_{j}", ascending=False).head(5)
        g = raw.loc[j, ON].to_numpy().reshape(NX, NY)
        L_ += [f"### Role {j}: {names[j]} (draft)", "",
               f"- **Size:** {int((d.role == j).sum())} development player-seasons ({(d.role == j).mean():.0%}), "
               f"{int((s.projected & (s.role == j)).sum())} projected 2026-27; mean membership "
               f"{d[d.role == j].role_membership.mean():.2f}",
               "- **Top features:** " + "; ".join(f"{feature_label(f)} {z.loc[j, f]:+.1f} SD ({raw.loc[j, f]:.2f})" for f in top),
               f"- **On-ball actions by pitch sixth (own goal to opponent goal):** "
               + " / ".join(f"{v:.0%}" for v in g.sum(1)) + f"; by side (right / centre / left): "
               + " / ".join(f"{v:.0%}" for v in g.sum(0)),
               "- **Examples (top 5 by membership):** " + ", ".join(
                   f"{r.player_name} ({r.team}, {r.season}, {getattr(r, f'p_role_{j}'):.2f})" for r in ex.itertuples()), ""]
    order = ["centre-back", "full-back", "wing-back / wide DM", "defensive midfield", "central midfield", "wide midfield",
             "attacking midfield", "winger", "forward"]
    ct = pd.crosstab(d.role.map(lambda r: f"{r}. {names[r]}"), d.position_group)
    ct = ct[[o for o in order if o in ct.columns]].reset_index().rename(columns={"role": "role (draft name)"})
    L_ += ["## Roles vs listed position (development player-seasons; listed = most minutes in a starting position)", "",
           md(ct), "",
           "## Action mix and pass profile per role (membership-weighted means)", "",
           md(raw[MIX + PROF].reset_index().rename(columns={c_: feature_label(c_) for c_ in MIX + PROF}), 2), "",
           "## Match-level roles", "",
           f"Every outfield player-match with >= {MIN_MATCH} minutes ({len(mm):,}) projected into the same space; "
           f"{len(b):,} belong to a player-season unit with a season role.", "",
           f"- **Match role differs from season role:** {b.switched.mean():.1%} of player-matches "
           + "(" + ", ".join(f"{s_} {v:.1%}" for s_, v in b.groupby("season").switched.mean().items()) + ").",
           "- Single-match vectors are noisy (fewer actions), so part of this is measurement noise rather than a "
           "tactical change; the target centre-forward, with the fewest actions, switches most.", "",
           md(pd.read_csv(OUT / "role_switching_by_role.csv").assign(
               season_role=lambda x: x.season_role.astype(int).map(lambda r: f"{r}. {names[r]}")), 3), "",
           "Where match roles go (row = season role, share of its player-matches):", "",
           md(pd.crosstab(b.season_role.astype(int).map(lambda r: f"{r}. {names[r]}"), b.role.astype(int),
                          normalize="index").round(2).reset_index().rename(columns={"season_role": "season role"}), 2), "",
           "## Do match-level shifts follow the opponent's pre-match style?", "",
           "Correlation of each shift measure with the opponent's pre-match style rating (own-style a, 5 axes) across "
           "player-matches; 95% intervals from 200 bootstrap resamples of matches. x_shift_m = the player's mean on-ball "
           "x in the match minus their season mean (negative = deeper).", "",
           md(sh[["outcome", "axis_name", "r", "ci_lo", "ci_hi", "n", "excludes_0"]], 3), "",
           "- **Role switches are not explained by opponent style:** every |r| < 0.03.",
           "- **Where players act does shift:** against possession-heavy opponents (axis 1) and high-defending opponents "
           "(axis 2) players' on-ball actions sit deeper; against opponents that concede space deep (axis 3), higher. "
           "These are descriptive correlations, not effects (the player's own team's style and game state are not held fixed).", "",
           "## Outputs", "",
           "- data/roles/season_memberships.parquet: soft memberships p_role_1..k, role, listed position, projected flag",
           "- data/roles/match_memberships.parquet: per player-match memberships, season role, switched, shift measures, "
           "opponent pre-match axes",
           "- data/roles/centroids_raw.parquet (raw means and z means per role), centroids_reduced.parquet, goalkeepers.parquet",
           "- data/roles/k_table.csv, boot/ (one file per resample), select.json, settings.json + settings.sha256, model.pkl",
           "", "## Limits", "",
           "- Event data only: no off-ball positions, so 'where' is where a player's on-ball and defensive actions happen.",
           "- Carries are inferred (pv-v1 rule). Roles reflect the team's system as well as the player.",
           "- k = 8 separates mostly by line and side; central midfielders form one large role (DM / CM / AM). Finer splits "
           "(k >= 9) were not stable under resampling.",
           "- A player-season-team needs 900 outfield minutes; 2026-27 units are projected from 10 rounds.", ""]
    p = ROOT / "docs" / "roles_v1.md"
    p.write_text("\n".join(L_), encoding="utf-8", newline="\n")
    print(f"report: {p}")


def check_frozen() -> list:
    import glob
    prior = json.loads((OUT / "prior_file_hashes.json").read_text())
    bad = []
    for f, h in prior.items():
        d = hashlib.sha256()
        with open(ROOT / f, "rb") as fh:
            for b in iter(lambda: fh.read(1 << 20), b""):
                d.update(b)
        if d.hexdigest() != h:
            bad.append(f)
    return bad


if __name__ == "__main__":
    st = sys.argv[1] if len(sys.argv) > 1 else ""
    OUT.mkdir(parents=True, exist_ok=True)
    if st == "counts":
        stage_counts()
    elif st == "select":
        stage_select()
    elif st == "final":
        stage_final()
    elif st == "report":
        stage_report()
    elif st == "check":
        b = check_frozen()
        print("frozen files unchanged" if not b else f"CHANGED: {b}")
        sys.exit(1 if b else 0)
    else:
        print(__doc__)
