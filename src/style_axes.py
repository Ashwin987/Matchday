"""Style axes and archetypes (style-ratings-v1, step 1). Development seasons only for every fit.

    python src/style_axes.py

Inputs: team_match_style_v1_2.parquet (v1 descriptors, v1.1 block / reception measures, v1.2 offside trap usage)
and possession_phases_v1_5.parquet (phase shares per team-match). A descriptor is used only if its split-half
reliability (odd vs even matches, across teams) is >= 0.6 in BOTH development seasons. offside_line_m is
deprecated and never used. Transforms: log for PPDA, logit for shares (clipped to [0.01, 0.99]), square root for
counts; then standardised with development means and SDs (missing values set to the development mean).

Axes: maximum-likelihood factor analysis with varimax rotation (scikit-learn), the number of factors chosen by
parallel analysis (eigenvalues of the correlation matrix above the 95th percentile of random data), kept within
3-5. Team-match axis scores; team-season scores are their means. Archetypes: Gaussian mixture (diagonal
covariance) on development team-season axis scores, 3-6 components by BIC; 2026-27 team-seasons (their first 10
matches) are assigned with the fitted model, never refitted.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import context_layer as cl  # noqa: E402

OUT = cl.OUT
VERSION = "style-ratings-v1"
DEV = cl.DEV
SEED = 20261118
GMM_REG = 0.1            # covariance floor (standardised units): without it BIC rewards one-team components
MIN_COMPONENT = 3        # every archetype must hold >= 3 development team-seasons
DEPRECATED = {"offside_line_m"}
LOG = {"ppda"}
COUNTS = {"high_turnovers", "counterpress_regains", "offside_trap_usage"}
SHARES = {"press_share_att_third", "counterpress_rate", "block_share_own_third", "possession_share", "directness_x",
          "long_ball_share", "field_tilt", "attacks_left_share", "attacks_centre_share", "attacks_right_share",
          "back_three_share", "recv_share_def_third", "recv_share_behind_block", "counter_share", "high_regain_share",
          "settled_share", "set_piece_share", "transition_share"}
CANDIDATES = (list(cl.DESCRIPTORS) + ["tackle_height_m", "interception_height_m", "clearance_height_m",
                                      "block_action_height_m", "block_height_mix_m", "recv_mean_x_m",
                                      "recv_share_def_third", "recv_share_behind_block", "offside_trap_usage"]
              + ["counter_share", "high_regain_share", "settled_share", "set_piece_share", "transition_share"])
# Axis names, set after reading the loadings (reasons in docs/model_card_style_ratings.md).
AXIS_NAMES = {
    "axis1": ("possession vs direct", "passes and seconds per possession, settled-attack share and possession share load "
              "positively; long-ball share and transition share negatively"),
    "axis2": ("defensive height", "mix-adjusted block height, block height, pressing height and receptions conceded behind "
              "the block load positively; the share of defending in the own third negatively"),
    "axis3": ("space conceded deep", "the share of opponent receptions in the own third loads positively, the mean depth "
              "of opponent receptions negatively"),
    "axis4": ("flank bias (left vs right)", "share of final-third entries down the left (+) vs the right (-)"),
    "axis5": ("verticality", "directness and progression speed load positively (counter share weakly)"),
}


def load_team_match() -> pd.DataFrame:
    t = pd.read_parquet(OUT / "team_match_style_v1_2.parquet")
    p = pd.read_parquet(OUT / "possession_phases_v1_5.parquet", columns=["match_id", "team_id", "phase_v1_5"])
    sh = pd.crosstab([p.match_id, p.team_id], p.phase_v1_5, normalize="index")
    sh = sh.rename(columns={"counter": "counter_share", "high regain": "high_regain_share",
                            "settled attack": "settled_share", "set piece": "set_piece_share",
                            "transition other": "transition_share"}).reset_index()
    t = t.merge(sh, on=["match_id", "team_id"], how="left", validate="one_to_one")
    assert not set(DEPRECATED) & set(CANDIDATES)
    return t.sort_values(["season", "date", "match_id", "team_id"]).reset_index(drop=True)


def split_half(t: pd.DataFrame, names: list) -> pd.DataFrame:
    rows = []
    for s, d in t.groupby("season"):
        d = d.sort_values(["team", "date", "match_id"]).copy()
        d["k"] = d.groupby("team").cumcount()
        for n in names:
            a = d[d.k % 2 == 0].groupby("team")[n].mean()
            b = d[d.k % 2 == 1].groupby("team")[n].mean()
            j = pd.concat([a, b], axis=1, keys=["a", "b"]).dropna()
            rows.append({"season": s, "descriptor": n, "split_half_r": j.a.corr(j.b)})
    return pd.DataFrame(rows).pivot(index="descriptor", columns="season", values="split_half_r")


def transform(df: pd.DataFrame, cols: list) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    for c in cols:
        v = df[c].astype(float)
        if c in LOG:
            v = np.log(v.clip(lower=0.5))
        elif c in COUNTS:
            v = np.sqrt(v.clip(lower=0))
        elif c in SHARES:
            v = v.clip(0.01, 0.99)
            v = np.log(v / (1 - v))
        out[c] = v
    return out


def parallel_analysis(Z: np.ndarray, reps: int = 50, seed: int = SEED) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    ev = np.sort(np.linalg.eigvalsh(np.corrcoef(Z, rowvar=False)))[::-1]
    sims = np.array([np.sort(np.linalg.eigvalsh(np.corrcoef(rng.standard_normal(Z.shape), rowvar=False)))[::-1]
                     for _ in range(reps)])
    return ev, np.percentile(sims, 95, axis=0)


def fit_axes(t: pd.DataFrame) -> dict:
    from sklearn.decomposition import FactorAnalysis
    from sklearn.mixture import GaussianMixture
    rel = split_half(t[t.season.isin(DEV)], CANDIDATES)
    used = [c for c in CANDIDATES if (rel.loc[c, DEV] >= 0.6).all()]
    X = transform(t, used)
    dev = t.season.isin(DEV).values
    mean, sd = X[dev].mean(), X[dev].std()
    Z = ((X - mean) / sd).fillna(0.0)
    ev, thr = parallel_analysis(Z[dev].values)
    k_pa = int((ev > thr).sum())
    k = int(min(5, max(3, k_pa)))
    fa = FactorAnalysis(n_components=k, rotation="varimax", random_state=SEED).fit(Z[dev].values)
    L = fa.components_.T                                              # p x k loadings (standardised inputs)
    # orient each factor so its largest loading is positive; order by variance explained
    sign = np.sign(L[np.abs(L).argmax(axis=0), range(k)])
    L = L * sign
    order = np.argsort(-(L ** 2).sum(axis=0))
    L = L[:, order]
    sign, order_ = sign[order], order
    scores = fa.transform(Z.values)[:, order_] * sign
    var_expl = (L ** 2).sum(axis=0) / len(used)
    load = pd.DataFrame(L, index=used, columns=[f"axis{i + 1}" for i in range(k)])
    sc = pd.DataFrame(scores, columns=load.columns)
    team_match = pd.concat([t[["season", "match_id", "date", "team_id", "team", "opponent_id", "opponent", "home"]], sc], axis=1)
    ts = team_match.groupby(["season", "team"])[list(load.columns)].mean()
    tdev = ts.loc[DEV]
    ts_mean, ts_sd = tdev.mean(), tdev.std()
    Zts = (ts - ts_mean) / ts_sd
    bic, models = {}, {}
    for n in range(3, 7):
        g = GaussianMixture(n, covariance_type="diag", reg_covar=GMM_REG, n_init=50, random_state=SEED).fit(Zts.loc[DEV].values)
        sizes = np.bincount(g.predict(Zts.loc[DEV].values), minlength=n)
        bic[n], models[n] = (g.bic(Zts.loc[DEV].values), int(sizes.min())), g
    valid = {n: b for n, (b, m) in bic.items() if m >= MIN_COMPONENT}
    n_best = min(valid, key=valid.get)
    gmm = models[n_best]
    lab = pd.Series(gmm.predict(Zts.values), index=ts.index, name="archetype")
    prob = gmm.predict_proba(Zts.values).max(axis=1)
    return {"reliability": rel, "used": used, "mean": mean, "sd": sd, "eigen": ev, "pa_threshold": thr, "k_pa": k_pa,
            "k": k, "loadings": load, "var_explained": var_expl, "team_match": team_match, "team_season": ts,
            "bic": bic, "n_archetypes": n_best, "gmm": gmm, "archetype": lab, "archetype_prob": prob, "fa": fa,
            "ts_mean": ts_mean, "ts_sd": ts_sd}


def describe_archetypes(r: dict) -> pd.DataFrame:
    ts = r["team_season"].copy()
    ts["archetype"] = r["archetype"]
    ts["prob"] = r["archetype_prob"]
    means = pd.DataFrame(r["gmm"].means_ * r["ts_sd"].values + r["ts_mean"].values, columns=r["loadings"].columns)
    return ts, means


def write(r: dict, version: str) -> dict:
    tm = r["team_match"].copy()
    tm.insert(0, "version", VERSION)
    tm.insert(1, "data_version", version)
    tm.to_parquet(OUT / "style_axes.parquet", index=False)
    load = r["loadings"].copy()
    load.columns = [f"{c}: {AXIS_NAMES[c][0]}" for c in load.columns]
    load = r["loadings"].reset_index().rename(columns={"index": "descriptor"})
    load["version"], load["data_version"] = VERSION, version
    load.to_parquet(OUT / "style_axes_loadings.parquet", index=False)
    ts, means = describe_archetypes(r)
    ts = ts.reset_index()
    ts["fitted_on"] = np.where(ts.season.isin(DEV), "development (fit)", "assigned with the fitted model")
    ts["version"], ts["data_version"] = VERSION, version
    ts.to_parquet(OUT / "archetypes.parquet", index=False)
    meta = {"version": VERSION, "data_version": version, "descriptors_used": r["used"],
            "reliability": r["reliability"].round(3).to_dict(), "eigenvalues": np.round(r["eigen"], 3).tolist(),
            "parallel_threshold_95": np.round(r["pa_threshold"], 3).tolist(), "k_parallel": r["k_pa"], "k": r["k"],
            "variance_explained": np.round(r["var_explained"], 4).tolist(), "axis_names": AXIS_NAMES,
            "bic": {str(k): [round(v[0], 2), v[1]] for k, v in r["bic"].items()}, "n_archetypes": r["n_archetypes"],
            "gmm": {"covariance": "diag", "reg_covar": GMM_REG, "min_component": MIN_COMPONENT},
            "archetype_means": means.round(3).to_dict(orient="index"),
            "transform_mean": r["mean"].round(6).to_dict(), "transform_sd": r["sd"].round(6).to_dict()}
    (OUT / "style_axes_meta.json").write_text(json.dumps(meta, indent=1, default=float), encoding="utf-8")
    return meta


def main() -> int:
    pd.set_option("display.width", 250)
    t = load_team_match()
    r = fit_axes(t)
    print(r["reliability"].round(2).to_string())
    print("used", r["used"])
    print("eigen", np.round(r["eigen"][:8], 2), "thr", np.round(r["pa_threshold"][:8], 2), "k_pa", r["k_pa"], "k", r["k"])
    print(r["loadings"].round(2).to_string())
    print("var", np.round(r["var_explained"], 3))
    print("bic", {k: (round(v[0], 1), v[1]) for k, v in r["bic"].items()}, "n", r["n_archetypes"])
    ts, means = describe_archetypes(r)
    print(means.round(2).to_string())
    write(r, cl.data_version())
    for a, d in ts.groupby("archetype"):
        print(a, sorted(f"{tm} {s}" for s, tm in d.index))
    return 0


if __name__ == "__main__":
    sys.exit(main())
