"""v6.1 tests: amendment 2 (post-hoc) - proportional pressure check, style-shape tactic fit, labels."""
import hashlib
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import v6_common as c  # noqa: E402
import v6_amend2 as a2  # noqa: E402

APPV6 = ROOT / "app" / "data" / "v6"
V6 = ROOT / "data" / "v6"
app_built = pytest.mark.skipif(not (APPV6 / "meta.json").exists(), reason="app/data/v6 not built")
computed = pytest.mark.skipif(not (V6 / "pressure_proportional.json").exists(), reason="amendment 2 not computed")


def test_amendment_config_hash_and_contents():
    d = json.loads((ROOT / "config" / "v6_amendment_2.json").read_text(encoding="utf-8"))
    assert hashlib.sha256(c.canon(d["amendment"])).hexdigest() == d["settings_sha256"]
    A = d["amendment"]
    assert "post-hoc" in A["status"]
    assert A["PRESSURE_PROPORTIONAL"]["measures"] == ["box_touches", "sca", "prog_actions"]
    assert "-0.7 and 0.7" in A["PRESSURE_PROPORTIONAL"]["rule"]
    MG = A["TACTIC_FIT_STYLE_SHAPE"]["measures_by_group"]
    quality = {"npxg_p90", "xa_p90", "gains_p90", "pcoe_per100", "pv_passing_p90", "sca_p90", "np_shots_p90", "take_on_success", "tackle_success"}
    for g, ms in MG.items():
        assert set(ms) <= set(A["TACTIC_FIT_STYLE_SHAPE"]["measures_defined"]), g
        assert not set(ms) & quality, g
    assert A["LABELS"]["COUNTER_442"] == "Counter-attacking (style only)"
    # references to the amended configs resolve
    assert A["amends"]["v6_prereg_settings_sha256"] == json.loads((ROOT / "config" / "v6_prereg.json").read_text(encoding="utf-8"))["settings_sha256"]


def _sim(rng, G=150, n=60, s0=0.4, s1=0.2):
    g = np.repeat(np.arange(G), n)
    x = rng.standard_normal(G * n)
    m = rng.uniform(5, 40, G * n)
    u0 = rng.normal(0, s0, G)[g]
    u1 = rng.normal(0, s1, G)[g] if s1 > 0 else 0.0
    y = rng.poisson(m * np.exp(np.log(0.05) + 0.1 * x + u0 + u1 * x))
    X = np.column_stack([np.ones_like(x), x])
    return y, X, g, np.log(m)


def test_proportional_model_recovers_slope_variance():
    y, X, g, off = _sim(np.random.default_rng(1), s1=0.2)
    full = c.poisson_glmm(y, X, X, g, off)
    ri = c.poisson_glmm(y, X, X[:, :1], g, off)
    p = c.p_boundary(2 * (full["llf"] - ri["llf"]), 2)
    assert p < 0.001
    assert 0.12 < math.sqrt(full["Sigma"][1, 1]) < 0.3
    assert abs(full["beta"][1] - 0.1) < 0.05


def test_proportional_model_finds_none_for_a_pure_volume_effect():
    """Players differ only in volume (intercepts); output rises in proportion under pressure. On a per-90 additive scale the slopes would track the
    intercepts; on the proportional scale there is no slope variance."""
    rng = np.random.default_rng(2)
    y, X, g, off = _sim(rng, s0=0.6, s1=0.0)
    full = c.poisson_glmm(y, X, X, g, off)
    ri = c.poisson_glmm(y, X, X[:, :1], g, off)
    p = c.p_boundary(2 * (full["llf"] - ri["llf"]), 2)
    assert p > 0.05
    assert math.sqrt(full["Sigma"][1, 1]) < 0.05
    # the same data on the registered per-90 additive scale: slope variance tied to the intercepts
    res = c.lmm(90 * y / np.exp(off), X, X, g, weights=np.exp(off) / 90)
    cov = np.asarray(res.cov_re)
    if cov[1, 1] > 1e-12:
        assert cov[0, 1] / math.sqrt(cov[0, 0] * cov[1, 1]) > 0.5


def test_shape_fit_scores():
    t = np.array([1.0, -0.5, 0.3, 2.0, -1.2])
    assert a2.shape_fit(t[None], t)[0] == pytest.approx(100)
    assert a2.shape_fit((3 * t)[None], t)[0] == pytest.approx(100)          # a scaled-up "elite" version of the template
    assert a2.shape_fit((2 * t + 0.7)[None], t)[0] == pytest.approx(100)
    assert a2.shape_fit((-t)[None], t)[0] == pytest.approx(0)
    o = np.array([1.0, 1.0, -1.0, -1.0, 0.0])
    tt = np.array([1.0, -1.0, 1.0, -1.0, 0.0])
    assert a2.shape_fit(o[None], tt)[0] == pytest.approx(50)
    few = np.array([1.0, np.nan, np.nan, 2.0, np.nan])                     # under 70% of the measures
    assert np.isnan(a2.shape_fit(few[None], t)[0])


def test_style_measures_from_sums():
    import pandas as pd
    S = pd.DataFrame([{k: 0.0 for k in a2.SUMS} | {"n_def": 20, "def_x_sum": 800, "n_def_att": 5, "n_pass": 40, "pass_len_sum": 800, "n_long": 4,
                                                    "fwd_sum": 200, "n_cross": 2, "n_onball": 50, "n_carry": 10, "n_aerial": 3, "n_duel": 12,
                                                    "tempo_sum": 60, "n_tempo": 25, "n_own3": 5, "n_fin3": 20, "n_box": 4}])
    M = a2.measures_from_sums(S).iloc[0]
    assert M.def_height_m == 40 and M.press_share == 0.25 and M.pass_length_m == 20 and M.long_pass_share == 0.1
    assert M.pass_forward_m == 5 and M.cross_share == 0.05 and M.carry_share == 0.2 and M.aerial_share == 0.25
    assert M.tempo_s == 2.4 and M.own_third_share == 0.1 and M.final_third_share == 0.4 and M.box_share == 0.08
    S.loc[0, "n_def"] = 9                                                   # below the minimum: missing, not zero
    assert np.isnan(a2.measures_from_sums(S).iloc[0].def_height_m)


@computed
def test_pressure_amendment_outputs_follow_the_rule():
    d = json.loads((V6 / "pressure_proportional.json").read_text(encoding="utf-8"))
    for k, r in d["measures"].items():
        p = r["proportional"]
        rule = p["p"] < 0.05 and p["slope_reliability"]["reliability"] >= 0.4 and -0.7 <= p["intercept_slope_correlation"] <= 0.7
        assert r["list_shown"] == rule, k
        if not rule:
            assert r["n_performers"] == 0
    assert d["lists_shown"] == [k for k, r in d["measures"].items() if r["list_shown"]]
    assert set(d["not_refitted"]) == {"npxg", "xa", "shots"}
    # the registered outputs are only read by the amendment script
    src = (ROOT / "src" / "v6_amend2.py").read_text(encoding="utf-8")
    for name in ("pressure_tests.json", "pressure_slopes.parquet", "tactic_fit.parquet"):
        for line in [ln for ln in src.splitlines() if name in ln]:
            assert "to_parquet" not in line and "dump(" not in line and "write" not in line.replace("never written", ""), line


@app_built
def test_app_pressure_follows_the_amendment():
    M = json.loads((APPV6 / "models.json").read_text(encoding="utf-8"))
    P = json.loads((APPV6 / "players.json").read_text(encoding="utf-8"))
    L = json.loads((APPV6 / "lists.json").read_text(encoding="utf-8"))
    d = json.loads((V6 / "pressure_proportional.json").read_text(encoding="utf-8"))
    shown = set(d["lists_shown"])
    for v in P.values():
        for r in v.get("pressure", []):
            assert r["measure"] in shown
    for m in L["meta"]["pressure_performers"]:
        if m["measure"] in shown:
            assert m["statement"] is None and m["n"] == d["measures"][m["measure"]]["n_performers"]
        else:
            assert m["rows"] == [] and m["statement"] == d["no_list_statement"]
    card = next(x for x in M["cards"] if x["id"] == "v6-pressure")
    txt = json.dumps(card, ensure_ascii=False)
    assert "Registered" in txt and "Amendment 2" in txt and "post-hoc" in txt
    assert any("Amendment 2" in a for a in card["limits"]["amendments"])
    for f in M["findings"]:
        if f["title"].startswith("Players differ under pressure"):
            assert any(f["title"].endswith(x) for x in M["pressure"]["lists_shown"])


@app_built
def test_tactic_fit_uses_the_amended_score_and_messages():
    M = json.loads((APPV6 / "models.json").read_text(encoding="utf-8"))
    P = json.loads((APPV6 / "players.json").read_text(encoding="utf-8"))
    L = json.loads((APPV6 / "lists.json").read_text(encoding="utf-8"))
    A = json.loads((ROOT / "config" / "v6_amendment_2.json").read_text(encoding="utf-8"))["amendment"]["TACTIC_FIT_STYLE_SHAPE"]
    assert L["meta"]["fit_label"] == A["wording"]
    n_too_few = 0
    for v in P.values():
        for s_, Ls in (v.get("tactic_fit") or {}).items():
            for t in Ls:
                if t["too_few"]:
                    n_too_few += 1
                    assert t["fit"] is None and t["message"] == A["too_few_message"]
                else:
                    assert 0 <= t["fit"] <= 100
                    assert t["lo"] is None or t["lo"] <= t["fit"] <= t["hi"]
                    for x in t["helps"] + t["hurts"]:
                        assert "_" not in x["label"]
    assert n_too_few > 0
    hl = P["315227"]["tactic_fit"]["2025-26"]                               # Haaland: low-block striker slot has too few template players
    assert next(t for t in hl if t["tactic"] == "LOW_BLOCK_541")["too_few"]
    js = (ROOT / "app" / "web" / "js" / "pages" / "v6.js").read_text(encoding="utf-8")
    assert "t.too_few" in js and "t.message" in js
    card = next(x for x in M["cards"] if x["id"] == "v6-fit")
    assert card["verdict_line"] == A["wording"] and "correlation" in json.dumps(card)


@app_built
def test_no_old_counter_label_anywhere():
    files = list(APPV6.glob("*.json")) + list((ROOT / "app" / "web" / "js").rglob("*.js")) + [ROOT / "docs" / "technical_report.md"]
    for p in files:
        t = p.read_text(encoding="utf-8")
        assert "Counter-attacking 4-4-2" not in t and "Counter 4-4-2" not in t, p
    js = (ROOT / "app" / "web" / "js" / "pages" / "v6.js").read_text(encoding="utf-8")
    assert "Counter-attacking (style only)" in js and "defined by style alone" in js


@app_built
def test_no_raw_keys_or_empty_values_in_amended_app_data():
    raw = re.compile(r"\b(?:" + "|".join(a2.STYLE) + r")\b")
    M = json.loads((APPV6 / "models.json").read_text(encoding="utf-8"))
    shown_text = json.dumps([M["cards"], M["glossary"], M["findings"]], ensure_ascii=False)
    assert not raw.search(shown_text)
    for name in ("players.json", "lists.json", "models.json", "teams.json"):
        t = (APPV6 / name).read_text(encoding="utf-8")
        assert "NaN" not in t and "Infinity" not in t, name
    for v in json.loads((APPV6 / "players.json").read_text(encoding="utf-8")).values():
        for Ls in (v.get("tactic_fit") or {}).values():
            for t in Ls:
                for k in ("tactic_label", "slot_label"):
                    assert t[k] and t[k] != "None"
