"""Phase 3 tests and golden R parity checks (higher-order, gated, unique, mediation/mod, groups)."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import cssem

FIXTURES = Path(__file__).parent / "fixtures"


def _load(name: str) -> dict:
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


def test_higher_order_and_gated_match_r_fixture() -> None:
    fx = _load("higher_order_gated.json")
    df = pd.DataFrame(fx["data"])
    folds = np.asarray(fx["folds"], dtype=int)
    model = cssem.specify_measurement(
        C1=cssem.continuous("c1_1", "c1_2", "c1_3"),
        C2=cssem.continuous("c2_1", "c2_2", "c2_3"),
        C3=cssem.continuous("c3_1", "c3_2", "c3_3"),
        H=cssem.higher_order("C1", "C2", "C3"),
        D=cssem.gated(cssem.continuous("d1", "d2", "d3"), given="ask_d == 1"),
        folds=3,
    )
    fit = cssem.fit_states(
        model, df, seed=51, iterations=200, tolerance=1e-4, split=folds, diagnostics=False
    )
    assert fit.higher_order_diagnostics is not None
    assert fit.higher_order_local_fit is not None

    ref_ho = fx["higher_order_diagnostics"]
    py_loadings = fit.higher_order_diagnostics["loading"].to_numpy(dtype=float)
    np.testing.assert_allclose(py_loadings, ref_ho["loading"], atol=1e-2)

    for cname in ("C1", "C2", "C3", "H", "D"):
        ref_sc = np.array([np.nan if v is None else float(v) for v in fx["fit"]["scores"][cname]])
        py_sc = fit.locked_scores[cname].to_numpy(dtype=float)
        np.testing.assert_allclose(py_sc, ref_sc, atol=2e-2, rtol=2e-2, equal_nan=True)

    struct = cssem.specify_structure("D ~ linear(H)", order=["C1", "C2", "C3", "H", "D"])
    assoc = cssem.associate(fit, struct, folds=folds, structural_repeats=1, seed=52)
    ref_corr = fx["association"]["corrected_effects"]
    assert assoc.equation_population["D"] == "ask_d == 1"
    assert int(assoc.corrected_effects["n_used"].iloc[0]) == int(ref_corr["n_used"][0])
    assert np.isclose(
        assoc.corrected_effects["naive_estimate"].iloc[0],
        ref_corr["naive_estimate"][0],
        atol=1e-2,
    )
    assert np.isclose(
        assoc.corrected_effects["corrected_estimate"].iloc[0],
        ref_corr["corrected_estimate"][0],
        atol=2e-2,
    )

    # Structural safety refusals
    with pytest.raises(ValueError, match="measurement, not structure"):
        cssem.associate(fit, cssem.specify_structure("H ~ linear(C1)", order=["C1", "C2", "C3", "H", "D"]))

    # Component unique effects
    ue_comp = cssem.unique_effects(assoc, outcome="D", construct="H", units="component", draws=99, seed=1)
    assert "(omnibus)" in set(ue_comp["unit"])
    assert set(ue_comp["unit"]).issuperset({"C1", "C2", "C3"})


def test_gated_predictor_refusal() -> None:
    rng = np.random.default_rng(7)
    n = 90
    ask = rng.integers(0, 2, size=n)
    df = pd.DataFrame(
        {
            "ask": ask,
            "d1": np.where(ask == 1, rng.normal(size=n), np.nan),
            "d2": np.where(ask == 1, rng.normal(size=n), np.nan),
        }
    )
    model = cssem.specify_measurement(
        Gate=cssem.manifest("ask"),
        D=cssem.gated(cssem.continuous("d1", "d2"), given="ask == 1"),
        folds=3,
    )
    fit = cssem.fit_states(model, df, seed=1, iterations=20, diagnostics=False)
    with pytest.raises(ValueError, match="built from the gate column"):
        cssem.associate(fit, cssem.specify_structure("D ~ linear(Gate)", order=["Gate", "D"]))


def test_unique_effects_items_mediation_moderation_and_groups() -> None:
    rng = np.random.default_rng(42)
    n = 180
    x = rng.normal(size=n)
    w = rng.normal(size=n)
    m = 0.6 * x + rng.normal(0.0, 0.7, size=n)
    y = 0.3 * x + 0.5 * m + 0.25 * w + 0.3 * x * w + rng.normal(0.0, 0.6, size=n)
    grp = rng.choice(["A", "B"], size=n)
    df = pd.DataFrame(
        {
            "x1": x + rng.normal(0.0, 0.4, size=n),
            "x2": x + rng.normal(0.0, 0.4, size=n),
            "x3": x + rng.normal(0.0, 0.4, size=n),
            "m1": m + rng.normal(0.0, 0.4, size=n),
            "m2": m + rng.normal(0.0, 0.4, size=n),
            "m3": m + rng.normal(0.0, 0.4, size=n),
            "y1": y + rng.normal(0.0, 0.4, size=n),
            "y2": y + rng.normal(0.0, 0.4, size=n),
            "y3": y + rng.normal(0.0, 0.4, size=n),
            "w": w,
            "grp": grp,
        }
    )
    model = cssem.specify_measurement(
        X=cssem.continuous("x1", "x2", "x3"),
        M=cssem.continuous("m1", "m2", "m3"),
        Y=cssem.continuous("y1", "y2", "y3"),
        W=cssem.manifest("w"),
        folds=3,
    )
    fit = cssem.fit_states(model, df, seed=1, iterations=40, diagnostics=False)

    # Mediation (linear additive)
    st_med = cssem.specify_structure("M ~ linear(X)", "Y ~ linear(X) + linear(M)", order=["X", "W", "M", "Y"])
    a_med = cssem.associate(fit, st_med, structural_repeats=1, seed=2)
    ind = cssem.indirect_effect(a_med, "X", "Y", delta=1.0, reps=40, seed=3)
    led = cssem.indirect_effect_ledger(ind)
    tot = float(led.loc[led["effect"] == "total", "estimate"].iloc[0])
    dir_e = float(led.loc[led["effect"] == "direct", "estimate"].iloc[0])
    ind_e = float(led.loc[led["effect"] == "indirect_total", "estimate"].iloc[0])
    assert np.isclose(tot, dir_e + ind_e, atol=1e-10)
    assert ind_e > 0.1

    # Unique effects (items)
    ue_item = cssem.unique_effects(a_med, outcome="Y", construct="X", units="item", draws=49, seed=4)
    assert "(omnibus)" in set(ue_item["unit"])
    assert set(ue_item["unit"]).issuperset({"x1", "x2", "x3"})

    # Group comparison & descriptive measurement invariance
    gc = cssem.group_comparison(a_med, "grp", permutations=49, seed=5)
    assert len(gc) >= 2 and "p_permutation" in gc.columns
    mi = cssem.measurement_invariance(fit, "grp", constructs=["X"])
    assert len(mi) == 3

    # Moderation (conditional slopes & conditional indirect)
    st_mod = cssem.specify_structure(
        "M ~ linear(X) + linear(W) + X:W",
        "Y ~ linear(X) + linear(M) + linear(W) + X:W",
        order=["X", "W", "M", "Y"],
    )
    a_mod = cssem.associate(fit, st_mod, structural_repeats=1, seed=6)
    cs = cssem.conditional_slopes(a_mod, "Y", "X", "W", levels=[-1, 0, 1], reps=40, seed=7)
    assert len(cs) == 3
    assert cs["corrected_slope"].iloc[2] > cs["corrected_slope"].iloc[0]
    cie = cssem.conditional_indirect_effect(a_mod, "X", "Y", "W", levels=[-1, 0, 1], reps=30, seed=8)
    assert len(cie) == 3
