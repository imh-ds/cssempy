"""End-to-end Phase 2 tests and golden R parity checks for associate() & EIV."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

import cssem

FIXTURES = Path(__file__).parent / "fixtures"


def _load(name: str) -> dict:
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


def test_ordinal_associate_matches_r_fixture() -> None:
    fx = _load("ordinal_basic.json")
    df = pd.DataFrame(fx["data"])
    folds = np.asarray(fx["folds"], dtype=int)
    model = cssem.specify_measurement(
        A=cssem.ordinal("a1", "a2", "a3", "a4"),
        B=cssem.ordinal("b1", "b2", "b3", "b4"),
        folds=3,
    )
    fit = cssem.fit_states(
        model, df, seed=1, iterations=200, tolerance=1e-4, split=folds, diagnostics=False
    )
    struct = cssem.specify_structure("B ~ linear(A)", order=["A", "B"])
    assoc = cssem.associate(fit, struct, folds=folds, structural_repeats=1, seed=2)

    ref = fx["association"]["corrected_effects"]
    py_row = assoc.corrected_effects.iloc[0]
    assert np.isclose(py_row["naive_estimate"], ref["naive_estimate"][0], atol=2e-3)
    assert np.isclose(py_row["corrected_estimate"], ref["corrected_estimate"][0], atol=3e-3)
    assert np.isclose(
        py_row["latent_standardized_estimate"],
        ref["latent_standardized_estimate"][0],
        atol=3e-3,
    )
    assert bool(py_row["eiv_stable"]) is True

    # Downstream helpers
    led = cssem.effect_ledger(assoc)
    assert len(led) == 1
    pt = cssem.parameter_table(assoc)
    assert len(pt) == 1
    card = cssem.effect_card(assoc, "B", "A")
    assert card["selected_shape"] == "linear"
    rep = cssem.evidence_report(assoc)
    assert rep["status"] == "associational"
    preds = cssem.predict_association(assoc, df.iloc[:10])
    assert "B" in preds.columns and np.all(np.isfinite(preds["B"]))
    outer = cssem.validate_outer(fit, struct)
    assert len(outer) == 1 and outer["rmse"].iloc[0] > 0


def test_interaction_eiv_coding_invariance_matches_r_fixture() -> None:
    fx = _load("interactions_eiv.json")
    df = pd.DataFrame(fx["data"])
    folds = np.asarray(fx["folds"], dtype=int)
    struct = cssem.specify_structure(
        "Y ~ linear(X) + linear(W) + X:W",
        order=["X", "W", "Y"],
    )

    fit01 = cssem.fit_states(
        cssem.specify_measurement(
            X=cssem.continuous("x1", "x2", "x3", "x4"),
            Y=cssem.continuous("y1", "y2", "y3", "y4"),
            W=cssem.manifest("w01", standardize=False),
            folds=3,
        ),
        df,
        seed=21,
        iterations=200,
        tolerance=1e-4,
        split=folds,
        diagnostics=False,
    )
    fitpm = cssem.fit_states(
        cssem.specify_measurement(
            X=cssem.continuous("x1", "x2", "x3", "x4"),
            Y=cssem.continuous("y1", "y2", "y3", "y4"),
            W=cssem.manifest("w_pm", standardize=False),
            folds=3,
        ),
        df,
        seed=21,
        iterations=200,
        tolerance=1e-4,
        split=folds,
        diagnostics=False,
    )
    a01 = cssem.associate(fit01, struct, folds=folds, structural_repeats=1, seed=22)
    apm = cssem.associate(fitpm, struct, folds=folds, structural_repeats=1, seed=22)

    ref01 = fx["coding_01"]["corrected_effects"]
    for pred in ("X", "W", "X:W"):
        r_idx = ref01["predictor"].index(pred)
        py_r = a01.corrected_effects.loc[a01.corrected_effects["predictor"] == pred].iloc[0]
        assert np.isclose(py_r["naive_estimate"], ref01["naive_estimate"][r_idx], atol=2e-3)
        assert np.isclose(py_r["corrected_estimate"], ref01["corrected_estimate"][r_idx], atol=3e-3)

    # Coding invariance: 0/1 moderator vs -1/1 moderator scales X:W slope by exactly 2.0.
    xw01 = float(a01.corrected_effects.loc[a01.corrected_effects["predictor"] == "X:W", "corrected_estimate"].iloc[0])
    xwpm = float(apm.corrected_effects.loc[apm.corrected_effects["predictor"] == "X:W", "corrected_estimate"].iloc[0])
    assert np.isclose(xw01 / xwpm, 2.0, atol=1e-6)


def test_categorical_outcomes_and_marginal_contrast_match_r_fixture() -> None:
    fx = _load("categorical_outcomes.json")
    df = pd.DataFrame(fx["data"])
    folds = np.asarray(fx["folds"], dtype=int)
    model = cssem.specify_measurement(
        A=cssem.ordinal("a1", "a2", "a3", "a4"),
        B=cssem.ordinal("b1", "b2", "b3", "b4"),
        BinY=cssem.manifest("bin_y", standardize=False),
        OrdY=cssem.manifest("ord_y", standardize=False),
        folds=3,
    )
    fit = cssem.fit_states(
        model, df, seed=32, iterations=200, tolerance=1e-4, split=folds, diagnostics=False
    )
    b_struct = cssem.specify_structure(
        "BinY ~ linear(A) + linear(B) + A:B",
        order=["A", "B", "BinY", "OrdY"],
        families={"BinY": cssem.binary_outcome()},
    )
    o_struct = cssem.specify_structure(
        "OrdY ~ linear(A) + linear(B)",
        order=["A", "B", "BinY", "OrdY"],
        families={"OrdY": cssem.ordinal_outcome()},
    )
    b_assoc = cssem.associate(fit, b_struct, folds=folds, structural_repeats=1, seed=33)
    o_assoc = cssem.associate(fit, o_struct, folds=folds, structural_repeats=1, seed=34)

    b_mc = cssem.marginal_contrast(b_assoc, "BinY", "A", values=[-1.0, 1.0])
    ref_bc = fx["binary"]["contrast"]
    np.testing.assert_allclose(
        b_mc["probability_contrast"].to_numpy(),
        ref_bc["probability_contrast"],
        atol=5e-3,
    )

    o_mc = cssem.marginal_contrast(o_assoc, "OrdY", "A", values=[-1.0, 1.0])
    ref_oc = fx["ordinal"]["contrast"]
    np.testing.assert_allclose(
        o_mc["probability_contrast"].to_numpy(),
        ref_oc["probability_contrast"],
        atol=5e-3,
    )


def test_available_case_mixed_missing_matches_r_fixture() -> None:
    fx = _load("mixed_missing.json")
    df = pd.DataFrame(fx["data"])
    folds = np.asarray(fx["folds"], dtype=int)
    model = cssem.specify_measurement(
        A=cssem.mixed_items(
            cssem.ordinal("a1", "a2", "a3", "a4", keys=[1, -1, 1, 1]),
            cssem.continuous("a_cont"),
        ),
        B=cssem.ordinal("b1", "b2", "b3", "b4"),
        X=cssem.manifest("cov_x"),
        folds=4,
    )
    fit = cssem.fit_states(
        model, df, seed=12, iterations=200, tolerance=1e-4, split=folds, missing_policy="partial", diagnostics=False
    )
    struct = cssem.specify_structure("B ~ linear(A) + linear(X)", order=["X", "A", "B"])
    assoc = cssem.associate(fit, struct, folds=folds, structural_repeats=1, missing_policy="available", seed=13)
    ref = fx["association"]["corrected_effects"]
    assert int(assoc.corrected_effects["n_used"].iloc[0]) == int(ref["n_used"][0])
    for pred in ("A", "X"):
        r_idx = ref["predictor"].index(pred)
        py_r = assoc.corrected_effects.loc[assoc.corrected_effects["predictor"] == pred].iloc[0]
        assert np.isclose(py_r["corrected_estimate"], ref["corrected_estimate"][r_idx], atol=1e-2)


def test_eiv_bootstrap_bca_and_within_between_levels() -> None:
    rng = np.random.default_rng(123)
    n_clusters = 15
    n_per = 16
    n = n_clusters * n_per
    cid = np.repeat(np.arange(n_clusters), n_per)
    u_a = rng.normal(0.0, 0.7, size=n_clusters)[cid]
    a_lat = u_a + rng.normal(0.0, 0.8, size=n)
    b_lat = 0.6 * u_a + 0.5 * (a_lat - u_a) + rng.normal(0.0, 0.6, size=n)
    df = pd.DataFrame(
        {
            "a1": a_lat + rng.normal(0.0, 0.4, size=n),
            "a2": a_lat + rng.normal(0.0, 0.4, size=n),
            "a3": a_lat + rng.normal(0.0, 0.4, size=n),
            "b1": b_lat + rng.normal(0.0, 0.4, size=n),
            "b2": b_lat + rng.normal(0.0, 0.4, size=n),
            "b3": b_lat + rng.normal(0.0, 0.4, size=n),
            "cluster": cid,
        }
    )
    model = cssem.specify_measurement(
        A=cssem.continuous("a1", "a2", "a3"),
        B=cssem.continuous("b1", "b2", "b3"),
        folds=3,
    )
    fit = cssem.fit_states(model, df, cluster="cluster", seed=1, iterations=40, diagnostics=False)
    struct = cssem.specify_structure("B ~ linear(A)", order=["A", "B"])

    assoc_tot = cssem.associate(fit, struct, structural_repeats=1, eiv_bootstrap=99, seed=2)
    row = assoc_tot.corrected_effects.iloc[0]
    assert np.isfinite(row["corrected_se"]) and row["corrected_se"] > 0
    assert 0.0 < row["corrected_p"] < 1.0
    assert row["corrected_ci_low"] < row["corrected_estimate"] < row["corrected_ci_high"]

    assoc_w = cssem.associate(fit, struct, effect_level="within", structural_repeats=1, seed=3)
    assert assoc_w.effect_level == "within"
    assert np.isfinite(assoc_w.corrected_effects["corrected_estimate"].iloc[0])

    assoc_b = cssem.associate(fit, struct, effect_level="between", structural_repeats=1, seed=4)
    assert assoc_b.effect_level == "between"
    assert len(assoc_b.scores) == n_clusters
    assert np.isfinite(assoc_b.corrected_effects["corrected_estimate"].iloc[0])

    boot = cssem.bootstrap_model(assoc_tot, reps=40, seed=5)
    assert len(boot) == 1 and boot["reps_ok"].iloc[0] == 40
