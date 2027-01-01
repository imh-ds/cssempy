"""End-to-end Phase 1 tests and golden R parity checks for fit_states()."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import cssem

FIXTURES = Path(__file__).parent / "fixtures"


def _load(name: str) -> dict:
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


def test_ordinal_fit_states_matches_r_fixture() -> None:
    fx = _load("ordinal_basic.json")
    df = pd.DataFrame(fx["data"])
    folds = np.asarray(fx["folds"], dtype=int)
    model = cssem.specify_measurement(
        A=cssem.ordinal("a1", "a2", "a3", "a4"),
        B=cssem.ordinal("b1", "b2", "b3", "b4"),
        folds=3,
    )
    fit = cssem.fit_states(
        model,
        df,
        seed=1,
        iterations=200,
        tolerance=1e-4,
        split=folds,
        diagnostics=True,
    )
    for cname in ("A", "B"):
        ref_scores = np.asarray(fx["fit"]["scores"][cname], dtype=float)
        py_scores = fit.locked_scores[cname].to_numpy(dtype=float)
        np.testing.assert_allclose(py_scores, ref_scores, atol=2e-3, rtol=2e-3)
        assert np.isclose(fit.reliability[cname], fx["fit"]["reliability"][cname], atol=2e-3)
        assert fit.measurement_engine[cname]["converged"] is True
        assert fit.measurement_engine[cname]["folds_converged"] == 3

    # Diagnostics & metadata extractors
    assess = cssem.measurement_assessment(fit)
    assert list(assess.constructs["construct"]) == ["A", "B"]
    assert len(assess.validity) == 1
    assert np.all(np.isfinite(assess.collinearity["vif"]))

    params = cssem.measurement_parameters(fit)
    assert {"a", "tau_1"}.issubset(set(params["parameter"]))

    irc = cssem.item_response_curve(fit, "A", "a1")
    assert "expected" in irc.columns and len(irc) == 61

    info = cssem.respondent_information(fit, "A")
    assert len(info) == len(df)

    num_diag = cssem.numerical_diagnostics(fit)
    assert len(num_diag) == 8
    assert bool(num_diag["converged"].all())

    card = cssem.construct_card(fit, "A")
    assert card["construct"] == "A"
    assert card["estimator"] == "marginal_graded_response"

    prov = cssem.cssem_provenance(fit)
    assert prov.stage == "fit_states"
    assert prov.input_summary["n_rows"] == len(df)


def test_mixed_missing_fit_states_matches_r_fixture() -> None:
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
        model,
        df,
        seed=12,
        iterations=200,
        tolerance=1e-4,
        split=folds,
        missing_policy="partial",
        diagnostics=False,
    )
    for cname in ("A", "B", "X"):
        ref_scores = np.array(
            [np.nan if v is None else float(v) for v in fx["fit"]["scores"][cname]],
            dtype=float,
        )
        py_scores = fit.locked_scores[cname].to_numpy(dtype=float)
        # On the steep mixed-item EM ridge (a ~ 5), two rows differ by up to 0.01 at tol=1e-4.
        np.testing.assert_allclose(py_scores, ref_scores, atol=1.5e-2, rtol=1e-2, equal_nan=True)
        assert np.isclose(fit.reliability[cname], fx["fit"]["reliability"][cname], atol=5e-3)

    acct = cssem.sample_accounting(fit)
    row_a = acct.summary.loc[acct.summary["target"] == "A"].iloc[0]
    assert row_a["n_prior_only"] == 1
    assert row_a["n_partial"] >= 2


def test_survey_weighted_fit_states_matches_r_fixture() -> None:
    fx = _load("survey_weights.json")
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
        model,
        df,
        seed=41,
        iterations=200,
        tolerance=1e-4,
        split=folds,
        cluster="cluster_id",
        design={"weights": "w"},
        diagnostics=False,
    )
    for cname in ("A", "B", "BinY", "OrdY"):
        ref_scores = np.asarray(fx["fit"]["scores"][cname], dtype=float)
        py_scores = fit.locked_scores[cname].to_numpy(dtype=float)
        np.testing.assert_allclose(py_scores, ref_scores, atol=3e-3, rtol=3e-3)
        assert np.isclose(fit.reliability[cname], fx["fit"]["reliability"][cname], atol=3e-3)


def test_score_states_retain_data_false_and_workers_parity() -> None:
    df = cssem.simulate_states(n=120, seed=5)
    model = cssem.specify_measurement(
        A=cssem.ordinal("a1", "a2", "a3", "a4"),
        B=cssem.ordinal("b1", "b2", "b3", "b4"),
        folds=3,
    )
    fit_seq = cssem.fit_states(
        model, df, seed=3, iterations=40, diagnostics=False, retain_data=False, workers=1
    )
    assert fit_seq.data is None
    assert fit_seq.input_data is None
    with pytest.raises(ValueError, match="retain_data=True"):
        cssem.measurement_assessment(fit_seq)

    scored = cssem.score_states(fit_seq, df.iloc[:15])
    assert list(scored.columns) == ["A", "B"]
    assert len(scored) == 15
    assert np.all(np.isfinite(scored.to_numpy(dtype=float)))

    # Parallel workers must produce identical locked scores and reliabilities.
    fit_par = cssem.fit_states(
        model, df, seed=3, iterations=40, diagnostics=False, retain_data=False, workers=2
    )
    pd.testing.assert_frame_equal(fit_seq.locked_scores, fit_par.locked_scores)
    assert fit_seq.reliability == fit_par.reliability


def test_make_splits_random_group_and_time() -> None:
    df = pd.DataFrame(
        {
            "grp": np.repeat(np.arange(12), 3),
            "t": np.tile(np.arange(6), 6),
        }
    )
    sp_rand = cssem.make_splits(df, method="random", folds=3, seed=1)
    assert set(sp_rand.assignment) == {1, 2, 3}

    sp_grp = cssem.make_splits(df, method="group", folds=4, group="grp", seed=1)
    # Every group stays in one fold.
    assert (pd.DataFrame({"g": df["grp"], "f": sp_grp.assignment}).groupby("g")["f"].nunique() == 1).all()

    sp_time = cssem.make_splits(df, method="time", folds=3, time="t", seed=1)
    assert len(sp_time.outer) == 2
    assert sp_time.outer["train_n"].iloc[1] > sp_time.outer["train_n"].iloc[0]


def test_missing_policies_error_and_listwise() -> None:
    df = cssem.simulate_states(n=100, missing=0.1, seed=9)
    model = cssem.specify_measurement(
        A=cssem.ordinal("a1", "a2", "a3", "a4"),
        B=cssem.ordinal("b1", "b2", "b3", "b4"),
        folds=2,
    )
    with pytest.raises(ValueError, match="missing_policy='error'"):
        cssem.fit_states(model, df, missing_policy="error", iterations=10, diagnostics=False)

    fit_lw = cssem.fit_states(model, df, missing_policy="listwise", iterations=20, diagnostics=False)
    acct = cssem.sample_accounting(fit_lw)
    assert acct.retained_n < acct.input_n
    assert acct.excluded_n > 0
