"""Tests for input parsing, ordinal validation, preflight checks, and sample accounting."""

import numpy as np
import pandas as pd
import pytest

from cssem.encoder import as_numeric_values, prepare_for_encoder, prepare_item
from cssem.missing_data import measurement_sample_ledger
from cssem.model import continuous, gated, manifest, ordinal, specify_measurement
from cssem.preflight import check_data, check_model


def test_text_missing_and_ordinal_validation() -> None:
    s = pd.Series(["1", "2", "", "   ", "NA", "3"])
    y, lev = prepare_item(s, "ordinal", key=1)
    assert lev == [1, 2, 3]
    assert np.isnan(y[2]) and np.isnan(y[3]) and np.isnan(y[4])
    np.testing.assert_array_equal(y[[0, 1, 5]], [0.0, 1.0, 2.0])

    # Reverse keying flips codes inside observed category schema.
    y_rev, lev_rev = prepare_item(pd.Series([1, 2, 3, np.nan]), "ordinal", key=-1)
    assert lev_rev == [1, 2, 3]
    np.testing.assert_array_equal(y_rev[:3], [2.0, 1.0, 0.0])
    assert np.isnan(y_rev[3])

    # Unorderable text must fail.
    with pytest.raises(ValueError, match="no inferable category order"):
        prepare_item(pd.Series(["always", "never", "often"]), "ordinal", key=1)

    # Fractional values must fail.
    with pytest.raises(ValueError, match="whole-number"):
        prepare_item(pd.Series([1.0, 2.5, 3.0]), "ordinal", key=1)

    # Ordered categorical preserves declared level order.
    cat = pd.Categorical(["low", "high", "mid", "low"], categories=["low", "mid", "high"], ordered=True)
    yc, levc = prepare_item(pd.Series(cat), "ordinal", key=1)
    assert levc == ["low", "mid", "high"]
    np.testing.assert_array_equal(yc, [0.0, 2.0, 1.0, 0.0])

    # Unseen category on new data raises.
    with pytest.raises(ValueError, match="unseen ordinal category"):
        prepare_for_encoder(pd.Series([1, 4]), "ordinal", key=1, levels=[1, 2, 3])

    # Non-numeric text in continuous column raises.
    with pytest.raises(ValueError, match="numeric values"):
        as_numeric_values(pd.Series(["1.2", "abc"]), "continuous")


def test_preflight_checks() -> None:
    m = specify_measurement(
        A=ordinal("a1", "a2"),
        B=continuous("b1", "b2"),
        X=manifest("x"),
        folds=3,
    )
    assert len(check_model(m)) == 0
    assert (check_model("not_a_model")["code"] == "invalid_model_class").any()

    df = pd.DataFrame(
        {
            "a1": [1, 2, 3, np.nan],
            "a2": [2, 1, 3, 2],
            "b1": [1.0, 2.0, 3.0, 4.0],
            "b2": [5.0, 5.0, 5.0, 5.0],
            "x": [1.0, 2.0, 3.0, 4.0],
        }
    )
    issues = check_data(m, df, missing_policy="partial")
    assert "constant_indicator" in set(issues["code"])
    assert "partial_missingness" in set(issues["code"])

    issues_err = check_data(m, df, missing_policy="error")
    assert "missing_values" in set(issues_err["code"])


def test_sample_accounting_statuses_and_gates() -> None:
    m = specify_measurement(
        A=ordinal("a1", "a2"),
        D=gated(continuous("d1", "d2"), given="ask == 1"),
        folds=2,
    )
    df = pd.DataFrame(
        {
            "a1": [1, np.nan, np.nan, 2],
            "a2": [2, 1, np.nan, 3],
            "ask": [1, 0, np.nan, 1],
            "d1": [1.0, np.nan, np.nan, 2.0],
            "d2": [1.5, np.nan, np.nan, 2.5],
        }
    )
    elig = {"D": pd.Series([True, False, pd.NA, True], dtype="boolean")}
    scores = pd.DataFrame({"A": [0.1, 0.2, 0.0, 0.3], "D": [0.5, np.nan, np.nan, -0.5]})
    acct = measurement_sample_ledger(
        m,
        df,
        retained_ids=np.array([0, 1, 2, 3]),
        scores=scores,
        policy="partial",
        eligibility=elig,
    )
    s_a = acct.summary.loc[acct.summary["target"] == "A"].iloc[0]
    assert s_a["n_complete"] == 2
    assert s_a["n_partial"] == 1
    assert s_a["n_prior_only"] == 1

    s_d = acct.summary.loc[acct.summary["target"] == "D"].iloc[0]
    assert s_d["n_complete"] == 2
    assert s_d["n_skipped"] == 1
    assert s_d["n_gate_unknown"] == 1
