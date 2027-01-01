"""Unit tests for RNG, simulate_states, model declarations, and design helpers."""

import numpy as np
import pandas as pd
import pytest

from cssem._rng import make_rng
from cssem.design import (
    resolve_cluster_ids,
    resolve_design_weights,
    validate_cluster_assignment,
    weighted_moments,
)
from cssem.model import (
    continuous,
    evaluate_gate,
    gated,
    higher_order,
    manifest,
    mixed_items,
    ordinal,
    specify_measurement,
)
from cssem.simulate import simulate_states


def test_rng_isolation_and_reproducibility() -> None:
    r1 = make_rng(42)
    r2 = make_rng(42)
    np.testing.assert_array_equal(r1.standard_normal(10), r2.standard_normal(10))
    with pytest.raises(ValueError, match="seed"):
        make_rng(-1)
    with pytest.raises(ValueError, match="seed"):
        make_rng(True)


def test_simulate_states_shape_truth_and_missing() -> None:
    df = simulate_states(n=120, items=4, loading=0.8, missing=0.05, seed=7)
    assert list(df.columns) == ["a1", "a2", "a3", "a4", "b1", "b2", "b3", "b4"]
    assert df.shape == (120, 8)
    truth = df.attrs["truth"]
    assert list(truth.columns) == ["A", "B"]
    assert truth.shape == (120, 2)
    obs = df.to_numpy(dtype=float, na_value=np.nan)
    vals = obs[np.isfinite(obs)]
    assert set(vals).issubset({1.0, 2.0, 3.0, 4.0})
    df2 = simulate_states(n=120, items=4, loading=0.8, missing=0.05, seed=7)
    pd.testing.assert_frame_equal(df, df2)


def test_specify_measurement_declarations_and_validation() -> None:
    m = specify_measurement(
        A=mixed_items(ordinal("a1", "a2", keys=[1, -1]), continuous("a3")),
        B=ordinal(["b1", "b2"]),
        Age=manifest("age", standardize=False, reliability=0.9),
        folds=3,
    )
    assert m.folds == 3
    assert m.constructs["A"].scales == ("ordinal", "ordinal", "continuous")
    assert m.constructs["A"].keys == (1, -1, 1)
    assert m.constructs["Age"].manifest is True
    assert m.constructs["Age"].standardize is False
    assert m.constructs["Age"].reliability == 0.9

    with pytest.raises(ValueError, match="only one construct"):
        specify_measurement(A=ordinal("x1", "x2"), B=ordinal("x2", "x3"))
    with pytest.raises(ValueError, match="at least 2"):
        specify_measurement(A=ordinal("x1", "x2"), folds=1)
    with pytest.raises(ValueError, match="reliability"):
        manifest("age", reliability=0.0)


def test_higher_order_and_gated_validation() -> None:
    m = specify_measurement(
        C1=continuous("c1_1", "c1_2"),
        C2=continuous("c2_1", "c2_2"),
        C3=continuous("c3_1", "c3_2"),
        H=higher_order("C1", "C2", "C3"),
        D=gated(ordinal("d1", "d2"), given="ask == 1"),
        folds=3,
    )
    assert m.all_construct_names == ["C1", "C2", "C3", "D", "H"]
    assert m.gated_names == ["D"]
    assert m.construct_indicators("H") == ("c1_1", "c1_2", "c2_1", "c2_2", "c3_1", "c3_2")

    df = pd.DataFrame({"ask": [1, 0, np.nan, 1]})
    elig = evaluate_gate("D", "ask == 1", df)
    assert elig.iloc[0] is np.True_
    assert elig.iloc[1] is np.False_
    assert pd.isna(elig.iloc[2])
    assert elig.iloc[3] is np.True_

    with pytest.raises(ValueError, match="equal_loadings"):
        specify_measurement(
            C1=continuous("c1_1", "c1_2"),
            C2=continuous("c2_1", "c2_2"),
            H=higher_order("C1", "C2"),
        )
    with pytest.raises(ValueError, match="Nested gates"):
        specify_measurement(
            D=gated(ordinal("d1", "d2"), given="ask == 1"),
            E=gated(ordinal("e1", "e2"), given="d1 == 1"),
        )


def test_design_weights_and_cluster_validation() -> None:
    df = pd.DataFrame({"w": [1.0, 2.0, 3.0, 2.0], "c": ["u1", "u1", "u2", "u2"]})
    w = resolve_design_weights({"weights": "w"}, df)
    assert w is not None
    assert np.isclose(np.mean(w), 1.0)
    mean, var = weighted_moments([1.0, 2.0, 3.0, 4.0], w)
    assert np.isfinite(mean) and var > 0

    with pytest.raises(ValueError, match="strata"):
        resolve_design_weights({"strata": "s"}, df)
    with pytest.raises(ValueError, match="strictly positive"):
        resolve_design_weights({"weights": [1.0, 0.0, 1.0, 1.0]}, df)

    cids = resolve_cluster_ids("c", df)
    validate_cluster_assignment(cids, np.array([1, 1, 2, 2]))
    with pytest.raises(ValueError, match="leakage"):
        validate_cluster_assignment(cids, np.array([1, 2, 2, 2]))
