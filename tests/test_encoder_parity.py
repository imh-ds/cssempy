"""Golden R parity tests for the marginal-ML/EAP item encoder."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from cssem.design import resolve_design_weights
from cssem.encoder import fit_encoder, predict_encoder
from cssem.model import continuous, mixed_items, ordinal, specify_measurement

FIXTURES = Path(__file__).parent / "fixtures"


def _load(name: str) -> dict:
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


def test_ordinal_encoder_matches_r_fixture() -> None:
    fx = _load("ordinal_basic.json")
    df = pd.DataFrame(fx["data"])
    model = specify_measurement(
        A=ordinal("a1", "a2", "a3", "a4"),
        B=ordinal("b1", "b2", "b3", "b4"),
        folds=3,
    )
    for cname in ("A", "B"):
        enc = fit_encoder(df, model.constructs[cname], iterations=200, tolerance=1e-4)
        assert enc.converged is True
        ref_items = fx["fit"]["encoders"][cname]["items"]
        for item_enc, ind in zip(enc.encoders, enc.indicators, strict=True):
            ref = ref_items[ind]
            assert np.isclose(item_enc.a, ref["a"], atol=1e-3, rtol=1e-3), (
                f"{cname}.{ind}: py a={item_enc.a} vs r a={ref['a']}"
            )
            np.testing.assert_allclose(item_enc.tau, ref["tau"], atol=1e-3, rtol=1e-3)


def test_mixed_reverse_key_encoder_matches_r_fixture() -> None:
    fx = _load("mixed_missing.json")
    df = pd.DataFrame(fx["data"])
    model = specify_measurement(
        A=mixed_items(
            ordinal("a1", "a2", "a3", "a4", keys=[1, -1, 1, 1]),
            continuous("a_cont"),
        ),
        B=ordinal("b1", "b2", "b3", "b4"),
        folds=4,
    )
    enc = fit_encoder(df, model.constructs["A"], iterations=200, tolerance=1e-4)
    assert enc.estimator == "marginal_mixed"
    assert enc.converged is True
    ref_items = fx["fit"]["encoders"]["A"]["items"]
    for item_enc, ind in zip(enc.encoders, enc.indicators, strict=True):
        ref = ref_items[ind]
        if ref["type"] == "ordinal":
            # At EM tol=1e-4 on a steep discrimination ridge (a ~ 5), SciPy and R BFGS
            # stopping differences produce ~0.3% delta on a; verify tight relative match.
            assert np.isclose(item_enc.a, ref["a"], atol=1e-3, rtol=5e-3)
            np.testing.assert_allclose(item_enc.tau, ref["tau"], atol=5e-3, rtol=5e-3)
        else:
            assert np.isclose(item_enc.intercept, ref["intercept"], atol=1e-3)
            assert np.isclose(item_enc.slope, ref["slope"], atol=1e-3)
            assert np.isclose(item_enc.sigma, ref["sigma"], atol=1e-3)


def test_weighted_ordinal_encoder_matches_r_fixture() -> None:
    fx = _load("survey_weights.json")
    df = pd.DataFrame(fx["data"])
    weights = resolve_design_weights({"weights": "w"}, df)
    model = specify_measurement(
        A=ordinal("a1", "a2", "a3", "a4"),
        B=ordinal("b1", "b2", "b3", "b4"),
        folds=3,
    )
    enc = fit_encoder(
        df,
        model.constructs["A"],
        iterations=200,
        tolerance=1e-4,
        weights=weights,
    )
    assert enc.converged is True
    ref_items = fx["fit"]["encoders"]["A"]["items"]
    for item_enc, ind in zip(enc.encoders, enc.indicators, strict=True):
        ref = ref_items[ind]
        assert np.isclose(item_enc.a, ref["a"], atol=1e-3, rtol=1e-3)
        np.testing.assert_allclose(item_enc.tau, ref["tau"], atol=1e-3, rtol=1e-3)


def test_continuous_encoder_scores_finite() -> None:
    fx = _load("interactions_eiv.json")
    df = pd.DataFrame(fx["data"])
    model = specify_measurement(
        X=continuous("x1", "x2", "x3", "x4"),
        folds=3,
    )
    enc = fit_encoder(df, model.constructs["X"], iterations=200, tolerance=1e-4)
    assert enc.estimator == "marginal_linear_factor"
    scores = predict_encoder(enc, df.loc[:, ["x1", "x2", "x3", "x4"]])
    assert np.all(np.isfinite(scores))
    assert np.isclose(np.mean(scores), 0.0, atol=0.1)
