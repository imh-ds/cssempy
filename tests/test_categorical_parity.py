"""Golden R parity tests for binary logit, MASS::polr, and sandwich SEs."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from cssem.categorical import (
    fit_binomial_logit,
    fit_ordinal_logit,
    wald_z_p,
)
from cssem.design import resolve_design_weights
from cssem.structure_spec import binary_outcome, ordinal_outcome

FIXTURES = Path(__file__).parent / "fixtures"


def _load(name: str) -> dict:
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


def test_polr_matches_r_micro_fixture() -> None:
    fx = _load("splines_and_polr.json")["polr"]
    x = np.column_stack((fx["x1"], fx["x2"]))
    y = np.asarray(fx["y"], dtype=float)
    fit = fit_ordinal_logit(
        x,
        y,
        predictors=["x1", "x2"],
        family=ordinal_outcome(),
        levels=sorted(np.unique(y)),
    )
    assert fit.converged is True
    np.testing.assert_allclose(fit.coefficients, fx["coef"], atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(fit.zeta, fx["zeta"], atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(np.sqrt(np.diag(fit.vcov)), fx["se"], atol=1e-4, rtol=1e-4)


def test_binomial_and_ordinal_with_weights_match_r_fixtures() -> None:
    # Unweighted binary interaction + ordinal main effects
    fx_cat = _load("categorical_outcomes.json")
    scores = pd.DataFrame(fx_cat["fit"]["scores"])
    x_bin = np.column_stack((scores["A"], scores["B"], scores["A"] * scores["B"]))
    y_bin = scores["BinY"].to_numpy(dtype=float)
    bfit = fit_binomial_logit(x_bin, y_bin, ["A", "B", "A:B"], binary_outcome())
    pt_b = fx_cat["binary"]["association"]["parameter_table"]
    for i, pred in enumerate(("A", "B", "A:B")):
        row = pt_b["predictor"].index(pred)
        assert np.isclose(bfit.coefficients[i + 1], pt_b["estimate"][row], atol=1e-5)
        assert np.isclose(bfit.model_se[i], pt_b["se"][row], atol=1e-5)
        p_val = wald_z_p(bfit.coefficients[1:], bfit.model_se)[i]
        assert np.isclose(p_val, pt_b["p_value"][row], atol=1e-5)

    # Weighted clustered sandwich SEs for binary and ordinal outcomes
    fx_wt = _load("survey_weights.json")
    df_wt = pd.DataFrame(fx_wt["data"])
    wt_scores = pd.DataFrame(fx_wt["fit"]["scores"])
    w = resolve_design_weights({"weights": "w"}, df_wt)
    clusters = df_wt["cluster_id"].to_numpy()

    x_wbin = np.column_stack((wt_scores["A"], wt_scores["B"], wt_scores["A"] * wt_scores["B"]))
    y_wbin = wt_scores["BinY"].to_numpy(dtype=float)
    wbfit = fit_binomial_logit(
        x_wbin, y_wbin, ["A", "B", "A:B"], binary_outcome(), weights=w, clusters=clusters
    )
    pt_wb = fx_wt["binary"]["parameter_table"]
    for i, pred in enumerate(("A", "B", "A:B")):
        row = pt_wb["predictor"].index(pred)
        assert np.isclose(wbfit.coefficients[i + 1], pt_wb["estimate"][row], atol=1e-5)
        assert np.isclose(wbfit.sandwich_se[i], pt_wb["se"][row], atol=1e-4)

    x_word = np.column_stack((wt_scores["A"], wt_scores["B"]))
    y_word = wt_scores["OrdY"].to_numpy(dtype=float)
    wofit = fit_ordinal_logit(
        x_word,
        y_word,
        ["A", "B"],
        ordinal_outcome(),
        levels=sorted(np.unique(y_word)),
        weights=w,
        clusters=clusters,
    )
    pt_wo = fx_wt["ordinal"]["parameter_table"]
    for i, pred in enumerate(("A", "B")):
        row = pt_wo["predictor"].index(pred)
        assert np.isclose(wofit.coefficients[i], pt_wo["estimate"][row], atol=1e-4)
        assert np.isclose(wofit.sandwich_se[i], pt_wo["se"][row], atol=1e-4)
