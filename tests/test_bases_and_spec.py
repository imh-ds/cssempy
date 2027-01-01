"""Unit and golden R parity tests for structure_spec and basis builders."""

import json
from pathlib import Path

import numpy as np
import pytest

from cssem.bases import _ns_basis, hinge_basis, projected_least_squares
from cssem.structure_spec import (
    binary_outcome,
    ordinal_outcome,
    resolve_temporal_order,
    specify_structure,
)

FIXTURES = Path(__file__).parent / "fixtures"


def _load(name: str) -> dict:
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


def test_specify_structure_formula_parsing() -> None:
    st = specify_structure(
        "Y ~ linear(X) + auto_monotone(M) + smooth(Z) + X:M",
        order=["X", "M", "Z", "Y"],
    )
    assert st.effects["Y"] == {
        "X": "linear",
        "M": "auto_monotone",
        "Z": "smooth",
        "X:M": "auto",
    }
    assert resolve_temporal_order(st, ["X", "M", "Z", "Y"]) == ["X", "M", "Z", "Y"]

    with pytest.raises(ValueError, match="Shape wrappers cannot"):
        specify_structure("Y ~ linear(X:M)")
    with pytest.raises(ValueError, match="own predictor"):
        specify_structure("Y ~ linear(Y)")
    with pytest.raises(ValueError, match="Duplicate"):
        specify_structure("Y ~ linear(X) + X")

    st_cat = specify_structure(
        "B ~ linear(A)",
        "O ~ linear(A)",
        families={"B": binary_outcome(), "O": ordinal_outcome([1, 2, 3])},
    )
    assert st_cat.response_families["B"].family == "binomial"
    assert st_cat.response_families["O"].levels == (1, 2, 3)


def test_natural_splines_match_r_fixture() -> None:
    fx = _load("splines_and_polr.json")
    x = np.asarray(fx["x"], dtype=float)
    for key, df in (("ns3", 3), ("ns4", 4)):
        ref = fx[key]
        basis, kv, bnd, _ = _ns_basis(x, df=df)
        ref_basis = np.asarray(ref["basis"], dtype=float)
        np.testing.assert_allclose(kv, ref["knots"], atol=1e-10)
        np.testing.assert_allclose(bnd, ref["boundary"], atol=1e-10)
        # QR orthogonal complement bases can differ by an orthogonal rotation;
        # verify identical column space (projection matrices match to machine precision).
        p_py = basis @ np.linalg.pinv(basis)
        p_r = ref_basis @ np.linalg.pinv(ref_basis)
        np.testing.assert_allclose(p_py, p_r, atol=1e-10)


def test_hinge_basis_and_pgd_match_r_fixture() -> None:
    fx = _load("splines_and_polr.json")
    x = np.asarray(fx["x"], dtype=float)
    knots = np.asarray(fx["hinge"]["knots"], dtype=float)
    ref_basis = np.asarray(fx["hinge"]["basis"], dtype=float)
    py_basis = hinge_basis(x, knots)
    np.testing.assert_allclose(py_basis, ref_basis, atol=1e-10)

    y = np.asarray(fx["hinge"]["y"], dtype=float)
    design = np.column_stack((np.ones(x.size), py_basis))
    coef = projected_least_squares(
        design,
        y,
        constrained=list(range(1, design.shape[1])),
        directions=[1] * py_basis.shape[1],
    )
    np.testing.assert_allclose(coef, fx["hinge"]["pgd_coef"], atol=1e-6)
