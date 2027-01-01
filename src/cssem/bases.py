"""Basis builders and monotone projected least squares for structural edges.

Mirrors upstream `R/structure.R` basis helpers (commit 8e44457):
- Convex + concave hinge basis at the 20th/50th/80th quantiles
- Projected gradient descent (PGD) with sign constraints
- Natural cubic spline basis matching R's `splines::ns()` (cubic B-splines
  with QR projection enforcing zero second derivative at boundary knots,
  linear extrapolation outside boundary knots, and tied-knot fallback).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.interpolate import BSpline


@dataclass
class BasisInfo:
    """Metadata needed to evaluate a trained structural edge basis on new data."""

    shape: str
    knots: np.ndarray | None = None
    boundary: tuple[float, float] | None = None
    qr_q_tail: np.ndarray | None = None  # Orthogonal complement from R splines::ns()
    terms: tuple[str, ...] | None = None


def is_monotone_shape(shape: str) -> bool:
    return shape in ("monotone_increasing", "monotone_decreasing")


def shape_df(shape: str) -> int:
    if shape.startswith("smooth_"):
        return int(shape.split("_", 1)[1])
    if shape == "smooth":
        return 3
    if is_monotone_shape(shape):
        return 3
    return 1


def shape_complexity(shape: str) -> int:
    if shape in ("linear", "product"):
        return 1
    if is_monotone_shape(shape):
        return 2
    return 2 + shape_df(shape)


def hinge_basis(x: np.ndarray, knots: np.ndarray | Sequence[float]) -> np.ndarray:
    """Build convex ``(x - k)_+`` and concave ``min(0, x - k)`` hinge columns."""
    xv = np.asarray(x, dtype=float)
    kv = np.asarray(knots, dtype=float)
    if kv.size == 0:
        return xv[:, None]
    diff = xv[:, None] - kv[None, :]
    convex = np.maximum(0.0, diff)
    concave = np.minimum(0.0, diff)
    return np.hstack((convex, concave))


def _bspline_design_and_d2(
    x: np.ndarray,
    knots: np.ndarray,
    boundary: tuple[float, float],
    order: int = 4,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate cubic B-spline basis (without intercept) and boundary 2nd derivatives."""
    lo, hi = float(boundary[0]), float(boundary[1])
    # Full clamped knot vector matching R's splines::splineDesign()
    full_t = np.concatenate((np.repeat(lo, order), knots, np.repeat(hi, order)))
    n_basis = full_t.size - order
    eye = np.eye(n_basis, dtype=float)
    bs = BSpline(full_t, eye, k=order - 1, extrapolate=True)

    # Evaluate inside [lo, hi]; extrapolate linearly outside boundary knots.
    inside = (x >= lo) & (x <= hi)
    basis = np.empty((x.shape[0], n_basis), dtype=float)
    if np.any(inside):
        basis[inside, :] = bs(x[inside])
    below = x < lo
    if np.any(below):
        val_lo = bs(lo)
        slope_lo = bs(lo, nu=1)
        basis[below, :] = val_lo[None, :] + (x[below] - lo)[:, None] * slope_lo[None, :]
    above = x > hi
    if np.any(above):
        val_hi = bs(hi)
        slope_hi = bs(hi, nu=1)
        basis[above, :] = val_hi[None, :] + (x[above] - hi)[:, None] * slope_hi[None, :]

    # Second derivatives at both boundary knots (2 x n_basis).
    d2 = np.vstack((bs(lo, nu=2), bs(hi, nu=2)))
    return basis, d2


def _ns_basis(
    x: np.ndarray,
    df: int | None = None,
    knots: np.ndarray | None = None,
    boundary: tuple[float, float] | None = None,
    qr_q_tail: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, tuple[float, float], np.ndarray]:
    """Compute natural cubic spline basis matching R's ``splines::ns(..., intercept=FALSE)``."""
    xv = np.asarray(x, dtype=float)
    if boundary is None:
        lo = float(np.nanmin(xv))
        hi = float(np.nanmax(xv))
        boundary = (lo, hi)
    else:
        lo, hi = float(boundary[0]), float(boundary[1])
        boundary = (lo, hi)

    if knots is None:
        if df is None:
            raise ValueError("Supply either df or knots for natural spline basis.")
        n_int = int(df) - 1
        if n_int > 0:
            probs = np.arange(1, n_int + 1, dtype=float) / (n_int + 1.0)
            # R quantile type=7 matches numpy default linear method.
            kv = np.quantile(xv[np.isfinite(xv)], probs)
        else:
            kv = np.array([], dtype=float)
    else:
        kv = np.asarray(knots, dtype=float)

    basis_full, d2 = _bspline_design_and_d2(xv, kv, boundary, order=4)
    # R's ns(intercept=FALSE) drops the first basis column (matching constant removal).
    basis_sub = basis_full[:, 1:]
    const_sub = d2[:, 1:]
    if qr_q_tail is None:
        q, _ = np.linalg.qr(const_sub.T, mode="complete")
        qr_q_tail = q[:, 2:]
    projected = basis_sub @ qr_q_tail
    return projected, kv, boundary, qr_q_tail


def train_basis(x: np.ndarray, shape: str) -> tuple[np.ndarray, BasisInfo]:
    """Fit basis matrix and metadata for one structural predictor edge."""
    xv = np.asarray(x, dtype=float)
    if shape == "linear":
        return xv[:, None], BasisInfo(shape="linear")
    if shape.startswith("smooth"):
        df = shape_df(shape)
        boundary = (float(np.nanmin(xv)), float(np.nanmax(xv)))
        try:
            if boundary[1] <= boundary[0]:
                raise ValueError("Degenerate range")
            basis, kv, bnd, q_tail = _ns_basis(xv, df=df, boundary=boundary)
            if np.any(kv <= bnd[0]) or np.any(kv >= bnd[1]) or np.unique(kv).size != kv.size:
                raise ValueError("Boundary or duplicate knots")
            return basis, BasisInfo(shape=shape, knots=kv, boundary=bnd, qr_q_tail=q_tail)
        except ValueError:
            # Tied-score fallback matching R's .train_basis().
            probs = np.arange(1, df, dtype=float) / float(df)
            kv = np.unique(np.quantile(xv[np.isfinite(xv)], probs))
            kv = kv[(kv > boundary[0]) & (kv < boundary[1])]
            if kv.size == 0 or boundary[1] <= boundary[0]:
                return xv[:, None], BasisInfo(shape=shape, knots=None, boundary=None)
            basis, kv, bnd, q_tail = _ns_basis(xv, knots=kv, boundary=boundary)
            return basis, BasisInfo(shape=shape, knots=kv, boundary=bnd, qr_q_tail=q_tail)

    # Monotone hinge basis at 20th/50th/80th quantiles strictly inside range.
    lo = float(np.nanmin(xv))
    hi = float(np.nanmax(xv))
    kv = np.unique(np.quantile(xv[np.isfinite(xv)], [0.20, 0.50, 0.80]))
    kv = kv[(kv > lo) & (kv < hi)]
    return hinge_basis(xv, kv), BasisInfo(shape=shape, knots=kv)


def predict_basis(x: np.ndarray, info: BasisInfo) -> np.ndarray:
    """Evaluate a previously trained edge basis on new predictor values."""
    xv = np.asarray(x, dtype=float)
    if info.shape == "linear":
        return xv[:, None]
    if info.shape.startswith("smooth"):
        if info.boundary is None or info.knots is None or info.qr_q_tail is None:
            return xv[:, None]
        basis, _, _, _ = _ns_basis(
            xv,
            knots=info.knots,
            boundary=info.boundary,
            qr_q_tail=info.qr_q_tail,
        )
        return basis
    assert info.knots is not None
    return hinge_basis(xv, info.knots)


def projected_least_squares(
    design: np.ndarray,
    y: np.ndarray,
    constrained: Sequence[int],
    directions: Sequence[int],
    max_iter: int = 1500,
    tol: float = 1e-8,
) -> np.ndarray:
    """Projected gradient descent with non-negative/non-positive column constraints.

    Mirrors R's `.projected_least_squares()` using 0-based ``constrained`` indices.
    """
    n, p = design.shape
    coef = np.zeros(p, dtype=float)
    gram = (design.T @ design) / float(n)
    max_eig = float(np.max(np.linalg.eigvalsh(gram)))
    step = 1.0 / max(max_eig, 1e-6)
    cons_arr = np.asarray(constrained, dtype=int)
    dir_arr = np.asarray(directions, dtype=int)
    inc = cons_arr[dir_arr > 0]
    dec = cons_arr[dir_arr < 0]

    for _ in range(max_iter):
        grad = (design.T @ (design @ coef - y)) / float(n)
        updated = coef - step * grad
        if inc.size:
            updated[inc] = np.maximum(updated[inc], 0.0)
        if dec.size:
            updated[dec] = np.minimum(updated[dec], 0.0)
        if float(np.max(np.abs(updated - coef))) < tol:
            coef = updated
            break
        coef = updated
    return coef
