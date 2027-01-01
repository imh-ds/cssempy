"""Binary logistic and proportional-odds ordinal logit structural fitters.

Mirrors upstream `R/structure.R` categorical fitting and sandwich covariance
helpers (commit 8e44457, including PR #10 Wald z p-values and PR #13/#14
survey-weighted clustered sandwich SEs) with zero extra dependencies beyond
NumPy and SciPy.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import norm

from cssem.structure_spec import StructuralOutcome, raw_outcome_hint


def _dlogis(x: np.ndarray) -> np.ndarray:
    p = expit(x)
    return p * (1.0 - p)


@dataclass
class CategoricalFit:
    """Fitted binomial or proportional-odds logistic regression model."""

    family: StructuralOutcome
    predictors: tuple[str, ...]
    levels: tuple[int | float, ...]
    coefficients: np.ndarray  # Binomial: [intercept, slopes...]; Ordinal: [slopes...]
    zeta: np.ndarray | None  # Ordinal cutpoints (K-1,)
    vcov: np.ndarray | None
    model_se: np.ndarray  # Per-slope SE (len(predictors),)
    sandwich_se: np.ndarray | None  # Per-slope robust SE when weighted
    converged: bool
    fitted_probs: np.ndarray  # (n, K)


def validate_structural_response(
    values: np.ndarray,
    outcome: str,
    family: StructuralOutcome,
) -> tuple[np.ndarray, tuple[int | float, ...] | None]:
    """Validate observed structural outcome codes for categorical families."""
    vals = np.asarray(values, dtype=float)
    if family.family == "gaussian":
        return vals, None
    if np.any(~np.isfinite(vals)):
        raise ValueError(
            f"Categorical structural outcome '{outcome}' contains non-finite locked scores."
        )
    if family.family == "binomial":
        assert family.levels is not None
        allowed = np.asarray(family.levels, dtype=float)
        if not np.all(np.isin(vals, allowed)):
            raise ValueError(
                f"Binomial structural outcome '{outcome}' must contain only 0/1 locked scores. "
                f"{raw_outcome_hint(outcome, 'coded 0/1')}"
            )
        return vals, family.levels

    if np.any(vals != np.round(vals)):
        raise ValueError(
            f"Ordinal structural outcome '{outcome}' must contain integer locked-score categories. "
            f"{raw_outcome_hint(outcome, 'coded as whole numbers')}"
        )
    observed = tuple(int(round(v)) for v in np.sort(np.unique(vals)))
    levels = observed if family.levels is None else tuple(int(round(v)) for v in family.levels)
    if len(levels) < 2 or not np.all(np.isin(vals, np.asarray(levels, dtype=float))):
        raise ValueError(
            f"Ordinal structural outcome '{outcome}' must use at least two declared integer levels."
        )
    return vals, levels


def fit_binomial_logit(
    x_cols: np.ndarray,
    y: np.ndarray,
    predictors: Sequence[str],
    family: StructuralOutcome,
    weights: np.ndarray | None = None,
    clusters: np.ndarray | None = None,
    max_iter: int = 50,
    tol: float = 1e-10,
) -> CategoricalFit:
    """Fit binary logistic regression via weighted IRLS matching R's ``glm.fit()``."""
    n = x_cols.shape[0]
    w = np.ones(n, dtype=float) if weights is None else np.asarray(weights, dtype=float)
    design = np.column_stack((np.ones(n, dtype=float), x_cols))
    p = design.shape[1]
    beta = np.zeros(p, dtype=float)
    # Initialize intercept at weighted log-odds.
    p_bar = float(np.clip(np.sum(w * y) / max(np.sum(w), 1e-12), 1e-4, 1.0 - 1e-4))
    beta[0] = float(np.log(p_bar / (1.0 - p_bar)))
    converged = False

    for _ in range(max_iter):
        eta = np.clip(design @ beta, -30.0, 30.0)
        mu = expit(eta)
        wt = w * np.maximum(mu * (1.0 - mu), 1e-12)
        score = design.T @ (w * (y - mu))
        hess = (design * wt[:, None]).T @ design
        try:
            step = np.linalg.solve(hess, score)
        except np.linalg.LinAlgError:
            step, *_ = np.linalg.lstsq(hess, score, rcond=None)
        beta_new = beta + step
        if float(np.max(np.abs(step))) < tol:
            beta = beta_new
            converged = True
            break
        beta = beta_new

    eta = np.clip(design @ beta, -30.0, 30.0)
    mu = expit(eta)
    probs = np.column_stack((1.0 - mu, mu))
    wt = w * np.maximum(mu * (1.0 - mu), 1e-12)
    info = (design * wt[:, None]).T @ design
    vcov: np.ndarray | None
    try:
        vcov = np.linalg.inv(info)
        if not np.all(np.isfinite(vcov)):
            vcov = None
    except np.linalg.LinAlgError:
        vcov = None

    if vcov is not None:
        diag = np.diag(vcov)[1:]
        model_se = np.where(np.isfinite(diag) & (diag >= 0), np.sqrt(np.maximum(diag, 0.0)), np.nan)
    else:
        model_se = np.full(len(predictors), np.nan, dtype=float)

    sand_se: np.ndarray | None = None
    if weights is not None and vcov is not None:
        sand = _binomial_sandwich_vcov(vcov, design, y, mu, w, clusters)
        if sand is not None:
            vcov = sand
            diag = np.diag(sand)[1:]
            sand_se = np.where(np.isfinite(diag) & (diag >= 0), np.sqrt(np.maximum(diag, 0.0)), np.nan)
        else:
            sand_se = np.full(len(predictors), np.nan, dtype=float)

    return CategoricalFit(
        family=family,
        predictors=tuple(predictors),
        levels=(0, 1),
        coefficients=beta,
        zeta=None,
        vcov=vcov,
        model_se=model_se,
        sandwich_se=sand_se,
        converged=converged,
        fitted_probs=probs,
    )


def _binomial_sandwich_vcov(
    bread: np.ndarray,
    design: np.ndarray,
    y: np.ndarray,
    mu: np.ndarray,
    weights: np.ndarray,
    clusters: np.ndarray | None,
) -> np.ndarray | None:
    scores = design * (weights * (y - mu))[:, None]
    if not np.all(np.isfinite(bread)) or not np.all(np.isfinite(scores)):
        return None
    if clusters is not None:
        scores = _sum_by_cluster(scores, clusters)
    units = scores.shape[0]
    if units < 2:
        return None
    meat = (scores.T @ scores) * (units / (units - 1.0))
    cov = bread @ meat @ bread
    return cov if np.all(np.isfinite(cov)) else None


def _sum_by_cluster(scores: np.ndarray, clusters: np.ndarray) -> np.ndarray:
    df = pd.DataFrame(scores)
    return df.groupby(pd.Series(clusters).astype(str).to_numpy(), sort=False).sum().to_numpy(dtype=float)


def _unpack_polr(par: np.ndarray, p: int) -> tuple[np.ndarray, np.ndarray]:
    beta = par[:p]
    raw_z = par[p:]
    if raw_z.size == 1:
        zeta = np.array([raw_z[0]], dtype=float)
    else:
        zeta = np.concatenate(([raw_z[0]], raw_z[0] + np.cumsum(np.exp(np.clip(raw_z[1:], -20.0, 20.0)))))
    return beta, zeta


def _polr_nll_and_grad(
    par: np.ndarray,
    x_cols: np.ndarray,
    cat_idx: np.ndarray,
    n_cats: int,
    weights: np.ndarray,
) -> tuple[float, np.ndarray]:
    p = x_cols.shape[1]
    beta, zeta = _unpack_polr(par, p)
    n = x_cols.shape[0]
    eta = x_cols @ beta if p > 0 else np.zeros(n, dtype=float)

    ext_z = np.concatenate(([-np.inf], zeta, [np.inf]))
    upper = ext_z[cat_idx + 1] - eta
    lower = ext_z[cat_idx] - eta
    p_upper = np.where(np.isfinite(upper), expit(upper), 1.0)
    p_lower = np.where(np.isfinite(lower), expit(lower), 0.0)
    prob = np.maximum(p_upper - p_lower, 1e-15)
    nll = float(-np.sum(weights * np.log(prob)))

    f_upper = np.where(np.isfinite(upper), _dlogis(upper), 0.0)
    f_lower = np.where(np.isfinite(lower), _dlogis(lower), 0.0)
    inv_p = weights / prob

    grad_beta = (x_cols.T @ ((f_upper - f_lower) * inv_p)) if p > 0 else np.array([], dtype=float)
    grad_zeta = np.zeros(n_cats - 1, dtype=float)
    has_u = cat_idx < (n_cats - 1)
    has_l = cat_idx > 0
    if np.any(has_u):
        np.add.at(grad_zeta, cat_idx[has_u], -f_upper[has_u] * inv_p[has_u])
    if np.any(has_l):
        np.add.at(grad_zeta, cat_idx[has_l] - 1, f_lower[has_l] * inv_p[has_l])

    grad = np.empty_like(par)
    if p > 0:
        grad[:p] = grad_beta
    grad[p] = float(np.sum(grad_zeta))
    if n_cats > 2:
        tail = np.cumsum(grad_zeta[:0:-1])[::-1]
        grad[p + 1 :] = tail * np.exp(np.clip(par[p + 1 :], -20.0, 20.0))
    return nll, grad


def _polr_nll_direct(
    theta: np.ndarray,
    x_cols: np.ndarray,
    cat_idx: np.ndarray,
    n_cats: int,
    weights: np.ndarray,
) -> float:
    """NLL directly in ``(beta, zeta)`` space for exact Hessian computation."""
    p = x_cols.shape[1]
    beta = theta[:p]
    zeta = theta[p:]
    if n_cats > 2 and np.any(np.diff(zeta) <= 1e-12):
        return 1e30
    eta = x_cols @ beta if p > 0 else np.zeros(x_cols.shape[0], dtype=float)
    ext_z = np.concatenate(([-np.inf], zeta, [np.inf]))
    upper = ext_z[cat_idx + 1] - eta
    lower = ext_z[cat_idx] - eta
    p_upper = np.where(np.isfinite(upper), expit(upper), 1.0)
    p_lower = np.where(np.isfinite(lower), expit(lower), 0.0)
    prob = np.maximum(p_upper - p_lower, 1e-15)
    return float(-np.sum(weights * np.log(prob)))


def _numeric_hessian(fn: Any, x: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    """Central finite-difference Hessian matching MASS::polr(Hess=TRUE)."""
    k = x.size
    hess = np.zeros((k, k), dtype=float)
    f0 = fn(x)
    for i in range(k):
        ei = np.zeros(k, dtype=float)
        ei[i] = eps
        fp = fn(x + ei)
        fm = fn(x - ei)
        hess[i, i] = (fp - 2.0 * f0 + fm) / (eps**2)
        for j in range(i + 1, k):
            ej = np.zeros(k, dtype=float)
            ej[j] = eps
            fpp = fn(x + ei + ej)
            fpm = fn(x + ei - ej)
            fmp = fn(x - ei + ej)
            fmm = fn(x - ei - ej)
            val = (fpp - fpm - fmp + fmm) / (4.0 * eps**2)
            hess[i, j] = val
            hess[j, i] = val
    return hess


def fit_ordinal_logit(
    x_cols: np.ndarray,
    y: np.ndarray,
    predictors: Sequence[str],
    family: StructuralOutcome,
    levels: Sequence[int | float],
    weights: np.ndarray | None = None,
    clusters: np.ndarray | None = None,
) -> CategoricalFit:
    """Fit proportional-odds cumulative logit matching ``MASS::polr()``."""
    n, p = x_cols.shape
    lev = tuple(levels)
    n_cats = len(lev)
    w = np.ones(n, dtype=float) if weights is None else np.asarray(weights, dtype=float)
    lev_map = {float(v): i for i, v in enumerate(lev)}
    cat_idx = np.array([lev_map[float(v)] for v in y], dtype=int)

    # Starting cutpoints from weighted empirical cumulative logits.
    counts = np.bincount(cat_idx, weights=w, minlength=n_cats).astype(float) + 0.5
    cum_p = np.clip(np.cumsum(counts)[:-1] / np.sum(counts), 0.02, 0.98)
    z0 = np.log(cum_p / (1.0 - cum_p))
    if n_cats > 2:
        raw_z0 = np.concatenate(([z0[0]], np.log(np.maximum(np.diff(z0), 0.05))))
    else:
        raw_z0 = np.array([z0[0]], dtype=float)
    start = np.concatenate((np.zeros(p, dtype=float), raw_z0))

    opt = minimize(
        _polr_nll_and_grad,
        start,
        args=(x_cols, cat_idx, n_cats, w),
        method="BFGS",
        jac=True,
        options={"gtol": 1e-8, "maxiter": 200},
    )
    beta, zeta = _unpack_polr(opt.x, p)

    theta = np.concatenate((beta, zeta))
    hess = _numeric_hessian(lambda t: _polr_nll_direct(t, x_cols, cat_idx, n_cats, w), theta)
    vcov: np.ndarray | None
    try:
        vcov = np.linalg.inv(hess)
        if not np.all(np.isfinite(vcov)):
            vcov = None
    except np.linalg.LinAlgError:
        vcov = None

    if vcov is not None and p > 0:
        diag = np.diag(vcov)[:p]
        model_se = np.where(np.isfinite(diag) & (diag >= 0), np.sqrt(np.maximum(diag, 0.0)), np.nan)
    else:
        model_se = np.full(p, np.nan, dtype=float)

    sand_se: np.ndarray | None = None
    if weights is not None and vcov is not None:
        sand = _ordinal_sandwich_vcov(vcov, x_cols, cat_idx, beta, zeta, w, clusters)
        if sand is not None:
            vcov = sand
            diag = np.diag(sand)[:p]
            sand_se = np.where(np.isfinite(diag) & (diag >= 0), np.sqrt(np.maximum(diag, 0.0)), np.nan)
        else:
            sand_se = np.full(p, np.nan, dtype=float)

    probs = predict_ordinal_probs(x_cols, beta, zeta)
    return CategoricalFit(
        family=family,
        predictors=tuple(predictors),
        levels=lev,
        coefficients=beta,
        zeta=zeta,
        vcov=vcov,
        model_se=model_se,
        sandwich_se=sand_se,
        converged=bool(opt.success),
        fitted_probs=probs,
    )


def _ordinal_sandwich_vcov(
    bread: np.ndarray,
    x_cols: np.ndarray,
    cat_idx: np.ndarray,
    beta: np.ndarray,
    zeta: np.ndarray,
    weights: np.ndarray,
    clusters: np.ndarray | None,
) -> np.ndarray | None:
    """Cluster-robust sandwich covariance matching R `.categorical_sandwich_vcov()`."""
    n = x_cols.shape[0]
    eta = x_cols @ beta if x_cols.shape[1] > 0 else np.zeros(n, dtype=float)
    ext_z = np.concatenate(([-np.inf], zeta, [np.inf]))
    upper = ext_z[cat_idx + 1] - eta
    lower = ext_z[cat_idx] - eta
    prob = np.maximum(
        np.where(np.isfinite(upper), expit(upper), 1.0)
        - np.where(np.isfinite(lower), expit(lower), 0.0),
        1e-12,
    )
    f_upper = np.where(np.isfinite(upper), _dlogis(upper), 0.0)
    f_lower = np.where(np.isfinite(lower), _dlogis(lower), 0.0)

    n_zeta = zeta.size
    cut_scores = np.zeros((n, n_zeta), dtype=float)
    for k in range(n_zeta):
        cut_scores[:, k] = (
            (cat_idx == k).astype(float) * f_upper
            - (cat_idx == k + 1).astype(float) * f_lower
        ) / prob
    beta_scores = -x_cols * ((f_upper - f_lower) / prob)[:, None]
    scores = np.hstack((beta_scores, cut_scores)) * weights[:, None]

    if not np.all(np.isfinite(bread)) or not np.all(np.isfinite(scores)):
        return None
    if clusters is not None:
        scores = _sum_by_cluster(scores, clusters)
    units = scores.shape[0]
    if units < 2:
        return None
    cov = bread @ ((scores.T @ scores) * (units / (units - 1.0))) @ bread
    return cov if np.all(np.isfinite(cov)) else None


def predict_ordinal_probs(x_cols: np.ndarray, beta: np.ndarray, zeta: np.ndarray) -> np.ndarray:
    """Return ``(n, K)`` proportional-odds category probabilities."""
    n = x_cols.shape[0]
    eta = x_cols @ beta if x_cols.shape[1] > 0 else np.zeros(n, dtype=float)
    cum = expit(zeta[None, :] - eta[:, None])  # (n, K-1)
    k = zeta.size + 1
    probs = np.empty((n, k), dtype=float)
    probs[:, 0] = cum[:, 0]
    if k > 2:
        probs[:, 1:-1] = cum[:, 1:] - cum[:, :-1]
    probs[:, -1] = 1.0 - cum[:, -1]
    return probs


def wald_z_p(estimates: np.ndarray, se: np.ndarray) -> np.ndarray:
    """Two-sided Wald z-test p-values matching PR #10."""
    out = np.full(estimates.shape, np.nan, dtype=float)
    ok = np.isfinite(estimates) & np.isfinite(se) & (se > 0)
    if np.any(ok):
        z = np.abs(estimates[ok] / se[ok])
        out[ok] = 2.0 * norm.sf(z)
    return out


def categorical_metrics(
    observed: np.ndarray,
    probs: np.ndarray,
    levels: Sequence[int | float],
) -> dict[str, float]:
    """Compute RMSE, R2, log-loss, Brier score, and accuracy for categorical outcomes."""
    lev = np.asarray(levels, dtype=float)
    keep = np.isfinite(observed) & np.all(np.isfinite(probs), axis=1)
    if not np.any(keep):
        return {k: float("nan") for k in ("rmse", "r_squared", "log_loss", "brier", "accuracy")}
    y = observed[keep]
    p = probs[keep, :]
    lev_map = {float(v): i for i, v in enumerate(lev)}
    idx = np.array([lev_map[float(v)] for v in y], dtype=int)
    expected = p @ lev
    truth = np.zeros_like(p)
    truth[np.arange(y.size), idx] = 1.0
    sel = np.clip(p[np.arange(y.size), idx], 1e-12, 1.0 - 1e-12)
    sse = float(np.sum((y - expected) ** 2))
    sst = float(np.sum((y - np.mean(y)) ** 2))
    return {
        "rmse": float(np.sqrt(np.mean((y - expected) ** 2))),
        "r_squared": 1.0 - sse / sst if sst > 0 else float("nan"),
        "log_loss": float(-np.mean(np.log(sel))),
        "brier": float(np.mean(np.sum((p - truth) ** 2, axis=1))),
        "accuracy": float(np.mean(np.argmax(p, axis=1) == idx)),
    }
