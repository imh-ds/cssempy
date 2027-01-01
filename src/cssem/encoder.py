"""Scale-aware item parsing and marginal-ML/EAP measurement encoders.

Mirrors upstream `R/encoder.R` (commit 8e44457).
- Ordinal items use a graded-response likelihood on a shared quadrature grid
  with ridge ``0.02 * log(a)^2`` solved via BFGS (with exact analytic gradient).
- Continuous items use a closed-form weighted-least-squares linear-Gaussian
  M-step.
- Mixed-item constructs combine both likelihoods in log-space on the same grid.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import norm

from cssem.design import safe_scale, weighted_moments
from cssem.model import ConstructSpec

_INT32_MAX = 2_147_483_647
_EPS_PROB = 1e-12
_ORDINAL_RIDGE = 0.02


def _text_missing(series: pd.Series) -> pd.Series:
    """Convert empty/blank strings and literal ``'NA'`` to missing values."""
    if not (
        pd.api.types.is_string_dtype(series.dtype)
        or pd.api.types.is_object_dtype(series.dtype)
    ):
        return series
    out = series.copy()
    mask = out.notna() & out.map(
        lambda v: isinstance(v, str) and v.strip() in ("", "NA")
    )
    if bool(mask.any()):
        out = out.astype(object)
        out[mask] = np.nan
    return out


def _as_ordinal_codes(series: pd.Series) -> pd.Series:
    """Reject unorderable non-numeric text supplied as an ordinal indicator."""
    if isinstance(series.dtype, pd.CategoricalDtype):
        return series
    if not (
        pd.api.types.is_string_dtype(series.dtype)
        or pd.api.types.is_object_dtype(series.dtype)
    ):
        return series
    cleaned = _text_missing(series)
    parsed = pd.to_numeric(cleaned, errors="coerce")
    unparsed = cleaned.notna() & parsed.isna()
    if bool(unparsed.any()):
        bad = cleaned.loc[unparsed].iloc[0]
        raise ValueError(
            f'Ordinal indicators supplied as text have no inferable category order (found "{bad}"); '
            "alphabetical order would scramble the scale. "
            "Supply the item as an ordered pandas.Categorical whose categories are in scale order, "
            "or as integer category codes."
        )
    return parsed


def _validate_ordinal_codes(series: pd.Series) -> np.ndarray:
    """Validate finite whole-number ordinal codes within 32-bit integer range."""
    arr = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float, na_value=np.nan)
    non_finite = np.isfinite(arr)
    bad_inf = ~np.isnan(arr) & ~non_finite
    if bool(np.any(bad_inf)):
        raise ValueError("Ordinal indicators must have finite whole-number category codes.")
    out_of_range = non_finite & (np.abs(arr) > _INT32_MAX)
    if bool(np.any(out_of_range)):
        val = arr[out_of_range][0]
        raise ValueError(
            f"Ordinal category codes must lie within the integer range; found {val:.6g}. "
            "Recode the categories as small whole numbers."
        )
    non_integer = non_finite & (np.abs(arr - np.round(arr)) > 1e-8)
    if bool(np.any(non_integer)):
        val = arr[non_integer][0]
        raise ValueError(
            "Ordinal indicators must have whole-number category codes (e.g. 1, 2, 3); "
            f"found a non-integer value ({val:.6g}). "
            "Declare this item continuous(), or round/bin it to categories before declaring it ordinal()."
        )
    return arr


def as_numeric_values(series: pd.Series, scale: str) -> np.ndarray:
    """Parse continuous or manifest values into a finite float64 array (NaN for missing)."""
    work = series.astype(object) if isinstance(series.dtype, pd.CategoricalDtype) else series
    cleaned = _text_missing(work)
    if pd.api.types.is_bool_dtype(cleaned.dtype):
        return cleaned.to_numpy(dtype=float, na_value=np.nan)
    if (
        pd.api.types.is_string_dtype(cleaned.dtype)
        or pd.api.types.is_object_dtype(cleaned.dtype)
    ):
        parsed = pd.to_numeric(cleaned, errors="coerce")
        unparsed = cleaned.notna() & parsed.isna()
        if bool(unparsed.any()):
            bad = cleaned.loc[unparsed].iloc[0]
            raise ValueError(f'{scale} inputs must be numeric values; found "{bad}".')
        arr = parsed.to_numpy(dtype=float, na_value=np.nan)
    else:
        try:
            arr = cleaned.to_numpy(dtype=float, na_value=np.nan)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{scale} inputs must be numeric values.") from exc
    bad_inf = ~np.isnan(arr) & ~np.isfinite(arr)
    if bool(np.any(bad_inf)):
        raise ValueError(f"{scale} inputs must be finite numeric values.")
    return arr


def prepare_item(
    series: pd.Series,
    scale: str,
    key: int,
    levels: list[Any] | None = None,
) -> tuple[np.ndarray, list[Any] | None]:
    """Prepare one indicator column into numeric values (continuous) or 0-based codes (ordinal)."""
    if scale in ("continuous", "manifest"):
        y = as_numeric_values(series, scale)
        if key < 0:
            y = -y
        return y, None

    conv = _as_ordinal_codes(series)
    is_cat = isinstance(conv.dtype, pd.CategoricalDtype)
    if is_cat:
        codes = conv.cat.codes.to_numpy(dtype=int)
        raw_vals: list[Any] = [
            None if c < 0 else conv.cat.categories[c] for c in codes
        ]
        if levels is None:
            present = sorted({c for c in codes if c >= 0})
            lev: list[Any] = [conv.cat.categories[c] for c in present]
        else:
            lev = list(levels)
    else:
        arr = _validate_ordinal_codes(conv)
        raw_vals = [None if np.isnan(v) else int(round(v)) for v in arr]
        if levels is None:
            lev = sorted({v for v in raw_vals if v is not None})
        else:
            lev = list(levels)

    if len(lev) < 2:
        raise ValueError("Ordinal indicators need at least two observed categories.")

    level_to_idx = {val: i for i, val in enumerate(lev)}
    y = np.full(len(raw_vals), np.nan, dtype=float)
    for i, val in enumerate(raw_vals):
        if val is None:
            continue
        idx = level_to_idx.get(val)
        if idx is not None:
            y[i] = float((len(lev) - 1 - idx) if key < 0 else idx)
    return y, lev


def prepare_for_encoder(
    series: pd.Series,
    scale: str,
    key: int,
    levels: list[Any] | None,
) -> np.ndarray:
    """Prepare new-record data against an existing encoder's category schema."""
    if scale in ("continuous", "manifest"):
        y = as_numeric_values(series, scale)
        if key < 0:
            y = -y
        return y

    assert levels is not None
    conv = _as_ordinal_codes(series)
    is_cat = isinstance(conv.dtype, pd.CategoricalDtype)
    if is_cat:
        codes = conv.cat.codes.to_numpy(dtype=int)
        raw_vals: list[Any] = [
            None if c < 0 else conv.cat.categories[c] for c in codes
        ]
    else:
        arr = _validate_ordinal_codes(conv)
        raw_vals = [None if np.isnan(v) else int(round(v)) for v in arr]

    level_to_idx = {val: i for i, val in enumerate(levels)}
    y = np.full(len(raw_vals), np.nan, dtype=float)
    for i, val in enumerate(raw_vals):
        if val is None:
            continue
        idx = level_to_idx.get(val)
        if idx is None:
            raise ValueError("Scoring data contain an unseen ordinal category.")
        y[i] = float((len(levels) - 1 - idx) if key < 0 else idx)
    return y


@dataclass
class OrdinalItemEncoder:
    """Fitted graded-response encoder for one ordinal indicator."""

    a: float
    tau: np.ndarray
    k: int
    type: str = "ordinal"

    def params(self) -> np.ndarray:
        return np.concatenate(([self.a], self.tau))


@dataclass
class ContinuousItemEncoder:
    """Fitted linear-Gaussian encoder for one continuous indicator."""

    intercept: float
    slope: float
    sigma: float
    type: str = "continuous"

    def params(self) -> np.ndarray:
        return np.array([self.intercept, self.slope, self.sigma], dtype=float)


ItemEncoder = OrdinalItemEncoder | ContinuousItemEncoder


@dataclass
class ConstructEncoder:
    """Fitted measurement encoder for one construct (or manifest passthrough)."""

    type: str  # "manifest" or "mml"
    estimator: str
    indicators: tuple[str, ...]
    scales: tuple[str, ...]
    keys: tuple[int, ...]
    nodes: np.ndarray
    tolerance: float
    converged: bool | None = None
    iterations: int = 0
    prior_weights: np.ndarray | None = None
    encoders: list[ItemEncoder] = field(default_factory=list)
    levels: list[list[Any] | None] = field(default_factory=list)
    training_scores: np.ndarray | None = None
    objective_trace: list[float] = field(default_factory=list)
    optimizer_status: list[dict[str, Any]] = field(default_factory=list)
    optimizer_trace: list[list[dict[str, Any]]] = field(default_factory=list)
    # Manifest-only fields
    standardize: bool = True
    center: float = 0.0
    scale: float = 1.0


def _threshold_parameters(tau: np.ndarray) -> np.ndarray:
    """Unconstrained parameterization ``(tau_0, log(diff(tau)))`` matching R."""
    if tau.size == 1:
        return np.array([tau[0]], dtype=float)
    diffs = np.maximum(np.diff(tau), 0.05)
    return np.concatenate(([tau[0]], np.log(diffs)))


def _unpack_ordinal_params(par: np.ndarray) -> tuple[float, np.ndarray]:
    a = float(np.exp(np.clip(par[0], -20.0, 20.0)))
    if par.size == 2:
        tau = np.array([par[1]], dtype=float)
    else:
        steps = np.exp(np.clip(par[2:], -20.0, 20.0))
        tau = np.concatenate(([par[1]], par[1] + np.cumsum(steps)))
    return a, tau


def ordinal_probability(a: float, tau: np.ndarray, nodes: np.ndarray) -> np.ndarray:
    """Return ``(n_nodes, k)`` category probabilities for graded-response model."""
    eta = expit(tau[None, :] - a * nodes[:, None])  # (R, K-1)
    n_nodes = nodes.shape[0]
    k = tau.shape[0] + 1
    probs = np.empty((n_nodes, k), dtype=float)
    probs[:, 0] = eta[:, 0]
    if k > 2:
        probs[:, 1:-1] = eta[:, 1:] - eta[:, :-1]
    probs[:, -1] = 1.0 - eta[:, -1]
    return probs


def _ordinal_nll_and_grad(
    par: np.ndarray,
    z: np.ndarray,
    y_idx: np.ndarray,
    ridge: float = _ORDINAL_RIDGE,
) -> tuple[float, np.ndarray]:
    """Negative log-likelihood and exact gradient w.r.t. unconstrained ``par``."""
    a, tau = _unpack_ordinal_params(par)
    k = tau.shape[0] + 1
    eta_raw = tau[None, :] - a * z[:, None]  # (N, K-1)
    q = expit(eta_raw)
    dq = q * (1.0 - q)

    n = y_idx.shape[0]
    lower_q = np.zeros(n, dtype=float)
    upper_q = np.ones(n, dtype=float)
    lower_dq = np.zeros(n, dtype=float)
    upper_dq = np.zeros(n, dtype=float)

    has_lower = y_idx > 0
    has_upper = y_idx < (k - 1)
    rows_l = np.flatnonzero(has_lower)
    rows_u = np.flatnonzero(has_upper)
    lower_q[rows_l] = q[rows_l, y_idx[rows_l] - 1]
    lower_dq[rows_l] = dq[rows_l, y_idx[rows_l] - 1]
    upper_q[rows_u] = q[rows_u, y_idx[rows_u]]
    upper_dq[rows_u] = dq[rows_u, y_idx[rows_u]]

    p = upper_q - lower_q
    denom = p + _EPS_PROB
    nll = float(-np.sum(np.log(denom)) + ridge * (par[0] ** 2))

    # d(-log(p + eps)) / d(upper_q) = -1/denom, d / d(lower_q) = +1/denom
    inv_p = 1.0 / denom
    grad_a_raw = float(np.sum(inv_p * (upper_dq - lower_dq) * z))
    grad_par0 = grad_a_raw * a + 2.0 * ridge * par[0]

    grad_tau = np.zeros(k - 1, dtype=float)
    if rows_u.size:
        np.add.at(grad_tau, y_idx[rows_u], -inv_p[rows_u] * upper_dq[rows_u])
    if rows_l.size:
        np.add.at(grad_tau, y_idx[rows_l] - 1, inv_p[rows_l] * lower_dq[rows_l])

    grad = np.empty_like(par)
    grad[0] = grad_par0
    grad[1] = float(np.sum(grad_tau))
    if k > 2:
        # Reverse cumulative sum maps dL/dtau_c to dL/d(delta_m)
        tail = np.cumsum(grad_tau[:0:-1])[::-1]
        grad[2:] = tail * np.exp(np.clip(par[2:], -20.0, 20.0))
    return nll, grad


def _ordinal_em_nll_and_grad(
    par: np.ndarray,
    nodes: np.ndarray,
    category_weights: np.ndarray,
    ridge: float = _ORDINAL_RIDGE,
) -> tuple[float, np.ndarray]:
    """Expected NLL and exact gradient using aggregated ``(R, K)`` node-category counts."""
    a, tau = _unpack_ordinal_params(par)
    k = tau.shape[0] + 1
    eta_raw = tau[None, :] - a * nodes[:, None]  # (R, K-1)
    q = expit(eta_raw)
    dq = q * (1.0 - q)

    probs = np.empty((nodes.shape[0], k), dtype=float)
    probs[:, 0] = q[:, 0]
    if k > 2:
        probs[:, 1:-1] = q[:, 1:] - q[:, :-1]
    probs[:, -1] = 1.0 - q[:, -1]

    denom = probs + _EPS_PROB
    nll = float(-np.sum(category_weights * np.log(denom)) + ridge * (par[0] ** 2))

    # d(-sum_c w_{r,c} log(p_{r,c} + eps)) / d(q_{r,t}) = -(w_{r,t}/denom_{r,t} - w_{r,t+1}/denom_{r,t+1})
    ratio = category_weights / denom
    d_q = ratio[:, 1:] - ratio[:, :-1]  # (R, K-1)
    d_eta = d_q * dq  # (R, K-1)

    grad = np.empty_like(par)
    grad[0] = float(-np.sum(d_eta * nodes[:, None]) * a + 2.0 * ridge * par[0])
    grad_tau = np.sum(d_eta, axis=0)
    grad[1] = float(np.sum(grad_tau))
    if k > 2:
        tail = np.cumsum(grad_tau[:0:-1])[::-1]
        grad[2:] = tail * np.exp(np.clip(par[2:], -20.0, 20.0))
    return nll, grad


def continuous_em_update(
    nodes: np.ndarray,
    y: np.ndarray,
    posterior: np.ndarray,
) -> ContinuousItemEncoder:
    """Closed-form WLS M-step for a continuous linear-Gaussian indicator."""
    obs = np.isfinite(y)
    if not np.any(obs):
        return ContinuousItemEncoder(intercept=0.0, slope=0.0, sigma=1.0)
    post_obs = posterior[obs, :]  # (n_obs, R)
    y_obs = y[obs]
    # Sufficient statistics across respondents and quadrature nodes
    node_w = np.sum(post_obs, axis=0)  # (R,)
    s0 = float(np.sum(node_w))
    s1 = float(np.sum(node_w * nodes))
    s2 = float(np.sum(node_w * (nodes**2)))
    sy = float(np.sum(np.sum(post_obs, axis=1) * y_obs))
    szy = float(np.sum((y_obs @ post_obs) * nodes))

    xtx = np.array([[s0, s1], [s1, s2]], dtype=float)
    xty = np.array([sy, szy], dtype=float)
    try:
        beta = np.linalg.solve(xtx, xty)
    except np.linalg.LinAlgError:
        beta, *_ = np.linalg.lstsq(xtx, xty, rcond=None)
    intercept = float(beta[0])
    slope = float(beta[1])

    mu = intercept + slope * nodes  # (R,)
    resid_sq = (y_obs[:, None] - mu[None, :]) ** 2
    sigma = float(np.sqrt(np.sum(post_obs * resid_sq) / max(s0, _EPS_PROB)))
    return ContinuousItemEncoder(
        intercept=intercept,
        slope=slope,
        sigma=max(sigma, 1e-6),
    )


def eap_posterior(
    encoders: Sequence[ItemEncoder],
    y_mat: np.ndarray,
    nodes: np.ndarray,
    prior_weights: np.ndarray,
) -> np.ndarray:
    """Compute respondent-by-node EAP posterior probabilities."""
    n = y_mat.shape[0]
    log_post = np.broadcast_to(np.log(prior_weights)[None, :], (n, nodes.shape[0])).copy()
    for j, enc in enumerate(encoders):
        y = y_mat[:, j]
        obs = np.isfinite(y)
        if not np.any(obs):
            continue
        if isinstance(enc, ContinuousItemEncoder):
            mu = enc.intercept + enc.slope * nodes
            log_post[obs, :] += norm.logpdf(y[obs, None], loc=mu[None, :], scale=enc.sigma)
        else:
            probs = ordinal_probability(enc.a, enc.tau, nodes)
            idx = y[obs].astype(int)
            log_post[obs, :] += np.log(probs[:, idx].T + _EPS_PROB)
    max_log = np.max(log_post, axis=1, keepdims=True)
    unnorm = np.exp(log_post - max_log)
    return unnorm / np.sum(unnorm, axis=1, keepdims=True)


def measurement_objective(
    encoders: Sequence[ItemEncoder],
    y_mat: np.ndarray,
    nodes: np.ndarray,
    prior_weights: np.ndarray,
    weights: np.ndarray | None = None,
) -> float:
    """Compute negative marginal log-likelihood on the quadrature grid."""
    n = y_mat.shape[0]
    log_int = np.broadcast_to(np.log(prior_weights)[None, :], (n, nodes.shape[0])).copy()
    for j, enc in enumerate(encoders):
        y = y_mat[:, j]
        obs = np.isfinite(y)
        if not np.any(obs):
            continue
        if isinstance(enc, ContinuousItemEncoder):
            mu = enc.intercept + enc.slope * nodes
            log_int[obs, :] += norm.logpdf(y[obs, None], loc=mu[None, :], scale=enc.sigma)
        else:
            probs = ordinal_probability(enc.a, enc.tau, nodes)
            idx = y[obs].astype(int)
            log_int[obs, :] += np.log(probs[:, idx].T + _EPS_PROB)
    max_log = np.max(log_int, axis=1)
    vals = max_log + np.log(np.sum(np.exp(log_int - max_log[:, None]), axis=1))
    if not np.all(np.isfinite(vals)):
        return float("inf")
    return float(-np.sum(vals if weights is None else weights * vals))


def update_item_encoders(
    encoders: Sequence[ItemEncoder],
    y_mat: np.ndarray,
    nodes: np.ndarray,
    posterior: np.ndarray,
) -> tuple[list[ItemEncoder], list[dict[str, Any]]]:
    """Run one EM M-step across all indicators of a construct."""
    next_encoders: list[ItemEncoder] = []
    statuses: list[dict[str, Any]] = []
    for j, old in enumerate(encoders):
        y = y_mat[:, j]
        if isinstance(old, OrdinalItemEncoder):
            obs = np.isfinite(y)
            cat_w = np.zeros((nodes.shape[0], old.k), dtype=float)
            if np.any(obs):
                idx = y[obs].astype(int)
                post_obs = posterior[obs, :]
                for c in range(old.k):
                    mask_c = idx == c
                    if np.any(mask_c):
                        cat_w[:, c] = np.sum(post_obs[mask_c, :], axis=0)
            start = np.concatenate(([np.log(old.a)], _threshold_parameters(old.tau)))
            opt = minimize(
                _ordinal_em_nll_and_grad,
                start,
                args=(nodes, cat_w),
                method="BFGS",
                jac=True,
                options={"maxiter": 100},
            )
            a_new, tau_new = _unpack_ordinal_params(opt.x)
            next_encoders.append(OrdinalItemEncoder(a=a_new, tau=tau_new, k=old.k))
            statuses.append(
                {
                    "method": "BFGS",
                    "convergence": 0 if opt.success else int(opt.status),
                    "message": str(opt.message),
                    "value": float(opt.fun),
                }
            )
        else:
            updated = continuous_em_update(nodes, y, posterior)
            next_encoders.append(updated)
            statuses.append(
                {
                    "method": "weighted_least_squares",
                    "convergence": 0,
                    "message": "",
                    "value": float("nan"),
                }
            )
    return next_encoders, statuses


def _fit_ordinal_init(z: np.ndarray, y: np.ndarray, k: int) -> OrdinalItemEncoder:
    obs = np.isfinite(y)
    yy = y[obs].astype(int)
    zz = z[obs]
    counts = np.bincount(yy, minlength=k).astype(float) + 0.5
    probs = np.clip(np.cumsum(counts) / np.sum(counts), 0.02, 0.98)
    tau = np.log(probs[:-1] / (1.0 - probs[:-1]))  # qlogis
    delta = _threshold_parameters(tau)
    start = np.concatenate(([0.0], delta))  # log(1.0) = 0.0
    opt = minimize(
        _ordinal_nll_and_grad,
        start,
        args=(zz, yy),
        method="BFGS",
        jac=True,
        options={"maxiter": 100},
    )
    a_val, tau_val = _unpack_ordinal_params(opt.x)
    return OrdinalItemEncoder(a=a_val, tau=tau_val, k=k)


def _fit_continuous_init(z: np.ndarray, y: np.ndarray) -> ContinuousItemEncoder:
    """Huber-IRLS starting values matching R's `.fit_continuous()`."""
    obs = np.isfinite(y)
    yy = y[obs]
    zz = z[obs]
    if yy.size == 0:
        return ContinuousItemEncoder(intercept=0.0, slope=0.0, sigma=1.0)
    design = np.column_stack((np.ones(yy.size), zz))
    w = np.ones(yy.size, dtype=float)
    beta = np.array([float(np.mean(yy)), 0.0], dtype=float)
    for _ in range(8):
        sw = np.sqrt(w)
        beta, *_ = np.linalg.lstsq(design * sw[:, None], yy * sw, rcond=None)
        resid = yy - design @ beta
        mad = float(np.median(np.abs(resid - np.median(resid)))) + 1e-6
        w = np.minimum(1.0, 1.345 * mad / np.maximum(np.abs(resid), 1e-8))
    resid = yy - design @ beta
    sigma = float(np.sqrt(np.sum(w * resid**2) / np.sum(w))) + 1e-6
    return ContinuousItemEncoder(
        intercept=float(beta[0]),
        slope=float(beta[1]),
        sigma=sigma,
    )


def fit_construct_mml(
    y_mat: np.ndarray,
    scales: Sequence[str],
    ks: Sequence[int | None],
    iterations: int = 30,
    nodes: np.ndarray | None = None,
    tolerance: float = 1e-3,
    weights: np.ndarray | None = None,
) -> dict[str, Any]:
    """Fit marginal-ML/EM encoder for one multi-item construct."""
    if nodes is None:
        nodes = np.linspace(-4.0, 4.0, 31)
    prior_weights = norm.pdf(nodes)
    prior_weights = prior_weights / np.sum(prior_weights)

    starter = np.empty_like(y_mat, dtype=float)
    for j in range(y_mat.shape[1]):
        col = y_mat[:, j]
        obs = np.isfinite(col)
        mu = float(np.mean(col[obs])) if np.any(obs) else 0.0
        starter[:, j] = (col - mu) / safe_scale(col)
    obs_mask = np.isfinite(starter)
    obs_count = np.sum(obs_mask, axis=1)
    z = np.zeros(y_mat.shape[0], dtype=float)
    has_obs = obs_count > 0
    z[has_obs] = np.sum(np.where(obs_mask[has_obs], starter[has_obs], 0.0), axis=1) / obs_count[has_obs]
    z = (z - float(np.mean(z))) / safe_scale(z)

    encoders: list[ItemEncoder] = []
    for j, sc in enumerate(scales):
        if sc == "ordinal":
            k_j = ks[j]
            assert k_j is not None
            encoders.append(_fit_ordinal_init(z, y_mat[:, j], int(k_j)))
        else:
            encoders.append(_fit_continuous_init(z, y_mat[:, j]))

    converged = False
    objective_trace = [measurement_objective(encoders, y_mat, nodes, prior_weights, weights)]
    optimizer_trace: list[list[dict[str, Any]]] = []
    steps_run = 0

    for step in range(1, iterations + 1):
        steps_run = step
        posterior = eap_posterior(encoders, y_mat, nodes, prior_weights)
        if weights is not None:
            posterior = posterior * weights[:, None]
        next_encoders, statuses = update_item_encoders(encoders, y_mat, nodes, posterior)
        delta = max(
            float(np.max(np.abs(old.params() - new.params())))
            for old, new in zip(encoders, next_encoders, strict=True)
        )
        encoders = next_encoders
        objective_trace.append(
            measurement_objective(encoders, y_mat, nodes, prior_weights, weights)
        )
        optimizer_trace.append(statuses)
        if delta < tolerance:
            converged = True
            break

    posterior = eap_posterior(encoders, y_mat, nodes, prior_weights)
    scores = posterior @ nodes
    training_scores = (scores - float(np.mean(scores))) / safe_scale(scores)
    return {
        "encoders": encoders,
        "nodes": nodes,
        "prior_weights": prior_weights,
        "training_scores": training_scores,
        "converged": converged,
        "iterations": steps_run,
        "objective_trace": objective_trace,
        "optimizer_status": optimizer_trace[-1] if optimizer_trace else [],
        "optimizer_trace": optimizer_trace,
        "tolerance": tolerance,
    }


def fit_encoder(
    data: pd.DataFrame,
    spec: ConstructSpec,
    iterations: int = 15,
    category_levels: Sequence[list[Any] | None] | None = None,
    tolerance: float = 1e-3,
    nodes: np.ndarray | None = None,
    weights: np.ndarray | None = None,
) -> ConstructEncoder:
    """Fit a manifest passthrough or marginal-ML encoder from a ``ConstructSpec``."""
    if nodes is None:
        nodes = np.linspace(-4.0, 4.0, 31)
    if spec.manifest:
        y = as_numeric_values(data[spec.indicators[0]], "manifest")
        if spec.keys[0] < 0:
            y = -y
        center = 0.0
        sc = 1.0
        if spec.standardize:
            if weights is None:
                obs = np.isfinite(y)
                center = float(np.mean(y[obs])) if np.any(obs) else 0.0
                sc = safe_scale(y)
            else:
                mean_w, var_w = weighted_moments(y, weights)
                center = mean_w if np.isfinite(mean_w) else 0.0
                sc = float(np.sqrt(var_w)) if np.isfinite(var_w) and var_w > 0 else 1.0
        return ConstructEncoder(
            type="manifest",
            estimator="manifest",
            indicators=spec.indicators,
            scales=spec.scales,
            keys=spec.keys,
            nodes=nodes,
            tolerance=tolerance,
            converged=None,
            iterations=0,
            standardize=spec.standardize,
            center=center,
            scale=sc,
        )

    lev_in = list(category_levels) if category_levels is not None else [None] * len(spec.indicators)
    cols: list[np.ndarray] = []
    levels_out: list[list[Any] | None] = []
    ks: list[int | None] = []
    for ind, sc, key, lv in zip(spec.indicators, spec.scales, spec.keys, lev_in, strict=True):
        y, lev = prepare_item(data[ind], sc, key, lv)
        cols.append(y)
        levels_out.append(lev)
        ks.append(None if lev is None else len(lev))

    y_mat = np.column_stack(cols)
    fitted = fit_construct_mml(
        y_mat,
        spec.scales,
        ks,
        iterations=max(8, iterations * 2),
        nodes=nodes,
        tolerance=tolerance,
        weights=weights,
    )
    if all(s == "ordinal" for s in spec.scales):
        estimator = "marginal_graded_response"
    elif all(s == "continuous" for s in spec.scales):
        estimator = "marginal_linear_factor"
    else:
        estimator = "marginal_mixed"
    return ConstructEncoder(
        type="mml",
        estimator=estimator,
        indicators=spec.indicators,
        scales=spec.scales,
        keys=spec.keys,
        nodes=fitted["nodes"],
        tolerance=tolerance,
        converged=fitted["converged"],
        iterations=fitted["iterations"],
        prior_weights=fitted["prior_weights"],
        encoders=fitted["encoders"],
        levels=levels_out,
        training_scores=fitted["training_scores"],
        objective_trace=fitted["objective_trace"],
        optimizer_status=fitted["optimizer_status"],
        optimizer_trace=fitted["optimizer_trace"],
    )


def encoder_posterior(encoder: ConstructEncoder, data: pd.DataFrame) -> np.ndarray | None:
    """Return respondent-by-node posterior probabilities, or ``None`` for manifest."""
    if encoder.type == "manifest":
        return None
    if tuple(data.columns) != encoder.indicators:
        raise ValueError(
            "Scoring data columns must exactly match the declared indicator order."
        )
    cols = [
        prepare_for_encoder(data[ind], sc, key, lv)
        for ind, sc, key, lv in zip(
            encoder.indicators, encoder.scales, encoder.keys, encoder.levels, strict=True
        )
    ]
    y_mat = np.column_stack(cols)
    assert encoder.prior_weights is not None
    return eap_posterior(encoder.encoders, y_mat, encoder.nodes, encoder.prior_weights)


def predict_encoder(encoder: ConstructEncoder, data: pd.DataFrame) -> np.ndarray:
    """Score rows using a fitted ``ConstructEncoder``."""
    if tuple(data.columns) != encoder.indicators:
        raise ValueError(
            "Scoring data columns must exactly match the declared indicator order."
        )
    if encoder.type == "manifest":
        y = as_numeric_values(data[encoder.indicators[0]], "manifest")
        if encoder.keys[0] < 0:
            y = -y
        return (y - encoder.center) / encoder.scale
    post = encoder_posterior(encoder, data)
    assert post is not None
    return post @ encoder.nodes


def posterior_moments(posterior: np.ndarray, nodes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return EAP posterior mean and variance on the raw latent-node scale."""
    mean = posterior @ nodes
    var = np.maximum(posterior @ (nodes**2) - mean**2, 0.0)
    return mean, var


def draw_posterior_values(
    posterior: np.ndarray,
    nodes: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Draw one plausible latent node per respondent from its posterior."""
    cum = np.cumsum(posterior, axis=1)
    u = rng.random(posterior.shape[0])[:, None]
    idx = np.argmax(u <= cum, axis=1)
    return nodes[idx]


def item_metrics(encoder: ConstructEncoder, data: pd.DataFrame) -> pd.DataFrame:
    """Compute per-item RMSE (continuous) or log-loss (ordinal)."""
    if encoder.type == "manifest":
        return pd.DataFrame(columns=["item", "metric", "value"])
    z = predict_encoder(encoder, data.loc[:, list(encoder.indicators)])
    rows: list[dict[str, Any]] = []
    for ind, sc, key, lv, enc in zip(
        encoder.indicators,
        encoder.scales,
        encoder.keys,
        encoder.levels,
        encoder.encoders,
        strict=True,
    ):
        y, _ = prepare_item(data[ind], sc, key, lv)
        obs = np.isfinite(y)
        if not np.any(obs):
            val = float("nan")
        elif isinstance(enc, ContinuousItemEncoder):
            val = float(np.sqrt(np.mean((y[obs] - enc.intercept - enc.slope * z[obs]) ** 2)))
        else:
            probs = ordinal_probability(enc.a, enc.tau, z[obs])
            idx = y[obs].astype(int)
            p_obs = probs[np.arange(idx.size), idx]
            val = float(np.mean(-np.log(p_obs + _EPS_PROB)))
        rows.append(
            {
                "item": ind,
                "metric": "rmse" if isinstance(enc, ContinuousItemEncoder) else "log_loss",
                "value": val,
            }
        )
    return pd.DataFrame(rows)
