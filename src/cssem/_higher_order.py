"""Reflective second-order (higher-order) marginal-likelihood estimator.

Mirrors upstream `R/higher-order.R` (commit 8e44457):
- Nested 1D quadrature on the shared latent grid
- ECME loading step with ``(1 - gamma^2)^penalty`` prior (`penalty=1`, `bound=0.96`)
- Pairwise pseudo-likelihood local-fit residual check
- Higher-order structural and causal overlap refusals
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from scipy.stats import norm

from cssem.design import safe_scale
from cssem.encoder import (
    ConstructEncoder,
    ContinuousItemEncoder,
    ItemEncoder,
    fit_construct_mml,
    ordinal_probability,
    prepare_for_encoder,
    prepare_item,
    update_item_encoders,
)
from cssem.model import MeasurementModel
from cssem.structure_spec import StructureSpec, predictor_constructs

HIGHER_ORDER_GAMMA_BOUND = 0.96
HIGHER_ORDER_GAMMA_PENALTY = 1.0
HIGHER_ORDER_LOCAL_FIT_THRESHOLD = 0.10
_EPS_PROB = 1e-12


@dataclass
class HigherOrderBlockEncoder:
    """Jointly estimated second-order block encoder."""

    name: str
    components: tuple[str, ...]
    encoders: list[list[ItemEncoder]]
    gamma: np.ndarray
    equal_loadings: bool
    boundary_loading: np.ndarray
    nodes: np.ndarray
    prior_weights: np.ndarray
    indicators: list[tuple[str, ...]]
    scales: list[tuple[str, ...]]
    keys: list[tuple[int, ...]]
    levels: list[list[list[Any] | None]]
    converged: bool
    iterations: int
    objective_trace: list[float]
    estimator: str = "hierarchical_marginal"


def component_log_likelihood(
    encoders: Sequence[ItemEncoder],
    y_mat: np.ndarray,
    nodes: np.ndarray,
) -> np.ndarray:
    """Respondent-by-node log-likelihood of one component's observed items."""
    out = np.zeros((y_mat.shape[0], nodes.shape[0]), dtype=float)
    for j, enc in enumerate(encoders):
        y = y_mat[:, j]
        obs = np.isfinite(y)
        if not np.any(obs):
            continue
        if isinstance(enc, ContinuousItemEncoder):
            mu = enc.intercept + enc.slope * nodes
            out[obs, :] += norm.logpdf(y[obs, None], loc=mu[None, :], scale=enc.sigma)
        else:
            probs = ordinal_probability(enc.a, enc.tau, nodes)
            idx = y[obs].astype(int)
            out[obs, :] += np.log(probs[:, idx].T + _EPS_PROB)
    return out


def _log_transition(gamma: float, nodes: np.ndarray) -> np.ndarray:
    sd = float(np.sqrt(max(1.0 - gamma**2, 1e-12)))
    logw = norm.logpdf(nodes[None, :], loc=gamma * nodes[:, None], scale=sd)
    row_max = np.max(logw, axis=1, keepdims=True)
    return logw - (row_max + np.log(np.sum(np.exp(logw - row_max), axis=1, keepdims=True)))


def higher_order_estep(
    log_liks: Sequence[np.ndarray],
    gamma: np.ndarray,
    nodes: np.ndarray,
    prior_weights: np.ndarray,
) -> dict[str, Any]:
    """Nested 1D quadrature E-step returning eta & component posteriors."""
    k_comp = len(log_liks)
    n = log_liks[0].shape[0]
    ws = [np.exp(_log_transition(float(gamma[k]), nodes)) for k in range(k_comp)]
    scaled_l: list[np.ndarray] = []
    maxes: list[np.ndarray] = []
    ms: list[np.ndarray] = []
    log_eta = np.broadcast_to(np.log(prior_weights)[None, :], (n, nodes.shape[0])).copy()

    for k in range(k_comp):
        ll = log_liks[k]
        m_row = np.max(ll, axis=1, keepdims=True)
        lik_s = np.exp(ll - m_row)
        m_k = lik_s @ ws[k].T  # (n, Q)
        scaled_l.append(lik_s)
        maxes.append(m_row[:, 0])
        ms.append(m_k)
        log_eta += np.log(np.maximum(m_k, 1e-300)) + m_row

    eta_max = np.max(log_eta, axis=1)
    eta_un = np.exp(log_eta - eta_max[:, None])
    eta_post = eta_un / np.sum(eta_un, axis=1, keepdims=True)
    loglik = float(np.sum(eta_max + np.log(np.sum(eta_un, axis=1))))

    comp_posts: list[np.ndarray] = []
    for k in range(k_comp):
        with np.errstate(divide="ignore", invalid="ignore"):
            a_mat = np.where(ms[k] > 0, eta_post / ms[k], 0.0)
        comp_posts.append(scaled_l[k] * (a_mat @ ws[k]))

    return {"eta": eta_post, "components": comp_posts, "loglik": loglik}


def _gamma_ecme(
    log_liks: Sequence[np.ndarray],
    gamma: np.ndarray,
    nodes: np.ndarray,
    prior_weights: np.ndarray,
    equal_loadings: bool,
    bound: float = HIGHER_ORDER_GAMMA_BOUND,
    penalty: float = HIGHER_ORDER_GAMMA_PENALTY,
) -> np.ndarray:
    k_comp = len(gamma)

    def _obj(g_in: np.ndarray | float) -> float:
        g_vec = np.full(k_comp, float(g_in)) if equal_loadings else np.asarray(g_in, dtype=float)
        if np.any(np.abs(g_vec) >= 0.9999):
            return 1e30
        estep = higher_order_estep(log_liks, g_vec, nodes, prior_weights)
        return float(-estep["loglik"] - penalty * np.sum(np.log(1.0 - g_vec**2)))

    if equal_loadings:
        res = minimize_scalar(_obj, bounds=(0.0, bound), method="bounded", options={"xatol": 1e-6})
        return np.full(k_comp, float(res.x), dtype=float)

    bounds = [(0.0, bound), *[(-bound, bound) for _ in range(k_comp - 1)]]
    start = np.clip(gamma.copy(), [b[0] for b in bounds], [b[1] for b in bounds])
    start_val = _obj(start)
    res = minimize(
        _obj,
        start,
        method="L-BFGS-B",
        bounds=bounds,
        options={"ftol": 1e-9, "maxiter": 50},
    )
    return res.x.copy() if float(res.fun) <= start_val else start


def _start_gamma(scores_mat: np.ndarray, equal_loadings: bool) -> np.ndarray:
    corr = np.corrcoef(scores_mat, rowvar=False)
    corr = np.where(np.isfinite(corr), corr, 0.0)
    bound = HIGHER_ORDER_GAMMA_BOUND - 0.01
    if equal_loadings:
        tri = corr[np.triu_indices_from(corr, k=1)]
        r_bar = float(np.mean(tri)) if tri.size else 0.25
        return np.full(scores_mat.shape[1], min(float(np.sqrt(max(r_bar, 0.01))), bound), dtype=float)
    eigvals, eigvecs = np.linalg.eigh(corr)
    g = eigvecs[:, -1] * float(np.sqrt(max(float(eigvals[-1]), 0.0)))
    if g[0] < 0:
        g = -g
    return np.clip(g, -bound, bound)


def fit_block_encoder(
    data: pd.DataFrame,
    model: MeasurementModel,
    block_name: str,
    iterations: int = 15,
    category_levels: Mapping[str, Sequence[list[Any] | None]] | None = None,
    tolerance: float = 1e-3,
    nodes: np.ndarray | None = None,
    start_iterations: int = 5,
) -> HigherOrderBlockEncoder:
    """Fit one higher-order measurement block jointly by marginal likelihood."""
    if nodes is None:
        nodes = np.linspace(-4.0, 4.0, 31)
    spec_h = model.higher_order[block_name]
    comps = spec_h.components
    k_comp = len(comps)
    prior_weights = norm.pdf(nodes)
    prior_weights = prior_weights / np.sum(prior_weights)

    ys: list[np.ndarray] = []
    scales_list: list[tuple[str, ...]] = []
    keys_list: list[tuple[int, ...]] = []
    inds_list: list[tuple[str, ...]] = []
    levels_list: list[list[list[Any] | None]] = []
    ks_list: list[list[int | None]] = []
    starts: list[dict[str, Any]] = []

    for cn in comps:
        cspec = model.constructs[cn]
        lev_in = (
            list(category_levels[cn])
            if category_levels is not None and cn in category_levels
            else [None] * len(cspec.indicators)
        )
        cols: list[np.ndarray] = []
        levs: list[list[Any] | None] = []
        ks: list[int | None] = []
        for ind, sc, key, lv in zip(cspec.indicators, cspec.scales, cspec.keys, lev_in, strict=True):
            y, lev = prepare_item(data[ind], sc, key, lv)
            cols.append(y)
            levs.append(lev)
            ks.append(None if lev is None else len(lev))
        y_mat = np.column_stack(cols)
        ys.append(y_mat)
        inds_list.append(cspec.indicators)
        scales_list.append(cspec.scales)
        keys_list.append(cspec.keys)
        levels_list.append(levs)
        ks_list.append(ks)
        starts.append(
            fit_construct_mml(
                y_mat,
                cspec.scales,
                ks,
                iterations=start_iterations,
                nodes=nodes,
                tolerance=tolerance,
            )
        )

    encoders: list[list[ItemEncoder]] = [s["encoders"] for s in starts]
    start_scores = np.column_stack([s["training_scores"] for s in starts])
    gamma = _start_gamma(start_scores, spec_h.equal_loadings)

    def _all_ll(encs: Sequence[Sequence[ItemEncoder]]) -> list[np.ndarray]:
        return [component_log_likelihood(encs[j], ys[j], nodes) for j in range(k_comp)]

    estep = higher_order_estep(_all_ll(encoders), gamma, nodes, prior_weights)
    obj_trace = [-estep["loglik"]]
    converged = False
    max_iter = max(8, iterations * 2)
    steps_run = 0
    for step in range(1, max_iter + 1):
        steps_run = step
        next_encs: list[list[ItemEncoder]] = []
        for j in range(k_comp):
            upd, _ = update_item_encoders(encoders[j], ys[j], nodes, estep["components"][j])
            next_encs.append(upd)
        next_ll = _all_ll(next_encs)
        next_gamma = _gamma_ecme(next_ll, gamma, nodes, prior_weights, spec_h.equal_loadings)

        max_delta = float(np.max(np.abs(next_gamma - gamma)))
        for j in range(k_comp):
            for old_e, new_e in zip(encoders[j], next_encs[j], strict=True):
                max_delta = max(max_delta, float(np.max(np.abs(old_e.params() - new_e.params()))))
        encoders = next_encs
        gamma = next_gamma
        estep = higher_order_estep(next_ll, gamma, nodes, prior_weights)
        obj_trace.append(-estep["loglik"])
        if max_delta < tolerance:
            converged = True
            break

    boundary = np.abs(gamma) >= (HIGHER_ORDER_GAMMA_BOUND - 1e-3)
    return HigherOrderBlockEncoder(
        name=block_name,
        components=comps,
        encoders=encoders,
        gamma=gamma,
        equal_loadings=spec_h.equal_loadings,
        boundary_loading=boundary,
        nodes=nodes,
        prior_weights=prior_weights,
        indicators=inds_list,
        scales=scales_list,
        keys=keys_list,
        levels=levels_list,
        converged=converged,
        iterations=steps_run,
        objective_trace=obj_trace,
    )


def block_posterior(block: HigherOrderBlockEncoder, data: pd.DataFrame) -> dict[str, Any]:
    """Compute eta and component posteriors on new or held-out rows."""
    n = len(data)
    log_liks: list[np.ndarray] = []
    for j in range(len(block.components)):
        cols: list[np.ndarray] = []
        for ind, sc, key, lv in zip(
            block.indicators[j], block.scales[j], block.keys[j], block.levels[j], strict=True
        ):
            if ind not in data.columns:
                cols.append(np.full(n, np.nan, dtype=float))
            else:
                cols.append(prepare_for_encoder(data[ind], sc, key, lv))
        log_liks.append(component_log_likelihood(block.encoders[j], np.column_stack(cols), block.nodes))
    estep = higher_order_estep(log_liks, block.gamma, block.nodes, block.prior_weights)
    return {
        "eta": estep["eta"],
        "components": dict(zip(block.components, estep["components"], strict=True)),
        "loglik": estep["loglik"],
    }


def block_component_view(block: HigherOrderBlockEncoder, j: int) -> ConstructEncoder:
    """Single-construct view of one component's jointly estimated item parameters."""
    scales = block.scales[j]
    if all(s == "ordinal" for s in scales):
        est = "marginal_graded_response"
    elif all(s == "continuous" for s in scales):
        est = "marginal_linear_factor"
    else:
        est = "marginal_mixed"
    return ConstructEncoder(
        type="mml",
        estimator=est,
        indicators=block.indicators[j],
        scales=scales,
        keys=block.keys[j],
        nodes=block.nodes,
        tolerance=1e-3,
        converged=block.converged,
        iterations=block.iterations,
        prior_weights=block.prior_weights,
        encoders=block.encoders[j],
        levels=block.levels[j],
        objective_trace=block.objective_trace,
    )


def _pairwise_saturated_corr(lj: np.ndarray, lk: np.ndarray, nodes: np.ndarray) -> tuple[float, float]:
    sj = np.exp(lj - np.max(lj, axis=1, keepdims=True))
    sk = np.exp(lk - np.max(lk, axis=1, keepdims=True))
    aa, bb = np.meshgrid(nodes, nodes, indexing="ij")

    def _obj(rho: float) -> float:
        r2 = rho * rho
        logp = -(aa**2 - 2.0 * rho * aa * bb + bb**2) / (2.0 * (1.0 - r2))
        p_mat = np.exp(logp - np.max(logp))
        p_mat = p_mat / np.sum(p_mat)
        return float(-np.sum(np.log(np.maximum(np.sum((sj @ p_mat) * sk, axis=1), 1e-300))))

    res = minimize_scalar(_obj, bounds=(-0.99, 0.99), method="bounded", options={"xatol": 1e-5})
    rho = float(res.x)
    h = min(0.01, (0.99 - abs(rho)) / 2.0)
    curv = (_obj(rho + h) - 2.0 * _obj(rho) + _obj(rho - h)) / (h**2)
    se = 1.0 / float(np.sqrt(curv)) if np.isfinite(curv) and curv > 0 else float("nan")
    return rho, se


def higher_order_local_fit(
    block: HigherOrderBlockEncoder,
    data: pd.DataFrame,
    threshold: float = HIGHER_ORDER_LOCAL_FIT_THRESHOLD,
) -> pd.DataFrame:
    """Compare implied vs pairwise saturated component correlations."""
    k_comp = len(block.components)
    ys: list[np.ndarray] = []
    lls: list[np.ndarray] = []
    for j in range(k_comp):
        cols = [
            prepare_for_encoder(data[ind], sc, key, lv)
            for ind, sc, key, lv in zip(
                block.indicators[j], block.scales[j], block.keys[j], block.levels[j], strict=True
            )
        ]
        y_mat = np.column_stack(cols)
        ys.append(y_mat)
        lls.append(component_log_likelihood(block.encoders[j], y_mat, block.nodes))

    obs_list = [np.any(np.isfinite(y_mat), axis=1) for y_mat in ys]
    free = 1 if block.equal_loadings else k_comp
    df = k_comp * (k_comp - 1) // 2 - free
    n_pairs = k_comp * (k_comp - 1) // 2
    crit = float(norm.ppf(1.0 - 0.05 / (2.0 * max(n_pairs, 1))))

    rows: list[dict[str, Any]] = []
    for j in range(k_comp - 1):
        for k in range(j + 1, k_comp):
            both = obs_list[j] & obs_list[k]
            if int(np.sum(both)) >= 10:
                sat_r, se = _pairwise_saturated_corr(lls[j][both], lls[k][both], block.nodes)
            else:
                sat_r, se = float("nan"), float("nan")
            imp = float(block.gamma[j] * block.gamma[k])
            resid = imp - sat_r
            z_val = resid / se if np.isfinite(se) and se > 0 else float("nan")
            flagged = (
                df > 0
                and np.isfinite(resid)
                and abs(resid) > threshold
                and np.isfinite(z_val)
                and abs(z_val) > crit
            )
            rows.append(
                {
                    "higher_order": block.name,
                    "component_a": block.components[j],
                    "component_b": block.components[k],
                    "implied_correlation": imp,
                    "saturated_correlation": sat_r,
                    "residual": resid,
                    "se": se,
                    "z": z_val,
                    "degrees_of_freedom": int(df),
                    "informative": df > 0,
                    "flagged": bool(flagged),
                }
            )
    return pd.DataFrame(rows)


def check_higher_order_structure(model: MeasurementModel, structure: StructureSpec) -> None:
    """Reject structural edges/paths between a higher-order state and its own components."""
    if not model.higher_order:
        return
    for outcome, preds in structure.effects.items():
        pred_cons = {c for p in preds for c in predictor_constructs(p)}
        for h, spec in model.higher_order.items():
            comps = set(spec.components)
            if outcome == h and (pred_cons & comps):
                comp = sorted(pred_cons & comps)[0]
                raise ValueError(
                    f"'{comp}' cannot predict its own higher-order construct '{h}': "
                    "that relation is measurement, not structure."
                )
            if outcome in comps and h in pred_cons:
                raise ValueError(
                    f"Higher-order construct '{h}' cannot predict its own component '{outcome}': "
                    "that relation is measurement, not structure."
                )
            if h in pred_cons and (pred_cons & comps):
                comp = sorted(pred_cons & comps)[0]
                raise ValueError(
                    f"'{h}' and its own component '{comp}' cannot both predict '{outcome}': "
                    "they overlap by construction."
                )


def unused_higher_order_components(model: MeasurementModel, structure: StructureSpec) -> set[str]:
    """Components of higher-order blocks not referenced in the structural graph."""
    if not model.higher_order:
        return set()
    used = set(structure.referenced_constructs)
    comps = {c for spec in model.higher_order.values() for c in spec.components}
    return comps - used


def compute_estimation_noise_share(raw_scores: np.ndarray, every_fold_scores: np.ndarray, n_folds: int) -> float:
    """Share of held-out higher-order score variance due to loading estimation noise."""
    var_folds = np.nanvar(every_fold_scores, axis=1, ddof=1)
    noise = (n_folds - 1) * float(np.nanmean(var_folds))
    denom = float(np.nanvar(raw_scores, ddof=1))
    return noise / denom if np.isfinite(denom) and denom > 0 else 0.0


def standardize_raw(x: np.ndarray) -> np.ndarray:
    obs = np.isfinite(x)
    mu = float(np.mean(x[obs])) if np.any(obs) else 0.0
    return (x - mu) / safe_scale(x)
