"""Associational structural estimation, shape selection, and EIV reporting.

Mirrors upstream `R/structure.R::associate()` (commit 8e44457).
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import chi2

from cssem._rng import child_rng
from cssem.bases import (
    BasisInfo,
    is_monotone_shape,
    predict_basis,
    projected_least_squares,
    shape_complexity,
    train_basis,
)
from cssem.categorical import (
    CategoricalFit,
    categorical_metrics,
    fit_binomial_logit,
    fit_ordinal_logit,
    predict_ordinal_probs,
    validate_structural_response,
    wald_z_p,
)
from cssem.eiv import (
    cluster_structure_summary,
    corrected_effects_table,
    predictor_matrix,
)
from cssem.fit import FitStatesResult
from cssem.missing_data import ProvenanceRecord, make_provenance
from cssem.model import equation_population
from cssem.structure_spec import (
    StructuralOutcome,
    StructureSpec,
    is_interaction,
    predictor_constructs,
    resolve_temporal_order,
)


@dataclass
class FittedShapeModel:
    """Fitted structural equation model for one outcome."""

    outcome: str
    shapes: dict[str, str]
    infos: dict[str, BasisInfo]
    coefficient: np.ndarray
    maps: dict[str, list[int]]
    family: StructuralOutcome
    predictor_names: tuple[str, ...]
    levels: tuple[int | float, ...] | None = None
    categorical_fit: CategoricalFit | None = None
    coefficient_se: dict[str, float] = field(default_factory=dict)


@dataclass
class AssociationResult:
    """Fitted associational structural model returned by ``associate()``."""

    fit: FitStatesResult
    structure: StructureSpec
    selected_shapes: dict[str, dict[str, str]]
    full_models: dict[str, FittedShapeModel]
    effects: pd.DataFrame
    corrected_effects: pd.DataFrame
    benchmarks: pd.DataFrame
    shadow_gaps: pd.DataFrame
    shape_selection: pd.DataFrame
    reliability_used: dict[str, float]
    design_weights: np.ndarray | None
    design_note: str | None
    effect_level: str
    cluster_structure: dict[str, Any] | None
    cluster_rows: np.ndarray | None
    respondent_weighting: str
    missing_policy: str
    level: float
    scores: pd.DataFrame
    equation_rows: dict[str, np.ndarray]
    equation_population: dict[str, str]
    numerical_diagnostics: pd.DataFrame
    constraints: Any | None
    provenance_record: ProvenanceRecord
    row_ids: np.ndarray

    def __repr__(self) -> str:
        return (
            f"AssociationResult(outcomes={list(self.full_models.keys())}, "
            f"level={self.effect_level!r}, missing_policy={self.missing_policy!r})"
        )


def fit_shape_model(
    data: pd.DataFrame,
    outcome: str,
    shapes: Mapping[str, str],
    family: StructuralOutcome | None = None,
    weights: np.ndarray | None = None,
    clusters: np.ndarray | None = None,
) -> FittedShapeModel:
    """Fit one outcome's Gaussian (linear/monotone/smooth) or logit structural model."""
    fam = family or StructuralOutcome()
    preds = list(shapes.keys())
    if fam.family != "gaussian":
        for p, sh in shapes.items():
            if not is_interaction(p) and sh != "linear":
                raise ValueError(
                    "Categorical structural outcomes only support linear main effects and interactions."
                )
        y_vals, levels = validate_structural_response(
            data[outcome].to_numpy(dtype=float, na_value=np.nan), outcome, fam
        )
        assert levels is not None
        x_cols = predictor_matrix(data, preds)
        infos = {
            p: BasisInfo(shape="product", terms=predictor_constructs(p))
            if is_interaction(p)
            else BasisInfo(shape="linear")
            for p in preds
        }
        if fam.family == "binomial":
            cfit = fit_binomial_logit(
                x_cols, y_vals, preds, fam, weights=weights, clusters=clusters
            )
            coef = cfit.coefficients
            maps = {p: [i + 1] for i, p in enumerate(preds)}
            se_arr = cfit.sandwich_se if cfit.sandwich_se is not None else cfit.model_se
        else:
            cfit = fit_ordinal_logit(
                x_cols, y_vals, preds, fam, levels=levels, weights=weights, clusters=clusters
            )
            coef = cfit.coefficients
            maps = {p: [i] for i, p in enumerate(preds)}
            se_arr = cfit.sandwich_se if cfit.sandwich_se is not None else cfit.model_se
        se_map = {p: float(se_arr[i]) for i, p in enumerate(preds)}
        return FittedShapeModel(
            outcome=outcome,
            shapes=dict(shapes),
            infos=infos,
            coefficient=coef,
            maps=maps,
            family=fam,
            predictor_names=tuple(preds),
            levels=levels,
            categorical_fit=cfit,
            coefficient_se=se_map,
        )

    blocks: list[np.ndarray] = []
    infos = {}
    constrained: list[int] = []
    directions: list[int] = []
    col_offset = 1
    for p in preds:
        if is_interaction(p):
            a, b = predictor_constructs(p)
            mat = (
                data[a].to_numpy(dtype=float) * data[b].to_numpy(dtype=float)
            )[:, None]
            info = BasisInfo(shape="product", terms=(a, b))
        else:
            mat, info = train_basis(data[p].to_numpy(dtype=float), shapes[p])
        blocks.append(mat)
        infos[p] = info
        width = mat.shape[1]
        if is_monotone_shape(info.shape):
            sign = 1 if info.shape == "monotone_increasing" else -1
            constrained.extend(range(col_offset, col_offset + width))
            directions.extend([sign] * width)
        col_offset += width

    n = len(data)
    if blocks:
        design = np.column_stack((np.ones(n, dtype=float), *blocks))
    else:
        design = np.ones((n, 1), dtype=float)
    y = data[outcome].to_numpy(dtype=float)
    if constrained:
        coef = projected_least_squares(design, y, constrained, directions)
    else:
        ridge = np.eye(design.shape[1], dtype=float) * 1e-8
        if weights is None:
            coef = np.linalg.solve(design.T @ design + ridge, design.T @ y)
        else:
            dw = design * weights[:, None]
            coef = np.linalg.solve(dw.T @ design + ridge, dw.T @ y)

    maps = {}
    start = 1
    for p, blk in zip(preds, blocks, strict=True):
        w = blk.shape[1]
        maps[p] = list(range(start, start + w))
        start += w
    return FittedShapeModel(
        outcome=outcome,
        shapes=dict(shapes),
        infos=infos,
        coefficient=coef,
        maps=maps,
        family=fam,
        predictor_names=tuple(preds),
    )


def predict_shape_model(
    model: FittedShapeModel,
    data: pd.DataFrame,
    type: str = "expected",
) -> np.ndarray:
    """Predict expected value, category probabilities, or modal class."""
    if model.family.family != "gaussian":
        assert model.categorical_fit is not None and model.levels is not None
        x_cols = predictor_matrix(data, list(model.predictor_names))
        if model.family.family == "binomial":
            eta = model.categorical_fit.coefficients[0] + (
                x_cols @ model.categorical_fit.coefficients[1:]
                if x_cols.shape[1]
                else np.zeros(len(data))
            )
            from scipy.special import expit

            p1 = expit(eta)
            probs = np.column_stack((1.0 - p1, p1))
        else:
            assert model.categorical_fit.zeta is not None
            probs = predict_ordinal_probs(
                x_cols, model.categorical_fit.coefficients, model.categorical_fit.zeta
            )
        if type == "probability":
            return probs
        levels_arr = np.asarray(model.levels, dtype=float)
        if type == "class":
            return levels_arr[np.argmax(probs, axis=1)]
        return probs @ levels_arr

    blocks = []
    for p in model.predictor_names:
        info = model.infos[p]
        if info.shape == "product":
            assert info.terms is not None
            a, b = info.terms
            blocks.append(
                (data[a].to_numpy(dtype=float) * data[b].to_numpy(dtype=float))[:, None]
            )
        else:
            blocks.append(predict_basis(data[p].to_numpy(dtype=float), info))
    design = (
        np.column_stack((np.ones(len(data), dtype=float), *blocks))
        if blocks
        else np.ones((len(data), 1), dtype=float)
    )
    return design @ model.coefficient


def _nonlinearity_p(
    scores: pd.DataFrame,
    outcome: str,
    predictor: str,
    baseline_shapes: Mapping[str, str],
    spline_df: Sequence[int],
) -> float:
    """HC3 Wald curvature test Bonferroni-combined over ``spline_df``."""
    y = scores[outcome].to_numpy(dtype=float)
    x = scores[predictor].to_numpy(dtype=float)
    others = [p for p in baseline_shapes if p != predictor]
    other_cols = predictor_matrix(scores, others)
    restricted = np.column_stack((np.ones(y.size), x, other_cols)) if other_cols.size else np.column_stack((np.ones(y.size), x))
    if not np.all(np.isfinite(y)) or not np.all(np.isfinite(restricted)):
        return float("nan")
    q_res, _ = np.linalg.qr(restricted, mode="reduced")

    pvals: list[float] = []
    for df in spline_df:
        try:
            basis, _ = train_basis(x, f"smooth_{int(df)}")
        except ValueError:
            continue
        if basis.shape[1] < 2:
            continue
        extra = basis - q_res @ (q_res.T @ basis)
        u, s, _ = np.linalg.svd(extra, full_matrices=False)
        keep_r = s > 1e-10 * max(float(s[0]), 1.0) if s.size else np.array([], dtype=bool)
        if not np.any(keep_r):
            continue
        extra_orth = u[:, keep_r]
        design = np.column_stack((restricted, extra_orth))
        xtx = design.T @ design
        try:
            bread = np.linalg.inv(xtx)
        except np.linalg.LinAlgError:
            continue
        coef = bread @ (design.T @ y)
        resid = y - design @ coef
        leverage = np.sum((design @ bread) * design, axis=1)
        weighted = design * (resid / np.maximum(1.0 - leverage, 1e-8))[:, None]
        cov = bread @ (weighted.T @ weighted) @ bread
        tested = slice(restricted.shape[1], design.shape[1])
        block = cov[tested, tested]
        c_test = coef[tested]
        try:
            stat = float(c_test @ np.linalg.solve(block, c_test))
        except np.linalg.LinAlgError:
            continue
        if np.isfinite(stat) and stat >= 0.0:
            pvals.append(float(chi2.sf(stat, df=c_test.size)))
    if not pvals:
        return float("nan")
    return min(1.0, min(pvals) * len(pvals))


def _holm_adjust(pvals: Sequence[float]) -> list[float]:
    arr = np.asarray(pvals, dtype=float)
    out = np.full_like(arr, np.nan)
    ok = np.flatnonzero(np.isfinite(arr))
    if ok.size == 0:
        return out.tolist()
    order = ok[np.argsort(arr[ok])]
    m = ok.size
    running = 0.0
    for rank, idx in enumerate(order):
        adj = min(1.0, float(arr[idx]) * (m - rank))
        running = max(running, adj)
        out[idx] = running
    return out.tolist()


def _cv_shape_candidate(
    scores: pd.DataFrame,
    outcome: str,
    shapes: Mapping[str, str],
    fold_sets: Sequence[np.ndarray],
    family: StructuralOutcome,
    weights: np.ndarray | None = None,
) -> dict[str, Any]:
    losses: list[float] = []
    first_pred: np.ndarray | None = None
    first_prob: np.ndarray | None = None
    levels: tuple[int | float, ...] | None = None
    if family.family != "gaussian":
        _, levels = validate_structural_response(
            scores[outcome].to_numpy(dtype=float), outcome, family
        )
    for rep_idx, folds in enumerate(fold_sets):
        pred = np.full(len(scores), np.nan, dtype=float)
        prob = (
            np.full((len(scores), len(levels)), np.nan, dtype=float)
            if levels is not None
            else None
        )
        for k in sorted(int(v) for v in np.unique(folds)):
            tr = folds != k
            te = folds == k
            model = fit_shape_model(
                scores.iloc[np.flatnonzero(tr)],
                outcome,
                shapes,
                family=family,
                weights=None if weights is None else weights[tr],
            )
            pred[te] = predict_shape_model(model, scores.iloc[np.flatnonzero(te)], "expected")
            if prob is not None:
                prob[te, :] = predict_shape_model(model, scores.iloc[np.flatnonzero(te)], "probability")
        if rep_idx == 0:
            first_pred = pred
            first_prob = prob
        y_obs = scores[outcome].to_numpy(dtype=float)
        for k in sorted(int(v) for v in np.unique(folds)):
            mask = folds == k
            if family.family == "gaussian":
                losses.append(float(np.mean((y_obs[mask] - pred[mask]) ** 2)))
            else:
                assert prob is not None and levels is not None
                lmap = {float(v): i for i, v in enumerate(levels)}
                idx = np.array([lmap[float(v)] for v in y_obs[mask]], dtype=int)
                sel = np.clip(prob[mask, :][np.arange(idx.size), idx], 1e-12, 1.0 - 1e-12)
                losses.append(float(-np.mean(np.log(sel))))

    assert first_pred is not None
    y_obs = scores[outcome].to_numpy(dtype=float)
    if family.family == "gaussian":
        keep = np.isfinite(y_obs) & np.isfinite(first_pred)
        sse = float(np.sum((y_obs[keep] - first_pred[keep]) ** 2))
        sst = float(np.sum((y_obs[keep] - np.mean(y_obs[keep])) ** 2))
        metrics = {
            "rmse": float(np.sqrt(np.mean((y_obs[keep] - first_pred[keep]) ** 2))),
            "r_squared": 1.0 - sse / sst if sst > 0 else float("nan"),
        }
    else:
        assert first_prob is not None and levels is not None
        metrics = categorical_metrics(y_obs, first_prob, levels)
    return {"prediction": first_pred, "probability": first_prob, "fold_mse": np.asarray(losses), "metrics": metrics}


def _shadow_predictions(
    scores: pd.DataFrame,
    outcome: str,
    predictors: Sequence[str],
    folds: np.ndarray,
) -> np.ndarray:
    pred = np.full(len(scores), np.nan, dtype=float)
    if not predictors:
        return pred
    try:
        from sklearn.tree import DecisionTreeRegressor
    except ImportError:
        return pred

    x_mat = scores.loc[:, list(predictors)].to_numpy(dtype=float, na_value=np.nan)
    y = scores[outcome].to_numpy(dtype=float, na_value=np.nan)
    for k in sorted(int(v) for v in np.unique(folds)):
        tr = (folds != k) & np.all(np.isfinite(x_mat), axis=1) & np.isfinite(y)
        te = (folds == k) & np.all(np.isfinite(x_mat), axis=1)
        if int(np.sum(tr)) < 5 or not np.any(te):
            continue
        min_split = max(20, int(np.floor(np.sum(tr) * 0.10)))
        tree = DecisionTreeRegressor(
            max_depth=3,
            min_samples_split=min(min_split, int(np.sum(tr))),
            random_state=1,
        )
        tree.fit(x_mat[tr], y[tr])
        pred[te] = tree.predict(x_mat[te])
    return pred


def _build_fold_sets(n: int, base_folds: np.ndarray, repeats: int, seed: int | None) -> list[np.ndarray]:
    k = int(np.unique(base_folds).size)
    sets = [base_folds.astype(int)]
    if repeats <= 1:
        return sets
    rng = child_rng(seed, 100)
    for _ in range(repeats - 1):
        raw = np.resize(np.arange(1, k + 1, dtype=int), n)
        sets.append(rng.permutation(raw))
    return sets


def associate(
    fit: FitStatesResult,
    structure: StructureSpec,
    folds: Sequence[int] | np.ndarray | None = None,
    spline_df: Sequence[int] = (3, 4),
    smooth_uncertainty: float = 1.0,
    shape_stability_min: float = 0.70,
    shape_alpha: float = 0.05,
    shape_min_gain: float = 0.005,
    structural_repeats: int = 5,
    seed: int | None = 1,
    shadow_scope: str = "both",
    reliability: Mapping[str, float] | None = None,
    eiv_bootstrap: int = 0,
    respondent_weighting: str = "none",
    preset: str = "default",
    level: float = 0.95,
    missing_policy: str = "available",
    fixed_shapes: Mapping[str, Mapping[str, str]] | None = None,
    constraints: Any | None = None,
    effect_level: str = "total",
) -> AssociationResult:
    """Estimate associational structural effects on locked cross-fitted scores."""
    if not isinstance(fit, FitStatesResult):
        raise ValueError("fit must be a FitStatesResult.")
    if not isinstance(structure, StructureSpec):
        raise ValueError("structure must be a StructureSpec.")
    if effect_level not in ("total", "within", "between"):
        raise ValueError("effect_level must be 'total', 'within', or 'between'.")
    if missing_policy not in ("available", "complete", "error"):
        raise ValueError("missing_policy must be 'available', 'complete', or 'error'.")
    if respondent_weighting not in ("none", "information"):
        raise ValueError("respondent_weighting must be 'none' or 'information'.")
    if shadow_scope not in ("both", "temporal", "unrestricted"):
        raise ValueError("shadow_scope must be 'both', 'temporal', or 'unrestricted'.")
    if eiv_bootstrap < 0:
        raise ValueError("eiv_bootstrap must be a non-negative integer.")
    if not (0.0 < level < 1.0):
        raise ValueError("level must be strictly between 0 and 1.")

    design_weights = fit.design_weights
    if design_weights is not None:
        if respondent_weighting != "none":
            raise ValueError("Information weighting cannot be combined with survey weights yet.")
        if effect_level != "total":
            raise ValueError("effect_level other than 'total' does not support survey weights yet.")
        if constraints is not None:
            raise ValueError("Constraints do not support survey weights yet.")
        if fixed_shapes is None:
            fixed_shapes = {
                out: {p: ("product" if is_interaction(p) else "linear") for p in preds}
                for out, preds in structure.effects.items()
            }

    if constraints is not None and getattr(constraints, "active", False):
        if respondent_weighting != "none":
            raise ValueError("Constraints reject information weighting.")
        if eiv_bootstrap > 0 or reliability is not None:
            raise ValueError("Constraints reject explicit EIV correction or EIV bootstrap requests.")

    scores_all = fit.locked_scores.copy().reset_index(drop=True)
    all_names = list(scores_all.columns)
    for c in structure.referenced_constructs:
        if c not in all_names:
            raise ValueError(f"Structural declarations must use locked construct names (unknown: '{c}').")

    from cssem._higher_order import check_higher_order_structure, unused_higher_order_components
    from cssem.gated import stop_gate_predictors

    check_higher_order_structure(fit.model, structure)
    stop_gate_predictors(fit.model, structure)
    unused_comps = unused_higher_order_components(fit.model, structure)
    order_universe = [n for n in all_names if n not in unused_comps]
    order = resolve_temporal_order(structure, order_universe)
    rel_map: dict[str, float] = dict(fit.reliability)
    if reliability is not None:
        for k, v in reliability.items():
            if not np.isfinite(v) or v <= 0.0 or v > 1.0:
                raise ValueError(f"reliability['{k}'] must be in (0, 1].")
            rel_map[k] = float(v)

    base_folds_all = (
        fit.folds.copy()
        if folds is None
        else np.asarray(folds, dtype=int)
    )
    if base_folds_all.shape[0] != len(scores_all):
        raise ValueError("folds must align with fit.locked_scores.")

    cluster_rows = fit.cluster_ids.copy() if fit.cluster_ids is not None else None
    cluster_struct = (
        cluster_structure_summary(scores_all, cluster_rows, all_names)
        if cluster_rows is not None
        else None
    )

    if effect_level in ("within", "between") and cluster_rows is None:
        raise ValueError(f"effect_level='{effect_level}' requires cluster labels passed to fit_states().")

    # Within/between centering & aggregation.
    cross_cov_map: dict[str, dict[str, float]] = {}
    eq_error_var: dict[str, dict[str, float]] = {}
    effective_scores = scores_all.copy()
    effective_folds = base_folds_all.copy()
    effective_cluster = cluster_rows
    post_var_all = fit.score_posterior_sd.copy().reset_index(drop=True) ** 2

    if effect_level in ("within", "between"):
        if fit.model.gated_names:
            raise ValueError(f"effect_level='{effect_level}' does not support gated() constructs.")
        g_series = pd.Series(cluster_rows).astype(str)
        means = scores_all.groupby(g_series).transform("mean")
        within_dev = scores_all - means
        if effect_level == "within":
            effective_scores = within_dev
            for c in all_names:
                sig_w = float(np.nanvar(within_dev[c].to_numpy(dtype=float), ddof=1))
                err_c = float(np.nanmean(post_var_all[c].to_numpy(dtype=float)))
                if np.isfinite(sig_w) and np.isfinite(err_c) and (sig_w + err_c) > 0:
                    rel_map[c] = sig_w / (sig_w + err_c)
        else:
            # Between: one row per cluster mean, adjusting for within-cluster variance / harmonic n.
            sizes = g_series.value_counts()
            if len(sizes) < 6:
                raise ValueError("effect_level='between' requires at least six clusters.")
            harm_n = float(len(sizes) / np.sum(1.0 / sizes.to_numpy(dtype=float)))
            effective_scores = scores_all.groupby(g_series, sort=False).mean().reset_index(drop=True)
            effective_cluster = None
            k_f = int(np.unique(base_folds_all).size)
            effective_folds = np.resize(np.arange(1, k_f + 1, dtype=int), len(effective_scores))
            within_cov = within_dev.cov()
            for out, preds in structure.effects.items():
                cc: dict[str, float] = {}
                ev: dict[str, float] = {}
                for p in preds:
                    if is_interaction(p):
                        raise ValueError("effect_level='between' does not support interactions.")
                    cc[p] = float(within_cov.loc[p, out]) / harm_n
                    ev[p] = float(within_cov.loc[p, p]) / harm_n
                cross_cov_map[out] = cc
                eq_error_var[out] = ev

    # Build per-construct indicator-observed mask from sample_ledger so prior_only
    # rows (all items missing -> finite prior mean) are excluded from structural equations.
    ledger_rows = fit.sample_ledger.rows
    observed_by_construct: dict[str, np.ndarray] = {}
    if not ledger_rows.empty and "stage" in ledger_rows.columns:
        m_rows = ledger_rows[ledger_rows["stage"] == "measurement"]
        for c in all_names:
            sub = m_rows[m_rows["target"] == c]
            if not sub.empty:
                st_map = dict(zip(sub["row_id"].astype(int), sub["status"].astype(str), strict=True))
                observed_by_construct[c] = np.array(
                    [st_map.get(int(rid), "excluded") in ("complete", "partial") for rid in fit.row_ids],
                    dtype=bool,
                )

    def _rows_usable(constructs: Sequence[str], frame: pd.DataFrame, row_mask_base: np.ndarray | None = None) -> np.ndarray:
        ok = frame.loc[:, list(constructs)].apply(lambda s: np.isfinite(s)).all(axis=1).to_numpy(dtype=bool, copy=True)
        if effect_level != "between" and observed_by_construct:
            for c in constructs:
                obs_c = observed_by_construct.get(c)
                if obs_c is not None:
                    ok &= obs_c if row_mask_base is None else obs_c[row_mask_base]
        return ok

    # Handle complete / error missing policies globally.
    global_keep_mask: np.ndarray | None = None
    if missing_policy in ("complete", "error") or (constraints is not None and getattr(constraints, "active", False)):
        req_cols = structure.referenced_constructs
        ok_global = _rows_usable(req_cols, effective_scores)
        if missing_policy == "error" and not np.all(ok_global):
            raise ValueError(
                f"missing_policy='error' found {int(np.sum(~ok_global))} row(s) with non-finite or prior-only scores."
            )
        if not np.all(ok_global):
            global_keep_mask = ok_global
            effective_scores = effective_scores.loc[ok_global].reset_index(drop=True)
            effective_folds = effective_folds[ok_global]
            if effective_cluster is not None:
                effective_cluster = effective_cluster[ok_global]
            if design_weights is not None:
                design_weights = design_weights[ok_global] / float(np.mean(design_weights[ok_global]))
            post_var_all = post_var_all.loc[ok_global].reset_index(drop=True)
            row_ids_global = np.flatnonzero(ok_global)
        else:
            row_ids_global = np.arange(len(effective_scores), dtype=int)
    else:
        row_ids_global = np.arange(len(effective_scores), dtype=int)

    selected_shapes_map: dict[str, dict[str, str]] = {}
    full_models: dict[str, FittedShapeModel] = {}
    effect_frames: list[pd.DataFrame] = []
    corrected_frames: list[pd.DataFrame] = []
    bench_rows: list[dict[str, Any]] = []
    gap_rows: list[dict[str, Any]] = []
    sel_rows: list[dict[str, Any]] = []
    eq_rows_map: dict[str, np.ndarray] = {}
    eq_pop_map: dict[str, str] = {}

    for outcome, declared_edges in structure.effects.items():
        fam = structure.response_families.get(outcome, StructuralOutcome())
        eq_constructs = list(
            dict.fromkeys([outcome, *(c for p in declared_edges for c in predictor_constructs(p))])
        )
        ok_eq = _rows_usable(eq_constructs, effective_scores, global_keep_mask)
        eq_rows_map[outcome] = ok_eq
        eq_pop_map[outcome] = equation_population(fit.model, eq_constructs)
        sc_eq = effective_scores.loc[ok_eq].reset_index(drop=True)
        fl_eq = effective_folds[ok_eq]
        cl_eq = None if effective_cluster is None else effective_cluster[ok_eq]
        w_eq = None if design_weights is None else design_weights[ok_eq]
        pv_eq = None if effect_level == "between" else post_var_all.loc[ok_eq].reset_index(drop=True)

        fold_sets = _build_fold_sets(len(sc_eq), fl_eq, int(structural_repeats), seed)
        base_shapes = {
            p: ("product" if is_interaction(p) else "linear")
            for p in declared_edges
        }
        baseline_cv = _cv_shape_candidate(sc_eq, outcome, base_shapes, fold_sets, fam, weights=w_eq)

        if fixed_shapes is not None and outcome in fixed_shapes:
            chosen = {
                p: ("product" if is_interaction(p) else str(fixed_shapes[outcome][p]))
                for p in declared_edges
            }
            selected_cv = (
                baseline_cv
                if chosen == base_shapes
                else _cv_shape_candidate(sc_eq, outcome, chosen, fold_sets, fam, weights=w_eq)
            )
        elif fam.family != "gaussian":
            chosen = dict(base_shapes)
            selected_cv = baseline_cv
        else:
            # Test curvature across shape-searched edges (HC3 Wald + Bonferroni + Holm).
            searched = [
                p for p, pol in declared_edges.items() if not is_interaction(p) and pol != "linear"
            ]
            raw_p = {p: _nonlinearity_p(sc_eq, outcome, p, base_shapes, spline_df) for p in searched}
            adj_vals = _holm_adjust([raw_p[p] for p in searched])
            adj_p = dict(zip(searched, adj_vals, strict=True))

            cand_keys: list[str] = []
            cand_meta: dict[str, dict[str, str]] = {}
            cand_cv: dict[str, dict[str, Any]] = {}
            for p in searched:
                pol = declared_edges[p]
                if pol == "auto":
                    shapes_p = ["monotone_increasing", "monotone_decreasing", *[f"smooth_{int(d)}" for d in spline_df]]
                elif pol == "auto_monotone":
                    shapes_p = ["monotone_increasing", "monotone_decreasing"]
                elif pol == "smooth":
                    shapes_p = [f"smooth_{int(d)}" for d in spline_df]
                else:
                    shapes_p = [pol]
                for sh in shapes_p:
                    key = f"{p}::{sh}"
                    sh_map = dict(base_shapes)
                    sh_map[p] = sh
                    cand_keys.append(key)
                    cand_meta[key] = sh_map
                    cand_cv[key] = _cv_shape_candidate(sc_eq, outcome, sh_map, fold_sets, fam, weights=w_eq)

            base_mean = float(np.mean(baseline_cv["fold_mse"]))
            improvements: dict[str, float] = {}
            imp_se: dict[str, float] = {}
            freq: dict[str, float] = {}
            folds_per_rep = int(np.unique(fl_eq).size)
            for key in cand_keys:
                diff = baseline_cv["fold_mse"] - cand_cv[key]["fold_mse"]
                improvements[key] = float(np.mean(diff))
                imp_se[key] = float(np.std(diff, ddof=1) / np.sqrt(diff.size)) if diff.size > 1 else 0.0
                sup = []
                for r in range(len(fold_sets)):
                    sub = diff[r * folds_per_rep : (r + 1) * folds_per_rep]
                    sd = float(np.std(sub, ddof=1)) if sub.size > 1 else 0.0
                    sup.append(float(np.mean(sub)) > smooth_uncertainty * sd / np.sqrt(max(sub.size, 1)))
                freq[key] = float(np.mean(sup))
                sel_rows.append(
                    {
                        "outcome": outcome,
                        "candidate": key,
                        "mean_gain": improvements[key],
                        "gain_se": imp_se[key],
                        "selection_frequency": freq[key],
                    }
                )

            any_sig = any(np.isfinite(v) and v < shape_alpha for v in adj_p.values())
            chosen = dict(base_shapes)
            selected_cv = baseline_cv
            if any_sig and cand_keys:
                valid = [k for k in cand_keys if np.isfinite(improvements[k])]
                if valid:
                    best = max(valid, key=lambda k: improvements[k])
                    rel_gain = improvements[best] / base_mean if base_mean > 0 else 0.0
                    if rel_gain >= shape_min_gain:
                        indist = [
                            k
                            for k in valid
                            if improvements[k]
                            >= improvements[best] - smooth_uncertainty * np.sqrt(imp_se[best] ** 2 + imp_se[k] ** 2)
                        ]
                        stable_mono = [
                            k
                            for k in indist
                            if any(is_monotone_shape(s) for s in cand_meta[k].values())
                            and improvements[k] > 0
                            and freq[k] >= shape_stability_min
                        ]
                        if stable_mono:
                            min_c = min(sum(shape_complexity(s) for s in cand_meta[k].values()) for k in stable_mono)
                            pool = [k for k in stable_mono if sum(shape_complexity(s) for s in cand_meta[k].values()) == min_c]
                            winner = max(pool, key=lambda k: improvements[k])
                        else:
                            max_imp = max(improvements[k] for k in indist)
                            pool = [k for k in indist if improvements[k] == max_imp]
                            winner = min(pool, key=lambda k: sum(shape_complexity(s) for s in cand_meta[k].values()))
                        chosen = cand_meta[winner]
                        selected_cv = cand_cv[winner]

        selected_shapes_map[outcome] = chosen
        model = fit_shape_model(sc_eq, outcome, chosen, family=fam, weights=w_eq, clusters=cl_eq)
        full_models[outcome] = model

        # Record effect surface rows.
        for p, sh in chosen.items():
            if sh in ("linear", "product"):
                idx_c = model.maps[p][0]
                effect_frames.append(
                    pd.DataFrame(
                        [
                            {
                                "outcome": outcome,
                                "predictor": p,
                                "shape": sh,
                                "estimate": float(model.coefficient[idx_c]),
                                "x": float("nan"),
                                "fitted": float("nan"),
                                "strongest_region": None,
                                "population": eq_pop_map[outcome],
                                "n_used": len(sc_eq),
                            }
                        ]
                    )
                )
            else:
                x_vals = sc_eq[p].to_numpy(dtype=float)
                grid = np.linspace(np.quantile(x_vals, 0.05), np.quantile(x_vals, 0.95), 50)
                cons = list(dict.fromkeys(c for nm in chosen for c in predictor_constructs(nm)))
                nd = pd.DataFrame({c: np.full(grid.size, float(sc_eq[c].mean())) for c in cons})
                nd[p] = grid
                curve = predict_shape_model(model, nd)
                effect_frames.append(
                    pd.DataFrame(
                        {
                            "outcome": outcome,
                            "predictor": p,
                            "shape": sh,
                            "estimate": np.nan,
                            "x": grid,
                            "fitted": curve,
                            "strongest_region": None,
                            "population": eq_pop_map[outcome],
                            "n_used": len(sc_eq),
                        }
                    )
                )

        # EIV corrected table.
        corr_df = corrected_effects_table(
            sc_eq,
            outcome,
            chosen,
            rel_map,
            replicates=int(eiv_bootstrap),
            seed=seed,
            weights=w_eq,
            posterior_var=pv_eq,
            level=level,
            family=fam,
            error_var=eq_error_var.get(outcome),
            groups=cl_eq,
            cross_cov=cross_cov_map.get(outcome),
            population=eq_pop_map[outcome],
        )
        corrected_frames.append(corr_df)

        bench_rows.append(
            {
                "outcome": outcome,
                "model": "selected",
                "rmse": selected_cv["metrics"].get("rmse", float("nan")),
                "r_squared": selected_cv["metrics"].get("r_squared", float("nan")),
                "log_loss": selected_cv["metrics"].get("log_loss", float("nan")),
                "brier": selected_cv["metrics"].get("brier", float("nan")),
                "accuracy": selected_cv["metrics"].get("accuracy", float("nan")),
            }
        )

        # Optional shallow-tree shadow gap diagnostic (requires scikit-learn extra).
        if fam.family == "gaussian":
            y_eq = sc_eq[outcome].to_numpy(dtype=float)
            sel_pred = selected_cv["prediction"]
            if shadow_scope in ("both", "temporal"):
                pos_out = order.index(outcome)
                temp_preds = [c for c in order[:pos_out] if c in sc_eq.columns]
                sh_pred = _shadow_predictions(sc_eq, outcome, temp_preds, fl_eq)
                ok_s = np.isfinite(sh_pred) & np.isfinite(sel_pred) & np.isfinite(y_eq)
                if np.any(ok_s):
                    gap_rows.append(
                        {
                            "outcome": outcome,
                            "scope": "temporal",
                            "selected_rmse": float(np.sqrt(np.mean((y_eq[ok_s] - sel_pred[ok_s]) ** 2))),
                            "shadow_rmse": float(np.sqrt(np.mean((y_eq[ok_s] - sh_pred[ok_s]) ** 2))),
                        }
                    )

    corrected_all = pd.concat(corrected_frames, ignore_index=True) if corrected_frames else pd.DataFrame()
    effects_all = pd.concat(effect_frames, ignore_index=True) if effect_frames else pd.DataFrame()

    # Build numerical diagnostics rows matching diagnostics.py schema.
    diag_rows: list[dict[str, Any]] = []
    for _, row in corrected_all.iterrows():
        diag_rows.append(
            {
                "component": "structural_eiv",
                "construct": None,
                "item": None,
                "outcome": row["outcome"],
                "predictor": row["predictor"],
                "scale": None,
                "n": row["eiv_n"],
                "iterations": None,
                "objective_initial": None,
                "objective_final": None,
                "objective_change": None,
                "optimizer_status": None,
                "rank": row["eiv_rank"],
                "condition_number": row["eiv_condition_number"],
                "corrected_condition_number": row["eiv_corrected_condition_number"],
                "singular": row["eiv_singular"],
                "converged": None,
                "correction_shrink": row["correction_shrink"],
                "correction_strength": row["correction_strength"],
                "reliability_floor_applied": row["reliability_floor_applied"],
                "stable": row["eiv_stable"],
                "message": row["eiv_diagnostic"],
            }
        )
    num_diag = pd.DataFrame(diag_rows)

    design_note = None
    if design_weights is not None:
        kish = float(np.sum(design_weights) ** 2 / np.sum(design_weights**2))
        design_note = (
            "Point estimates use survey weights. Intervals and p-values resample rows "
            "(or clusters) with their weights and ignore strata and the sampling design. "
            "Binary and ordinal outcomes use robust (sandwich) standard errors instead, "
            f"clustered when clusters are given. Kish effective sample size {kish:.0f} of "
            f"{len(design_weights)} rows."
        )

    prov = make_provenance(
        stage="associate",
        settings={
            "effect_level": effect_level,
            "missing_policy": missing_policy,
            "eiv_bootstrap": eiv_bootstrap,
            "level": level,
            "structural_repeats": structural_repeats,
            "seed": seed,
            "shape_alpha": shape_alpha,
        },
        input_data=effective_scores,
        retained_n=len(effective_scores),
        parents={"fit": fit.provenance_record},
    )
    return AssociationResult(
        fit=fit,
        structure=structure,
        selected_shapes=selected_shapes_map,
        full_models=full_models,
        effects=effects_all,
        corrected_effects=corrected_all,
        benchmarks=pd.DataFrame(bench_rows),
        shadow_gaps=pd.DataFrame(gap_rows),
        shape_selection=pd.DataFrame(sel_rows),
        reliability_used=rel_map,
        design_weights=design_weights,
        design_note=design_note,
        effect_level=effect_level,
        cluster_structure=cluster_struct,
        cluster_rows=effective_cluster,
        respondent_weighting=respondent_weighting,
        missing_policy=missing_policy,
        level=level,
        scores=effective_scores,
        equation_rows=eq_rows_map,
        equation_population=eq_pop_map,
        numerical_diagnostics=num_diag,
        constraints=constraints,
        provenance_record=prov,
        row_ids=row_ids_global,
    )


def parameter_table(assoc: AssociationResult) -> pd.DataFrame:
    """Tidy parameter summary across all fitted structural equations."""
    rows: list[dict[str, Any]] = []
    for outcome, model in assoc.full_models.items():
        if model.family.family != "gaussian":
            ests = np.array([float(model.coefficient[model.maps[p][0]]) for p in model.predictor_names])
            ses = np.array([float(model.coefficient_se.get(p, np.nan)) for p in model.predictor_names])
            pvals = wald_z_p(ests, ses)
            for i, p in enumerate(model.predictor_names):
                rows.append(
                    {
                        "outcome": outcome,
                        "predictor": p,
                        "family": model.family.family,
                        "shape": model.shapes[p],
                        "estimate": float(ests[i]),
                        "se": float(ses[i]),
                        "p_value": float(pvals[i]),
                        "estimate_type": "log_odds",
                        "population": assoc.equation_population[outcome],
                        "n_used": int(np.sum(assoc.equation_rows[outcome])),
                    }
                )
        else:
            corr_sub = assoc.corrected_effects[assoc.corrected_effects["outcome"] == outcome]
            for _, crow in corr_sub.iterrows():
                p = crow["predictor"]
                rows.append(
                    {
                        "outcome": outcome,
                        "predictor": p,
                        "family": "gaussian",
                        "shape": model.shapes[p],
                        "estimate": float(crow["corrected_estimate"]) if crow["eiv_applicable"] else float(crow["naive_estimate"]),
                        "naive_estimate": float(crow["naive_estimate"]),
                        "se": float(crow["corrected_se"]),
                        "p_value": float(crow["corrected_p"]),
                        "ci_low": float(crow["corrected_ci_low"]),
                        "ci_high": float(crow["corrected_ci_high"]),
                        "estimate_type": "eiv_corrected" if crow["eiv_applicable"] else "naive",
                        "population": assoc.equation_population[outcome],
                        "n_used": int(crow["n_used"]),
                    }
                )
    return pd.DataFrame(rows)


def effect_ledger(assoc: AssociationResult) -> pd.DataFrame:
    """Primary edge-level ledger combining selected shape, naive, and EIV estimates."""
    rows: list[dict[str, Any]] = []
    for outcome, model in assoc.full_models.items():
        corr_sub = assoc.corrected_effects[assoc.corrected_effects["outcome"] == outcome]
        for _, crow in corr_sub.iterrows():
            p = crow["predictor"]
            if model.family.family != "gaussian":
                est = float(model.coefficient[model.maps[p][0]])
                se = float(model.coefficient_se.get(p, np.nan))
                pv = float(wald_z_p(np.array([est]), np.array([se]))[0])
            else:
                est = float(crow["naive_estimate"])
                se = float(crow["corrected_se"])
                pv = float(crow["corrected_p"])
            rows.append(
                {
                    "outcome": outcome,
                    "predictor": p,
                    "family": model.family.family,
                    "selected_shape": model.shapes[p],
                    "naive_estimate": est,
                    "corrected_estimate": float(crow["corrected_estimate"]),
                    "latent_standardized_estimate": float(crow["latent_standardized_estimate"]),
                    "corrected_se": se,
                    "corrected_p": pv,
                    "corrected_ci_low": float(crow["corrected_ci_low"]),
                    "corrected_ci_high": float(crow["corrected_ci_high"]),
                    "eiv_applicable": bool(crow["eiv_applicable"]),
                    "eiv_stable": crow["eiv_stable"],
                    "population": assoc.equation_population[outcome],
                    "n_used": int(crow["n_used"]),
                }
            )
    return pd.DataFrame(rows)


def marginal_contrast(
    assoc: AssociationResult,
    outcome: str,
    predictor: str,
    values: Sequence[float],
    newdata: pd.DataFrame | None = None,
    reps: int = 0,
    level: float = 0.95,
    seed: int | None = 1,
) -> pd.DataFrame:
    """Average expected and probability-scale contrast changing ``predictor`` from ``values[0]`` to ``values[1]``."""
    if outcome not in assoc.full_models:
        raise ValueError("outcome must name one declared structural outcome.")
    model = assoc.full_models[outcome]
    if predictor not in model.shapes or is_interaction(predictor):
        raise ValueError("predictor must name a declared main-effect structural predictor.")
    if len(values) != 2 or not all(np.isfinite(values)):
        raise ValueError("values must be two finite numbers (low, high).")
    data = (
        assoc.scores.loc[assoc.equation_rows[outcome]].reset_index(drop=True)
        if newdata is None
        else newdata.copy().reset_index(drop=True)
    )
    low_d = data.copy()
    high_d = data.copy()
    low_d[predictor] = float(values[0])
    high_d[predictor] = float(values[1])
    w = (
        assoc.design_weights[assoc.equation_rows[outcome]]
        if newdata is None and assoc.design_weights is not None
        else None
    )

    def _avg(arr: np.ndarray) -> float | np.ndarray:
        if w is None:
            return np.mean(arr, axis=0)
        return np.sum(arr * w[:, None] if arr.ndim == 2 else arr * w, axis=0) / np.sum(w)

    exp_diff = float(_avg(predict_shape_model(model, high_d) - predict_shape_model(model, low_d)))
    if model.family.family == "gaussian":
        return pd.DataFrame(
            [
                {
                    "outcome": outcome,
                    "predictor": predictor,
                    "category": None,
                    "estimate": exp_diff,
                    "probability_contrast": float("nan"),
                    "low": float(values[0]),
                    "high": float(values[1]),
                    "n": len(data),
                }
            ]
        )
    assert model.levels is not None
    prob_diff = _avg(
        predict_shape_model(model, high_d, "probability")
        - predict_shape_model(model, low_d, "probability")
    )
    rows = []
    for i, cat in enumerate(model.levels):
        rows.append(
            {
                "outcome": outcome,
                "predictor": predictor,
                "category": str(cat),
                "estimate": exp_diff,
                "probability_contrast": float(prob_diff[i]),
                "low": float(values[0]),
                "high": float(values[1]),
                "n": len(data),
            }
        )
    return pd.DataFrame(rows)


def suppress_unused_import_warning() -> None:
    warnings.simplefilter("default")
