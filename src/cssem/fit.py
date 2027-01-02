"""Cross-fitted construct-state measurement fitting and new-record scoring.

Mirrors upstream `R/fit.R` and `R/parallel.R` (commit 8e44457).
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from cssem._rng import child_rng
from cssem.design import (
    anonymous_cluster_ids,
    cluster_summary,
    cluster_unit_n,
    resolve_cluster_ids,
    resolve_design_weights,
    safe_scale,
    validate_cluster_assignment,
    weighted_moments,
)
from cssem.diagnostics import measurement_numerical_diagnostics
from cssem.encoder import (
    ConstructEncoder,
    draw_posterior_values,
    encoder_posterior,
    fit_encoder,
    item_metrics,
    posterior_moments,
    predict_encoder,
    prepare_item,
)
from cssem.missing_data import (
    ProvenanceRecord,
    SampleAccounting,
    make_provenance,
    measurement_sample_ledger,
)
from cssem.model import ConstructSpec, MeasurementModel, gate_eligibility
from cssem.preflight import check_data, check_model
from cssem.splits import MeasurementSplits, make_splits, resolve_split_assignment


class CssemNonconvergenceWarning(UserWarning):
    """Warning raised when an EM encoder reaches its iteration cap."""


@dataclass
class FitStatesResult:
    """Fitted cross-fitted measurement object returned by ``fit_states()``."""

    model: MeasurementModel
    data: pd.DataFrame | None
    locked_scores: pd.DataFrame
    full_encoders: dict[str, ConstructEncoder]
    folds: np.ndarray
    item_metrics: pd.DataFrame
    stability: dict[str, float]
    redundancy: pd.DataFrame
    reliability: dict[str, float]
    score_posterior_sd: pd.DataFrame
    warnings_df: pd.DataFrame
    residual_dependence: pd.DataFrame
    uncertainty_draws: np.ndarray | None
    seed: int | None
    eligibility: dict[str, pd.Series]
    design_weights: np.ndarray | None
    score_center: dict[str, float]
    score_scale: dict[str, float]
    input_data: pd.DataFrame | None
    row_ids: np.ndarray
    input_cluster_ids: np.ndarray | None
    cluster_ids: np.ndarray | None
    cluster_summary: pd.DataFrame
    independent_unit_n: int | None
    missing_policy: str
    sample_ledger: SampleAccounting
    measurement_split: MeasurementSplits
    numerical_diagnostics: pd.DataFrame
    measurement_engine: dict[str, dict[str, Any]]
    provenance_record: ProvenanceRecord
    fit_settings: dict[str, Any] = field(default_factory=dict)
    higher_order_encoders: dict[str, Any] | None = None
    higher_order_diagnostics: pd.DataFrame | None = None
    higher_order_local_fit: pd.DataFrame | None = None

    def __repr__(self) -> str:
        return (
            f"FitStatesResult(constructs={list(self.locked_scores.columns)}, "
            f"n={len(self.locked_scores)}, folds={self.model.folds})"
        )


def _run_measurement_job(job: tuple[Any, ...]) -> dict[str, Any]:
    """Top-level picklable worker executing one (construct, fold) encoder fit."""
    cname, k, spec, x_df, fold_arr, weights, iterations, tolerance, quadrature, category_levels = job
    if k == 0:
        w_fit = weights
        enc = fit_encoder(
            x_df,
            spec,
            iterations=iterations,
            category_levels=category_levels,
            tolerance=tolerance,
            nodes=quadrature,
            weights=w_fit,
        )
        full_score = predict_encoder(enc, x_df)
        return {
            "construct": cname,
            "k": 0,
            "encoder": enc,
            "full_score": full_score,
            "converged": enc.converged,
        }

    train_mask = fold_arr != k
    test_mask = fold_arr == k
    train_x = x_df.loc[train_mask].reset_index(drop=True)
    test_x = x_df.loc[test_mask].reset_index(drop=True)
    w_train = None if weights is None else weights[train_mask]
    # Use the full retained dataset's category schema so rare categories held out
    # of one training fold still score cleanly on the held-out fold.
    enc = fit_encoder(
        train_x,
        spec,
        iterations=iterations,
        category_levels=category_levels,
        tolerance=tolerance,
        nodes=quadrature,
        weights=w_train,
    )
    if enc.type == "manifest":
        score = predict_encoder(enc, test_x)
        return {
            "construct": cname,
            "k": k,
            "score": score,
            "posterior": None,
            "variance": None,
            "nodes": enc.nodes,
            "item_metrics": pd.DataFrame(),
            "converged": None,
        }
    post = encoder_posterior(enc, test_x)
    assert post is not None
    mean, var = posterior_moments(post, enc.nodes)
    im = item_metrics(enc, test_x)
    if not im.empty:
        im = im.copy()
        im.insert(0, "fold", k)
        im.insert(0, "construct", cname)
    return {
        "construct": cname,
        "k": k,
        "score": mean,
        "posterior": post,
        "variance": var,
        "nodes": enc.nodes,
        "item_metrics": im,
        "converged": enc.converged,
    }


def _safe_corr(x: np.ndarray, y: np.ndarray) -> float:
    keep = np.isfinite(x) & np.isfinite(y)
    if int(np.sum(keep)) < 2:
        return float("nan")
    xk, yk = x[keep], y[keep]
    if np.std(xk) == 0.0 or np.std(yk) == 0.0:
        return float("nan")
    return float(np.corrcoef(xk, yk)[0, 1])


def _residual_dependence(
    model: MeasurementModel,
    data: pd.DataFrame,
    encoders: dict[str, ConstructEncoder],
) -> pd.DataFrame:
    """Compute pairwise within-construct residual correlations from fitted encoders."""
    rows: list[dict[str, Any]] = []
    for cname, enc in encoders.items():
        if enc.type == "manifest" or len(enc.indicators) < 2:
            continue
        x_df = data.loc[:, list(enc.indicators)]
        z = predict_encoder(enc, x_df)
        resids: list[np.ndarray] = []
        for ind, sc, key, lv, item_enc in zip(
            enc.indicators, enc.scales, enc.keys, enc.levels, enc.encoders, strict=True
        ):
            y, _ = prepare_item(x_df[ind], sc, key, lv)
            if item_enc.type == "continuous":
                pred = item_enc.intercept + item_enc.slope * z
            else:
                from cssem.encoder import ordinal_probability

                probs = ordinal_probability(item_enc.a, item_enc.tau, z)
                pred = probs @ np.arange(item_enc.k, dtype=float)
            resids.append(y - pred)
        for i in range(len(resids) - 1):
            for j in range(i + 1, len(resids)):
                rc = _safe_corr(resids[i], resids[j])
                rows.append(
                    {
                        "construct": cname,
                        "item_a": enc.indicators[i],
                        "item_b": enc.indicators[j],
                        "residual_correlation": rc,
                    }
                )
    if not rows:
        return pd.DataFrame(columns=["construct", "item_a", "item_b", "residual_correlation"])
    return pd.DataFrame(rows)


def _diagnose_fit(
    model: MeasurementModel,
    locked_df: pd.DataFrame,
    redundancy: pd.DataFrame,
) -> pd.DataFrame:
    rows: list[dict[str, str]] = []
    cols = list(locked_df.columns)
    for i in range(len(cols) - 1):
        for j in range(i + 1, len(cols)):
            r = redundancy.iloc[i, j]
            if np.isfinite(r) and abs(float(r)) >= 0.85:
                rows.append(
                    {
                        "type": "high_construct_correlation",
                        "target": f"{cols[i]}:{cols[j]}",
                        "detail": f"Locked score correlation is {r:.3f}.",
                    }
                )
    if not rows:
        return pd.DataFrame(columns=["type", "target", "detail"])
    return pd.DataFrame(rows)


def fit_states(
    model: MeasurementModel,
    data: pd.DataFrame,
    seed: int | None = 1,
    draws: int = 0,
    iterations: int = 15,
    tolerance: float = 1e-3,
    quadrature: np.ndarray | Sequence[float] | None = None,
    diagnostics: bool = True,
    preset: str = "default",
    missing_policy: str = "partial",
    split: MeasurementSplits | Sequence[int] | np.ndarray | None = None,
    cluster: str | Sequence[Any] | np.ndarray | None = None,
    design: Mapping[str, Any] | None = None,
    retain_data: bool = True,
    workers: int = 1,
) -> FitStatesResult:
    """Fit cross-fitted CS-SEM construct states and full-data scoring encoders."""
    if not isinstance(model, MeasurementModel):
        raise ValueError("model must be a MeasurementModel.")
    if not isinstance(data, pd.DataFrame):
        raise ValueError("data must be a pandas DataFrame.")
    if preset not in ("default", "exploratory"):
        raise ValueError("preset must be 'default' or 'exploratory'.")
    if missing_policy not in ("partial", "listwise", "error"):
        raise ValueError("missing_policy must be 'partial', 'listwise', or 'error'.")
    if not isinstance(retain_data, bool):
        raise ValueError("retain_data must be True or False.")
    if isinstance(workers, bool) or not isinstance(workers, (int, np.integer)) or int(workers) < 1:
        raise ValueError("workers must be a positive integer.")
    workers = int(workers)
    if isinstance(iterations, bool) or not isinstance(iterations, (int, np.integer)) or int(iterations) < 1:
        raise ValueError("iterations must be a positive whole number.")
    iterations = int(iterations)
    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("tolerance must be a positive numeric scalar.")
    if quadrature is None:
        quad_arr = np.linspace(-4.0, 4.0, 31)
    else:
        quad_arr = np.asarray(quadrature, dtype=float)
        if quad_arr.ndim != 1 or quad_arr.size < 5 or not np.all(np.isfinite(quad_arr)) or np.any(np.diff(quad_arr) <= 0):
            raise ValueError("quadrature must contain at least five strictly increasing finite values.")

    input_data = data.copy().reset_index(drop=True)
    input_weights = resolve_design_weights(design, input_data)
    if input_weights is not None and (model.higher_order or model.gated_names):
        raise ValueError("Survey weights do not support higher_order() or gated() constructs yet.")

    work = input_data.copy()
    elig = gate_eligibility(model, work)
    for cname, mask in elig.items():
        inds = list(model.constructs[cname].indicators)
        is_true = mask.fillna(False).to_numpy(dtype=bool)
        is_false = np.array([False if pd.isna(v) else (not bool(v)) for v in mask.to_numpy()])
        answered = work.loc[:, inds].notna().any(axis=1).to_numpy(dtype=bool)
        stray = is_false & answered
        if np.any(stray):
            warnings.warn(
                f"{int(np.sum(stray))} row(s) answered '{cname}' although its gate is False; "
                "their answers are ignored and counted as skipped.",
                UserWarning,
                stacklevel=2,
            )
        work.loc[~is_true, inds] = np.nan

    input_cluster_ids = resolve_cluster_ids(cluster, input_data)
    all_cluster_ids = input_cluster_ids

    model_issues = check_model(model)
    model_errors = model_issues[model_issues["severity"] == "error"]
    if not model_errors.empty:
        raise ValueError(f"Model preflight failed: {model_errors['message'].iloc[0]}")

    data_issues = check_data(model, work, missing_policy="partial")
    data_errors = data_issues[data_issues["severity"] == "error"]
    if not data_errors.empty:
        raise ValueError(f"Data preflight failed: {data_errors['message'].iloc[0]}")

    resolved_split = resolve_split_assignment(split, len(work), model.folds)
    row_ids = np.arange(len(work), dtype=int)

    # Missing-row detection respects gated eligibility.
    missing_rows = np.zeros(len(work), dtype=bool)
    for cname, spec in model.constructs.items():
        incomplete = work.loc[:, list(spec.indicators)].isna().any(axis=1).to_numpy(dtype=bool)
        if cname in elig:
            asked = elig[cname].fillna(False).to_numpy(dtype=bool)
            incomplete = incomplete & asked
        missing_rows |= incomplete

    if missing_policy == "error" and np.any(missing_rows):
        raise ValueError(
            f"missing_policy='error' found {int(np.sum(missing_rows))} row(s) with missing "
            "declared indicators; use sample_accounting() to inspect coverage or choose 'partial'/'listwise'."
        )

    if missing_policy == "listwise" and np.any(missing_rows):
        keep = ~missing_rows
        work = work.loc[keep].reset_index(drop=True)
        elig = {k: v.loc[keep].reset_index(drop=True) for k, v in elig.items()}
        row_ids = row_ids[keep]
        if input_cluster_ids is not None:
            input_cluster_ids = input_cluster_ids[keep]
        if len(work) == 0:
            raise ValueError("missing_policy='listwise' removed every row; no observations remain.")

    weights = None if input_weights is None else input_weights[row_ids] / float(np.mean(input_weights[row_ids]))
    n = len(work)
    if n < model.folds * 4:
        warnings.warn("Small folds may make construct states unstable.", UserWarning, stacklevel=2)

    if resolved_split is None:
        if input_cluster_ids is None:
            sp = make_splits(work, method="random", folds=model.folds, seed=seed)
        else:
            sp = make_splits(work, method="group", folds=model.folds, group=input_cluster_ids, seed=seed)
        fold = sp.assignment
        measurement_method = sp.method
        measurement_provenance = sp.provenance
    else:
        measurement_method, fold_full, measurement_provenance = resolved_split
        fold = fold_full[row_ids] if missing_policy == "listwise" and len(row_ids) != len(fold_full) else fold_full
        if len(fold) != n or np.unique(fold).size != model.folds:
            raise ValueError("split must retain every model fold after missing-data filtering.")

    if input_cluster_ids is not None:
        validate_cluster_assignment(input_cluster_ids, fold, "measurement split")

    measurement_split = MeasurementSplits(
        method=measurement_method,
        folds=model.folds,
        seed=seed,
        assignment=fold.astype(int),
        row_ids=row_ids,
        provenance=measurement_provenance,
        unit_values=None if not retain_data else input_cluster_ids,
        unit_n=cluster_unit_n(input_cluster_ids),
        unit_summary=cluster_summary(input_cluster_ids),
    )

    construct_names = model.all_construct_names
    locked = np.full((n, len(construct_names)), np.nan, dtype=float)
    oof_variance = np.full((n, len(construct_names)), np.nan, dtype=float)
    oof_posterior: dict[str, np.ndarray | None] = {c: None for c in construct_names}
    full_encoders: dict[str, ConstructEncoder] = {}
    stability: dict[str, float] = {}
    fold_converged: dict[str, int | None] = {}
    metric_frames: list[pd.DataFrame] = []

    # Higher-order blocks are fitted jointly below; skip their components here.
    block_members = {
        comp for spec_h in model.higher_order.values() for comp in spec_h.components
    }
    jobs: list[tuple[Any, ...]] = []
    for cname, spec in model.constructs.items():
        if cname in block_members:
            continue
        fold_converged[cname] = None if spec.manifest else 0
        x_df = work.loc[:, list(spec.indicators)].reset_index(drop=True)
        if spec.manifest:
            cat_levels: list[list[Any] | None] | None = None
        else:
            cat_levels = [
                prepare_item(x_df[ind], sc, key)[1]
                for ind, sc, key in zip(spec.indicators, spec.scales, spec.keys, strict=True)
            ]
        for k in [*range(1, model.folds + 1), 0]:
            jobs.append((cname, k, spec, x_df, fold, weights, iterations, tolerance, quad_arr, cat_levels))

    if workers > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(_run_measurement_job, jobs))
    else:
        results = [_run_measurement_job(j) for j in jobs]

    col_idx = {c: i for i, c in enumerate(construct_names)}
    for res in results:
        cname = res["construct"]
        j = col_idx[cname]
        if res["k"] == 0:
            full_encoders[cname] = res["encoder"]
            asked = elig[cname].fillna(False).to_numpy(dtype=bool) if cname in elig else np.ones(n, dtype=bool)
            stability[cname] = abs(_safe_corr(locked[asked, j], res["full_score"][asked]))
            continue
        k = res["k"]
        mask = fold == k
        if res["converged"] is True and fold_converged[cname] is not None:
            fold_converged[cname] += 1
        locked[mask, j] = res["score"]
        if res["posterior"] is not None:
            if oof_posterior[cname] is None:
                oof_posterior[cname] = np.full((n, len(quad_arr)), np.nan, dtype=float)
            oof_posterior[cname][mask, :] = res["posterior"]  # type: ignore[index]
            oof_variance[mask, j] = res["variance"]
        if not res["item_metrics"].empty:
            metric_frames.append(res["item_metrics"])

    # Joint higher-order blocks (nested 1D quadrature + ECME loading step).
    from cssem._higher_order import (
        HIGHER_ORDER_GAMMA_BOUND,
        HIGHER_ORDER_LOCAL_FIT_THRESHOLD,
        block_component_view,
        block_posterior,
        compute_estimation_noise_share,
        fit_block_encoder,
        higher_order_local_fit,
    )

    block_encoders: dict[str, Any] = {}
    block_diag_frames: list[pd.DataFrame] = []
    block_local_frames: list[pd.DataFrame] = []
    block_noise: dict[str, float] = {}

    for h, spec_h in model.higher_order.items():
        comps = spec_h.components
        cat_levels_h = {
            cn: [
                prepare_item(work[ind], sc, key)[1]
                for ind, sc, key in zip(
                    model.constructs[cn].indicators,
                    model.constructs[cn].scales,
                    model.constructs[cn].keys,
                    strict=True,
                )
            ]
            for cn in comps
        }
        fold_converged[h] = 0
        for cn in comps:
            fold_converged[cn] = 0
        items_only = np.full((n, len(comps)), np.nan, dtype=float)
        every_fold = np.full((n, model.folds), np.nan, dtype=float)

        for k in range(1, model.folds + 1):
            tr_mask = fold != k
            te_mask = fold == k
            tr_df = work.loc[tr_mask].reset_index(drop=True)
            te_df = work.loc[te_mask].reset_index(drop=True)
            enc_b = fit_block_encoder(
                tr_df, model, h, iterations=iterations, category_levels=cat_levels_h,
                tolerance=tolerance, nodes=quad_arr,
            )
            if enc_b.converged:
                fold_converged[h] = int(fold_converged[h] or 0) + 1
                for cn in comps:
                    fold_converged[cn] = int(fold_converged[cn] or 0) + 1
            post_te = block_posterior(enc_b, te_df)
            for j_c, cn in enumerate(comps):
                c_idx = col_idx[cn]
                mu_c, var_c = posterior_moments(post_te["components"][cn], enc_b.nodes)
                locked[te_mask, c_idx] = mu_c
                oof_variance[te_mask, c_idx] = var_c
                if oof_posterior[cn] is None:
                    oof_posterior[cn] = np.full((n, len(quad_arr)), np.nan, dtype=float)
                oof_posterior[cn][te_mask, :] = post_te["components"][cn]  # type: ignore[index]
                view = block_component_view(enc_b, j_c)
                items_only[te_mask, j_c] = predict_encoder(view, te_df.loc[:, list(view.indicators)])

            h_idx = col_idx[h]
            mu_h, var_h = posterior_moments(post_te["eta"], enc_b.nodes)
            locked[te_mask, h_idx] = mu_h
            oof_variance[te_mask, h_idx] = var_h
            if oof_posterior[h] is None:
                oof_posterior[h] = np.full((n, len(quad_arr)), np.nan, dtype=float)
            oof_posterior[h][te_mask, :] = post_te["eta"]  # type: ignore[index]

            post_all = block_posterior(enc_b, work)
            every_fold[:, k - 1] = post_all["eta"] @ enc_b.nodes

        full_block = fit_block_encoder(
            work, model, h, iterations=iterations, category_levels=cat_levels_h,
            tolerance=tolerance, nodes=quad_arr,
        )
        block_encoders[h] = full_block
        full_post = block_posterior(full_block, work)
        for j_c, cn in enumerate(comps):
            full_encoders[cn] = block_component_view(full_block, j_c)
            full_sc = full_post["components"][cn] @ full_block.nodes
            stability[cn] = abs(_safe_corr(locked[:, col_idx[cn]], full_sc))
        full_sc_h = full_post["eta"] @ full_block.nodes
        stability[h] = abs(_safe_corr(locked[:, col_idx[h]], full_sc_h))

        noise_share = compute_estimation_noise_share(locked[:, col_idx[h]], every_fold, model.folds)
        block_noise[h] = noise_share * float(np.nanvar(locked[:, col_idx[h]], ddof=1))

        block_diag_frames.append(
            pd.DataFrame(
                {
                    "higher_order": [h] * len(comps),
                    "component": list(comps),
                    "loading": full_block.gamma.tolist(),
                    "equal_loadings": [full_block.equal_loadings] * len(comps),
                    "boundary_loading": full_block.boundary_loading.tolist(),
                    "items_only_correlation": [
                        _safe_corr(locked[:, col_idx[cn]], items_only[:, j_c])
                        for j_c, cn in enumerate(comps)
                    ],
                    "converged": [full_block.converged] * len(comps),
                    "estimation_noise_share": [noise_share] * len(comps),
                }
            )
        )
        if np.any(full_block.boundary_loading):
            warnings.warn(
                f"Higher-order construct '{h}' loading reached bound {HIGHER_ORDER_GAMMA_BOUND:.2f}.",
                UserWarning,
                stacklevel=2,
            )
        lf = higher_order_local_fit(full_block, work)
        block_local_frames.append(lf)
        if bool(lf["flagged"].any()):
            warnings.warn(
                f"Higher-order construct '{h}' local fit residual exceeds {HIGHER_ORDER_LOCAL_FIT_THRESHOLD:.2f}.",
                UserWarning,
                stacklevel=2,
            )

    higher_order_diag_df = pd.concat(block_diag_frames, ignore_index=True) if block_diag_frames else None
    higher_order_lf_df = pd.concat(block_local_frames, ignore_index=True) if block_local_frames else None

    unconverged = [
        cname
        for cname in construct_names
        if (
            (cname in full_encoders and full_encoders[cname].converged is False)
            or (cname in block_encoders and not block_encoders[cname].converged)
        )
        or (fold_converged[cname] is not None and int(fold_converged[cname]) < model.folds)
    ]
    if unconverged:
        warnings.warn(
            f"The measurement model reached its {max(8, iterations * 2)}-iteration EM cap before "
            f"converging for: {', '.join(unconverged)}. Scores may still be moving; refit with a "
            "larger `iterations`.",
            CssemNonconvergenceWarning,
            stacklevel=2,
        )

    for cname, mask in elig.items():
        skipped = ~mask.fillna(False).to_numpy(dtype=bool)
        locked[skipped, col_idx[cname]] = np.nan
        oof_variance[skipped, col_idx[cname]] = np.nan

    score_center: dict[str, float] = {}
    score_scale: dict[str, float] = {}
    reliability: dict[str, float] = {}

    for j, cname in enumerate(construct_names):
        is_ho = cname in model.higher_order
        spec_opt: ConstructSpec | None = None if is_ho else model.constructs[cname]
        col = locked[:, j]
        if spec_opt is not None and spec_opt.manifest and not spec_opt.standardize:
            score_center[cname] = 0.0
            score_scale[cname] = 1.0
        elif weights is None:
            obs = np.isfinite(col)
            score_center[cname] = float(np.mean(col[obs])) if np.any(obs) else 0.0
            score_scale[cname] = safe_scale(col)
        else:
            wm, wv = weighted_moments(col, weights)
            score_center[cname] = wm if np.isfinite(wm) else 0.0
            score_scale[cname] = float(np.sqrt(wv)) if np.isfinite(wv) and wv > 0 else 1.0

        if spec_opt is not None and spec_opt.manifest:
            reliability[cname] = spec_opt.reliability
        else:
            var_col = oof_variance[:, j]
            if weights is None:
                obs_s = np.isfinite(col)
                obs_e = np.isfinite(var_col)
                signal = float(np.var(col[obs_s], ddof=1)) if int(np.sum(obs_s)) >= 2 else float("nan")
                err = float(np.mean(var_col[obs_e])) if np.any(obs_e) else float("nan")
            else:
                _, signal = weighted_moments(col, weights)
                obs_e = np.isfinite(var_col)
                err = (
                    float(np.sum(var_col[obs_e] * weights[obs_e]) / np.sum(weights[obs_e]))
                    if np.any(obs_e)
                    else float("nan")
                )
            rel_val = (
                signal / (signal + err) if np.isfinite(signal) and np.isfinite(err) and signal > 0 else float("nan")
            )
            if cname in block_noise and np.isfinite(signal) and signal > 0 and np.isfinite(rel_val):
                share = block_noise[cname] / signal
                rel_val = rel_val * max(0.0, 1.0 - share)
                if np.isfinite(rel_val) and rel_val > 0:
                    extra = signal / rel_val - signal - err
                    if np.isfinite(extra) and extra > 0:
                        oof_variance[:, j] = oof_variance[:, j] + extra
            reliability[cname] = rel_val

    locked_std = np.empty_like(locked)
    post_sd = np.empty_like(oof_variance)
    for j, cname in enumerate(construct_names):
        locked_std[:, j] = (locked[:, j] - score_center[cname]) / score_scale[cname]
        post_sd[:, j] = np.sqrt(oof_variance[:, j]) / score_scale[cname]

    locked_df = pd.DataFrame(locked_std, columns=construct_names)
    post_sd_df = pd.DataFrame(post_sd, columns=construct_names)
    redundancy = locked_df.corr()

    res_dep = (
        _residual_dependence(model, work, full_encoders)
        if diagnostics
        else pd.DataFrame(columns=["construct", "item_a", "item_b", "residual_correlation"])
    )
    warns_df = (
        _diagnose_fit(model, locked_df, redundancy)
        if diagnostics
        else pd.DataFrame(columns=["type", "target", "detail"])
    )

    unc_draws: np.ndarray | None = None
    if draws > 0:
        unc_draws = np.full((n, len(construct_names), draws), np.nan, dtype=float)
        rng = child_rng(seed, 9001)
        for j, cname in enumerate(construct_names):
            post_mat = oof_posterior[cname]
            if post_mat is None:
                for d in range(draws):
                    unc_draws[:, j, d] = locked_std[:, j]
            else:
                for d in range(draws):
                    raw_draw = draw_posterior_values(post_mat, quad_arr, rng)
                    unc_draws[:, j, d] = (raw_draw - score_center[cname]) / score_scale[cname]
            if cname in elig:
                skipped = ~elig[cname].fillna(False).to_numpy(dtype=bool)
                unc_draws[skipped, j, :] = np.nan

    acct = measurement_sample_ledger(
        model,
        input_data,
        row_ids,
        scores=locked_df,
        policy=missing_policy,
        cluster_ids=all_cluster_ids,
        eligibility=gate_eligibility(model, input_data),
    )

    cluster_col = cluster if isinstance(cluster, str) and cluster in input_data.columns else None
    c_summary = cluster_summary(input_cluster_ids)
    if not retain_data:
        acct.rows["row_name"] = acct.rows["row_id"].astype(str)
        if all_cluster_ids is not None:
            anon = anonymous_cluster_ids(all_cluster_ids)
            assert anon is not None
            acct.rows["unit_id"] = anon
        if not c_summary.empty and "cluster_id" in c_summary.columns:
            c_summary = c_summary.copy()
            c_summary["cluster_id"] = [f"unit_{i + 1}" for i in range(len(c_summary))]
        measurement_split.unit_values = None
        measurement_split.unit_summary = c_summary.copy()

    num_diag = measurement_numerical_diagnostics(full_encoders, model, n=n)
    engine_summary = {
        cname: (
            {
                "estimator": block_encoders[cname].estimator,
                "converged": block_encoders[cname].converged,
                "iterations": block_encoders[cname].iterations,
                "folds_converged": fold_converged[cname],
                "folds": model.folds,
            }
            if cname in block_encoders
            else {
                "estimator": full_encoders[cname].estimator,
                "converged": full_encoders[cname].converged,
                "iterations": full_encoders[cname].iterations,
                "folds_converged": fold_converged[cname],
                "folds": model.folds,
            }
        )
        for cname in construct_names
    }
    prov = make_provenance(
        stage="fit_states",
        settings={
            "seed": seed,
            "draws": draws,
            "iterations": iterations,
            "tolerance": tolerance,
            "diagnostics": diagnostics,
            "preset": preset,
            "missing_policy": missing_policy,
            "retain_data": retain_data,
            "workers": workers,
            "folds": model.folds,
            "split_method": measurement_method,
            "cluster_column": cluster_col,
        },
        input_data=input_data,
        retained_n=n,
    )
    return FitStatesResult(
        model=model,
        data=work if retain_data else None,
        locked_scores=locked_df,
        full_encoders=full_encoders,
        folds=fold.astype(int),
        item_metrics=pd.concat(metric_frames, ignore_index=True) if metric_frames else pd.DataFrame(),
        stability=stability,
        redundancy=redundancy,
        reliability=reliability,
        score_posterior_sd=post_sd_df,
        warnings_df=warns_df,
        residual_dependence=res_dep,
        uncertainty_draws=unc_draws,
        seed=seed,
        eligibility=elig,
        design_weights=weights,
        score_center=score_center,
        score_scale=score_scale,
        input_data=input_data if retain_data else None,
        row_ids=row_ids,
        input_cluster_ids=all_cluster_ids if retain_data else None,
        cluster_ids=input_cluster_ids if retain_data else None,
        cluster_summary=c_summary,
        independent_unit_n=cluster_unit_n(input_cluster_ids),
        missing_policy=missing_policy,
        sample_ledger=acct,
        measurement_split=measurement_split,
        numerical_diagnostics=num_diag,
        measurement_engine=engine_summary,
        provenance_record=prov,
        fit_settings={
            "seed": seed,
            "draws": draws,
            "iterations": iterations,
            "tolerance": tolerance,
            "diagnostics": diagnostics,
            "preset": preset,
            "missing_policy": missing_policy,
            "retain_data": retain_data,
            "workers": workers,
        },
        higher_order_encoders=block_encoders if block_encoders else None,
        higher_order_diagnostics=higher_order_diag_df,
        higher_order_local_fit=higher_order_lf_df,
    )


def score_states(fit: FitStatesResult, newdata: pd.DataFrame) -> pd.DataFrame:
    """Score new respondents using a fit's full-data encoders and training scale."""
    if not isinstance(fit, FitStatesResult):
        raise ValueError("fit must be a FitStatesResult.")
    if not isinstance(newdata, pd.DataFrame):
        raise ValueError("newdata must be a pandas DataFrame.")
    work = newdata.copy().reset_index(drop=True)
    elig = gate_eligibility(fit.model, work)
    cols: dict[str, np.ndarray] = {}
    for cname, enc in fit.full_encoders.items():
        missing_cols = [c for c in enc.indicators if c not in work.columns]
        if missing_cols:
            raise ValueError(f"newdata is missing indicator(s) for '{cname}': {', '.join(missing_cols)}.")
        sub = work.loc[:, list(enc.indicators)].copy()
        if cname in elig:
            asked = elig[cname].fillna(False).to_numpy(dtype=bool)
            sub.loc[~asked, :] = np.nan
        raw = predict_encoder(enc, sub)
        scaled = (raw - fit.score_center[cname]) / fit.score_scale[cname]
        if cname in elig:
            asked = elig[cname].fillna(False).to_numpy(dtype=bool)
            scaled[~asked] = np.nan
        cols[cname] = scaled
    return pd.DataFrame(cols, index=newdata.index)


def construct_card(fit: FitStatesResult, construct: str) -> dict[str, Any]:
    """Return a compact metadata card for one fitted construct."""
    if construct not in fit.full_encoders:
        raise ValueError(f"Unknown construct '{construct}'.")
    enc = fit.full_encoders[construct]
    return {
        "construct": construct,
        "estimator": enc.estimator,
        "indicators": list(enc.indicators),
        "scales": list(enc.scales),
        "keys": list(enc.keys),
        "reliability": fit.reliability.get(construct),
        "stability": fit.stability.get(construct),
        "converged": enc.converged,
        "iterations": enc.iterations,
        "score_center": fit.score_center.get(construct),
        "score_scale": fit.score_scale.get(construct),
    }
