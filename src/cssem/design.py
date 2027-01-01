"""Unit-aware cluster and survey-weight metadata helpers.

Mirrors upstream `R/design.R` (commit 8e44457).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

_UNSUPPORTED_DESIGN_FIELDS = frozenset(
    {
        "weight",
        "sampling_weights",
        "survey_weights",
        "strata",
        "fpc",
        "finite_population_correction",
        "replicate_weights",
        "design_based_se",
        "design_based_standard_errors",
    }
)


def safe_scale(x: np.ndarray | Sequence[float]) -> float:
    """Return sample SD (ddof=1), or ``1.0`` when constant or non-finite."""
    arr = np.asarray(x, dtype=float)
    finite = arr[np.isfinite(arr)]
    if finite.size < 2:
        return 1.0
    sd = float(np.std(finite, ddof=1))
    if not np.isfinite(sd) or sd == 0.0:
        return 1.0
    return sd


def reject_unsupported_design_fields(design: Mapping[str, Any] | None) -> None:
    """Validate that ``design`` contains no unsupported survey fields."""
    if design is None:
        return
    if not isinstance(design, Mapping) or any(
        not isinstance(k, str) or not k for k in design
    ):
        raise ValueError("design must be None or a mapping of design metadata.")
    unsupported = sorted(set(design.keys()) & _UNSUPPORTED_DESIGN_FIELDS)
    if unsupported:
        raise ValueError(
            f"Unsupported survey design metadata ({', '.join(unsupported)}): "
            "strata, finite-population corrections, replicate weights, and "
            "design-based standard errors are not implemented; survey weights "
            "are given as design={'weights': ...} and affect point estimates "
            "only. respondent_weighting='information' remains "
            "posterior-information weighting, not a survey weight."
        )


def resolve_design_weights(
    design: Mapping[str, Any] | None,
    input_data: pd.DataFrame,
) -> np.ndarray | None:
    """Extract and normalize positive finite survey weights to mean one."""
    reject_unsupported_design_fields(design)
    if design is None or design.get("weights") is None:
        return None
    w_spec = design["weights"]
    if isinstance(w_spec, str):
        if w_spec not in input_data.columns:
            raise ValueError(f"design weights column '{w_spec}' is not in data.")
        raw = input_data[w_spec].to_numpy()
    else:
        raw = np.asarray(w_spec)
        if raw.ndim != 1 or raw.shape[0] != len(input_data):
            raise ValueError(
                "design weights must be a column name or a numeric vector with "
                "one value per row of data."
            )
    try:
        w = raw.astype(float)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "design weights must be a column name or a numeric vector with "
            "one value per row of data."
        ) from exc
    if np.any(~np.isfinite(w) | (w <= 0)):
        raise ValueError(
            "design weights must be finite and strictly positive; drop rows "
            "with zero or missing weight first."
        )
    return w / float(np.mean(w))


def resolve_cluster_ids(
    cluster: str | Sequence[Any] | np.ndarray | None,
    input_data: pd.DataFrame,
    label: str = "cluster",
) -> np.ndarray | None:
    """Resolve cluster labels from a column name or 1D sequence."""
    if cluster is None:
        return None
    if not isinstance(input_data, pd.DataFrame):
        raise ValueError("input_data must be a pandas DataFrame.")
    if isinstance(cluster, str):
        if cluster not in input_data.columns:
            raise ValueError(
                f"{label} must be a column name or a vector with one value per input row."
            )
        ids = input_data[cluster].to_numpy()
    else:
        ids = np.asarray(cluster)
        if ids.ndim != 1 or ids.shape[0] != len(input_data):
            raise ValueError(
                f"{label} must be a column name or a vector with one value per input row."
            )
    if len(ids) == 0 and len(input_data) > 0:
        raise ValueError(f"{label} cannot be empty.")
    validate_cluster_labels(ids, len(input_data), label=label)
    return ids


def validate_cluster_labels(
    cluster_ids: np.ndarray | Sequence[Any] | None,
    n: int | None = None,
    label: str = "cluster",
) -> None:
    """Validate cluster labels are atomic, non-missing, and finite."""
    if cluster_ids is None:
        return
    ids = np.asarray(cluster_ids)
    if n is not None and ids.shape[0] != n:
        raise ValueError(f"{label} must contain one value per row.")
    if pd.isna(ids).any():
        raise ValueError(f"{label} contains missing labels.")
    if np.issubdtype(ids.dtype, np.number) and not np.all(np.isfinite(ids)):
        raise ValueError(f"{label} contains non-finite labels.")


def validate_cluster_assignment(
    cluster_ids: np.ndarray,
    assignment: np.ndarray,
    context: str = "split",
) -> None:
    """Verify every cluster appears in exactly one fold (no leakage)."""
    validate_cluster_labels(cluster_ids, len(assignment))
    folds = np.asarray(assignment, dtype=int)
    if len(cluster_ids) != len(folds):
        raise ValueError(f"{context} must align with the supplied cluster labels.")
    seen: dict[Any, int] = {}
    for unit, fold in zip(cluster_ids, folds, strict=True):
        prev = seen.get(unit)
        if prev is None:
            seen[unit] = int(fold)
        elif prev != int(fold):
            raise ValueError(
                f"Each cluster must occur in exactly one {context} fold; "
                "cluster leakage was detected."
            )


def cluster_summary(cluster_ids: np.ndarray | None) -> pd.DataFrame:
    """Summarize row counts per unique cluster preserving first-seen order."""
    if cluster_ids is None:
        return pd.DataFrame()
    validate_cluster_labels(cluster_ids)
    order: list[Any] = []
    counts: dict[Any, int] = {}
    for unit in cluster_ids:
        if unit not in counts:
            order.append(unit)
            counts[unit] = 1
        else:
            counts[unit] += 1
    rows = [
        {"cluster_id": u, "n_rows": counts[u], "retained_rows": counts[u]}
        for u in order
    ]
    return pd.DataFrame(rows)


def anonymous_cluster_ids(cluster_ids: np.ndarray | None) -> np.ndarray | None:
    """Replace raw cluster labels with ``unit_1``, ``unit_2``, ..."""
    if cluster_ids is None:
        return None
    mapping: dict[Any, str] = {}
    out: list[str] = []
    for unit in cluster_ids:
        if unit not in mapping:
            mapping[unit] = f"unit_{len(mapping) + 1}"
        out.append(mapping[unit])
    return np.asarray(out, dtype=object)


def cluster_unit_n(cluster_ids: np.ndarray | None) -> int | None:
    """Return number of unique clusters, or ``None`` when unclustered."""
    if cluster_ids is None:
        return None
    return int(len(pd.unique(pd.Series(cluster_ids))))


def weighted_moments(
    x: np.ndarray | Sequence[float],
    w: np.ndarray | Sequence[float],
) -> tuple[float, float]:
    """Compute reliability-weighted mean and unbiased weighted variance.

    Matches R's `.weighted_moments()`: ``var = sum(w * (x - m)^2) / (1 - sum(w^2))``
    with weights normalized to sum to one.
    """
    arr = np.asarray(x, dtype=float)
    wt = np.asarray(w, dtype=float)
    ok = np.isfinite(arr) & np.isfinite(wt)
    if int(np.sum(ok)) < 2:
        return float("nan"), float("nan")
    arr = arr[ok]
    wt = wt[ok]
    wt = wt / float(np.sum(wt))
    mean = float(np.sum(wt * arr))
    denom = 1.0 - float(np.sum(wt * wt))
    if denom <= 0.0:
        return mean, float("nan")
    var = float(np.sum(wt * (arr - mean) ** 2) / denom)
    return mean, var


def weighted_mean(
    x: np.ndarray | Sequence[float],
    weights: np.ndarray | None = None,
) -> float:
    """Compute unweighted or weighted mean over finite observations."""
    arr = np.asarray(x, dtype=float)
    keep = np.isfinite(arr)
    if not np.any(keep):
        return float("nan")
    if weights is None:
        return float(np.mean(arr[keep]))
    wt = np.asarray(weights, dtype=float)
    return float(np.sum(arr[keep] * wt[keep]) / np.sum(wt[keep]))


def refuse_design_weights(weights: np.ndarray | None, what: str) -> None:
    """Raise a clear error when an unsupported routine receives survey weights."""
    if weights is not None:
        raise ValueError(f"{what} does not support survey weights yet.")
