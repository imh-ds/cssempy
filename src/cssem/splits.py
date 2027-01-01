"""Reusable measurement and outer-validation split specifications.

Mirrors upstream `R/splits.R` (commit 8e44457).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from cssem._rng import make_rng
from cssem.design import cluster_summary


@dataclass
class MeasurementSplits:
    """Reusable cross-fitting and outer-validation fold assignments."""

    method: str
    folds: int
    seed: int | None
    assignment: np.ndarray  # 1-based consecutive integers matching R contract
    row_ids: np.ndarray
    outer: pd.DataFrame = field(default_factory=pd.DataFrame)
    provenance: pd.DataFrame = field(default_factory=pd.DataFrame)
    group_values: np.ndarray | None = None
    time_values: np.ndarray | None = None
    unit_values: np.ndarray | None = None
    unit_n: int | None = None
    unit_summary: pd.DataFrame = field(default_factory=pd.DataFrame)

    def __repr__(self) -> str:
        return f"CS-SEM splits: {self.method} ({self.folds} folds, n={len(self.assignment)})"


def _resolve_split_values(
    data: pd.DataFrame,
    value: str | Sequence[Any] | np.ndarray,
    label: str,
) -> np.ndarray:
    if isinstance(value, str):
        if value not in data.columns:
            raise ValueError(f"{label} must be a column name or a vector with one value per row.")
        arr = data[value].to_numpy()
    else:
        arr = np.asarray(value)
        if arr.ndim != 1 or arr.shape[0] != len(data):
            raise ValueError(f"{label} must be a column name or a vector with one value per row.")
    if pd.isna(arr).any():
        raise ValueError(f"{label} contains missing values.")
    return arr


def _validate_fold_count(folds: int, n: int) -> int:
    if isinstance(folds, bool) or not isinstance(folds, (int, np.integer)) or int(folds) < 2:
        raise ValueError("folds must be a finite integer of at least 2.")
    k = int(folds)
    if k > n:
        raise ValueError("folds cannot exceed the number of rows.")
    return k


def _build_outer_table(
    assignment: np.ndarray,
    method: str,
    group_values: np.ndarray | None = None,
) -> pd.DataFrame:
    levels = sorted(int(v) for v in np.unique(assignment))
    outer_levels = levels[1:] if method == "time" else levels
    units = np.arange(len(assignment)) if group_values is None else group_values
    rows = []
    for idx, k in enumerate(outer_levels, start=1):
        train_ids = np.flatnonzero(assignment < k if method == "time" else assignment != k)
        test_ids = np.flatnonzero(assignment == k)
        if train_ids.size == 0 or test_ids.size == 0:
            raise ValueError("Every split must have non-empty training and test partitions.")
        rows.append(
            {
                "outer_id": idx,
                "train_ids": train_ids,
                "test_ids": test_ids,
                "train_n": int(train_ids.size),
                "test_n": int(test_ids.size),
                "train_unit_n": int(len(pd.unique(pd.Series(units[train_ids])))),
                "test_unit_n": int(len(pd.unique(pd.Series(units[test_ids])))),
            }
        )
    return pd.DataFrame(rows)


def make_splits(
    data: pd.DataFrame,
    method: str = "random",
    folds: int = 5,
    group: str | Sequence[Any] | np.ndarray | None = None,
    time: str | Sequence[Any] | np.ndarray | None = None,
    seed: int | None = 1,
) -> MeasurementSplits:
    """Create reusable random, group-aware, or forward-chaining time splits."""
    if not isinstance(data, pd.DataFrame):
        raise ValueError("data must be a pandas DataFrame.")
    n = len(data)
    if n == 0:
        raise ValueError("data must contain at least one row.")
    if method not in ("random", "group", "time"):
        raise ValueError("method must be 'random', 'group', or 'time'.")
    k = _validate_fold_count(folds, n)
    rng = make_rng(seed)

    source_group: str | None = None
    source_time: str | None = None
    group_values: np.ndarray | None = None
    time_values: np.ndarray | None = None

    if method == "group":
        if group is None:
            raise ValueError("group is required for method='group'.")
        group_values = _resolve_split_values(data, group, "group")
        unique_groups = list(pd.unique(pd.Series(group_values)))
        if len(unique_groups) < k:
            raise ValueError("group must contain at least one group per fold.")
        raw_folds = np.resize(np.arange(1, k + 1, dtype=int), len(unique_groups))
        perm_folds = rng.permutation(raw_folds)
        mapping = dict(zip(unique_groups, perm_folds, strict=True))
        assignment = np.array([mapping[g] for g in group_values], dtype=int)
        source_group = group if isinstance(group, str) else "<vector>"
    elif method == "time":
        if time is None:
            raise ValueError("time is required for method='time'.")
        time_values = _resolve_split_values(data, time, "time")
        ordered_vals = np.sort(pd.unique(pd.Series(time_values)))
        if len(ordered_vals) < k:
            raise ValueError("time must contain at least one unique value per fold.")
        if np.issubdtype(time_values.dtype, np.number) and not np.all(np.isfinite(time_values)):
            raise ValueError("time must contain only finite values.")
        block_ids = np.floor(np.arange(len(ordered_vals)) * k / len(ordered_vals)).astype(int) + 1
        block_ids = np.clip(block_ids, 1, k)
        mapping = dict(zip(ordered_vals, block_ids, strict=True))
        assignment = np.array([mapping[t] for t in time_values], dtype=int)
        source_time = time if isinstance(time, str) else "<vector>"
    else:
        raw_folds = np.resize(np.arange(1, k + 1, dtype=int), n)
        assignment = rng.permutation(raw_folds).astype(int)

    outer = _build_outer_table(assignment, method, group_values=group_values)
    unit_values = np.arange(n) if group_values is None else group_values
    unit_n = int(len(pd.unique(pd.Series(unit_values))))
    provenance = pd.DataFrame(
        [
            {
                "method": method,
                "folds": k,
                "seed": seed,
                "group": source_group,
                "time": source_time,
                "unit_n": unit_n,
            }
        ]
    )
    return MeasurementSplits(
        method=method,
        folds=k,
        seed=seed,
        assignment=assignment,
        row_ids=np.arange(n, dtype=int),
        outer=outer,
        provenance=provenance,
        group_values=group_values,
        time_values=time_values,
        unit_values=unit_values,
        unit_n=unit_n,
        unit_summary=cluster_summary(unit_values),
    )


def resolve_split_assignment(
    split: MeasurementSplits | Sequence[int] | np.ndarray | None,
    n: int,
    default_folds: int | None,
) -> tuple[str, np.ndarray, pd.DataFrame] | None:
    """Validate an explicit fold assignment or ``MeasurementSplits`` object."""
    if split is None:
        return None
    if isinstance(split, MeasurementSplits):
        if len(split.row_ids) != n or not np.array_equal(split.row_ids, np.arange(n)):
            raise ValueError("split row IDs must match the supplied data.")
        assignment = np.asarray(split.assignment)
        method = split.method
        provenance = split.provenance
    else:
        assignment = np.asarray(split)
        method = "explicit"
        provenance = pd.DataFrame(
            [{"method": "explicit", "folds": None, "seed": None, "group": None, "time": None}]
        )
    if assignment.ndim != 1 or assignment.shape[0] != n:
        raise ValueError("split must provide one positive integer assignment per row.")
    try:
        arr = assignment.astype(float)
    except (TypeError, ValueError) as exc:
        raise ValueError("split must provide one positive integer assignment per row.") from exc
    if not np.all(np.isfinite(arr)) or np.any(arr != np.round(arr)) or np.any(arr < 1):
        raise ValueError("split must provide one positive integer assignment per row.")
    ints = arr.astype(int)
    levels = sorted(int(v) for v in np.unique(ints))
    if len(levels) < 2 or levels != list(range(1, len(levels) + 1)):
        raise ValueError("split must contain consecutive assignments for at least two folds.")
    if default_folds is not None and len(levels) != int(default_folds):
        raise ValueError("split fold count must match model.folds.")
    return method, ints, provenance
