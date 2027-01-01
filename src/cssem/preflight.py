"""Preflight checks for measurement models and input DataFrames.

Mirrors upstream `R/preflight.R` (commit 8e44457).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from cssem.encoder import prepare_item
from cssem.model import MeasurementModel, gate_eligibility

_PREFLIGHT_COLUMNS = [
    "severity",
    "stage",
    "construct",
    "item",
    "row",
    "fold",
    "code",
    "message",
    "action",
]


def _make_issue(
    stage: str,
    code: str,
    message: str,
    action: str,
    severity: str = "error",
    construct: str | None = None,
    item: str | None = None,
    row: int | None = None,
    fold: int | None = None,
) -> dict[str, Any]:
    return {
        "severity": severity,
        "stage": stage,
        "construct": construct,
        "item": item,
        "row": row,
        "fold": fold,
        "code": code,
        "message": message,
        "action": action,
    }


def _to_table(issues: list[dict[str, Any]]) -> pd.DataFrame:
    if not issues:
        return pd.DataFrame(columns=_PREFLIGHT_COLUMNS)
    return pd.DataFrame(issues, columns=_PREFLIGHT_COLUMNS)


def check_model(model: Any, structure: Any | None = None) -> pd.DataFrame:
    """Validate a ``MeasurementModel`` (and optional structure), returning issues."""
    issues: list[dict[str, Any]] = []
    if not isinstance(model, MeasurementModel):
        issues.append(
            _make_issue(
                stage="model",
                code="invalid_model_class",
                message="model must be a MeasurementModel object.",
                action="Build the model with specify_measurement().",
            )
        )
        return _to_table(issues)

    if not model.constructs:
        issues.append(
            _make_issue(
                stage="model",
                code="empty_constructs",
                message="The measurement model has no named constructs.",
                action="Declare at least one ordinal(), continuous(), or manifest() construct.",
            )
        )
        return _to_table(issues)

    if not isinstance(model.folds, int) or model.folds < 2:
        issues.append(
            _make_issue(
                stage="model",
                code="invalid_folds",
                message="folds must be a whole number of at least two.",
                action="Set folds >= 2.",
            )
        )

    seen_items: set[str] = set()
    for name, spec in model.constructs.items():
        if not name:
            issues.append(
                _make_issue(
                    stage="model",
                    code="invalid_construct_names",
                    message="Construct names must be non-empty.",
                    action="Rename empty construct declarations.",
                )
            )
        if not spec.indicators or any(not ind for ind in spec.indicators):
            issues.append(
                _make_issue(
                    stage="model",
                    construct=name,
                    code="invalid_indicators",
                    message="Indicators must be non-empty column names.",
                    action="Supply unique column names in the construct declaration.",
                )
            )
            continue
        if len(set(spec.indicators)) != len(spec.indicators):
            issues.append(
                _make_issue(
                    stage="model",
                    construct=name,
                    code="duplicate_indicator",
                    message="A construct repeats an indicator column.",
                    action="Declare each indicator once.",
                )
            )
        if any(s not in ("ordinal", "continuous", "manifest") for s in spec.scales):
            issues.append(
                _make_issue(
                    stage="model",
                    construct=name,
                    code="invalid_scale",
                    message="Each item scale must be ordinal, continuous, or manifest.",
                    action="Use ordinal()/continuous(), or single-item manifest().",
                )
            )
        if any(k not in (-1, 1) for k in spec.keys):
            issues.append(
                _make_issue(
                    stage="model",
                    construct=name,
                    code="invalid_key",
                    message="keys must contain only -1 or 1.",
                    action="Set reverse-key directions explicitly with -1 or 1.",
                )
            )
        if spec.manifest and (len(spec.indicators) != 1 or spec.scales != ("manifest",)):
            issues.append(
                _make_issue(
                    stage="model",
                    construct=name,
                    code="invalid_manifest_block",
                    message="A manifest construct must contain exactly one manifest indicator.",
                    action="Use manifest('item', ...) for one observed column.",
                )
            )
        if not spec.manifest and len(spec.indicators) < 2:
            issues.append(
                _make_issue(
                    stage="model",
                    construct=name,
                    code="insufficient_indicators",
                    message="A fitted construct needs at least two indicators.",
                    action="Add an indicator or declare a single variable with manifest().",
                )
            )
        for ind in spec.indicators:
            if ind in seen_items:
                issues.append(
                    _make_issue(
                        stage="model",
                        item=ind,
                        code="cross_construct_indicator",
                        message="An indicator is assigned to more than one construct.",
                        action="Assign each observed column to exactly one construct.",
                    )
                )
            seen_items.add(ind)

    # Phase 2 hooks structural validation once specify_structure() is ported.
    if structure is not None and hasattr(structure, "validate_against"):
        issues.extend(structure.validate_against(model))

    return _to_table(issues)


def check_data(
    model: MeasurementModel,
    data: pd.DataFrame,
    missing_policy: str = "partial",
    folds: Sequence[int] | None = None,
) -> pd.DataFrame:
    """Inspect indicator availability, scale validity, and missingness before fitting."""
    issues: list[dict[str, Any]] = []
    if not isinstance(model, MeasurementModel):
        issues.append(
            _make_issue(
                stage="model",
                code="invalid_model_class",
                message="model must be a MeasurementModel object.",
                action="Build the model with specify_measurement().",
            )
        )
        return _to_table(issues)
    if not isinstance(data, pd.DataFrame):
        issues.append(
            _make_issue(
                stage="data",
                code="invalid_data_class",
                message="data must be a pandas DataFrame.",
                action="Supply a DataFrame containing every declared indicator column.",
            )
        )
        return _to_table(issues)
    if len(data) == 0:
        issues.append(
            _make_issue(
                stage="data",
                code="empty_data",
                message="data has zero rows.",
                action="Supply a non-empty DataFrame.",
            )
        )
        return _to_table(issues)

    work = data.copy().reset_index(drop=True)
    # Apply gate masks so skipped-by-design cells are not flagged as missingness.
    try:
        elig = gate_eligibility(model, work)
    except ValueError as exc:
        issues.append(
            _make_issue(
                stage="data",
                code="invalid_gate",
                message=str(exc),
                action="Check gate column names and condition expression.",
            )
        )
        return _to_table(issues)

    for name, mask in elig.items():
        inds = list(model.constructs[name].indicators)
        present_inds = [c for c in inds if c in work.columns]
        if present_inds:
            not_asked = mask.fillna(False).to_numpy(dtype=bool)
            work.loc[~not_asked, present_inds] = np.nan

    for name, spec in model.constructs.items():
        missing_cols = [c for c in spec.indicators if c not in work.columns]
        for col in missing_cols:
            issues.append(
                _make_issue(
                    stage="data",
                    construct=name,
                    item=col,
                    code="missing_column",
                    message=f"Column '{col}' is missing from data.",
                    action=f"Add '{col}' to data or update construct '{name}'.",
                )
            )
        if missing_cols:
            continue

        for ind, sc, key in zip(spec.indicators, spec.scales, spec.keys, strict=True):
            try:
                y, _ = prepare_item(work[ind], sc, key)
            except ValueError as exc:
                issues.append(
                    _make_issue(
                        stage="data",
                        construct=name,
                        item=ind,
                        code="invalid_item_values",
                        message=str(exc),
                        action="Fix the column values or update its declared scale.",
                    )
                )
                continue
            n_miss = int(np.sum(~np.isfinite(y)))
            if n_miss > 0 and missing_policy == "error":
                issues.append(
                    _make_issue(
                        stage="data",
                        construct=name,
                        item=ind,
                        code="missing_values",
                        message=f"Indicator '{ind}' has {n_miss} missing value(s) under missing_policy='error'.",
                        action="Impute/drop missing rows or use missing_policy='partial'.",
                    )
                )
            elif n_miss > 0 and name not in elig:
                issues.append(
                    _make_issue(
                        severity="warning",
                        stage="data",
                        construct=name,
                        item=ind,
                        code="partial_missingness",
                        message=f"Indicator '{ind}' has {n_miss} missing value(s).",
                        action="Inspect sample_accounting(fit) after fitting.",
                    )
                )
            if not spec.manifest and sc == "continuous":
                obs = y[np.isfinite(y)]
                if obs.size < 2 or float(np.std(obs, ddof=1)) == 0.0:
                    issues.append(
                        _make_issue(
                            stage="data",
                            construct=name,
                            item=ind,
                            code="constant_indicator",
                            message=f"Continuous indicator '{ind}' has zero variance.",
                            action="Drop or check the indicator column.",
                        )
                    )

    if folds is not None:
        arr = np.asarray(folds)
        if arr.shape[0] != len(work):
            issues.append(
                _make_issue(
                    stage="split",
                    code="invalid_fold_length",
                    message="folds length must match nrow(data).",
                    action="Provide one integer fold assignment per row.",
                )
            )
    return _to_table(issues)
