"""Missing-data accounting and provenance records.

Mirrors upstream `R/missing-data.R` and `R/provenance.R` (commit 8e44457).
"""

from __future__ import annotations

import platform
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

import numpy as np
import pandas as pd

from cssem import __version__
from cssem.design import cluster_unit_n, validate_cluster_labels
from cssem.model import MeasurementModel


@dataclass
class SampleAccounting:
    """Structured sample-flow accounting across measurement (and downstream) stages."""

    summary: pd.DataFrame
    rows: pd.DataFrame
    policy: str
    input_n: int
    retained_n: int
    retained_ids: np.ndarray
    independent_unit_n: int | None = None
    unit_summary: pd.DataFrame = field(default_factory=pd.DataFrame)

    @property
    def excluded_n(self) -> int:
        return self.input_n - self.retained_n

    def __repr__(self) -> str:
        return (
            f"SampleAccounting(policy={self.policy!r}, input_n={self.input_n}, "
            f"retained_n={self.retained_n}, excluded_n={self.excluded_n})"
        )


def unit_accounting(
    cluster_ids: np.ndarray | None,
    input_n: int,
    retained_ids: np.ndarray,
    effective_ids: np.ndarray | None = None,
) -> tuple[int | None, pd.DataFrame]:
    """Summarize cluster counts across input, retained, and effective rows."""
    if cluster_ids is None:
        return None, pd.DataFrame()
    validate_cluster_labels(cluster_ids, input_n, "cluster")
    ret_set = set(int(i) for i in np.unique(retained_ids))
    eff_arr = retained_ids if effective_ids is None else effective_ids
    eff_set = set(int(i) for i in np.unique(eff_arr))

    units = list(pd.unique(pd.Series(cluster_ids)))
    rows = []
    for unit in units:
        idx = np.flatnonzero(cluster_ids == unit)
        n_rows = int(idx.size)
        n_ret = sum(1 for i in idx if int(i) in ret_set)
        n_eff = sum(1 for i in idx if int(i) in eff_set)
        rows.append(
            {
                "cluster_id": unit,
                "n_rows": n_rows,
                "retained_rows": n_ret,
                "effective_rows": n_eff,
            }
        )
    df = pd.DataFrame(rows)
    return int(np.sum(df["retained_rows"] > 0)), df


def measurement_sample_ledger(
    model: MeasurementModel,
    input_data: pd.DataFrame,
    retained_ids: np.ndarray,
    scores: pd.DataFrame | None = None,
    policy: str = "partial",
    cluster_ids: np.ndarray | None = None,
    eligibility: Mapping[str, pd.Series] | None = None,
) -> SampleAccounting:
    """Build row-level and construct-level measurement accounting tables."""
    input_n = len(input_data)
    ret_ids = np.asarray(retained_ids, dtype=int)
    retained = np.zeros(input_n, dtype=bool)
    retained[ret_ids] = True
    row_names = [str(idx) for idx in input_data.index]
    elig = eligibility or {}

    construct_names = model.all_construct_names
    score_mat = np.full((input_n, len(construct_names)), np.nan, dtype=float)
    if scores is not None and len(scores) == len(ret_ids):
        for j, name in enumerate(construct_names):
            if name in scores.columns:
                score_mat[ret_ids, j] = scores[name].to_numpy(dtype=float, na_value=np.nan)

    row_frames: list[pd.DataFrame] = []
    summaries: list[dict[str, Any]] = []
    for j, name in enumerate(construct_names):
        indicators = list(model.construct_indicators(name))
        total_n = len(indicators)
        obs_n = input_data.loc[:, indicators].notna().sum(axis=1).to_numpy(dtype=int, copy=True)

        status = np.where(
            ~retained,
            "excluded",
            np.where(obs_n == 0, "prior_only", np.where(obs_n < total_n, "partial", "complete")),
        ).astype(object)
        finite_score = np.isfinite(score_mat[:, j])
        reason = np.where(
            ~retained,
            "missing_indicator",
            np.where(
                status == "prior_only",
                "missing_indicator",
                np.where(status == "partial", "partial_indicator_observation", ""),
            ),
        ).astype(object)

        nonfinite_ret = retained & ~finite_score
        if np.any(nonfinite_ret):
            reason[nonfinite_ret] = [
                f"{r};nonfinite_score" if r else "nonfinite_score"
                for r in reason[nonfinite_ret]
            ]

        gate = elig.get(name)
        if gate is not None:
            gate_arr = gate.to_numpy()
            is_na = pd.isna(gate_arr)
            is_false = np.array([False if pd.isna(v) else (not bool(v)) for v in gate_arr])
            skipped = retained & is_false
            unknown = retained & is_na
            status[skipped] = "skipped"
            reason[skipped] = "skipped_by_design"
            status[unknown] = "gate_unknown"
            reason[unknown] = "gate_unknown"
            obs_n[skipped | unknown] = 0

        row_frames.append(
            pd.DataFrame(
                {
                    "stage": "measurement",
                    "target": name,
                    "row_id": np.arange(input_n, dtype=int),
                    "row_name": row_names,
                    "unit_id": (
                        [None] * input_n
                        if cluster_ids is None
                        else [str(u) for u in cluster_ids]
                    ),
                    "indicators_observed": obs_n,
                    "indicators_total": total_n,
                    "observed_fraction": obs_n / total_n if total_n else 0.0,
                    "status": status,
                    "retained": retained,
                    "score_finite": finite_score,
                    "reason": reason,
                }
            )
        )
        summaries.append(
            {
                "stage": "measurement",
                "target": name,
                "n_total": input_n,
                "n_retained": int(np.sum(retained)),
                "n_effective": int(np.sum(retained & np.isin(status, ["complete", "partial"]))),
                "n_score_finite": int(np.sum(retained & finite_score)),
                "n_complete": int(np.sum(retained & (status == "complete"))),
                "n_partial": int(np.sum(retained & (status == "partial"))),
                "n_prior_only": int(np.sum(retained & (status == "prior_only"))),
                "n_skipped": int(np.sum(retained & (status == "skipped"))),
                "n_gate_unknown": int(np.sum(retained & (status == "gate_unknown"))),
                "independent_unit_n": (
                    None if cluster_ids is None else cluster_unit_n(cluster_ids[retained])
                ),
                "n_excluded": int(np.sum(~retained)),
            }
        )

    indep_n, unit_df = unit_accounting(cluster_ids, input_n, ret_ids, ret_ids)
    return SampleAccounting(
        summary=pd.DataFrame(summaries),
        rows=pd.concat(row_frames, ignore_index=True) if row_frames else pd.DataFrame(),
        policy=policy,
        input_n=input_n,
        retained_n=int(np.sum(retained)),
        retained_ids=ret_ids,
        independent_unit_n=indep_n,
        unit_summary=unit_df,
    )


def sample_accounting(obj: Any) -> SampleAccounting:
    """Return the ``SampleAccounting`` record from a fitted cssem object."""
    if hasattr(obj, "sample_ledger") and isinstance(obj.sample_ledger, SampleAccounting):
        return obj.sample_ledger
    if hasattr(obj, "sample_accounting") and callable(obj.sample_accounting):
        return obj.sample_accounting()
    raise TypeError(f"Unsupported object for sample_accounting(): {type(obj).__name__}.")


@dataclass
class ProvenanceRecord:
    """Lightweight reproducibility record attached to fitted objects."""

    stage: str
    created_at: str
    package_version: str
    python_version: str
    settings: dict[str, Any] = field(default_factory=dict)
    input_summary: dict[str, Any] = field(default_factory=dict)
    parents: dict[str, ProvenanceRecord] = field(default_factory=dict)
    packages: Sequence[str] = field(default_factory=tuple)


def make_provenance(
    stage: str,
    settings: Mapping[str, Any],
    input_data: pd.DataFrame | None = None,
    retained_n: int | None = None,
    parents: Mapping[str, ProvenanceRecord] | None = None,
    packages: Sequence[str] = ("numpy", "scipy", "pandas"),
) -> ProvenanceRecord:
    """Create a reproducibility record without storing raw respondent data."""
    summary: dict[str, Any] = {}
    if input_data is not None:
        summary = {
            "n_rows": int(len(input_data)),
            "n_cols": int(input_data.shape[1]),
            "retained_n": int(len(input_data) if retained_n is None else retained_n),
            "columns": list(input_data.columns),
        }
    return ProvenanceRecord(
        stage=stage,
        created_at=datetime.now(UTC).isoformat(),
        package_version=__version__,
        python_version=platform.python_version(),
        settings=dict(settings),
        input_summary=summary,
        parents=dict(parents) if parents else {},
        packages=tuple(packages),
    )


def cssem_provenance(obj: Any) -> ProvenanceRecord:
    """Extract the ``ProvenanceRecord`` attached to a fitted cssem object."""
    if isinstance(obj, ProvenanceRecord):
        return obj
    rec = getattr(obj, "provenance_record", None)
    if isinstance(rec, ProvenanceRecord):
        return rec
    raise TypeError(f"Object of type {type(obj).__name__} has no provenance record.")
