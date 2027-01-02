"""Callback-driven simulation study planning and packaged release envelope.

Mirrors upstream `R/study-planning.R`, `R/study-simulation.R`,
`R/study-summary.R`, and `supported_envelope()` (commit 8e44457).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from importlib import resources
from typing import Any

import numpy as np
import pandas as pd

from cssem._rng import child_rng


@dataclass(frozen=True)
class StudySpec:
    """Validated callback-driven simulation study design."""

    scenarios: pd.DataFrame
    sample_sizes: tuple[int, ...]
    generate: Callable[[dict[str, Any], int, int], pd.DataFrame]
    truth: Callable[[dict[str, Any], int], Mapping[str, float]]
    analyze: Callable[[pd.DataFrame, dict[str, Any], int], pd.DataFrame]
    metadata: dict[str, Any]


def study_spec(
    scenarios: pd.DataFrame,
    sample_sizes: Sequence[int],
    generate: Callable[[dict[str, Any], int, int], pd.DataFrame],
    truth: Callable[[dict[str, Any], int], Mapping[str, float]],
    analyze: Callable[[pd.DataFrame, dict[str, Any], int], pd.DataFrame],
    metadata: Mapping[str, Any],
) -> StudySpec:
    """Validate and construct a ``StudySpec`` without invoking any callbacks."""
    if not isinstance(scenarios, pd.DataFrame) or scenarios.empty:
        raise ValueError("scenarios must be a non-empty pandas DataFrame.")
    if "scenario" not in scenarios.columns:
        raise ValueError("scenarios must include a 'scenario' column.")
    ids = scenarios["scenario"].astype(str).tolist()
    if any(not s.strip() for s in ids) or len(set(ids)) != len(ids):
        raise ValueError("scenarios['scenario'] must contain unique non-empty IDs.")

    sizes = tuple(int(s) for s in sample_sizes)
    if not sizes or any(s <= 0 for s in sizes) or len(set(sizes)) != len(sizes):
        raise ValueError("sample_sizes must be a non-empty sequence of distinct positive integers.")
    if not (callable(generate) and callable(truth) and callable(analyze)):
        raise ValueError("generate, truth, and analyze must be callable.")
    meta = dict(metadata)
    for req in ("description", "analysis_scope"):
        val = meta.get(req)
        if not isinstance(val, str) or not val.strip():
            raise ValueError(f"metadata['{req}'] must be a non-empty string.")
    return StudySpec(
        scenarios=scenarios.copy().reset_index(drop=True),
        sample_sizes=sizes,
        generate=generate,
        truth=truth,
        analyze=analyze,
        metadata=meta,
    )


def simulate_study(
    spec: StudySpec,
    reps: int = 10,
    seed: int = 1,
) -> pd.DataFrame:
    """Execute a ``StudySpec`` across all scenarios, sample sizes, and replications."""
    if reps < 1:
        raise ValueError("reps must be a positive integer.")
    rows: list[pd.DataFrame] = []
    run_idx = 0
    for _, s_row in spec.scenarios.iterrows():
        scen = s_row.to_dict()
        scen_id = str(scen["scenario"])
        for n in spec.sample_sizes:
            target = dict(spec.truth(scen, int(n)))
            for rep in range(1, int(reps) + 1):
                run_idx += 1
                rep_seed = int(child_rng(seed, run_idx).integers(1, 2_000_000_000))
                data = spec.generate(scen, int(n), rep_seed)
                est_df = spec.analyze(data, scen, rep_seed).copy()
                est_df["scenario"] = scen_id
                est_df["n"] = int(n)
                est_df["rep"] = rep
                if "estimand" in est_df.columns:
                    est_df["truth"] = est_df["estimand"].map(target)
                rows.append(est_df)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def summarize_study(results: pd.DataFrame) -> pd.DataFrame:
    """Summarize simulation bias, RMSE, and empirical interval coverage per cell."""
    required = {"scenario", "n", "estimand", "estimate", "truth"}
    if not required.issubset(results.columns):
        missing = sorted(required - set(results.columns))
        raise ValueError(f"results is missing required column(s): {', '.join(missing)}.")
    rows: list[dict[str, Any]] = []
    for (scen, n, est_name), grp in results.groupby(["scenario", "n", "estimand"], sort=True):
        est = grp["estimate"].to_numpy(dtype=float)
        tru = grp["truth"].to_numpy(dtype=float)
        ok = np.isfinite(est) & np.isfinite(tru)
        err = est[ok] - tru[ok]
        cov = float("nan")
        if {"ci_low", "ci_high"}.issubset(grp.columns):
            lo = grp["ci_low"].to_numpy(dtype=float)
            hi = grp["ci_high"].to_numpy(dtype=float)
            ok_c = ok & np.isfinite(lo) & np.isfinite(hi)
            if np.any(ok_c):
                cov = float(np.mean((lo[ok_c] <= tru[ok_c]) & (tru[ok_c] <= hi[ok_c])))
        rows.append(
            {
                "scenario": scen,
                "n": int(n),
                "estimand": est_name,
                "reps_ok": int(np.sum(ok)),
                "bias": float(np.mean(err)) if err.size else float("nan"),
                "rmse": float(np.sqrt(np.mean(err**2))) if err.size else float("nan"),
                "coverage": cov,
            }
        )
    return pd.DataFrame(rows)


def supported_envelope() -> pd.DataFrame:
    """Return the released ordinal measurement supported-envelope CSV bundled with cssem."""
    data_file = resources.files("cssem").joinpath("data/supported_envelope.csv")
    with resources.as_file(data_file) as path:
        return pd.read_csv(path)
