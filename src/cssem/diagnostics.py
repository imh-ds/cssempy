"""Measurement diagnostics, parameters, IRC, and numerical diagnostics.

Mirrors upstream `R/measurement.R`, `R/measurement-assessment.R`, and
`R/numerical-diagnostics.R` (commit 8e44457).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from cssem.encoder import (
    ConstructEncoder,
    ContinuousItemEncoder,
    OrdinalItemEncoder,
    as_numeric_values,
    ordinal_probability,
    prepare_item,
)
from cssem.missing_data import ProvenanceRecord, make_provenance
from cssem.model import MeasurementModel

_NUMERICAL_COLUMNS = [
    "component",
    "construct",
    "item",
    "outcome",
    "predictor",
    "scale",
    "n",
    "iterations",
    "objective_initial",
    "objective_final",
    "objective_change",
    "optimizer_status",
    "rank",
    "condition_number",
    "corrected_condition_number",
    "singular",
    "converged",
    "correction_shrink",
    "correction_strength",
    "reliability_floor_applied",
    "stable",
    "message",
]


@dataclass
class MeasurementAssessment:
    """Scale-aware reliability, convergent, discriminant, and collinearity report."""

    constructs: pd.DataFrame
    validity: pd.DataFrame
    item_score_correlations: pd.DataFrame
    collinearity: pd.DataFrame
    methodology: dict[str, str]
    provenance_record: ProvenanceRecord | None = None

    def summary(self) -> MeasurementAssessment:
        return self

    def __repr__(self) -> str:
        return f"CS-SEM measurement assessment: {len(self.constructs)} construct(s)"


def _require_retained_data(fit: Any, op: str) -> pd.DataFrame:
    data = getattr(fit, "data", None)
    if not isinstance(data, pd.DataFrame):
        raise ValueError(f"{op}() requires the original item rows; fit with retain_data=True.")
    return data


def _measurement_item_values(fit: Any, construct: str, item: str) -> tuple[np.ndarray, str]:
    enc: ConstructEncoder = fit.full_encoders[construct]
    data = fit.data
    if enc.type == "manifest":
        vals = as_numeric_values(data[item], "manifest")
        if enc.keys[0] < 0:
            vals = -vals
        return vals, "manifest"
    j = enc.indicators.index(item)
    sc = enc.scales[j]
    key = enc.keys[j]
    if sc == "ordinal":
        vals, _ = prepare_item(data[item], sc, key, enc.levels[j])
    else:
        vals = as_numeric_values(data[item], sc) * (-1.0 if key < 0 else 1.0)
    return vals, sc


def _spearman_safe(x: np.ndarray, y: np.ndarray) -> float:
    keep = np.isfinite(x) & np.isfinite(y)
    if int(np.sum(keep)) < 3:
        return float("nan")
    xk, yk = x[keep], y[keep]
    if np.unique(xk).size < 2 or np.unique(yk).size < 2:
        return float("nan")
    stat = spearmanr(xk, yk).statistic
    return float(stat) if np.isfinite(stat) else float("nan")


def _abs_pairwise_spearman(vectors: Sequence[np.ndarray]) -> float:
    if len(vectors) < 2:
        return float("nan")
    vals = []
    for i in range(len(vectors) - 1):
        for j in range(i + 1, len(vectors)):
            c = _spearman_safe(vectors[i], vectors[j])
            if np.isfinite(c):
                vals.append(abs(c))
    return float(np.mean(vals)) if vals else float("nan")


def measurement_assessment(fit: Any, construct: str | None = None) -> MeasurementAssessment:
    """Assess EAP reliability, descriptive convergent R2, HTMT-like ratios, and VIF."""
    data = _require_retained_data(fit, "measurement_assessment")
    all_constructs = list(fit.full_encoders.keys())
    if construct is not None:
        if construct not in all_constructs:
            raise ValueError("construct must name one fitted construct.")
        constructs = [construct]
    else:
        constructs = all_constructs

    item_rows: list[dict[str, Any]] = []
    for cname in constructs:
        enc: ConstructEncoder = fit.full_encoders[cname]
        score = fit.locked_scores[cname].to_numpy(dtype=float, na_value=np.nan)
        for item in enc.indicators:
            vals, sc = _measurement_item_values(fit, cname, item)
            keep = np.isfinite(vals) & np.isfinite(score)
            item_rows.append(
                {
                    "construct": cname,
                    "item": item,
                    "scale": sc,
                    "correlation": _spearman_safe(vals, score),
                    "n": int(np.sum(keep)),
                    "method": "descriptive_spearman_item_score_correlation",
                    "interpretation": (
                        "Descriptive item-to-state association; not a CFA loading or cross-loading."
                    ),
                }
            )
    item_df = pd.DataFrame(item_rows)

    c_rows: list[dict[str, Any]] = []
    for cname in constructs:
        enc = fit.full_encoders[cname]
        own = item_df.loc[item_df["construct"] == cname, "correlation"].to_numpy(dtype=float)
        r2_vals = own[np.isfinite(own)] ** 2
        sd_col = (
            fit.score_posterior_sd[cname].to_numpy(dtype=float, na_value=np.nan)
            if cname in fit.score_posterior_sd.columns
            else np.array([], dtype=float)
        )
        sd_fin = sd_col[np.isfinite(sd_col)]
        med_sd = float(np.median(sd_fin)) if sd_fin.size else float("nan")
        p90_sd = float(np.quantile(sd_fin, 0.9)) if sd_fin.size else float("nan")
        c_rows.append(
            {
                "construct": cname,
                "n_items": len(enc.indicators),
                "scale_family": "; ".join(dict.fromkeys(enc.scales)),
                "eap_reliability": float(fit.reliability.get(cname, np.nan)),
                "stability": float(fit.stability.get(cname, np.nan)),
                "descriptive_convergent_r2": float(np.mean(r2_vals)) if r2_vals.size else float("nan"),
                "ave": float("nan"),
                "ave_reason": (
                    "AVE is not defined: this encoder does not estimate CFA loadings or communalities."
                ),
                "posterior_sd_median": med_sd,
                "posterior_sd_p90": p90_sd,
                "posterior_information": (
                    1.0 / (med_sd**2 + 1e-12) if np.isfinite(med_sd) else float("nan")
                ),
            }
        )
    construct_df = pd.DataFrame(c_rows)

    val_rows: list[dict[str, Any]] = []
    for i in range(len(constructs) - 1):
        for j in range(i + 1, len(constructs)):
            a, b = constructs[i], constructs[j]
            a_vecs = [_measurement_item_values(fit, a, it)[0] for it in fit.full_encoders[a].indicators]
            b_vecs = [_measurement_item_values(fit, b, it)[0] for it in fit.full_encoders[b].indicators]
            het_vals = [
                abs(_spearman_safe(x, y))
                for x in a_vecs
                for y in b_vecs
                if np.isfinite(_spearman_safe(x, y))
            ]
            het = float(np.mean(het_vals)) if het_vals else float("nan")
            mono_a = _abs_pairwise_spearman(a_vecs)
            mono_b = _abs_pairwise_spearman(b_vecs)
            if np.isfinite(het) and np.isfinite(mono_a) and np.isfinite(mono_b) and mono_a > 0 and mono_b > 0:
                htmt = het / float(np.sqrt(mono_a * mono_b))
            else:
                htmt = float("nan")
            sc_cor = _spearman_safe(
                fit.locked_scores[a].to_numpy(dtype=float, na_value=np.nan),
                fit.locked_scores[b].to_numpy(dtype=float, na_value=np.nan),
            )
            val_rows.append(
                {
                    "construct_a": a,
                    "construct_b": b,
                    "htmt": htmt,
                    "heterotrait_correlation": het,
                    "monotrait_a": mono_a,
                    "monotrait_b": mono_b,
                    "score_correlation": sc_cor,
                    "method": "descriptive_spearman_item_correlations",
                    "defined": bool(np.isfinite(htmt)),
                    "interpretation": "Descriptive diagnostic; not a validated HTMT decision rule.",
                }
            )
    validity_df = pd.DataFrame(val_rows)

    col_rows: list[dict[str, Any]] = []
    for cname in constructs:
        others = [c for c in constructs if c != cname]
        if not others:
            col_rows.append(
                {
                    "construct": cname,
                    "r_squared": float("nan"),
                    "vif": float("nan"),
                    "n": 0,
                    "method": "locked_score_OLS",
                }
            )
            continue
        frame = fit.locked_scores.loc[:, [cname, *others]].dropna()
        n_ok = len(frame)
        if n_ok < 3:
            col_rows.append(
                {
                    "construct": cname,
                    "r_squared": float("nan"),
                    "vif": float("nan"),
                    "n": n_ok,
                    "method": "locked_score_OLS",
                }
            )
            continue
        y = frame[cname].to_numpy(dtype=float)
        x = np.column_stack((np.ones(n_ok), frame.loc[:, others].to_numpy(dtype=float)))
        beta, *_ = np.linalg.lstsq(x, y, rcond=None)
        sse = float(np.sum((y - x @ beta) ** 2))
        sst = float(np.sum((y - np.mean(y)) ** 2))
        r2 = 1.0 - sse / sst if sst > 0 else float("nan")
        vif = 1.0 / (1.0 - r2) if np.isfinite(r2) and r2 < 1.0 else float("inf")
        col_rows.append(
            {
                "construct": cname,
                "r_squared": r2,
                "vif": vif,
                "n": n_ok,
                "method": "locked_score_OLS",
            }
        )
    collinearity_df = pd.DataFrame(col_rows)

    prov = make_provenance(
        stage="measurement_assessment",
        settings={"constructs": constructs},
        input_data=data,
        parents={"fit": fit.provenance_record} if fit.provenance_record is not None else None,
    )
    return MeasurementAssessment(
        constructs=construct_df,
        validity=validity_df,
        item_score_correlations=item_df,
        collinearity=collinearity_df,
        methodology={
            "reliability": "EAP posterior signal/(signal + posterior variance)",
            "convergent": "Mean squared descriptive Spearman correlation between each item and its locked state",
            "htmt": "Descriptive Spearman item-correlation ratio; no threshold verdict is applied",
            "ave": "Unavailable because the CS-SEM encoder does not estimate CFA loadings or communalities",
            "collinearity": "OLS VIF on locked construct states",
        },
        provenance_record=prov,
    )


def measurement_parameters(fit: Any, construct: str | None = None) -> pd.DataFrame:
    """Return fitted item encoder parameters as a tidy DataFrame."""
    targets = [construct] if construct is not None else list(fit.full_encoders.keys())
    rows: list[dict[str, Any]] = []
    for cname in targets:
        if cname not in fit.full_encoders:
            raise ValueError(f"Unknown construct '{cname}'.")
        enc: ConstructEncoder = fit.full_encoders[cname]
        if enc.type == "manifest":
            rows.append(
                {
                    "construct": cname,
                    "item": enc.indicators[0],
                    "scale": "manifest",
                    "parameter": "center",
                    "value": enc.center,
                }
            )
            rows.append(
                {
                    "construct": cname,
                    "item": enc.indicators[0],
                    "scale": "manifest",
                    "parameter": "scale",
                    "value": enc.scale,
                }
            )
            continue
        for ind, item_enc in zip(enc.indicators, enc.encoders, strict=True):
            if isinstance(item_enc, OrdinalItemEncoder):
                rows.append(
                    {
                        "construct": cname,
                        "item": ind,
                        "scale": "ordinal",
                        "parameter": "a",
                        "value": item_enc.a,
                    }
                )
                for idx, tau_val in enumerate(item_enc.tau, start=1):
                    rows.append(
                        {
                            "construct": cname,
                            "item": ind,
                            "scale": "ordinal",
                            "parameter": f"tau_{idx}",
                            "value": float(tau_val),
                        }
                    )
            elif isinstance(item_enc, ContinuousItemEncoder):
                for pname in ("intercept", "slope", "sigma"):
                    rows.append(
                        {
                            "construct": cname,
                            "item": ind,
                            "scale": "continuous",
                            "parameter": pname,
                            "value": float(getattr(item_enc, pname)),
                        }
                    )
    return pd.DataFrame(rows)


def item_response_curve(
    fit: Any,
    construct: str,
    item: str,
    grid: np.ndarray | None = None,
) -> pd.DataFrame:
    """Evaluate expected item response or category probabilities over latent grid."""
    if construct not in fit.full_encoders:
        raise ValueError(f"Unknown construct '{construct}'.")
    enc: ConstructEncoder = fit.full_encoders[construct]
    if enc.type == "manifest" or item not in enc.indicators:
        raise ValueError(f"Item '{item}' is not a fitted indicator of '{construct}'.")
    z = np.linspace(-3.0, 3.0, 61) if grid is None else np.asarray(grid, dtype=float)
    idx = enc.indicators.index(item)
    item_enc = enc.encoders[idx]
    if isinstance(item_enc, ContinuousItemEncoder):
        return pd.DataFrame(
            {"theta": z, "expected": item_enc.intercept + item_enc.slope * z}
        )
    probs = ordinal_probability(item_enc.a, item_enc.tau, z)
    expected = probs @ np.arange(1, item_enc.k + 1, dtype=float)
    data: dict[str, Any] = {"theta": z, "expected": expected}
    for c in range(item_enc.k):
        data[f"p_{c + 1}"] = probs[:, c]
    return pd.DataFrame(data)


def respondent_information(fit: Any, construct: str | None = None) -> pd.DataFrame:
    """Return per-respondent posterior SD and inverse-variance information."""
    cols = [construct] if construct is not None else list(fit.score_posterior_sd.columns)
    rows: list[dict[str, Any]] = []
    for cname in cols:
        if cname not in fit.score_posterior_sd.columns:
            raise ValueError(f"Unknown construct '{cname}'.")
        sd = fit.score_posterior_sd[cname].to_numpy(dtype=float, na_value=np.nan)
        for i, val in enumerate(sd):
            rows.append(
                {
                    "row_id": i,
                    "construct": cname,
                    "posterior_sd": float(val),
                    "information": 1.0 / (float(val) ** 2 + 1e-12) if np.isfinite(val) else float("nan"),
                }
            )
    return pd.DataFrame(rows)


def residual_diagnostics(fit: Any) -> pd.DataFrame:
    """Return item-pair residual dependence diagnostics from ``fit_states``."""
    return fit.residual_dependence.copy()


def measurement_numerical_diagnostics(
    encoders: dict[str, ConstructEncoder],
    model: MeasurementModel,
    n: int | None = None,
) -> pd.DataFrame:
    """Build per-item measurement convergence and conditioning diagnostics."""
    rows: list[dict[str, Any]] = []
    for cname, enc in encoders.items():
        spec = model.constructs[cname]
        if enc.type == "manifest":
            row = {col: None for col in _NUMERICAL_COLUMNS}
            row.update(
                {
                    "component": "measurement",
                    "construct": cname,
                    "item": enc.indicators[0],
                    "scale": "manifest",
                    "iterations": 0,
                    "optimizer_status": "not_applicable",
                    "message": "Manifest passthrough has no iterative measurement optimizer.",
                }
            )
            rows.append(row)
            continue
        trace = enc.objective_trace
        initial = float(trace[0]) if trace else float("nan")
        final = float(trace[-1]) if trace else float("nan")
        change = final - initial if np.isfinite(initial) and np.isfinite(final) else float("nan")
        design = np.column_stack((np.ones(len(enc.nodes)), enc.nodes))
        rank = int(np.linalg.matrix_rank(design))
        cond = float(np.linalg.cond(design))
        singular = rank < min(design.shape)
        for j, ind in enumerate(enc.indicators):
            status = enc.optimizer_status[j] if j < len(enc.optimizer_status) else {}
            status_txt = (
                f"{status.get('method', 'unknown')} convergence={status.get('convergence', 'NA')}"
                if status
                else "unavailable"
            )
            row = {col: None for col in _NUMERICAL_COLUMNS}
            row.update(
                {
                    "component": "measurement",
                    "construct": cname,
                    "item": ind,
                    "scale": spec.scales[j],
                    "n": n,
                    "iterations": int(enc.iterations),
                    "objective_initial": initial,
                    "objective_final": final,
                    "objective_change": change,
                    "optimizer_status": status_txt,
                    "rank": rank,
                    "condition_number": cond,
                    "singular": singular,
                    "converged": bool(enc.converged),
                    "message": (
                        ""
                        if enc.converged
                        else "Increase iterations or inspect preflight support and objective trace."
                    ),
                }
            )
            rows.append(row)
    return pd.DataFrame(rows, columns=_NUMERICAL_COLUMNS)


def numerical_diagnostics(fit: Any, association: Any | None = None) -> pd.DataFrame:
    """Return combined measurement (and optional structural EIV) diagnostics."""
    meas = fit.numerical_diagnostics.copy()
    if association is not None and getattr(association, "numerical_diagnostics", None) is not None:
        return pd.concat([meas, association.numerical_diagnostics], ignore_index=True)
    return meas
