"""Constraints, prediction, bootstrap, outer validation, and reporting helpers.

Mirrors core downstream workflows from upstream `R/constraints.R`,
`R/prediction.R`, `R/bootstrap.R`, `R/model-comparison.R`,
`R/outer-validation.R`, `R/evidence-report.R`, and `R/routing.R` (commit 8e44457).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from cssem._rng import child_rng
from cssem.fit import FitStatesResult, score_states
from cssem.structure import (
    AssociationResult,
    associate,
    effect_ledger,
    parameter_table,
    predict_shape_model,
)
from cssem.structure_spec import StructureSpec, is_interaction


@dataclass(frozen=True)
class ConstraintSpec:
    """Linear equality and fixed-value coefficient constraints."""

    equal: tuple[tuple[str, ...], ...] = ()
    fixed: dict[str, float] | None = None

    @property
    def active(self) -> bool:
        return bool(self.equal or self.fixed)


def cssem_constraint(
    equal: Sequence[Sequence[str]] | None = None,
    fixed: Mapping[str, float] | None = None,
) -> ConstraintSpec:
    """Declare linear equality or fixed-value structural path constraints.

    Edges are named ``'Outcome~Predictor'``.
    """
    eq_groups = tuple(tuple(str(e) for e in grp) for grp in (equal or ()))
    for grp in eq_groups:
        if len(grp) < 2 or any("~" not in e for e in grp):
            raise ValueError("Each equality constraint group must list >= 2 'Outcome~Predictor' edges.")
    fix_map = {str(k): float(v) for k, v in (fixed or {}).items()}
    for edge, val in fix_map.items():
        if "~" not in edge or not np.isfinite(val):
            raise ValueError("Fixed constraints must map 'Outcome~Predictor' to finite numbers.")
    return ConstraintSpec(equal=eq_groups, fixed=fix_map or None)


def predict_association(
    assoc: AssociationResult,
    newdata: pd.DataFrame,
    outcome: str | None = None,
    type: str = "expected",
) -> pd.DataFrame:
    """Predict structural outcomes for new raw-item or locked-score records."""
    if not isinstance(assoc, AssociationResult):
        raise ValueError("assoc must be an AssociationResult.")
    if type not in ("expected", "probability", "class"):
        raise ValueError("type must be 'expected', 'probability', or 'class'.")
    outcomes = [outcome] if outcome is not None else list(assoc.full_models.keys())
    for out in outcomes:
        if out not in assoc.full_models:
            raise ValueError(f"Unknown structural outcome '{out}'.")

    # Detect whether newdata already contains locked scores or needs scoring from raw items.
    needed_scores = set(assoc.structure.referenced_constructs)
    if needed_scores.issubset(newdata.columns):
        scores_df = newdata.copy().reset_index(drop=True)
    else:
        scores_df = score_states(assoc.fit, newdata).reset_index(drop=True)

    cols: dict[str, Any] = {}
    for out in outcomes:
        model = assoc.full_models[out]
        req = list(dict.fromkeys(c for p in model.predictor_names for c in (p.split(":") if is_interaction(p) else [p])))
        ok = scores_df.loc[:, req].apply(lambda s: np.isfinite(s)).all(axis=1).to_numpy(dtype=bool)
        if type == "probability" and model.family.family != "gaussian":
            assert model.levels is not None
            probs = np.full((len(scores_df), len(model.levels)), np.nan, dtype=float)
            if np.any(ok):
                probs[ok, :] = predict_shape_model(model, scores_df.iloc[np.flatnonzero(ok)], "probability")
            for idx, cat in enumerate(model.levels):
                cols[f"{out}_p_{cat}"] = probs[:, idx]
        else:
            vals = np.full(len(scores_df), np.nan, dtype=float)
            if np.any(ok):
                vals[ok] = predict_shape_model(model, scores_df.iloc[np.flatnonzero(ok)], type)
            cols[out] = vals
    return pd.DataFrame(cols, index=newdata.index)


def bootstrap_model(
    assoc: AssociationResult,
    reps: int = 200,
    level: float = 0.95,
    seed: int | None = 1,
) -> pd.DataFrame:
    """Pairs bootstrap (or cluster bootstrap) of locked-score structural slopes."""
    if assoc.design_weights is not None:
        raise ValueError("bootstrap_model() does not support survey weights yet.")
    if reps < 1:
        raise ValueError("reps must be a positive integer.")
    if not (0.0 < level < 1.0):
        raise ValueError("level must be strictly between 0 and 1.")

    rng = child_rng(seed, 7001)
    scores = assoc.scores
    n = len(scores)
    clusters = assoc.cluster_rows
    unit_rows: list[np.ndarray] | None = None
    if clusters is not None:
        cs = pd.Series(clusters).astype(str)
        unit_rows = [np.flatnonzero((cs == u).to_numpy()) for u in pd.unique(cs)]

    rows: list[dict[str, Any]] = []
    alpha = (1.0 - level) / 2.0
    for outcome, model in assoc.full_models.items():
        if model.family.family != "gaussian":
            continue
        preds = [p for p, sh in model.shapes.items() if sh in ("linear", "product")]
        if not preds:
            continue
        draws = np.full((reps, len(preds)), np.nan, dtype=float)
        eq_mask = assoc.equation_rows[outcome]
        base_df = scores.loc[eq_mask].reset_index(drop=True)
        n_eq = len(base_df)
        for b in range(reps):
            if unit_rows is None:
                idx = rng.integers(0, n_eq, size=n_eq)
            else:
                chosen = rng.integers(0, len(unit_rows), size=len(unit_rows))
                idx = np.concatenate([unit_rows[c] for c in chosen])
                idx = idx[idx < n_eq]
            sample_df = base_df.iloc[idx]
            from cssem.structure import fit_shape_model

            try:
                m_b = fit_shape_model(sample_df, outcome, model.shapes, family=model.family)
                for j, p in enumerate(preds):
                    draws[b, j] = float(m_b.coefficient[m_b.maps[p][0]])
            except (ValueError, np.linalg.LinAlgError):
                continue
        for j, p in enumerate(preds):
            d = draws[:, j]
            fin = d[np.isfinite(d)]
            point = float(model.coefficient[model.maps[p][0]])
            rows.append(
                {
                    "outcome": outcome,
                    "predictor": p,
                    "estimate": point,
                    "se": float(np.std(fin, ddof=1)) if fin.size > 1 else float("nan"),
                    "ci_low": float(np.quantile(fin, alpha)) if fin.size else float("nan"),
                    "ci_high": float(np.quantile(fin, 1.0 - alpha)) if fin.size else float("nan"),
                    "reps_ok": int(fin.size),
                    "n_total": n,
                }
            )
    return pd.DataFrame(rows)


def compare_models(models: Mapping[str, AssociationResult]) -> pd.DataFrame:
    """Compare cross-validated prediction benchmarks across named associations."""
    rows = []
    for name, assoc in models.items():
        if assoc.benchmarks.empty:
            continue
        sub = assoc.benchmarks.copy()
        sub.insert(0, "model_name", name)
        rows.append(sub)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def validate_outer(
    fit: FitStatesResult,
    structure: StructureSpec,
    seed: int | None = 1,
    structural_repeats: int = 1,
) -> pd.DataFrame:
    """Evaluate held-out outer-fold structural predictions on locked scores."""
    folds = fit.folds
    scores = fit.locked_scores
    rows: list[dict[str, Any]] = []
    for outcome, fam in structure.response_families.items():
        edges = structure.effects[outcome]
        req = list(dict.fromkeys([outcome, *(c for p in edges for c in (p.split(":") if is_interaction(p) else [p]))]))
        ok = scores.loc[:, req].apply(lambda s: np.isfinite(s)).all(axis=1).to_numpy(dtype=bool)
        if not np.any(ok):
            continue
        sc_ok = scores.loc[ok].reset_index(drop=True)
        fl_ok = folds[ok]
        y_true = sc_ok[outcome].to_numpy(dtype=float)
        oof = np.full(len(sc_ok), np.nan, dtype=float)
        from cssem.structure import fit_shape_model

        shapes = {p: ("product" if is_interaction(p) else "linear") for p in edges}
        for k in sorted(int(v) for v in np.unique(fl_ok)):
            tr = fl_ok != k
            te = fl_ok == k
            if not np.any(tr) or not np.any(te):
                continue
            m_k = fit_shape_model(sc_ok.iloc[np.flatnonzero(tr)], outcome, shapes, family=fam)
            oof[te] = predict_shape_model(m_k, sc_ok.iloc[np.flatnonzero(te)], "expected")
        fin = np.isfinite(y_true) & np.isfinite(oof)
        sse = float(np.sum((y_true[fin] - oof[fin]) ** 2))
        sst = float(np.sum((y_true[fin] - np.mean(y_true[fin])) ** 2))
        rows.append(
            {
                "outcome": outcome,
                "family": fam.family,
                "n_eval": int(np.sum(fin)),
                "rmse": float(np.sqrt(np.mean((y_true[fin] - oof[fin]) ** 2))),
                "r_squared": 1.0 - sse / sst if sst > 0 else float("nan"),
                "seed": seed,
                "structural_repeats": structural_repeats,
            }
        )
    return pd.DataFrame(rows)


def effect_card(assoc: AssociationResult, outcome: str, predictor: str) -> dict[str, Any]:
    """Return a compact metadata card for one estimated structural edge."""
    led = effect_ledger(assoc)
    sub = led[(led["outcome"] == outcome) & (led["predictor"] == predictor)]
    if sub.empty:
        raise ValueError(f"Edge '{outcome} ~ {predictor}' not found in association.")
    return sub.iloc[0].to_dict()


def evidence_report(assoc: AssociationResult) -> dict[str, Any]:
    """Bundle ledger, parameters, benchmarks, shadow gaps, and provenance."""
    return {
        "status": "associational",
        "effect_ledger": effect_ledger(assoc),
        "parameter_table": parameter_table(assoc),
        "benchmarks": assoc.benchmarks.copy(),
        "shadow_gaps": assoc.shadow_gaps.copy(),
        "effect_level": assoc.effect_level,
        "missing_policy": assoc.missing_policy,
        "design_note": assoc.design_note,
        "provenance": assoc.provenance_record,
    }


def route(
    fit: FitStatesResult,
    structure: StructureSpec,
    **associate_kwargs: Any,
) -> AssociationResult:
    """Convenience wrapper executing ``associate()`` with explicit associational routing."""
    return associate(fit, structure, **associate_kwargs)
