"""Plot data extraction (core) and optional matplotlib renderers (`cssem[plot]`).

Mirrors upstream `R/visualization.R` (commit 8e44457). `plot_data()` never
imports matplotlib, keeping the core package install lightweight.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from cssem.effects import IndirectEffectResult
from cssem.fit import FitStatesResult
from cssem.structure import AssociationResult, effect_ledger, predict_shape_model
from cssem.structure_spec import predictor_constructs


def plot_data(
    obj: Any,
    outcome: str | None = None,
    predictor: str | None = None,
    grid_n: int = 50,
) -> pd.DataFrame:
    """Extract tidy plot-ready DataFrame from a fitted cssem object (no matplotlib required)."""
    if isinstance(obj, FitStatesResult):
        rows = []
        for cname, rel in obj.reliability.items():
            rows.append(
                {
                    "construct": cname,
                    "reliability": float(rel) if rel is not None else float("nan"),
                    "stability": float(obj.stability.get(cname, np.nan)),
                }
            )
        return pd.DataFrame(rows)

    if isinstance(obj, IndirectEffectResult):
        return obj.table.copy()

    if isinstance(obj, AssociationResult):
        if outcome is not None and predictor is not None:
            if outcome not in obj.full_models:
                raise ValueError(f"Unknown outcome '{outcome}'.")
            model = obj.full_models[outcome]
            if predictor not in model.shapes:
                raise ValueError(f"Unknown predictor '{predictor}' for outcome '{outcome}'.")
            sc = obj.scores.loc[obj.equation_rows[outcome]].reset_index(drop=True)
            x_vals = sc[predictor].to_numpy(dtype=float)
            grid = np.linspace(np.quantile(x_vals, 0.05), np.quantile(x_vals, 0.95), grid_n)
            cons = list(dict.fromkeys(c for p in model.shapes for c in predictor_constructs(p)))
            nd = pd.DataFrame({c: np.full(grid.size, float(sc[c].mean())) for c in cons})
            nd[predictor] = grid
            yhat = predict_shape_model(model, nd, "expected")
            return pd.DataFrame({"outcome": outcome, "predictor": predictor, "x": grid, "fitted": yhat})
        return effect_ledger(obj)

    if isinstance(obj, pd.DataFrame):
        return obj.copy()

    raise TypeError(f"plot_data() does not support object of type {type(obj).__name__}.")


def _require_matplotlib() -> Any:
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError(
            "matplotlib is required for plotting; install with `pip install 'cssem[plot]'`."
        ) from exc
    return plt


def plot(
    obj: Any,
    outcome: str | None = None,
    predictor: str | None = None,
    ax: Any | None = None,
    **kwargs: Any,
) -> Any:
    """Render a publication-clean matplotlib plot for a fitted cssem object."""
    plt = _require_matplotlib()
    df = plot_data(obj, outcome=outcome, predictor=predictor)
    if ax is None:
        _, ax = plt.subplots(figsize=kwargs.pop("figsize", (6.5, 4.0)))

    if isinstance(obj, FitStatesResult):
        ax.barh(df["construct"], df["reliability"], color="#2a78d6")
        ax.set_xlim(0.0, 1.0)
        ax.set_xlabel("EAP Reliability")
        ax.set_title("Construct Reliability")
    elif isinstance(obj, IndirectEffectResult):
        ax.errorbar(
            df["estimate"],
            np.arange(len(df)),
            xerr=[df["estimate"] - df["ci_low"], df["ci_high"] - df["estimate"]],
            fmt="o",
            color="#2a78d6",
            capsize=4,
        )
        ax.axvline(0.0, color="#666666", linestyle="--", linewidth=1.0)
        ax.set_yticks(np.arange(len(df)))
        ax.set_yticklabels(df["effect"])
        ax.set_xlabel(f"Effect ({obj.x} → {obj.y})")
        ax.set_title("Indirect Effect Decomposition")
    elif isinstance(obj, AssociationResult) and outcome is not None and predictor is not None:
        ax.plot(df["x"], df["fitted"], color="#2a78d6", linewidth=2.0)
        ax.set_xlabel(predictor)
        ax.set_ylabel(outcome)
        ax.set_title(f"{outcome} vs {predictor}")
    elif isinstance(obj, AssociationResult):
        labels = [f"{r.outcome} ~ {r.predictor}" for r in df.itertuples()]
        vals = df["corrected_estimate"].where(df["corrected_estimate"].notna(), df["naive_estimate"])
        ax.barh(labels, vals, color="#1baf7a")
        ax.axvline(0.0, color="#666666", linestyle="--", linewidth=1.0)
        ax.set_xlabel("Estimate")
        ax.set_title("Structural Effects")
    else:
        raise TypeError(f"plot() does not support object of type {type(obj).__name__}.")
    return ax
