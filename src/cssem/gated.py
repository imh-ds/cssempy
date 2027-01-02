"""Skip-logic (gated) structural safety rules and population helpers.

Mirrors upstream `R/gated-structure.R` and `.stop_gate_predictors()` in
`R/model.R` (commit 8e44457).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from cssem.model import MeasurementModel, gate_columns
from cssem.structure_spec import StructureSpec, predictor_constructs


def stop_gate_predictors(model: MeasurementModel, structure: StructureSpec) -> None:
    """Reject predictors built from a gated construct's own gate column."""
    gated = set(model.gated_names)
    if not gated:
        return
    for outcome, preds in structure.effects.items():
        pred_cons = {c for p in preds for c in predictor_constructs(p)}
        involved = ({outcome} | pred_cons) & gated
        for nm in sorted(involved):
            gate_expr = model.constructs[nm].gate
            if gate_expr is None:
                continue
            gcols = set(gate_columns(gate_expr))
            for pred in sorted(pred_cons - {nm}):
                if pred not in model.constructs:
                    continue
                overlap = sorted(set(model.constructs[pred].indicators) & gcols)
                if overlap:
                    raise ValueError(
                        f"'{pred}' predicts '{outcome}' in an equation restricted to the gate of "
                        f"'{nm}' ({gate_expr}), but '{pred}' is built from the gate column "
                        f"{', '.join(repr(c) for c in overlap)}. Remove it from this equation."
                    )


def refuse_gated_causal(model: MeasurementModel, constructs: Sequence[str], caller: str) -> None:
    """Refuse causal estimands involving gated() constructs."""
    gated = [c for c in dict.fromkeys(constructs) if c in model.constructs and model.constructs[c].gate is not None]
    if gated:
        gates = " / ".join(
            dict.fromkeys(str(model.constructs[c].gate) for c in gated)
        )
        raise ValueError(
            f"{caller}() does not support gated() constructs: {', '.join(repr(c) for c in gated)} "
            f"was asked only of respondents with {gates}. Use associate() or indirect_effect() "
            "for the conditional association."
        )


def structure_paths(structure: StructureSpec, x: str, y: str) -> list[list[str]]:
    """Find all directed paths from ``x`` to ``y`` through declared structural edges."""
    children: dict[str, list[str]] = {}
    for outcome, preds in structure.effects.items():
        for pred in preds:
            for p in predictor_constructs(pred):
                children.setdefault(p, [])
                if outcome not in children[p]:
                    children[p].append(outcome)

    paths: list[list[str]] = []

    def _dfs(node: str, trail: list[str]) -> None:
        for nxt in children.get(node, []):
            if nxt in trail:
                continue
            nxt_trail = [*trail, nxt]
            if nxt == y:
                paths.append(nxt_trail)
            else:
                _dfs(nxt, nxt_trail)

    _dfs(x, [x])
    return paths


def path_population(
    assoc: object,
    x: str,
    y: str,
    caller: str,
) -> tuple[str, np.ndarray, list[str]]:
    """Verify every equation on directed paths from ``x`` to ``y`` shares one population."""
    paths = structure_paths(assoc.structure, x, y)  # type: ignore[attr-defined]
    outcomes = list(
        dict.fromkeys(
            [*(node for path in paths for node in path[1:]), y]
        )
    )
    outcomes = [o for o in outcomes if o in assoc.full_models]  # type: ignore[attr-defined]
    if not outcomes:
        outcomes = [y]
    pops = [assoc.equation_population.get(o, "all") for o in outcomes]  # type: ignore[attr-defined]
    if len(set(pops)) > 1:
        detail = ", ".join(f"'{o}' ({p})" for o, p in zip(outcomes, pops, strict=True))
        raise ValueError(
            f"{caller}() cannot combine equations fitted on different respondents: {detail}. "
            "Indirect effects are available only when every equation on the path shares one population."
        )
    rows = np.ones(len(assoc.scores), dtype=bool)  # type: ignore[attr-defined]
    for o in outcomes:
        rows &= assoc.equation_rows[o]  # type: ignore[attr-defined]
    return pops[0], rows, outcomes
