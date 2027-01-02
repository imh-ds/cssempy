"""Structural model declarations and string-formula parser for cssem.

Mirrors upstream `R/structure.R` declarations (commit 8e44457). Because Python
has no unevaluated formula AST, formulas are passed as strings such as
``"B ~ linear(A) + auto_monotone(C) + A:C"``.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

ALLOWED_SHAPES = frozenset(
    {
        "auto",
        "linear",
        "auto_monotone",
        "monotone_increasing",
        "monotone_decreasing",
        "smooth",
    }
)
SHAPE_SPECIALS = ALLOWED_SHAPES - {"auto"}

_SHAPE_CALL_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_.]*)\s*\(\s*(.+?)\s*\)$")
_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.]*$")


def is_interaction(predictor: str) -> bool:
    """Return True if ``predictor`` is a product interaction term like ``'A:B'``."""
    return ":" in predictor


def interaction_terms(predictor: str) -> tuple[str, ...]:
    """Split an interaction term like ``'A:B'`` into its constituent construct names."""
    return tuple(part.strip() for part in predictor.split(":"))


def predictor_constructs(predictor: str) -> tuple[str, ...]:
    """Return constituent constructs referenced by a main or interaction predictor."""
    return interaction_terms(predictor) if is_interaction(predictor) else (predictor,)


def raw_outcome_hint(outcome: str, coding: str) -> str:
    """Helpful hint for standardized categorical outcome errors."""
    return (
        f"A categorical outcome must be a single observed column, {coding}, declared as "
        f'{outcome} = manifest("<column>", standardize=False) in specify_measurement(). '
        "manifest() standardizes by default."
    )


@dataclass(frozen=True)
class StructuralOutcome:
    """Declared structural response family and link."""

    family: str = "gaussian"
    link: str = "identity"
    levels: tuple[int | float, ...] | None = None

    def __repr__(self) -> str:
        lev = f", levels={list(self.levels)}" if self.levels is not None else ""
        return f"StructuralOutcome(family={self.family!r}, link={self.link!r}{lev})"


def structural_outcome(
    family: str = "gaussian",
    link: str | None = None,
    levels: Sequence[int | float] | None = None,
) -> StructuralOutcome:
    """Declare a structural response family (``gaussian``, ``binomial``, or ``ordinal``)."""
    if family not in ("gaussian", "binomial", "ordinal"):
        raise ValueError("family must be one of 'gaussian', 'binomial', or 'ordinal'.")
    expected_link = "identity" if family == "gaussian" else "logit"
    if link is None:
        link = expected_link
    if link != expected_link:
        raise ValueError(f"family '{family}' only supports link '{expected_link}'.")

    norm_levels: tuple[int | float, ...] | None = None
    if family == "gaussian":
        if levels is not None:
            raise ValueError("Gaussian structural outcomes cannot declare levels.")
    elif family == "binomial":
        vals = [0.0, 1.0] if levels is None else [float(v) for v in levels]
        if len(vals) != 2 or not all(np.isfinite(vals)) or vals != [0.0, 1.0]:
            raise ValueError("Binomial structural levels must be exactly [0, 1].")
        norm_levels = (0, 1)
    else:
        if levels is not None:
            raw = [float(v) for v in levels]
            if (
                len(raw) < 2
                or any(not np.isfinite(v) or v != round(v) for v in raw)
                or len(set(raw)) != len(raw)
                or raw != sorted(raw)
            ):
                raise ValueError(
                    "Ordinal structural levels must be at least two increasing integer values."
                )
            norm_levels = tuple(int(round(v)) for v in raw)
    return StructuralOutcome(family=family, link=link, levels=norm_levels)


def binary_outcome(levels: Sequence[int | float] = (0, 1)) -> StructuralOutcome:
    """Declare a binary logistic-regression structural outcome."""
    return structural_outcome("binomial", levels=levels)


def ordinal_outcome(levels: Sequence[int | float] | None = None) -> StructuralOutcome:
    """Declare a proportional-odds cumulative-logit structural outcome."""
    return structural_outcome("ordinal", levels=levels)


def normalize_structural_outcome(value: StructuralOutcome | str | Mapping[str, Any] | None) -> StructuralOutcome:
    """Coerce a family declaration into a validated ``StructuralOutcome``."""
    if value is None:
        return structural_outcome("gaussian")
    if isinstance(value, StructuralOutcome):
        return value
    if isinstance(value, str):
        return structural_outcome(value)
    if isinstance(value, Mapping):
        return structural_outcome(
            family=str(value.get("family", "gaussian")),
            link=value.get("link"),
            levels=value.get("levels"),
        )
    raise ValueError(
        "Each structural family must be a structural_outcome() declaration or a supported family name."
    )


@dataclass(frozen=True)
class StructureSpec:
    """Validated associational structural specification."""

    effects: dict[str, dict[str, str]]  # outcome -> {predictor: shape_policy}
    order: tuple[str, ...] | None = None
    response_families: dict[str, StructuralOutcome] = field(default_factory=dict)
    status: str = "associational"

    @property
    def outcomes(self) -> list[str]:
        return list(self.effects.keys())

    @property
    def referenced_constructs(self) -> list[str]:
        seen: list[str] = []
        for out, preds in self.effects.items():
            if out not in seen:
                seen.append(out)
            for pred in preds:
                for c in predictor_constructs(pred):
                    if c not in seen:
                        seen.append(c)
        return seen

    def __repr__(self) -> str:
        lines = [f"CS-SEM structure ({len(self.effects)} outcome(s), {self.status})"]
        for out, preds in self.effects.items():
            rhs = " + ".join(
                p if is_interaction(p) or s == "auto" else f"{s}({p})"
                for p, s in preds.items()
            )
            fam = self.response_families.get(out, StructuralOutcome())
            fam_tag = "" if fam.family == "gaussian" else f" [{fam.family}]"
            lines.append(f"  {out} ~ {rhs}{fam_tag}")
        return "\n".join(lines)


def _parse_formula_string(formula: str) -> tuple[str, dict[str, str]]:
    if not isinstance(formula, str) or "~" not in formula:
        raise ValueError(
            "Every structural declaration must be a two-sided formula string, "
            "e.g. 'Outcome ~ predictor1 + predictor2'."
        )
    parts = formula.split("~")
    if len(parts) != 2:
        raise ValueError(
            "Every structural declaration must be a two-sided formula string, "
            "e.g. 'Outcome ~ predictor1 + predictor2'."
        )
    lhs = parts[0].strip()
    rhs = parts[1].strip()
    if not lhs or not _NAME_RE.match(lhs):
        raise ValueError(f"Invalid outcome name in structural formula: {formula!r}.")
    if not rhs:
        raise ValueError("Every structural formula needs at least one predictor.")

    effects: dict[str, str] = {}
    for raw_term in rhs.split("+"):
        term = raw_term.strip()
        if not term:
            continue
        match = _SHAPE_CALL_RE.match(term)
        if match:
            wrapper, inner = match.group(1), match.group(2).strip()
            if wrapper not in SHAPE_SPECIALS:
                raise ValueError(
                    f"Unknown shape wrapper '{wrapper}()' in structural formula {formula!r}. "
                    f"Allowed: {', '.join(sorted(SHAPE_SPECIALS))}."
                )
            if ":" in inner:
                raise ValueError("Shape wrappers cannot be applied to interaction terms.")
            if not _NAME_RE.match(inner):
                raise ValueError(f"Invalid predictor name '{inner}' inside {wrapper}().")
            predictor, shape = inner, wrapper
        elif ":" in term:
            sub = [t.strip() for t in term.split(":")]
            if len(sub) != 2 or any(not _NAME_RE.match(t) for t in sub):
                raise ValueError(
                    f"Interaction term '{term}' must combine exactly two construct names (e.g. 'A:B')."
                )
            predictor, shape = f"{sub[0]}:{sub[1]}", "auto"
        else:
            if not _NAME_RE.match(term):
                raise ValueError(f"Invalid predictor term '{term}' in formula {formula!r}.")
            predictor, shape = term, "auto"

        if predictor in effects:
            raise ValueError(f"Duplicate predictor '{predictor}' in equation for '{lhs}'.")
        effects[predictor] = shape

    if not effects:
        raise ValueError("Every structural formula needs at least one predictor.")
    if lhs in predictor_constructs_from_map(effects):
        raise ValueError("An outcome cannot be its own predictor.")
    return lhs, effects


def predictor_constructs_from_map(effects: Mapping[str, str]) -> set[str]:
    out: set[str] = set()
    for pred in effects:
        out.update(predictor_constructs(pred))
    return out


def specify_structure(
    *formulas: str,
    order: Sequence[str] | None = None,
    families: Mapping[str, StructuralOutcome | str | Mapping[str, Any]] | None = None,
) -> StructureSpec:
    """Declare an associational CS-SEM structural model using string formulas.

    Example
    -------
    >>> specify_structure(
    ...     "B ~ linear(A) + linear(C) + A:C",
    ...     order=["A", "C", "B"],
    ... )
    """
    if not formulas:
        raise ValueError("Supply one or more two-sided structural formula strings.")

    effects: dict[str, dict[str, str]] = {}
    for formula in formulas:
        outcome, eff = _parse_formula_string(formula)
        if outcome in effects:
            raise ValueError(f"Duplicate structural formula for outcome '{outcome}'.")
        effects[outcome] = eff

    norm_order: tuple[str, ...] | None = None
    if order is not None:
        order_list = list(order)
        if any(not isinstance(x, str) or not x for x in order_list) or len(set(order_list)) != len(order_list):
            raise ValueError("order must contain unique, non-empty construct names.")
        norm_order = tuple(order_list)

    response_families: dict[str, StructuralOutcome] = {
        out: structural_outcome("gaussian") for out in effects
    }
    if families is not None:
        if not isinstance(families, Mapping):
            raise ValueError("families must be a mapping keyed by structural outcome names.")
        unknown = [k for k in families if k not in effects]
        if unknown:
            raise ValueError(
                f"families names must match declared outcomes (unknown: {', '.join(unknown)})."
            )
        for out, fam in families.items():
            response_families[out] = normalize_structural_outcome(fam)

    return StructureSpec(
        effects=effects,
        order=norm_order,
        response_families=response_families,
        status="associational",
    )


def resolve_temporal_order(
    structure: StructureSpec,
    universe: Sequence[str],
) -> list[str]:
    """Validate and resolve a topological construct order matching the DAG."""
    node_set = set(universe)
    if structure.order is not None:
        order = [n for n in structure.order if n in node_set]
        if set(order) != node_set:
            raise ValueError(
                "Temporal shadows require an explicit order containing every locked construct "
                "when the declared graph is cyclic or incomplete."
            )
        pos = {name: i for i, name in enumerate(order)}
        for outcome, preds in structure.effects.items():
            for pred in preds:
                for p in predictor_constructs(pred):
                    if pos[p] >= pos[outcome]:
                        raise ValueError(
                            f"Edge '{p}' -> '{outcome}' violates declared temporal order."
                        )
        return order

    # Kahn topological sort when order is omitted.
    adj: dict[str, set[str]] = {n: set() for n in universe}
    indeg: dict[str, int] = {n: 0 for n in universe}
    for outcome, preds in structure.effects.items():
        if outcome not in adj:
            continue
        for pred in preds:
            for p in predictor_constructs(pred):
                if p in adj and outcome not in adj[p]:
                    adj[p].add(outcome)
                    indeg[outcome] += 1
    queue = [n for n in universe if indeg[n] == 0]
    ordered: list[str] = []
    while queue:
        cur = queue.pop(0)
        ordered.append(cur)
        for nxt in sorted(adj[cur]):
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                queue.append(nxt)
    if len(ordered) != len(node_set):
        raise ValueError(
            "Declared structural graph contains a cycle; remove cycles before fitting."
        )
    return ordered
