"""Measurement model declarations for cssem.

Mirrors upstream `R/model.R` and the declaration helpers in `R/higher-order.R`
(commit 8e44457). Gated conditions are supplied as strings (e.g.
``given="used_repair == 1"``) because Python has no unevaluated formula AST.
"""

from __future__ import annotations

import ast
import operator
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from cssem import __version__

_ALLOWED_SCALES = frozenset({"ordinal", "continuous", "manifest"})
_ALLOWED_BIN_OPS = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
}


@dataclass(frozen=True)
class IndicatorSpec:
    """Item-level declaration produced by ``ordinal()``, ``continuous()``, etc."""

    indicators: tuple[str, ...]
    scales: tuple[str, ...]
    keys: tuple[int, ...]
    is_manifest: bool = False
    reliability: float = 1.0
    standardize: bool = True
    gate: str | None = None


@dataclass(frozen=True)
class HigherOrderSpec:
    """Second-order reflective construct declaration."""

    components: tuple[str, ...]
    equal_loadings: bool = False


@dataclass(frozen=True)
class ConstructSpec:
    """Validated construct entry inside a ``MeasurementModel``."""

    indicators: tuple[str, ...]
    scales: tuple[str, ...]
    keys: tuple[int, ...]
    manifest: bool = False
    reliability: float = 1.0
    standardize: bool = True
    gate: str | None = None


@dataclass(frozen=True)
class MeasurementModel:
    """Validated CS-SEM measurement model specification."""

    constructs: dict[str, ConstructSpec]
    folds: int = 5
    higher_order: dict[str, HigherOrderSpec] = field(default_factory=dict)
    version: str = __version__

    @property
    def all_construct_names(self) -> list[str]:
        """First-order constructs followed by higher-order constructs."""
        return [*self.constructs.keys(), *self.higher_order.keys()]

    @property
    def gated_names(self) -> list[str]:
        """Names of constructs with skip-logic gate conditions."""
        return [name for name, spec in self.constructs.items() if spec.gate is not None]

    def construct_indicators(self, construct: str) -> tuple[str, ...]:
        """Data columns belonging to a construct (or all component columns for higher-order)."""
        if construct in self.constructs:
            return self.constructs[construct].indicators
        if construct in self.higher_order:
            items: list[str] = []
            for comp in self.higher_order[construct].components:
                items.extend(self.constructs[comp].indicators)
            return tuple(items)
        raise KeyError(f"Unknown construct '{construct}'.")

    def __repr__(self) -> str:
        lines = [
            f"CS-SEM measurement model (v{self.version})",
            f"{len(self.constructs)} construct(s), {self.folds} cross-fitting folds",
        ]
        for h, spec in self.higher_order.items():
            suffix = " (equal loadings)" if spec.equal_loadings else ""
            lines.append(f"Higher-order {h} <- {', '.join(spec.components)}{suffix}")
        return "\n".join(lines)


def _flatten_indicators(items: tuple[Any, ...]) -> tuple[str, ...]:
    flat: list[str] = []
    for item in items:
        if isinstance(item, str):
            flat.append(item)
        elif isinstance(item, Sequence) and not isinstance(item, (bytes, bytearray)):
            for sub in item:
                if not isinstance(sub, str):
                    raise ValueError("Declare at least one character indicator column name.")
                flat.append(sub)
        else:
            raise ValueError("Declare at least one character indicator column name.")
    if not flat or any(not name for name in flat):
        raise ValueError("Declare at least one character indicator column name.")
    return tuple(flat)


def _recycle_keys(keys: Sequence[int] | int | None, n: int) -> tuple[int, ...]:
    if keys is None:
        return (1,) * n
    if isinstance(keys, bool):
        raise ValueError("keys must be -1 or 1.")
    if isinstance(keys, (int, np.integer)):
        vals = [int(keys)]
    else:
        vals = []
        for k in keys:
            if isinstance(k, bool) or not isinstance(k, (int, np.integer)):
                raise ValueError("keys must be -1 or 1.")
            vals.append(int(k))
    if not vals:
        raise ValueError("keys must be -1 or 1.")
    recycled = tuple(vals[i % len(vals)] for i in range(n))
    if any(k not in (-1, 1) for k in recycled):
        raise ValueError("keys must be -1 or 1.")
    return recycled


def _make_indicator_spec(
    scale: str,
    indicators: tuple[Any, ...],
    keys: Sequence[int] | int | None = None,
) -> IndicatorSpec:
    names = _flatten_indicators(indicators)
    return IndicatorSpec(
        indicators=names,
        scales=(scale,) * len(names),
        keys=_recycle_keys(keys, len(names)),
    )


def ordinal(*indicators: str | Sequence[str], keys: Sequence[int] | int | None = None) -> IndicatorSpec:
    """Declare ordinal indicators answered on ordered whole-number codes."""
    return _make_indicator_spec("ordinal", indicators, keys=keys)


def continuous(
    *indicators: str | Sequence[str],
    keys: Sequence[int] | int | None = None,
) -> IndicatorSpec:
    """Declare continuous indicators modeled with a linear-Gaussian likelihood."""
    return _make_indicator_spec("continuous", indicators, keys=keys)


def mixed_items(*specs: IndicatorSpec) -> IndicatorSpec:
    """Combine one or more ``ordinal()`` and ``continuous()`` declarations."""
    if not specs:
        raise ValueError("Supply at least one ordinal() or continuous() specification.")
    indicators: list[str] = []
    scales: list[str] = []
    keys: list[int] = []
    for spec in specs:
        if (
            not isinstance(spec, IndicatorSpec)
            or spec.is_manifest
            or spec.gate is not None
            or not spec.indicators
            or any(s not in ("ordinal", "continuous") for s in spec.scales)
        ):
            raise ValueError(
                "mixed_items() accepts only ordinal() and continuous() specifications."
            )
        indicators.extend(spec.indicators)
        scales.extend(spec.scales)
        keys.extend(spec.keys)
    if len(set(indicators)) != len(indicators):
        raise ValueError("Indicator names in mixed_items() must be unique.")
    return IndicatorSpec(
        indicators=tuple(indicators),
        scales=tuple(scales),
        keys=tuple(keys),
    )


def manifest(
    indicator: str,
    reliability: float = 1.0,
    standardize: bool = True,
    keys: int | Sequence[int] | None = None,
) -> IndicatorSpec:
    """Declare a single observed column as a direct structural covariate."""
    if not isinstance(indicator, str) or not indicator:
        raise ValueError("manifest() takes exactly one character column name.")
    if isinstance(reliability, bool) or not isinstance(reliability, (int, float, np.number)):
        raise ValueError("manifest() reliability must be in (0, 1].")
    rel = float(reliability)
    if not np.isfinite(rel) or rel <= 0.0 or rel > 1.0:
        raise ValueError("manifest() reliability must be in (0, 1].")
    if not isinstance(standardize, bool):
        raise ValueError("standardize must be True or False.")
    return IndicatorSpec(
        indicators=(indicator,),
        scales=("manifest",),
        keys=_recycle_keys(keys, 1),
        is_manifest=True,
        reliability=rel,
        standardize=standardize,
    )


def _normalize_gate_expr(given: str | None) -> str | None:
    if given is None:
        return None
    if not isinstance(given, str) or not given.strip():
        raise ValueError(
            "given must be a non-empty condition string, such as 'used_repair == 1'."
        )
    expr = given.strip()
    if expr.startswith("~"):
        expr = expr[1:].strip()
    if not expr:
        raise ValueError(
            "given must be a non-empty condition string, such as 'used_repair == 1'."
        )
    tree = _parse_gate_ast(expr)
    cols = _gate_variables(tree)
    if not cols:
        raise ValueError("given must refer to at least one data column.")
    return expr


def _parse_gate_ast(expr: str) -> ast.Expression:
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"Invalid gate condition syntax: {expr!r}.") from exc
    return tree


def _gate_variables(tree: ast.Expression) -> list[str]:
    names: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id not in names:
            names.append(node.id)
    return names


def gate_columns(expr: str) -> list[str]:
    """Return data column names referenced by a gate condition string."""
    return _gate_variables(_parse_gate_ast(expr))


def _eval_gate_node(node: ast.AST, data: pd.DataFrame) -> Any:
    if isinstance(node, ast.Expression):
        return _eval_gate_node(node.body, data)
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name):
        if node.id not in data.columns:
            raise KeyError(node.id)
        return data[node.id]
    if isinstance(node, ast.UnaryOp):
        operand = _eval_gate_node(node.operand, data)
        if isinstance(node.op, (ast.Not, ast.Invert)):
            return _series_not(operand, len(data))
        if isinstance(node.op, ast.USub):
            return -operand
        if isinstance(node.op, ast.UAdd):
            return +operand
        raise ValueError(f"Unsupported unary operator in gate condition: {type(node.op).__name__}.")
    if isinstance(node, ast.BoolOp):
        vals = [_eval_gate_node(v, data) for v in node.values]
        acc = _as_nullable_bool(vals[0], len(data))
        for nxt in vals[1:]:
            b = _as_nullable_bool(nxt, len(data))
            acc = (acc & b) if isinstance(node.op, ast.And) else (acc | b)
        return acc
    if isinstance(node, ast.BinOp):
        left = _eval_gate_node(node.left, data)
        right = _eval_gate_node(node.right, data)
        if isinstance(node.op, ast.BitAnd):
            return _as_nullable_bool(left, len(data)) & _as_nullable_bool(right, len(data))
        if isinstance(node.op, ast.BitOr):
            return _as_nullable_bool(left, len(data)) | _as_nullable_bool(right, len(data))
        raise ValueError(f"Unsupported binary operator in gate condition: {type(node.op).__name__}.")
    if isinstance(node, ast.Compare):
        if len(node.ops) != 1 or len(node.comparators) != 1:
            raise ValueError("Chained comparisons are not supported in gate conditions.")
        op = node.ops[0]
        left = _eval_gate_node(node.left, data)
        right = _eval_gate_node(node.comparators[0], data)
        if isinstance(op, ast.In):
            if not isinstance(right, (list, tuple, set, frozenset)):
                raise ValueError("Right-hand side of 'in' in gate condition must be a literal sequence.")
            ser = left if isinstance(left, pd.Series) else pd.Series([left] * len(data))
            miss = ser.isna()
            res = ser.isin(right).astype("boolean")
            res[miss] = pd.NA
            return res
        if isinstance(op, ast.NotIn):
            if not isinstance(right, (list, tuple, set, frozenset)):
                raise ValueError("Right-hand side of 'not in' in gate condition must be a literal sequence.")
            ser = left if isinstance(left, pd.Series) else pd.Series([left] * len(data))
            miss = ser.isna()
            res = (~ser.isin(right)).astype("boolean")
            res[miss] = pd.NA
            return res
        fn = _ALLOWED_BIN_OPS.get(type(op))
        if fn is None:
            raise ValueError(f"Unsupported comparison in gate condition: {type(op).__name__}.")
        if isinstance(left, pd.Series) or isinstance(right, pd.Series):
            out = fn(left, right)
            # Propagate missing values as pd.NA rather than False (matches R NA logic).
            left_na = left.isna() if isinstance(left, pd.Series) else pd.Series(pd.isna(left), index=data.index)
            right_na = right.isna() if isinstance(right, pd.Series) else pd.Series(pd.isna(right), index=data.index)
            res = pd.Series(out, index=data.index, dtype="boolean")
            res[left_na | right_na] = pd.NA
            return res
        return fn(left, right)
    if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
        vals = [_eval_gate_node(elt, data) for elt in node.elts]
        return tuple(vals)
    raise ValueError(f"Unsupported syntax in gate condition: {type(node).__name__}.")


def _as_nullable_bool(value: Any, n: int) -> pd.Series:
    if isinstance(value, pd.Series):
        return value.astype("boolean")
    if isinstance(value, (bool, np.bool_)):
        return pd.Series([bool(value)] * n, dtype="boolean")
    raise ValueError("Gate condition must evaluate to one True/False/NA value per row.")


def _series_not(value: Any, n: int) -> pd.Series:
    ser = _as_nullable_bool(value, n)
    return ~ser


def evaluate_gate(name: str, gate: str, data: pd.DataFrame) -> pd.Series:
    """Evaluate a gated construct condition, returning nullable boolean Series."""
    cols = gate_columns(gate)
    absent = [c for c in cols if c not in data.columns]
    if absent:
        raise ValueError(
            f"The gate of '{name}' uses column(s) not in the data: {', '.join(absent)}."
        )
    tree = _parse_gate_ast(gate)
    raw = _eval_gate_node(tree, data)
    result = _as_nullable_bool(raw, len(data))
    if len(result) != len(data):
        raise ValueError(f"The gate of '{name}' must give one True/False value per row.")
    return result.reset_index(drop=True)


def gate_eligibility(model: MeasurementModel, data: pd.DataFrame) -> dict[str, pd.Series]:
    """Evaluate eligibility for every gated construct in ``model``."""
    return {
        name: evaluate_gate(name, spec.gate, data)
        for name, spec in model.constructs.items()
        if spec.gate is not None
    }


def equation_population(model: MeasurementModel, constructs: Sequence[str]) -> str:
    """Population label for a structural equation (``'all'`` or joined gates)."""
    gated = [name for name in constructs if name in model.constructs and model.constructs[name].gate is not None]
    if not gated:
        return "all"
    seen: list[str] = []
    for name in gated:
        cond = model.constructs[name].gate
        if cond is not None and cond not in seen:
            seen.append(cond)
    return " & ".join(seen)


def gated(items: IndicatorSpec, given: str) -> IndicatorSpec:
    """Wrap a construct declaration with a skip-logic eligibility condition."""
    if isinstance(items, HigherOrderSpec):
        raise ValueError(
            "gated() cannot wrap higher_order(); gate the components' first-order constructs instead."
        )
    if not isinstance(items, IndicatorSpec):
        raise ValueError(
            "gated() wraps an ordinal(), continuous(), mixed_items(), or manifest() declaration."
        )
    if items.gate is not None:
        raise ValueError("A construct can have only one gate.")
    expr = _normalize_gate_expr(given)
    return IndicatorSpec(
        indicators=items.indicators,
        scales=items.scales,
        keys=items.keys,
        is_manifest=items.is_manifest,
        reliability=items.reliability,
        standardize=items.standardize,
        gate=expr,
    )


def higher_order(*components: str | Sequence[str], equal_loadings: bool = False) -> HigherOrderSpec:
    """Declare a reflective second-order construct over first-order components."""
    names = _flatten_indicators(components)
    if len(names) < 2 or len(set(names)) != len(names):
        raise ValueError("higher_order() takes two or more unique first-order construct names.")
    if not isinstance(equal_loadings, bool):
        raise ValueError("equal_loadings must be True or False.")
    return HigherOrderSpec(components=names, equal_loadings=equal_loadings)


def _check_gates(constructs: dict[str, ConstructSpec]) -> None:
    gated_items = {
        item
        for spec in constructs.values()
        if spec.gate is not None
        for item in spec.indicators
    }
    for name, spec in constructs.items():
        if spec.gate is None:
            continue
        nested = sorted(set(gate_columns(spec.gate)) & gated_items)
        if nested:
            joined = ", ".join(f"'{c}'" for c in nested)
            raise ValueError(
                f"The gate of '{name}' uses {joined}, an item of a gated construct. "
                "Nested gates are not supported; gate on a column that every respondent was asked."
            )


def _validate_higher_order(
    constructs: dict[str, ConstructSpec],
    blocks: dict[str, HigherOrderSpec],
) -> dict[str, HigherOrderSpec]:
    if not blocks:
        return {}
    first_order = set(constructs.keys())
    block_names = set(blocks.keys())
    used: set[str] = set()
    for h, spec in blocks.items():
        if h in first_order:
            raise ValueError(
                f"Higher-order construct '{h}' reuses a first-order construct name."
            )
        nested = [c for c in spec.components if c in block_names]
        if nested:
            raise ValueError(
                f"'{h}' uses higher-order construct '{nested[0]}' as a component; "
                "only two levels are supported."
            )
        unknown = [c for c in spec.components if c not in first_order]
        if unknown:
            raise ValueError(
                f"'{h}' names undeclared component(s): {', '.join(unknown)}."
            )
        manifest_comps = [c for c in spec.components if constructs[c].manifest]
        if manifest_comps:
            raise ValueError(
                f"'{h}' uses manifest() construct '{manifest_comps[0]}' as a component; "
                "components need fitted items."
            )
        gated_comps = [c for c in spec.components if constructs[c].gate is not None]
        if gated_comps:
            raise ValueError(
                f"'{h}' uses gated() construct '{gated_comps[0]}' as a component; "
                "a higher-order block assumes one population, so gated components are not supported."
            )
        shared = [c for c in spec.components if c in used]
        if shared:
            raise ValueError(
                f"Component '{shared[0]}' belongs to more than one higher-order construct."
            )
        if len(spec.components) == 2 and not spec.equal_loadings:
            raise ValueError(
                f"'{h}' has two components; declare higher_order(..., equal_loadings=True)."
            )
        used.update(spec.components)
    return dict(blocks)


def specify_measurement(
    *,
    folds: int | None = None,
    preset: str = "default",
    **constructs: IndicatorSpec | HigherOrderSpec,
) -> MeasurementModel:
    """Declare a CS-SEM measurement model using named construct declarations."""
    if preset not in ("default", "exploratory"):
        raise ValueError("preset must be 'default' or 'exploratory'.")
    if folds is None:
        folds = 2 if preset == "exploratory" else 5
    if isinstance(folds, bool) or not isinstance(folds, (int, np.integer)) or int(folds) < 2:
        raise ValueError("folds must be at least 2.")
    folds_int = int(folds)

    if not constructs:
        raise ValueError(
            "Every construct must be named, e.g. specify_measurement(Trust=ordinal(...))."
        )

    first_order: dict[str, ConstructSpec] = {}
    higher_blocks: dict[str, HigherOrderSpec] = {}
    all_items: list[str] = []

    for name, spec in constructs.items():
        if not name:
            raise ValueError("Every construct must be named.")
        if isinstance(spec, HigherOrderSpec):
            higher_blocks[name] = spec
            continue
        if not isinstance(spec, IndicatorSpec):
            raise ValueError(
                "Each construct must be declared with ordinal(), continuous(), "
                "mixed_items(), manifest(), or higher_order()."
            )
        if spec.is_manifest:
            if len(spec.indicators) != 1 or spec.scales != ("manifest",):
                raise ValueError(
                    "A manifest() construct declares exactly one indicator and one scale ('manifest')."
                )
            first_order[name] = ConstructSpec(
                indicators=spec.indicators,
                scales=spec.scales,
                keys=spec.keys,
                manifest=True,
                reliability=spec.reliability,
                standardize=spec.standardize,
                gate=spec.gate,
            )
        else:
            if len(spec.indicators) < 2 or len(set(spec.indicators)) != len(spec.indicators):
                raise ValueError("Each construct needs at least two unique indicators.")
            if any(s not in ("ordinal", "continuous") for s in spec.scales):
                raise ValueError("scales must be 'ordinal', 'continuous', or (single-item) 'manifest'.")
            first_order[name] = ConstructSpec(
                indicators=spec.indicators,
                scales=spec.scales,
                keys=spec.keys,
                manifest=False,
                gate=spec.gate,
            )
        all_items.extend(spec.indicators)

    if not first_order:
        raise ValueError("Declare the first-order components of every higher_order() construct.")
    if len(set(all_items)) != len(all_items):
        raise ValueError("An indicator may belong to only one construct.")

    _check_gates(first_order)
    validated_higher = _validate_higher_order(first_order, higher_blocks)
    return MeasurementModel(
        constructs=first_order,
        folds=folds_int,
        higher_order=validated_higher,
        version=__version__,
    )
