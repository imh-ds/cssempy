"""Mediation, moderation, group comparisons, and measurement invariance.

Mirrors upstream `R/mediation.R`, `R/moderation.R`, and `R/groups.R`
(commit 8e44457, including PR #8/#14/#15 categorical-outcome warnings and
survey-weighted support).
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from cssem._rng import child_rng
from cssem.design import safe_scale, weighted_mean, weighted_moments
from cssem.eiv import eiv_coefficients
from cssem.fit import FitStatesResult
from cssem.gated import path_population, structure_paths
from cssem.structure import AssociationResult, fit_shape_model, predict_shape_model
from cssem.structure_spec import is_interaction, predictor_constructs


def _categorical_continuous_warning(assoc: AssociationResult, what: str, outcomes: Sequence[str]) -> list[str]:
    cats = [o for o in outcomes if o in assoc.full_models and assoc.full_models[o].family.family != "gaussian"]
    if cats:
        warnings.warn(
            f"{what}: categorical outcome(s) {', '.join(repr(c) for c in cats)} treated as continuous "
            "(linear fit on locked scores); effects are in score points, not log-odds.",
            UserWarning,
            stacklevel=3,
        )
    return cats


def _refuse_cat_interaction(assoc: AssociationResult, what: str, outcomes: Sequence[str]) -> None:
    for o in outcomes:
        if o in assoc.full_models and assoc.full_models[o].family.family != "gaussian":
            if any(is_interaction(p) for p in assoc.full_models[o].shapes):
                raise ValueError(
                    f"{what} does not support interactions on the categorical outcome '{o}'; "
                    "use marginal_contrast() instead."
                )


def _resample_indices(n: int, rng: np.random.Generator, groups: np.ndarray | None) -> np.ndarray:
    if groups is None:
        return rng.integers(0, n, size=n)
    gs = pd.Series(groups).astype(str)
    units = [np.flatnonzero((gs == u).to_numpy()) for u in pd.unique(gs)]
    chosen = rng.integers(0, len(units), size=len(units))
    return np.concatenate([units[c] for c in chosen])


def _propagate_effects(
    models: dict[str, Any],
    scores: pd.DataFrame,
    order: Sequence[str],
    x: str,
    y: str,
    delta: float,
    weights: np.ndarray | None = None,
    fixed: dict[str, float] | None = None,
) -> tuple[float, float, float]:
    """Residual-propagating counterfactual total, direct, and indirect effects."""
    n = len(scores)
    base = scores.copy()
    if fixed:
        for k, v in fixed.items():
            base[k] = float(v)

    resids: dict[str, np.ndarray] = {}
    for out, m in models.items():
        if out in base.columns:
            resids[out] = base[out].to_numpy(dtype=float) - predict_shape_model(m, base)

    def _run(shift: float, sees: set[str] | None = None, ref_df: pd.DataFrame | None = None) -> pd.DataFrame:
        cur = base.copy()
        cur[x] = cur[x].to_numpy(dtype=float) + shift
        for node in order:
            if node not in models:
                continue
            if sees is None or node in sees:
                cur[node] = predict_shape_model(models[node], cur) + resids[node]
            elif ref_df is not None:
                cur[node] = ref_df[node].to_numpy(dtype=float)
        return cur

    nat = _run(0.0)
    sh = _run(delta)
    dir_df = _run(delta, sees={y}, ref_df=nat)

    def _avg(arr: np.ndarray) -> float:
        if weights is None:
            return float(np.mean(arr))
        return float(np.sum(arr * weights) / np.sum(weights))

    total = _avg(sh[y].to_numpy(dtype=float) - nat[y].to_numpy(dtype=float)) / delta
    direct = _avg(dir_df[y].to_numpy(dtype=float) - nat[y].to_numpy(dtype=float)) / delta
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    return total, direct, total - direct


@dataclass
class IndirectEffectResult:
    """Associational indirect-effect decomposition."""

    x: str
    y: str
    delta: float
    table: pd.DataFrame
    population: str
    n_used: int
    continuous_outcomes: list[str]


def indirect_effect(
    assoc: AssociationResult,
    x: str,
    y: str,
    delta: float = 1.0,
    reps: int = 200,
    level: float = 0.95,
    seed: int | None = 1,
) -> IndirectEffectResult:
    """Estimate associational total, direct, and indirect effects via residual propagation."""
    if assoc.effect_level == "between":
        raise ValueError(
            "Indirect and moderated effects are not supported for effect_level='between'; "
            "use 'within' or 'total'."
        )
    if delta == 0.0 or not np.isfinite(delta):
        raise ValueError("delta must be a non-zero finite number.")
    paths = structure_paths(assoc.structure, x, y)
    if not paths:
        raise ValueError(f"No directed structural path connects '{x}' to '{y}'.")

    pop, rows_mask, path_outcomes = path_population(assoc, x, y, "indirect_effect")
    _refuse_cat_interaction(assoc, "indirect_effect", path_outcomes)
    cont_outs = _categorical_continuous_warning(assoc, "indirect_effect", path_outcomes)

    sc = assoc.scores.loc[rows_mask].reset_index(drop=True)
    w = None if assoc.design_weights is None else assoc.design_weights[rows_mask]
    grp = None if assoc.cluster_rows is None else assoc.cluster_rows[rows_mask]
    order = list(assoc.structure.order) if assoc.structure.order is not None else list(sc.columns)

    models_lin: dict[str, Any] = {}
    for o in path_outcomes:
        m = assoc.full_models[o]
        if o in cont_outs:
            models_lin[o] = fit_shape_model(sc, o, m.shapes, weights=w)
        else:
            models_lin[o] = m

    total, direct, ind = _propagate_effects(models_lin, sc, order, x, y, delta, weights=w)

    draws = np.full((reps, 3), np.nan, dtype=float)
    rng = child_rng(seed, 5151)
    for b in range(reps):
        idx = _resample_indices(len(sc), rng, grp)
        sb = sc.iloc[idx].reset_index(drop=True)
        wb = None if w is None else w[idx]
        mb = {}
        try:
            for o in path_outcomes:
                mb[o] = fit_shape_model(sb, o, assoc.full_models[o].shapes, weights=wb)
            draws[b, :] = _propagate_effects(mb, sb, order, x, y, delta, weights=wb)
        except (ValueError, np.linalg.LinAlgError):
            continue

    alpha = (1.0 - level) / 2.0
    names = ("total", "direct", "indirect_total")
    ests = (total, direct, ind)
    tbl_rows = []
    for j, nm in enumerate(names):
        fin = draws[:, j][np.isfinite(draws[:, j])]
        tbl_rows.append(
            {
                "effect": nm,
                "estimate": float(ests[j]),
                "se": float(np.std(fin, ddof=1)) if fin.size > 1 else float("nan"),
                "ci_low": float(np.quantile(fin, alpha)) if fin.size else float("nan"),
                "ci_high": float(np.quantile(fin, 1.0 - alpha)) if fin.size else float("nan"),
                "population": pop,
                "n_used": len(sc),
                "reps_ok": int(fin.size),
            }
        )
    return IndirectEffectResult(
        x=x,
        y=y,
        delta=delta,
        table=pd.DataFrame(tbl_rows),
        population=pop,
        n_used=len(sc),
        continuous_outcomes=cont_outs,
    )


def indirect_effect_ledger(result: IndirectEffectResult) -> pd.DataFrame:
    """Return the tidy ledger DataFrame from an ``IndirectEffectResult``."""
    return result.table.copy()


def _moderator_values(scores: pd.DataFrame, moderator: str, levels: Sequence[float], weights: np.ndarray | None) -> np.ndarray:
    col = scores[moderator].to_numpy(dtype=float)
    if weights is None:
        centre = float(np.nanmean(col))
        spread = safe_scale(col)
    else:
        centre = weighted_mean(col, weights)
        _, v = weighted_moments(col, weights)
        spread = float(np.sqrt(v)) if np.isfinite(v) and v > 0 else 1.0
    return centre + np.asarray(levels, dtype=float) * spread


def conditional_slopes(
    assoc: AssociationResult,
    outcome: str,
    predictor: str,
    moderator: str,
    levels: Sequence[float] = (-1.0, 0.0, 1.0),
    reps: int = 200,
    level: float = 0.95,
    seed: int | None = 1,
) -> pd.DataFrame:
    """Simple slopes of ``predictor`` on ``outcome`` at moderator SD offsets."""
    if outcome not in assoc.full_models:
        raise ValueError(f"Unknown outcome '{outcome}'.")
    _refuse_cat_interaction(assoc, "conditional_slopes", [outcome])
    model = assoc.full_models[outcome]
    int_key = f"{predictor}:{moderator}" if f"{predictor}:{moderator}" in model.shapes else f"{moderator}:{predictor}"
    if predictor not in model.shapes or int_key not in model.shapes:
        raise ValueError(f"Equation for '{outcome}' must include '{predictor}' and its interaction with '{moderator}'.")

    eq_mask = assoc.equation_rows[outcome]
    sc = assoc.scores.loc[eq_mask].reset_index(drop=True)
    w = None if assoc.design_weights is None else assoc.design_weights[eq_mask]
    grp = None if assoc.cluster_rows is None else assoc.cluster_rows[eq_mask]
    m_vals = _moderator_values(sc, moderator, levels, w)
    preds = list(model.shapes.keys())

    eiv = eiv_coefficients(sc, outcome, preds, assoc.reliability_used, weights=w)
    b_p_n = eiv["naive"][predictor]
    b_i_n = eiv["naive"][int_key]
    b_p_c = eiv["corrected"][predictor]
    b_i_c = eiv["corrected"][int_key]

    naive_pt = np.array([b_p_n + b_i_n * mv for mv in m_vals], dtype=float)
    corr_pt = np.array([b_p_c + b_i_c * mv for mv in m_vals], dtype=float)

    n_draws = np.full((reps, len(levels)), np.nan, dtype=float)
    c_draws = np.full((reps, len(levels)), np.nan, dtype=float)
    rng = child_rng(seed, 6161)
    for b in range(reps):
        idx = _resample_indices(len(sc), rng, grp)
        sb = sc.iloc[idx].reset_index(drop=True)
        wb = None if w is None else w[idx]
        mb = _moderator_values(sb, moderator, levels, wb)
        eb = eiv_coefficients(sb, outcome, preds, assoc.reliability_used, weights=wb)
        n_draws[b, :] = [eb["naive"][predictor] + eb["naive"][int_key] * mv for mv in mb]
        c_draws[b, :] = [eb["corrected"][predictor] + eb["corrected"][int_key] * mv for mv in mb]

    alpha = (1.0 - level) / 2.0
    rows = []
    for j, lv in enumerate(levels):
        fn = n_draws[:, j][np.isfinite(n_draws[:, j])]
        fc = c_draws[:, j][np.isfinite(c_draws[:, j])]
        rows.append(
            {
                "outcome": outcome,
                "predictor": predictor,
                "moderator": moderator,
                "level_sd": float(lv),
                "moderator_value": float(m_vals[j]),
                "naive_slope": float(naive_pt[j]),
                "naive_ci_low": float(np.quantile(fn, alpha)) if fn.size else float("nan"),
                "naive_ci_high": float(np.quantile(fn, 1.0 - alpha)) if fn.size else float("nan"),
                "corrected_slope": float(corr_pt[j]),
                "corrected_ci_low": float(np.quantile(fc, alpha)) if fc.size else float("nan"),
                "corrected_ci_high": float(np.quantile(fc, 1.0 - alpha)) if fc.size else float("nan"),
                "n_used": len(sc),
            }
        )
    return pd.DataFrame(rows)


def conditional_indirect_effect(
    assoc: AssociationResult,
    x: str,
    y: str,
    moderator: str,
    levels: Sequence[float] = (-1.0, 0.0, 1.0),
    delta: float = 1.0,
    reps: int = 200,
    level: float = 0.95,
    seed: int | None = 1,
) -> pd.DataFrame:
    """Conditional indirect effects and index of moderated mediation."""
    if assoc.effect_level == "between":
        raise ValueError("Indirect and moderated effects are not supported for effect_level='between'.")
    paths = structure_paths(assoc.structure, x, y)
    if not paths:
        raise ValueError(f"No directed structural path connects '{x}' to '{y}'.")
    _, rows_mask, path_outcomes = path_population(assoc, x, y, "conditional_indirect_effect")
    _refuse_cat_interaction(assoc, "conditional_indirect_effect", path_outcomes)
    cont_outs = _categorical_continuous_warning(assoc, "conditional_indirect_effect", path_outcomes)

    sc = assoc.scores.loc[rows_mask].reset_index(drop=True)
    w = None if assoc.design_weights is None else assoc.design_weights[rows_mask]
    grp = None if assoc.cluster_rows is None else assoc.cluster_rows[rows_mask]
    order = list(assoc.structure.order) if assoc.structure.order is not None else list(sc.columns)
    m_vals = _moderator_values(sc, moderator, levels, w)
    models = {
        o: fit_shape_model(sc, o, assoc.full_models[o].shapes, weights=w) if o in cont_outs else assoc.full_models[o]
        for o in path_outcomes
    }
    pt = np.array([_propagate_effects(models, sc, order, x, y, delta, weights=w, fixed={moderator: float(mv)})[2] for mv in m_vals])

    draws = np.full((reps, len(levels)), np.nan, dtype=float)
    rng = child_rng(seed, 6262)
    for b in range(reps):
        idx = _resample_indices(len(sc), rng, grp)
        sb = sc.iloc[idx].reset_index(drop=True)
        wb = None if w is None else w[idx]
        mb_vals = _moderator_values(sb, moderator, levels, wb)
        mb = {}
        try:
            for o in path_outcomes:
                mb[o] = fit_shape_model(sb, o, assoc.full_models[o].shapes, weights=wb)
            draws[b, :] = [_propagate_effects(mb, sb, order, x, y, delta, weights=wb, fixed={moderator: float(mv)})[2] for mv in mb_vals]
        except (ValueError, np.linalg.LinAlgError):
            continue

    alpha = (1.0 - level) / 2.0
    rows = []
    for j, lv in enumerate(levels):
        fin = draws[:, j][np.isfinite(draws[:, j])]
        rows.append(
            {
                "x": x,
                "y": y,
                "moderator": moderator,
                "level_sd": float(lv),
                "moderator_value": float(m_vals[j]),
                "indirect_estimate": float(pt[j]),
                "ci_low": float(np.quantile(fin, alpha)) if fin.size else float("nan"),
                "ci_high": float(np.quantile(fin, 1.0 - alpha)) if fin.size else float("nan"),
                "n_used": len(sc),
            }
        )
    return pd.DataFrame(rows)


def group_comparison(
    assoc: AssociationResult,
    group: str | Sequence[Any] | np.ndarray,
    permutations: int = 200,
    seed: int | None = 1,
) -> pd.DataFrame:
    """Compare linear structural slopes across two groups with permutation diagnostics."""
    if assoc.effect_level != "total":
        raise ValueError(f"group_comparison() does not support effect_level='{assoc.effect_level}'.")
    if isinstance(group, str):
        raw_df = assoc.fit.input_data if assoc.fit.input_data is not None else assoc.fit.data
        if raw_df is None or group not in raw_df.columns:
            raise ValueError(f"Group column '{group}' not found in retained fit data.")
        g_all = raw_df.loc[assoc.fit.row_ids, group].to_numpy()
    else:
        g_all = np.asarray(group)
    if g_all.shape[0] != len(assoc.scores):
        raise ValueError("group must align with association scores.")
    g_vals = pd.unique(pd.Series(g_all).dropna())
    if len(g_vals) != 2:
        raise ValueError("group_comparison() currently requires exactly two groups.")
    g1, g2 = g_vals[0], g_vals[1]

    outcomes = list(assoc.full_models.keys())
    _refuse_cat_interaction(assoc, "group_comparison", outcomes)
    _categorical_continuous_warning(assoc, "group_comparison", outcomes)

    rng = child_rng(seed, 7373)
    rows: list[dict[str, Any]] = []
    for out in outcomes:
        if assoc.equation_population.get(out, "all") != "all":
            raise ValueError(f"group_comparison() does not support gated equation '{out}'.")
        eq_mask = assoc.equation_rows[out]
        sc = assoc.scores.loc[eq_mask].reset_index(drop=True)
        g_eq = g_all[eq_mask]
        w_eq = None if assoc.design_weights is None else assoc.design_weights[eq_mask]
        preds = list(assoc.full_models[out].shapes.keys())
        m1 = g_eq == g1
        m2 = g_eq == g2

        e1 = eiv_coefficients(sc.loc[m1], out, preds, assoc.reliability_used, weights=None if w_eq is None else w_eq[m1])["naive"]
        e2 = eiv_coefficients(sc.loc[m2], out, preds, assoc.reliability_used, weights=None if w_eq is None else w_eq[m2])["naive"]
        diffs = {p: float(e1[p] - e2[p]) for p in preds}

        perm_diffs = np.full((permutations, len(preds)), np.nan, dtype=float)
        for b in range(permutations):
            gp = rng.permutation(g_eq)
            p1 = gp == g1
            p2 = gp == g2
            b1 = eiv_coefficients(sc.loc[p1], out, preds, assoc.reliability_used, weights=None if w_eq is None else w_eq[p1])["naive"]
            b2 = eiv_coefficients(sc.loc[p2], out, preds, assoc.reliability_used, weights=None if w_eq is None else w_eq[p2])["naive"]
            for j, p in enumerate(preds):
                perm_diffs[b, j] = float(b1[p] - b2[p])

        for j, p in enumerate(preds):
            fin = perm_diffs[:, j][np.isfinite(perm_diffs[:, j])]
            pval = (
                (1.0 + float(np.sum(np.abs(fin) >= abs(diffs[p])))) / (fin.size + 1.0)
                if fin.size and np.isfinite(diffs[p])
                else float("nan")
            )
            rows.append(
                {
                    "outcome": out,
                    "predictor": p,
                    "group_1": str(g1),
                    "group_2": str(g2),
                    "estimate_1": float(e1[p]),
                    "estimate_2": float(e2[p]),
                    "difference": diffs[p],
                    "p_permutation": pval,
                    "n_1": int(np.sum(m1)),
                    "n_2": int(np.sum(m2)),
                }
            )
    return pd.DataFrame(rows)


def measurement_invariance(
    fit: FitStatesResult,
    group: str | Sequence[Any] | np.ndarray,
    constructs: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Common-anchor descriptive group item diagnostics (not formal CFA invariance tests)."""
    if fit.data is None:
        raise ValueError("measurement_invariance() requires retained training data (retain_data=True).")
    g_arr = fit.data[group].to_numpy() if isinstance(group, str) else np.asarray(group)
    if g_arr.shape[0] != len(fit.data):
        raise ValueError("group must align with fit.data.")
    g_vals = list(pd.unique(pd.Series(g_arr).dropna()))
    if len(g_vals) < 2:
        raise ValueError("measurement_invariance() requires at least two groups.")

    targets = list(constructs) if constructs is not None else [
        c for c in fit.model.constructs if not fit.model.constructs[c].manifest
    ]
    rows: list[dict[str, Any]] = []
    for cname in targets:
        score = fit.locked_scores[cname].to_numpy(dtype=float, na_value=np.nan)
        for ind in fit.model.constructs[cname].indicators:
            y = pd.to_numeric(fit.data[ind], errors="coerce").to_numpy(dtype=float, na_value=np.nan)
            g_means = []
            g_slopes = []
            for gv in g_vals:
                mask = (g_arr == gv) & np.isfinite(y) & np.isfinite(score)
                if int(np.sum(mask)) < 5:
                    g_means.append(float("nan"))
                    g_slopes.append(float("nan"))
                    continue
                xg = score[mask]
                yg = y[mask]
                des = np.column_stack((np.ones(xg.size), xg))
                beta, *_ = np.linalg.lstsq(des, yg, rcond=None)
                g_means.append(float(beta[0]))
                g_slopes.append(float(beta[1]))
            rows.append(
                {
                    "construct": cname,
                    "item": ind,
                    "max_intercept_gap": float(np.nanmax(g_means) - np.nanmin(g_means)) if np.any(np.isfinite(g_means)) else float("nan"),
                    "max_slope_gap": float(np.nanmax(g_slopes) - np.nanmin(g_slopes)) if np.any(np.isfinite(g_slopes)) else float("nan"),
                    "method": "common_anchor_descriptive_diagnostic",
                    "n_groups": len(g_vals),
                }
            )
    return pd.DataFrame(rows)


def _unused_predictor_constructs_helper(pred: str) -> tuple[str, ...]:
    return predictor_constructs(pred)
