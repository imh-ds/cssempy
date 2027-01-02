"""Unique effects of items and higher-order components beyond their construct.

Mirrors upstream `R/unique-effects.R` (commit 8e44457):
- Item level: out-of-fold leave-one-item-out predictive residuals
- Component level: higher-order specific-factor posterior means
- HC3 Wald omnibus test with Rademacher restricted wild bootstrap (`draws=399`)
- Per-unit one-at-a-time HC3 tests with Holm adjustment within each block
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import chi2
from scipy.stats import t as student_t

from cssem._higher_order import component_log_likelihood
from cssem._rng import child_rng
from cssem.encoder import (
    ConstructEncoder,
    ContinuousItemEncoder,
    ItemEncoder,
    fit_encoder,
    ordinal_probability,
    prepare_for_encoder,
    prepare_item,
)
from cssem.structure import AssociationResult
from cssem.structure_spec import is_interaction

_UNIQUE_COLUMNS = [
    "outcome",
    "construct",
    "unit",
    "unit_type",
    "status",
    "reason",
    "estimate",
    "se",
    "p_value",
    "p_holm",
    "latent_estimate",
    "latent_ci_low",
    "latent_ci_high",
    "n_used",
    "inference",
]


def _item_expected_by_node(enc: ItemEncoder, nodes: np.ndarray) -> np.ndarray:
    if isinstance(enc, ContinuousItemEncoder):
        return enc.intercept + enc.slope * nodes
    probs = ordinal_probability(enc.a, enc.tau, nodes)
    return probs @ np.arange(enc.k, dtype=float)


def _loo_predictive_residuals(enc: ConstructEncoder, y_mat: np.ndarray) -> np.ndarray:
    nodes = enc.nodes
    assert enc.prior_weights is not None
    n, j_cnt = y_mat.shape
    item_lls = [
        component_log_likelihood([enc.encoders[j]], y_mat[:, [j]], nodes)
        for j in range(j_cnt)
    ]
    total = np.broadcast_to(np.log(enc.prior_weights)[None, :], (n, nodes.shape[0])).copy()
    for ll in item_lls:
        total += ll

    out = np.full((n, j_cnt), np.nan, dtype=float)
    for j in range(j_cnt):
        lp = total - item_lls[j]
        lp = lp - np.max(lp, axis=1, keepdims=True)
        post = np.exp(lp)
        post = post / np.sum(post, axis=1, keepdims=True)
        expected = post @ _item_expected_by_node(enc.encoders[j], nodes)
        out[:, j] = y_mat[:, j] - expected
    return out


def _construct_loo_residuals(fit: Any, construct: str) -> pd.DataFrame:
    spec = fit.model.constructs[construct]
    data = fit.data
    folds = fit.folds
    settings = fit.fit_settings
    iterations = int(settings.get("iterations", 15))
    tolerance = float(settings.get("tolerance", 1e-3))
    cat_levels = [
        prepare_item(data[ind], sc, key)[1]
        for ind, sc, key in zip(spec.indicators, spec.scales, spec.keys, strict=True)
    ]
    out = np.full((len(data), len(spec.indicators)), np.nan, dtype=float)
    for k in sorted(int(v) for v in np.unique(folds)):
        tr = folds != k
        te = folds == k
        tr_df = data.loc[tr, list(spec.indicators)].reset_index(drop=True)
        te_df = data.loc[te, list(spec.indicators)].reset_index(drop=True)
        enc = fit_encoder(tr_df, spec, iterations=iterations, category_levels=cat_levels, tolerance=tolerance)
        y_te = np.column_stack(
            [
                prepare_for_encoder(te_df[ind], sc, key, lv)
                for ind, sc, key, lv in zip(enc.indicators, enc.scales, enc.keys, enc.levels, strict=True)
            ]
        )
        r = _loo_predictive_residuals(enc, y_te)
        for j in range(r.shape[1]):
            col = r[:, j]
            obs = np.isfinite(col)
            if int(np.sum(obs)) >= 2 and float(np.std(col[obs], ddof=1)) > 0:
                out[te, j] = (col - float(np.mean(col[obs]))) / float(np.std(col[obs], ddof=1))
    return pd.DataFrame(out, columns=list(spec.indicators))


def _hc3_vcov(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    if np.linalg.matrix_rank(x) < x.shape[1]:
        return None
    try:
        xtx_inv = np.linalg.inv(x.T @ x)
    except np.linalg.LinAlgError:
        return None
    coef = xtx_inv @ (x.T @ y)
    resid = y - x @ coef
    h = np.sum((x @ xtx_inv) * x, axis=1)
    e = resid / np.maximum(1.0 - np.minimum(h, 0.9999), 1e-8)
    xw = x * e[:, None]
    cov = xtx_inv @ (xw.T @ xw) @ xtx_inv
    return coef, cov


def _hc3_wald(x: np.ndarray, y: np.ndarray, indices: Sequence[int]) -> float:
    hc = _hc3_vcov(x, y)
    if hc is None:
        return float("nan")
    coef, cov = hc
    idx = np.asarray(indices, dtype=int)
    b = coef[idx]
    v = cov[np.ix_(idx, idx)]
    try:
        return float(b @ np.linalg.solve(v, b))
    except np.linalg.LinAlgError:
        return float("nan")


def _holm(pvals: Sequence[float]) -> list[float]:
    arr = np.asarray(pvals, dtype=float)
    out = np.full_like(arr, np.nan)
    ok = np.flatnonzero(np.isfinite(arr))
    if ok.size == 0:
        return out.tolist()
    order = ok[np.argsort(arr[ok])]
    m = ok.size
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, min(1.0, float(arr[idx]) * (m - rank)))
        out[idx] = running
    return out.tolist()


def _unavailable_row(outcome: str, construct: str, unit: str, unit_type: str, reason: str) -> dict[str, Any]:
    row = {c: None for c in _UNIQUE_COLUMNS}
    row.update(
        {
            "outcome": outcome,
            "construct": construct,
            "unit": unit,
            "unit_type": unit_type,
            "status": "unavailable",
            "reason": reason,
        }
    )
    return row


def unique_effects(
    assoc: AssociationResult,
    outcome: str | None = None,
    construct: str | None = None,
    units: str = "item",
    draws: int = 399,
    seed: int | None = 1,
) -> pd.DataFrame:
    """Test whether items or higher-order components predict an outcome beyond the construct."""
    if not isinstance(assoc, AssociationResult):
        raise ValueError("assoc must be an AssociationResult.")
    if units not in ("item", "component"):
        raise ValueError("units must be 'item' or 'component'.")
    if assoc.design_weights is not None:
        raise ValueError("unique_effects() does not support survey weights yet.")
    if assoc.effect_level != "total":
        raise ValueError(
            f"unique_effects() does not support effect_level='{assoc.effect_level}'; use 'total'."
        )

    outcomes = [outcome] if outcome is not None else list(assoc.full_models.keys())
    rows: list[dict[str, Any]] = []
    rng = child_rng(seed, 7919)

    for out in outcomes:
        if out not in assoc.full_models:
            raise ValueError(f"Unknown outcome '{out}'.")
        model = assoc.full_models[out]
        if model.family.family != "gaussian":
            rows.append(
                _unavailable_row(out, construct or "", "(equation)", units, "categorical structural outcome")
            )
            continue
        if any(is_interaction(p) for p in model.shapes):
            rows.append(
                _unavailable_row(out, construct or "", "(equation)", units, "outcome equation contains an interaction")
            )
            continue
        if any(sh != "linear" for sh in model.shapes.values()):
            rows.append(
                _unavailable_row(out, construct or "", "(equation)", units, "outcome equation has a nonlinear shape")
            )
            continue

        preds = [construct] if construct is not None else list(model.predictor_names)
        eq_mask = assoc.equation_rows[out]
        sc_eq = assoc.scores.loc[eq_mask].reset_index(drop=True)
        y = sc_eq[out].to_numpy(dtype=float)
        base_x = sc_eq.loc[:, list(model.predictor_names)].to_numpy(dtype=float)
        base_des = np.column_stack((np.ones(len(sc_eq)), base_x))

        for cname in preds:
            if cname not in model.predictor_names:
                rows.append(_unavailable_row(out, cname, "(construct)", units, "not a predictor of this outcome"))
                continue

            if units == "item":
                spec = assoc.fit.model.constructs.get(cname)
                if spec is None:
                    rows.append(
                        _unavailable_row(
                            out, cname, "(construct)", units,
                            "item level is not available for higher-order blocks; use units='component'",
                        )
                    )
                    continue
                if spec.manifest:
                    rows.append(_unavailable_row(out, cname, "(construct)", units, "manifest covariate (no items)"))
                    continue
                if len(spec.indicators) < 3:
                    rows.append(_unavailable_row(out, cname, "(construct)", units, "fewer than three items"))
                    continue
                if assoc.fit.data is None:
                    rows.append(
                        _unavailable_row(
                            out, cname, "(construct)", units,
                            "the fit has no item rows; refit with fit_states(retain_data=True)",
                        )
                    )
                    continue
                r_all = _construct_loo_residuals(assoc.fit, cname)
                r_mat = r_all.loc[eq_mask].reset_index(drop=True).to_numpy(dtype=float)
                unit_names = list(spec.indicators)
            else:
                if cname not in assoc.fit.model.higher_order:
                    rows.append(
                        _unavailable_row(out, cname, "(construct)", units, "not a higher-order construct")
                    )
                    continue
                comps = list(assoc.fit.model.higher_order[cname].components)
                ho_score = sc_eq[cname].to_numpy(dtype=float)
                ho_enc = (assoc.fit.higher_order_encoders or {}).get(cname)
                r_cols = []
                for j_c, cn in enumerate(comps):
                    comp_s = sc_eq[cn].to_numpy(dtype=float)
                    g_j = float(ho_enc.gamma[j_c]) if ho_enc is not None else 0.0
                    # Specific-factor score: component minus gamma_j * higher-order state.
                    r_cols.append(comp_s - g_j * ho_score)
                r_mat = np.column_stack(r_cols)
                unit_names = comps

            # Omnibus HC3 Wald test (J - 1 df) with restricted Rademacher wild bootstrap.
            ok_all = np.isfinite(y) & np.all(np.isfinite(base_des), axis=1) & np.all(np.isfinite(r_mat), axis=1)
            r_om = r_mat[ok_all, :-1]
            if int(np.sum(ok_all)) >= base_des.shape[1] + r_om.shape[1] + 10 and r_om.shape[1] >= 1:
                b_des = base_des[ok_all]
                aug = np.column_stack((b_des, r_om))
                idx_om = list(range(b_des.shape[1], aug.shape[1]))
                y_ok = y[ok_all]
                stat = _hc3_wald(aug, y_ok, idx_om)
                p_boot = float("nan")
                if np.isfinite(stat):
                    b0, *_ = np.linalg.lstsq(b_des, y_ok, rcond=None)
                    fit0 = b_des @ b0
                    e0 = y_ok - fit0
                    sims = []
                    for _ in range(int(draws)):
                        v = rng.choice([-1.0, 1.0], size=e0.size)
                        s = _hc3_wald(aug, fit0 + e0 * v, idx_om)
                        if np.isfinite(s):
                            sims.append(s)
                    if sims:
                        p_boot = (1.0 + sum(1 for s in sims if s >= stat)) / (len(sims) + 1.0)
                    else:
                        p_boot = float(chi2.sf(stat, df=len(idx_om)))
                rows.append(
                    {
                        "outcome": out,
                        "construct": cname,
                        "unit": "(omnibus)",
                        "unit_type": units,
                        "status": "available",
                        "reason": "",
                        "estimate": float(stat),
                        "se": float("nan"),
                        "p_value": p_boot,
                        "p_holm": p_boot,
                        "latent_estimate": float("nan"),
                        "latent_ci_low": float("nan"),
                        "latent_ci_high": float("nan"),
                        "n_used": int(np.sum(ok_all)),
                        "inference": f"hc3_wald_df{len(idx_om)}_wild_bootstrap_{draws}",
                    }
                )

            # Per-unit one-at-a-time HC3 t-tests with Holm adjustment within the block.
            rho_y = float(assoc.reliability_used.get(out, np.nan))
            unit_rows: list[dict[str, Any]] = []
            for j, uname in enumerate(unit_names):
                rj = r_mat[:, j]
                ok_u = np.isfinite(y) & np.all(np.isfinite(base_des), axis=1) & np.isfinite(rj)
                if int(np.sum(ok_u)) < base_des.shape[1] + 5:
                    unit_rows.append(_unavailable_row(out, cname, uname, units, "insufficient complete rows"))
                    continue
                des_u = np.column_stack((base_des[ok_u], rj[ok_u]))
                hc = _hc3_vcov(des_u, y[ok_u])
                if hc is None:
                    unit_rows.append(_unavailable_row(out, cname, uname, units, "singular design"))
                    continue
                coef, cov = hc
                col_idx = des_u.shape[1] - 1
                est = float(coef[col_idx])
                se = float(np.sqrt(max(cov[col_idx, col_idx], 0.0)))
                df_u = max(int(np.sum(ok_u)) - des_u.shape[1], 1)
                pval = float(2.0 * student_t.sf(abs(est / se), df=df_u)) if se > 0 else float("nan")
                lat_est = est / rho_y if units == "component" and np.isfinite(rho_y) and rho_y > 0 else float("nan")
                crit = float(student_t.ppf(0.975, df=df_u))
                lat_lo = (est - crit * se) / rho_y if np.isfinite(lat_est) else float("nan")
                lat_hi = (est + crit * se) / rho_y if np.isfinite(lat_est) else float("nan")
                unit_rows.append(
                    {
                        "outcome": out,
                        "construct": cname,
                        "unit": uname,
                        "unit_type": units,
                        "status": "available",
                        "reason": "",
                        "estimate": est,
                        "se": se,
                        "p_value": pval,
                        "p_holm": float("nan"),
                        "latent_estimate": lat_est,
                        "latent_ci_low": lat_lo,
                        "latent_ci_high": lat_hi,
                        "n_used": int(np.sum(ok_u)),
                        "inference": "hc3_t",
                    }
                )
            raw_ps = [r["p_value"] if r["status"] == "available" else float("nan") for r in unit_rows]
            holm_ps = _holm(raw_ps)
            for r, hp in zip(unit_rows, holm_ps, strict=True):
                r["p_holm"] = hp
            rows.extend(unit_rows)

    return pd.DataFrame(rows, columns=_UNIQUE_COLUMNS)
