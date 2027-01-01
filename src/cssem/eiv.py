"""Errors-in-variables (EIV) correction, product error covariance, and BCa bootstrap.

Mirrors upstream `R/structure.R` EIV helpers (commit 8e44457, including the
PR #16 coding-invariant full product-term error covariance and Cholesky-metric
eigenvalue shrinkage).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import norm
from scipy.stats import t as student_t

from cssem._rng import child_rng
from cssem.structure_spec import StructuralOutcome, is_interaction, predictor_constructs


def predictor_matrix(scores: pd.DataFrame, predictors: Sequence[str]) -> np.ndarray:
    """Build numeric predictor matrix forming products for ``'A:B'`` terms."""
    if not predictors:
        return np.empty((len(scores), 0), dtype=float)
    cols: list[np.ndarray] = []
    for pred in predictors:
        if is_interaction(pred):
            a, b = predictor_constructs(pred)
            cols.append(
                scores[a].to_numpy(dtype=float, na_value=np.nan)
                * scores[b].to_numpy(dtype=float, na_value=np.nan)
            )
        else:
            cols.append(scores[pred].to_numpy(dtype=float, na_value=np.nan))
    return np.column_stack(cols)


def product_error_covariance(
    scores: pd.DataFrame,
    predictors: Sequence[str],
    error_variance: Mapping[str, float],
    weights: np.ndarray,
) -> np.ndarray:
    """Full coding-invariant error covariance matrix ``D_e`` for linear + product terms.

    Matches R's `.product_error_covariance()` (PR #16):
    - ``cov(err X_a, err X_a X_b) = s_a * E[X_b]``
    - ``cov(err X_a X_c, err X_b X_c) = s_c * E[X_a X_b]`` (a != b)
    - ``var(err X_a X_b) = s_a * E[X_b^2] + s_b * E[X_a^2] - s_a * s_b``
    """
    sw = float(np.sum(weights))
    parts = [predictor_constructs(p) for p in predictors]

    def _avg(name: str) -> float:
        return float(np.sum(weights * scores[name].to_numpy(dtype=float)) / sw)

    def _moment(a: str, b: str) -> float:
        xa = scores[a].to_numpy(dtype=float)
        xb = scores[b].to_numpy(dtype=float)
        return float(np.sum(weights * xa * xb) / sw)

    def _entry(i: int, j: int) -> float:
        a = parts[i]
        b = parts[j]
        if len(a) > len(b):
            a, b = b, a
        if len(b) == 1:
            return float(error_variance[a[0]]) if a[0] == b[0] else 0.0
        if len(a) == 1:
            c = a[0]
            return float(error_variance[c]) * (
                (1.0 if b[0] == c else 0.0) * _avg(b[1])
                + (1.0 if b[1] == c else 0.0) * _avg(b[0])
            )
        total = 0.0
        for k in (0, 1):
            for ell in (0, 1):
                if a[k] == b[ell]:
                    m = a[1 - k]
                    n = b[1 - ell]
                    e_sub = float(error_variance[m]) if m == n else 0.0
                    total += float(error_variance[a[k]]) * (_moment(m, n) - e_sub)
        if set(a) == set(b) and (a[0] == a[1]) == (b[0] == b[1]):
            mult = 2.0 if a[0] == a[1] else 1.0
            total += float(error_variance[a[0]]) * float(error_variance[a[1]]) * mult
        return total

    p = len(predictors)
    out = np.zeros((p, p), dtype=float)
    for i in range(p):
        for j in range(p):
            out[i, j] = _entry(i, j)
    return out


def eiv_coefficients(
    scores: pd.DataFrame,
    outcome: str,
    predictors: Sequence[str],
    reliability: Mapping[str, float],
    weights: np.ndarray | None = None,
    posterior_var: pd.DataFrame | None = None,
    reliability_floor: float = 0.15,
    condition_ratio: float = 0.10,
    error_var: Mapping[str, float] | None = None,
    cross_cov: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Compute naive and Fuller reliability-corrected structural slopes."""
    preds = list(predictors)
    has_product = any(is_interaction(p) for p in preds)
    x_mat = predictor_matrix(scores, preds)
    y = scores[outcome].to_numpy(dtype=float, na_value=np.nan)
    w = np.ones(len(scores), dtype=float) if weights is None else np.asarray(weights, dtype=float)

    use_pv = posterior_var is not None and not has_product
    pv = (
        posterior_var.loc[:, preds].to_numpy(dtype=float, na_value=np.nan)
        if use_pv and posterior_var is not None
        else None
    )

    keep = np.all(np.isfinite(x_mat), axis=1) & np.isfinite(y) & np.isfinite(w)
    x_mat = x_mat[keep, :]
    y = y[keep]
    w = w[keep]
    scores_k = scores.iloc[np.flatnonzero(keep)]
    if pv is not None:
        pv = pv[keep, :]

    na_map = {p: float("nan") for p in preds}
    diag: dict[str, Any] = {
        "n": int(y.size),
        "rank": 0,
        "condition_number": float("nan"),
        "corrected_condition_number": float("nan"),
        "singular": True,
        "correction_shrink": float("nan"),
        "correction_strength": float("nan"),
        "reliability_floor_applied": None,
        "stable": None,
        "message": "Insufficient complete rows for a structural correction.",
    }
    if y.size < len(preds) + 2 or float(np.sum(w)) <= 0.0:
        return {"naive": na_map, "corrected": na_map, "stable": None, "diagnostics": diag}

    sw = float(np.sum(w))
    xbar = np.sum(x_mat * w[:, None], axis=0) / sw
    ybar = float(np.sum(y * w) / sw)
    xc = x_mat - xbar[None, :]
    yc = y - ybar
    szz = ((xc * w[:, None]).T @ xc) / sw
    szy = ((xc * w[:, None]).T @ yc) / sw

    rank = int(np.linalg.matrix_rank(szz))
    cond = float(np.linalg.cond(szz)) if szz.size else float("nan")
    diag["rank"] = rank
    diag["condition_number"] = cond
    diag["singular"] = rank < szz.shape[1] or not np.isfinite(cond)

    try:
        naive_vec = np.linalg.solve(szz, szy)
    except np.linalg.LinAlgError:
        naive_vec = np.full(len(preds), np.nan, dtype=float)
    naive = dict(zip(preds, naive_vec.tolist(), strict=True))

    constructs = (
        list(dict.fromkeys(c for p in preds for c in predictor_constructs(p)))
        if has_product
        else preds
    )
    rel: dict[str, float] = {c: float(reliability.get(c, np.nan)) for c in constructs}

    if has_product:
        score_var: dict[str, float] = {}
        for c in constructs:
            xv = scores_k[c].to_numpy(dtype=float)
            mu = float(np.sum(w * xv) / sw)
            score_var[c] = float(np.sum(w * (xv - mu) ** 2) / sw)
    else:
        score_var = {p: float(szz[i, i]) for i, p in enumerate(preds)}

    if pv is not None:
        err_mean = np.sum(pv * w[:, None], axis=0) / sw
        for i, p in enumerate(preds):
            sig = float(szz[i, i])
            er = float(err_mean[i])
            if np.isfinite(sig) and np.isfinite(er) and (sig + er) > 0:
                rel[p] = sig / (sig + er)

    if error_var is not None:
        for c in constructs:
            ev = float(error_var.get(c, np.nan))
            sv = score_var[c]
            if np.isfinite(ev) and sv > 0:
                rel[c] = 1.0 - ev / sv

    diag["score_var"] = {p: float(szz[i, i]) for i, p in enumerate(preds)}
    diag["outcome_var"] = float(np.sum(w * yc**2) / sw)

    rel_vals = np.array([rel[c] for c in constructs], dtype=float)
    if np.any(~np.isfinite(rel_vals)) or np.any(rel_vals <= 0.0):
        diag["message"] = (
            "A predictor reliability is unavailable or non-positive; "
            "corrected coefficients are omitted."
        )
        return {"naive": naive, "corrected": na_map, "stable": None, "diagnostics": diag}

    effective = {c: max(rel[c], reliability_floor) for c in constructs}
    if has_product:
        err_var_map = {c: (1.0 - effective[c]) * score_var[c] for c in constructs}
        de = product_error_covariance(scores_k, preds, err_var_map, w)
    else:
        de = np.diag([(1.0 - effective[p]) * float(szz[i, i]) for i, p in enumerate(preds)])

    # Metric-invariant eigenvalue safeguard for product models (PR #16).
    ref_mat = szz
    err_part = de
    if has_product:
        try:
            chol = np.linalg.cholesky(szz)
            inv_chol = np.linalg.inv(chol)
            ref_mat = np.eye(szz.shape[0], dtype=float)
            err_part = inv_chol @ de @ inv_chol.T
        except np.linalg.LinAlgError:
            pass

    base = float(np.min(np.linalg.eigvalsh(ref_mat)))
    shrink = 1.0
    if np.isfinite(base):
        for _ in range(25):
            if float(np.min(np.linalg.eigvalsh(ref_mat - shrink * err_part))) >= condition_ratio * base:
                break
            shrink *= 0.8

    corrected_cov = szz - shrink * de
    diag["corrected_condition_number"] = float(np.linalg.cond(corrected_cov)) if corrected_cov.size else float("nan")
    req_strength = float(np.mean([1.0 - min(max(rel[c], 0.0), 1.0) for c in constructs]))
    eff_strength = float(np.mean([shrink * (1.0 - effective[c]) for c in constructs]))
    diag["correction_shrink"] = shrink
    diag["correction_strength"] = (
        float(np.clip(eff_strength / req_strength, 0.0, 1.0)) if req_strength > 0 else 0.0
    )
    diag["reliability_floor_applied"] = any(rel[c] < reliability_floor for c in constructs)

    szy_corr = szy.copy()
    if cross_cov is not None:
        cc = np.array([float(cross_cov.get(p, np.nan)) for p in preds], dtype=float)
        if not np.all(np.isfinite(cc)):
            raise ValueError("cross_cov must be named by every predictor.")
        szy_corr = szy - cc

    try:
        corr_vec = np.linalg.solve(corrected_cov, szy_corr)
    except np.linalg.LinAlgError:
        corr_vec = np.full(len(preds), np.nan, dtype=float)
    stable = all(rel[c] >= reliability_floor for c in constructs) and shrink >= 1.0 - 1e-6
    diag["stable"] = stable
    diag["message"] = (
        "Full errors-in-variables correction was numerically stable."
        if stable
        else "The correction was stabilized by a reliability floor or covariance shrinkage; "
        "this is not an accuracy guarantee."
    )
    return {
        "naive": naive,
        "corrected": dict(zip(preds, corr_vec.tolist(), strict=True)),
        "stable": stable,
        "diagnostics": diag,
    }


def eiv_bootstrap(
    scores: pd.DataFrame,
    outcome: str,
    predictors: Sequence[str],
    reliability: Mapping[str, float],
    replicates: int,
    seed: int | None,
    weights: np.ndarray | None = None,
    posterior_var: pd.DataFrame | None = None,
    error_var: Mapping[str, float] | None = None,
    groups: np.ndarray | None = None,
    cross_cov: Mapping[str, float] | None = None,
) -> np.ndarray | None:
    """Pairs bootstrap (or cluster bootstrap) of EIV-corrected slopes."""
    if replicates < 1:
        return None
    rng = child_rng(seed, 4242)
    n = len(scores)
    preds = list(predictors)
    draws = np.full((replicates, len(preds)), np.nan, dtype=float)
    unit_rows: list[np.ndarray] | None = None
    if groups is not None:
        g_series = pd.Series(groups).astype(str)
        unit_rows = [np.flatnonzero((g_series == g).to_numpy()) for g in pd.unique(g_series)]

    for b in range(replicates):
        if unit_rows is None:
            idx = rng.integers(0, n, size=n)
        else:
            chosen = rng.integers(0, len(unit_rows), size=len(unit_rows))
            idx = np.concatenate([unit_rows[c] for c in chosen])
        res = eiv_coefficients(
            scores.iloc[idx],
            outcome,
            preds,
            reliability,
            weights=None if weights is None else weights[idx],
            posterior_var=None if posterior_var is None else posterior_var.iloc[idx],
            error_var=error_var,
            cross_cov=cross_cov,
        )
        for j, p in enumerate(preds):
            draws[b, j] = res["corrected"][p]
    return draws


def eiv_jackknife(
    scores: pd.DataFrame,
    outcome: str,
    predictors: Sequence[str],
    reliability: Mapping[str, float],
    seed: int | None,
    weights: np.ndarray | None = None,
    posterior_var: pd.DataFrame | None = None,
    blocks: int = 200,
    error_var: Mapping[str, float] | None = None,
    groups: np.ndarray | None = None,
    cross_cov: Mapping[str, float] | None = None,
) -> np.ndarray | None:
    """Leave-one-out or delete-d block jackknife for BCa acceleration."""
    n = len(scores)
    if n < 3:
        return None
    preds = list(predictors)
    if groups is not None:
        g_str = pd.Series(groups).astype(str).to_numpy()
        uniq = list(dict.fromkeys(g_str))
        u_map = {u: i for i, u in enumerate(uniq)}
        unit_ids = np.array([u_map[g] for g in g_str], dtype=int)
        if len(uniq) <= blocks:
            grp = unit_ids
        else:
            rng = child_rng(seed, 4243)
            b_of_u = rng.permutation(np.resize(np.arange(blocks), len(uniq)))
            grp = b_of_u[unit_ids]
    elif n <= blocks:
        grp = np.arange(n, dtype=int)
    else:
        rng = child_rng(seed, 4243)
        grp = rng.permutation(np.resize(np.arange(blocks), n))

    ids = np.unique(grp)
    if ids.size < 3:
        return None
    out = np.full((ids.size, len(preds)), np.nan, dtype=float)
    for r, gid in enumerate(ids):
        keep = grp != gid
        res = eiv_coefficients(
            scores.iloc[np.flatnonzero(keep)],
            outcome,
            preds,
            reliability,
            weights=None if weights is None else weights[keep],
            posterior_var=None if posterior_var is None else posterior_var.iloc[np.flatnonzero(keep)],
            error_var=error_var,
            cross_cov=cross_cov,
        )
        for j, p in enumerate(preds):
            out[r, j] = res["corrected"][p]
    return out


def bca_interval(
    draws: np.ndarray,
    estimate: float,
    jack: np.ndarray | None,
    level: float,
    df: float = float("inf"),
) -> tuple[tuple[float, float], float]:
    """BCa interval stretched to at least ``t(df) * SE`` plus inverted two-sided p-value."""
    d = np.asarray(draws, dtype=float)
    d = d[np.isfinite(d)]
    if d.size == 0 or not np.isfinite(estimate):
        return (float("nan"), float("nan")), float("nan")
    b_n = d.size
    prop = (float(np.sum(d < estimate)) + 0.5 * float(np.sum(d == estimate))) / b_n
    z0 = float(norm.ppf(prop)) if 0.0 < prop < 1.0 else float("inf")

    acc = 0.0
    if jack is not None:
        jk = np.asarray(jack, dtype=float)
        jk = jk[np.isfinite(jk)]
        if jk.size > 2:
            diff = float(np.mean(jk)) - jk
            denom = 6.0 * (float(np.sum(diff**2)) ** 1.5)
            if np.isfinite(denom) and denom > 0:
                acc = float(np.sum(diff**3) / denom)

    se = float(np.std(d, ddof=1)) if b_n > 1 else float("nan")

    def _interval(lvl: float) -> tuple[float, float]:
        probs = np.array([(1.0 - lvl) / 2.0, (1.0 + lvl) / 2.0], dtype=float)
        if np.isfinite(z0):
            z = norm.ppf(probs)
            adj = norm.cdf(z0 + (z0 + z) / (1.0 - acc * (z0 + z)))
            probs = np.where(np.isfinite(adj), adj, probs)
        lo, hi = np.quantile(d, np.clip(probs, 0.0, 1.0))
        lo_f, hi_f = float(lo), float(hi)
        if np.isfinite(se):
            crit = float(student_t.ppf((1.0 + lvl) / 2.0, df)) if np.isfinite(df) else float(norm.ppf((1.0 + lvl) / 2.0))
            target = crit * se
            arm_l = estimate - lo_f
            arm_r = hi_f - estimate
            if np.isfinite(target) and arm_l > 0 and arm_r > 0:
                stretch = max(1.0, target / (0.5 * (arm_l + arm_r)))
                lo_f = estimate - arm_l * stretch
                hi_f = estimate + arm_r * stretch
        return lo_f, hi_f

    ci = _interval(level)
    floor_p = 2.0 / (b_n + 1.0)
    side = 0 if estimate >= 0.0 else 1

    def _reach(alpha: float) -> float:
        end = _interval(1.0 - alpha)[side]
        return end if side == 0 else -end

    hi_val = _reach(floor_p)
    if not np.isfinite(hi_val):
        p_val = float("nan")
    elif hi_val > 0.0:
        p_val = floor_p
    else:
        lo_val = _reach(1.0 - 1e-6)
        if not np.isfinite(lo_val) or lo_val <= 0.0:
            p_val = 1.0
        else:
            p_val = float(brentq(_reach, floor_p, 1.0 - 1e-6, xtol=1e-6))
    return ci, p_val


def corrected_effects_table(
    scores: pd.DataFrame,
    outcome: str,
    selected_shapes: Mapping[str, str],
    reliability: Mapping[str, float],
    replicates: int,
    seed: int | None,
    weights: np.ndarray | None = None,
    posterior_var: pd.DataFrame | None = None,
    level: float = 0.95,
    family: StructuralOutcome | None = None,
    error_var: Mapping[str, float] | None = None,
    groups: np.ndarray | None = None,
    cross_cov: Mapping[str, float] | None = None,
    population: str = "all",
) -> pd.DataFrame:
    """Assemble the EIV-corrected effects table for one structural outcome."""
    preds = list(selected_shapes.keys())
    fam = family or StructuralOutcome()
    if fam.family != "gaussian":
        rows = []
        for p in preds:
            rows.append(
                {
                    "outcome": outcome,
                    "predictor": p,
                    "naive_estimate": float("nan"),
                    "corrected_estimate": float("nan"),
                    "predictor_reliability": float("nan"),
                    "outcome_reliability": float("nan"),
                    "latent_standardized_estimate": float("nan"),
                    "latent_standardized_ci_low": float("nan"),
                    "latent_standardized_ci_high": float("nan"),
                    "corrected_ci_low": float("nan"),
                    "corrected_ci_high": float("nan"),
                    "corrected_se": float("nan"),
                    "corrected_p": float("nan"),
                    "eiv_applicable": False,
                    "eiv_stable": None,
                    "eiv_n": len(scores),
                    "eiv_rank": None,
                    "eiv_condition_number": float("nan"),
                    "eiv_corrected_condition_number": float("nan"),
                    "eiv_singular": None,
                    "correction_shrink": float("nan"),
                    "correction_strength": float("nan"),
                    "reliability_floor_applied": None,
                    "eiv_diagnostic": "Categorical structural outcomes do not support linear EIV correction.",
                    "population": population,
                    "n_used": len(scores),
                }
            )
        return pd.DataFrame(rows)

    fit_eiv = eiv_coefficients(
        scores,
        outcome,
        preds,
        reliability,
        weights=weights,
        posterior_var=posterior_var,
        error_var=error_var,
        cross_cov=cross_cov,
    )
    diag = fit_eiv["diagnostics"]
    rho_y = float(reliability.get(outcome, np.nan))
    boot_draws = (
        eiv_bootstrap(
            scores,
            outcome,
            preds,
            reliability,
            replicates=replicates,
            seed=seed,
            weights=weights,
            posterior_var=posterior_var,
            error_var=error_var,
            groups=groups,
            cross_cov=cross_cov,
        )
        if replicates > 0
        else None
    )
    jack_draws = (
        eiv_jackknife(
            scores,
            outcome,
            preds,
            reliability,
            seed=seed,
            weights=weights,
            posterior_var=posterior_var,
            error_var=error_var,
            groups=groups,
            cross_cov=cross_cov,
        )
        if replicates > 0
        else None
    )
    df_t = max(float(diag["n"]) - float(len(preds)) - 1.0, 1.0)
    rows = []
    for j, p in enumerate(preds):
        shape = selected_shapes[p]
        app = shape in ("linear", "monotone_increasing", "monotone_decreasing", "product")
        if is_interaction(p):
            cons = predictor_constructs(p)
            rel_vals = [float(reliability.get(c, np.nan)) for c in cons]
            rho_p = float(np.prod(rel_vals)) if all(np.isfinite(rel_vals)) else float("nan")
        else:
            rho_p = float(reliability.get(p, np.nan))
        est = float(fit_eiv["corrected"][p]) if app else float("nan")
        naive_est = float(fit_eiv["naive"][p])
        if app and not is_interaction(p) and np.isfinite(est) and np.isfinite(rho_p) and np.isfinite(rho_y) and rho_y > 0:
            scale_lat = float(np.sqrt(rho_p / rho_y))
            lat_est = est * scale_lat
        else:
            scale_lat = float("nan")
            lat_est = float("nan")

        ci_lo = ci_hi = corr_se = corr_p = lat_lo = lat_hi = float("nan")
        if app and boot_draws is not None:
            col_d = boot_draws[:, j]
            fin_d = col_d[np.isfinite(col_d)]
            corr_se = float(np.std(fin_d, ddof=1)) if fin_d.size > 1 else float("nan")
            jk_col = None if jack_draws is None else jack_draws[:, j]
            (ci_lo, ci_hi), corr_p = bca_interval(col_d, est, jk_col, level, df=df_t)
            if np.isfinite(scale_lat):
                lat_lo = ci_lo * scale_lat
                lat_hi = ci_hi * scale_lat

        rows.append(
            {
                "outcome": outcome,
                "predictor": p,
                "naive_estimate": naive_est,
                "corrected_estimate": est,
                "predictor_reliability": rho_p,
                "outcome_reliability": rho_y,
                "latent_standardized_estimate": lat_est,
                "latent_standardized_ci_low": lat_lo,
                "latent_standardized_ci_high": lat_hi,
                "corrected_ci_low": ci_lo,
                "corrected_ci_high": ci_hi,
                "corrected_se": corr_se,
                "corrected_p": corr_p,
                "eiv_applicable": app,
                "eiv_stable": bool(fit_eiv["stable"]) if app and fit_eiv["stable"] is not None else None,
                "eiv_n": int(diag["n"]),
                "eiv_rank": int(diag["rank"]),
                "eiv_condition_number": float(diag["condition_number"]),
                "eiv_corrected_condition_number": float(diag["corrected_condition_number"]),
                "eiv_singular": bool(diag["singular"]),
                "correction_shrink": float(diag["correction_shrink"]),
                "correction_strength": float(diag["correction_strength"]),
                "reliability_floor_applied": diag["reliability_floor_applied"],
                "eiv_diagnostic": str(diag["message"]),
                "population": population,
                "n_used": int(diag["n"]),
            }
        )
    return pd.DataFrame(rows)


def cluster_structure_summary(
    scores: pd.DataFrame,
    cluster_rows: np.ndarray,
    constructs: Sequence[str],
) -> dict[str, Any]:
    """One-way ANOVA intraclass correlation summary per locked construct."""
    groups = pd.Series(cluster_rows).astype(str).to_numpy()
    sizes = pd.Series(groups).value_counts()
    k = int(sizes.size)
    n = int(groups.size)
    m0 = (n - float(np.sum(sizes.to_numpy() ** 2)) / n) / max(k - 1, 1)
    icc: dict[str, float] = {}
    for nm in constructs:
        x = scores[nm].to_numpy(dtype=float, na_value=np.nan)
        if k < 2 or k >= n or not np.all(np.isfinite(x)):
            icc[nm] = float("nan")
            continue
        grand = float(np.mean(x))
        s = pd.DataFrame({"g": groups, "x": x}).groupby("g")["x"]
        means = s.mean()
        cnts = s.count()
        msb = float(np.sum(cnts * (means - grand) ** 2) / (k - 1))
        msw = float(np.sum((x - pd.Series(groups).map(means).to_numpy(dtype=float)) ** 2) / (n - k))
        denom = msb + (m0 - 1.0) * msw
        icc[nm] = max((msb - msw) / denom, 0.0) if np.isfinite(denom) and denom > 0 else float("nan")
    return {
        "n_clusters": k,
        "n_rows": n,
        "mean_cluster_size": n / k if k else float("nan"),
        "min_cluster_size": int(sizes.min()) if k else 0,
        "max_cluster_size": int(sizes.max()) if k else 0,
        "icc": icc,
    }
