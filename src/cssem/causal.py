"""Explicit causal design audits and cross-fitted causal estimands.

Mirrors upstream `R/causal-design.R`, `R/causal.R`, and `R/causal-mediation.R`
(commit 8e44457, including PR #18 fresh 5-fold DML cross-fitting splits).
Causal interpretations are never asserted automatically; passing a graph audit
does not verify substantive identification assumptions from data alone.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm
from scipy.stats import t as student_t

from cssem._rng import child_rng
from cssem.bases import predict_basis, train_basis
from cssem.design import weighted_mean, weighted_moments
from cssem.eiv import eiv_coefficients
from cssem.gated import refuse_gated_causal, structure_paths
from cssem.structure import AssociationResult, fit_shape_model

_ASSUMPTION_NAMES = (
    "consistency",
    "no_unmeasured_confounding",
    "positivity",
    "measurement_validity",
    "temporal_order",
    "no_exposure_induced_mediator_outcome_confounding",
)

_RIESZ_MAX_ABS_SKEW = 0.5
_RIESZ_MAX_ABS_EXCESS_KURTOSIS = 1.0
_RIESZ_MAX_HETEROSKEDASTICITY_R2 = 0.05


@dataclass(frozen=True)
class CausalEdge:
    """Typed edge (``'causal'`` or ``'associational'``) inside a ``CausalDesign``."""

    source: str
    target: str
    edge_type: str = "causal"


def causal_edge(source: str, target: str, edge_type: str = "causal") -> CausalEdge:
    """Declare one directed causal or undirected associational edge."""
    if edge_type not in ("causal", "associational"):
        raise ValueError("edge_type must be 'causal' or 'associational'.")
    if not source or not target or source == target:
        raise ValueError("Edge endpoints must be distinct non-empty construct names.")
    return CausalEdge(source=source, target=target, edge_type=edge_type)


@dataclass
class CausalDesign:
    """Declared DAG, typed edges, adjustment set, and assumption statuses."""

    nodes: tuple[str, ...]
    edges: pd.DataFrame
    treatment: str
    outcome: str
    adjust: tuple[str, ...]
    assumptions: pd.DataFrame
    is_acyclic: bool
    backdoor_valid: bool
    audit_messages: list[str] = field(default_factory=list)


def _topological_order(nodes: Sequence[str], edges: pd.DataFrame) -> list[str] | None:
    causal = edges[edges["type"] == "causal"]
    indeg = {n: 0 for n in nodes}
    children: dict[str, list[str]] = {n: [] for n in nodes}
    for _, row in causal.iterrows():
        src, dst = str(row["from"]), str(row["to"])
        if src in children and dst in indeg:
            children[src].append(dst)
            indeg[dst] += 1
    queue = [n for n in nodes if indeg[n] == 0]
    order: list[str] = []
    while queue:
        cur = queue.pop(0)
        order.append(cur)
        for nxt in children[cur]:
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                queue.append(nxt)
    return order if len(order) == len(nodes) else None


def _ancestors(causal: pd.DataFrame, targets: Sequence[str]) -> set[str]:
    seen = set(targets)
    frontier = list(seen)
    while frontier:
        cur = frontier.pop()
        parents = causal.loc[causal["to"] == cur, "from"].astype(str).tolist()
        for p in parents:
            if p not in seen:
                seen.add(p)
                frontier.append(p)
    return seen


def _backdoor_separated(
    edges: pd.DataFrame,
    treatment: str,
    outcome: str,
    adjust: Sequence[str],
) -> bool:
    """Check backdoor d-separation via moralized ancestral graph after removing outgoing edges from treatment."""
    causal = edges[(edges["type"] == "causal") & (edges["from"] != treatment)]
    anc = _ancestors(causal, [treatment, outcome, *adjust])
    sub = causal[causal["from"].isin(anc) & causal["to"].isin(anc)]

    adj: dict[str, set[str]] = {n: set() for n in anc}
    parents_of: dict[str, list[str]] = {n: [] for n in anc}
    for _, row in sub.iterrows():
        u, v = str(row["from"]), str(row["to"])
        if u != v:
            adj[u].add(v)
            adj[v].add(u)
            parents_of[v].append(u)
    # Moralize: connect co-parents sharing a common child.
    for ps in parents_of.values():
        for i in range(len(ps)):
            for j in range(i + 1, len(ps)):
                adj[ps[i]].add(ps[j])
                adj[ps[j]].add(ps[i])

    blocked = set(adjust)
    if treatment in blocked or outcome in blocked:
        return False
    visited = {treatment}
    stack = [treatment]
    while stack:
        cur = stack.pop()
        if cur == outcome:
            return False
        for nxt in adj[cur]:
            if nxt not in blocked and nxt not in visited:
                visited.add(nxt)
                stack.append(nxt)
    return True


def causal_design(
    edges: Sequence[CausalEdge],
    treatment: str,
    outcome: str,
    adjust: Sequence[str] = (),
    assumptions: Mapping[str, str] | None = None,
) -> CausalDesign:
    """Create and audit a declared causal DAG and assumption ledger."""
    if not edges:
        raise ValueError("edges must contain at least one CausalEdge.")
    node_list: list[str] = []
    rows = []
    for e in edges:
        if not isinstance(e, CausalEdge):
            raise ValueError("Each edge must be built with causal_edge().")
        for n in (e.source, e.target):
            if n not in node_list:
                node_list.append(n)
        rows.append({"from": e.source, "to": e.target, "type": e.edge_type})
    for req in (treatment, outcome, *adjust):
        if req not in node_list:
            node_list.append(req)
    edge_df = pd.DataFrame(rows)

    adj_set = tuple(dict.fromkeys(adjust))
    a_rows = []
    in_map = dict(assumptions or {})
    unknown = sorted(set(in_map.keys()) - set(_ASSUMPTION_NAMES))
    if unknown:
        raise ValueError(f"Unknown causal assumption(s): {', '.join(unknown)}.")
    for name in _ASSUMPTION_NAMES:
        st = in_map.get(name, "not_assessed")
        if st not in ("assumed", "not_assessed", "violated"):
            raise ValueError(f"Invalid assumption status for '{name}'; use assumed, not_assessed, or violated.")
        a_rows.append(
            {
                "assumption": name,
                "status": st,
                "verification": "not_empirically_verified",
            }
        )
    assump_df = pd.DataFrame(a_rows)

    topo = _topological_order(node_list, edge_df)
    is_acyclic = topo is not None
    backdoor_ok = is_acyclic and _backdoor_separated(edge_df, treatment, outcome, adj_set)
    msgs: list[str] = []
    if not is_acyclic:
        msgs.append("Causal graph contains a directed cycle.")
    if is_acyclic and not backdoor_ok:
        msgs.append(f"Adjustment set {list(adj_set)} does not block all declared backdoor paths.")
    if not msgs:
        msgs.append("Graph audit passed; substantive assumptions remain not empirically verified.")
    return CausalDesign(
        nodes=tuple(node_list),
        edges=edge_df,
        treatment=treatment,
        outcome=outcome,
        adjust=adj_set,
        assumptions=assump_df,
        is_acyclic=is_acyclic,
        backdoor_valid=backdoor_ok,
        audit_messages=msgs,
    )


def _robustness_value(t_value: float, df: float) -> float:
    """Cinelli-Hazlett robustness value (RV_q=1)."""
    if not np.isfinite(t_value) or not np.isfinite(df) or df <= 0:
        return float("nan")
    f = abs(t_value) / float(np.sqrt(df))
    return float(0.5 * (np.sqrt(f**4 + 4.0 * f**2) - f**2))


def _dml_folds(n: int, seed: int | None, groups: np.ndarray | None = None, k: int = 5) -> np.ndarray:
    """Fresh 5-fold cross-fitting splits for flexible causal estimands (PR #18)."""
    if groups is not None and len(groups) == n:
        g_str = pd.Series(groups).astype(str).to_numpy()
        units = list(dict.fromkeys(g_str))
        k_use = min(k, len(units))
        if k_use < 2:
            raise ValueError("Flexible estimands need at least two rows or clusters to split.")
        rng = child_rng(seed, 8181)
        f_u = rng.permutation(np.resize(np.arange(1, k_use + 1, dtype=int), len(units)))
        u_map = dict(zip(units, f_u, strict=True))
        return np.array([u_map[g] for g in g_str], dtype=int)
    k_use = min(k, n)
    if k_use < 2:
        raise ValueError("Flexible estimands need at least two rows or clusters to split.")
    rng = child_rng(seed, 8181)
    return rng.permutation(np.resize(np.arange(1, k_use + 1, dtype=int), n)).astype(int)


def _riesz_diagnostic(
    x_resid: np.ndarray,
    pred_x: np.ndarray,
    weights: np.ndarray | None = None,
) -> dict[str, Any]:
    keep = np.isfinite(x_resid) & np.isfinite(pred_x)
    r = x_resid[keep]
    m = pred_x[keep]
    w = None if weights is None else weights[keep]
    if r.size < 10 or float(np.std(r, ddof=1)) <= 0.0:
        return {
            "skewness": float("nan"),
            "excess_kurtosis": float("nan"),
            "heteroskedasticity_r2": float("nan"),
            "status": "unavailable",
        }
    mu = weighted_mean(r, w)
    if w is None:
        sd = float(np.std(r, ddof=1))
    else:
        _, v = weighted_moments(r, w)
        sd = float(np.sqrt(v)) if np.isfinite(v) and v > 0 else 1.0
    z = (r - mu) / sd
    skew = weighted_mean(z**3, w)
    ex_kurt = weighted_mean(z**4, w) - 3.0
    hetero = 0.0
    if float(np.std(m, ddof=1)) > 0.0:
        r2_vec = r**2
        sw = float(np.sum(w)) if w is not None else float(r.size)
        wt = np.ones(r.size) if w is None else w
        des = np.column_stack((np.ones(m.size), m))
        beta = np.linalg.lstsq(des * np.sqrt(wt)[:, None], r2_vec * np.sqrt(wt), rcond=None)[0]
        yhat = des @ beta
        ybar = float(np.sum(wt * r2_vec) / sw)
        sst = float(np.sum(wt * (r2_vec - ybar) ** 2))
        sse = float(np.sum(wt * (r2_vec - yhat) ** 2))
        hetero = 1.0 - sse / sst if sst > 0 else 0.0
    ok = (
        abs(skew) <= _RIESZ_MAX_ABS_SKEW
        and abs(ex_kurt) <= _RIESZ_MAX_ABS_EXCESS_KURTOSIS
        and hetero <= _RIESZ_MAX_HETEROSKEDASTICITY_R2
    )
    return {
        "skewness": float(skew),
        "excess_kurtosis": float(ex_kurt),
        "heteroskedasticity_r2": float(hetero),
        "status": "consistent" if ok else "questionable",
    }


def _spline_design(train_df: pd.DataFrame, cols: Sequence[str], df: int) -> tuple[np.ndarray, list[Any]]:
    blocks = []
    infos = []
    for c in cols:
        blk, info = train_basis(train_df[c].to_numpy(dtype=float), f"smooth_{df}")
        blocks.append(blk)
        infos.append((c, info))
    mat = np.column_stack((np.ones(len(train_df)), *blocks)) if blocks else np.ones((len(train_df), 1))
    return mat, infos


def _eval_spline_design(test_df: pd.DataFrame, infos: Sequence[tuple[str, Any]]) -> np.ndarray:
    blocks = [predict_basis(test_df[c].to_numpy(dtype=float), info) for c, info in infos]
    return np.column_stack((np.ones(len(test_df)), *blocks)) if blocks else np.ones((len(test_df), 1))


def _fit_wls(x: np.ndarray, y: np.ndarray, weights: np.ndarray | None) -> np.ndarray:
    if weights is None:
        return np.linalg.lstsq(x, y, rcond=None)[0]
    sw = np.sqrt(weights)
    return np.linalg.lstsq(x * sw[:, None], y * sw, rcond=None)[0]


@dataclass
class CausalEffectResult:
    """Result object returned by ``causal_effect()``."""

    treatment: str
    outcome: str
    adjust: tuple[str, ...]
    estimator: str
    estimate: float
    naive_estimate: float
    se: float
    ci_low: float
    ci_high: float
    p_value: float
    robustness_value: float
    identification_strength: float
    label: str
    riesz_diagnostic: dict[str, Any] | None = None
    audit_messages: list[str] = field(default_factory=list)
    n_used: int = 0


def _refuse_higher_order_overlap(assoc: AssociationResult, constructs: Sequence[str], caller: str) -> None:
    model = assoc.fit.model
    if not model.higher_order:
        return
    cset = set(constructs)
    for h, spec in model.higher_order.items():
        if h in cset:
            overlap = sorted(cset & set(spec.components))
            if overlap:
                raise ValueError(
                    f"{caller}() cannot combine higher-order construct '{h}' with its own "
                    f"component '{overlap[0]}': they overlap by construction."
                )


def causal_effect(
    assoc: AssociationResult,
    treatment: str,
    outcome: str,
    adjust: Sequence[str] = (),
    estimator: str = "adjusted_eiv",
    design: CausalDesign | None = None,
    spline_df: int = 5,
    reps: int = 200,
    level: float = 0.95,
    seed: int | None = 1,
) -> CausalEffectResult:
    """Estimate an explicitly declared causal effect on locked scores.

    Supports:
    - ``"adjusted_eiv"``: linear EIV-corrected slope with bootstrap SE & Cinelli-Hazlett RV
    - ``"adjusted_dml"``: cross-fitted partially-linear spline DML (PR #18 fresh 5-fold splits)
    - ``"adjusted_ame"``: cross-fitted doubly-robust average derivative + Riesz diagnostic
    """
    if assoc.constraints is not None and getattr(assoc.constraints, "active", False):
        raise ValueError("causal_effect() refuses associations with active constraints.")
    if assoc.effect_level != "total":
        raise ValueError(f"causal_effect() does not support effect_level='{assoc.effect_level}'; use 'total'.")
    if estimator not in ("adjusted_eiv", "adjusted_dml", "adjusted_ame"):
        raise ValueError("estimator must be 'adjusted_eiv', 'adjusted_dml', or 'adjusted_ame'.")

    adj = tuple(dict.fromkeys(adjust))
    involved = [treatment, outcome, *adj]
    refuse_gated_causal(assoc.fit.model, involved, "causal_effect")
    _refuse_higher_order_overlap(assoc, involved, "causal_effect")

    for c in involved:
        if c not in assoc.scores.columns:
            raise ValueError(f"Construct '{c}' is not present in association scores.")

    ok = assoc.scores.loc[:, involved].apply(lambda s: np.isfinite(s)).all(axis=1).to_numpy(dtype=bool)
    sc = assoc.scores.loc[ok].reset_index(drop=True)
    w = None if assoc.design_weights is None else assoc.design_weights[ok]
    grp = None if assoc.cluster_rows is None else assoc.cluster_rows[ok]
    n = len(sc)
    if n < len(adj) + 5:
        raise ValueError("Insufficient complete rows to estimate causal_effect().")

    msgs: list[str] = []
    label = "declared_causal"
    if design is not None:
        msgs.extend(design.audit_messages)
        if not design.is_acyclic or not design.backdoor_valid:
            label = "associational_audit_failed"

    z_crit = float(norm.ppf((1.0 + level) / 2.0))

    if estimator == "adjusted_eiv":
        preds = [treatment, *adj]
        res = eiv_coefficients(sc, outcome, preds, assoc.reliability_used, weights=w)
        naive_est = float(res["naive"][treatment])
        est = float(res["corrected"][treatment])
        rng = child_rng(seed, 8282)
        draws = np.full(reps, np.nan, dtype=float)
        for b in range(reps):
            idx = rng.integers(0, n, size=n)
            rb = eiv_coefficients(
                sc.iloc[idx], outcome, preds, assoc.reliability_used,
                weights=None if w is None else w[idx],
            )
            draws[b] = float(rb["corrected"][treatment])
        fin = draws[np.isfinite(draws)]
        se = float(np.std(fin, ddof=1)) if fin.size > 1 else float("nan")
        df_t = max(n - len(preds) - 1, 1)
        t_val = est / se if np.isfinite(se) and se > 0 else float("nan")
        p_val = float(2.0 * student_t.sf(abs(t_val), df=df_t)) if np.isfinite(t_val) else float("nan")
        ci_lo = est - z_crit * se if np.isfinite(se) else float("nan")
        ci_hi = est + z_crit * se if np.isfinite(se) else float("nan")
        rv = _robustness_value(t_val, float(df_t))
        return CausalEffectResult(
            treatment=treatment,
            outcome=outcome,
            adjust=adj,
            estimator=estimator,
            estimate=est,
            naive_estimate=naive_est,
            se=se,
            ci_low=ci_lo,
            ci_high=ci_hi,
            p_value=p_val,
            robustness_value=rv,
            identification_strength=float("nan"),
            label=label,
            audit_messages=msgs,
            n_used=n,
        )

    folds = _dml_folds(n, seed, groups=grp, k=5)
    wt = np.ones(n, dtype=float) if w is None else w
    x_obs = sc[treatment].to_numpy(dtype=float)

    if estimator == "adjusted_dml":
        x_res = np.full(n, np.nan, dtype=float)
        y_res = np.full(n, np.nan, dtype=float)
        for k in sorted(int(v) for v in np.unique(folds)):
            tr = folds != k
            te = folds == k
            tr_df = sc.iloc[np.flatnonzero(tr)]
            te_df = sc.iloc[np.flatnonzero(te)]
            dx_tr, infos = _spline_design(tr_df, adj, spline_df)
            dx_te = _eval_spline_design(te_df, infos)
            bx = _fit_wls(dx_tr, tr_df[treatment].to_numpy(dtype=float), None if w is None else w[tr])
            by = _fit_wls(dx_tr, tr_df[outcome].to_numpy(dtype=float), None if w is None else w[tr])
            x_res[te] = te_df[treatment].to_numpy(dtype=float) - dx_te @ bx
            y_res[te] = te_df[outcome].to_numpy(dtype=float) - dx_te @ by
        keep = np.isfinite(x_res) & np.isfinite(y_res)
        xr, yr, wk = x_res[keep], y_res[keep], wt[keep]
        denom = float(np.sum(wk * xr**2))
        theta = float(np.sum(wk * xr * yr) / denom) if denom > 0 else float("nan")
        score = xr * (yr - theta * xr)
        se = float(np.sqrt(np.sum((wk**2) * (score**2))) / denom) if denom > 0 else float("nan")
        t_val = theta / se if np.isfinite(se) and se > 0 else float("nan")
        p_val = float(2.0 * norm.sf(abs(t_val))) if np.isfinite(t_val) else float("nan")
        var_x = float(np.var(x_obs[keep], ddof=1)) if np.sum(keep) >= 2 else float("nan")
        strength = float(np.clip(weighted_mean(xr**2, wk) / var_x, 0.0, 1.0)) if np.isfinite(var_x) and var_x > 0 else 0.0
        return CausalEffectResult(
            treatment=treatment,
            outcome=outcome,
            adjust=adj,
            estimator=estimator,
            estimate=theta,
            naive_estimate=theta,
            se=se,
            ci_low=theta - z_crit * se if np.isfinite(se) else float("nan"),
            ci_high=theta + z_crit * se if np.isfinite(se) else float("nan"),
            p_value=p_val,
            robustness_value=_robustness_value(t_val, float(max(int(np.sum(keep)) - spline_df * len(adj) - 2, 1))),
            identification_strength=strength,
            label=label,
            audit_messages=msgs,
            n_used=int(np.sum(keep)),
        )

    # adjusted_ame: doubly-robust average derivative with Riesz diagnostic.
    score_vec = np.full(n, np.nan, dtype=float)
    x_res = np.full(n, np.nan, dtype=float)
    pred_x = np.full(n, np.nan, dtype=float)
    step = 1e-3
    for k in sorted(int(v) for v in np.unique(folds)):
        tr = folds != k
        te = folds == k
        tr_df = sc.iloc[np.flatnonzero(tr)]
        te_df = sc.iloc[np.flatnonzero(te)]
        w_tr = None if w is None else w[tr]
        dx_tr, infos_c = _spline_design(tr_df, adj, spline_df)
        dx_te = _eval_spline_design(te_df, infos_c)
        bx = _fit_wls(dx_tr, tr_df[treatment].to_numpy(dtype=float), w_tr)
        px = dx_te @ bx
        pred_x[te] = px
        xr_te = te_df[treatment].to_numpy(dtype=float) - px
        x_res[te] = xr_te
        r_var = weighted_mean((tr_df[treatment].to_numpy(dtype=float) - dx_tr @ bx) ** 2, w_tr)
        if not np.isfinite(r_var) or r_var <= 1e-12:
            continue

        dy_tr, infos_y = _spline_design(tr_df, [treatment, *adj], spline_df)
        by = _fit_wls(dy_tr, tr_df[outcome].to_numpy(dtype=float), w_tr)
        dy_te = _eval_spline_design(te_df, infos_y)
        te_hi = te_df.copy()
        te_lo = te_df.copy()
        te_hi[treatment] = te_hi[treatment].to_numpy(dtype=float) + step
        te_lo[treatment] = te_lo[treatment].to_numpy(dtype=float) - step
        deriv = (_eval_spline_design(te_hi, infos_y) @ by - _eval_spline_design(te_lo, infos_y) @ by) / (2.0 * step)
        y_resid = te_df[outcome].to_numpy(dtype=float) - dy_te @ by
        score_vec[te] = deriv + (xr_te / r_var) * y_resid

    keep = np.isfinite(score_vec)
    riesz = _riesz_diagnostic(x_res[keep], pred_x[keep], None if w is None else w[keep])
    if riesz["status"] != "consistent":
        label = "associational_riesz_questionable"
        msgs.append("Riesz diagnostic is not 'consistent'; interpret average derivative cautiously.")
    sk = score_vec[keep]
    wk = wt[keep]
    est = float(np.sum(wk * sk) / np.sum(wk)) if sk.size else float("nan")
    var_s = float(np.sum((wk**2) * ((sk - est) ** 2)) / (np.sum(wk) ** 2)) if sk.size > 1 else float("nan")
    se = float(np.sqrt(max(var_s, 0.0))) if np.isfinite(var_s) else float("nan")
    t_val = est / se if np.isfinite(se) and se > 0 else float("nan")
    p_val = float(2.0 * norm.sf(abs(t_val))) if np.isfinite(t_val) else float("nan")
    var_x = float(np.var(x_obs[keep], ddof=1)) if np.sum(keep) >= 2 else float("nan")
    strength = float(np.clip(weighted_mean(x_res[keep] ** 2, wk) / var_x, 0.0, 1.0)) if np.isfinite(var_x) and var_x > 0 else 0.0
    return CausalEffectResult(
        treatment=treatment,
        outcome=outcome,
        adjust=adj,
        estimator=estimator,
        estimate=est,
        naive_estimate=est,
        se=se,
        ci_low=est - z_crit * se if np.isfinite(se) else float("nan"),
        ci_high=est + z_crit * se if np.isfinite(se) else float("nan"),
        p_value=p_val,
        robustness_value=_robustness_value(t_val, float(max(int(np.sum(keep)) - 2, 1))),
        identification_strength=strength,
        label=label,
        riesz_diagnostic=riesz,
        audit_messages=msgs,
        n_used=int(np.sum(keep)),
    )


def causal_indirect_effect(
    assoc: AssociationResult,
    x: str,
    y: str,
    design: CausalDesign | None = None,
    delta: float = 1.0,
    reps: int = 200,
    level: float = 0.95,
    seed: int | None = 1,
) -> pd.DataFrame:
    """Explicitly declared causal mediation decomposition under the sequential ignorability audit."""
    if assoc.constraints is not None and getattr(assoc.constraints, "active", False):
        raise ValueError("causal_indirect_effect() refuses associations with active constraints.")
    paths = structure_paths(assoc.structure, x, y)
    if not paths:
        raise ValueError(f"No directed path connects '{x}' to '{y}'.")
    involved = list(dict.fromkeys(node for path in paths for node in path))
    refuse_gated_causal(assoc.fit.model, involved, "causal_indirect_effect")
    _refuse_higher_order_overlap(assoc, involved, "causal_indirect_effect")

    from cssem.effects import indirect_effect

    res = indirect_effect(assoc, x, y, delta=delta, reps=reps, level=level, seed=seed)
    tbl = res.table.copy()
    tbl["causal_label"] = (
        "declared_causal_mediation"
        if design is not None and design.is_acyclic and design.backdoor_valid
        else "associational_requires_valid_design"
    )
    return tbl


def _unused_fit_shape_model_marker() -> Any:
    return fit_shape_model
