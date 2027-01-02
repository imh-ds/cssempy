"""Phase 4 tests: causal design/estimands, visualization, and study planning."""

import numpy as np
import pandas as pd
import pytest

import cssem


def _make_causal_assoc() -> cssem.AssociationResult:
    rng = np.random.default_rng(101)
    n = 240
    c = rng.normal(size=n)
    x = 0.5 * c + rng.normal(0.0, 0.85, size=n)
    m = 0.55 * x + 0.3 * c + rng.normal(0.0, 0.7, size=n)
    y = 0.4 * x + 0.5 * m + 0.45 * c + rng.normal(0.0, 0.6, size=n)
    df = pd.DataFrame(
        {
            "c": c,
            "x1": x + rng.normal(0.0, 0.4, size=n),
            "x2": x + rng.normal(0.0, 0.4, size=n),
            "m1": m + rng.normal(0.0, 0.4, size=n),
            "m2": m + rng.normal(0.0, 0.4, size=n),
            "y1": y + rng.normal(0.0, 0.4, size=n),
            "y2": y + rng.normal(0.0, 0.4, size=n),
        }
    )
    model = cssem.specify_measurement(
        C=cssem.manifest("c"),
        X=cssem.continuous("x1", "x2"),
        M=cssem.continuous("m1", "m2"),
        Y=cssem.continuous("y1", "y2"),
        folds=3,
    )
    fit = cssem.fit_states(model, df, seed=1, iterations=40, diagnostics=False)
    struct = cssem.specify_structure(
        "M ~ linear(X) + linear(C)",
        "Y ~ linear(X) + linear(M) + linear(C)",
        order=["C", "X", "M", "Y"],
    )
    return cssem.associate(fit, struct, structural_repeats=1, seed=2)


def test_causal_design_audit_and_cycle_detection() -> None:
    good = cssem.causal_design(
        edges=[
            cssem.causal_edge("C", "X"),
            cssem.causal_edge("C", "Y"),
            cssem.causal_edge("X", "M"),
            cssem.causal_edge("M", "Y"),
            cssem.causal_edge("X", "Y"),
        ],
        treatment="X",
        outcome="Y",
        adjust=["C"],
        assumptions={"no_unmeasured_confounding": "assumed"},
    )
    assert good.is_acyclic is True
    assert good.backdoor_valid is True

    # Missing confounder C fails backdoor check.
    bad = cssem.causal_design(
        edges=[
            cssem.causal_edge("C", "X"),
            cssem.causal_edge("C", "Y"),
            cssem.causal_edge("X", "Y"),
        ],
        treatment="X",
        outcome="Y",
        adjust=[],
    )
    assert bad.is_acyclic is True
    assert bad.backdoor_valid is False

    # Cycle fails acyclicity check.
    cyc = cssem.causal_design(
        edges=[cssem.causal_edge("X", "Y"), cssem.causal_edge("Y", "X")],
        treatment="X",
        outcome="Y",
    )
    assert cyc.is_acyclic is False
    assert cyc.backdoor_valid is False


def test_causal_effect_all_three_estimators_and_indirect() -> None:
    assoc = _make_causal_assoc()
    design = cssem.causal_design(
        edges=[
            cssem.causal_edge("C", "X"),
            cssem.causal_edge("C", "Y"),
            cssem.causal_edge("C", "M"),
            cssem.causal_edge("X", "M"),
            cssem.causal_edge("M", "Y"),
            cssem.causal_edge("X", "Y"),
        ],
        treatment="X",
        outcome="Y",
        adjust=["C"],
    )

    eiv = cssem.causal_effect(assoc, "X", "Y", adjust=["C"], estimator="adjusted_eiv", design=design, reps=60, seed=1)
    assert eiv.label == "declared_causal"
    assert eiv.estimate > 0.2 and eiv.se > 0 and 0.0 < eiv.robustness_value < 1.0

    dml = cssem.causal_effect(assoc, "X", "Y", adjust=["C"], estimator="adjusted_dml", design=design, seed=1)
    assert dml.estimate > 0.2 and dml.se > 0 and 0.0 <= dml.identification_strength <= 1.0

    ame = cssem.causal_effect(assoc, "X", "Y", adjust=["C"], estimator="adjusted_ame", design=design, seed=1)
    assert ame.estimate > 0.2 and ame.se > 0
    assert ame.riesz_diagnostic is not None
    assert ame.riesz_diagnostic["status"] in ("consistent", "questionable")

    cind = cssem.causal_indirect_effect(assoc, "X", "Y", design=design, reps=40, seed=1)
    assert (cind["causal_label"] == "declared_causal_mediation").all()


def test_causal_refuses_gated_construct() -> None:
    rng = np.random.default_rng(1)
    n = 90
    ask = rng.integers(0, 2, size=n)
    df = pd.DataFrame(
        {
            "ask": ask,
            "x1": rng.normal(size=n),
            "x2": rng.normal(size=n),
            "d1": np.where(ask == 1, rng.normal(size=n), np.nan),
            "d2": np.where(ask == 1, rng.normal(size=n), np.nan),
        }
    )
    m = cssem.specify_measurement(
        X=cssem.continuous("x1", "x2"),
        D=cssem.gated(cssem.continuous("d1", "d2"), given="ask == 1"),
        folds=3,
    )
    fit = cssem.fit_states(m, df, seed=1, iterations=20, diagnostics=False)
    assoc = cssem.associate(fit, cssem.specify_structure("D ~ linear(X)", order=["X", "D"]), structural_repeats=1)
    with pytest.raises(ValueError, match="does not support gated"):
        cssem.causal_effect(assoc, "X", "D")


def test_plot_data_and_matplotlib_renderers() -> None:
    assoc = _make_causal_assoc()
    pd_fit = cssem.plot_data(assoc.fit)
    assert {"construct", "reliability", "stability"}.issubset(pd_fit.columns)
    pd_curve = cssem.plot_data(assoc, outcome="Y", predictor="X")
    assert len(pd_curve) == 50

    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ax1 = cssem.plot(assoc.fit)
    assert ax1 is not None
    ax2 = cssem.plot(assoc, outcome="Y", predictor="X")
    assert ax2 is not None
    ind = cssem.indirect_effect(assoc, "X", "Y", reps=20, seed=1)
    ax3 = cssem.plot(ind)
    assert ax3 is not None
    plt.close("all")


def test_study_planning_and_supported_envelope() -> None:
    env = cssem.supported_envelope()
    assert isinstance(env, pd.DataFrame) and len(env) >= 1

    spec = cssem.study_spec(
        scenarios=pd.DataFrame([{"scenario": "s1", "beta": 0.5}]),
        sample_sizes=[50],
        generate=lambda scen, n, seed: pd.DataFrame(
            {"x": (x := np.random.default_rng(seed).normal(size=n)), "y": scen["beta"] * x + np.random.default_rng(seed + 1).normal(size=n)}
        ),
        truth=lambda scen, n: {"slope": float(scen["beta"])},
        analyze=lambda data, scen, seed: pd.DataFrame(
            [{"estimand": "slope", "estimate": float(np.cov(data["x"], data["y"], ddof=1)[0, 1] / np.var(data["x"], ddof=1)), "ci_low": 0.0, "ci_high": 1.0}]
        ),
        metadata={"description": "Mini smoke study", "analysis_scope": "unit test"},
    )
    res = cssem.simulate_study(spec, reps=5, seed=1)
    summary = cssem.summarize_study(res)
    assert len(summary) == 1
    assert summary["reps_ok"].iloc[0] == 5
    assert abs(float(summary["bias"].iloc[0])) < 0.25
