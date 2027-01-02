"""cssem: Cross-Fitted Construct-State Structural Equation Modeling.

Python port of the upstream R package `cssem` (https://github.com/imh-ds/cssem,
baseline v0.6.0 commit `8e44457`).
"""

__version__ = "0.0.1"

from cssem.causal import (  # noqa: E402
    CausalDesign,
    CausalEdge,
    CausalEffectResult,
    causal_design,
    causal_edge,
    causal_effect,
    causal_indirect_effect,
)
from cssem.diagnostics import (  # noqa: E402
    MeasurementAssessment,
    item_response_curve,
    measurement_assessment,
    measurement_parameters,
    numerical_diagnostics,
    residual_diagnostics,
    respondent_information,
)
from cssem.downstream import (  # noqa: E402
    ConstraintSpec,
    bootstrap_model,
    compare_models,
    cssem_constraint,
    effect_card,
    evidence_report,
    predict_association,
    route,
    validate_outer,
)
from cssem.effects import (  # noqa: E402
    IndirectEffectResult,
    conditional_indirect_effect,
    conditional_slopes,
    group_comparison,
    indirect_effect,
    indirect_effect_ledger,
    measurement_invariance,
)
from cssem.fit import (  # noqa: E402
    CssemNonconvergenceWarning,
    FitStatesResult,
    construct_card,
    fit_states,
    score_states,
)
from cssem.missing_data import (  # noqa: E402
    ProvenanceRecord,
    SampleAccounting,
    cssem_provenance,
    sample_accounting,
)
from cssem.model import (  # noqa: E402
    ConstructSpec,
    HigherOrderSpec,
    IndicatorSpec,
    MeasurementModel,
    continuous,
    gated,
    higher_order,
    manifest,
    mixed_items,
    ordinal,
    specify_measurement,
)
from cssem.preflight import check_data, check_model  # noqa: E402
from cssem.simulate import simulate_states  # noqa: E402
from cssem.splits import MeasurementSplits, make_splits  # noqa: E402
from cssem.structure import (  # noqa: E402
    AssociationResult,
    FittedShapeModel,
    associate,
    effect_ledger,
    marginal_contrast,
    parameter_table,
)
from cssem.structure_spec import (  # noqa: E402
    StructuralOutcome,
    StructureSpec,
    binary_outcome,
    ordinal_outcome,
    specify_structure,
    structural_outcome,
)
from cssem.study import (  # noqa: E402
    StudySpec,
    simulate_study,
    study_spec,
    summarize_study,
    supported_envelope,
)
from cssem.unique_effects import unique_effects  # noqa: E402
from cssem.visualization import plot, plot_data  # noqa: E402

__all__ = [
    "__version__",
    # Model specification
    "ConstructSpec",
    "HigherOrderSpec",
    "IndicatorSpec",
    "MeasurementModel",
    "ordinal",
    "continuous",
    "mixed_items",
    "manifest",
    "gated",
    "higher_order",
    "specify_measurement",
    # Structural specification
    "StructuralOutcome",
    "StructureSpec",
    "structural_outcome",
    "binary_outcome",
    "ordinal_outcome",
    "specify_structure",
    # Preflight & splits
    "check_model",
    "check_data",
    "MeasurementSplits",
    "make_splits",
    # Measurement fitting & scoring
    "CssemNonconvergenceWarning",
    "FitStatesResult",
    "fit_states",
    "score_states",
    "construct_card",
    # Structural estimation & reporting
    "AssociationResult",
    "FittedShapeModel",
    "associate",
    "effect_ledger",
    "parameter_table",
    "marginal_contrast",
    "ConstraintSpec",
    "cssem_constraint",
    "predict_association",
    "bootstrap_model",
    "compare_models",
    "validate_outer",
    "effect_card",
    "evidence_report",
    "route",
    # Extensions (Phase 3)
    "unique_effects",
    "IndirectEffectResult",
    "indirect_effect",
    "indirect_effect_ledger",
    "conditional_slopes",
    "conditional_indirect_effect",
    "group_comparison",
    "measurement_invariance",
    # Causal (Phase 4)
    "CausalEdge",
    "CausalDesign",
    "CausalEffectResult",
    "causal_edge",
    "causal_design",
    "causal_effect",
    "causal_indirect_effect",
    # Visualization & study planning (Phase 4)
    "plot_data",
    "plot",
    "StudySpec",
    "study_spec",
    "simulate_study",
    "summarize_study",
    "supported_envelope",
    # Diagnostics & accounting
    "MeasurementAssessment",
    "measurement_assessment",
    "measurement_parameters",
    "item_response_curve",
    "residual_diagnostics",
    "respondent_information",
    "numerical_diagnostics",
    "SampleAccounting",
    "sample_accounting",
    "ProvenanceRecord",
    "cssem_provenance",
    # Simulation
    "simulate_states",
]
