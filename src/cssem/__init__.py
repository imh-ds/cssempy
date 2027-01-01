"""cssem: Cross-Fitted Construct-State Structural Equation Modeling.

Python port of the upstream R package `cssem` (https://github.com/imh-ds/cssem,
baseline v0.6.0 commit `8e44457`).
"""

__version__ = "0.0.1"

from cssem.diagnostics import (  # noqa: E402
    MeasurementAssessment,
    item_response_curve,
    measurement_assessment,
    measurement_parameters,
    numerical_diagnostics,
    residual_diagnostics,
    respondent_information,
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
