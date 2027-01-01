# R-to-Python API Contract & Backend Differences

- **Upstream R baseline:** `https://github.com/imh-ds/cssem` v0.6.0 (`origin/main`, commit `8e44457`, 55 files in `R/` after PR #19/#20)
- **Python repository:** `https://github.com/imh-ds/cssempy`
- **Python package / import name:** `cssem` (`src/cssem/`)
- **Design rule:** Maximize API, methodological, and numerical parity with R `cssem`, departing only where R and Python differ fundamentally.

---

## 1. Fundamental R-to-Python Differences

| Area | R `cssem` | Python `cssem` (`cssempy`) | Reason |
|---|---|---|---|
| **Package / repo name** | Repo & package `cssem` | Repo `cssempy`, import `cssem` | Owner decision (`001`). |
| **Structural formulas** | Unevaluated AST (`B ~ linear(A) + A:B`) via `stats::terms(f, specials = ...)` | String formulas (`"B ~ linear(A) + A:B"`) parsed with a dedicated parser | Python has no unevaluated formula AST. |
| **Gated condition formulas** | `given = ~ cond` | `given = "cond"` (string expression evaluated safely against DataFrame columns) | Same reason as above. |
| **Return objects & S3 generics** | Named S3 lists + `print`/`summary`/`coef`/`confint`/`vcov`/`nobs`/`fitted`/`residuals`/`predict`/`plot` | Typed `@dataclass` objects with matching methods (`.summary()`, `.coef()`, `.confint()`, `.vcov()`, `.nobs()`, `.fitted()`, `.residuals()`, `.predict()`, `.plot()`) and `pandas.DataFrame` extractors | Idiomatic Python without mutating global dispatch tables. |
| **Random number generation** | `set.seed(seed)` wrapped by `.preserve_seed()` | Isolated `numpy.random.default_rng(seed)` child streams everywhere (`seed: int | None = 1`) | Never mutates global RNG state; draws are reproducible within Python, not bit-identical to R. |
| **Missing values** | `NA`, `""`, `"NA"` in text columns | `numpy.nan`, `pandas.NA`, `None`, `""`, whitespace, `"NA"` in object/string columns | Preserves R `read.csv()` missing-value contract in [encoder.R](../../cssem/R/encoder.R). |
| **Ordinal categories** | Integer codes or `ordered()` factor preserving raw category values | Integer codes or ordered `pandas.Categorical` preserving raw category values | Never silently remaps categories to positional 0..K-1. |
| **Parallel workers** | `parallel::makePSOCKcluster` (`R/parallel.R`, PR #19/#20) | `concurrent.futures.ProcessPoolExecutor` (`workers: int = 1`) | Standard library cross-platform multiprocessing. |
| **Data frames** | `data.frame` (1-based row indices) | `pandas.DataFrame` (0-based row positions internally; preserves caller index metadata) | Standard Python tabular data model. |
| **Optional comparators & plots** | `Suggests`: `lavaan`, `seminr`, `graphics` | Core: `numpy`, `scipy`, `pandas`; extras: `cssem[trees]` (`scikit-learn`), `cssem[plot]` (`matplotlib`); no runtime `lavaan`/`seminr` | `lavaan` and `seminr` are R-only. |

---

## 2. Numerical Backend Mapping

| Component | R `cssem` | Python `cssem` | Parity Target |
|---|---|---|---|
| **Item encoder (ordinal)** | 31-node grid `seq(-4, 4, length.out = 31)`, graded-response NLL + ridge `0.02 * par[1]^2`, `stats::optim(..., method = "BFGS")` | `np.linspace(-4, 4, 31)`, `scipy.optimize.minimize(..., method="BFGS")` (optional analytic gradient for speed) | `<= 1e-5` on scores, item params, reliability |
| **Item encoder (continuous)** | Closed-form WLS `stats::lm.wfit` | Weighted normal equations / `np.linalg.lstsq` | `<= 1e-8` |
| **Higher-order loading step** | Nested 1D quadrature + ECME (`stats::optimize` / `L-BFGS-B`), prior `(1 - gamma^2)^penalty`, `bound = 0.96` | Same grid + `scipy.optimize.minimize_scalar` / `minimize(..., method="L-BFGS-B")` | `<= 1e-5` |
| **Monotone shape basis** | `.hinge_basis()` (convex+concave at 20/50/80th quantiles) + PGD (1500 iters, tol `1e-8`) | Exact NumPy port | `<= 1e-8` |
| **Natural cubic splines** | `splines::ns()` (QR boundary linearity + tied-knot fallback) | Dedicated natural-cubic-spline helper matching R's `ns()` | `<= 1e-8` |
| **Binary logit** | `stats::glm.fit(..., family = binomial("logit"))` | IRLS / Newton-Raphson in NumPy (zero extra dependency) | `<= 1e-7` coef, SE, Wald p |
| **Ordinal logit (prop. odds)** | `MASS::polr(..., Hess = TRUE, method = "logistic")` | Proportional-odds BFGS + numerical/analytic Hessian matching `polr` parameterization | `<= 1e-5` coef, zeta, SE, Wald p |
| **Weighted categorical SEs** | `.categorical_sandwich_vcov()` (PR #13/#14, clustered when clusters given) | Exact NumPy port | `<= 1e-6` |
| **EIV + product covariance** | Full product-term error covariance + Cholesky-metric eigenvalue shrinkage (PR #16) | Exact NumPy port | `<= 1e-8` |
| **BCa acceleration** | Delete-d block jackknife (max 200 blocks) + `stats::uniroot` | Exact NumPy port + `scipy.optimize.brentq` | `<= 1e-6` (given identical draws) |
| **HC3 curvature & omnibus** | QR-residualized spline columns + HC3 Wald + Bonferroni / wild bootstrap | Exact NumPy/SciPy port | `<= 1e-8` |
| **Shadow-gap tree** | `rpart::rpart(maxdepth=3, minsplit=max(20, floor(0.1*n)), cp=0.01)` | `sklearn.tree.DecisionTreeRegressor` (`cssem[trees]`); document minor `cp` vs `ccp_alpha` difference | Qualitative / directional parity |

---

## 3. Active Public API Surface (Port Scope)

From the 126 exports in upstream `NAMESPACE` (at `8e44457`), **36 deprecated aliases** in `R/deprecated.R` and **3 inline deprecated constructors** (`cssem_effect`, `cssem_model`, `cssem_structure`) are **omitted**. The **R-only validation/comparator harnesses** (`*_manifest`, `validate_*` except `validate_outer`, `benchmark_measurement`, `validation_design`, `validation_report`) are deferred out of the core runtime.

### Phase 1 — Core Measurement & Data
- Declarations: `specify_measurement`, `ordinal`, `continuous`, `mixed_items`, `manifest`, `higher_order`, `gated`
- Preflight & splits: `check_data`, `check_model`, `make_splits`
- Fit & score: `fit_states`, `score_states`
- Measurement diagnostics: `measurement_assessment`, `measurement_parameters`, `item_response_curve`, `residual_diagnostics`, `respondent_information`, `numerical_diagnostics`, `sample_accounting`, `construct_card`, `cssem_provenance`
- Simulation (needed for tests): `simulate_states`

### Phase 2 — Structural Engine, EIV & Inference
- Declarations: `specify_structure`, `structural_outcome`, `binary_outcome`, `ordinal_outcome`, `cssem_constraint`
- Fit & inference: `associate`, `bootstrap_model`, `predict`, `marginal_contrast`, `contrast`, `contrast_spec`
- Validation & comparison: `compare_models`, `validate_outer`, `compare_outer`, `prediction_assessment`, `specification_gap`
- Reporting: `effect_ledger`, `effect_card`, `parameter_table`, `evidence_ledger`, `evidence_report`, `route`

### Phase 3 — Statistical Extensions
- `unique_effects`, `indirect_effect`, `indirect_effect_ledger`, `conditional_slopes`, `conditional_indirect_effect`, `group_comparison`, `measurement_invariance`

### Phase 4 — Causal Layer, Plotting & Study Planning
- Causal: `causal_design`, `causal_edge`, `causal_effect`, `causal_indirect_effect`
- Plotting: `plot_data` (core) + `.plot()` / `matplotlib` helpers (`cssem[plot]`)
- Study planning: `study_spec`, `simulate_study`, `summarize_study`, `supported_envelope`

---

## 4. Parity Testing Policy

1. **Deterministic math (explicit folds, fixed data, no RNG differences):** compare directly against JSON/CSV fixtures exported by `scripts/export_r_fixtures.R` from R `cssem` at `8e44457`.
2. **Stochastic workflows (CV fold selection, bootstrap intervals, wild bootstrap):** pass pre-sampled indices/folds where supported to test exact computation; test end-to-end RNG runs with distribution/directional tolerances.
3. **Never silently fall back:** error cases (fractional ordinal codes, unstandardized categorical outcomes, gate-as-predictor, constrained causal calls, unsupported survey-design fields) must raise explicit `ValueError` exceptions with messages explaining the fix.
