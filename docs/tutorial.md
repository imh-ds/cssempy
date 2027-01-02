# CS-SEM Python Tutorial

This walkthrough runs an end-to-end analysis with `cssem` (`cssempy`), mirroring the upstream R vignette.

## 1. Simulate data and specify measurement

```python
import cssem

survey = cssem.simulate_states(n=150, seed=1)

model = cssem.specify_measurement(
    A=cssem.ordinal("a1", "a2", "a3", "a4"),
    B=cssem.ordinal("b1", "b2", "b3", "b4"),
    folds=3,
)
print(model)
```

## 2. Check and fit cross-fitted construct states

```python
assert len(cssem.check_model(model)) == 0
fit = cssem.fit_states(model, survey, seed=1, iterations=40)

print(cssem.sample_accounting(fit))
print(cssem.measurement_assessment(fit).constructs)
```

For multi-core machines, pass `workers=4` to parallelize independent fold fits. To omit training item frames from the stored object while keeping scoring and association intact, pass `retain_data=False`.

## 3. Specify and fit the associational structure

```python
structure = cssem.specify_structure("B ~ linear(A)", order=["A", "B"])
assoc = cssem.associate(fit, structure, seed=2, eiv_bootstrap=199)

print(cssem.effect_ledger(assoc))
print(cssem.parameter_table(assoc))
```

## 4. Binary and ordinal logit outcomes

Declare the outcome column with `manifest(..., standardize=False)` to keep its raw 0/1 or whole-number category codes:

```python
import numpy as np

rng = np.random.default_rng(2)
a_raw = survey[["a1", "a2", "a3", "a4"]].astype(float).mean(axis=1)
a_z = ((a_raw - a_raw.mean()) / a_raw.std()).fillna(0.0)
survey["bought"] = rng.binomial(1, 1.0 / (1.0 + np.exp(-a_z)))

cat_model = cssem.specify_measurement(
    A=cssem.ordinal("a1", "a2", "a3", "a4"),
    Bought=cssem.manifest("bought", standardize=False),
    folds=3,
)
cat_fit = cssem.fit_states(cat_model, survey, seed=1, iterations=40, diagnostics=False)
cat_struct = cssem.specify_structure(
    "Bought ~ linear(A)",
    order=["A", "Bought"],
    families={"Bought": cssem.binary_outcome()},
)
cat_assoc = cssem.associate(cat_fit, cat_struct, structural_repeats=1, seed=2)
print(cssem.parameter_table(cat_assoc))
print(cssem.marginal_contrast(cat_assoc, "Bought", "A", values=[-1.0, 1.0]))
```

## 5. Extensions: higher-order, gated, unique effects, mediation, and causal audits

- `cssem.higher_order("C1", "C2", "C3")` — reflective second-order construct estimated jointly by nested 1D quadrature and ECME.
- `cssem.gated(cssem.ordinal("d1", "d2"), given="ask == 1")` — skip-logic construct with per-equation eligible populations.
- `cssem.unique_effects(assoc, outcome="B", construct="A", units="item")` — out-of-fold leave-one-item-out predictive residual tests with HC3 Wald wild-bootstrap omnibus.
- `cssem.indirect_effect(assoc, "X", "Y")` / `cssem.conditional_slopes(...)` / `cssem.group_comparison(...)`.
- `cssem.causal_design(...)` + `cssem.causal_effect(..., estimator="adjusted_eiv" | "adjusted_dml" | "adjusted_ame")` — explicit DAG audit and cross-fitted causal estimands (never inferred automatically).

## 6. Plotting (optional `cssem[plot]`)

```python
df_plot = cssem.plot_data(assoc)  # Always works without matplotlib
ax = cssem.plot(assoc)            # Requires pip install "cssem[plot]"
```
