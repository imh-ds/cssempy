# cssem (`cssempy`)

**Cross-fitted construct-state structural equation modeling for survey data (Python port).**

This repository (`cssempy`) holds the Python package `cssem` (`import cssem`), porting the upstream R package [`cssem`](https://github.com/imh-ds/cssem) (`v0.6.0`, baseline commit `8e44457`).

> **Status: Development port (`0.0.1`, preparing `v0.1.0`).** Phases 0–4 are implemented and verified against 7 golden R fixtures (41 tests passing). See [docs/parity_benchmark.md](docs/parity_benchmark.md) and [docs/backend_differences.md](docs/backend_differences.md) for measured deltas and remaining differences.

## Installation

Core installation (`numpy`, `scipy`, and `pandas` only):

```bash
pip install "git+https://github.com/imh-ds/cssempy.git"
# or from a local clone:
pip install -e .
```

Optional extras:

```bash
pip install -e ".[trees]"     # scikit-learn shallow-tree shadow-gap diagnostic
pip install -e ".[plot]"      # matplotlib plotting helpers
pip install -e ".[all,dev]"   # all extras + pytest & ruff
```

## Quick start

```python
import cssem

survey = cssem.simulate_states(n=150, seed=1)
model = cssem.specify_measurement(
    A=cssem.ordinal("a1", "a2", "a3", "a4"),
    B=cssem.ordinal("b1", "b2", "b3", "b4"),
    folds=3,
)
fit = cssem.fit_states(model, survey, seed=1, iterations=40)

structure = cssem.specify_structure("B ~ linear(A)", order=["A", "B"])
assoc = cssem.associate(fit, structure, seed=2)
print(cssem.effect_ledger(assoc))
```

See [docs/tutorial.md](docs/tutorial.md) and [examples/quickstart.py](examples/quickstart.py) for binary/ordinal outcomes, higher-order and gated constructs, unique effects, mediation, moderation, causal audits, and plotting.

## What is included

- **Measurement (`fit_states`, `score_states`):** ordinal, continuous, mixed-item, manifest, reflective two-level `higher_order()` (nested 1D quadrature + ECME), and skip-logic `gated()` constructs; cross-fitting with optional `workers` multiprocessing; `partial`/`listwise`/`error` missingness; survey weights; `retain_data=False`; sample accounting; provenance; and diagnostics.
- **Structure (`specify_structure`, `associate`):** string-formula parser (`linear`, `auto_monotone`, `monotone_increasing`, `monotone_decreasing`, `smooth`, `A:B`); exact `splines::ns()`-matching natural splines and convex/concave monotone hinges; binary & proportional-odds ordinal logit outcomes with Wald z p-values and clustered sandwich SEs; HC3 curvature test; coding-invariant PR #16 EIV product-term correction + BCa bootstrap; `available`/`complete`/`error` missing policies; `within`/`between` levels; prediction; marginal contrasts; bootstrap; and outer validation.
- **Extensions:** `unique_effects()` (item LOO residuals & component specific factors + wild-bootstrap omnibus), `indirect_effect()`, `conditional_slopes()`, `conditional_indirect_effect()`, `group_comparison()`, and descriptive `measurement_invariance()`.
- **Causal (optional):** `causal_design()` DAG/backdoor audit, `causal_effect()` (`adjusted_eiv`, `adjusted_dml` with PR #18 5-fold splits, `adjusted_ame` with Riesz diagnostic), and `causal_indirect_effect()`.
- **Study planning & plotting:** `study_spec()`, `simulate_study()`, `summarize_study()`, `supported_envelope()`, zero-matplotlib `plot_data()`, and optional `cssem[plot]` renderers.

## Parity & known limits

- All 7 golden R fixtures match closely (`3.82e-14` PR #16 interaction EIV, `1.10e-13` `ns()` projection, `2.60e-07` `polr`, `7.22e-07` weighted sandwich SEs; full table in [docs/parity_benchmark.md](docs/parity_benchmark.md)).
- The pooled constrained least-squares refitter for active `cssem_constraint()` declarations inside `associate()` and `contrast()`/`contrast_spec()` are not yet wired in.
- Deprecated R `cssem_*` aliases and R-only `lavaan`/`seminr` comparators are intentionally omitted.

## Repository layout

| Path | Contents |
|---|---|
| `src/cssem/` | Python package source (`import cssem`) and packaged `data/supported_envelope.csv`. |
| `tests/` | Unit tests, parity tests, and golden R fixtures (`tests/fixtures/`). |
| `docs/` | [tutorial.md](docs/tutorial.md), [backend_differences.md](docs/backend_differences.md), [parity_benchmark.md](docs/parity_benchmark.md), and [port-notes.md](docs/port-notes.md). |
| `examples/` | Runnable example scripts (`quickstart.py`). |
| `scripts/` | Developer tooling (`export_r_fixtures.R`). |
| `data/` | Small shipped reference data (`supported_envelope.csv`). |
| `.github/workflows/` | Continuous integration (`ci.yml`). |
| `pyproject.toml`, `LICENSE`, `CHANGELOG.md`, `CITATION.cff` | Package metadata, GPL-3.0-or-later license, changelog, and citation. |

## License

`cssem` is licensed under GPL-3.0-or-later (see [LICENSE](LICENSE)), matching the upstream R package.

## Citation

See [CITATION.cff](CITATION.cff).
