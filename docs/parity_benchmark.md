# R-vs-Python Parity Benchmark

Measured against golden reference fixtures exported from **`imh-ds/cssem` v0.6.0 (`origin/main`, commit `8e44457`, R 4.6.0)** via [`scripts/export_r_fixtures.R`](../scripts/export_r_fixtures.R).

- **Python environment:** Python 3.11.9, `numpy 2.4.6`, `scipy 1.17.1`, `pandas 3.1.2`
- **EM settings:** `iterations=200` (400-step cap), `tolerance=1e-4`, explicit fold assignments to remove RNG divergence.

## Numerical parity & Python wall-clock timing

| Scenario | Max score / basis delta | Max estimate / SE delta | Python runtime |
|---|---:|---:|---:|
| `ordinal_basic` (`fit_states` + `associate`) | `1.20e-03` | `3.27e-05` | `3,764 ms` |
| `mixed_missing` (reverse key + `available`-case) | `9.73e-03` | `6.40e-06` | `6,573 ms` |
| `interactions_eiv` (PR #16 coding-invariant EIV) | — | `3.82e-14` | `1,259 ms` |
| `categorical_outcomes` (logit + `marginal_contrast`) | — | `8.04e-06` | `3,361 ms` |
| `survey_weights` (clustered sandwich SEs) | — | `7.22e-07` | `16 ms` |
| `higher_order_gated` (ECME quadrature + gate) | `4.15e-06` | `7.29e-03` | `5,238 ms` |
| `splines_and_polr` (`ns(df=3)` projection / `polr`) | `1.10e-13` | `2.60e-07` | `16 ms` |

## Notes

- **Machine-epsilon parity:** PR #16 interaction EIV (`3.82e-14`) and `splines::ns()` column space (`1.10e-13`) agree to floating-point precision.
- **Optimization stopping deltas:** `mixed_missing` has one construct on a steep discrimination ridge (`a ≈ 5`), where R `optim` and SciPy `BFGS` stop at `tol = 1e-4` with a `9.73e-03` max score delta on two rows while the EIV structural slope agrees to `6.40e-06`.
- **`higher_order_gated`:** All five constructs' locked scores (`C1`, `C2`, `C3`, `H`, and gated `D`) agree within `4.15e-06`; the `7.29e-03` slope delta comes from the slightly different ECME loading stopping point (`L-BFGS-B` in SciPy vs R `optim`) entering the reliability-corrected denominator.
- **Reference R fixture export:** Generating all 7 fixtures sequentially in R 4.6.0 took ~72s total.
- **Known remaining gaps vs R `cssem`:**
  - Pooled constrained least-squares refitter for active `cssem_constraint()` declarations inside `associate()` is not yet wired in.
  - `contrast()` / `contrast_spec()` and R-only validation/comparator harnesses (`lavaan`/`seminr`) are omitted from this release.
