# R-to-Python port notes

- **Upstream R repo:** `https://github.com/imh-ds/cssem`
- **Target parity baseline:** `v0.6.0` (`origin/main`, commit `8e44457`)
- **Python repo:** `https://github.com/imh-ds/cssempy`
- **Python package / import name:** `cssem` (`src/cssem/`)

## Parity principles

1. Keep function names, argument names, defaults, and numerical behavior aligned with R `cssem` wherever Python supports it cleanly.
2. Depart only where R and Python differ fundamentally:
   - String formulas (e.g., `"B ~ linear(A) + A:B"`) instead of R unevaluated formula ASTs.
   - Dataclasses / typed objects (with DataFrame accessors) instead of R S3 lists.
   - Isolated `numpy.random.default_rng(seed)` generators instead of global `.Random.seed` mutation.
   - Zero-based indexing internally while preserving raw ordinal category values.
3. Omit the 36 deprecated v0.4 `cssem_*` aliases from `R/deprecated.R`.
4. Omit R-only `lavaan` / `seminr` comparator engines from the runtime package; keep R cross-checks in `scripts/` and `tests/fixtures/`.
