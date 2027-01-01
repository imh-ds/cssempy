# cssem (`cssempy`)

**Cross-fitted construct-state structural equation modeling for survey data (Python port).**

This repository (`cssempy`) holds the Python package `cssem` (`import cssem`), porting the upstream R package [`cssem`](https://github.com/imh-ds/cssem) (`v0.6.0`, target baseline commit `8e44457`).

> **Status: Pre-alpha scaffold.** The repository structure, packaging, and CI are in place; the porting phases have not started yet.

## Parity goal

The Python package targets close API, methodological, and numerical parity with the R package `cssem`, departing only where R and Python differ fundamentally (for example, string formulas instead of R's unevaluated formula AST, dataclass return objects instead of S3 lists, and isolated `numpy.random.Generator` seeds instead of global `.Random.seed`).

## Installation (once implemented)

```bash
pip install -e ".[dev]"
```

Optional extras:

- `cssem[trees]` — `scikit-learn` for the shallow-tree shadow-gap diagnostic
- `cssem[plot]` — `matplotlib` for plotting helpers

## Repository layout

| Path | Contents |
|---|---|
| `src/cssem/` | Python package source (`import cssem`) and packaged `data/supported_envelope.csv`. |
| `tests/` | Unit tests, parity tests, and golden R fixtures (`tests/fixtures/`). |
| `docs/` | Port notes, R-vs-Python differences, and tutorials. |
| `examples/` | Runnable example scripts. |
| `scripts/` | Developer tooling (including R fixture export scripts). |
| `data/` | Small shipped reference data (`supported_envelope.csv`). |
| `.github/workflows/` | Continuous integration (`ci.yml`). |
| `pyproject.toml`, `LICENSE`, `CHANGELOG.md`, `CITATION.cff` | Package metadata, GPL-3.0-or-later license, changelog, and citation. |

## License

`cssem` is licensed under GPL-3.0-or-later (see [LICENSE](LICENSE)), matching the upstream R package.

## Citation

See [CITATION.cff](CITATION.cff).
