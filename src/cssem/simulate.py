"""Synthetic manifestation-construct data generator.

Mirrors upstream `R/simulate.R::simulate_states()` (commit 8e44457).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from cssem._rng import make_rng


def simulate_states(
    n: int = 400,
    items: int = 4,
    loading: float = 0.8,
    missing: float = 0.05,
    local_dependence: float = 0.0,
    cross_loading: float = 0.0,
    seed: int | None = 1,
) -> pd.DataFrame:
    """Simulate two latent constructs with ordinal 1-4 item blocks.

    Known latent construct states are stored in ``df.attrs["truth"]`` as a
    two-column ``pandas.DataFrame`` with columns ``["A", "B"]``.
    """
    if n < 1 or items < 2:
        raise ValueError("n must be >= 1 and items must be >= 2.")
    rng = make_rng(seed)
    z1 = rng.standard_normal(n)
    z2 = rng.standard_normal(n)
    error_sd = float(np.sqrt(max(0.05, 1.0 - loading**2)))
    breaks = np.array([-np.inf, -1.0, -0.2, 0.5, np.inf])

    def _make_block(z: np.ndarray, other: np.ndarray, prefix: str) -> dict[str, pd.Series]:
        shared_residual = rng.standard_normal(n)
        block: dict[str, pd.Series] = {}
        for j in range(items):
            eta = loading * z + cross_loading * other + rng.normal(0.0, error_sd, size=n)
            if j in (0, 1):
                eta = eta + local_dependence * shared_residual
            codes = np.digitize(eta, breaks[1:-1], right=True) + 1  # 1..4 matching R cut()
            series = pd.Series(codes, dtype="Int64")
            miss_mask = rng.random(n) < missing
            if np.any(miss_mask):
                series.loc[miss_mask] = pd.NA
            block[f"{prefix}{j + 1}"] = series
        return block

    cols: dict[str, pd.Series] = {}
    cols.update(_make_block(z1, z2, "a"))
    cols.update(_make_block(z2, z1, "b"))
    df = pd.DataFrame(cols)
    df.attrs["truth"] = pd.DataFrame({"A": z1, "B": z2})
    return df
