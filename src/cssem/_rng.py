"""Isolated random number generation helpers for cssem.

R's `.preserve_seed()` ensures fitting, simulation, and bootstrap routines
never mutate the caller's global `.Random.seed`. In Python we achieve the same
guarantee structurally by creating local `numpy.random.Generator` instances
from explicit seeds everywhere rather than calling global `np.random` APIs.
"""

from __future__ import annotations

import numpy as np


def make_rng(seed: int | None = 1) -> np.random.Generator:
    """Return an isolated NumPy random generator for the given seed.

    Parameters
    ----------
    seed:
        Non-negative integer seed for reproducible streams, or ``None`` for
        OS entropy.

    Returns
    -------
    numpy.random.Generator
        Fresh generator instance isolated from any global RNG state.
    """
    if seed is not None:
        if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
            raise ValueError("seed must be a non-negative integer or None.")
        seed = int(seed)
        if seed < 0:
            raise ValueError("seed must be a non-negative integer or None.")
    return np.random.default_rng(seed)


def child_rng(seed: int | None, offset: int) -> np.random.Generator:
    """Derive a deterministic child generator offset from a base seed."""
    if seed is None:
        return np.random.default_rng()
    return make_rng(int(seed) + int(offset))
