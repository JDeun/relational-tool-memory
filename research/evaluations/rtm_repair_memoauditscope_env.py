"""R8200. Paired simulated audits from the target population and another source."""

import numpy as np


def world(shift):
    """Generate aligned or intermittently reversed reliability on the same draws."""
    if not isinstance(shift, (int, np.integer)) or shift not in (0, 1):
        raise ValueError("Expected shift 0 or 1")
    rng = np.random.default_rng(820001)
    first = rng.integers(3, size=(32, 1))
    u = rng.random((32, 31))
    steps = (u < 0.10).astype(np.int64) + (u < 0.05).astype(np.int64)
    state = np.cumsum(np.concatenate((first, steps), axis=1), axis=1) % 3

    # Consume the same inversion draws in both worlds before generating audits.
    start = rng.integers(2, size=(32, 1))
    flips = rng.random((32, 31)) < 0.0625
    parity = np.cumsum(np.concatenate((start, flips), axis=1), axis=1) % 2
    inversion = (parity == 1) & (shift == 1)
    q = np.array([0.9, 0.5, 0.1])[state]
    b = np.where(inversion, 1 - q, q)
    audit = rng.random((32, 32))
    error = rng.random((32, 32, 8)) >= b[..., None]
    order = np.concatenate([rng.permutation(128) for _ in range(64)])
    return {
        "state": state,
        "inversion": inversion,
        "outside": audit < q,
        "inside": audit < b,
        "error": error.ravel(),
        "order": order,
    }
