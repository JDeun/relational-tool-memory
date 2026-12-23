"""Independently read source-conditioned scores without delivery labels."""

import numpy as np


def reconstruct(scores, future):
    """Return predictions by date pool, reader, policy, order and source bit."""
    scores, future = np.asarray(scores), np.asarray(future)
    if (
        scores.shape != (64, 7, 5, 8)
        or scores.dtype.kind not in "fiu"
        or not np.isfinite(scores).all()
    ):
        raise ValueError("Expected finite branch scores for 64 policies")
    if (
        future.shape != (64, 4, 2)
        or future.dtype.kind not in "iu"
        or np.any((future < 0) | (future > 7))
        or np.any(future[..., 0] == future[..., 1])
    ):
        raise ValueError("Expected two distinct offered dates per order")

    # Drop the arithmetic continuation and the damage and restoration branches.
    logits = scores[:, :5, :4].astype(np.float64, copy=False)
    pred = np.empty((2, 5, 64, 4, 2), dtype=np.int64)
    for policy, order in np.ndindex(64, 4):
        # Erase source order. Python's max returns the first index on ties.
        pools = (range(8), sorted(future[policy, order].tolist()))
        off, copy_a, copy_b, explicit_a, explicit_b = logits[policy, :, order]
        copy = (copy_a, copy_b)
        explicit = (explicit_a, explicit_b)
        for bit in (0, 1):
            readers = (
                copy[bit],
                copy[bit] - copy[1 - bit],
                explicit[bit],
                explicit[bit] - explicit[1 - bit],
                off,
            )
            for method, values in enumerate(readers):
                for pool, days in enumerate(pools):
                    pred[pool, method, policy, order, bit] = max(
                        days, key=values.__getitem__
                    )
    return pred
