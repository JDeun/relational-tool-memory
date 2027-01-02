"""Independent R6105 decisions in exact integer units of paired accuracy."""

import numpy as np


def _clear(gain, percent, units=48):
    """Compare a positive threshold and strictly exceed twice the paired SE."""
    n = gain.shape[-1]
    total = gain.sum(axis=-1)
    enough = 100 * total >= percent * n * units
    # For a positive mean, squaring mean > 2 * SE with sample variance
    # yields (n + 3) * sum(gain)^2 > 4 * n * sum(gain^2).
    precise = (n + 3) * total**2 > 4 * n * (gain**2).sum(axis=-1)
    return enough & precise


def _safe(gain):
    return (100 * gain.sum(axis=-1) >= -3 * 12 * 48).all(axis=-1)


def verify(exact):
    """Return independent candidate and reader-specific gates for each model."""
    exact = np.asarray(exact)
    if exact.shape != (2, 5, 4, 28, 12, 4) or exact.dtype != np.bool_:
        raise ValueError("expected boolean source-repair results")

    # Each pair contributes one accuracy per world. The 16 observations in
    # each shorter block are rescaled to match the 48 in the last block.
    blocks = ((0, 4), (4, 8), (8, 12), (12, 16), (16, 28))
    scores = np.stack(
        [
            exact[..., start:stop, :, :].sum(axis=(-3, -1), dtype=np.int64)
            * (12 // (stop - start))
            for start, stop in blocks
        ],
        axis=-2,
    )
    joint = scores[:, 0, 3]
    item_gain = joint - scores[:, 0, 0]
    all_gain = joint - scores[:, 0, 1]
    candidate = (
        _clear(all_gain[:, 2], 10)
        & _clear(item_gain[:, 1], 20)
        & _safe(item_gain[:, [0, 4]])
    )

    # Combine the five worlds inside the pair before testing each reader.
    gain = joint[:, None] - scores[:, 1:, 3]
    better = _clear(gain.sum(axis=-2), 3, units=5 * 48)
    unique = (better & _safe(gain)).all(axis=-1)
    return {"candidate": candidate, "unique": unique}
