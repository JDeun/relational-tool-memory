"""Independent signed decoding of candidate scores at each displayed state."""

import numpy as np

# Candidate rows in negative, positive pairs. Columns are canonical states
# 000 through 111, with quantity first and partner change last.
_RULES = np.array(
    [
        [1, 1, 1, 1, -1, -1, -1, -1],
        [-1, -1, -1, -1, 1, 1, 1, 1],
        [1, 1, -1, -1, 1, 1, -1, -1],
        [-1, -1, 1, 1, -1, -1, 1, 1],
        [1, -1, 1, -1, 1, -1, 1, -1],
        [-1, 1, -1, 1, -1, 1, -1, 1],
        [-1, 1, 1, -1, -1, 1, 1, -1],
        [1, -1, -1, 1, 1, -1, -1, 1],
    ],
    dtype=np.float64,
)


def replay(scores, states):
    """Return interleaved hard and soft margins, with no cross-state pooling."""
    if (
        scores.shape != (2, 128, 2, 8, 8, 8)
        or scores.dtype.kind != "f"
        or not np.isfinite(scores).all()
    ):
        raise ValueError("Expected finite candidate scores for each state and arm")
    if (
        states.shape != (2, 128, 8)
        or states.dtype.kind not in "iu"
        or not ((0 <= states) & (states < 8)).all()
    ):
        raise ValueError("Invalid canonical state indices")

    out = np.empty((2, 128, 2, 8, 12), dtype=np.float64)
    index = states[:, :, None, :]
    votes = _RULES.T[index]
    for i, arm in enumerate((0, 1, 2, 4, 6, 7)):
        row = scores[..., arm, :].astype(np.float64, copy=False)
        winner = row.argmax(axis=-1)
        out[..., 2 * i] = _RULES[winner, index]
        weight = np.exp(row - row.max(axis=-1, keepdims=True))
        average = (votes * weight).sum(axis=-1) / weight.sum(axis=-1)
        out[..., 2 * i + 1] = np.where(np.abs(average) <= 1e-12, 0, average)
    return out
