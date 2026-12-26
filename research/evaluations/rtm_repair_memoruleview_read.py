"""R8236. Decode signed state predictions directly from candidate scores."""

import numpy as np

# slot, prior, external, noQuery, noHistory, noCheck
_ARMS = (0, 1, 2, 4, 6, 7)


def read(scores, states):
    """Return hard and soft margins per arm, without combining different states."""
    scores, states = np.asarray(scores), np.asarray(states)
    if (
        scores.shape != (2, 128, 2, 8, 8, 8)
        or scores.dtype.kind != "f"
        or not np.isfinite(scores).all()
    ):
        raise ValueError("Expected eight finite floating candidate scores per arm")
    if (
        states.shape != (2, 128, 8)
        or states.dtype.kind not in "iu"
        or not (np.sort(states, axis=-1) == np.arange(8)).all()
    ):
        raise ValueError("Expected each canonical state once per model and wording")

    # Negative then positive rule for each of q, main, partner and equality.
    bits = (states.astype(np.int64, copy=False)[..., None] & [4, 2, 1]) != 0
    q, main, partner = np.moveaxis(2.0 * bits - 1, -1, 0)
    axes = np.stack((q, main, partner, main * partner), axis=-1)
    signs = (axes[..., None] * [-1.0, 1.0]).reshape(2, 128, 8, 8)
    logits = np.take(scores, _ARMS, axis=4).astype(np.float64, copy=False)
    winner = logits.argmax(axis=-1)
    hard = np.take_along_axis(signs[:, :, None], winner, axis=-1)

    # Center each arm independently. An extreme finite score difference
    # may produce -inf and correctly contributes zero posterior mass.
    with np.errstate(over="ignore"):
        weights = np.exp(logits - logits.max(axis=-1, keepdims=True))
    weights /= weights.sum(axis=-1, keepdims=True)
    soft = np.sum(weights * signs[:, :, None, :, None, :], axis=-1)
    soft[np.abs(soft) <= 1e-12] = 0
    return np.stack((hard, soft), axis=-1).reshape(2, 128, 2, 8, 12)
