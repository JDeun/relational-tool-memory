"""R7395. Independently replay paired displays, calibration and key contrasts."""

import numpy as np


def _validate(route, votes):
    if (
        route.shape != (320, 5)
        or route.dtype.kind not in "iu"
        or not np.array_equal(route[:, :4], list(np.ndindex(40, 2, 2, 2)))
        or not np.array_equal(route[::2, 4], route[1::2, 4])
        or votes.shape != (160, 2, 5)
        or not np.isin(votes, (-1, 0, 1)).all()
    ):
        raise ValueError("Invalid key, display order, or vote layout")


def _sign(value):
    return np.where(abs(value) <= 1e-12, 0, np.sign(value)).astype(np.int8)


def _ridge(hidden, target):
    """Compute the primal ridge readout with a thin SVD on calibration rows."""
    x = hidden.astype(float)
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    if not (np.isfinite(norm) & (norm > 0)).all():
        raise ValueError("Expected a nonempty neutral hidden state")
    x /= norm
    left, singular, right = np.linalg.svd(x[:64], full_matrices=False)
    weight = right.T @ ((left.T @ target) * singular / (singular**2 + 0.1))
    prediction = x @ weight
    first = _sign(prediction[::2] - prediction[1::2])
    return np.column_stack((first, -first))


def verify_votes(route, logits, hidden, selected, votes):
    """Select the first calibration winner and verify all five vote columns."""
    route, logits, hidden, selected, votes = map(
        np.asarray, (route, logits, hidden, selected, votes)
    )
    _validate(route, votes)
    if (
        logits.shape != (23, 320, 2)
        or logits.dtype.kind not in "fiu"
        or not np.isfinite(logits).all()
        or hidden.ndim != 2
        or hidden.shape[0] != 320
        or not hidden.shape[1]
        or hidden.dtype.kind not in "fiu"
        or selected.shape != ()
        or selected.dtype.kind not in "iu"
    ):
        raise ValueError("Invalid key-use evidence")
    margin = logits[..., 0].astype(float) - logits[..., 1].astype(float)
    decisions = _sign(margin[:, ::2] - margin[:, 1::2])
    target = np.where(route[:64, 2] == route[:64, 3], 1, -1)
    # Count two points for a correct key and one for a tied vote.
    best = -1
    for j in range(9):
        first, second = decisions[3 + 2 * j : 5 + 2 * j, :32]
        points = (1 + first * target[::2]).sum() + (1 - second * target[::2]).sum()
        if points > best:
            best, winner = points, j
    if int(selected) != winner:
        raise ValueError("Incorrect calibration winner")
    active = decisions[3 + 2 * winner : 5 + 2 * winner].T
    expected = np.stack(
        (
            np.repeat(decisions[0, :, None], 2, axis=1),
            decisions[1:3].T,
            _ridge(hidden, target),
            active,
            active[:, ::-1],
        ),
        axis=-1,
    )
    if not np.array_equal(votes, expected):
        raise ValueError("Vote differs from the independently reconstructed prediction")


def clean(route, votes):
    """Average over the two possible keys and the two object orderings."""
    route, votes = map(np.asarray, (route, votes))
    _validate(route, votes)
    target = np.where(route[64::2, 2, None] == np.arange(2), 1, -1)
    credit = np.where(votes[32:] == 0, 0.5, votes[32:] == target[..., None])
    return credit.reshape(32, 2, 2, 2, 5).mean((2, 3))
