"""R7224. Independently count trusted calibration tables and replay label edits."""

from collections import defaultdict

import numpy as np

_ROWS = tuple((k, n) for k in range(17) for n in range(17 - k))
_RATES = (20, 25, 40, 55, 60, 70)  # Marginal error probabilities in units of 1/200.
_FLIPS = np.array(((0, 0), (1, 1), (1, 0), (0, 1)), np.int8)
_CODE = np.array(((0, 3), (2, 1)), np.int8)


def _counts(rate):
    """Propagate integer frequencies through sixteen pairs of inspections."""
    paths = {(0, 0): 1}
    for _ in range(16):
        updated = defaultdict(int)
        for (k, n), count in paths.items():
            updated[k, n] += (184 - rate) * count
            updated[k + 1, n] += 32 * count
            updated[k, n + 1] += (rate - 16) * count
        paths = updated
    if sum(paths.values()) != 200**16:
        raise ValueError("Calibration lost probability mass")
    return [paths[key] for key in _ROWS]


def calibrate():
    """Return the six sampling distributions and equal-prior posterior means."""
    counts = [_counts(p) for p in _RATES]
    mass = np.array([[x / 200**16 for x in row] for row in counts])
    estimate = np.array(
        [
            (a + 2 * b + 3 * c) / (10 * (a + b + c))
            for a, b, c in zip(counts[0], counts[2], counts[4], strict=True)
        ]
    )
    return mass, estimate


def _likelihoods(estimate, copy):
    # Entries are proportional to each particular response pair, ordered
    # by zero, one and two mistakes. A single mistake has two arrangements.
    law = np.empty((153, 4, 3))
    for row, (k, n) in enumerate(_ROWS):
        c = copy[k]
        p = estimate[row]
        wrong = 21 * (2 * n + 1) / (2 * (17 - k))
        law[row] = (
            (18, 2, 3),
            (16 + 4 * c, 4 - 4 * c, 1 + 4 * c),
            (23 - 25 * p, 2, 25 * p - 2),
            (21 - wrong, 2, wrong),
        )
    return law


def states(q, estimate, copy):
    """Return final pair codes by calibration row, world, query order, errors and rule."""
    q, estimate, copy = map(np.asarray, (q, estimate, copy))
    for x, shape, lo, hi in (
        (q, (4, 16), 0, 1),
        (estimate, (153,), 0.08, 0.92),
        (copy, (17,), 0, 1),
    ):
        if (
            x.shape != shape
            or x.dtype.kind not in "fiu"
            or not np.isfinite(x).all()
            or ((x < lo) | (x > hi)).any()
        ):
            raise ValueError("Invalid calibration or agreement probability")
    q = q.astype(float, copy=False)
    law = _likelihoods(estimate.astype(float), copy.astype(float))
    perfect = law[:, 1, 1] == 0
    result = np.empty((153, 4, 2, 2, 2, 4, 16), np.int8)
    for w, v, b, t in np.ndindex(4, 2, 2, 2):
        observed = _FLIPS[w].copy()
        observed[v] ^= b
        observed[1 - v] ^= t
        mistakes = (_FLIPS != observed).sum(axis=1)
        likelihood = law[:, :, mistakes]
        p = q[w]
        prior = np.stack((7 * p, p, 1 - p, 1 - p))
        mass = likelihood[..., None] * prior
        # For an exactly copied error, a single orientation class survives.
        # Its common factor cancels even if that class had zero prior mass.
        mass[perfect, 1] = (
            likelihood[perfect, 1, :, None] * np.array([7, 1, 1, 1])[:, None]
        )
        total = mass.sum(axis=2)
        if not (total > 0).all():
            raise ValueError("No supported inspection outcomes")
        change = (
            np.einsum("rmhs,hi->rmis", mass, _FLIPS) > (0.5 + 1e-12) * total[:, :, None]
        )
        final = change ^ _FLIPS[w, :, None]
        result[:, w, v, b, t] = _CODE[final[:, :, 0], final[:, :, 1]]
    return result
