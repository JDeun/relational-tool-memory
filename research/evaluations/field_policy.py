"""One-step value of probing a source in a layered configuration cache."""

from operator import index

import numpy as np

# Outcomes and guesses follow binary order: 00, 01, 10, 11.
_PAYOFF = np.array(
    [[3, 1, 1, 0], [1, 3, 0, 1], [1, 0, 3, 1], [0, 1, 1, 3]], dtype=np.float64
)
_TOL = 1e-10


def pick(q):
    """Return the first optimal two-bit guess, allowing absolute roundoff."""
    scores = np.asarray(q) @ _PAYOFF
    return int(np.argmax(scores >= scores.max() - _TOL))


def choose(c, target, cost):
    """Return the first optimal probe, or -1 when its net gain is negligible."""
    target = index(target)
    levels, width, _ = c.weights.shape
    if not 0 <= target < width:
        raise IndexError("Invalid target")
    if not cost >= 0:
        raise ValueError("Expected a nonnegative probe cost")
    q = c.values[-1, target]
    current = (q @ _PAYOFF).max()
    if 3 - cost <= current + _TOL:
        return -1

    # alpha[i, j] is the probability that the target's ancestry reaches
    # child j of transition i. Conditioning that child's source affects only
    # paths through it, and leaves the probabilities of reaching it unchanged.
    w = c.weights
    alpha = np.zeros((levels, width), dtype=np.float64)
    alpha[-1, target] = 1
    for i in range(levels - 1, 0, -1):
        np.matmul(alpha[i], w[i], out=alpha[i - 1])

    # nonzero enumerates in flat action order. Joint masses let us sum
    # optimal reply payoffs without dividing by rare event probabilities.
    i, j, k = np.nonzero((w > 0) & (w < 1) & (alpha[:, :, None] > 0))
    if not len(i):
        return -1
    delta = c.values[i, k] - c.values[i + 1, j]
    yes = w[i, j, k, None] * (q + alpha[i, j, None] * delta)
    no = q - yes
    gross = (yes @ _PAYOFF).max(axis=1) + (no @ _PAYOFF).max(axis=1)
    best = gross.max()
    if best - cost <= current + _TOL:
        return -1
    a = np.argmax(gross >= best - _TOL)
    return int((i[a] * width + j[a]) * width + k[a])


def decode(action, width):
    """Decode a probe to (one-based level, zero-based child, zero-based parent)."""
    action, width = index(action), index(width)
    if action < 0 or width <= 0:
        raise ValueError("Expected a probe and positive width")
    node, parent = divmod(action, width)
    level, child = divmod(node, width)
    return level + 1, child, parent


def update(c, action, reply):
    """Condition one source distribution on a binary reply and return cache counts."""
    level, child, parent = decode(action, c.weights.shape[1])
    row = c.weights[level - 1, child].copy()
    if reply == 1:
        if row[parent] == 0:
            raise ValueError("Confirmed source has zero probability")
        row.fill(0)
        row[parent] = 1
    elif reply == 0:
        row[parent] = 0
        remaining = row.sum()
        if not remaining:
            raise ValueError("No possible source remains")
        row /= remaining
    else:
        raise ValueError("Expected a binary probe response")
    return c.replace(level, child, row)
