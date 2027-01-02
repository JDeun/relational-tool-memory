"""R8332. Exact whole-table recovery bounds for a shared noisy observation."""

import numpy as np


def _rules():
    q, a, b = np.indices((2, 2, 2)).reshape(3, 8)
    axes = np.array([q, a, b, a == b], dtype=bool)
    return np.stack((~axes, axes), axis=1).reshape(8, 8)


def audit(y):
    """Enumerate response branches and the best final guess under uniform support."""
    y = np.asarray(y)
    if y.ndim != 2 or y.shape[1] != 8 or y.dtype.kind not in "iu":
        raise ValueError("Expected an integer matrix with eight observed bits per row")
    if not np.isin(y, (0, 1)).all():
        raise ValueError("Expected binary observations")
    rules = _rules()
    distance = np.count_nonzero(y[:, None] != rules, axis=2)
    near = distance == 1
    far = distance == 3
    if not ((near.sum(axis=1) == 1) & (far.sum(axis=1) == 3)).all():
        raise ValueError("Observation must be a one-bit change of a unique rule")
    support = near | far

    # For each question, each answer leaves a set of possible full tables.
    # With equal prior weights, maximizing over the final rule guesses picks
    # exactly one success per nonempty leaf, measured in units of prior mass.
    answers = rules.T[:, None, :] == np.arange(2)[None, :, None]
    first = support[:, None, None, :] & answers
    balanced = (first.sum(axis=-1) == 2).all(axis=-1)
    if not balanced.any(axis=1).all():
        raise AssertionError("No two-versus-two split")
    choice = balanced.argmax(axis=1)
    row = np.arange(len(y))
    remaining = first[row, choice]
    zero = support.max(axis=-1)
    one = remaining.max(axis=-1).sum(axis=-1)

    # Enumerate all eight possible second questions separately for each
    # first answer. Do not allow a repeated question, even on a tied score.
    leaves = remaining[:, :, None, None, :] & answers
    successes = leaves.max(axis=-1).sum(axis=-1)
    successes[row, :, choice] = -1
    follow = successes.argmax(axis=-1)
    best = successes.max(axis=-1)
    if not (best == 2).all():
        raise AssertionError("Some remaining pair cannot be distinguished")
    two = best.sum(axis=1)
    return {
        "support": support,
        "near": near.argmax(axis=1),
        "choice": choice,
        "ceilings": np.column_stack((zero, one, two)) / support.sum(axis=1)[:, None],
        "follow": follow,
    }
