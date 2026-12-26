"""R7167. Replay soft corrections by expanding each score in two signs."""

import numpy as np

_SIGNS = np.array(((1, 1), (-1, -1), (-1, 1), (1, -1)), np.int8)
_EPS = 1e-12


def _belief(q, v, first, second):
    # With half of errors shared, the four reply probabilities are
    # (18, 2, 2, 3) / 25 for zero, first, second and both errors.
    failures = (_SIGNS[:, v] != first[:, None]).astype(int)
    failures += _SIGNS[:, 1 - v] != second[:, None]
    prior = np.column_stack((7 * q, q, 1 - q, 1 - q))
    mass = prior * np.array([18, 2, 3])[failures]
    joint = mass / mass.sum(axis=1, keepdims=True)
    left = joint[:, 0] + joint[:, 3]
    right = joint[:, 0] + joint[:, 2]
    independent = np.column_stack(
        (left * right, (1 - left) * (1 - right), (1 - left) * right, left * (1 - right))
    )
    keep = np.column_stack((left, right)) >= 0.5 - _EPS
    hard = (keep[:, None, :] == (_SIGNS == 1)).all(axis=-1)
    return np.stack((hard, independent, joint))


def _coefficients(margins):
    # The symmetric terms encode the intercept and the two-sign interaction.
    pp, mm, mp, pm = margins.swapaxes(0, 1)
    same, opposite = (pp + mm) / 2, (pm + mp) / 2
    along, across = (pp - mm) / 2, (pm - mp) / 2
    return (
        (same + opposite) / 2,
        (along + across) / 2,
        (along - across) / 2,
        (same - opposite) / 2,
    )


def reconstruct(q, matches, margins, slots):
    """Return relative correction probabilities, votes, and interaction identity errors."""
    q, matches, margins, slots = map(np.asarray, (q, matches, margins, slots))
    if (
        q.shape != (4, 16)
        or q.dtype.kind not in "fiu"
        or not np.isfinite(q).all()
        or ((q < 0) | (q > 1)).any()
        or matches.shape != (4, 2, 2, 16)
        or not np.isin(matches, (-1, 1)).all()
    ):
        raise ValueError("Invalid agreement probabilities or inspection matches")
    if (
        margins.shape != (2, 4, 25, 128)
        or margins.dtype.kind not in "fiu"
        or not np.isfinite(margins).all()
        or slots.shape != (128,)
        or slots.dtype.kind not in "iu"
        or not np.isin(slots, np.arange(16)).all()
    ):
        raise ValueError("Invalid margins or slot indices")

    q = q.astype(float, copy=False)
    a, b1, b2, cross = _coefficients(margins.astype(float, copy=False))
    belief = np.empty((4, 2, 2, 2, 3, 16, 4))
    decision = np.empty((2, 4, 2, 2, 2, 3, 25, 128), np.int8)
    error = np.zeros((2, 25))
    for w, v, b, t in np.ndindex(4, 2, 2, 2):
        p = _belief(q[w], v, matches[w, v, b], matches[w, 1 - v, t])
        belief[w, v, b, t] = p
        # Relative edits multiply the original signs. The score coefficients
        # are indexed by the resulting absolute signs.
        u, z = _SIGNS[w]
        pp, mm, mp, pm = np.moveaxis(p, -1, 0)
        left = (pp - mm) + (pm - mp)
        right = (pp - mm) - (pm - mp)
        product = (pp + mm) - (pm + mp)
        interaction = (u * z) * cross
        score = (
            a[:, None]
            + (u * b1)[:, None] * left[:, None, slots]
            + (z * b2)[:, None] * right[:, None, slots]
            + interaction[:, None] * product[:, None, slots]
        )
        decision[:, w, v, b, t] = np.where(abs(score) <= _EPS, 0, np.sign(score))
        # For two signs their covariance is four times the determinant of
        # the joint probability table. This avoids reusing the moments above.
        covariance = 4 * (pp[2] * mm[2] - mp[2] * pm[2])
        diff = score[:, 2] - score[:, 1] - interaction * covariance[slots]
        error = np.maximum(error, abs(diff).max(axis=-1))
    if not np.isfinite(error).all():
        raise ValueError("Nonfinite score decomposition")
    return belief, decision, error
