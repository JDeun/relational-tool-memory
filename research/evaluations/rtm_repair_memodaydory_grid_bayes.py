"""Uniform subset model averaging over three input bits and an option bit."""

from fractions import Fraction
from math import comb, prod

import numpy as np


def _index(x, bound):
    if (
        isinstance(x, (bool, np.bool_))
        or not isinstance(x, (int, np.integer))
        or not 0 <= x < bound
    ):
        raise ValueError(f"Expected an integer in [0, {bound})")
    return int(x)


def _joint(left, right, shared):
    # Each vector contains posterior counts in the order (failure, success).
    cross = np.outer(left, right)
    if shared:
        # E[p_i p_j] for two draws from the same random Bernoulli parameter.
        cross += np.diag(left)
    return [[Fraction(int(a), int(cross.sum())) for a in row] for row in cross]


def posterior(records, context, *, setting=None):
    """Return mask probabilities, signed predictions, between-mask variance and joint.

    The joint axes are the outcomes for option 0 and option 1, respectively.
    A setting-specific fit ignores the option bit and predicts both hypothetical
    outcomes under the same latent parameter. Evidence must be unique, even
    when an option filter is used.
    """
    code = 2 * _index(context, 8)
    if setting is not None:
        setting = _index(setting, 2)
    if not isinstance(records, (list, tuple)):
        raise TypeError("Expected a sequence of evidence triples")
    evidence = {}
    for row in records:
        if not isinstance(row, tuple) or len(row) != 3:
            raise ValueError("Expected an (input, option, success) tuple")
        context_id, option, success = row
        key = 2 * _index(context_id, 8) + _index(option, 2)
        if key in evidence or not isinstance(success, (bool, np.bool_)):
            raise ValueError("Expected unique observations and Boolean outcomes")
        evidence[key] = int(success)

    mass = np.zeros(16, dtype=object)
    means = np.zeros((16, 2), dtype=object)
    joints = np.zeros((16, 2, 2), dtype=object)
    for mask in range(0, 16, 1 if setting is None else 2):
        counts = np.zeros((16, 2), dtype=np.int64)
        for key, outcome in evidence.items():
            if setting is None or key % 2 == setting:
                counts[key & mask, outcome] += 1

        # Ordered evidence has likelihood 1 / ((n+1) * C(n,s)) per group.
        denominator = prod((f + s + 1) * comb(f + s, s) for f, s in counts.tolist())
        mass[mask] = Fraction(1, denominator)
        left, right = code & mask, (code + 1) & mask
        params = counts[[left, right]] + 1
        means[mask] = [Fraction(s - f, f + s) for f, s in params.tolist()]
        joints[mask] = _joint(*params, shared=left == right)

    mass /= sum(mass)
    scores = np.array([sum(mass * column) for column in means.T])
    return {
        k: np.asarray(v, dtype=float)
        for k, v in {
            "mass": mass,
            "scores": scores,
            "variance": mass @ ((means - scores) ** 2),
            "joint": np.tensordot(mass, joints, axes=1),
        }.items()
    }
