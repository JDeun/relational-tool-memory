"""Independent backward expectation for old evidence with changing strength."""

from math import comb

import numpy as np


def _binomial(n, rates):
    hits = np.arange(n + 1)
    ways = np.array([comb(n, k) for k in range(n + 1)])
    p = rates[:, None]
    return ways * p**hits * (1 - p) ** (n - hits)


def audit(policy, losses, q):
    """Return mean costs by arm, reuse length, old strength law, and present rate.

    Strength laws in order are shared magnitude, independent magnitude, and
    reversed magnitude rank. In each case the old sign is independently fair.
    """
    policy = np.asarray(policy)
    losses = np.asarray(losses, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    if (
        q.ndim != 1
        or not q.size
        or q.size % 2
        or not np.isfinite(q).all()
        or q[0] < 0
        or q[-1] > 1
        or (np.diff(q) <= 0).any()
        or (q == 0.5).any()
        or not np.allclose(q + q[::-1], 1, rtol=0, atol=1e-12)
    ):
        raise ValueError("rates must be sorted, distinct, symmetric and exclude 0.5")
    if (
        policy.dtype != np.bool_
        or policy.ndim != 5
        or not len(policy)
        or policy.shape[1:] != (4, 9, 9, 13)
    ):
        raise ValueError("expected a boolean policy with dimensions (A,4,9,9,13)")
    if losses.shape != (len(policy), 9, 9, 13, q.size) or not np.isfinite(losses).all():
        raise ValueError("expected finite terminal losses with dimensions (A,9,9,13,Q)")

    # At the cap the terminal loss is mandatory, independent of any policy bit.
    # Additional verification costs are paid only on a continuation.
    price = (0.015 / np.array([1, 4, 16, 64]))[None, :, None, None, None]
    value = losses[:, None, 8]
    for depth in range(7, -1, -1):
        width = 5 + depth
        more = price + (1 - q) * value[..., :-1, :] + q * value[..., 1:, :]
        stop = losses[:, None, depth, :, :width, :]
        value = np.where(policy[:, :, depth, :, :width, None], more, stop)

    old = _binomial(8, q)
    same = (old + old[::-1]) / 2
    independent = np.broadcast_to(old.mean(axis=0), same.shape)
    # The lower half runs from far to near, the upper half from near to far.
    reverse_lower = same[: q.size // 2][::-1]
    reversed_rank = np.concatenate((reverse_lower, reverse_lower[::-1]))
    histories = np.stack((same, independent, reversed_rank))
    return np.einsum(
        "alijq,rqi,qj->alrq", value, histories, _binomial(4, q), optimize=True
    )
