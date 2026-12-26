"""R2348–2349. One-stop lower loss bounds with indistinguishable prefixes tied."""

import numpy as np


def allowed(scores, offset):
    assert scores.shape[:-1] == offset.shape and scores.shape[-1] == 4
    assert np.isfinite(scores).all() and np.isfinite(offset).all()
    hi = np.maximum(scores.max(-1), 0)
    lo = np.minimum(scores.min(-1), 0)
    return offset + 2 * np.tanh(hi) >= 0, offset + 2 * np.tanh(lo) < 0


def solve(cost, flips, fire, wait, weights):
    """Input costs are per path and slot with one or more evaluation phases."""
    assert fire.shape == wait.shape == (len(flips), 3) and (fire | wait).all()
    assert cost.shape[:2] == (len(flips), 4)
    assert (weights > 0).all()
    raw = cost * weights[:, None, None]
    # Backward recursion. Store one contribution per path, so a parent can sum it.
    v = raw[:, 3].copy()
    for t in (2, 1, 0):
        groups = flips % (2 ** (t + 1))
        for g in np.unique(groups):
            idx = np.flatnonzero(groups == g)
            a, b = fire[idx, t], wait[idx, t]
            assert (a == a[0]).all() and (b == b[0]).all()
            stop = raw[idx, t]
            choice = a[0] & (~b[0] | (stop.sum(0) < v[idx].sum(0)))
            v[idx] = np.where(choice, stop, v[idx])

    # Enumerate unique stopping assignments, omitting unreachable branches.
    def enumerate_rules(idx, t):
        if not len(idx):
            return np.full((1, len(flips)), -1, dtype=np.int8)
        stop = np.full((1, len(flips)), -1, dtype=np.int8)
        stop[0, idx] = t
        if t == 3 or not wait[idx[0], t]:
            return stop
        bits = (flips[idx] >> (t + 1)) & 1
        a = enumerate_rules(idx[bits == 0], t + 1)
        b = enumerate_rules(idx[bits == 1], t + 1)
        later = np.maximum(a[:, None], b[None]).reshape(-1, len(flips))
        return np.concatenate([stop, later]) if fire[idx[0], t] else later

    left, right = [enumerate_rules(np.flatnonzero((flips & 1) == i), 0) for i in (0, 1)]
    rules = np.maximum(left[:, None], right[None]).reshape(-1, len(flips))
    assert (rules >= 0).all() and (rules < 4).all() and 1 <= len(rules) <= 676
    total = raw[np.arange(len(flips)), rules].sum(1)
    minimum = total.min(0)
    np.testing.assert_allclose(minimum, v.sum(0), atol=1e-13, rtol=0)
    return minimum, len(rules)
