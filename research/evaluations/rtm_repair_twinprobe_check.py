"""R7335. Independently reconstruct twin-inspection posteriors and edits."""

import numpy as np

_H = np.array(((1, 1), (-1, -1), (-1, 1), (1, -1)), dtype=np.int8)
_GRID = np.array([(p, e) for p in (0.25, 0.50, 0.70, 0.95) for e in (0.05, 0.2, 0.35)])
_HIST = np.array([(a, b, 15 - a - b) for a in range(16) for b in range(16 - a)])
_KEEP = 0.5 - 1e-12


def _peers():
    p, e = _GRID.T
    other = (1 - p) / 3
    # Equal mass on all four sign pairs stays uniform under symmetric errors.
    # Only the extra mass at (+,+) needs convolution with the two errors.
    noise = np.stack(((1 - e) ** 2, 2 * e * (1 - e), e**2))
    law = np.array([[1], [2], [1]]) * other + noise * (p - other)
    # The multinomial coefficient does not vary across environments.
    log_likelihood = _HIST @ np.log(law)
    weight = np.exp(log_likelihood - log_likelihood.max(1, keepdims=True))
    return weight / weight.sum(1, keepdims=True)


def _evidence(posterior):
    """Joint mass of local observed signs and a candidate orientation."""
    p, e = _GRID.T
    other = (1 - p) / 3
    prior = np.stack((p, other, other, other), axis=1)
    distance = (_H[:, None, :] != _H[None, :, :]).sum(2)
    noise = np.stack(((1 - e) ** 2, e * (1 - e), e**2), axis=1)
    joint = noise[:, distance] * prior[:, None, :]
    # The last two rows ignore the histogram and use uniform or fixed priors.
    uniform = np.full(len(p), 1 / len(p))
    fixed = (p == 0.70) & (e == 0.20)
    mixing = np.vstack((posterior, uniform, fixed))
    return np.einsum("he,evo->hvo", mixing, joint)


def _index(first, second):
    """Map two signs back to canonical orientation IDs."""
    return np.array([0, 3, 2, 1], np.int8)[2 * (first < 0) + (second < 0)]


def rebuild(q, matches):
    """Recompute the five policies from visible signs and frozen parity evidence."""
    q = np.asarray(q, dtype=float)
    matches = np.asarray(matches)
    if (
        q.shape != (8, 4, 16)
        or not ((q >= 0) & (q <= 1)).all()
        or matches.shape != (8, 4, 2, 2, 16)
        or not np.isin(matches, (-1, 1)).all()
    ):
        raise ValueError("Expected parity probabilities and paired visible signs")
    posterior = _peers()
    joint = _evidence(posterior)
    state = np.empty((8, 136, 4, 2, 2, 16, 5), np.int8)
    for w, b0, b1 in np.ndindex(4, 2, 2):
        first = matches[:, w, 0, b0]
        second = matches[:, w, 1, b1]
        observed = _index(first, second)
        parity = q[:, w, None, :]
        a, b, c, d = (
            joint[:, observed, j].swapaxes(0, 1) * (parity if j < 2 else 1 - parity)
            for j in range(4)
        )
        cutoff = _KEEP * (a + b + c + d)
        # (+,+) and (+,-) retain the first sign; (+,+) and (-,+) the second.
        x, y = _H[w]
        edits = _index(np.where(a + d < cutoff, -x, x), np.where(a + c < cutoff, -y, y))
        decision = state[:, :, w, b0, b1]
        decision[..., 0] = edits[:, :-2]
        decision[..., 1] = edits[:, -2:-1]
        decision[..., 2] = edits[:, -1:]
        decision[..., 3] = _index(first * x, second * y)[:, None, :]
        decision[..., 4] = w
    return {"state": state, "mean": posterior @ _GRID, "posterior": posterior}
