"""R7332. Rebuild posterior decisions by summing the latent worlds explicitly."""

from itertools import product

import numpy as np

_SIGNS = np.array([[1, 1], [-1, -1], [-1, 1], [1, -1]], dtype=np.int8)
_CODE = np.array([[0, 3], [2, 1]], dtype=np.int8)
_PRIORS = (0.25, 0.50, 0.70, 0.95)
_ERRORS = (0.05, 0.20, 0.35)


def _evidence(p, e):
    """Return the joint likelihood of each candidate orientation and signed reply."""
    other = (1 - p) / 3
    base = np.stack([p, other, other, other], axis=-1)
    # Index by checked input, then observed sign (+, -), then candidate state.
    agree = _SIGNS.T[:, None, :] == np.array([1, -1])[:, None]
    noise = e[..., None, None, None]
    return base[..., None, None, :] * np.where(agree, 1 - noise, noise)


def _tables():
    c, k = np.indices((17, 16))
    mean = np.full((17, 16, 8, 2), -1.0)
    factors = np.zeros((17, 16, 8, 2, 2, 4))
    # We can condition on a single order of the mismatches. All other orders
    # have the same likelihood and the multiplicities cancel in normalization.
    grids = (
        (_PRIORS, _ERRORS, True, True),
        (_PRIORS, _ERRORS, False, True),
        ((0.70,), _ERRORS, True, False),
        (_PRIORS, (0.20,), False, True),
        ((0.70,), (0.20,), False, False),
    )
    for action, (priors, errors, trusted, peers) in enumerate(grids):
        worlds = np.array(list(product(priors, errors)))
        p, e = worlds.T
        r = e + (1 - 2 * e) * (1 - p) * 2 / 3
        likelihood = np.ones((17, 16, len(worlds)))
        if trusted:
            likelihood *= e ** c[..., None] * (1 - e) ** (16 - c[..., None])
        if peers:
            likelihood *= r ** k[..., None] * (1 - r) ** (15 - k[..., None])
        posterior = likelihood / likelihood.sum(-1, keepdims=True)
        mean[:, :, action] = posterior @ worlds
        factors[:, :, action] = np.tensordot(
            posterior, _evidence(p, e), axes=([-1], [0])
        )
    mean[:, :, 7] = mean[:, :, 0]
    factors[:, :, 7] = _evidence(mean[:, :, 7, 0], mean[:, :, 7, 1])
    return mean, factors


def rebuild(q, matches):
    """Recreate p/e means and all eight choices without reading any target answer."""
    q, matches = np.asarray(q), np.asarray(matches)
    expected = _SIGNS[:, :, None, None] * np.array([1, -1])[:, None]
    if (
        q.shape != (8, 4, 16)
        or q.dtype.kind not in "fiu"
        or not ((0 <= q) & (q <= 1)).all()
        or matches.shape != (8, 4, 2, 2, 16)
        or not (matches == expected).all()
    ):
        raise ValueError("Missing parity probabilities or inconsistent observations")
    mean, factors = _tables()
    state = np.empty((8, 17, 16, 4, 2, 2, 16, 8), dtype=np.int8)
    for w, v, b in np.ndindex(4, 2, 2):
        negative = int(matches[0, w, v, b, 0] < 0)
        pair = q[:, w, None, None, :, None].astype(float)
        weights = factors[None, :, :, None, :, v, negative, :]
        a, d, left, right = np.moveaxis(weights, -1, 0)
        total = (a + d) * pair + (left + right) * (1 - pair)
        threshold = (0.5 - 1e-12) * total
        flip_first = a * pair + right * (1 - pair) < threshold
        flip_second = a * pair + left * (1 - pair) < threshold
        # Deterministic controls bypass the posterior, including the parity score.
        flip_first[..., 5] = flip_second[..., 5] = False
        flip_first[..., 6] = v == 0 and negative
        flip_second[..., 6] = v == 1 and negative
        first = flip_first ^ (_SIGNS[w, 0] < 0)
        second = flip_second ^ (_SIGNS[w, 1] < 0)
        state[:, :, :, w, v, b] = _CODE[first.astype(int), second.astype(int)]
    return {"mean": mean, "state": state}
