"""R6760–65. Joint and per-output resets on the same paid receipt stream."""

import numpy as np

METHODS = ("partial", "whole", "factorized")
TOL = 1e-12
SHAPE = (5, 5, 5, 5)


def _marginal(p, cell):
    """Keep the selected source index and singleton axes for the other three."""
    return p.sum(axis=tuple(k - 4 for k in range(4) if k != cell), keepdims=True)


def _product(p):
    left = _marginal(p, 0) * _marginal(p, 1)
    right = _marginal(p, 2) * _marginal(p, 3)
    return left * right


def prior():
    """Mix the R6730 uniform route law with its independent projection."""
    base = np.zeros(SHAPE)
    base[:4, :4, :4, :4] = 0.115 / 255
    base[0, 1, 2, 3] = 0.85
    base[4, 4, 4, 4] = 0.035
    return ((base + _product(base)) / 2).ravel()


def _predict(p, seen):
    """Integrate each pair of service flags jointly, even when sources coincide."""
    # Each service needs only the joint law of its two source indices.
    pair = np.stack((p.sum((-2, -1)), p.sum((-4, -3))), axis=-3)
    emission = np.full((*seen.shape[:-1], 5, 2), 0.5)
    emission[..., :4, 0] = 1 - seen
    emission[..., :4, 1] = seen
    # Index 4 represents a separate independent fair bit at each output.
    bit = emission[..., None, :, :]
    chance = bit.swapaxes(-1, -2) @ pair @ bit
    flat = chance.reshape(*chance.shape[:-2], 4)
    return (flat >= flat.max(-1, keepdims=True) - TOL).argmax(-1).astype(np.int8)


def _step(p, observed, reply, cell, base, marginals):
    """Assimilate one reply, then reset with a per-coordinate rate of 1/32."""
    likelihood = np.full((*reply.shape, 5), 0.5)
    likelihood[..., :4] = np.where(observed == reply[..., None], 0.99, 0.01)
    shape = tuple(5 if k == cell else 1 for k in range(4))
    q = p * likelihood.reshape(*reply.shape, *shape)
    q /= q.sum((-4, -3, -2, -1), keepdims=True)

    # Evaluate every reset term for both joint policies. Only the coefficients
    # differ. Summing one coordinate preserves the joint law of the other three.
    local = np.zeros_like(q)
    for k, marginal in enumerate(marginals):
        local += q.sum(k - 4, keepdims=True) * marginal
    coeff = np.array([[59, 62, 62], [1, 2, 2], [1, 0, 0]], dtype=float)
    keep, restart, partial = coeff.reshape(3, 3, *([1] * (q.ndim - 1)))
    updated = (keep * q + restart * base + partial * local) / 64
    updated[2] = _product(updated[2])
    return updated


def replay(seen, flip, reply):
    """Return pre-probe service codes and the final flattened posterior for each method.

    Seen axes are family, path, time, source. Both probe arrays prepend scenario
    and omit source. The last state index is the base-five route in lexical order.
    """
    seen, flip, reply = (np.asarray(v) for v in (seen, flip, reply))
    if (
        seen.ndim != 4
        or seen.shape[-1] != 4
        or flip.ndim != 4
        or min(flip.shape) < 1
        or flip.shape[1:] != seen.shape[:-1]
        or reply.shape != flip.shape
        or any(x.dtype.kind not in "iu" for x in (seen, flip, reply))
        or not np.isin(seen, (0, 1)).all()
        or not np.isin(reply, (0, 1)).all()
        or not np.isin(flip, (-1, 0, 1, 2, 3)).all()
    ):
        raise ValueError("Expected binary histories and one valid probe per step")
    base = prior().reshape(SHAPE)
    marginals = tuple(_marginal(base, k) for k in range(4))
    initial = np.stack((base, base, _product(base)))
    shape = (len(METHODS), *flip.shape[:-1])
    p = np.broadcast_to(initial[:, None, None, None], (*shape, *SHAPE))
    codes = np.empty((*shape, flip.shape[-1], 2), dtype=np.int8)
    for t in range(flip.shape[-1]):
        x = seen[..., t, :]
        codes[..., t, :] = _predict(p, x)
        observed = x ^ (flip[..., t, None] == np.arange(4))
        p = _step(p, observed, reply[..., t], t % 4, base, marginals)
    return codes, p.reshape(*shape, 625)
