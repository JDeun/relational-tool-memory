"""R7197. Independent finite-tree audit of inspection and correction decisions."""

import numpy as np

# Each row encodes which of the two stored labels needs correction.
_FLIP = np.array([[0, 0], [1, 1], [1, 0], [0, 1]], dtype=np.int8)
_CODE = np.array([[0, 3], [2, 1]], dtype=np.int8)
_LOSS = (_FLIP[:, None] != _FLIP[None, :]).mean(-1)
_PRICE = np.array([0, 0.01, 0.04])
_EPS = 1e-12


def _edit(mass):
    """Choose each sign by its marginal, retaining the stored sign on a tie."""
    change = mass @ _FLIP > (0.5 + _EPS) * mass.sum(-1, keepdims=True)
    return _CODE[change[..., 0].astype(int), change[..., 1].astype(int)]


def _tree(q, c, v):
    """Plan all actions indexed only by the responses observed so far."""
    # Responses are indexed by the sign bit (positive first). Each pair and
    # hypothetical world imply a unique pair of inspection errors.
    r, s = np.indices((2, 2))[..., None]
    e = r ^ _FLIP[:, v]
    other = s ^ _FLIP[:, 1 - v]
    chance = np.array([0.8, 0.2])
    shared = c[:, None, None, None]
    likelihood = chance[e] * ((1 - shared) * chance[other] + shared * (e == other))
    prior = np.stack((7 * q, q, 1 - q, 1 - q), axis=-1)
    # Axes are K, input world, slot, first response, second response, hypothesis.
    joint = prior[None, :, :, None, None, :] * likelihood[:, None, None]
    # At perfect copying the supported hypotheses share the orientation
    # factor. Cancel it for the edit only, preserving zero reach probabilities.
    full = joint.copy()
    full[c == 1] = likelihood[c == 1, None, None] * np.array([7, 1, 1, 1])
    edit_two = _edit(full)
    edit_one = _edit(joint.sum(-2))

    # Evaluate all four terminal edits in units of unnormalized probability.
    # Minimizing before summing over the second answer uses its information.
    losses = joint @ _LOSS
    stop = losses.sum(-2).min(-1)
    second = losses.min(-1).sum(-1)
    first_mass = joint.sum((-2, -1))
    again = (stop - second)[..., None] > first_mass[..., None] * (_PRICE + _EPS)
    after_first = np.where(
        again, second[..., None] + first_mass[..., None] * _PRICE, stop[..., None]
    ).sum(-2)
    keep = losses[..., 0].sum((-2, -1))
    start = (keep[..., None] - after_first) > first_mass.sum(-1)[..., None] * (
        _PRICE + _EPS
    )
    return start, again, edit_one, edit_two


def rebuild(q, estimate):
    """Replay inspection counts and absolute final memory states for every path."""
    q = np.asarray(q, dtype=np.float64)
    estimate = np.asarray(estimate, dtype=np.float64)
    for x, shape in ((q, (4, 16)), (estimate, (17,))):
        if x.shape != shape or not np.isfinite(x).all() or ((x < 0) | (x > 1)).any():
            raise ValueError(f"Expected probabilities of shape {shape}")

    calls = np.empty((17, 4, 2, 2, 2, 3, 16), dtype=np.int8)
    state = np.empty_like(calls)
    for v in range(2):
        start, again, edit_one, edit_two = _tree(q, estimate, v)
        for w, b, t in np.ndindex(4, 2, 2):
            r = _FLIP[w, v] ^ b
            s = _FLIP[w, 1 - v] ^ t
            buy = start[:, w]
            repeat = again[:, w, :, r]
            edit = np.where(
                repeat, edit_two[:, w, :, r, s, None], edit_one[:, w, :, r, None]
            )
            final = _FLIP[np.where(buy, edit, 0)] ^ _FLIP[w]
            calls[:, w, v, b, t] = np.where(buy, 1 + repeat, 0).transpose(0, 2, 1)
            state[:, w, v, b, t] = _CODE[final[..., 0], final[..., 1]].transpose(
                0, 2, 1
            )
    return calls, state
