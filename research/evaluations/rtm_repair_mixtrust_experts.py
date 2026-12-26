"""R6766–72. Two fixed service forecasts and their pre-update receipt likelihoods."""

import numpy as np

EXPERTS = ("structured", "factorized")
ROUTES = np.indices((4,) * 4).reshape(4, -1).T


def _priors():
    # R6730 structured law. Overlapping explanations contribute additively.
    identity = np.arange(4)
    changed = (ROUTES != identity).any(-1)
    axis = (ROUTES % 2 == identity % 2).all(-1)
    coupled = axis & (ROUTES[:, ::2] + 1 == ROUTES[:, 1::2]).all(-1)
    swap = axis & (ROUTES[:, :2] != ROUTES[:, 2:]).all(-1)
    groups = np.stack([coupled, swap, axis, changed]) & changed
    weights = np.array([0.35, 0.35, 0.20, 0.10]) @ (
        groups / groups.sum(1, keepdims=True)
    )
    structured = np.r_[np.where(changed, 0.115 * weights, 0.85), 0.035]

    # The two halves of R6761's prior share these four marginal laws.
    # Every source occurs 64 times per column before excluding identity.
    eye = np.eye(4)
    factors = np.column_stack(
        (0.85 * eye + (64 - eye) * (0.115 / 255), np.full(4, 0.035))
    )
    return structured, factors


def _services(joint, factors, x):
    """Predict actual configuration codes, without probe noise or a temporary flip."""
    flags = x[..., ROUTES]
    codes = flags[..., ::2] * 2 + flags[..., 1::2]
    coupled = np.stack(
        [
            np.einsum("...r,...rs->...s", joint[..., :-1], codes == k)
            + joint[..., -1:] / 4
            for k in range(4)
        ],
        axis=-1,
    )
    one = (factors[..., :4] * x[..., None, :]).sum(-1) + factors[..., 4] / 2
    a, b = one[..., ::2], one[..., 1::2]
    separate = np.stack(((1 - a) * (1 - b), (1 - a) * b, a * (1 - b), a * b), -1)
    return np.stack((coupled, separate))


def replay(seen, flip, reply):
    """Return service distributions and predictive probabilities of the paid replies.

    Seen has family, path, time and four input bits. Flip and reply have scenario,
    family, path and time. Both returned arrays prepend expert to the latter
    axes. Service forecasts append service and code (00, 01, 10, 11).
    """
    seen, flip, reply = (np.asarray(a) for a in (seen, flip, reply))
    if (
        seen.ndim != 4
        or seen.shape[-1] != 4
        or flip.ndim != 4
        or min(flip.shape) < 1
        or flip.shape[1:] != seen.shape[:-1]
        or reply.shape != flip.shape
        or any(a.dtype.kind not in "iu" for a in (seen, flip, reply))
        or not np.isin(seen, (0, 1)).all()
        or not np.isin(reply, (0, 1)).all()
        or not np.isin(flip, (-1, 0, 1, 2, 3)).all()
    ):
        raise ValueError("Expected binary histories and one valid probe per request")
    joint_prior, factor_prior = _priors()
    joint = np.broadcast_to(joint_prior, (*flip.shape[:-1], 257))
    factors = np.broadcast_to(factor_prior, (*flip.shape[:-1], 4, 5))
    like = np.empty((2, *flip.shape))
    prob = np.empty((*like.shape, 2, 4))
    for t in range(flip.shape[-1]):
        x = seen[..., t, :]
        prob[..., t, :, :] = _services(joint, factors, x)
        cell = t % 4
        probe = x ^ (flip[..., t, None] == np.arange(4))
        likelihood = np.full((*flip.shape[:-1], 5), 0.5)
        likelihood[..., :4] = np.where(probe == reply[..., t, None], 0.99, 0.01)

        weighted = joint.copy()
        weighted[..., :-1] *= likelihood[..., ROUTES[:, cell]]
        weighted[..., -1] *= 0.5
        like[0, ..., t] = weighted.sum(-1)
        joint = (31 * weighted / like[0, ..., t, None] + joint_prior) / 32

        # With independent coordinates a one-cell observation changes only
        # this marginal. Whole reset then product projection mixes each of
        # the four posterior marginals with its own prior at the same rate.
        updated = factors[..., cell, :] * likelihood
        like[1, ..., t] = updated.sum(-1)
        factors = (31 * factors + factor_prior) / 32
        factors[..., cell, :] = (
            31 * updated / like[1, ..., t, None] + factor_prior[cell]
        ) / 32
    return prob, like
