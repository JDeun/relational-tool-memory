"""R8116. Infer service changes and the meaning of reliability flags online."""

import numpy as np
from rtm_repair_memodriftprobe_filter import _BITS, _forecast, _map

# Probabilistic arms in path order. Forced adoption changes only the current
# action, and the latest-record baseline keeps its own explicit state.
_FLIP = np.array([1 / 16, 0.0, 0.0, 0.0, 1 / 16])[None, :, None, None, None]


def _records(x, shape):
    x = np.asarray(x)
    if x.shape != shape or x.dtype.kind not in "iu":
        raise ValueError(f"Expected integer records of shape {shape}")
    return x.reshape(256, -1)


def _normalize(joint):
    return joint / joint.sum(axis=(2, 3, 4), keepdims=True)


def _observe(joint, flag, matches):
    # Stream, policy, flag interpretation, cause, state. Cause and
    # interpretation evolve independently before the noisy observation.
    mixed = joint * (1 - _FLIP) + joint[:, :, ::-1] * _FLIP
    predicted = _forecast(mixed.reshape(-1, 4, 4)).reshape(joint.shape)
    rates = np.where(flag[:, None] != np.arange(2), 7 / 16, 1 / 16)
    errors = np.repeat(rates[:, None, :], 5, axis=1)
    errors[:, 2] = rates[:, :1]  # Always trust the published flag.
    errors[:, 3] = 1 / 4
    likelihood = np.where(
        matches[:, None, None, :], 1 - errors[..., None], errors[..., None]
    )
    return _normalize(predicted * likelihood[:, :, :, None, :])


def infer(initial, obs, flag, review):
    """Compute all seven decisions before revealing the review for each tick."""
    dims = (2, 128, 24)
    initial = _records(initial, dims[:2])[:, 0].astype(np.int64)
    obs, flag, review = (_records(x, dims) for x in (obs, flag, review))
    if not np.isin(initial, np.arange(4)).all():
        raise ValueError("Expected known initial states")
    # The two stream groups share the same filter and have no group feature.
    joint = np.broadcast_to(
        np.eye(4)[initial, None, None, None, :] / 8, (256, 5, 2, 4, 4)
    )
    latest = initial.copy()
    paths = np.empty((256, 24, 7), np.int64)
    posterior = np.empty((256, 24, 4), np.float64)
    belief = np.empty((256, 24, 3), np.float64)
    for t in range(24):
        bit = _BITS[t % 2]
        mask = 2 >> (t % 2)
        report = obs[:, t].astype(np.int64)
        if not (np.isin(report, (0, 1)).all() and np.isin(flag[:, t], (0, 1)).all()):
            raise ValueError("Expected binary reports and reliability flags")
        matches = report[:, None] == bit
        joint = _observe(joint, flag[:, t], matches)
        states = joint.sum(axis=(2, 3))
        posterior[:, t] = states[:, 0]
        belief[:, t] = joint[:, :, 1].sum(axis=(2, 3))[:, [0, 1, 4]]
        paths[:, t, :5] = _map(states)
        paths[:, t, 5] = _map(np.where(matches, states[:, 0], -1.0))
        latest = (latest & ~mask) | (report * mask)
        paths[:, t, 6] = latest

        # Only now expose the original bit. Conditioning the posterior
        # retains evidence about the reporting error and the interpretation.
        original = review[:, t].astype(np.int64)
        if t % 6 == 0:
            if not np.isin(original, (0, 1)).all():
                raise ValueError("Missing scheduled original bit")
            exact = original[:, None] == bit
            checked = joint[:, :4]
            joint[:, :4] = _normalize(checked * exact[:, None, None, None, :])
            latest = (latest & ~mask) | (original * mask)
        elif not (original == -1).all():
            raise ValueError("Unexpected original bit outside review schedule")
    return {
        "paths": paths.reshape(*dims, 7),
        "posterior": posterior.reshape(*dims, 4),
        "belief": belief.reshape(*dims, 3),
    }
