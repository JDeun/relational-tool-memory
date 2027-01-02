"""R8110. Choose a single service and update the joint cause and change state."""

import numpy as np

_TOL = 1e-12
_STATES = np.arange(4)
_XOR = _STATES[:, None] ^ _STATES
_BITS = (_STATES >> np.array([[1], [0]])) & 1
# P(observation | service, state), indexed by service, observation, state.
_LIKELIHOOD = np.where(_BITS[:, None, :] == np.arange(2)[None, :, None], 7 / 8, 1 / 8)


def _observed(x, upper):
    x = np.asarray(x)
    if (
        x.shape != (128,)
        or x.dtype.kind not in "iu"
        or (x < 0).any()
        or (x > upper).any()
    ):
        raise ValueError(f"Expected 128 integers in [0, {upper}]")
    return x.astype(np.int64, copy=True)


def _forecast(joint):
    # Axes are stream, cause, state. A cause redraw preserves the state.
    refreshed = (7 / 8) * joint + joint.sum(axis=1, keepdims=True) / 32
    # XOR with the refreshed cause is self-inverse. A uniform mask instead
    # makes the next state uniform conditional on each cause.
    moved = np.take_along_axis(refreshed, _XOR[None], axis=2)
    return (3 / 4) * moved + refreshed.sum(axis=2, keepdims=True) / 16


def _values(prior):
    # Multiplying each possible posterior maximum by its observation
    # probability cancels the normalization in Bayes' rule.
    mass = prior[:, None, None, :] * _LIKELIHOOD[None]
    return mass.max(axis=-1).sum(axis=-1)


def _map(distribution):
    return (distribution.max(axis=-1, keepdims=True) - distribution <= _TOL).argmax(
        axis=-1
    )


def _active(values, alternating):
    gap = values[:, 1] - values[:, 0]
    return np.where(np.abs(gap) <= _TOL, alternating, gap > 0).astype(np.int64)


def simulate(initial, query):
    """Use only public initial states and a single noisy reply per stream and tick."""
    initial = _observed(initial, 3)
    dims = (2, 128, 24)
    choice = np.empty(dims, np.int64)
    obs = np.empty(dims, np.int64)
    paths = np.empty((*dims, 4), np.int64)
    prior = np.empty((*dims, 4), np.float64)
    posterior = np.empty_like(prior)
    value = np.empty((*dims, 2), np.float64)
    for j in range(2):
        joint = np.broadcast_to(np.eye(4)[initial, None, :] / 4, (128, 4, 4))
        latest = initial.copy()
        for t in range(24):
            forecast = _forecast(joint)
            before = forecast.sum(axis=1)
            values = _values(before)
            selected = _active(values, t % 2) if j else np.full(128, t % 2, np.int64)
            reply = _observed(query(j, t, selected.copy()), 1)
            weighted = forecast * _LIKELIHOOD[selected, reply, None, :]
            joint = weighted / weighted.sum(axis=(1, 2), keepdims=True)
            after = joint.sum(axis=1)
            mask = 2 >> selected
            latest = (latest & ~mask) | (reply * mask)
            choice[j, :, t] = selected
            obs[j, :, t] = reply
            paths[j, :, t] = np.stack(
                (initial, latest, _map(before), _map(after)), axis=-1
            )
            prior[j, :, t] = before
            posterior[j, :, t] = after
            value[j, :, t] = values
    return {
        "choice": choice,
        "obs": obs,
        "paths": paths,
        "prior": prior,
        "posterior": posterior,
        "value": value,
    }
