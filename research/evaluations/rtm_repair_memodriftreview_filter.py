"""R8113. Choose one recorded response to check, then replay its correction."""

import numpy as np
from rtm_repair_memodriftprobe_filter import _BITS, _forecast, _map

_N = 1024


def _integers(x, shape, maximum):
    x = np.asarray(x)
    if (
        x.shape != shape
        or x.dtype.kind not in "iu"
        or (x < 0).any()
        or (x > maximum).any()
    ):
        raise ValueError(f"Expected integers in [0,{maximum}] of shape {shape}")
    return x.astype(np.int64, copy=False)


def _history(initial, obs, error):
    initial = _integers(initial, (_N,), 3)
    obs = _integers(obs, (_N, 4), 1)
    error = np.asarray(error)
    if (
        error.shape != (_N, 4)
        or error.dtype.kind != "f"
        or not np.isin(error, (1 / 16, 7 / 16)).all()
        or not ((error == 7 / 16).sum(1) == 1).all()
    ):
        raise ValueError("Expected one high error rate per history")
    return initial, obs, error.astype(np.float64, copy=False)


def _terminal(initial, obs, error, split=None):
    """Unnormalized final state mass, optionally restricted to one event bit."""
    mass = np.broadcast_to(np.eye(4)[initial, None, :] / 4, (len(initial), 4, 4))
    for t in range(4):
        bits = _BITS[t % 2]
        rate = error[:, t, None]
        likelihood = np.where(obs[:, t, None] == bits, 1 - rate, rate)
        if split is not None and split[0] == t:
            likelihood[:, bits != split[1]] = 0
        mass = _forecast(mass) * likelihood[:, None, :]
    return mass.sum(1)


def choose(initial, obs, error):
    """Allocate the check using public evidence alone."""
    initial, obs, error = _history(initial, obs, error)
    terminal = _terminal(initial, obs, error)
    evidence = terminal.sum(1, keepdims=True)
    belief = terminal / evidence
    joint = np.empty((_N, 4, 2, 4), np.float64)
    for t, bit in np.ndindex(4, 2):
        joint[:, t, bit] = _terminal(initial, obs, error, (t, bit)) / evidence
    # Maximizing the joint mass over final states then summing over
    # possible replies takes the expectation before any reply is revealed.
    value = joint.max(axis=3).sum(axis=2)
    pick = np.column_stack(
        (
            3 - _map(value[:, ::-1]),
            np.full(_N, 3, np.int64),
            error.argmax(1),
            np.random.default_rng(811302).integers(4, size=_N),
        )
    )
    return {"value": value, "pick": pick, "belief": belief, "joint": joint}


def revise(initial, obs, error, pick, exact):
    """Replay each arm independently, replacing only the selected noisy record."""
    initial, obs, error = _history(initial, obs, error)
    pick = _integers(pick, (_N, 4), 3)
    exact = _integers(exact, (_N, 4), 1)
    states = np.empty((_N, 5), np.int64)
    for arm in range(5):
        revised = obs.copy()
        rates = error.copy()
        if arm:
            selected = (np.arange(_N), pick[:, arm - 1])
            revised[selected] = exact[:, arm - 1]
            rates[selected] = 0.0
        mass = _terminal(initial, revised, rates)
        states[:, arm] = _map(mass / mass.sum(1, keepdims=True))
    return states
