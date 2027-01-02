"""R8130. Check the timing of exact reviews using only the public event log."""

import numpy as np
from rtm_repair_memodriftprobe_replay import _mode
from rtm_repair_memodrifttrust_replay import _kernels

_GRID = (2, 128, 24)
_TOL = 1e-12
# Explicit R8116 transition. Nodes are (flag interpretation, service state, cause).
_KERNEL = _kernels()[0]
_INTERP, _STATE = np.arange(32) // 16, np.arange(32) // 4 % 4
_PROJECT = np.eye(4)[_STATE]


def _validate(h):
    for name, shape, low, high in (
        ("initial", _GRID[:2], 0, 3),
        ("obs", _GRID, 0, 1),
        ("flag", _GRID, 0, 1),
        ("review", (*_GRID, 6), -1, 1),
        ("pre", (*_GRID, 6), 0, 3),
        ("paths", (*_GRID, 6), 0, 3),
        ("shadow", _GRID, -1, 3),
    ):
        x = h[name]
        if (
            x.shape != shape
            or x.dtype != np.int64
            or (x < low).any()
            or (x > high).any()
        ):
            raise ValueError(name)
    gain = h["gain"]
    if gain.shape != _GRID or gain.dtype != np.float64 or not np.isfinite(gain).all():
        raise ValueError("gain")
    # At a shared opportunity every method receives the same original bit.
    review = h["review"]
    shared = review.max(axis=-1, keepdims=True)
    np.testing.assert_array_equal(
        review, np.where(review < 0, -1, shared), err_msg="review consistency"
    )


def _schedule(gain, flag):
    """Select the earliest qualifying opportunity within each block, once."""
    selected = np.zeros((256, 24, 6), dtype=bool)
    for start in (0, 7, 12, 19):
        times = start + np.array([0, 2, 4])
        passes = gain[:, times] >= np.array([0.20, 0.15, 0.0]) - _TOL
        bad = flag[:, times] == 1
        passes[:, 2] = bad[:, 2] = True
        selected[np.arange(256), times[passes.argmax(1)], 0] = True
        selected[:, times, 1:4] = np.eye(3, dtype=bool)
        selected[np.arange(256), times[bad.argmax(1)], 4] = True
    return selected


def _normalize(mass):
    return mass / mass.sum(-1, keepdims=True)


def _condition(mass, review, bit):
    compatible = (review[..., None] < 0) | (review[..., None] == bit)
    return _normalize(mass * compatible)


def replay(h):
    """Rebuild pre- and post-review MAP decisions, choices and delayed controls."""
    _validate(h)
    flag = h["flag"].reshape(256, 24)
    obs = h["obs"].reshape(256, 24)
    review = h["review"].reshape(256, 24, 6)
    shifts = 1 - np.arange(24) % 2
    bits = (_STATE >> shifts[:, None]) & 1
    error = (1 + 6 * (flag[..., None] ^ _INTERP)) / 16
    likelihood = np.where(obs[..., None] == bits, 1 - error, error)
    mass = (h["initial"].reshape(256, 1, 1) == _STATE) / 8
    mass = np.broadcast_to(mass, (256, 6, 32))
    before = np.empty((256, 24, 6), dtype=np.int64)
    after = np.empty_like(before)
    gain = np.empty((256, 24), dtype=np.float64)
    unreviewed = np.empty((256, 24, 32), dtype=np.float64)
    for t in range(24):
        prior = _normalize((mass @ _KERNEL) * likelihood[:, t, None, :])
        marginal = prior @ _PROJECT
        before[:, t] = _mode(marginal)
        unreviewed[:, t] = prior[:, 0]
        # The gain equals the smaller of the two bit-conditioned peak masses.
        split = (np.arange(4) >> shifts[t]) & 1
        gain[:, t] = np.minimum(
            marginal[:, 0, split == 0].max(1), marginal[:, 0, split == 1].max(1)
        )
        mass = _condition(prior, review[:, t], bits[t])
        after[:, t] = _mode(mass @ _PROJECT)

    selected = _schedule(gain, flag)
    np.testing.assert_array_equal(review >= 0, selected, err_msg="review timing")
    np.testing.assert_allclose(
        h["gain"], gain.reshape(_GRID), rtol=0, atol=_TOL, err_msg="gain"
    )
    np.testing.assert_array_equal(h["pre"], before.reshape(*_GRID, 6), err_msg="pre")
    result = after.reshape(*_GRID, 6)
    np.testing.assert_array_equal(h["paths"], result, err_msg="paths")

    # Fork the adaptive posterior immediately before each actual review. Keep
    # all later observed bits and review choices fixed, even across blocks.
    rows, start = np.nonzero(selected[:, :22, 0])
    branch = unreviewed[rows, start]
    for step in (start + 1, start + 2):
        weight = (branch @ _KERNEL) * likelihood[rows, step]
        branch = _condition(weight, review[rows, step, 0], bits[step])
    shadow = np.full((256, 24), -1, dtype=np.int64)
    shadow[rows, start] = _mode(branch @ _PROJECT)
    np.testing.assert_array_equal(h["shadow"], shadow.reshape(_GRID), err_msg="shadow")
    return result
