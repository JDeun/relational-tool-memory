"""Reconstruct both R8110 controllers from the initial state and observed bits."""

import numpy as np

_GRID = (2, 128, 24)
_TIE = 1e-12


def _kernel():
    # Enumerate transitions between 16 nodes, each indexed as 4 * state + cause.
    state, cause = divmod(np.arange(16), 4)
    persist = cause[:, None] == cause
    follows = (state[:, None] ^ state) == cause
    return ((1 + 28 * persist) / 32) * ((1 + 12 * follows) / 16)


def _mode(prob):
    return (prob.max(axis=-1, keepdims=True) - prob <= _TIE).argmax(axis=-1)


def _validate(initial, h):
    for name, data, shape, upper in (
        ("initial", initial, (128,), 3),
        ("obs", h["obs"], _GRID, 1),
        ("choice", h["choice"], _GRID, 1),
        ("paths", h["paths"], (*_GRID, 4), 3),
    ):
        if (
            data.shape != shape
            or data.dtype.kind not in "iu"
            or (data < 0).any()
            or (data > upper).any()
        ):
            raise ValueError(name)
    for name, width in (("prior", 4), ("posterior", 4), ("value", 2)):
        data = h[name]
        if (
            data.shape != (*_GRID, width)
            or data.dtype != np.float64
            or not np.isfinite(data).all()
            or (data < 0).any()
            or (data > 1).any()
        ):
            raise ValueError(name)


def replay(initial, h):
    """Check the saved decisions and probabilities without reading hidden variables."""
    _validate(initial, h)
    kernel = _kernel()
    first = np.broadcast_to(initial.astype(np.int64), _GRID[:2])
    latest = first.copy()
    mass = np.repeat(np.eye(4)[first] / 4, 4, axis=-1)
    choice = np.empty(_GRID, np.int64)
    paths = np.empty((*_GRID, 4), np.int64)
    prior = np.empty((*_GRID, 4), np.float64)
    posterior = np.empty_like(prior)
    value = np.empty((*_GRID, 2), np.float64)
    # Axes are service, reply, state. The sensor inverts its bit once in eight.
    bits = np.array([[0, 0, 1, 1], [0, 1, 0, 1]])
    emission = np.where(bits[:, None, :] == np.arange(2)[:, None], 7 / 8, 1 / 8)
    for t in range(_GRID[2]):
        forecast = mass @ kernel
        before = forecast.reshape(2, 128, 4, 4).sum(-1)
        # Sum reply-weighted MAP probabilities. The normalizers cancel.
        branches = before[..., None, None, :] * emission
        ev = branches.max(-1).sum(-1)
        selected = choice[..., t]
        selected[:] = t % 2
        diff = ev[1, :, 0] - ev[1, :, 1]
        selected[1, diff > _TIE] = 0
        selected[1, diff < -_TIE] = 1
        reply = h["obs"][..., t].astype(np.int64)
        weight = emission[selected, reply]
        mass = forecast * np.repeat(weight, 4, axis=-1)
        mass /= mass.sum(-1, keepdims=True)
        after = mass.reshape(2, 128, 4, 4).sum(-1)
        latest += (reply - bits[selected, latest]) * (2 - selected)
        paths[..., t, :] = np.stack((first, latest, _mode(before), _mode(after)), -1)
        prior[..., t, :] = before
        posterior[..., t, :] = after
        value[..., t, :] = ev

    out = {
        "choice": choice,
        "paths": paths,
        "prior": prior,
        "posterior": posterior,
        "value": value,
    }
    for name, expected in out.items():
        if expected.dtype.kind == "i":
            np.testing.assert_array_equal(h[name], expected, err_msg=name)
        else:
            np.testing.assert_allclose(
                h[name], expected, rtol=0, atol=_TIE, err_msg=name
            )
    return out
