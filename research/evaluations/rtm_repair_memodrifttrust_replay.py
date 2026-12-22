"""R8116 public replay using explicit 32-node Markov kernels."""

import numpy as np
from rtm_repair_memodriftprobe_replay import _kernel, _mode

_GRID = (2, 128, 24)


def _validate(h):
    for name, shape, low, high in (
        ("initial", _GRID[:2], 0, 3),
        ("obs", _GRID, 0, 1),
        ("flag", _GRID, 0, 1),
        ("review", _GRID, -1, 1),
        ("paths", (*_GRID, 7), 0, 3),
    ):
        x = h[name]
        if (
            x.shape != shape
            or x.dtype.kind not in "iu"
            or (x < low).any()
            or (x > high).any()
        ):
            raise ValueError(name)
    if not ((h["review"] >= 0) == (np.arange(24) % 6 == 0)).all():
        raise ValueError("review timing")
    for name, width in (("posterior", 4), ("belief", 3)):
        x = h[name]
        if (
            x.shape != (*_GRID, width)
            or x.dtype != np.float64
            or not np.isfinite(x).all()
            or (x < 0).any()
            or (x > 1).any()
        ):
            raise ValueError(name)


def _kernels():
    # Node index = 16 * interpretation + 4 * state + cause.
    base = _kernel()
    adaptive = np.kron(np.array([[15, 1], [1, 15]]) / 16, base)
    fixed = np.kron(np.eye(2), base)
    return np.stack((adaptive, fixed, fixed, fixed, adaptive))


def replay(h):
    """Infer all seven actions before exposing each post-decision review."""
    _validate(h)
    transition = _kernels()
    interp, index = divmod(np.arange(32), 16)
    state = index // 4
    latest = h["initial"].astype(np.int64).reshape(256)
    mass = np.broadcast_to((latest[:, None] == state) / 8, (5, 256, 32))
    paths = np.empty((256, 24, 7), np.int64)
    for t in range(24):
        mask = 2 if t % 2 == 0 else 1
        obs = h["obs"][..., t].astype(np.int64).reshape(256, 1)
        flag = h["flag"][..., t].astype(np.int64).reshape(256, 1)
        observed = (state & mask) == mask * obs
        error = (1 + 6 * (flag ^ interp)) / 16
        rates = np.broadcast_to(error, mass.shape).copy()
        # Trust and flat ignore the interpretation coordinate altogether.
        rates[2] = (1 + 6 * flag) / 16
        rates[3] = 1 / 4
        mass = (mass @ transition) * np.where(observed, 1 - rates, rates)
        mass /= mass.sum(axis=-1, keepdims=True)
        marginal = mass.reshape(5, 256, 2, 4, 4).sum(axis=(2, 4))
        belief = mass[[0, 1, 4], :, 16:].sum(axis=-1).T
        for name, values in (("posterior", marginal[0]), ("belief", belief)):
            np.testing.assert_allclose(
                h[name][:, :, t].reshape(values.shape),
                values,
                rtol=0,
                atol=1e-12,
                err_msg=f"{name} at {t}",
            )
        paths[:, t, :5] = _mode(marginal).T
        force = marginal[0] * ((np.arange(4) & mask) == mask * obs)
        paths[:, t, 5] = _mode(force / force.sum(axis=-1, keepdims=True))
        latest = (latest & ~mask) | (mask * obs[:, 0])
        paths[:, t, 6] = latest

        if t % 6 == 0:
            true = h["review"][..., t].astype(np.int64).reshape(256, 1)
            # Preserve evidence about the sensor while conditioning on the true bit.
            mass[:4] *= (state & mask) == mask * true
            mass[:4] /= mass[:4].sum(axis=-1, keepdims=True)
            latest = (latest & ~mask) | (mask * true[:, 0])
    result = paths.reshape(*_GRID, 7)
    np.testing.assert_array_equal(h["paths"], result, err_msg="paths")
    return result
