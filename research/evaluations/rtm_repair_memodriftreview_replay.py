"""R8113 replay by enumerating the sixteen possible noiseless reply strings."""

from itertools import product

import numpy as np
from rtm_repair_memodriftprobe_replay import _kernel, _mode

_N = 1024
_BITS = np.array(list(product(range(2), repeat=4)))


def _table():
    """Joint law of four true readings and final state, for each initial state."""
    kernel = _kernel()
    state = np.arange(16) // 4
    mass = np.eye(4)[:, None, state] / 4
    for t, mask in enumerate((2, 1, 2, 1)):
        allowed = (state & mask) == (_BITS[:, t, None] * mask)
        mass = (mass @ kernel) * allowed
    return mass.reshape(4, 16, 4, 4).sum(-1)


def _validate(h, exact, states):
    for name, data, shape, high in (
        ("initial", h["initial"], (_N,), 3),
        ("obs", h["obs"], (_N, 4), 1),
        ("pick", h["pick"], (_N, 4), 3),
        ("exact", exact, (_N, 4), 1),
        ("states", states, (_N, 5), 3),
    ):
        if (
            data.shape != shape
            or data.dtype.kind not in "iu"
            or (data < 0).any()
            or (data > high).any()
        ):
            raise ValueError(name)
    for name in ("belief", "joint", "error", "value"):
        data = h[name]
        shape = (_N, 4, 2, 4) if name == "joint" else (_N, 4)
        if (
            data.shape != shape
            or data.dtype != np.float64
            or not np.isfinite(data).all()
            or (data < 0).any()
            or (data > 1).any()
        ):
            raise ValueError(name)
    if not (np.sort(h["error"], axis=1) == np.array([1, 1, 1, 7]) / 16).all():
        raise ValueError("error")


def replay(h, exact, states):
    """Rebuild the pre-review choices, then condition on each disclosed bit."""
    _validate(h, exact, states)
    err = h["error"][:, None, :]
    like = np.where(h["obs"][:, None, :] == _BITS, 1 - err, err).prod(-1)
    mass = _table()[h["initial"]] * like[..., None]
    mass /= mass.sum(axis=(1, 2), keepdims=True)
    belief = mass.sum(axis=1)
    joint = np.einsum("nks,ktb->ntbs", mass, np.eye(2)[_BITS])
    value = joint.max(axis=3).sum(axis=2)
    for field, expected in (("belief", belief), ("joint", joint), ("value", value)):
        np.testing.assert_allclose(
            h[field], expected, rtol=0, atol=1e-12, err_msg=field
        )

    tied = value.max(axis=1, keepdims=True) - value <= 1e-12
    pick = np.column_stack(
        (
            3 - tied[:, ::-1].argmax(axis=1),
            np.full(_N, 3),
            h["error"].argmax(axis=1),
            np.random.default_rng(811302).integers(4, size=_N),
        )
    )
    np.testing.assert_array_equal(h["pick"], pick, err_msg="pick")
    same = pick[:, :, None] == pick[:, None, :]
    if (same & (exact[:, :, None] != exact[:, None, :])).any():
        raise ValueError("conflicting exact bits for one review position")
    # Given a true bit, its noisy reading contributes only a constant likelihood.
    corrected = joint[np.arange(_N)[:, None], pick, exact]
    corrected /= corrected.sum(axis=-1, keepdims=True)
    result = np.column_stack((_mode(belief), _mode(corrected)))
    np.testing.assert_array_equal(states, result, err_msg="states")
    return result
