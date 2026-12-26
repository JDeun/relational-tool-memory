"""R8133. Replay recorder pooling by enumerating all possible orientation tuples."""

from itertools import product

import numpy as np

_TOL = 1e-12
_GRID = (1024, 8, 6)
_BITS = np.array(list(product((0, 1), repeat=2)))


def _validate(h):
    for name, shape, high in (
        ("flag", (1024, 8, 4), 1),
        ("errors", (1024, 8, 4), 1),
        ("current", (1024, 8, 2), 1),
        ("obs", (1024, 8, 2), 1),
        ("pre", _GRID, 3),
        ("choice", _GRID, 1),
        ("review", _GRID, 1),
        ("paths", _GRID, 3),
    ):
        x = h[name]
        if (
            x.shape != shape
            or x.dtype.kind not in "biu"
            or (x < 0).any()
            or (x > high).any()
        ):
            raise ValueError(name)
    for name, shape in (
        ("common", (1024,)),
        ("belief", _GRID),
        ("posterior", (*_GRID, 4)),
    ):
        x = h[name]
        if x.shape != shape or x.dtype != np.float64 or not np.isfinite(x).all():
            raise ValueError(name)


def _normalize(a):
    return a / a.sum(-1, keepdims=True)


def _belief(flag, errors):
    # Keep the shared hypotheses distinct from the two identical orientation
    # tuples that are also possible under independence.
    patterns = np.array(list(product((0, 1), repeat=8)) + [(0,) * 8, (1,) * 8])
    mass = np.full((len(flag), len(patterns)), 0.5 / 256)
    mass[:, -2:] = 0.5 / 2
    error = np.where(flag[..., None] == np.arange(2), 1 / 16, 7 / 16)
    likelihood = np.where(errors[..., None], error, 1 - error).prod(axis=2)
    for recorder in range(8):
        mass *= likelihood[:, recorder, patterns[:, recorder]]
    combined = _normalize(mass)
    common = combined[:, -2:].sum(axis=1)
    mixture = combined @ patterns
    individual = _normalize(mass[:, :256]) @ patterns[:256]
    shared = _normalize(mass[:, 256:]) @ patterns[256:]
    hard = np.where(common[:, None] > 0.5 + _TOL, shared, individual)
    flat = np.full_like(hard, 0.5)
    return common, np.stack(
        (mixture, individual, shared, hard, flat, np.zeros_like(flat)), axis=2
    )


def _posterior(current, obs, belief):
    # Marginalize *one* orientation only after multiplying both report
    # probabilities. No other recorder's current evidence enters this update.
    mass = np.zeros((*belief.shape, 4))
    for orientation in (0, 1):
        error = np.where(current == orientation, 1 / 16, 7 / 16)
        likelihood = np.where(
            obs[..., None, :] == _BITS, 1 - error[..., None, :], error[..., None, :]
        ).prod(axis=-1)
        weight = belief if orientation else 1 - belief
        mass += weight[..., None] * likelihood[..., None, :]
    return _normalize(mass * np.array([9, 3, 3, 1]))


def _mode(a):
    return (a >= a.max(-1, keepdims=True) - _TOL).argmax(-1)


def replay(h):
    """Check the logged probabilities and actions without the hidden simulation."""
    _validate(h)
    common, belief = _belief(h["flag"], h["errors"])
    posterior = _posterior(h["current"], h["obs"], belief)
    for name, expected in (
        ("common", common),
        ("belief", belief),
        ("posterior", posterior),
    ):
        np.testing.assert_allclose(h[name], expected, atol=_TOL, rtol=0, err_msg=name)

    p00, p01, p10, p11 = np.moveaxis(posterior, -1, 0)
    first = np.maximum(p00, p01) + np.maximum(p10, p11)
    second = np.maximum(p00, p10) + np.maximum(p01, p11)
    choice = (second > first + _TOL).astype(np.int64)
    np.testing.assert_array_equal(h["pre"], _mode(posterior), err_msg="pre")
    np.testing.assert_array_equal(h["choice"], choice, err_msg="choice")

    # A shared query has a single answer even if several methods select it.
    review = h["review"]
    for service in (0, 1):
        selected = choice == service
        if (
            (selected & (review == 0)).any(-1) & (selected & (review == 1)).any(-1)
        ).any():
            raise ValueError("Conflicting review bits for the same service")
    compatible = _BITS.T[choice] == review[..., None]
    after = _normalize(posterior * compatible)
    np.testing.assert_array_equal(h["paths"], _mode(after), err_msg="paths")
    return posterior
