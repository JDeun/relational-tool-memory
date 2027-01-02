"""R8157. Independently replay the seven policies that start with two interventions."""

import numpy as np
from rtm_repair_memolinkexpand_replay import (
    _ANSWER,
    _ORIGINAL,
    _PROJECT,
    _RULE,
    _S,
    _UNIFORM,
    _best,
    _next,
)

_N = 8192
_TOL = 1e-12
_NEW = (_ORIGINAL == 0) / 5


def _validate(prob, count, h):
    for name, x, shape in (
        ("prob", prob, (_N, 4)),
        ("prior", h["prior"], (_N, 7, 8)),
        ("posterior", h["posterior"], (_N, 7, 8)),
    ):
        if (
            x.shape != shape
            or x.dtype != np.float64
            or not np.isfinite(x).all()
            or (x < 0).any()
            or (np.abs(x.sum(-1) - 1) > _TOL).any()
        ):
            raise ValueError(name)
    for name, x, shape, upper in (
        ("count", count, (_N,), 8),
        ("probe", h["probe"], (_N, 7, 3), 4),
        ("answer", h["answer"], (_N, 7, 3), 1),
        ("current", h["current"], (_N, 7), 3),
        ("future", h["future"], (_N, 7, 3), 3),
    ):
        if (
            x.shape != shape
            or x.dtype.kind not in "iu"
            or (x < 0).any()
            or (x > upper).any()
        ):
            raise ValueError(name)
    if h["novel"].shape != (_N, 7) or h["novel"].dtype != np.bool_:
        raise ValueError("novel")


def _priors(count):
    # The two calibration likelihoods have a common denominator and
    # combinatorial factor. The remaining integer weights are powers of 7.
    k = count.astype(np.int64)
    high, low = 7**k, 7 ** (8 - k)
    persistent = (7 * high + low) / (8 * (high + low))
    switched = (high + 7 * low) / (8 * (high + low))
    novel = np.full((_N, 7, 1), 0.5)
    novel[:, 0, 0] = (3 * persistent + switched) / 4
    novel[:, 1, 0] = persistent
    novel[:, 3, 0] = 0.25
    novel[:, 5, 0] = 0
    prior = novel * _NEW + (1 - novel) * _ORIGINAL
    prior[:, 4] = _UNIFORM
    return prior


def _condition(source, prior, matches):
    outside = ~matches[:, _ORIGINAL[_RULE] > 0].any(axis=1)
    weight = source * matches * prior[:, _RULE]
    # A zero likelihood under the closed prior restarts from uniform
    # rules, retaining both the source prior and every observed answer.
    reset = (prior[:, _ORIGINAL == 0].sum(axis=1) == 0) & outside
    weight[reset] = source[reset] * matches[reset] / 8
    total = weight.sum(axis=1, keepdims=True)
    if (total <= 0).any():
        raise ValueError("Impossible answer")
    return weight / total, outside


def replay(prob, count, h):
    """Verify the priors, third probe and final predictions for all seven methods."""
    _validate(prob, count, h)
    prior = _priors(count)
    np.testing.assert_allclose(h["prior"], prior, rtol=0, atol=_TOL, err_msg="prior")
    np.testing.assert_array_equal(h["probe"][..., 0], 2, err_msg="probe 0")
    np.testing.assert_array_equal(h["probe"][..., 1], 3, err_msg="probe 1")
    source = prob[:, _S]
    used = np.zeros((_N, 5), dtype=bool)
    used[:, 2:4] = True
    consistent = np.ones((_N, 32), dtype=bool)
    modes = np.empty((_N, 7, 4), dtype=np.int64)
    novel = np.empty((_N, 7), dtype=bool)
    for method in range(7):
        answer = h["answer"][:, method]
        matches = (_ANSWER[2] == answer[:, :1]) & (_ANSWER[3] == answer[:, 1:2])
        mass, _ = _condition(source, prior[:, method], matches)
        third = _next(mass, used, False) if method < 6 else np.full(_N, 4)
        np.testing.assert_array_equal(
            h["probe"][:, method, 2], third, err_msg=f"probe 2 method {method}"
        )
        matches &= _ANSWER[third] == answer[:, 2:3]
        consistent &= matches
        if not consistent.any(axis=1).all():
            raise ValueError("Inconsistent answers across methods")
        mass, novel[:, method] = _condition(source, prior[:, method], matches)
        np.testing.assert_allclose(
            h["posterior"][:, method],
            mass.reshape(_N, 4, 8).sum(axis=1),
            rtol=0,
            atol=_TOL,
            err_msg=f"posterior {method}",
        )
        modes[:, method] = _best((mass @ _PROJECT).reshape(_N, 4, 4))
    current, future = modes[..., 0], modes[..., 1:]
    for name, expected in (("current", current), ("future", future), ("novel", novel)):
        np.testing.assert_array_equal(h[name], expected, err_msg=name)
    return current, future, novel
