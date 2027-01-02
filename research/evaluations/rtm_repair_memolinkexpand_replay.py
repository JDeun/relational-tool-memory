"""R8154. Replay exact probes by enumerating all 32 source and rule pairs."""

from itertools import combinations, product

import numpy as np

_N = 8192
_TOL = 1e-12
_S, _RULE = np.array(list(product(range(4), range(8)))).T
_HIGH, _MID, _LOW = _RULE >> 2, (_RULE >> 1) & 1, _RULE & 1
_ANSWER = np.array([_S >> 1, _S & 1, _HIGH, _MID, _LOW])
_FIXED = np.array(list(combinations(range(5), 3)))
_ORIGINAL = np.array([1, 0, 0, 1, 0, 2, 0, 0]) / 4
_MIX = np.array([15, 4, 4, 15, 4, 30, 4, 4]) / 80
_UNIFORM = np.full(8, 1 / 8)
# For 01 and 10 the two target bits exchange roles. For 11 they agree.
_FUTURE = np.column_stack((2 * _MID + _HIGH, 2 * _HIGH + _MID, 3 * _LOW))
_NOW = np.choose(_S, (0, *_FUTURE.T))
_TARGET = np.column_stack((_NOW, _FUTURE))
_PROJECT = np.eye(4)[_TARGET].reshape(32, 16)
# Each matrix groups mass by task, observed bit and resulting target code.
_BRANCH = np.eye(8)[4 * _ANSWER[..., None] + _TARGET].reshape(5, 32, 32)


def _validate(prob, h):
    for name, x, shape in (
        ("prob", prob, (_N, 4)),
        ("posterior", h["posterior"], (_N, 14, 8)),
    ):
        if (
            x.shape != shape
            or x.dtype != np.float64
            or not np.isfinite(x).all()
            or (x < 0).any()
            or (np.abs(x.sum(-1) - 1) > _TOL).any()
        ):
            raise ValueError(name)
    for name, shape, upper in (
        ("probe", (_N, 14, 3), 4),
        ("answer", (_N, 14, 3), 1),
        ("current", (_N, 14), 3),
        ("future", (_N, 14, 3), 3),
    ):
        a = h[name]
        if (
            a.shape != shape
            or a.dtype != np.int64
            or (a < 0).any()
            or (a > upper).any()
        ):
            raise ValueError(name)
    if h["novel"].shape != (_N, 14) or h["novel"].dtype != np.bool_:
        raise ValueError("novel")


def _best(scores):
    return (scores.max(-1, keepdims=True) - scores <= _TOL).argmax(-1)


def _condition(source, matches, method):
    outside = ~matches[:, _ORIGINAL[_RULE] > 0].any(axis=1)
    prior = (_MIX, _MIX, _UNIFORM, _ORIGINAL)[method] if method < 4 else _MIX
    # Reapply the entire evidence mask to the source prior. In particular
    # no original-only posterior survives once all three rules contradict it.
    mass = source * matches
    if method == 3:
        mass *= np.where(outside[:, None], _UNIFORM[_RULE], prior[_RULE])
    else:
        mass *= prior[_RULE]
    total = mass.sum(axis=1, keepdims=True)
    if (total <= 0).any():
        raise ValueError("Impossible observed answer")
    return mass / total, outside


def _next(mass, used, current_only):
    scores = np.empty((_N, 5))
    for query in range(5):
        branches = (mass @ _BRANCH[query]).reshape(_N, 4, 2, 4)
        task = branches.max(axis=3).sum(axis=2)
        scores[:, query] = (
            task[:, 0] if current_only else (task[:, 0] + task[:, 1:].mean(axis=1)) / 2
        )
    scores[used] = -np.inf
    return _best(scores)


def replay(prob, h):
    """Validate every policy's choices and return current, future and novelty."""
    _validate(prob, h)
    source = prob[:, _S]
    consistent = np.ones((_N, 32), dtype=bool)
    modes = np.empty((_N, 14, 4), dtype=np.int64)
    novel = np.empty((_N, 14), dtype=bool)
    for method in range(14):
        matches = np.ones_like(consistent)
        used = np.zeros((_N, 5), dtype=bool)
        for step in range(3):
            if method < 4:
                mass, _ = _condition(source, matches, method)
                query = _next(mass, used, method == 1)
            else:
                query = np.full(_N, _FIXED[method - 4, step])
            np.testing.assert_array_equal(
                h["probe"][:, method, step], query, err_msg=f"probe {method}/{step}"
            )
            used[np.arange(_N), query] = True
            matches &= _ANSWER[query] == h["answer"][:, method, step, None]
        consistent &= matches
        if not consistent.any(axis=1).all():
            raise ValueError("Inconsistent answers across methods")
        mass, novel[:, method] = _condition(source, matches, method)
        rule = mass.reshape(_N, 4, 8).sum(axis=1)
        np.testing.assert_allclose(
            h["posterior"][:, method],
            rule,
            rtol=0,
            atol=_TOL,
            err_msg=f"posterior {method}",
        )
        modes[:, method] = _best((mass @ _PROJECT).reshape(_N, 4, 4))
    current, future = modes[..., 0], modes[..., 1:]
    for key, result in (("current", current), ("future", future), ("novel", novel)):
        np.testing.assert_array_equal(h[key], result, err_msg=key)
    return current, future, novel
