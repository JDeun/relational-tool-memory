"""R8151. Replay service and relation probes by enumerating two-step plans."""

from itertools import combinations, product

import numpy as np

_N = 8192
_TOL = 1e-12
_FIXED = np.array(list(combinations(range(4), 2)))
_S, _LINK = np.array(list(product(range(4), range(3)))).T
_OUTCOME = np.column_stack((_S // 2, _S % 2, _LINK == 0, _LINK == 1))
_T = np.choose(_LINK, (_S, 2 * (_S % 2) + _S // 2, 0))
_TARGET = np.eye(4)[_T]
_CAUSE = np.eye(3)[_LINK]


def _validate(prob, h):
    for name, x, shape in (
        ("prob", prob, (_N, 4)),
        ("belief", h["belief"], (_N, 8, 3, 3)),
        ("post", h["post"], (_N, 8, 3, 4)),
    ):
        if (
            x.shape != shape
            or x.dtype != np.float64
            or not np.isfinite(x).all()
            or (x < 0).any()
            or (x > 1 + _TOL).any()
            or (np.abs(x.sum(-1) - 1) > _TOL).any()
        ):
            raise ValueError(name)
    for name, shape, high in (
        ("probe", (_N, 8, 2), 3),
        ("answer", (_N, 8, 2), 1),
        ("paths", (_N, 8, 3), 3),
    ):
        a = h[name]
        if a.shape != shape or a.dtype != np.int64 or (a < 0).any() or (a > high).any():
            raise ValueError(name)


def _best(scores):
    return (scores.max(-1, keepdims=True) - scores <= _TOL).argmax(-1)


def _greedy(mass, used=None):
    """Each branch contributes the largest joint mass of a target and an answer."""
    score = np.empty((len(mass), 4))
    for probe in range(4):
        partition = np.eye(8)[4 * _OUTCOME[:, probe] + _T]
        joint = (mass @ partition).reshape(-1, 2, 4)
        score[:, probe] = joint.max(-1).sum(-1)
    if used is not None:
        score[np.arange(len(mass)), used] = -np.inf
    return _best(score)


def _first(mass):
    """Compare four first probes, each with 3 x 3 legal continuation plans."""
    value = np.empty((len(mass), 4))
    for first in range(4):
        branches = []
        for second in range(4):
            if second != first:
                cell = 8 * _OUTCOME[:, first] + 4 * _OUTCOME[:, second] + _T
                joint = (mass @ np.eye(16)[cell]).reshape(-1, 2, 2, 4)
                branches.append(joint.max(-1).sum(-1))
        value[:, first] = np.maximum.reduce(
            [left[:, 0] + right[:, 1] for left, right in product(branches, repeat=2)]
        )
    return _best(value)


def replay(prob, h):
    """Reconstruct all posteriors and decisions from revealed answers only."""
    _validate(prob, h)
    prior = prob[:, _S] * np.array([0.5, 0.25, 0.25])[_LINK]
    mass = np.broadcast_to(prior[:, None, :], (_N, 8, 12))
    paths = np.empty((_N, 8, 3), dtype=np.int64)
    consistent = np.ones((_N, 12), dtype=bool)
    choices = np.empty((_N, 8, 2), dtype=np.int64)
    choices[:, 2:] = _FIXED
    choices[:, 0, 0] = _first(prior)
    choices[:, 1, 0] = _greedy(prior)
    for step in range(3):
        posterior = mass @ _TARGET
        paths[..., step] = _best(posterior)
        for name, expected in (("post", posterior), ("belief", mass @ _CAUSE)):
            np.testing.assert_allclose(
                h[name][:, :, step],
                expected,
                atol=_TOL,
                rtol=0,
                err_msg=f"{name} at {step}",
            )
        if step == 2:
            break
        if step == 1:
            # At this decision node both adaptive policies have just one
            # opportunity left. Compare normalized probabilities after reply 0.
            chosen = _greedy(mass[:, :2].reshape(-1, 12), choices[:, :2, 0].ravel())
            choices[:, :2, 1] = chosen.reshape(_N, 2)
        query = choices[..., step]
        np.testing.assert_array_equal(
            h["probe"][..., step], query, err_msg=f"probe at {step}"
        )
        agrees = _OUTCOME.T[query] == h["answer"][..., step, None]
        consistent &= agrees.all(axis=1)
        if not consistent.any(axis=1).all():
            raise ValueError("Inconsistent answers across probes")
        mass = mass * agrees
        probability = mass.sum(-1, keepdims=True)
        if (probability <= 0).any():
            raise ValueError("Zero-probability answer")
        mass /= probability
    np.testing.assert_array_equal(h["paths"], paths, err_msg="paths")
    return paths
