"""R8178. Enumerate joint per-case evidence and replay the nine risk states."""

from itertools import product

import numpy as np
from rtm_repair_memolinkchallenge_replay import _NEW
from rtm_repair_memolinkexpand_replay import (
    _ANSWER,
    _BRANCH,
    _ORIGINAL,
    _PROJECT,
    _RULE,
    _S,
    _best,
)
from rtm_repair_memolinknoise_replay import (
    _H,
    _INDEPENDENT,
    _ORIGINAL_BIT,
    _PROBES,
    _SHARED,
)

_N = 8192
_TOL = 1e-12
_GRID = np.array(list(product(_H, [0, 0.5, 1])))


def _validate(prob, count, calibration, h):
    for name, x, shape, limit in (
        ("count", count, (_N,), 8),
        ("calibration", calibration, (_N, 4, 2), 1),
        ("probe", h["probe"], (_N, 6, 3), 6),
        ("answer", h["answer"], (_N, 6, 3), 1),
        ("current", h["current"], (_N, 6), 3),
        ("future", h["future"], (_N, 6, 3), 3),
    ):
        if (
            x.shape != shape
            or x.dtype.kind not in "iu"
            or (x < 0).any()
            or (x > limit).any()
        ):
            raise ValueError(name)
    for name, x, shape in (
        ("prob", prob, (_N, 4)),
        ("risk", h["risk"], (_N, 6, 2)),
        ("loss", h["loss"], (_N, 6)),
        ("posterior", h["posterior"], (_N, 6, 8)),
    ):
        if (
            x.shape != shape
            or x.dtype != np.float64
            or not np.isfinite(x).all()
            or (x < 0).any()
            or (name in ("prob", "posterior") and (abs(x.sum(-1) - 1) > _TOL).any())
        ):
            raise ValueError(name)
    np.testing.assert_array_equal(h["probe"][..., 0], 2, err_msg="probe 0")
    np.testing.assert_array_equal(h["probe"][..., 1], 3, err_msg="probe 1")
    if not (h["answer"][..., :2] == h["answer"][:, :1, :2]).all():
        raise ValueError("Inconsistent singleton reports")


def _initial():
    # A pinned coordinate cannot move, including during the uniform refresh.
    identity = np.eye(3)
    refresh = identity * (63 / 64) + 1 / 192
    initial = np.ones((6, 9))
    initial[2:5] = _GRID[:, 1] == np.array([[0], [0.5], [1]])
    initial[5] = _GRID[:, 0] == 0.5
    transition = np.stack(
        [np.kron(refresh, refresh)] * 2
        + [np.kron(refresh, identity)] * 3
        + [np.kron(identity, refresh)]
    )
    return initial / initial.sum(-1, keepdims=True), transition


def _evidence(count, calibration, reports):
    """Joint P(rule, noisy pair | h, g, observed calibration) for all nine nodes."""
    h, g = _GRID.T
    k = count.astype(np.int64)
    high, low = 7**k, 7 ** (8 - k)
    stable = ((7 * high + low) / (8 * (high + low)))[:, None]
    novelty = stable * (1 - h) + (1 - stable) * h
    prior = (1 - novelty[..., None]) * _ORIGINAL + novelty[..., None] * _NEW
    past = calibration.astype(np.int64) @ np.array([2, 1])
    shared, separate = _SHARED[past].prod(1), _INDEPENDENT[past].prod(1)
    common = (shared / (shared + separate))[:, None]
    now = common * (1 - g) + (1 - common) * g
    obs = reports.astype(np.int64) @ np.array([2, 1])
    errors = obs[:, None, None] ^ (np.arange(8) >> 1)
    likelihood = (
        now[..., None] * _SHARED[errors] + (1 - now[..., None]) * _INDEPENDENT[errors]
    )
    return prior * likelihood


def _choose(mass):
    score = []
    for bit in _ORIGINAL_BIT:
        joint = (mass @ _BRANCH[bit]).reshape(-1, 4, 2, 4)
        accuracy = joint.max(axis=-1).sum(axis=-1)
        score.append((accuracy[:, 0] + accuracy[:, 1:].mean(axis=1)) / 2)
    return _best(np.column_stack(score))


def replay(prob, count, calibration, h):
    """Check six sequential filters on 32 independent streams of 256 cases."""
    _validate(prob, count, calibration, h)
    evidence = _evidence(count, calibration, h["answer"][:, 0, :2])
    initial, transition = _initial()
    weights = np.broadcast_to(initial, (32, 6, 9))
    risk = np.empty((_N, 6, 2))
    loss = np.empty((_N, 6))
    rules = np.empty((_N, 6, 8))
    modes = np.empty((_N, 6, 4), dtype=np.int64)
    for step in range(256):
        rows = slice(step, _N, 256)
        risk[rows] = weights @ _GRID
        # For each risk hypothesis expand to all 4 sources x 8 rules.
        worlds = prob[rows, None, :][:, :, _S] * evidence[rows][:, :, _RULE]
        mass = weights @ worlds
        observed = mass.sum(axis=-1, keepdims=True)
        loss[rows] = -np.log(observed[..., 0])
        normalized = (mass / observed).reshape(-1, 32)
        selected = _choose(normalized).reshape(32, 6)
        np.testing.assert_array_equal(
            h["probe"][rows, :, 2], _PROBES[selected], err_msg=f"probe at {step}"
        )

        agrees = _ANSWER[_ORIGINAL_BIT[selected]] == h["answer"][rows, :, 2, None]
        if not agrees.all(axis=1).any(axis=1).all():
            raise ValueError("Inconsistent exact answers")
        mass *= agrees
        total = mass.sum(axis=-1, keepdims=True)
        if (total <= 0).any():
            raise ValueError("Impossible exact answer")
        mass /= total
        rules[rows] = mass.reshape(32, 6, 4, 8).sum(axis=2)
        modes[rows] = _best((mass @ _PROJECT).reshape(32, 6, 4, 4))

        # Only method 1 omits the last observation from its risk update.
        # The observed choice is a decision, not an extra likelihood factor.
        agrees[:, 1] = True
        likelihood = agrees.astype(float) @ worlds.swapaxes(1, 2)
        updated = weights * likelihood
        updated /= updated.sum(axis=-1, keepdims=True)
        weights = np.einsum("smi,mij->smj", updated, transition)

    for name, expected in (("risk", risk), ("loss", loss), ("posterior", rules)):
        np.testing.assert_allclose(h[name], expected, rtol=0, atol=_TOL, err_msg=name)
    current, future = modes[..., 0], modes[..., 1:]
    np.testing.assert_array_equal(h["current"], current, err_msg="current")
    np.testing.assert_array_equal(h["future"], future, err_msg="future")
    return current, future
