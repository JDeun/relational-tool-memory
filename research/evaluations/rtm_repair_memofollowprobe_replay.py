"""R8190. Replay action-specific probes by enumerating the 16 binary state maps."""

import numpy as np
from rtm_repair_memolinkexpand_replay import _ANSWER, _BRANCH, _RULE, _S, _best
from rtm_repair_memolinkfeedback_replay import _evidence, _initial
from rtm_repair_memolinknoise_replay import _ORIGINAL_BIT, _PROBES

_N = 8192
_TOL = 1e-12
_MASK = 1 << np.arange(4)
_MAPS = ((np.arange(16) & _MASK[:, None]) > 0).astype(np.float64)


def _validate(prob, count, calibration, reports, table, index, y):
    for name, x, shape, high in (
        ("count", count, (_N,), 8),
        ("calibration", calibration, (_N, 4, 2), 1),
        ("reports", reports, (_N, 2), 1),
        ("index", index, (_N,), 127),
        ("choice", y["choice"], (2, _N, 2, 23), 6),
        ("answer", y["answer"], (2, _N, 2, 23), 1),
    ):
        if (
            x.shape != shape
            or x.dtype.kind not in "iu"
            or (x < 0).any()
            or (x > high).any()
        ):
            raise ValueError(name)
    for name, x, shape in (
        ("prob", prob, (_N, 4)),
        ("rule", y["rule"], (_N, 8)),
    ):
        if (
            x.shape != shape
            or x.dtype != np.float64
            or not np.isfinite(x).all()
            or (x < 0).any()
            or (abs(x.sum(axis=-1) - 1) > _TOL).any()
        ):
            raise ValueError(name)
    if table.shape != (2, 128, 2, 4, 23) or table.dtype != np.bool_:
        raise ValueError("table")
    if (
        y["prediction"].shape != (2, _N, 4, 2, 2, 23)
        or y["prediction"].dtype != np.bool_
    ):
        raise ValueError("prediction")
    if "index" in y:
        np.testing.assert_array_equal(y["index"], index, err_msg="index")


def _rules(count, calibration, reports):
    # Replay the second R8176 arm. The chosen third answer never enters
    # this recursion, so all readers share exactly the same history.
    evidence = _evidence(count, calibration, reports)
    start, transition = _initial()
    weights = np.broadcast_to(start[1], (32, 9))
    rule = np.empty((_N, 8))
    for t in range(256):
        rows = slice(t, _N, 256)
        joint = weights[..., None] * evidence[rows]
        joint /= joint.sum(axis=(1, 2), keepdims=True)
        rule[rows] = joint.sum(axis=1)
        weights = joint.sum(axis=2) @ transition[1]
    return rule


def _candidates(mass, codes):
    n = len(mass)
    score = np.empty((n, 2, 2, 23, 5))
    # Case, probe, exact outcome, binary state map, time contingency.
    lookup = np.empty((n, 5, 2, 16, 4), dtype=bool)
    for j, bit in enumerate(_ORIGINAL_BIT):
        branch = (mass @ _BRANCH[bit]).reshape(n, 4, 2, 4)
        state = branch.max(axis=-1).sum(axis=2)
        generic = (state[:, 0] + state[:, 1:].mean(axis=1)) / 2
        score[:, :, 0, :, j] = generic[:, None, None]

        # For each binary map sum over states giving the same action
        # before maximizing, separately in the two possible answer branches.
        yes = branch @ _MAPS
        no = branch @ (1 - _MAPS)
        hit = np.maximum(yes, no).sum(axis=2)
        value = (hit[:, 0] + hit[:, 1:].mean(axis=1)) / 2
        both = value[np.arange(n)[:, None, None, None], codes]
        score[:, :, 1, :, j] = both.mean(axis=-1)
        total = yes + no
        p = np.divide(yes, total, out=np.zeros_like(yes), where=total > 0)
        lookup[:, j] = (p > 0.5 + _TOL).transpose(0, 2, 3, 1)
    return _best(score), lookup


def _verify_replies(mass, selected, answers):
    # Every exact probe observes the same latent world, regardless of
    # the model, method or decoder that selected it.
    possible = mass > 0
    for j, bit in enumerate(_ORIGINAL_BIT):
        used = selected == j
        for value in (0, 1):
            rows = (used & (answers == value)).any(axis=(1, 2, 3))
            possible[rows] &= _ANSWER[bit] == value
    if not possible.any(axis=1).all():
        raise ValueError("Inconsistent exact answers")


def replay(prob, count, calibration, reports, table, index, y):
    """Check posterior, decisions and predictions using only the recorded inputs."""
    _validate(prob, count, calibration, reports, table, index, y)
    rule = _rules(count, calibration, reports)
    np.testing.assert_allclose(y["rule"], rule, rtol=0, atol=_TOL, err_msg="rule")
    # Sentence, model, decoder, quantity. Each table row is a four-bit key.
    assignments = table.transpose(1, 0, 4, 2, 3) @ _MASK
    result = np.empty_like(y["prediction"])
    for start in range(0, _N, 128):
        rows = slice(start, start + 128)
        codes = assignments[index[rows]]
        mass = prob[rows][:, _S] * rule[rows][:, _RULE]
        selected, lookup = _candidates(mass, codes)
        np.testing.assert_array_equal(
            y["choice"][:, rows], _PROBES[selected].swapaxes(0, 1), err_msg="choice"
        )
        answers = y["answer"][:, rows].swapaxes(0, 1)
        _verify_replies(mass, selected, answers)
        decisions = lookup[
            np.arange(128)[:, None, None, None, None],
            selected[..., None],
            answers[..., None],
            codes[:, :, None],
        ].transpose(1, 0, 5, 4, 2, 3)
        np.testing.assert_array_equal(
            y["prediction"][:, rows], decisions, err_msg="prediction"
        )
        result[:, rows] = decisions
    return result
