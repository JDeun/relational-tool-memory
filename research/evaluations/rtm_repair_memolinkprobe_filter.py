"""R8149. Two distinct checks of service changes or their causal assignment."""

from itertools import combinations

import numpy as np
from rtm_repair_memodriftprobe_filter import _map

_FIXED = np.array(list(combinations(range(4), 2)), np.int64)
_STATE = np.repeat(np.arange(4), 3)
_RELATION = np.tile(np.arange(3), 4)
_SWAPPED = (_STATE >> 1) + 2 * (_STATE & 1)
_EFFECT = np.choose(_RELATION, (_STATE, _SWAPPED, 0))
_PROJECTION = np.eye(4)[_EFFECT]
_ANSWERS = np.stack((_STATE >> 1, _STATE & 1, _RELATION == 0, _RELATION == 1))
# Each latent world contributes to one response and one effective state for
# each check. The matrix columns index (check, response, effective state).
_OBSERVABLE = (
    np.eye(2)[_ANSWERS.T][..., None] * _PROJECTION[:, None, None, :]
).reshape(12, 32)


def _value(mass):
    """Expected MAP accuracy after one check, scaled by incoming branch mass."""
    outcomes = (mass @ _OBSERVABLE).reshape(*mass.shape[:-1], 4, 2, 4)
    return outcomes.max(axis=-1).sum(axis=-1)


def _plan(mass):
    """Integrate the best permitted second check separately for each reply."""
    score = np.zeros((len(mass), 4))
    for probe in range(4):
        for bit in (0, 1):
            branch = mass * (_ANSWERS[probe] == bit)
            continuation = _value(branch)
            continuation[:, probe] = -1
            score[:, probe] += continuation.max(1)
    return _map(score)


def _read(mass, choice, step, reveal):
    answer = np.asarray(reveal(step, choice.copy()))
    if (
        answer.shape != choice.shape
        or answer.dtype.kind not in "iu"
        or not np.isin(answer, (0, 1)).all()
    ):
        raise ValueError("Expected one exact binary reply per policy")
    updated = mass * (_ANSWERS[choice] == answer[..., None])
    evidence = updated.sum(-1, keepdims=True)
    if (evidence <= 0).any():
        raise ValueError("Impossible reply given the prior and earlier check")
    return updated / evidence, answer


def infer(prob, reveal):
    """Compute actions from public probabilities and two sequential replies."""
    prob = np.asarray(prob)
    if (
        prob.shape != (8192, 4)
        or prob.dtype.kind != "f"
        or not np.isfinite(prob).all()
        or (prob < 0).any()
        or (np.abs(prob.sum(1) - 1) > 1e-12).any()
    ):
        raise ValueError("Expected normalized probabilities for four change states")
    initial = (prob[..., None] * np.array([0.5, 0.25, 0.25])).reshape(8192, 12)
    probe = np.empty((8192, 8, 2), np.int64)
    probe[:, 2:] = _FIXED
    probe[:, 0, 0] = _plan(initial)
    probe[:, 1, 0] = _map(_value(initial))
    answer = np.empty_like(probe)
    post = np.empty((8192, 8, 3, 4), np.float64)
    belief = np.empty((8192, 8, 3, 3), np.float64)

    mass = np.broadcast_to(initial[:, None], (8192, 8, 12))
    for stage in range(3):
        post[:, :, stage] = mass @ _PROJECTION
        belief[:, :, stage] = mass.reshape(8192, 8, 4, 3).sum(axis=2)
        if stage == 2:
            break
        if stage == 1:
            # Conditional values use normalized mass, so the tie tolerance
            # does not depend on the probability of the observed reply.
            continuation = _value(mass[:, :2])
            np.put_along_axis(continuation, probe[:, :2, :1], -1.0, axis=2)
            probe[:, :2, 1] = _map(continuation)
        mass, answer[:, :, stage] = _read(mass, probe[:, :, stage], stage, reveal)

    return {
        "probe": probe,
        "answer": answer,
        "paths": _map(post),
        "belief": belief,
        "post": post,
    }
