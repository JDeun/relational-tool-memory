"""R8173. Choose a final exact check after two possibly correlated noisy reports."""

import numpy as np
from rtm_repair_memodriftprobe_filter import _BITS, _map
from rtm_repair_memolinkexpand_filter import _OLD, _RULE_BITS, _current, _maps
from rtm_repair_memolinkstream_filter import (
    _H,
    _LENGTH,
    _N,
    _STREAMS,
    _condition,
    _reply,
)

_INDEPENDENT = np.array([9, 3, 3, 1]) / 16
_SHARED = np.array([3, 0, 0, 1]) / 4
_CHECKS = np.array([0, 1, 4, 5, 6])
# Source observations for checks 4, 5, 6 are joint, first solo, second solo.
_EXACT = _RULE_BITS[[2, 0, 1]]


def _reports(calibration, report):
    codes = 2 * calibration[..., 0] + calibration[..., 1]
    tied = _SHARED[codes].prod(-1)
    shared = tied / (tied + _INDEPENDENT[codes].prod(-1))
    mix = np.broadcast_to(shared[:, None], report.shape).copy()
    mix[:, 2] = 0
    mix[:, 3] = 0.5
    noise = _INDEPENDENT + mix[..., None] * (_SHARED - _INDEPENDENT)
    noise[:, 5] = [1, 0, 0, 0]
    error = report[..., None] ^ (np.arange(8) >> 1)
    return shared, np.take_along_axis(noise, error, axis=2)


def _forecast(count, likelihood):
    high = 7.0**count
    stable = (1 + 6 * high / (high + 7.0 ** (8 - count))) / 8
    q = stable[:, None] * (1 - _H) + (1 - stable[:, None]) * _H
    old = likelihood[..., _OLD] @ np.array([0.25, 0.25, 0.5])
    new = likelihood[..., [1, 2, 4, 6, 7]].mean(-1)
    event = (1 - q[:, None]) * old[..., None] + q[:, None] * new[..., None]
    event = event.reshape(_STREAMS, _LENGTH, 6, 3)
    risk = np.empty((_STREAMS, _LENGTH, 6))
    weights = np.full((_STREAMS, 6, 3), 1 / 3)
    for t in range(_LENGTH):
        # Freeze risk before consuming these reports. Never learn from check 3.
        risk[:, t] = weights @ _H
        weights *= event[:, t]
        weights /= weights.sum(-1, keepdims=True)
        weights = (63 / 64) * weights + 1 / (64 * 3)
    risk = risk.reshape(_N, 6)
    risk[:, 4] = 0.5
    novelty = (1 - risk) * stable[:, None] + risk * (1 - stable[:, None])
    prior = np.repeat(novelty[..., None] / 5, 8, axis=2)
    prior[..., _OLD] = (1 - novelty[..., None]) * np.array([0.25, 0.25, 0.5])
    return risk, prior


def _last(state, rule):
    maps = _maps(rule)
    scores = np.zeros((*rule.shape[:-1], len(_CHECKS)))
    future = maps[..., 1:, :].max(-1).mean(-1)
    for q in (0, 1):
        now = sum(_current(state * (_BITS[q] == bit), maps).max(-1) for bit in (0, 1))
        scores[..., q] = (now + future) / 2
    for index, bits in enumerate(_EXACT, start=2):
        for bit in (0, 1):
            # Unnormalized masses already weight each branch by its probability.
            branch = _maps(rule * (bits == bit))
            scores[..., index] += (
                _current(state, branch).max(-1) + branch[..., 1:, :].max(-1).mean(-1)
            ) / 2
    scores[:, [1, 5], 3:] = -1
    return _CHECKS[_map(scores)]


def infer(prob, count, calibration, reveal):
    """Use only past calibration errors, public inputs and three batched replies."""
    prob, count, calibration = map(np.asarray, (prob, count, calibration))
    if (
        prob.shape != (_N, 4)
        or prob.dtype.kind != "f"
        or not np.isfinite(prob).all()
        or (prob < 0).any()
        or (np.abs(prob.sum(1) - 1) > 1e-12).any()
    ):
        raise ValueError("Expected normalized probabilities for four source states")
    if (
        count.shape != (_N,)
        or count.dtype.kind not in "iu"
        or (count < 0).any()
        or (count > 8).any()
    ):
        raise ValueError("Expected counts from eight historical rules")
    if (
        calibration.shape != (_N, 4, 2)
        or calibration.dtype.kind not in "iu"
        or not np.isin(calibration, (0, 1)).all()
    ):
        raise ValueError("Expected four past pairs of binary errors per case")
    state = np.broadcast_to(prob.astype(np.float64, copy=False)[:, None], (_N, 6, 4))
    probe = np.tile(np.array([2, 3, 4], np.int64), (_N, 6, 1))
    answer = np.empty_like(probe)
    for step in (0, 1):
        answer[..., step] = _reply(reveal, step, probe[..., step])
    shared, likelihood = _reports(calibration, 2 * answer[..., 0] + answer[..., 1])
    risk, prior = _forecast(count.astype(np.int64, copy=False), likelihood)
    choice = _last(state, _condition(prior, likelihood))
    probe[..., 2] = choice
    answer[..., 2] = _reply(reveal, 2, choice)
    reply = answer[..., 2, None]
    rule_check = choice[..., None] >= 4
    exact = _EXACT[np.maximum(choice - 4, 0)] == reply
    posterior = _condition(prior, likelihood * (~rule_check | exact))
    mass = state * (rule_check | (_BITS[choice % 2] == reply))
    total = mass.sum(-1, keepdims=True)
    if (total <= 0).any():
        raise ValueError("Impossible source observation")
    maps = _maps(posterior)
    return {
        "probe": probe,
        "answer": answer,
        "risk": risk,
        "shared": shared,
        "prior": prior,
        "posterior": posterior,
        "current": _map(_current(mass / total, maps)),
        "future": _map(maps[..., 1:, :]),
    }
