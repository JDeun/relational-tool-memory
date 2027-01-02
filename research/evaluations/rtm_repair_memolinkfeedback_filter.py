"""R8176. Propagate joint uncertainty in rule reversal and error dependence."""

from functools import partial

import numpy as np
from rtm_repair_memodriftprobe_filter import _BITS, _map
from rtm_repair_memolinkexpand_filter import _OLD, _current, _maps
from rtm_repair_memolinknoise_filter import _CHECKS, _EXACT, _INDEPENDENT, _SHARED
from rtm_repair_memolinkstream_filter import _H, _LENGTH, _N, _STREAMS, _reply

_G = np.array([0, 0.5, 1.0])
_TRANSITION = (63 * np.eye(3) + 1 / 3) / 64


def _initial():
    h = np.full((6, 3), 1 / 3)
    g = h.copy()
    h[5] = [0, 1, 0]
    g[2:5] = np.eye(3)
    ht = np.tile(_TRANSITION, (6, 1, 1))
    gt = ht.copy()
    ht[5] = np.eye(3)
    gt[2:5] = np.eye(3)
    weights = np.tile(h[:, :, None] * g[:, None, :], (_STREAMS, 1, 1, 1))
    return weights, ht, gt


def _factors(count, calibration, report):
    high = 7.0**count
    stable = (1 + 6 * high / (high + 7.0 ** (8 - count))) / 8
    novelty = stable[:, None] * (1 - _H) + (1 - stable[:, None]) * _H
    rules = np.repeat(novelty[..., None] / 5, 8, axis=2)
    rules[..., _OLD] = (1 - novelty[..., None]) * np.array([0.25, 0.25, 0.5])

    codes = 2 * calibration[..., 0] + calibration[..., 1]
    common = _SHARED[codes].prod(-1)
    shared = common / (common + _INDEPENDENT[codes].prod(-1))
    tied = (shared[:, None] * (1 - _G) + (1 - shared[:, None]) * _G)[:, None, :, None]
    error = report[:, :, None, None] ^ (np.arange(8) >> 1)
    likelihood = tied * _SHARED[error] + (1 - tied) * _INDEPENDENT[error]
    # Axes are stream, method, h, g and rule. Marginalizing h and g
    # independently here would discard dependence induced by earlier reports.
    return rules[:, None, :, None, :] * likelihood[:, :, None, :, :]


def _last(state, rule):
    maps = _maps(rule)
    scores = np.zeros((*rule.shape[:-1], len(_CHECKS)))
    future = maps[..., 1:, :].max(-1).mean(-1)
    for q in (0, 1):
        now = sum(_current(state * (_BITS[q] == bit), maps).max(-1) for bit in (0, 1))
        scores[..., q] = (now + future) / 2
    for index, bits in enumerate(_EXACT, start=2):
        for bit in (0, 1):
            branch = _maps(rule * (bits == bit))
            scores[..., index] += (
                _current(state, branch).max(-1) + branch[..., 1:, :].max(-1).mean(-1)
            ) / 2
    return _CHECKS[_map(scores)]


def _normalize(x):
    total = x.sum(-1, keepdims=True)
    if (total <= 0).any():
        raise ValueError("Impossible observation")
    return x / total


def infer(prob, count, calibration, reveal):
    """Update each stream after a noisy pair and one chosen exact observation."""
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
    prob = prob.astype(np.float64, copy=False)
    count = count.astype(np.int64, copy=False)
    weights, ht, gt = _initial()
    probe = np.tile(np.array([2, 3, 4], np.int64), (_N, 6, 1))
    answer = np.empty_like(probe)
    risk = np.empty((_N, 6, 2))
    loss = np.empty((_N, 6))
    posterior = np.empty((_N, 6, 8))
    current = np.empty((_N, 6), np.int64)
    future = np.empty((_N, 6, 3), np.int64)
    starts = _LENGTH * np.arange(_STREAMS)
    for t in range(_LENGTH):
        idx = starts + t
        risk[idx, :, 0] = weights.sum(-1) @ _H
        risk[idx, :, 1] = weights.sum(-2) @ _G
        risk[idx, 5, 0] = 0.5
        risk[idx, 2:5, 1] = _G
        state = np.broadcast_to(prob[idx, None], (_STREAMS, 6, 4))
        ask = partial(reveal, t)
        for step in (0, 1):
            answer[idx, :, step] = _reply(ask, step, probe[idx, :, step])
        report = 2 * answer[idx, :, 0] + answer[idx, :, 1]
        joint = weights[..., None] * _factors(count[idx], calibration[idx], report)
        rule = joint.sum((2, 3))
        loss[idx] = -np.log(rule.sum(-1))
        choice = _last(state, _normalize(rule))
        probe[idx, :, 2] = choice
        answer[idx, :, 2] = _reply(ask, 2, choice)
        reply = answer[idx, :, 2, None]
        rule_check = choice[..., None] >= 4
        keep = ~rule_check | (_EXACT[np.maximum(choice - 4, 0)] == reply)
        mass = state * (rule_check | (_BITS[choice % 2] == reply))
        posterior[idx] = _normalize(rule * keep)
        maps = _maps(posterior[idx])
        current[idx] = _map(_current(_normalize(mass), maps))
        future[idx] = _map(maps[..., 1:, :])

        # State checks have the same likelihood at every h,g. Only arm 1
        # drops rule feedback when carrying the posterior to the next case.
        keep[:, 1] = True
        learned = (joint * keep[:, :, None, None, :]).sum(-1)
        learned /= learned.sum((-2, -1), keepdims=True)
        weights = ht @ learned @ gt
    return {
        "probe": probe,
        "answer": answer,
        "risk": risk,
        "loss": loss,
        "posterior": posterior,
        "current": current,
        "future": future,
    }
