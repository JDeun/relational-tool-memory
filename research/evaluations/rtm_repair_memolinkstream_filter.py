"""R8161. Learn history reversal risk from past singleton interventions."""

import numpy as np
from rtm_repair_memodriftprobe_filter import _BITS, _map
from rtm_repair_memolinkchallenge_filter import _last
from rtm_repair_memolinkexpand_filter import _OLD, _RULE_BITS, _current, _maps

_STREAMS, _LENGTH = 32, 256
_N = _STREAMS * _LENGTH
_H = np.array([0.25, 0.5, 0.75])
_OLD_D = np.array([0.25, 0.25, 0.5, 0.0])
_NEW_D = np.array([0.2, 0.2, 0.2, 0.4])


def _forecast(count, d):
    # Within a stream only the preceding singleton answers update reversal
    # risk. The present count informs the historical rate, not the risk.
    high = 7.0**count
    stable = (1 + 6 * high / (high + 7.0 ** (8 - count))) / 8
    q = stable[:, None] * (1 - _H) + (1 - stable[:, None]) * _H
    q = q.reshape(_STREAMS, _LENGTH, 1, 3)
    observed = d[:, :2].reshape(_STREAMS, _LENGTH, 2, 1)
    weights = np.full((_STREAMS, 2, 3), 1 / 3)
    risk = np.empty((_STREAMS, _LENGTH, 5))
    risk[..., 2:] = _H
    for t in range(_LENGTH):
        risk[:, t, :2] = weights @ _H
        # Only after freezing this case's forecast may its report update
        # the online and cumulative distributions for the next case.
        event = observed[:, t]
        weights *= (1 - q[:, t]) * _OLD_D[event] + q[:, t] * _NEW_D[event]
        weights /= weights.sum(axis=-1, keepdims=True)
        weights[:, 0] = (63 / 64) * weights[:, 0] + 1 / (64 * 3)

    risk = risk.reshape(_N, 5)
    novelty = (1 - risk) * stable[:, None] + risk * (1 - stable[:, None])
    loss = -np.log((1 - novelty) * _OLD_D[d] + novelty * _NEW_D[d])
    prior = np.repeat(novelty[..., None] / 5, 8, axis=2)
    prior[..., _OLD] = (1 - novelty[..., None]) * np.array([0.25, 0.25, 0.5])
    return risk, loss, prior


def _reply(reveal, step, choice):
    value = np.asarray(reveal(step, choice.copy()))
    if (
        value.shape != choice.shape
        or value.dtype.kind not in "iu"
        or not np.isin(value, (0, 1)).all()
    ):
        raise ValueError("Expected one binary answer per policy and case")
    return value


def _condition(prior, possible):
    weight = prior * possible
    return weight / weight.sum(axis=-1, keepdims=True)


def infer(prob, count, reveal):
    """Make three checks per case and predict before the future state is revealed."""
    prob, count = np.asarray(prob), np.asarray(count)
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
    state = np.broadcast_to(prob.astype(np.float64, copy=False)[:, None], (_N, 5, 4))
    probe = np.tile(np.array([2, 3, 4], dtype=np.int64), (_N, 5, 1))
    answer = np.empty_like(probe)
    for step in (0, 1):
        answer[..., step] = _reply(reveal, step, probe[..., step])
    d = 2 * answer[..., 0] + answer[..., 1]
    risk, loss, prior = _forecast(count.astype(np.int64, copy=False), d)

    # Start with the pre-observation prior. Each rule encodes both
    # singleton replies in its two high bits, so apply their evidence once.
    possible = (np.arange(8) >> 1) == d[..., None]
    probe[..., 2] = _last(state, _condition(prior, possible))
    choice = probe[..., 2]
    answer[..., 2] = _reply(reveal, 2, choice)
    reply = answer[..., 2, None]
    joint = choice[..., None] == 4
    possible &= ~joint | (_RULE_BITS[2] == reply)
    mass = state * (joint | (_BITS[choice % 2] == reply))
    total = mass.sum(axis=-1, keepdims=True)
    if (total <= 0).any():
        raise ValueError("Impossible source observation")
    posterior = _condition(prior, possible)
    maps = _maps(posterior)
    return {
        "probe": probe,
        "answer": answer,
        "prior": prior,
        "posterior": posterior,
        "novel": ~possible[..., _OLD].any(axis=-1),
        "current": _map(_current(mass / total, maps)),
        "future": _map(maps[..., 1:, :]),
        "risk": risk,
        "loss": loss,
    }
