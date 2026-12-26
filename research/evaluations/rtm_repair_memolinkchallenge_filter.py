"""R8155. Challenge familiar rules before choosing a final state or rule check."""

import numpy as np
from rtm_repair_memodriftprobe_filter import _BITS, _map
from rtm_repair_memolinkexpand_filter import _OLD, _RULE_BITS, _current, _maps


def _priors(count):
    # The two binomial likelihoods have a common coefficient and denominator.
    high = 7.0**count
    p_high = high / (high + 7.0 ** (8 - count))
    unchanged = (1 + 6 * p_high) / 8
    novelty = np.full((8192, 7), 0.5)
    novelty[:, 0] = 0.75 * unchanged + 0.25 * (1 - unchanged)
    novelty[:, 1] = unchanged
    novelty[:, 3] = 0.25
    novelty[:, 5] = 0.0
    prior = np.repeat(novelty[..., None] / 5, 8, axis=2)
    prior[..., _OLD] = (1 - novelty[..., None]) * np.array([0.25, 0.25, 0.5])
    prior[:, 4] = 0.125
    return prior


def _rules(prior, possible):
    novel = ~possible[..., _OLD].any(-1)
    weight = prior * possible
    # The closed policy restarts from a uniform prior, restricted by all
    # rule answers already observed. A third answer can trigger this too.
    weight[:, 5] = np.where(novel[:, 5, None], possible[:, 5], weight[:, 5])
    return weight / weight.sum(axis=-1, keepdims=True), novel


def _last(state, rule):
    """Average current and prospective accuracy for every policy, including arm 1."""
    maps = _maps(rule)
    scores = np.empty((*state.shape[:-1], 3))
    future = maps[..., 1:, :].max(-1).mean(-1)
    for q in (0, 1):
        now = sum(_current(state * (_BITS[q] == bit), maps).max(-1) for bit in (0, 1))
        scores[..., q] = (now + future) / 2
    scores[..., 2] = 0.0
    for bit in (0, 1):
        branch = _maps(rule * (_RULE_BITS[2] == bit))
        scores[..., 2] += (
            _current(state, branch).max(-1) + branch[..., 1:, :].max(-1).mean(-1)
        ) / 2
    return np.array([0, 1, 4])[_map(scores)]


def infer(prob, count, reveal):
    """Use past contradictions and exactly three sequentially returned answers."""
    prob, count = np.asarray(prob), np.asarray(count)
    if (
        prob.shape != (8192, 4)
        or prob.dtype.kind != "f"
        or not np.isfinite(prob).all()
        or (prob < 0).any()
        or (np.abs(prob.sum(1) - 1) > 1e-12).any()
    ):
        raise ValueError("Expected normalized probabilities for four current states")
    if (
        count.shape != (8192,)
        or count.dtype.kind not in "iu"
        or (count < 0).any()
        or (count > 8).any()
    ):
        raise ValueError(
            "Expected counts of contradictions among eight historical rules"
        )
    prior = _priors(count.astype(np.int64, copy=False))
    possible = np.ones_like(prior, bool)
    state = np.broadcast_to(prob.astype(np.float64, copy=False)[:, None], (8192, 7, 4))
    probe = np.tile(np.array([2, 3, 4], np.int64), (8192, 7, 1))
    answer = np.empty_like(probe)
    for step in range(3):
        if step == 2:
            rule, _ = _rules(prior, possible)
            probe[:, :6, step] = _last(state[:, :6], rule[:, :6])
        choice = probe[:, :, step]
        reply = np.asarray(reveal(step, choice.copy()))
        if (
            reply.shape != choice.shape
            or reply.dtype.kind not in "iu"
            or not np.isin(reply, (0, 1)).all()
        ):
            raise ValueError("Expected an exact binary response per method")
        answer[:, :, step] = reply
        if step < 2:
            possible &= _RULE_BITS[step] == reply[..., None]
        else:
            possible &= (choice[..., None] != 4) | (_RULE_BITS[2] == reply[..., None])
            keep = (choice[..., None] == 4) | (_BITS[choice % 2] == reply[..., None])
            mass = state * keep
            total = mass.sum(-1, keepdims=True)
            if (total <= 0).any():
                raise ValueError("Impossible response for the current state")
            state = mass / total
    posterior, novel = _rules(prior, possible)
    maps = _maps(posterior)
    return {
        "probe": probe,
        "answer": answer,
        "prior": prior,
        "posterior": posterior,
        "novel": novel,
        "current": _map(_current(state, maps)),
        "future": _map(maps[..., 1:, :]),
    }
