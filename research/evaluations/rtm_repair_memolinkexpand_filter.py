"""R8152. Greedy choice of distinct checks for current and future outcomes."""

from itertools import combinations

import numpy as np
from rtm_repair_memodriftprobe_filter import _BITS, _map

_FIXED = np.array(list(combinations(range(5), 3)), np.int64)
_OLD = np.array([0, 3, 5])
_PRIOR = np.full((14, 8), 0.25 / 5)
_PRIOR[:, _OLD] = [0.75 / 4, 0.75 / 4, 0.75 / 2]
_PRIOR[2] = 1 / 8
_PRIOR[3] = 0
_PRIOR[3, _OLD] = [0.25, 0.25, 0.5]

# Rule bits encode interventions in order 10, 01, 11. The second request
# applies the same rule with service order reversed.
_RULE_BITS = (np.arange(8) >> np.array([[2], [1], [0]])) & 1
_HIGH, _LOW, _BOTH = _RULE_BITS
_TARGET = np.column_stack(
    (np.zeros(8, int), 2 * _LOW + _HIGH, 2 * _HIGH + _LOW, 3 * _BOTH)
)
_PROJECTION = np.eye(4)[_TARGET].reshape(8, 16)


def _maps(rule):
    """Return masses of T for each given S, also for unnormalized branches."""
    return (rule.reshape(-1, 8) @ _PROJECTION).reshape(*rule.shape[:-1], 4, 4)


def _current(state, maps):
    return np.einsum("...s,...st->...t", state, maps)


def _values(state, rule):
    """Evaluate one exact check without observing the next situation."""
    maps = _maps(rule)
    joint = np.zeros((*state.shape[:-1], 5))
    future = maps[..., 1:, :].max(-1).mean(-1)
    for q in range(5):
        now = np.zeros_like(future)
        later = np.zeros_like(future)
        for answer in (0, 1):
            if q < 2:
                # A state check cannot change the rule distribution.
                mass = state * (_BITS[q] == answer)
                now += _current(mass, maps).max(-1)
            else:
                conditional = _maps(rule * (_RULE_BITS[q - 2] == answer))
                now += _current(state, conditional).max(-1)
                later += conditional[..., 1:, :].max(-1).mean(-1)
        joint[..., q] = (now + (future if q < 2 else later)) / 2
        joint[:, 1, q] = now[:, 1]
    return joint


def _condition(state, possible, choice, reply):
    # Each probe constrains just one factor. Keep logical possibilities
    # separate from the prior so zero-prior rules can later be recovered.
    state_ok = (_BITS[choice % 2] == reply[..., None]) | (choice[..., None] >= 2)
    state = state * state_ok
    norm = state.sum(-1, keepdims=True)
    if (norm == 0).any():
        raise ValueError("Impossible service change observation")
    state /= norm
    rule_ok = (_RULE_BITS[choice - 2] == reply[..., None]) | (choice[..., None] < 2)
    possible &= rule_ok
    novel = ~possible[..., _OLD].any(-1)
    weight = possible * _PRIOR
    # A uniform restart conditioned on every rule probe, including those
    # made before the first contradiction.
    weight[:, 3] = np.where(novel[:, 3, None], possible[:, 3], weight[:, 3])
    return state, weight / weight.sum(-1, keepdims=True), novel


def infer(prob, reveal):
    """Read exactly three chosen replies per arm. Future states stay unknown."""
    prob = np.asarray(prob)
    if (
        prob.shape != (8192, 4)
        or prob.dtype.kind != "f"
        or not np.isfinite(prob).all()
        or (prob < 0).any()
        or (abs(prob.sum(1) - 1) > 1e-12).any()
    ):
        raise ValueError("Expected normalized probabilities for four change states")
    state = np.broadcast_to(prob.astype(np.float64)[:, None], (8192, 14, 4))
    rule = np.broadcast_to(_PRIOR, (8192, 14, 8))
    possible = np.ones(rule.shape, bool)
    probe = np.empty((8192, 14, 3), np.int64)
    probe[:, 4:] = _FIXED
    answer = np.empty_like(probe)
    for step in range(3):
        values = _values(state[:, :4], rule[:, :4])
        np.put_along_axis(values, probe[:, :4, :step], -1.0, axis=2)
        probe[:, :4, step] = _map(values)
        choice = probe[:, :, step]
        reply = np.asarray(reveal(step, choice.copy()))
        if (
            reply.shape != choice.shape
            or reply.dtype.kind not in "iu"
            or not np.isin(reply, (0, 1)).all()
        ):
            raise ValueError("Expected one binary reply per policy and step")
        answer[:, :, step] = reply
        state, rule, novel = _condition(state, possible, choice, reply)
    maps = _maps(rule)
    return {
        "probe": probe,
        "answer": answer,
        "current": _map(_current(state, maps)),
        "future": _map(maps[..., 1:, :]),
        "posterior": rule,
        "novel": novel,
    }
