"""R8188. Choose the final check for state accuracy or follow-up action accuracy."""

import numpy as np
from rtm_repair_memodriftprobe_filter import _BITS, _map
from rtm_repair_memolinkexpand_filter import _current, _maps
from rtm_repair_memolinkfeedback_filter import _factors, _initial, _normalize
from rtm_repair_memolinknoise_filter import _CHECKS, _EXACT
from rtm_repair_memolinkstream_filter import _LENGTH, _N, _STREAMS

_TIMES = np.array([0.5, 1 / 6, 1 / 6, 1 / 6])
_PATTERNS = ((np.arange(16)[:, None] >> np.arange(4)) & 1).astype(np.float64)
_CHUNK = 256


def _rules(count, calibration, reports):
    """Use only paired reports, following arm 1 in R8176."""
    weights, ht, gt = _initial()
    weights = weights[:, 1:2]
    code = 2 * reports[:, :1] + reports[:, 1:]
    rule = np.empty((_N, 8))
    starts = np.arange(_STREAMS) * _LENGTH
    for t in range(_LENGTH):
        rows = starts + t
        joint = weights[..., None] * _factors(
            count[rows], calibration[rows], code[rows]
        )
        rule[rows] = _normalize(joint[:, 0].sum(axis=(1, 2)))
        learned = joint.sum(-1)
        learned /= learned.sum((-2, -1), keepdims=True)
        weights = ht[1] @ learned @ gt[1]
    return rule


def _branches(state, rule):
    """Joint mass of answer and target for each of the four time contingencies."""
    mass = np.empty((len(rule), 5, 2, 4, 4))
    maps = _maps(rule)
    for bit in (0, 1):
        for q in (0, 1):
            selected = state * (_BITS[q] == bit)
            mass[:, q, bit, 0] = _current(selected, maps)
            mass[:, q, bit, 1:] = maps[:, 1:] * selected.sum(1)[:, None, None]
        for q, bits in enumerate(_EXACT, start=2):
            branch = _maps(rule * (bits == bit))
            mass[:, q, bit, 0] = _current(state, branch)
            mass[:, q, bit, 1:] = branch[:, 1:]
    return mass


def _choices(prob, rule, patterns):
    # Each decoder at a given amount implements one of just sixteen Boolean
    # functions of four states. Cache binary decisions for each possible reply.
    pick = np.empty((2, _N, 2, 23), np.int64)
    decision = np.empty((_N, 5, 2, 16, 4), bool)
    possible = np.empty((_N, 5, 2), bool)
    for start in range(0, _N, _CHUNK):
        sl = slice(start, start + _CHUNK)
        mass = _branches(prob[sl], rule[sl])
        state_score = mass.max(-1).sum(2) @ _TIMES
        pick[:, sl, 0] = _map(state_score)[:, None]
        total = mass.sum(-1, keepdims=True)
        possible[sl] = total[..., 0, 0] > 0
        one = mass @ _PATTERNS.T
        payoff = np.maximum(one, total - one).sum(2)
        score = np.einsum("nqtk,t->nqk", payoff, _TIMES)
        # Pool both quantities before choosing a single check per decoder.
        utility = score[np.arange(_CHUNK)[:, None, None], :, patterns[:, sl]]
        pick[:, sl, 1] = _map(utility.mean(axis=2))
        np.divide(one, total, out=one, where=total > 0)
        decision[sl] = (one > 0.5 + 1e-12).swapaxes(-1, -2)
    return pick, decision, possible


def infer(prob, count, calibration, reports, table, index, reveal):
    """Commit to every check before revealing any exact reply or future state."""
    prob, count, calibration, reports, table, index = map(
        np.asarray, (prob, count, calibration, reports, table, index)
    )
    if (
        prob.shape != (_N, 4)
        or prob.dtype.kind != "f"
        or not np.isfinite(prob).all()
        or (prob < 0).any()
        or (np.abs(prob.sum(1) - 1) > 1e-12).any()
    ):
        raise ValueError("Expected normalized probabilities for four source states")
    for x, shape, high in (
        (count, (_N,), 8),
        (calibration, (_N, 4, 2), 1),
        (reports, (_N, 2), 1),
        (index, (_N,), 127),
    ):
        if (
            x.shape != shape
            or x.dtype.kind not in "iu"
            or (x < 0).any()
            or (x > high).any()
        ):
            raise ValueError("Invalid public evidence or condition index")
    if table.shape != (2, 128, 2, 4, 23) or table.dtype.kind != "b":
        raise ValueError(
            "Expected a binary action table for both quantities and 23 decoders"
        )
    rule = _rules(count.astype(np.int64, copy=False), calibration, reports)
    codes = np.einsum("mcatd,t->mcad", table, 1 << np.arange(4))
    patterns = codes[:, index]
    pick, decision, possible = _choices(
        prob.astype(np.float64, copy=False), rule, patterns
    )
    choice = _CHECKS[pick]
    answer = np.asarray(reveal(choice.copy()))
    if (
        answer.shape != pick.shape
        or answer.dtype.kind not in "iu"
        or not np.isin(answer, (0, 1)).all()
    ):
        raise ValueError("Expected a binary reply for each chosen check")
    answer = answer.astype(np.int64, copy=False)
    rows = np.arange(_N)[:, None, None]
    if not possible[rows, pick, answer].all():
        raise ValueError("Impossible exact observation")
    prediction = decision[
        rows[:, None], pick[:, :, None], answer[:, :, None], patterns[:, :, :, None]
    ]
    return {
        "rule": rule,
        "choice": choice,
        "answer": answer,
        "prediction": prediction.transpose(0, 1, 5, 2, 3, 4),
    }
