"""Exact 2×2 gated delta-rule check for corrections at the last stop update.

All readouts omit the common 1/sqrt(2). The two initial stop updates and
the entire suffix are shared across replays. Only verify() visits the grid.
"""

from dataclasses import dataclass
from fractions import Fraction as F
from itertools import product


@dataclass(frozen=True)
class Case:
    key: tuple
    query: tuple
    beta: F
    stop_decay: F
    tail_decay: F
    state: tuple
    value: tuple
    correction: tuple
    early: tuple
    tail: tuple


def _rotate(key):
    x, y = key
    return -y, x


def _grid():
    directions = tuple(
        (F(x, 5), F(y, 5)) for x, y in ((3, 4), (-4, 3), (-3, -4), (4, -3))
    )
    states = (((2, -1), (1, 3)), ((-1, 2), (3, -2)))
    values = ((2, -1), (-1, 1))
    changes = tuple((F(s, 3), F(-2 * s, 5)) for s in (1, -1))
    # Each entry is (unit key, beta, value).
    early = (((1, 0), F(1, 2), (1, 1)), ((0, 1), F(1, 3), (-1, 2)))
    tail = (
        ((1, 0), F(1, 2), (1, -1)),
        ((F(5, 13), F(12, 13)), F(1, 4), (2, 1)),
        ((0, 1), F(1, 3), (-1, -2)),
    )
    for args in product(
        directions,
        directions,
        (F(1, 3), F(2, 3)),
        (F(1, 2), F(3, 4)),
        (F(2, 5), F(4, 5)),
        states,
        values,
        changes,
    ):
        yield Case(*args, early, tail)


def _token(state, decay, updates):
    """Full scalar recurrence, including all additive innovations."""
    a, b, c, d = (decay * x for row in state for x in row)
    for (x, y), beta, (v, w) in updates:
        first = beta * (v - x * a - y * c)
        second = beta * (w - x * b - y * d)
        a, b, c, d = a + x * first, b + x * second, c + y * first, d + y * second
    return ((a, b), (c, d))


def replay(case, *, correct=False, rotate=False, halve=False):
    """Compute the full stop state and later read, independent of the law."""
    value = case.value
    if correct:
        value = (value[0] + case.correction[0], value[1] + case.correction[1])
    key = _rotate(case.key) if rotate else case.key
    decay = case.stop_decay * F(1, 2) if halve else case.stop_decay
    stop = _token(case.state, decay, (*case.early, (key, case.beta, value)))
    final = _token(stop, case.tail_decay, case.tail)
    x, y = case.query
    return stop, (x * final[0][0] + y * final[1][0], x * final[0][1] + y * final[1][1])


def transport(case):
    """Value-only law. Transport one vector, without any state or values."""
    u = tuple(case.beta * x for x in case.key)
    stop = tuple(tuple(x * v for v in case.correction) for x in u)
    u = tuple(case.tail_decay * x for x in u)
    for key, beta, _ in case.tail:
        scale = beta * sum(x * k for x, k in zip(u, key, strict=True))
        u = tuple(x - scale * k for x, k in zip(u, key, strict=True))
    coefficient = sum(q * x for q, x in zip(case.query, u, strict=True))
    return stop, tuple(coefficient * v for v in case.correction)


def _difference(a, b):
    return tuple(x - y for x, y in zip(a, b, strict=True))


def _reversal(a, b):
    return any(x * y < 0 for x, y in zip(a, b, strict=True))


def _show(values):
    return [str(x) for x in values]


def _example(case, base, predicted, actual):
    return {
        "key": _show(case.key),
        "query": _show(case.query),
        "beta": str(case.beta),
        "stopDecay": str(case.stop_decay),
        "tailDecay": str(case.tail_decay),
        "state": [_show(row) for row in case.state],
        "value": _show(case.value),
        "correction": _show(case.correction),
        "rotatedKey": _show(_rotate(case.key)),
        "baseRead": _show(base),
        "predictedDelta": _show(predicted),
        "actualDelta": _show(actual),
    }


def verify():
    """Compare every matched correction and three deliberately broken controls."""
    arms = {"key": (True, False), "decay": (False, True), "both": (True, True)}
    challenge = {k: {"mismatch": 0, "strictReversal": 0} for k in arms}
    by_sign = {"positive": 0, "negative": 0}
    example = None
    stop_exact = final_exact = 0
    for case in _grid():
        by_sign["positive" if case.correction[0] > 0 else "negative"] += 1
        old, base = replay(case)
        new, changed = replay(case, correct=True)
        state_delta, prediction = transport(case)
        stop_exact += (
            tuple(_difference(x, y) for x, y in zip(new, old, strict=True))
            == state_delta
        )
        final_exact += _difference(changed, base) == prediction
        for arm, (rotate, halve) in arms.items():
            _, read = replay(case, correct=True, rotate=rotate, halve=halve)
            actual = _difference(read, base)
            reverse = _reversal(prediction, actual)
            challenge[arm]["mismatch"] += actual != prediction
            challenge[arm]["strictReversal"] += reverse
            if arm == "key" and reverse and example is None:
                example = _example(case, base, prediction, actual)
    return {
        "cases": sum(by_sign.values()),
        "bySign": by_sign,
        "stopExact": stop_exact,
        "finalExact": final_exact,
        "challenge": challenge,
        "keyCounterexample": example,
    }
