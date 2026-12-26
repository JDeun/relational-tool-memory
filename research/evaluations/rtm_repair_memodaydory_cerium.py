"""CERIUM. Probe a live column paired with a copy frozen at its initial sign."""

import json
from collections import Counter
from fractions import Fraction as Q
from itertools import product

SIGNS = (-1, 1)
LIMITS = (0, 1, 2, 4, 8)


def check(n):
    if not isinstance(n, int) or n < 0:
        raise ValueError("nonnegative request budget required")


def error(n):
    """Only a live second column with an unchanged trace can be misidentified."""
    check(n)
    return Q(1, 2) ** (n + 1)


def calls(n):
    """Sum P(still requesting at step i), from i=1 to n."""
    check(n)
    return 2 * (1 - Q(1, 2) ** n)


def raw(w):
    if w not in SIGNS:
        raise ValueError("instrument sign")
    pairs = Counter()
    # Force a fresh fair C independently of the tool's original family.
    for u, c, e, f in product(SIGNS, repeat=4):
        p = Q(1, 4) * Q(9 if e == 1 else 1, 10) * Q(7 if f == 1 else 1, 8)
        pairs[u * e, u * c * w * f] += p
    return pairs


def terminals(n, w, initial, live):
    """Enumerate raw observation paths and retain the final raw pair and columns."""
    check(n)
    if initial not in SIGNS or live not in (0, 1):
        raise ValueError("bad source")
    pairs = raw(w)
    result = Counter()

    def visit(step, weight, previous):
        cols = [initial, initial]
        if previous is not None:
            cols[live] = previous[0] * previous[1]
        if cols[0] != cols[1] or step == n:
            result[step, previous, *cols] += weight
            return
        for pair, prob in pairs.items():
            visit(step + 1, weight * prob, pair)

    visit(0, Q(1), None)
    return result


def select(initial, left, right):
    if left != initial and right != initial:
        raise ValueError("both columns changed")
    return int(right != initial)


def audit(n):
    records = []
    for w, initial in product(SIGNS, repeat=2):
        stop = Counter()
        end = Counter()
        wrong = cost = Q()
        for live in (0, 1):
            events = terminals(n, w, initial, live)
            if sum(events.values()) != 1:
                raise ArithmeticError("terminal mass")
            for (step, pair, left, right), mass in events.items():
                prior = mass / 2
                stop[step] += prior
                end[step, pair, left, right] += prior
                cost += step * prior
                wrong += (select(initial, left, right) != live) * prior
        if wrong != error(n) or cost != calls(n):
            raise ArithmeticError("stopping law")
        if any(stop[i] != Q(1, 2) ** (i - (i == n)) for i in range(1, n + 1)):
            raise ArithmeticError("step probability")
        records.append(
            {
                "W": w,
                "initial": initial,
                "error": wrong,
                "calls": cost,
                "stop": [[i, p] for i, p in sorted(stop.items())],
                "terminal": [
                    [i, pair, left, right, p]
                    for (i, pair, left, right), p in sorted(end.items())
                ],
            }
        )
    return {
        "n": n,
        "error": error(n),
        "calls": calls(n),
        "cost": calls(n) / 64,
        "checks": records,
    }


def study():
    for w in SIGNS:
        law = raw(w)
        if len(law) != 4 or set(law.values()) != {Q(1, 4)}:
            raise ArithmeticError("raw law")
    return {
        "raw": [[w, x, y, m] for w in SIGNS for (x, y), m in sorted(raw(w).items())],
        "rows": [audit(n) for n in LIMITS],
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False, default=str))
