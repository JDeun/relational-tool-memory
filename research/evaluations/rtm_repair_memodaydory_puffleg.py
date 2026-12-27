"""PUFFLEG. Exact allocation of passive, requested and calibration observations."""

import json
from fractions import Fraction as Q
from functools import cache
from itertools import product
from math import comb, prod
from typing import NamedTuple

NAMES = ("passive", "request", "calibration")
ZERO = (0, 0, 0)
# Numerators for agreement/disagreement. The common denominator is their sum.
CHANNELS = ((5, 3), (3, 1), (3, 1))
# Consecutive pairs differ only in K. Prior weights sum to 64.
STATES = tuple(
    (prod(3 if s == 1 else 1 for s in (c, e, k)), (c * e, e * k, k))
    for c, e, k in product((1, -1), repeat=3)
)


def best_joint(weights):
    """Marginalize the nuisance sign K before picking the pair (C,E)."""
    return max(weights[i] + weights[i + 1] for i in range(0, 8, 2))


@cache
def belief(counts):
    # One + and one - in any channel contribute the same factor in every state.
    weights = [
        prior
        * prod(
            channel[int(d * sign < 0)] ** abs(d)
            for d, sign, channel in zip(counts, signs, CHANNELS, strict=True)
        )
        for prior, signs in STATES
    ]
    total = sum(weights)
    positive = tuple(
        Q(
            sum(
                w * channel[int(signs[i] < 0)]
                for w, (_, signs) in zip(weights, STATES, strict=True)
            ),
            total * sum(channel),
        )
        for i, channel in enumerate(CHANNELS)
    )
    return Q(best_joint(weights), total), positive


def advance(counts, i, sign):
    return counts[:i] + (counts[i] + sign,) + counts[i + 1 :]


class Plan(NamedTuple):
    first: str
    value: Q
    counts: tuple

    def record(self, prices):
        return {
            "first": self.first,
            "value": str(self.value),
            "counts": list(map(str, self.counts)),
            "cost": str(cost(self.counts, prices)),
        }


def cost(counts, prices):
    return sum(n * p for n, p in zip(counts, prices, strict=True))


def solver(prices, allow_calibration):
    """Follow only the selected branch when computing expected usage."""

    @cache
    def choose(left, counts=ZERO):
        stop, probabilities = belief(counts)
        best = Plan("stop", stop, ZERO)
        for i, price in enumerate(prices):
            if price > left or (i == 2 and not allow_calibration):
                continue
            yes = choose(left - price, advance(counts, i, 1))
            no = choose(left - price, advance(counts, i, -1))
            p = probabilities[i]
            value = p * yes.value + (1 - p) * no.value
            # Strict comparison preserves the stop, passive, request, check order.
            if value > best.value:
                usage = tuple(
                    int(i == j) + p * yes.counts[j] + (1 - p) * no.counts[j]
                    for j in range(3)
                )
                best = Plan(NAMES[i], value, usage)
        return best

    return choose


@cache
def histogram(i, n, sign):
    pos, neg = CHANNELS[i][::sign]
    return tuple(comb(n, k) * pos**k * neg ** (n - k) for k in range(n + 1))


@cache
def fixed(allocation):
    """Integrate over unordered observations directly, without sequential updates."""
    tables = [
        (prior, *(histogram(i, n, signs[i]) for i, n in enumerate(allocation)))
        for prior, signs in STATES
    ]
    total = success = 0
    for a, b, c in product(*(range(n + 1) for n in allocation)):
        weights = [w * u[a] * v[b] * t[c] for w, u, v, t in tables]
        total += sum(weights)
        success += best_joint(weights)
    assert total == 64 * prod(
        sum(row) ** n for row, n in zip(CHANNELS, allocation, strict=True)
    )
    return Q(success, total)


def action_order(counts):
    # Lexicographic order of action sequences, with stopping before any extension.
    return tuple(i for i, n in enumerate(counts) for _ in range(n))


def label(values):
    return ",".join(map(str, values))


def compare(prices, budget, full, limited):
    candidates = product(*(range(budget // p + 1) for p in prices))
    values = {n: fixed(n) for n in candidates if cost(n, prices) <= budget}
    win = min(values, key=lambda n: (-values[n], action_order(n)))
    order = action_order(win)
    plan = Plan(NAMES[order[0]] if order else "stop", values[win], win)
    adaptive, limited_plan = full(budget), limited(budget)
    assert adaptive.value >= max(plan.value, limited_plan.value)
    assert limited_plan.value >= max(v for n, v in values.items() if not n[2])
    assert all(cost(p.counts, prices) <= budget for p in (adaptive, limited_plan))
    return {
        "fixed": plan.record(prices),
        "adaptive": adaptive.record(prices),
        "no_calibration": limited_plan.record(prices),
        "allocations": {label(n): str(v) for n, v in values.items()},
    }


def study():
    result = {}
    for prices in ((1, 1, 1), (1, 2, 3)):
        full, limited = solver(prices, True), solver(prices, False)
        result[label(prices)] = {
            str(b): compare(prices, b, full, limited) for b in (4, 8, 12)
        }
    return result


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, separators=(",", ":")))
