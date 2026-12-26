"""BUOY: infer whether three reports share a transition, then price one call.

All probabilities and comparisons are rational. Each tool has one original
structure, equally likely to be shared or independent. Old cases reveal
only their three reports. The fresh case can optionally measure C once.
"""

import json
from fractions import Fraction as F
from functools import lru_cache
from math import comb

if __package__:
    from .rtm_repair_memodaydory_jetty_risk import _joint
else:
    from rtm_repair_memodaydory_jetty_risk import _joint

DELTAS = (F(0), F(1, 4), F(1, 2), F(7, 8))
SIZES = (0, 4, 16, 64)
COSTS = (F(0), F(1, 20), F(1, 10))
POLICIES = ("adaptive", "reset", "shared", "independent", "oracle", "hedge")
_HALF = F(1, 2)


def _probability(value):
    if type(value) not in (F, int) or not 0 <= value <= 1:
        raise ValueError("Expected an exact probability in [0,1]")
    return F(value)


@lru_cache(maxsize=16)
def _laws(delta):
    """Joint masses indexed by structure, positive report count, (call,C).

    A permutation of the three reports has the same likelihood. Keep the
    four counts separate so ties always predict zero in the original coding.
    """
    result = []
    for independent in (False, True):
        law = _joint(delta, independent)
        by_count = []
        for ones in range(4):
            group = [
                tuple(x for row in table for x in row)
                for reports, table in law.items()
                if sum(reports) == ones
            ]
            if len(set(group)) != 1 or len(group) != comb(3, ones):
                raise ArithmeticError("Reports are not exchangeable")
            by_count.append(tuple(len(group) * x for x in group[0]))
        if sum(sum(row) for row in by_count) != 1 or any(
            by_count[i] != by_count[3 - i][::-1] for i in (0, 1)
        ):
            raise ArithmeticError("Unexpected convention asymmetry or lost mass")
        result.append(tuple(by_count))
    return tuple(result)


def split_probabilities(delta):
    """Pr(non-unanimous reports) for shared and independent transitions."""
    laws = _laws(_probability(delta))
    return tuple(sum(law[1]) + sum(law[2]) for law in laws)


@lru_cache(maxsize=64)
def _history(delta, n):
    if type(n) is not int or n < 0:
        raise ValueError("Expected a nonnegative integer history length")
    # Given a split or unanimity, all report patterns of that kind have
    # the same probability under either law. Thus k is sufficient.
    rates = split_probabilities(delta)
    weights = tuple(
        tuple(F(comb(n, k), 2) * p**k * (1 - p) ** (n - k) for p in rates)
        for k in range(n + 1)
    )
    if tuple(map(sum, zip(*weights, strict=True))) != (_HALF, _HALF):
        raise ArithmeticError("Old history mass mismatch")
    return weights


def posterior(delta, n, k):
    """Chance the original structure was independent, given k old splits."""
    if type(n) is not int or type(k) is not int or not 0 <= k <= n:
        raise ValueError("Expected integers 0 <= k <= n")
    shared, independent = _history(_probability(delta), n)[k]
    return independent / (shared + independent)


class History:
    """Retain evidence per case. Only n and k enter the structure posterior."""

    def __init__(self):
        self._cases = {}
        self._splits = 0

    def set(self, case, reports):
        row = tuple(reports)
        if len(row) != 3 or any(type(x) is not int or x not in (0, 1) for x in row):
            raise ValueError("Expected three binary reports")
        if case in self._cases:
            self.withdraw(case)
        self._cases[case] = row
        self._splits += int(min(row) != max(row))

    def withdraw(self, case):
        row = self._cases.pop(case)
        self._splits -= int(min(row) != max(row))
        return row

    @property
    def counts(self):
        return len(self._cases), self._splits

    def belief(self, delta):
        return posterior(delta, *self.counts)


def _prior(row):
    a, b, c, d = row
    return a + c, b + d


def _score(pool, truth, prediction):
    """Accumulate hits and squared errors using the actual event masses."""
    p = prediction[1] / sum(prediction)
    pool[0] += truth[int(p > _HALF)]
    pool[2] += truth[0] * p**2 + truth[1] * (1 - p) ** 2


@lru_cache(maxsize=4096)
def _policy(delta, assumed, cost):
    """Expected (accuracy,calls,Brier) under each actual fresh structure.

    Mix unnormalized joint masses. This incorporates the current three
    reports into the structure posterior *before* pricing the fresh call.
    """
    laws = _laws(delta)
    result = [[F(0)] * 3 for _ in laws]
    for rows in zip(*laws, strict=True):
        mixed = tuple(
            (1 - assumed) * a + assumed * b for a, b in zip(*rows, strict=True)
        )
        prior = _prior(mixed)
        gain = max(mixed[:2]) + max(mixed[2:]) - max(prior)
        # Compare conditional accuracy gain with cost. An exact tie skips.
        call = gain > cost * sum(prior)
        for pool, truth in zip(result, rows, strict=True):
            if call:
                pool[1] += sum(truth)
                _score(pool, truth[:2], mixed[:2])
                _score(pool, truth[2:], mixed[2:])
            else:
                _score(pool, _prior(truth), prior)
    return tuple(map(tuple, result))


def _record(values, cost):
    hits, calls, brier = values
    return {
        "accuracy": hits,
        "calls": calls,
        "brier": brier,
        "utility": hits - cost * calls,
    }


def _average(shared, independent, cost):
    return _record(
        tuple((a + b) / 2 for a, b in zip(shared, independent, strict=True)), cost
    )


def exact(delta, n, cost, flipped=False):
    """One BUOY condition, marginalizing both original structures equally."""
    delta = _probability(delta)
    cost = _probability(cost)
    if type(n) is not int or n < 0 or type(flipped) is not bool:
        raise ValueError("Invalid old sample count or stress flag")
    # A forced reversal preserves the fair marginal of the fresh structure.
    # History-blind and fresh-oracle rules can therefore be integrated once.
    shared = _policy(delta, F(0), cost)
    independent = _policy(delta, F(1), cost)
    fixed = {
        "reset": _average(*_policy(delta, _HALF, cost), cost),
        "shared": _average(*shared, cost),
        "independent": _average(*independent, cost),
        "oracle": _average(shared[0], independent[1], cost),
    }
    totals = {name: [F(0)] * 3 for name in ("adaptive", "hedge")}
    for original in _history(delta, n):
        p = original[1] / sum(original)
        actual = original[::-1] if flipped else original
        for name, belief in (("adaptive", p), ("hedge", F(1, 4) + p / 2)):
            left, right = _policy(delta, belief, cost)
            for j, (a, b) in enumerate(zip(left, right, strict=True)):
                totals[name][j] += actual[0] * a + actual[1] * b
    scores = {
        **fixed,
        **{name: _record(values, cost) for name, values in totals.items()},
    }
    if any(
        result["utility"] > scores["oracle"]["utility"] for result in scores.values()
    ):
        raise ArithmeticError("Fresh oracle failed to maximize utility")
    if not flipped and any(
        scores[name]["utility"] > scores["adaptive"]["utility"]
        for name in POLICIES
        if name != "oracle"
    ):
        raise ArithmeticError("Stable Bayesian policy failed to maximize utility")
    if not n and any(scores[k] != scores["reset"] for k in totals):
        raise ArithmeticError("No-history policies diverged")
    return {arm: scores[arm] for arm in POLICIES}


def report():
    """Convert only the final aggregate fractions to numeric JSON leaves."""
    rows = []
    for signal, delta in enumerate(DELTAS):
        for n in SIZES:
            for cost in COSTS:
                for flipped in (False, True):
                    table = exact(delta, n, cost, flipped)
                    rows.append(
                        {
                            "signal": signal,
                            "delta": float(delta),
                            "n": n,
                            "cost": float(cost),
                            "flipped": int(flipped),
                            "policies": {
                                name: {k: float(x) for k, x in values.items()}
                                for name, values in table.items()
                            },
                        }
                    )
    return {"rows": rows}


if __name__ == "__main__":
    print(json.dumps(report(), sort_keys=True, indent=2, allow_nan=False))
