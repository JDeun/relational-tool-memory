"""KNIFEBILL. When can paying for a sequence overturn prior odds of 27:1?"""

import json
from fractions import Fraction as Q
from functools import cache
from math import comb

PRIOR = Q(27, 28)


def belief(balance):
    """Posterior P(C=+) from the number of positive minus negative reports."""
    odds = 27 * Q(7) ** balance
    return odds / (1 + odds)


def stopping(answers, price, myopic=False):
    """The remaining value includes all answers. Test costs already paid are sunk."""

    @cache
    def plan(left, balance):
        p = belief(balance)
        stop = answers * max(p, 1 - p)
        if not left:
            return stop, False
        # A myopic planner evaluates the next report as if it were the last.
        future = 0 if myopic else left - 1
        positive = (1 + 6 * p) / 8
        buy = (
            positive * plan(future, balance + 1)[0]
            + (1 - positive) * plan(future, balance - 1)[0]
            - price
        )
        return (buy, True) if buy > stop else (stop, False)

    return plan


def fixed_value(size, answers, price):
    """Integrate over the binomial count of positive reports under both laws."""
    hits = sum(comb(size, k) * max(27 * 7**k, 7 ** (size - k)) for k in range(size + 1))
    return answers * Q(hits, 28 * 8**size) - size * price


def evaluate(buy, limit, answers, price):
    # Score the selected policy once per true sign. Only the depth and observed
    # balance reach the policy. The answer is chosen before scoring the batch.
    def score(positive):
        chance = Q(7 if positive else 1, 8)
        times = [Q(0)] * (limit + 1)
        correct = Q(0)

        def visit(depth, balance, weight):
            nonlocal correct
            if depth < limit and buy(depth, balance):
                visit(depth + 1, balance + 1, weight * chance)
                visit(depth + 1, balance - 1, weight * (1 - chance))
                return
            times[depth] += weight
            if (belief(balance) >= Q(1, 2)) == positive:
                correct += weight

        visit(0, 0, Q(1))
        assert sum(times) == 1
        return correct, times

    pos, tpos = score(True)
    neg, tneg = score(False)
    rates = [PRIOR * u + (1 - PRIOR) * v for u, v in zip(tpos, tneg, strict=True)]
    tests = sum(n * p for n, p in enumerate(rates))
    accuracy = PRIOR * pos + (1 - PRIOR) * neg
    return {
        "positive": str(pos),
        "negative": str(neg),
        "accuracy": str(accuracy),
        "tests": str(tests),
        "net": str(answers * accuracy - price * tests),
        "stop": list(map(str, rates)),
    }


def compare(answers, price, limit=6):
    values = [fixed_value(n, answers, price) for n in range(limit + 1)]
    # The first maximum uses fewer tests on ties.
    count = values.index(max(values))
    fixed = evaluate(lambda depth, _: depth < count, limit, answers, price)
    assert Q(fixed["net"]) == values[count]
    result = {"fixed": fixed, "fixed_net": list(map(str, values))}
    for name in ("optimal", "myopic"):
        plan = stopping(answers, price, myopic=name == "myopic")
        record = evaluate(
            lambda depth, d, plan=plan: plan(limit - depth, d)[1], limit, answers, price
        )
        if name == "optimal":
            assert Q(record["net"]) == plan(limit, 0)[0]
        result[name] = record
    assert Q(result["optimal"]["net"]) >= max(max(values), Q(result["myopic"]["net"]))
    return result


def study():
    return {
        str(price): {str(n): compare(n, price) for n in (1, 4, 16, 256)}
        for price in (Q(1, 32), Q(1, 2))
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, separators=(",", ":")))
