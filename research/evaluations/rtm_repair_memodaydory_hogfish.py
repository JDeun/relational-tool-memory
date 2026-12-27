"""HOGFISH. One committed rule, a known error/drift law, unknown dependence.

Write F for the event of applying an XOR correction. Conditional on D=d,
the uncorrected answer is wrong iff E xor d. Only F changes the hits.
In unnormalized masses let f=P(F), e=P(E), x=P(E and F), total n.
The incremental hits are (1-2d)(2x-f). The adversary minimizes x for
d=0 and maximizes x for d=1. Equivalently put semantic errors first
where the rule disagrees with d, not unconditionally on F. This attains
the bounds max(0,e+f-n) and min(e,f) for arbitrary real masses too.
Costs depend only on the signal law. The two conditional adversaries
can be chosen separately because the constraints are per drift value.
"""

import json
from collections import Counter
from fractions import Fraction as Q
from functools import cache
from itertools import product
from typing import NamedTuple

BRANCHES = ("0", "1", "00", "01", "10", "11")
RULES = ("0", "1") + tuple(a + "/" + b for a, b in product(BRANCHES, repeat=2))
FEE = Q(1, 64)


def read(rule, first, second):
    if rule in ("0", "1"):
        return int(rule), 0
    branch = rule.split("/")[first]
    if len(branch) == 1:
        return int(branch), 1
    return int(branch[second]), 2


@cache
def actions(rule, d):
    """Cell order is agreement with D, 11, 10, 01, 00."""
    return tuple(read(rule, d ^ a, d ^ b) for a, b in product((0, 1), repeat=2))


@cache
def allocations(masses, e):
    return tuple(x for x in product(*(range(k + 1) for k in masses)) if sum(x) == e)


def realized(d, masses, errors, rule):
    """Direct cell-by-cell comparison against leaving the original answer."""
    delta = 0
    for m, e, (flip, _) in zip(masses, errors, actions(rule, d), strict=True):
        right_after = e if flip ^ d else m - e
        right_before = e if d else m - e
        delta += right_after - right_before
    return Q(delta, sum(masses))


class Conditional(NamedTuple):
    independent: Q
    worst: Q
    calls: Q
    witness: tuple
    checked: int


@cache
def conditional(d, masses, e, rule):
    n = sum(masses)
    act = actions(rule, d)
    f = sum(k * flip for k, (flip, _) in zip(masses, act, strict=True))
    calls = sum(k * c for k, (_, c) in zip(masses, act, strict=True))
    x = min(f, e) if d else max(0, e + f - n)
    independent = Q((1 - 2 * d) * (2 * e - n) * f, n * n)
    worst = Q((1 - 2 * d) * (2 * x - f), n)
    choices = allocations(masses, e)
    minimum, example = min((realized(d, masses, z, rule), z) for z in choices)
    if minimum != worst or independent < worst:
        raise ArithmeticError("conditional allocation bound mismatch")
    return Conditional(independent, worst, Q(calls, n), example, len(choices))


class Decision(NamedTuple):
    rule: str
    independent: Q
    worst: Q
    calls: Q
    witness: tuple
    allocations: int


def combine(rule, d_rate, rows):
    a, b = rows
    calls = (1 - d_rate) * a.calls + d_rate * b.calls
    return Decision(
        rule,
        (1 - d_rate) * a.independent + d_rate * b.independent - FEE * calls,
        (1 - d_rate) * a.worst + d_rate * b.worst - FEE * calls,
        calls,
        (a.witness, b.witness),
        a.checked * b.checked,
    )


def choose(options, criterion):
    return min(options, key=lambda x: (-getattr(x, criterion), x.calls, x.rule))


@cache
def outcomes(masses, d, e, rule):
    cost = sum(k * c for k, (_, c) in zip(masses, actions(rule, d), strict=True))
    return tuple(
        int(realized(d, masses, x, rule) * sum(masses)) * 64 - cost
        for x in allocations(masses, e)
    )


def paired_check(masses, d_rate, e0, e1):
    """Enumerate the Cartesian product independently of the endpoint formula."""
    options = []
    p = 1 - d_rate
    for rule in RULES:
        left = conditional(0, masses, e0, rule)
        right = conditional(1, masses, e1, rule)
        item = combine(rule, d_rate, (left, right))
        # A common positive denominator for the brute-force net gains.
        n = sum(masses)
        den = n * d_rate.denominator

        lo, hi = outcomes(masses, 0, e0, rule), outcomes(masses, 1, e1, rule)
        low = min(
            (d_rate.denominator - d_rate.numerator) * a + d_rate.numerator * b
            for a, b in product(lo, hi)
        )
        if Q(low, den * 64) != item.worst:
            raise ArithmeticError("joint allocation mismatch")
        options.append(item)
    baseline = p * Q(e0, sum(masses)) + d_rate * (1 - Q(e1, sum(masses)))
    return options, baseline


def describe(x, masses, d_rate, shared):
    actual = sum(
        prob * realized(d, masses, shared[d], x.rule)
        for d, prob in enumerate((1 - d_rate, d_rate))
    )
    return {
        "rule": x.rule,
        "calls": str(x.calls),
        "fee": str(x.calls * FEE),
        "independent_net": str(x.independent),
        "worst_net": str(x.worst),
        "net_on_independence_policy_adversary": str(actual - x.calls * FEE),
        "own_adversarial_error_counts": x.witness,
    }


def update(stats, x):
    stats["paid"] += int(x.calls > 0)
    stats["unmodified_stop"] += int(x.rule == "0")
    stats["independent_positive"] += int(x.independent > 0)
    stats["worst_positive"] += int(x.worst > 0)
    stats["can_lose"] += int(x.worst < 0)
    stats["calls"] += x.calls
    stats["fee"] += x.calls * FEE
    stats["independent_hits_gain"] += x.independent + x.calls * FEE
    stats["worst_hits_gain"] += x.worst + x.calls * FEE
    stats["independent_net"] += x.independent
    stats["worst_net"] += x.worst
    stats["loss_below_stop"] += max(-x.worst, 0)


def encode(stats):
    return {k: str(x) if isinstance(x, Q) else x for k, x in stats.items()}


def grid(masses):
    totals = Counter()
    policies = {"independent": Counter(), "robust": Counter()}
    examples = {}
    for k, e0, e1 in product(range(1, 5), range(5), range(5)):
        d_rate = Q(k, 8)
        rows, base_error = paired_check(masses, d_rate, e0, e1)
        left = choose(rows, "independent")
        right = choose(rows, "worst")
        if (
            right.worst < 0
            or left.independent < right.independent
            or right.worst < left.worst
        ):
            raise ArithmeticError("infeasible optimal gains")
        totals["conditions"] += 1
        totals["rules_checked"] += len(rows)
        totals["joint_allocations_checked"] += sum(x.allocations for x in rows)
        totals["different_rule"] += int(left.rule != right.rule)
        totals["independent_gain_forgone"] += left.independent - right.independent
        totals["worst_gain_recovered"] += right.worst - left.worst
        totals["strict_independent_regret"] += int(left.independent > right.independent)
        totals["positive_opportunity_lost"] += int(
            left.independent > 0 and right.independent == 0
        )
        totals["calls_saved"] += left.calls - right.calls
        totals["cost_saved"] += FEE * (left.calls - right.calls)
        update(policies["independent"], left)
        update(policies["robust"], right)
        for kind, condition in (
            ("loss", left.worst < 0),
            ("missed", left.independent > 0 and right.independent == 0),
        ):
            if condition and kind not in examples:
                examples[kind] = {
                    "drift": str(d_rate),
                    "error_rates": [str(Q(e0, 8)), str(Q(e1, 8))],
                    "uncorrected_error": str(base_error),
                    "independent": describe(left, masses, d_rate, left.witness),
                    "robust": describe(right, masses, d_rate, left.witness),
                }
    return {
        "masses": masses,
        "checks_and_sums": encode(totals),
        "policy_sums": {k: encode(v) for k, v in policies.items()},
        "examples": examples,
    }


def study():
    rows = [grid(m) for m in ((5, 1, 2, 0), (5, 1, 1, 1))]
    counts = {
        k: sum(row["checks_and_sums"][k] for row in rows)
        for k in ("conditions", "rules_checked", "joint_allocations_checked")
    }
    return {
        "study": "HOGFISH",
        "cost": str(FEE),
        "agreement_order": ["11", "10", "01", "00"],
        "totals": counts,
        "grids": rows,
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False, separators=(",", ":")))
