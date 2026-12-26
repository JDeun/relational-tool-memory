"""IZAR. Optimal stopping for independent tests of the logging mechanism."""

import json
from fractions import Fraction as Q
from functools import cache
from math import gcd
from typing import NamedTuple

import rtm_repair_memodaydory_mirach as m
import rtm_repair_memodaydory_zenith as z

BUDGET = 8
USES = (1, 1024, 16384, 65536, 262144, 1048576)
PROBES = {"U": (49, 46), "D": (37, 40)}
COST = Q(1, 128)


class Plan(NamedTuple):
    first: str
    payoff: Q
    tests: Q
    d_tests: Q


@cache
def branches(p, r, action):
    a, b = PROBES[action]
    for_one = (p * a, r * b)
    for_zero = (p * (50 - a), r * (50 - b))
    pairs = []
    for x, y in (for_one, for_zero):
        g = gcd(x, y)
        pairs.append((Q(x + y, 50 * (p + r)), x // g, y // g))
    return tuple(pairs)


def classifier(p, r):
    return Q(max(p, r), p + r)


def f_values(book, laws, horizon):
    rows = list(zip(laws["P"][horizon], laws["R"][horizon], strict=True))
    if any(sum(a) != sum(b) for a, b in rows):
        raise ArithmeticError("probe must be the sole evidence for P vs R")
    mass = sum(sum(a) for a, _ in rows) * 128 * book.mass

    @cache
    def value(p, r):
        # Reuse the probe posterior for independent F tasks with fresh histories.
        reward = 0
        for (u1, d1), (u2, d2) in rows:
            u, d = p * u1 + r * u2, p * d1 + r * d2
            row = book.raw(Q(u, u + d))
            reward += u * row[3] + d * row[7]
        return Q(reward, (p + r) * mass)

    return value


def policy(reward, uses=1, cost=COST, choices="UD", allow_stop=True):
    """Maximize total net across uses, paying once per extra probe."""

    @cache
    def solve(left, p=1, r=1):
        best = (
            Plan("stop", uses * reward(p, r), Q(0), Q(0))
            if not left or allow_stop
            else None
        )
        if not left:
            return best
        for action in choices:
            payoff, tests, d_tests = -cost, Q(1), Q(int(action == "D"))
            for prob, x, y in branches(p, r, action):
                child = solve(left - 1, x, y)
                payoff += prob * child.payoff
                tests += prob * child.tests
                d_tests += prob * child.d_tests
            if best is None or payoff > best.payoff:
                best = Plan(action, payoff, tests, d_tests)
        return best

    return solve


def fixed(reward, uses):
    options = []
    for direction in "UD":
        solve = policy(reward, uses, choices=direction, allow_stop=False)
        for n in range(BUDGET + 1):
            options.append(solve(n))
    return max(options, key=lambda plan: (plan.payoff, -plan.tests))


def describe(plan, uses, base):
    return {
        "first": plan.first,
        "tests": plan.tests,
        "d_tests": plan.d_tests,
        "net": plan.payoff / uses,
        "gain_mu": (plan.payoff / uses - base) * 10**6,
        "cost_mu": plan.tests * COST * 10**6 / uses,
    }


def sweep(reward):
    out = []
    for uses in USES:
        best = policy(reward, uses)(BUDGET)
        only = policy(reward, uses, choices="U")(BUDGET)
        constant = fixed(reward, uses)
        base = reward(1, 1)
        if (
            best.payoff < max(only.payoff, constant.payoff)
            or constant.payoff < uses * base
        ):
            raise ArithmeticError("nested policy classes")
        out.append(
            {
                "uses": uses,
                "adaptive": describe(best, uses, base),
                "u_only": describe(only, uses, base),
                "fixed": describe(constant, uses, base),
                "u_matches": best.payoff == only.payoff,
                "over_fixed_mu": 10**6 * (best.payoff - constant.payoff) / uses,
            }
        )
    return out


def study():
    book = z.compile_book()
    laws = m.laws(8)
    disc = {}
    for choices in ("UD", "U", "D"):
        exact = policy(classifier, cost=Q(0), choices=choices, allow_stop=False)(BUDGET)
        upto = policy(classifier, cost=Q(0), choices=choices)(BUDGET)
        if exact.payoff != upto.payoff or exact.tests != BUDGET:
            raise ArithmeticError("finite classification horizon")
        disc[choices] = {
            "first": exact.first,
            "hit": exact.payoff,
            "d_tests": exact.d_tests,
            "stopping_tests": upto.tests,
        }
    return {
        "classification": disc,
        "u_matches_classification": disc["U"]["hit"] == disc["UD"]["hit"],
        **{t: sweep(f_values(book, laws, t)) for t in ("now", "next")},
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, default=float, allow_nan=False))
