"""CARACAL. Certify the two-wiring minimax value by exact separation."""

import json
from fractions import Fraction as Q
from functools import cache
from itertools import product
from typing import NamedTuple

WORLDS = tuple(product((-1, 1), repeat=3))
LABELS = tuple((a, b, a * b) for a, b, _ in WORLDS)
MIX = (1, 2, 5)
SIGNALS = tuple(
    (6 * a + s, 6 * b - s, 7 * s, 2 * a * b + 5 * s, -6) for a, b, s in WORLDS
) + tuple((3 * a - 4 * s, 3 * b + 4 * s, 7 * s, 6 * a * b - s, 6) for a, b, s in WORLDS)
OBS = tuple(
    tuple(tuple(8 + y * row[arm] for row in SIGNALS) for y in (-1, 1))
    for arm in range(5)
)
BUDGET = 5


class Plan(NamedTuple):
    zero: Q
    one: Q
    tree: tuple

    def value(self, t):
        return (1 - t) * self.zero + t * self.one

    @property
    def slope(self):
        return self.one - self.zero


def stop(w, p, q):
    """Each wiring retains its own likelihood vector even at prior endpoints."""
    masses = (sum(w[:8]), sum(w[8:]))
    hits = [0, 0]
    answers = []
    for j, c in enumerate(MIX):
        lo = sum(w[k] for k, row in enumerate(LABELS) if row[j] > 0)
        hi = sum(w[k + 8] for k, row in enumerate(LABELS) if row[j] > 0)
        plus = 2 * (p * lo + q * hi) > p * masses[0] + q * masses[1]
        answers.append(1 if plus else -1)
        hits[0] += 16 * c * (lo if plus else masses[0] - lo)
        hits[1] += 16 * c * (hi if plus else masses[1] - hi)
    return hits[0], hits[1], (None, *answers)


def oracle(t, cost, allow, budget=BUDGET):
    if not isinstance(t, Q) or not 0 <= t <= 1 or cost < 0 or budget < 0:
        raise ValueError("invalid prior or costs")
    q = t.numerator
    p = t.denominator - q

    @cache
    def solve(w, previous, left):
        scale = 16**left
        first, second, tree = stop(w, p, q)
        a, b = first * scale, second * scale
        if left:
            mass0, mass1 = sum(w[:8]), sum(w[8:])
            for arm in range(5 if allow else 4):
                charge = (1 + cost * int(previous >= 0 and arm != previous)) * scale
                (a0, b0, neg), (a1, b1, pos) = (
                    solve(
                        tuple(s * r for s, r in zip(w, obs, strict=True)), arm, left - 1
                    )
                    for obs in OBS[arm]
                )
                va = a0 + a1 - charge * mass0
                vb = b0 + b1 - charge * mass1
                if p * (va - a) + q * (vb - b) > 0:
                    a, b, tree = va, vb, (arm, neg, pos)
        return a, b, tree

    a, b, tree = solve((1,) * 16, -1, budget)
    solve.cache_clear()
    denom = 128 * 8 * 16**budget
    return Plan(Q(a, denom), Q(b, denom), tree)


def balance(best):
    """A lower envelope certificate for the minimum of the Bayes upper bounds."""
    lo, hi = best(Q(0)), best(Q(1))
    if lo.slope >= 0:
        return Q(0), [(Q(1), lo)]
    if hi.slope <= 0:
        return Q(1), [(Q(1), hi)]
    for _ in range(64):
        t = (lo.zero - hi.zero) / (hi.slope - lo.slope)
        if not 0 <= t <= 1 or lo.value(t) != hi.value(t):
            raise ArithmeticError("inconsistent crossing")
        fresh = best(t)
        if fresh.slope == 0:
            return t, [(Q(1), fresh)]
        if fresh.value(t) == lo.value(t):
            alpha = hi.slope / (hi.slope - lo.slope)
            return t, [(alpha, lo), (1 - alpha, hi)]
        if fresh.value(t) < lo.value(t):
            raise ArithmeticError("upper bound decreased below a feasible line")
        if fresh.slope < 0:
            lo = fresh
        else:
            hi = fresh
    raise ArithmeticError("iteration bound")


def serialize(mix):
    return [
        {"weight": str(w), "tree": plan.tree, "values": [str(plan.zero), str(plan.one)]}
        for w, plan in mix
    ]


def case(cost, allow, budget=BUDGET):
    @cache
    def best(t):
        return oracle(t, cost, allow, budget)

    t, mix = balance(best)
    upper = best(t).value(t)
    lower = min(sum(w * plan.value(side) for w, plan in mix) for side in (Q(0), Q(1)))
    if upper != lower or sum(w for w, _ in mix) != 1 or any(w < 0 for w, _ in mix):
        raise ArithmeticError("uncertified mixed plan")
    methods = {
        k: serialize([(Q(1), best(u))])
        for k, u in (("left", Q(0)), ("right", Q(1)), ("half", Q(1, 2)))
    }
    methods["robust"] = serialize(mix)
    return {
        "allow": allow,
        "cost": cost,
        "prior": str(t),
        "upper": str(upper),
        "methods": methods,
        "oracle_calls": best.cache_info().misses,
    }


def evaluate():
    return {
        "cases": {
            ("on" if allow else "off") + str(c): case(c, allow)
            for c in (0, 4)
            for allow in (False, True)
        }
    }


if __name__ == "__main__":
    print(json.dumps(evaluate(), sort_keys=True, separators=(",", ":")))
