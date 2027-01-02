"""BOBCAT. Minimax decisions with a single latent orientation per device."""

import json
from fractions import Fraction as Q
from functools import cache
from math import comb

import rtm_repair_memodaydory_caracal as c

MIX = (2, 1, 5)
SIGNS = tuple(
    (7 * a, 5 * b - 2 * s, 6 * s, a * b + 6 * s) for a, b, s in c.WORLDS
) + tuple((3 * a - 4 * s, 2 * b + 5 * s, 6 * s, 7 * a * b) for a, b, s in c.WORLDS)
OBS = tuple(
    tuple(tuple(8 + y * row[k] for row in SIGNS) for y in (-1, 1)) for k in range(4)
)
POS = tuple(tuple(i for i, lab in enumerate(c.LABELS) if lab[j] > 0) for j in range(3))
HORIZON = 4


def calibration(n):
    if n == 0:
        return {0: Q(1)}
    if n < 0 or n % 2 == 0:
        raise ValueError("expected zero or positive odd reference size")
    return {
        2 * k - n: Q(comb(n, k) * (3**k + 3 ** (n - k)), 4**n)
        for k in range(n // 2 + 1, n + 1)
    }


def factors(margin, minus, plus):
    # Keep the two orientations together over all repeated tests.
    a = 14**minus * 2**plus
    b = 14**plus * 2**minus
    odds = 3**margin
    return odds * a + b, odds * b + a


def chosen(w, f, g, p, q):
    a, b = sum(w[:8]) * f, sum(w[8:]) * g
    u = v = 0
    answers = []
    for coeff, pos in zip(MIX, POS, strict=True):
        yes0 = sum(w[k] for k in pos) * f
        yes1 = sum(w[k + 8] for k in pos) * g
        yes = 2 * (p * yes0 + q * yes1) > p * a + q * b
        u += 16 * coeff * (yes0 if yes else a - yes0)
        v += 16 * coeff * (yes1 if yes else b - yes1)
        answers.append(1 if yes else -1)
    return u, v, (None, *answers), a, b


def solve(t, cost, allow, margin, budget=HORIZON):
    q = t.numerator
    p = t.denominator - q

    @cache
    def value(w, minus, plus, prev, left):
        f, g = factors(margin, minus, plus)
        u, v, tree, a, b = chosen(w, f, g, p, q)
        scale = 16**left
        u *= scale
        v *= scale
        if left:
            for arm in range(5 if allow else 4):
                if arm == 4:
                    low = value(w, minus + 1, plus, arm, left - 1)
                    high = value(w, minus, plus + 1, arm, left - 1)
                else:
                    low, high = (
                        value(
                            tuple(x * y for x, y in zip(w, vec, strict=True)),
                            minus,
                            plus,
                            arm,
                            left - 1,
                        )
                        for vec in OBS[arm]
                    )
                fee = (1 + cost * (prev >= 0 and arm != prev)) * scale
                r = low[0] + high[0] - fee * a
                s = low[1] + high[1] - fee * b
                if p * (r - u) + q * (s - v) > 0:
                    u, v, tree = r, s, (arm, low[2], high[2])
        return u, v, tree

    r, s, tree = value((1,) * 16, 0, 0, -1, budget)
    value.cache_clear()
    unit = 128 * 8 * (1 + 3**margin) * 16**budget
    return c.Plan(Q(r, unit), Q(s, unit), tree)


def combine(t, cost, allow, n):
    probs = calibration(n)
    if sum(probs.values()) != 1:
        raise ArithmeticError("invalid calibration weights")
    choices = {k: solve(t, cost, allow, k) for k in probs}
    return c.Plan(
        sum(w * choices[k].zero for k, w in probs.items()),
        sum(w * choices[k].one for k, w in probs.items()),
        tuple((str(k), plan.tree) for k, plan in choices.items()),
    )


def certify(cost, allow, n):
    @cache
    def best(t):
        return combine(t, cost, allow, n)

    prior, plans = c.balance(best)
    upper = best(prior).value(prior)
    if min(sum(w * plan.value(i) for w, plan in plans) for i in (0, 1)) != upper:
        raise ArithmeticError("minimax gap")
    if sum(w for w, _ in plans) != 1 or min(w for w, _ in plans) < 0:
        raise ArithmeticError("invalid mixing")
    return {
        "cost": cost,
        "allow": allow,
        "n": n,
        "upper": str(upper),
        "prior": str(prior),
        "mix": [
            {
                "weight": str(w),
                "values": [str(plan.zero), str(plan.one)],
                "trees": dict(plan.tree),
            }
            for w, plan in plans
        ],
    }


def evaluate():
    data = {}
    for c0 in (0, 2):
        data[f"off{c0}"] = certify(c0, False, 0)
        for n in (0, 1, 3, 5):
            data[f"on{c0}_{n}"] = certify(c0, True, n)
    return {"cases": data}


if __name__ == "__main__":
    print(json.dumps(evaluate(), sort_keys=True, separators=(",", ":")))
