"""TAKIN. Exact robust stopping with one anonymous incident and unknown replay rate."""

import json
from fractions import Fraction as Q
from functools import cache
from itertools import combinations, product
from math import prod
from typing import NamedTuple

PIVOT = Q(8, 11)
FALLBACK = Q(13, 16)


@cache
def prob(obs, strong, copy):
    if not obs:
        return Q(1)
    r, b = (7, 3) if strong else (3, 7)
    if strong and copy:
        if len(set(obs)) > 1:
            return Q(0)
        obs = obs[:1]
    return sum(
        Q(8 + e * r, 16) * prod(Q(8 + x * e * b, 16) for x in obs) for e in (-1, 1)
    )


class Line(NamedTuple):
    left: Q
    right: Q
    tree: object

    def at(self, h):
        return self.left + h * self.slope()

    def slope(self):
        return self.right - self.left


def oracle(cap, fee, h):
    """The prior-weighted contribution at each prefix, without dividing by its probability."""

    def visit(obs):
        weak = prob(obs, False, False) / 2
        strong = [prob(obs, True, c) / 2 for c in (False, True)]
        mass = [weak + p for p in strong]
        choices = [
            Line(*(p * FALLBACK for p in mass), 0),
            Line(*((11 * weak + 15 * p) / 16 for p in strong), 1),
        ]
        if len(obs) < cap:
            a, b = (visit(obs + (x,)) for x in (-1, 1))
            choices.append(
                Line(
                    a.left + b.left - fee * mass[0],
                    a.right + b.right - fee * mass[1],
                    (a.tree, b.tree),
                )
            )
        return max(choices, key=lambda s: s.at(h))

    return visit(())


def lower(lines):
    knots = {Q(0), Q(1)}
    for a, b in combinations(lines, 2):
        if a.slope() == b.slope():
            continue
        h = (b.left - a.left) / (a.slope() - b.slope())
        if 0 < h < 1:
            knots.add(h)
    return min((max(z.at(h) for z in lines), h) for h in knots)


def mixture(lines, point, value):
    active = [z for z in lines if z.at(point) == value]
    for z in active:
        if min(z.left, z.right) == value:
            return [(Q(1), z)]
    minus = min(active, key=lambda z: z.slope())
    plus = max(active, key=lambda z: z.slope())
    if not minus.slope() < 0 < plus.slope():
        raise ArithmeticError("missing supporting lines")
    p = plus.slope() / (plus.slope() - minus.slope())
    return [(p, minus), (1 - p, plus)]


def robust(cap, fee):
    fixed = oracle(cap, fee, PIVOT)
    lines = [fixed, oracle(cap, fee, Q(0)), oracle(cap, fee, Q(1))]
    while True:
        value, h = lower(lines)
        trial = oracle(cap, fee, h)
        if trial.at(h) == value:
            break
        if trial.at(h) < value or trial in lines:
            raise ArithmeticError("invalid bound")
        lines.append(trial)
    # At this h no policy can do better, even if it knows h.
    mix = mixture(lines, h, value)
    ends = [sum(p * z.at(x) for p, z in mix) for x in (0, 1)]
    if min(ends) != value:
        raise ArithmeticError("worst case mismatch")
    return {
        "h": h,
        "value": value,
        "mix": [[p, z.tree] for p, z in mix],
        "fixed": fixed.tree,
        "fixed_min": min(fixed[:2]),
        "fixed_pivot": fixed.at(PIVOT),
        "endpoints": ends,
        "support": [t[:2] for _, t in mix],
        "oracle_calls": len(lines) + 1,
    }


def distinguish():
    gaps = {}
    for n in range(1, 5):
        diffs = []
        for obs in product((-1, 1), repeat=n):
            weak = prob(obs, False, False)
            strong = (1 - PIVOT) * prob(obs, True, False) + PIVOT * prob(
                obs, True, True
            )
            diffs.append(weak - strong)
        if sum(diffs):
            raise ArithmeticError("lost mass")
        gaps[str(n)] = {"tv": sum(map(abs, diffs)) / 2, "diff": diffs}
    return gaps


if __name__ == "__main__":
    plans = {
        str(fee): {str(k): robust(k, Q(fee, 2048)) for k in range(1, 5)}
        for fee in (0, 1, 4)
    }
    print(
        json.dumps(
            {"plans": plans, "differences": distinguish()},
            default=str,
            sort_keys=True,
            separators=(",", ":"),
        )
    )
