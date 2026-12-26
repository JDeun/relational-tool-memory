"""TIN. Integer routing plans and separate response laws for fixed decisions."""

import json
from fractions import Fraction as Q
from functools import cache
from itertools import product
from math import lcm, prod

CUES = tuple(product((0, 1), repeat=3))
G = (Q(-1, 4), Q(0), Q(1, 16), Q(1, 4), Q(3, 4))
H = (Q(1, 8), Q(3, 4))
C = (Q(1, 1024), Q(1, 128), Q(1, 32))
ERRORS = (Q(1, 8), Q(1, 4), Q(1, 32))
COST = {"R": 1, "F": 3}
BUDGET = 3


def channel(errors, cue, w, n):
    a = n ^ w
    return prod(
        e.numerator if bit != ref else e.denominator - e.numerator
        for e, bit, ref in zip(errors, cue, (a, a, 1 - a), strict=True)
    )


def branches(path):
    for action in COST:
        for y in (0, 1):
            yield path + ((action, y),)


def paths(depth=3, path=()):
    yield path
    if depth:
        for p in branches(path):
            yield from paths(depth - 1, p)


def count(path, w, copy, response):
    mass = 1
    first = None
    for action, y in path:
        if action == "R" and copy and first is not None:
            mass *= response.denominator * int(first == y)
        else:
            mass *= (
                response.numerator
                if y == w
                else response.denominator - response.numerator
            )
        if action == "R" and first is None:
            first = y
    return mass * response.denominator ** (BUDGET - len(path))


def weight(p, x):
    return p.numerator if x else p.denominator - p.numerator


class Law:
    def __init__(self, errors=ERRORS, response=Q(1, 8), copy=Q(1, 2), shift=Q(0)):
        """Shift flips the control orientation once per case, copy applies only to R."""
        if len(errors) != 3 or any(
            not 0 <= p <= 1 for p in (*errors, response, copy, shift)
        ):
            raise ValueError("invalid channel")
        self.plan = cache(self.plan)
        self.replay = cache(self.replay)
        allpaths = tuple(paths(BUDGET))
        self.scale = (
            4
            * prod(e.denominator for e in errors)
            * response.denominator**BUDGET
            * copy.denominator
            * shift.denominator
        )
        weights = {}
        for path in allpaths:
            weights[path] = [
                sum(
                    weight(copy, k) * weight(shift, d) * count(path, w ^ d, k, response)
                    for k, d in product((0, 1), repeat=2)
                )
                for w in (0, 1)
            ]
        self.cases = []
        for cue in CUES:
            raw = [[channel(errors, cue, w, n) for w in (0, 1)] for n in (0, 1)]
            case = {
                p: tuple(t[0] * a + t[1] * b for t in raw)
                for p, (a, b) in weights.items()
            }
            self.cases.append(case)
        if sum(sum(v[()]) for v in self.cases) != self.scale:
            raise ArithmeticError("mass")

    def plan(self, g, h, c, limit=BUDGET, allowed="RF"):
        """Optimize before any access to test labels. Leaves are binary actions."""
        if limit not in range(BUDGET + 1) or c < 0 or allowed not in ("R", "F", "RF"):
            raise ValueError("invalid plan")
        den = lcm(g.denominator, h.denominator, c.denominator)
        gain, loss, fee = (int(x * den) for x in (g, h, c))

        def visit(case, path):
            a, b = case[path]
            adv = gain * b - loss * a
            val = max(adv, 0)
            rule = int(adv > 0)
            if len(path) < limit and a + b and gain > 0:
                for act in allowed:
                    lo, left = visit(case, path + ((act, 0),))
                    hi, right = visit(case, path + ((act, 1),))
                    score = lo + hi - fee * COST[act] * (a + b)
                    if score > val:
                        val = score
                        rule = (act, left, right)
            return val, rule

        results = [visit(case, ()) for case in self.cases]
        return Q(sum(v for v, _ in results), den * self.scale), tuple(
            t for _, t in results
        )

    def replay(self, policy):
        """Return four joint masses P(read,N=0), P(read,N=1), E[R], E[F]."""
        stats = [0] * 4

        def walk(case, path, tree):
            a, b = case[path]
            if tree in (0, 1):
                stats[0] += tree * a
                stats[1] += tree * b
            else:
                action, left, right = tree
                stats[2 + (action == "F")] += a + b
                walk(case, path + ((action, 0),), left)
                walk(case, path + ((action, 1),), right)

        for case, tree in zip(self.cases, policy, strict=True):
            walk(case, (), tree)
        return tuple(Q(z, self.scale) for z in stats)


def audit():
    law = Law()
    rows = []
    for g, h, c in product(G, H, C):
        val, tree = law.plan(g, h, c)
        zero, one, r, f = law.replay(tree)
        if one * g - zero * h - c * (r + 3 * f) != val:
            raise ArithmeticError("policy mismatch")
        rows.append(
            {
                "g": g,
                "h": h,
                "c": c,
                "net": val,
                "zero": zero,
                "one": one,
                "R": r,
                "F": f,
            }
        )
    return rows


if __name__ == "__main__":
    print(json.dumps(audit(), default=str, sort_keys=True, allow_nan=False))
