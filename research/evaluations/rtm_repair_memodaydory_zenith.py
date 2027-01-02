"""ZENITH. Compile optimal binary-cause policy into an exact piecewise payoff."""

import json
from bisect import bisect_left
from collections import defaultdict
from fractions import Fraction as Q
from itertools import pairwise, product

import rtm_repair_memodaydory_polestar as p
from rtm_repair_memodaydory_polestar import t

RATES = (Q(0), Q(1, 16), Q(1, 4), Q(1, 2), Q(3, 4), Q(1))
GRID = tuple(Q(i, 16) for i in range(17))
FIELDS = ("H", "checks", "audit", "net")
ZERO = (0,) * 8


def sub(a, b):
    return tuple(x - y for x, y in zip(a, b, strict=True))


def add(a, b):
    return tuple(x + y for x, y in zip(a, b, strict=True))


def choose(lines, q):
    u = q.numerator
    d = q.denominator - u
    return max(lines, key=lambda row: u * row[3] + d * row[7])


def options(up, down):
    skip = (t.action(t.pool(up)),)
    return [
        p.play(up, plan) + p.play(down, plan)
        for plan in (skip, *product((0, 1, -1), repeat=2))
    ]


def bounds(lines):
    # Keep isolated ties since they can change audit counts.
    points = {Q(0), Q(1)}
    for x in lines:
        lo, hi = Q(0), Q(1)
        for y in lines:
            a = x[7] - y[7]
            b = x[3] - y[3]
            if max(a, b) < 0:
                lo, hi = Q(1), Q(0)
                break
            if min(a, b) < 0:
                split = Q(a, a - b)
                if a < 0:
                    lo = max(lo, split)
                else:
                    hi = min(hi, split)
        if lo <= hi:
            points.update((lo, hi))
    return sorted(points)


def direct(up, down, q):
    u = q.numerator
    d = q.denominator - u
    both = tuple(
        tuple(u * a + d * b for a, b in zip(x, y, strict=True))
        for x, y in zip(up, down, strict=True)
    )
    plan = t.policy(both)
    return p.play(up, plan) + p.play(down, plan)


class Book:
    def __init__(self, mass, at, jump, stats):
        self.mass = mass
        self.stats = stats
        self.points = sorted(at)
        self.here = []
        self.after = []
        prev = ZERO
        for x in self.points:
            self.here.append(add(prev, at[x]))
            prev = add(prev, jump[x])
            self.after.append(prev)

    def raw(self, belief):
        if not 0 <= belief <= 1:
            raise ValueError("invalid belief")
        k = bisect_left(self.points, belief)
        return self.here[k] if self.points[k] == belief else self.after[k - 1]

    def evaluate(self, belief, truth=None):
        if truth is None:
            truth = belief
        if not 0 <= truth <= 1:
            raise ValueError("invalid truth")
        truth = Q(truth)
        row = self.raw(belief)
        u = truth.numerator
        d = truth.denominator - u
        return tuple(
            Q(u * row[i] + d * row[i + 4], self.mass * truth.denominator * scale)
            for i, scale in enumerate((128, 1, 1, 128))
        )


def compile_book(check=False):
    bins, joint, _, scale = t.inputs()
    mass = len(bins) * scale ** (t.N + 2) * p.SCALE
    at = defaultdict(lambda: ZERO)
    jump = defaultdict(lambda: ZERO)
    counts = defaultdict(int)
    reference = {q: ZERO for q in GRID}
    observed = 0
    for pair in t.data(bins, joint):
        for reports in p.LIKELIHOOD:
            up, down = p.branches(pair, reports)
            observed += t.pool(up)[0]
            lines = options(up, down)
            pts = bounds(lines)
            prev = ZERO
            audits = []
            for i, x in enumerate(pts):
                here = choose(lines, x)
                following = (
                    choose(lines, (x + pts[i + 1]) / 2) if i + 1 < len(pts) else here
                )
                at[x] = add(at[x], sub(here, prev))
                jump[x] = add(jump[x], sub(following, prev))
                prev = following
                audits.extend((here[2], following[2]))
            rise = any(x < y for x, y in pairwise(audits))
            fall = any(x > y for x, y in pairwise(audits))
            counts[
                ("mixed" if fall else "rise")
                if rise
                else ("fall" if fall else "constant")
            ] += 1
            if check:
                for q in GRID:
                    r = direct(up, down, q)
                    if r != choose(lines, q):
                        raise ArithmeticError("policy boundary")
                    reference[q] = add(reference[q], r)
    if observed != mass:
        raise ArithmeticError("mass")
    book = Book(mass, at, jump, dict(counts))
    if check:
        for q in GRID:
            if book.raw(q) != reference[q]:
                raise ArithmeticError("aggregate")
    return book


def study():
    book = compile_book(True)
    grid = []
    for q in GRID:
        r = {"prior": q}
        for name, b in (("optimal", q), ("opposite", 1 - q), ("ignore", Q(1, 2))):
            h, c, a, v = book.evaluate(b, q)
            if h - (c + a + 1) / 128 != v or v > book.evaluate(q)[-1]:
                raise ArithmeticError("value")
            r[name] = dict(zip(FIELDS, (h, c, a, v), strict=True))
        grid.append(r)
    return {
        "audit_direction": book.stats,
        "knots_with_endpoints": len(book.points),
        "grid": grid,
        "checked": sum(book.stats.values()) * len(GRID),
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, default=str))
