"""DWARFKINGFISHER. Audit a latent environment at most twice, by exact backward induction."""

import json
from fractions import Fraction as Q
from itertools import combinations

N = 8
S = (1, 0, -1)
Y = (-1, 1)
P = (1, 0, 0)
SCALE = 4096


def likelihood(s, e, y, z):
    return (4 + 3 * s * e) * (2 + y * e) * (4 + 3 * z * e if z else 8)


L = {
    (y, z): tuple(tuple(likelihood(s, e, y, z) for s in S) for e in Y)
    for y in Y
    for z in (0, *Y)
}


def branch(p, y, z):
    a, b, c = p
    (u, v, w), (x, h, j) = L[y, z]
    neg, pos = a * u + b * v + c * w, a * x + b * h + c * j
    k = a * (u + x)
    m = b * (v + h)
    n = c * (w + j)
    return (
        (14 * k, k + 16 * m, k + 16 * n),
        max(neg, pos),
        1 if pos > neg else -1,
        (k, m, n),
    )


class Plan:
    def __init__(self, price=1, budget=2, schedule=None, force=False, n=N):
        self.policy = {}
        self.n = n
        self.budget = budget
        self.price = price
        self.schedule = schedule
        self.force = force
        self.correct, self.count = (Q(x, SCALE**n) for x in self.solve(0, P, budget))
        self.value = self.correct - self.count * Q(price, 32)

    def solve(self, t, p, left):
        if t == self.n:
            return 0, 0
        if self.schedule is not None:
            actions = (int(t + 1 in self.schedule),)
        elif self.force and self.n - t == left:
            actions = (1,)
        else:
            actions = (0, 1) if left else (0,)
        total = ncheck = 0
        factor = SCALE ** (self.n - 1 - t) * 16
        for y in Y:
            best = None
            for audit in actions:
                gain = number = 0
                for z in Y if audit else (0,):
                    nxt, good, _, weights = branch(p, y, z)
                    ok, pay = self.solve(t + 1, nxt, left - audit)
                    gain += good * factor + ok
                    number += sum(weights) * audit * factor + pay
                val = 32 * gain - self.price * number
                if best is None or val > best[0]:
                    best = (val, gain, number, audit)
            _, g, m, a = best
            total += g
            ncheck += m
            self.policy[t, p, left, y] = a
        return total, ncheck


def fixed(n=N):
    return [
        Plan(n=n, schedule=days, budget=2)
        for k in range(3)
        for days in combinations(range(1, n + 1), k)
    ]


def envelope(top, c):
    candidates = [a.correct for a in top if a.count == c]
    for l, h in combinations(top, 2):
        if l.count < c < h.count:
            candidates.append(
                l.correct
                + (h.correct - l.correct) * (c - l.count) / (h.count - l.count)
            )
    return max(candidates)


def study():
    all_rows = fixed()
    top = [
        max((s for s in all_rows if s.count == k), key=lambda x: x.correct)
        for k in range(3)
    ]
    rows = []
    for price in (0, 1, 4):
        p = Plan(price)
        best = max(top, key=lambda v: v.correct - Q(price, 32) * v.count)
        gap = p.value - (best.correct - Q(price, 32) * best.count)
        matched = envelope(top, p.count)
        rows.append(
            {
                "price": price,
                "correct": str(p.correct),
                "count": str(p.count),
                "value": str(p.value),
                "schedule": best.schedule,
                "gap": str(gap),
                "matched": str(matched),
                "advantage": str(p.correct - matched),
            }
        )
    forced = Plan(force=True)
    assert forced.count == 2 and len(all_rows) == 37
    return {
        "all": [[s.schedule, str(s.correct)] for s in all_rows],
        "best": [s.schedule for s in top],
        "rows": rows,
        "forced": str(forced.correct),
        "extra": str(forced.correct - top[-1].correct),
        "passed": any(
            v["price"] and Q(v["gap"]) > 0 and Q(v["advantage"]) > 0 for v in rows
        ),
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))
