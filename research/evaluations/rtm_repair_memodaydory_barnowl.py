"""BARNOWL. Asymmetric penalties on the first false alarm and censored misses."""

import json
from fractions import Fraction as Q
from itertools import combinations, product

import rtm_repair_memodaydory_magpiegoose as g
from rtm_repair_memodaydory_magpiegoose import d, s


def objective(values, weights):
    ok, early, miss, delay = values
    a, b = weights
    return 16 * ok - 8 * a * early - b * (8 * miss + delay)


def transition(q):
    v, w, u = q
    return 14 * v, v + 16 * w, v + 16 * u


class Stop:
    def __init__(self, w, n=8, b=2):
        self.n = n
        self.b = b
        self.w = w
        self.policy = {}
        self.stats = self.tree((), d.P, d.P, False, b)

    def tree(self, path, p, u, ever, b):
        t = len(path)
        if t == self.n:
            assert b == 0
            return (0,) * 4
        choices = (1,) if self.n - t == b else ((0, 1) if b else (0,))
        factor = 16 * d.SCALE ** (self.n - 1 - t)
        total = [0] * 4
        for y in d.Y:
            best = None
            for ask in choices:
                values = [0] * 4
                for z in d.Y if ask else (0,):
                    nxt, ok, _, q = d.branch(p, y, z)
                    _, _, _, remaining = d.branch(u, y, z)
                    assert remaining[0] == q[0] and all(
                        h <= k for h, k in zip(remaining, q, strict=True)
                    )
                    alert = 4 * q[0] <= sum(q)
                    if alert:
                        remaining = (remaining[0], 0, 0)
                    delay = sum(remaining[1:])
                    current = (
                        ok,
                        q[0] * int(alert and not ever),
                        delay * (t + 1 == self.n),
                        delay,
                    )
                    future = self.tree(
                        path + ((y, z),),
                        nxt,
                        transition(remaining),
                        ever or alert,
                        b - ask,
                    )
                    for j in range(4):
                        values[j] += factor * current[j] + future[j]
                val = objective(values, self.w)
                if best is None or val > best[0]:
                    best = (val, values, ask)
            _, vals, take = best
            self.policy[path, y] = take
            for j in range(4):
                total[j] += vals[j]
        return tuple(total)


def schedule(i, j):
    overall = s.report(d.Plan(schedule=(i, j)))["overall"]
    return tuple(
        Q(overall[k]) * (1 if t < 2 else 1 - Q(7, 8) ** 7) for t, k in enumerate(g.KEYS)
    )


def blend(a, b, i):
    return tuple((x * i + (16 - i) * y) / 16 for x, y in zip(a, b, strict=True))


def wins(a, b):
    return a[0] > b[0] and all(x < y for x, y in zip(a[1:], b[1:], strict=True))


def bound(rows, ref):
    positive = [w for w, z in rows.items() if wins(z, ref)]
    mixtures = []
    for u, v in combinations(rows, 2):
        for i in range(1, 16):
            z = blend(rows[u], rows[v], i)
            if wins(z, ref):
                mixtures.append((u, v, i, z))
    pairs = max(mixtures, key=lambda x: x[3][0], default=None)
    best = max(positive, key=lambda w: rows[w][0], default=None)
    gap, w = min(
        ((objective(z, key) - objective(ref, key)) / 16, key) for key, z in rows.items()
    )
    return {
        "ref": g.conditional(ref),
        "deterministic": len(positive),
        "best": best,
        "mixes": len(mixtures),
        "blend": None if pairs is None else [*pairs[:3], g.conditional(pairs[3])],
        "minimum": str(gap),
        "weight": w,
        "excluded": gap <= 0,
    }


def study():
    fixed = {(i, j): schedule(i, j) for i, j in combinations(range(1, 9), 2)}
    refs = {
        "periodic": fixed[4, 8],
        "best": max(fixed.values()),
        "all": tuple(
            (min if i else max)(v[i] for v in fixed.values()) for i in range(4)
        ),
    }
    rows = {}
    for key in product((1, 2, 4, 8, 16), repeat=2):
        plan = Stop(key)
        rows[key] = g.check(plan)
    return {
        "plans": [[k, g.conditional(v)] for k, v in rows.items()],
        "comparison": {k: bound(rows, r) for k, r in refs.items()},
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))
