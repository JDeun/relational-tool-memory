"""MAGPIEGOOSE. Exact losses for the first alarm, the first hit and censored delay."""

import json
from fractions import Fraction as Q

import rtm_repair_memodaydory_snowpartridge as s
from rtm_repair_memodaydory_snowpartridge import d

WEIGHTS = (0, 1, 2, 4, 8, 16, 32)
KEYS = ("correct", "early", "miss", "delay")


def objective(row, w):
    ok, early, miss, delay = row
    return 32 * ok - w * (8 * (early + miss) + delay)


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


def check(plan):
    n = plan.n

    def one(change, state):
        counts = [0] * 4

        def visit(path, mass, p, seen, hit, used):
            t = len(path)
            if t == n:
                assert used == plan.b
                counts[2] += mass * (not hit and change < n)
                return
            for y in d.Y:
                ask = plan.policy[path, y]
                for z in d.Y if ask else (0,):
                    nxt, _, pred, q = d.branch(p, y, z)
                    alert = 4 * q[0] <= sum(q)
                    active = t >= change
                    newhit = hit or (active and alert)
                    true = state if active else 1
                    ev = [
                        (4 + 3 * true * e) * (2 + e * y) * (4 + 3 * e * z if ask else 8)
                        for e in d.Y
                    ]
                    subtotal = sum(ev) * mass
                    factor = 256 ** (n - 1 - t)
                    counts[0] += mass * factor * ev[int(pred > 0)]
                    counts[1] += subtotal * factor * (alert and not active and not seen)
                    counts[3] += subtotal * factor * (active and not newhit)
                    visit(
                        path + ((y, z),),
                        subtotal,
                        nxt,
                        seen or alert,
                        newhit,
                        used + ask,
                    )

        visit((), 1, d.P, False, False, 0)
        return counts

    totals = [Q(0)] * 4
    for t, status, weight in s.histories(n):
        vals = one(t, status)
        for j in range(4):
            totals[j] += weight * vals[j] / 256**n
    assert totals == [Q(v, d.SCALE**n) for v in plan.stats]
    return totals


def conditional(stats, n=8):
    prob = 1 - Q(7, 8) ** (n - 1)
    return dict(
        zip(
            KEYS,
            (str(v if i < 2 else v / prob) for i, v in enumerate(stats)),
            strict=True,
        )
    )


def dominates(x, ref):
    return Q(x["correct"]) > Q(ref["correct"]) and all(
        Q(x[k]) < Q(ref[k]) for k in KEYS[1:]
    )


def study():
    base = s.report(d.Plan(schedule=(4, 8)))["overall"]
    results = {}
    for w in WEIGHTS:
        plan = Stop(w)
        ref = check(plan)
        cond = conditional(ref)
        results[str(w)] = {
            **cond,
            "utility": str(objective(ref, w) / 32),
            "win": dominates(cond, base),
        }
    return {
        "periodic": base,
        "results": results,
        "passed": any(v["win"] for v in results.values()),
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))
