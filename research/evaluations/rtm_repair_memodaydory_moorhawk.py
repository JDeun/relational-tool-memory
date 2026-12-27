"""Exact cost of shared or separate interventions to learn two addresses."""

import json
from fractions import Fraction as Q
from functools import cache
from itertools import product

B = (0, 1)
H = tuple(product(B, repeat=2))
STOP = -1


def prior(m):
    return tuple((8 - m if i == j else m) for i, j in H)


def step(p, a, b):
    return tuple(x * (3 if h[a] == b else 1) for x, h in zip(p, H, strict=True))


def posterior(m, path):
    p = prior(m)
    for a, b in path:
        p = step(p, a, b)
    return p


def pick(p):
    return tuple(
        int(sum(t for t, h in zip(p, H, strict=True) if h[a]) * 2 > sum(p)) for a in B
    )


def miss(p, ans):
    return tuple(sum(t for t, h in zip(p, H, strict=True) if h[a] != ans[a]) for a in B)


def end(p):
    return Q(sum(miss(p, pick(p))), 2)


def price(a):
    return Q(1 + a, 64)


@cache
def plan(p, n):
    options = [(end(p), STOP)]
    if n:
        for a in B:
            val = sum(plan(step(p, a, b), n - 1)[0] for b in B) / 4
            options.append((val + price(a) * sum(p), a))
    return min(options)


def report(p, path, ans):
    count = [sum(a == k for a, _ in path) for k in B]
    z = Q(1, 16 * 4 ** len(path))
    errors = miss(p, ans)
    loss = sum(errors) * Q(1, 2) + sum(p) * sum(price(k) * count[k] for k in B)
    return [x * z for x in (loss, *errors, *(c * sum(p) for c in count), sum(p))]


def plus(rows):
    return [sum(v) for v in zip(*rows, strict=True)]


def apply(m, n, assume, greedy=False, schedule=None, path=()):
    model = posterior(assume, path)
    a = (
        plan(model, min(1, n) if greedy else n)[1]
        if schedule is None
        else (schedule[len(path)] if len(path) < len(schedule) else STOP)
    )
    if a == STOP:
        return report(posterior(m, path), path, pick(model))
    return plus(
        [apply(m, n - 1, assume, greedy, schedule, path + ((a, b),)) for b in B]
    )


def trial(m, n):
    arms = {
        "joint": apply(m, n, m),
        "share": apply(m, n, 0),
        "separate": apply(m, n, 4),
        "greedy": apply(m, n, m, True),
    }
    # Conditioned on a wiring, observation likelihood does not depend on order.
    fixed = [
        (apply(m, n, m, schedule=(0,) * i + (1,) * j), i, j)
        for i in range(n + 1)
        for j in range(n + 1 - i)
    ]
    best, i, j = min(fixed, key=lambda r: (r[0][0], r[1] + r[2], r[2]))
    arms["fixed"] = best
    assert all(v[-1] == 1 and v[0] >= arms["joint"][0] for v in arms.values())
    assert arms["joint"][0] == plan(prior(m), n)[0] / 16
    return {"m": m, "n": n, "arms": arms, "fixed": [i, j]}


def study():
    return [trial(m, n) for m in (0, 1, 4) for n in range(7)]


if __name__ == "__main__":
    print(json.dumps(study(), default=str, sort_keys=True))
