"""Inspection prices and refusal under three levels of mobility."""

import json
from fractions import Fraction as Q
from functools import cache

import rtm_repair_memodaydory_stoneplover as p
from rtm_repair_memodaydory_stoneplover import m, w


def terminal(s):
    z = sum(s)
    delta = abs(w.signal(s, "write"))
    err = 4 * z - delta
    if err * 3 >= 8 * z:
        return (0, 8 * z, 0, 0, 0)
    return (err, 0, 0, 0, 0)


def rank(vec, c):
    e, t, k, _, _ = vec
    return 384 * e + 128 * t + c * k, k


@cache
def policy(s, n, b, c, flip):
    if n == 0:
        return terminal(s)

    def act(r, a):
        sub = [m.step(s, r, a, o, flip) for o in m.outcomes(a)]
        v = p.plus([policy(u, n - 1, b - int(a != "N"), c, flip) for u in sub])
        e, t, k, ever, time = v
        if a == "N":
            return e, t, k, ever, time + ever
        size = sum(map(sum, sub)) * 8 * 512 ** (n - 1)
        return e, t, k + size, size, size

    return p.plus(
        [
            min(
                (act(r, a) for a in ("NVC" if b else "N")), key=lambda row: rank(row, c)
            )
            for r in m.SIGNS
        ]
    )


def trial(flip, c, b, n=5):
    v = policy(m.START, n, b, c, flip)
    z = 32 * 512**n
    e, t, k, ever, time = v
    assert k <= b * z and ever <= z and 0 <= time <= n * ever
    return {
        "flip": flip,
        "price": c,
        "budget": b,
        "error": Q(e, z),
        "abstain": Q(t, z),
        "checks": Q(k, z),
        "any": Q(ever, z),
        "first": Q(time, ever) if ever else None,
        "loss": Q(rank(v, c)[0], 384 * z),
    }


def study():
    out = []
    for f in (0, 1, 4):
        base = trial(f, 0, 0)
        out.append(base)
        prev = 2
        for c in (0, 3, 6, 12, 24):
            row = trial(f, c, 2)
            assert row["loss"] <= base["loss"] and row["checks"] <= prev
            prev = row["checks"]
            out.append(row)
            policy.cache_clear()
    return out


if __name__ == "__main__":
    print(json.dumps(study(), default=str, sort_keys=True))
