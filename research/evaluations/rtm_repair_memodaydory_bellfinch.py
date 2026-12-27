"""Calibrate, inspect or defer with losses measured in units of 1/64."""

import json
from fractions import Fraction as Q
from functools import cache

HALF = Q(1, 2)
VER = Q(7, 8)
ZERO = (Q(0),) * 4


def cal(q):
    return (1 + 14 * Q(q)) / 16


def update(p, a, sign):
    z = a if sign else 1 - a
    mass = p * z + (1 - p) * (1 - z)
    return mass, p * z / mass


def prob(p):
    return Q(1, 8) + Q(3, 4) * p


def error(p, b):
    return 1 - prob(p) if b >= HALF else prob(p)


def risk(row, n, fee=1):
    e, h, v, c = row
    return (n + 64 * e + 16 * h + 17 * v + (9 + fee) * c) / 64


def add(*v):
    return tuple(sum(x) for x in zip(*v, strict=True))


def mix(rows):
    return add(*(tuple(t * weight for t in row) for weight, row in rows))


@cache
def options(n, p, available, law, fee):
    def future(count, belief, allow):
        return plan(count, belief, allow, law, fee)[0]

    def look(a, allow, count):
        return sum(
            mass * future(count, b, allow)
            for mass, b in (update(p, a, k) for k in (0, 1))
        )

    later = future(n - 1, p, available)
    values = {
        "answer": 64 * error(p, p) + later,
        "hold": 16 + later,
        "verify": 17 + look(VER, available, n - 1),
    }
    if available:
        values["calibrate"] = 9 + fee + look(cal(law), False, n)
    return {k: 1 + v - int(k == "calibrate") for k, v in values.items()}


@cache
def plan(n, p, available, law, fee):
    if not n:
        return Q(0), "done"
    vals = options(n, p, available, law, fee)
    k = min(vals, key=vals.get)
    return vals[k], k


@cache
def evaluate(n, p, b, available, world, law, fee=1, repair="now", force=""):
    if not n:
        return ZERO
    action = force or plan(n, b, available, law, fee)[1]
    if action == "calibrate":
        assert available

        def branch(k):
            mass, x = update(p, cal(world), k)
            _, y = update(b, cal(law), k if repair == "now" else 1 - k)
            return mass, evaluate(
                n,
                x,
                y,
                False,
                world,
                law,
                fee,
                "pending" if repair == "late" else "now",
            )

        return add((0, 0, 0, 1), mix([branch(k) for k in (0, 1)]))
    # Pending is used only immediately after a calibration, with world=law and p=b before calibration.
    after = p if repair == "pending" else b
    if action == "verify":

        def check(k):
            mass, x = update(p, VER, k)
            _, y = update(after, VER, k)
            return mass, evaluate(
                n - 1, x, y, available, world, law, fee, repair if available else "now"
            )

        return add((0, 0, 1, 0), mix([check(k) for k in (0, 1)]))
    assert action in ("answer", "hold")
    row = (error(p, b), 0, 0, 0) if action == "answer" else (0, 1, 0, 0)
    return add(
        row,
        evaluate(
            n - 1, p, after, available, world, law, fee, repair if available else "now"
        ),
    )


def run(n, world, law=None, fee=1, available=True, repair="now", force=""):
    world = Q(world)
    law = world if law is None else Q(law)
    if repair != "now":
        assert law == world
    v, k = plan(n, HALF, available, law, fee)
    t = evaluate(n, HALF, HALF, available, world, law, fee, repair, force)
    loss = risk(t, n, fee)
    if law == world and not force and repair == "now":
        assert loss == v / 64
    return {"first": force or k, "loss": loss, "stats": t}


def study():
    return [
        dict(n=n, q=q, fee=f, **run(n, q, fee=f))
        for q in (Q(1), Q(0), HALF, Q(3, 4))
        for f in (1, 3)
        for n in range(1, 13)
    ]


if __name__ == "__main__":
    print(json.dumps(study(), default=str, sort_keys=True))
