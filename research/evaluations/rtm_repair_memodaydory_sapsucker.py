"""SAPSUCKER. Redraw information after projecting out two channel scores."""

import json
from fractions import Fraction as Q
from functools import cache
from itertools import permutations, product

SIGNS = (-1, 1)
ORDERS = tuple(permutations((-1, 0, 1)))
TYPES = (0, 1, 2)
CHANNELS = ((Q(9, 16), Q(9, 16)), (Q(9, 16), Q(9, 32)), (Q(1, 4), Q(1, 4)))
REDRAWS = (Q(1, 4), Q(1, 2))
DESIGNS = {"first": 4, "repeat": 5, "next": 5, "all": 6, "passive": 6}
RATIOS = tuple(Q(k, 20) for k in range(21))


def schedule(x, design):
    j = 0 if abs(sum(x)) == 3 else x.index(-sum(x))
    k = (j + 1) % 3
    return {
        "first": (j,),
        "repeat": (j, j),
        "next": (j, k),
        "all": (j, k, (k + 1) % 3),
        "passive": TYPES,
    }[design]


def emission(order, indices, signs, rho, r):
    """Joint likelihood and derivative under one fixed latent order."""
    p, d = Q(1), Q(0)
    for j, b in zip(indices, signs, strict=True):
        slope = Q(b * r * order[j], 2)
        prob = Q(1, 2) + rho * slope
        p, d = p * prob, d * prob + p * slope
    return p, d


@cache
def observed(indices, signs, rho, passive):
    # Average over the common direction only after multiplying all factors.
    relations = SIGNS if passive else (1,)
    rows = []
    for order in ORDERS:
        raw = [emission(order, indices, signs, rho, r) for r in relations]
        rows.append(tuple(sum(col) / len(raw) for col in zip(*raw, strict=True)))
    return tuple(zip(*rows, strict=True))


def cell(old, now, h):
    """Mix a shared permutation with an independent uniform redraw."""
    p, u = old
    q, v = now

    def joint(left, right):
        linked = sum(a * b for a, b in zip(left, right, strict=True)) / len(left)
        fresh = sum(left) * sum(right) / (len(left) * len(right))
        return linked + h * (fresh - linked), fresh - linked

    mass, dh = joint(p, q)
    return mass, (joint(u, q)[0], joint(p, v)[0], dh)


def law(design, rho0, rho1, h):
    rows = {}
    for x in product(SIGNS, repeat=3):
        old = observed(TYPES, x, rho0, False)
        schedule_x = schedule(x, design)
        for y in product(SIGNS, repeat=len(schedule_x)):
            now = observed(schedule_x, y, rho1, design == "passive")
            rows[x + y] = cell(old, now, h)
    assert sum(v for v, _ in rows.values()) == 1
    assert all(sum(d[k] for _, d in rows.values()) == 0 for k in TYPES)
    return rows


def fisher(rows):
    return tuple(
        tuple(sum(d[j] * d[k] / mass for mass, d in rows.values()) for k in TYPES)
        for j in TYPES
    )


def efficient(matrix):
    """Residual squared score norm, including singular nuisance spans."""
    (a, b, u), (_, c, v), (_, _, d) = matrix
    det = a * c - b * b
    assert det >= 0
    if det:
        loss = Q(c * u * u - 2 * b * u * v + a * v * v, det)
    elif a:
        assert a * v == b * u
        loss = Q(u * u, a)
    elif c:
        assert u == 0
        loss = Q(v * v, c)
    else:
        assert u == v == 0
        loss = Q(0)
    assert d >= loss
    return d - loss


def combine(first, full, ratio):
    # ratio is the event-budget share, not the fraction of devices.
    return tuple(
        tuple(ratio * first[j][k] / 4 + (1 - ratio) * full[j][k] / 6 for k in TYPES)
        for j in TYPES
    )


def variation(a, b):
    assert a.keys() == b.keys()
    return sum(abs(a[x][0] - b[x][0]) for x in a) / 2


def compare(rho0, rho1, h):
    arms = {}
    for design, n in DESIGNS.items():
        matrix = fisher(law(design, rho0, rho1, h))
        info = efficient(matrix)
        arms[design] = {
            "matrix": matrix,
            "known": matrix[2][2],
            "effective": info,
            "per_event": info / n,
            "events": n,
        }
    baseline = arms["all"]["per_event"]
    mix = {
        str(q): efficient(combine(arms["first"]["matrix"], arms["all"]["matrix"], q))
        for q in RATIOS
    }
    assert mix["0"] == baseline and mix["1"] == arms["first"]["per_event"]
    assert arms["first"]["effective"] == 0
    return {
        "rho0": rho0,
        "rho1": rho1,
        "h": h,
        "arms": arms,
        "mix": mix,
        "best_share": max(mix, key=mix.get),
        "beats_all": [k for k, v in arms.items() if v["per_event"] > baseline],
    }


def study():
    tv = {
        design: variation(
            law(design, Q(9, 16), Q(9, 16), Q(1, 2)),
            law(design, Q(9, 16), Q(3, 8), Q(1, 4)),
        )
        for design in DESIGNS
    }
    assert tv["first"] == 0
    rows = [compare(a, b, h) for a, b in CHANNELS for h in REDRAWS]
    winning = [
        q
        for q in RATIOS
        if all(row["mix"][str(q)] > row["arms"]["all"]["per_event"] for row in rows)
    ]
    return {
        "tv": tv,
        "rows": rows,
        "order": ["rho0", "rho1", "h"],
        "separable": {
            k: all(row["arms"][k]["effective"] > 0 for row in rows) for k in DESIGNS
        },
        "winning_first_shares": winning,
        "recommend_mix": bool(winning),
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, default=str, separators=(",", ":")))
