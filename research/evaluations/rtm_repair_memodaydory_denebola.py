"""DENEBOLA. Even-time observations cannot identify the sign of persistence."""

import json
from fractions import Fraction as Q

import rtm_repair_memodaydory_spica as sp
from rtm_repair_memodaydory_spica import l, n, z

RATES = (Q(1, 8), Q(7, 8))
MASKS = {
    "existing": (1, 68, 80),
    "even": (1, 4, 16, 64),
    "last_two": (1, 2),
    "full": tuple(1 << j for j in range(8)),
}
FIELDS = ("accuracy", *z.FIELDS)


def advance(pair, h):
    """One unobserved switch opportunity. Denominator multiplies by 16."""
    k = Q(h) * 16
    if not 0 <= k <= 16 or k.denominator != 1:
        raise ValueError("h must be a probability on the grid with denominator 16")
    k = int(k)
    u, d = pair
    return ((16 - k) * u + k * d, (16 - k) * d + k * u)


def laws(h):
    """Ordered by the 8-bit word, oldest bit most significant."""
    h = Q(h)
    now = [(u, d) for _, u, d in l.population((h,), 8)]
    future = [advance(pair, h) for pair in now]
    mass = 2 * n.SCALE**8
    if (
        len(now) != 256
        or sum(map(sum, now)) != mass
        or sum(map(sum, future)) != 16 * mass
    ):
        raise ArithmeticError("incorrect support")
    return {"now": now, "next": future}


def merge(a, b):
    return [(u + v, d + e) for (u, d), (v, e) in zip(a, b, strict=True)]


def compare(a, b):
    """All comparisons use the exact integer joint masses of the two laws."""
    mass = sum(map(sum, a))
    if mass != sum(map(sum, b)) or not mass:
        raise ValueError("unequal or zero mass")
    gap = same = opposite = equal_mass = 0
    for (u, d), (v, e) in zip(a, b, strict=True):
        gap += abs(u + d - v - e)
        equal_mass += int(u + d == v + e)
        same += int(u * e == v * d)
        opposite += int(u * v == d * e)
    tv = Q(gap, 2 * mass)
    return {
        "cells": len(a),
        "equal_mass": equal_mass,
        "equal_posterior": same,
        "complement_posterior": opposite,
        "tv": tv,
        "rate_accuracy": (1 + tv) / 2,
    }


def assess(book, pair, masks):
    a, b = pair
    diag = compare(sp.group(a, masks, 8), sp.group(b, masks, 8))
    mixture = sp.evaluate(merge(a, b), masks, 8, book)
    low, high = (sp.evaluate(x, masks, 8, book) for x in pair)
    known = {k: (low[k] + high[k]) / 2 for k in FIELDS}
    gain = {k: known[k] - mixture[k] for k in FIELDS}
    if gain["accuracy"] < 0 or gain["net"] < 0:
        raise ArithmeticError("known-rate optimum")
    return {
        "identity": diag,
        "mixture": mixture,
        "known": known,
        "gain": gain,
        "low": low,
        "high": high,
    }


def study():
    book = z.compile_book()
    worlds = [laws(h) for h in RATES]
    rows = []
    for name, masks in MASKS.items():
        item = {"method": name}
        for time in ("now", "next"):
            item[time] = assess(book, [w[time] for w in worlds], masks)
        if name in ("existing", "even"):
            cur = item["now"]["identity"]
            nxt = item["next"]["identity"]
            if (
                cur["tv"]
                or nxt["tv"]
                or cur["equal_posterior"] != cur["cells"]
                or nxt["complement_posterior"] != nxt["cells"]
                or item["next"]["mixture"]["accuracy"] != Q(1, 2)
            ):
                raise ArithmeticError("even-position symmetry")
        rows.append(item)
    return {
        "study": "DENEBOLA",
        "rows": rows,
        "rates": RATES,
        "common_cost": Q(8, 128),
        "units": "Equal prior. Gain is known-rate minus hidden-rate. H and check counts use net-optimal policies. The next step has no new calibration.",
        "order": "Oldest position leftmost. Low and high are single-rate diagnostic optima.",
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, default=float))
