"""THUBAN. Value of reading one or two archived positions at either horizon."""

import json
from fractions import Fraction as Q
from functools import cache
from typing import NamedTuple

import rtm_repair_memodaydory_spica as s
from rtm_repair_memodaydory_spica import l, n, z

RATES = (Q(1, 8), Q(7, 8))
MASKS = (1, 68, 80)
PRICES = (0, 1, 5, 20, 100)


def advance(u, d, h):
    return (1 - h) * u + h * d, h * u + (1 - h) * d


def laws():
    current = [[0, 0] for _ in range(256)]
    future = [[0, 0] for _ in range(256)]
    for h in RATES:
        for x, (_, u, d) in enumerate(l.population((h,), 8)):
            after = advance(u, d, h)
            # The rate is shared within the trace. Transition before pooling.
            for j, amount in enumerate((u, d)):
                current[x][j] += amount
                future[x][j] += after[j]
    mass = 2 * len(RATES) * n.SCALE**8
    if sum(map(sum, current)) != mass or any(
        sum(a) != sum(b) for a, b in zip(current, future, strict=True)
    ):
        raise ArithmeticError("lost mass")
    return {"now": current, "next": future}


def groups(rows, bits):
    ids = s.codes(rows, bits)
    return [
        tuple(x for x, y in enumerate(ids) if y == cell)
        for cell in range(2 ** len(rows))
    ]


class Plan(NamedTuple):
    net: Q
    probes: int
    first: int
    after: tuple
    twice: int
    hit: Q
    correct: Q
    check: Q
    audit: Q


def choose(plans):
    # Enumerate from no read through oldest to newest.
    return max(plans, key=lambda x: (x.net, -x.probes))


def planner(book, law, bits, fee):
    @cache
    def stop(words):
        u = sum(law[x][0] for x in words)
        d = sum(law[x][1] for x in words)
        m = u + d
        hit, check, audit, value = book.evaluate(Q(u, m))
        return Plan(m * value, 0, 0, (), 0, m * hit, max(u, d), m * check, m * audit)

    def force(words, pos, remaining):
        mask = 1 << (bits - pos)
        kids = []
        for bit in (0, 1):
            part = tuple(x for x in words if bool(x & mask) == bit)
            if not part:
                # A compulsory first read of a known bit is still charged.
                kids.append(Plan(0, 0, 0, (), 0, 0, 0, 0, 0))
            else:
                kids.append(best(part, remaining))
        a, b = kids
        m = sum(sum(law[x]) for x in words)
        return Plan(
            a.net + b.net - fee * m,
            m + a.probes + b.probes,
            pos,
            (a.first, b.first),
            a.probes + b.probes,
            a.hit + b.hit,
            a.correct + b.correct,
            a.check + b.check,
            a.audit + b.audit,
        )

    @cache
    def best(words, count):
        if not count:
            return stop(words)
        return choose(
            [
                stop(words),
                *[
                    force(words, j, count - 1)
                    for j in range(1, bits + 1)
                    if len({(x >> (bits - j)) & 1 for x in words}) > 1
                ],
            ]
        )

    return stop, force, best


def combine(items, denom, fee):
    value = sum(x.net for x in items) / denom
    reads = Q(sum(x.probes for x in items), denom)
    return {
        "net": value,
        "before_read_cost": value + fee * reads,
        "reads": reads,
        "twice": Q(sum(x.twice for x in items), denom),
        "first": [x.first for x in items],
        "after": [x.after for x in items],
        "H": Q(sum(x.hit for x in items), denom),
        "accuracy": Q(sum(x.correct for x in items), denom),
        "checks": Q(sum(x.check for x in items), denom),
        "audit": Q(sum(x.audit for x in items), denom),
    }


def compare(book, law, rows, bits, price):
    fee = Q(price, 1000000)
    cells = groups(rows, bits)
    total = sum(map(sum, law))
    stop, force, best = planner(book, law, bits, fee)

    def summary(items):
        return combine(items, total, fee)

    none = [stop(w) for w in cells]
    one = [best(w, 1) for w in cells]
    two = [best(w, 2) for w in cells]
    fixed = [summary(none)]
    optional = [summary(none)]
    for j in range(1, bits + 1):
        requested = [force(w, j, 0) for w in cells]
        fixed.append(summary(requested))
        optional.append(
            summary(
                [
                    choose([skip, read])
                    for skip, read in zip(none, requested, strict=True)
                ]
            )
        )

    def select(items):
        idx = max(
            range(len(items)), key=lambda i: (items[i]["net"], -items[i]["reads"])
        )
        return {"position": idx, **items[idx]}

    f = select(fixed)
    g = select(optional)
    a = summary(one)
    b = summary(two)
    if not fixed[0]["net"] <= f["net"] <= g["net"] <= a["net"] <= b["net"]:
        raise ArithmeticError("nested policies")
    # Distinguish a non-beneficial optimal first probe from a state in
    # which *every* one-bit policy fails to improve on stopping.
    no_single = []
    first_loses = []
    for i, (w, base, x, y) in enumerate(zip(cells, none, one, two, strict=True)):
        if y.net > base.net and y.first:
            if not x.first:
                no_single.append(i)
            if force(w, y.first, 0).net <= base.net:
                first_loses.append(i)

    def prob(indices):
        return Q(sum(sum(law[x]) for i in indices for x in cells[i]), total)

    return {
        "price": price,
        "none": fixed[0],
        "fixed": f,
        "optional": g,
        "fixed_net_by_position": [r["net"] for r in fixed[1:]],
        "one": a,
        "two": b,
        "second_gain": b["net"] - a["net"],
        "no_single_gain": no_single,
        "no_single_mass": prob(no_single),
        "first_nonpositive": first_loses,
        "first_nonpositive_mass": prob(first_loses),
    }


def study():
    book = z.compile_book()
    return {
        "masks": MASKS,
        "common_calibration": 8 / 128,
        "rows": [
            {"horizon": h, **compare(book, law, MASKS, 8, price)}
            for h, law in laws().items()
            for price in PRICES
        ],
        "units": "Price in millionths per read. Net after archive reads. Fixed includes no read. Optional may skip per cell. Ties prefer fewer reads then oldest.",
        "positions": "1 is oldest, 0 skips. First entries indexed by cell 0..7. After gives second positions for outcomes 0 and 1, zero for absent branches.",
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, default=float))
