"""SIRIUS. Merge histories by what their continuations could still change."""

import json
from fractions import Fraction as Q
from heapq import heappop, heappush

import rtm_repair_memodaydory_libration as l
from rtm_repair_memodaydory_libration import n, z


def plus(a, b):
    return tuple((u + v, d + e) for (u, d), (v, e) in zip(a, b, strict=True))


def paths(lanes, rates, remaining):
    # Forecast all continuations, never the actual future.
    if not remaining:
        return (l.pooled(lanes),)
    return tuple(
        x
        for bit in (0, 1)
        for x in paths(l.advance(lanes, rates, bit), rates, remaining - 1)
    )


def utility(book, flow):
    value = 0
    for u, d in flow:
        line = book.raw(Q(u, u + d))
        value += u * line[3] + d * line[7]
    return value


def merge(offers, limit, paths_for, value):
    if limit < 1:
        raise ValueError("empty state budget")
    count = len(offers)
    if count <= limit:
        return list(range(count)), offers
    heap = []
    active = {}

    def add(key, origin, mass, flow):
        gain = value(flow)
        for j, (_, _, future, other) in active.items():
            loss = gain + other - value(plus(flow, future))
            if loss < 0:
                raise ArithmeticError("merge increased best expected value")
            heappush(heap, (loss, j, key))
        active[key] = (origin, mass, flow, gain)

    for i, state in enumerate(offers):
        add(i, [i], state, paths_for(state))
    key = count
    while len(active) > limit:
        _, i, j = heappop(heap)
        if i not in active or j not in active:
            continue
        a, b, c, _ = active.pop(i)
        d, e, f, _ = active.pop(j)
        add(key, a + d, plus(b, e), plus(c, f))
        key += 1
    ids = [-1] * count
    output = []
    for ix, (members, mass, _, _) in enumerate(active.values()):
        output.append(mass)
        for m in members:
            ids[m] = ix
    return ids, output


def make_table(book, rates, steps, limit, lookahead):
    states = [((1, 1),) * len(rates)]
    transitions = []
    for k in range(steps):
        offers = [l.advance(source, rates, bit) for source in states for bit in (0, 1)]
        horizon = steps - k - 1 if lookahead else 0
        ids, states = merge(
            offers,
            limit,
            lambda s, h=horizon: paths(s, rates, h),
            lambda f: utility(book, f),
        )
        transitions.append(tuple(zip(ids[::2], ids[1::2], strict=True)))
        if sum(sum(l.pooled(lane)) for lane in states) != len(rates) * 2 * n.SCALE ** (
            k + 1
        ):
            raise ArithmeticError("lost paths")
    return l.Table(tuple(transitions), tuple(n.posterior(l.pooled(v)) for v in states))


def study():
    book = z.compile_book()
    rates = z.RATES
    law = list(l.population(rates, 8))
    mass = len(rates) * 2 * n.SCALE**8

    def grade(table):
        return {**l.score(table, law, book.evaluate, mass), **table.size()}

    full = grade(l.compile_table(rates, 8, 1, True, False))
    rows = []
    for limit in l.SIZES:
        row = {
            "limit": limit,
            "uniform": grade(l.compile_table(rates, 8, limit, False, True)),
        }
        for key in ("current", "future"):
            new = grade(make_table(book, rates, 8, limit, key == "future"))
            if max(new["active"]) > limit or new["net"] > full["net"]:
                raise ArithmeticError("invalid summary")
            if limit == 256 and new["net"] != full["net"]:
                raise ArithmeticError("lossless check")
            row[key] = new
        rows.append(row)
    return {
        "full": full,
        "rows": rows,
        "common_cost": 8 / 128,
        "ties": "Choose the lowest pair of monotonically assigned identifiers.",
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, default=float))
