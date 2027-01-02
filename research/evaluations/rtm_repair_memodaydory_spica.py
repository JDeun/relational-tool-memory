"""SPICA. Exact small memories closed under arbitrary indexed corrections."""

import json
from fractions import Fraction as Q
from itertools import combinations

import rtm_repair_memodaydory_libration as l
from rtm_repair_memodaydory_libration import n, z

WIDTHS = (0, 1, 2, 3, 7, 8)


def count(nbits, k):
    # Number of unordered subspaces is the ratio of ordered basis counts.
    a = b = 1
    for i in range(k):
        a *= 2**nbits - 2**i
        b *= 2**k - 2**i
    return a // b


def summaries(nbits, k):
    """One reduced row basis per partition. Pivot columns read from the right."""
    if not 0 <= k <= nbits:
        raise ValueError("invalid width")
    for pivots in combinations(range(nbits), k):
        free = [
            (i, 1 << j)
            for i, p in enumerate(pivots)
            for j in range(p + 1, nbits)
            if j not in pivots
        ]
        for pattern in range(1 << len(free)):
            rows = [1 << p for p in pivots]
            for j, (r, v) in enumerate(free):
                if pattern >> j & 1:
                    rows[r] |= v
            yield tuple(rows)


def encode(x, rows):
    return sum(((x & mask).bit_count() % 2) << j for j, mask in enumerate(rows))


def codes(rows, nbits):
    # Build the code of every word by appending one coordinate at a time.
    out = [0]
    for j in range(nbits):
        inc = encode(1 << j, rows)
        out.extend([c ^ inc for c in out])
    return out


def check(rows, nbits):
    ids = codes(rows, nbits)
    for x, target in enumerate(ids):
        if encode(x, rows) != target:
            raise ArithmeticError("wrong readout")
        for j in range(nbits):
            d = encode(1 << j, rows)
            y = x ^ (1 << j)
            old = ids[y]
            fixed = old ^ d
            undo = fixed ^ d
            redo = undo ^ d
            if (fixed, undo, redo) != (target, old, target):
                raise ArithmeticError("revision")
    return len(ids) * nbits


def group(law, rows, nbits):
    a = [0] * (1 << len(rows))
    b = a.copy()
    for cell, (u, d) in zip(codes(rows, nbits), law, strict=True):
        a[cell] += u
        b[cell] += d
    return list(zip(a, b, strict=True))


def scorer(book):
    # Keep all boundary comparisons exact, including isolated ties.
    cuts = [(x.numerator, x.denominator) for x in book.points]

    def value(u, d):
        low = 0
        high = len(cuts)
        while low < high:
            mid = (low + high) // 2
            a, b = cuts[mid]
            if a * (u + d) < u * b:
                low = mid + 1
            else:
                high = mid
        a, b = cuts[low]
        line = book.here[low] if a * (u + d) == u * b else book.after[low - 1]
        return line[3] * u + line[7] * d

    return value


def evaluate(law, rows, nbits, book):
    mass = sum(map(sum, law))
    acc = 0
    totals = [Q(0)] * 4
    for u, d in group(law, rows, nbits):
        acc += max(u, d)
        for i, t in enumerate(book.evaluate(Q(u, u + d))):
            totals[i] += t * (u + d)
    return {
        "masks": [format(m, f"0{nbits}b") for m in rows],
        "accuracy": Q(acc, mass),
        **{k: t / mass for k, t in zip(z.FIELDS, totals, strict=True)},
    }


def optimum(law, nbits, k, book):
    value = scorer(book)
    best = {}
    ties = {}
    tested = 0
    for rows in summaries(nbits, k):
        tested += 1
        net = sum(value(u, d) for u, d in group(law, rows, nbits))
        keys = ["all"]
        if all(m.bit_count() == 1 for m in rows):
            keys.append("subset")
            if rows == tuple(1 << j for j in range(k)):
                keys.append("latest")
        for key in keys:
            if key not in best or best[key][0] < net:
                best[key] = (net, rows)
                ties[key] = 1
            elif best[key][0] == net:
                ties[key] += 1
    if tested != count(nbits, k):
        raise ArithmeticError("partition count")
    out = {"bits": k, "tested": tested}
    for key, (value_int, rows) in best.items():
        t = evaluate(law, rows, nbits, book)
        if t["net"] != Q(value_int, 128 * sum(map(sum, law)) * book.mass):
            raise ArithmeticError("payoff mismatch")
        out[key] = {**t, "ties": ties[key], "revisions": check(rows, nbits)}
    return out


def study():
    book = z.compile_book()
    law = [(u, d) for _, u, d in l.population(z.RATES, 8)]
    if sum(map(sum, law)) != len(z.RATES) * 2 * n.SCALE**8:
        raise ArithmeticError("mass")
    rows = [optimum(law, 8, k, book) for k in WIDTHS]
    return {
        "common_cost": 8 / 128,
        "rows": rows,
        "order": "Oldest on the left. First maximizing reduced basis in pivot then pattern order.",
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, default=float))
