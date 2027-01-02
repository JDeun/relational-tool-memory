"""ANTARES. Score every reversible partition at intermediate widths."""

import json
from fractions import Fraction as Q
from math import comb

import rtm_repair_memodaydory_spica as sp
from rtm_repair_memodaydory_spica import l, n, z


def backwards(x, d):
    return int(format(x, f"0{d}b")[::-1], 2)


def signed_totals(values):
    # A signed count for each possible selection of input positions.
    out = list(values)
    width = 1
    while width < len(out):
        for i in range(0, len(out), 2 * width):
            for j in range(i, i + width):
                a, b = out[j], out[j + width]
                out[j] = a + b
                out[j + width] = a - b
        width *= 2
    return out


def pool(totals, rows):
    indices = [0]
    for mask in rows:
        indices.extend([k ^ mask for k in indices])
    # The common factor 2**len(rows) cancels for policy selection.
    return signed_totals([totals[k] for k in indices])


def folded(law, rows):
    u, d = zip(*law, strict=True)
    a = pool(signed_totals(u), rows)
    b = pool(signed_totals(d), rows)
    return [(x >> len(rows), y >> len(rows)) for x, y in zip(a, b, strict=True)]


def design(k, width):
    # Reverse the column order used by SPICA.
    for rows in sp.summaries(width, k):
        yield tuple(backwards(r, width) for r in rows)


def price(book):
    bounds = [(q.numerator, q.denominator) for q in book.points]

    def one(u, d):
        lo, hi = 0, len(bounds) - 1
        total = u + d
        while lo < hi:
            mid = (lo + hi + 1) // 2
            x, y = bounds[mid]
            if total * x <= u * y:
                lo = mid
            else:
                hi = mid - 1
        x, y = bounds[lo]
        row = book.here[lo] if total * x == u * y else book.after[lo]
        return u * row[3] + d * row[7]

    return one


def score(k, law, book):
    nbits = 8
    totals = tuple(map(signed_totals, zip(*law, strict=True)))
    pay = price(book)
    records = {}
    ties = {}
    tested = 0
    raw_sets = 0
    for rows in design(k, nbits):
        tested += 1
        up = pool(totals[0], rows)
        down = pool(totals[1], rows)
        points = sum(pay(a, b) for a, b in zip(up, down, strict=True))
        keys = ["all"]
        if all(r.bit_count() == 1 for r in rows):
            raw_sets += 1
            keys.append("subset")
            if sum(rows) == (1 << k) - 1:
                keys.append("latest")
        for key in keys:
            if key not in records or records[key][0] < points:
                records[key] = (points, rows)
                ties[key] = 1
            elif records[key][0] == points:
                ties[key] += 1
    if tested != sp.count(nbits, k) or raw_sets != comb(nbits, k):
        raise ArithmeticError("partition count")
    out = {"bits": k, "tested": tested}
    for key, (points, rows) in records.items():
        values = sp.evaluate(law, rows, nbits, book)
        if values["net"] != Q(points, 128 * sum(map(sum, law)) * book.mass * (1 << k)):
            raise ArithmeticError("value")
        if folded(law, rows) != sp.group(law, rows, nbits):
            raise ArithmeticError("aggregation")
        out[key] = {**values, "ties": ties[key], "revisions": sp.check(rows, nbits)}
    return out


def population():
    rows = []
    for t, states, _, _ in n.prefixes(z.RATES, 8):
        if t == 8:
            rows.append(tuple(map(sum, zip(*states.values(), strict=True))))
    if rows != [(u, d) for _, u, d in l.population(z.RATES, 8)]:
        raise ArithmeticError("joint masses")
    return rows


def study():
    law = population()
    book = z.compile_book()
    return {"rows": [score(k, law, book) for k in (3, 4, 5, 6)], "common_cost": 8 / 128}


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, default=float))
