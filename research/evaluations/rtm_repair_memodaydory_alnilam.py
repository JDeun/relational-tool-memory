"""ALNILAM. Optimize a common reversible state across two forecast horizons."""

import json
from fractions import Fraction as Q

import rtm_repair_memodaydory_spica as sp
from rtm_repair_memodaydory_antares import pool, price, signed_totals
from rtm_repair_memodaydory_spica import l, z

OLD = (1, 68, 80)
HORIZONS = ("now", "next")


def population():
    def single(rate):
        law = list(l.population((Q(rate, 8),), 8))
        return [
            (8 * u, 8 * d, (8 - rate) * u + rate * d, (8 - rate) * d + rate * u)
            for _, u, d in law
        ]

    joint = [
        tuple(x + y for x, y in zip(a, b, strict=True))
        for a, b in zip(single(1), single(7), strict=True)
    ]
    return [[row[j : j + 2] for row in joint] for j in (0, 2)]


def value(rows, logs, score):
    total = []
    for u, d in logs:
        a, b = pool(u, rows), pool(d, rows)
        total.append(sum(score(x, y) for x, y in zip(a, b, strict=True)))
    return tuple(total)


def select(pairs):
    top = [max(v[j] for v in pairs.values()) for j in range(2)]

    def gap(r):
        return max(t - y for t, y in zip(top, pairs[r], strict=True))

    return {
        "now": max(pairs, key=lambda r: pairs[r][0]),
        "next": max(pairs, key=lambda r: pairs[r][1]),
        "average": max(pairs, key=lambda r: sum(pairs[r])),
        "robust": min(pairs, key=gap),
    }


def study():
    book = z.compile_book()
    score = price(book)
    laws = population()
    logs = [tuple(map(signed_totals, zip(*law, strict=True))) for law in laws]
    records = {r: value(r, logs, score) for r in sp.summaries(8, 3)}
    subset = {r: v for r, v in records.items() if all(x.bit_count() == 1 for x in r)}
    if len(records) != sp.count(8, 3) or len(subset) != 56:
        raise ArithmeticError("coverage")
    pick = select(records)
    picks = {
        **pick,
        **{"subset_" + k: v for k, v in select(subset).items()},
        "prior": OLD,
    }
    out = []
    for k, rows in picks.items():
        sp.check(rows, 8)
        detail = {}
        for j, law in enumerate(laws):
            r = sp.evaluate(law, rows, 8, book)
            den = 8 * 128 * sum(map(sum, law)) * book.mass
            if r["net"] != Q(records[rows][j], den):
                raise ArithmeticError("direct replay")
            name = HORIZONS[j]
            detail[name] = {**r, "gap": Q(records[pick[name]][j], den) - r["net"]}
        out.append(
            {
                "policy": k,
                **detail,
                "worst": max(rec["gap"] for rec in detail.values()),
                "mean": sum(rec["net"] for rec in detail.values()) / 2,
            }
        )
    return {
        "partitions": len(records),
        "subset": len(subset),
        "rows": out,
        "common": 8 / 128,
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, default=float))
