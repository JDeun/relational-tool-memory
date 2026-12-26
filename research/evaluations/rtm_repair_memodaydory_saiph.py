"""SAIPH. Estimate the strength of memory from earlier unlabeled histories."""

import json
from fractions import Fraction as Q
from itertools import product
from math import fsum

import rtm_repair_memodaydory_libration as l
from rtm_repair_memodaydory_libration import z

SQUARES = (0, 1, 4, 9, 16)
WORDS = tuple(product((0, 1), repeat=3))
TOTAL = 32 * 50**3


def moments(word, x, y):
    # t=x/y. Return U and D masses for now and next, scaled by 2*y*50**3.
    a, b, c = (43 if bit else 7 for bit in word)
    u, v, w = (6 if bit else -6 for bit in word)
    total = b * (y * a * c + x * u * w)
    now = b * (y * a * w + x * u * c)
    nxt = x * v * (a * c + u * w)
    return ((total + now, total - now), (total + nxt, total - nxt))


def verify():
    for i in range(5):
        result = [moments(bits, i * i, 16) for bits in WORDS]
        for h in (0, 1):
            assert sum(sum(row[h]) for row in result) == TOTAL
        prob = sum(
            sum(row[0])
            for bits, row in zip(WORDS, result, strict=True)
            if not bits[0] and not bits[2]
        )
        if Q(prob, TOTAL) != Q(49 * 16 + 36 * i * i, 40000):
            raise ArithmeticError("archive probability")

        def events(k):
            return [
                (u, d, ((8 - k) * u + k * d) // 8, (k * u + (8 - k) * d) // 8)
                for _, u, d in l.population((Q(k, 8),), 3)
            ]

        for left, right, model in zip(
            events(4 - i), events(4 + i), result, strict=True
        ):
            for val, a, b in zip((*model[0], *model[1]), left, right, strict=True):
                if val * 4 * 800**3 != (a + b) * TOTAL:
                    raise ArithmeticError("direct mismatch")


def likelihood(n):
    # Marginals of the count under all five priors, with a common denominator.
    p = tuple(49 * 16 + 36 * k for k in SQUARES)
    weights = [(40000 - x) ** n for x in p]
    for j in range(n + 1):
        yield j, weights
        weights = [
            a * (n - j) * b // ((j + 1) * (40000 - b))
            for a, b in zip(weights, p, strict=True)
        ]


def prior(weights):
    return sum(k * w for k, w in zip(SQUARES, weights, strict=True)), 16 * sum(weights)


def inverse(j, n):
    if not n:
        return 1, 2
    return max(0, min(36 * n, 2500 * j - 49 * n)), 36 * n


def lookup(book, up, down):
    # Exact comparisons without reducing very large count likelihoods.
    lo, hi = 0, len(book.points) - 1
    while lo < hi:
        mid = (lo + hi + 1) // 2
        t = book.points[mid]
        if t.numerator * (up + down) <= t.denominator * up:
            lo = mid
        else:
            hi = mid - 1
    t = book.points[lo]
    return (
        book.here[lo]
        if t.numerator * (up + down) == t.denominator * up
        else book.after[lo]
    )


def policy(book, x, y):
    return [
        [(u >= d, lookup(book, u, d)) for u, d in moments(bits, x, y)] for bits in WORDS
    ]


def evaluate(book, rule, k, h):
    hits = acc = net = 0
    for bits, row in zip(WORDS, rule, strict=True):
        u, d = moments(bits, k, 16)[h]
        favor, v = row[h]
        hits += u * v[0] + d * v[4]
        acc += u if favor else d
        net += u * v[3] + d * v[7]
    scale = TOTAL * 128 * book.mass
    return acc / TOTAL, hits / scale, net / scale


def study():
    verify()
    book = z.compile_book()
    result = []
    for n in (0, 32, 256, 2048):
        den = 40000**n
        sums = [0] * 5
        scores = {}
        for j, weights in likelihood(n):
            rules = {
                "posterior": policy(book, *prior(weights)),
                "inverse": policy(book, *inverse(j, n)),
            }
            for i, (w, k) in enumerate(zip(weights, SQUARES, strict=True)):
                sums[i] += w
                for key, rule in rules.items():
                    for h in (0, 1):
                        values = evaluate(book, rule, k, h)
                        scores.setdefault((k, h, key), []).append(
                            tuple(q * (w / den) for q in values)
                        )
        if sums != [den] * 5:
            raise ArithmeticError("mass")
        for k, h in product(SQUARES, (0, 1)):
            methods = {
                key: evaluate(book, policy(book, t, 16), k, h)
                for key, t in (("known", k), ("reset", 0), ("fixed", 9))
            }
            for key in ("posterior", "inverse"):
                methods[key] = tuple(map(fsum, zip(*scores[k, h, key], strict=True)))
            if max(v[2] for v in methods.values()) > methods["known"][2] + 1e-12:
                raise ArithmeticError("upper bound")
            result.append(
                {
                    "n": n,
                    "t": str(Q(k, 16)),
                    "horizon": ("now", "next")[h],
                    "methods": {
                        key: {
                            "accuracy": a,
                            "H": b,
                            "net": c,
                            "gap": methods["known"][2] - c,
                        }
                        for key, (a, b, c) in methods.items()
                    },
                }
            )
    return {
        "rows": result,
        "common_cost": 8 / 128,
        "new_archive_cost_per_history": 8 / 128,
        "empty_inverse": 0.5,
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
