"""BONITO. Exact state for a final three-sign query and for one later update.

Coordinate i is aligned by multiplying the new sign by the first query sign
and the committed first answer. An all-zero triple has no supported answer
and is excluded. Ties in the aligned dot product return a positive answer.
"""

import json
from collections import Counter
from itertools import combinations, product
from math import gcd

QUERIES = tuple(product((-1, 1), repeat=3))
LIMIT = 12


def align(first, answer, query):
    return tuple(a * b * answer for a, b in zip(first, query, strict=True))


def direct(mass, query):
    return 1 if sum(m * x for m, x in zip(mass, query, strict=True)) >= 0 else -1


def classify(mass):
    if len(mass) != 3 or min(mass) < 0 or max(mass) == 0:
        raise ValueError("three nonnegative masses with positive total required")
    largest = max(mass)
    gap = 2 * largest - sum(mass)
    if gap < 0:
        return ("majority",)
    indices = tuple(i for i, m in enumerate(mass) if m == largest)
    if gap > 0:
        return ("coordinate", *indices)
    if len(indices) == 2:
        return ("either", *indices)
    return ("boundary", *indices)


def decision(rule, x):
    if rule[0] == "majority":
        return 1 if sum(x) > 0 else -1
    if rule[0] == "coordinate":
        return x[rule[1]]
    if rule[0] == "either":
        return max(x[rule[1]], x[rule[2]])
    if rule[0] == "boundary":
        # A singleton on the largest axis ties its two opponents. The same
        # tie also occurs with all signs reversed. Both answers are positive.
        return 1 if x[rule[1]] == 1 or sum(x) > 0 else -1
    raise ValueError("unknown final decision")


def halve(mass, index):
    """Integer representative of the updated ray after halving one mass."""
    if index not in range(3):
        raise ValueError("unknown axis")
    return tuple(v if i == index else 2 * v for i, v in enumerate(mass))


def table(mass):
    rule = classify(mass)
    exact = tuple(direct(mass, q) for q in QUERIES)
    compact = tuple(decision(rule, q) for q in QUERIES)
    if exact != compact:
        raise ArithmeticError("classification mismatch")
    return exact


def signature(mass):
    return (table(mass), *(table(halve(mass, i)) for i in range(3)))


def capacity(items):
    count = len(set(items))
    return {"states": count, "bits": (count - 1).bit_length()}


def unaligned(rows):
    """Recompile if the alignment itself will no longer be available."""
    ids = {q: i for i, q in enumerate(QUERIES)}
    return {
        tuple(row[ids[align(first, 1, q)]] for q in QUERIES)
        for row in rows
        for first in QUERIES
    }


def summarize(signatures):
    initial = {sig[0] for sig in signatures}
    return {
        "aligned": capacity(initial),
        "without_alignment": capacity(unaligned(initial)),
        "one_update": capacity(sig[1:] for sig in signatures),
        "zero_or_one_update": capacity(signatures),
        "refined_initial_tables": sum(
            sum(sig[0] == row for sig in signatures) > 1 for row in initial
        ),
    }


def grid(start, limit):
    rows = set()
    counts = Counter()
    representatives = {}
    for mass in product(range(start, limit + 1), repeat=3):
        if not any(mass):
            continue
        sig = signature(mass)
        rows.add(sig)
        kind = classify(mass)
        counts[kind[0]] += 1
        if kind in representatives and representatives[kind] != sig[0]:
            raise ArithmeticError("same label gave two tables")
        representatives[kind] = sig[0]
    if len(set(representatives.values())) != len(representatives):
        raise ArithmeticError("distinct labels needlessly separated")
    return rows, {
        "triples": sum(counts.values()),
        "categories": dict(counts),
        "capacity": summarize(rows),
    }


def ray(a, b):
    """Primitive nonnegative direction at two homogeneous boundaries."""
    v = tuple(a[i - 2] * b[i - 1] - a[i - 1] * b[i - 2] for i in range(3))
    if max(v) <= 0:
        v = tuple(-x for x in v)
    if min(v) < 0 or not any(v):
        return None
    divisor = gcd(*v)
    return tuple(x // divisor for x in v)


def representatives():
    # After normalizing total mass to one, each plane cuts the triangle in
    # a line. Include the triangle's edges to retain lower-dimensional faces.
    planes = {tuple(int(i == j) for i in range(3)) for j in range(3)}
    for axis in range(3):
        normal = tuple(1 if i == axis else -1 for i in range(3))
        planes.add(normal)
        planes.update(halve(normal, j) for j in range(3))
    vertices = {
        v for a, b in combinations(sorted(planes), 2) if (v := ray(a, b)) is not None
    }
    samples = {
        tuple(map(sum, zip(*vs, strict=True)))
        for n in (1, 2, 3)
        for vs in combinations(sorted(vertices), n)
    }
    return samples, {
        "planes": len(planes),
        "vertices": len(vertices),
        "samples": len(samples),
    }


def continuous(samples, positive):
    # This pass uses comparisons of signed linear forms, independently of
    # the maximum-coordinate rule used for grid compression.
    def brute(m):
        return tuple(direct(m, q) for q in QUERIES)

    return {
        (brute(m), *(brute(halve(m, i)) for i in range(3)))
        for m in samples
        if not positive or min(m) > 0
    }


def witness():
    left, right = (1, 1, 1), (3, 3, 5)
    question = (-1, -1, 1)
    if table(left) != table(right):
        raise ArithmeticError("witness has different initial tables")
    after = tuple(direct(halve(row, 0), question) for row in (left, right))
    if after != (-1, 1):
        raise ArithmeticError("update witness failed")
    new_table = table((1, 1, 0))
    if new_table in {
        table(v)
        for v in (
            (1, 1, 1),
            (3, 1, 1),
            (1, 3, 1),
            (1, 1, 3),
            (2, 1, 1),
            (1, 2, 1),
            (1, 1, 2),
        )
    }:
        raise ArithmeticError("zero mass should introduce another table")
    return {
        "masses": [left, right],
        "initial_table": table(left),
        "halved_index": 0,
        "query": question,
        "answers_after": after,
        "zero_example": [1, 1, 0],
        "zero_table": new_table,
    }


def analyze():
    samples, coverage = representatives()
    result = {}
    for positive, name in ((True, "positive"), (False, "nonnegative")):
        discrete, stats = grid(int(positive), LIMIT)
        real = continuous(samples, positive)
        if not discrete <= real or {s[0] for s in discrete} != {s[0] for s in real}:
            raise ArithmeticError("incomplete arrangement")
        result[name] = {
            "grid": stats,
            "real": summarize(real),
            "optional_signatures_missing_from_grid": len(real - discrete),
        }
    return {
        "results": result,
        "queries": QUERIES,
        "limit": LIMIT,
        "arrangement": coverage,
        "counterexamples": witness(),
        "storage_examples": {
            "explicit_final_table_bits": len(QUERIES),
            "first_query_plus_answer_bits": 4,
            "folded_orientation_bits": 3,
            "six_raw_events_bits": 6 * (3 + 2),
            "six_events_with_product_only_bits": 6 * (3 + 1),
            "scope": "Illustrative fixed fields for three ordered AMBERJACK pairs. Each event has three sensor signs, an action and a feedback sign. Replacing action and feedback by their product loses the individual fields. Counts exclude IDs, links, inspection receipts and provenance, and are not lower bounds for general corrections.",
        },
        "proof": {
            "alignment": "The consistent hypothesis on coordinate i has polarity first_answer * first_query_i. Multiply by the new query_i before summing. A zero sum means +1.",
            "positive": "A strict majority of mass fixes one coordinate. When each coordinate is strictly below half, any two equal signs win. A single coordinate exactly at half wins with one ally, and both opposite singleton patterns tie to +1. This gives three coordinate, one majority and three boundary tables. Different tables disagree on a future query and cannot share a deterministic state. An index into them suffices.",
            "zeros": "One nonzero coordinate or unequal positive weights on two coordinates are strict dominance. Equal positive weights and one zero give the OR of the supported signs. Each missing coordinate gives one additional table.",
            "continuation": "One_update stores all three possible successor tables. Zero_or_one_update must also support no update. With a known update before compression, rescale first. The counterexample uses strict final decisions.",
            "coverage": "Normalize by total mass. The three simplex edges and the linear equality boundaries before and after each possible update cut a triangle into relatively open faces. Every closed face of dimension k has k+1 affinely independent vertices. Summing their positive rays and normalizing gives an interior point relative to that face. Singletons, pairs and triples therefore cover every possible sign pattern including ties.",
            "scope": "Bits count exact fixed-length answer states for every possible final query. The aligned count assumes the first answer and query remain available, or that the input arrives pre-aligned. Without_alignment compiles their joint orientation into the table. Neither state reconstructs the underlying event ledger, purchases or provenance needed for arbitrary later corrections.",
        },
    }


if __name__ == "__main__":
    print(json.dumps(analyze(), sort_keys=True, allow_nan=False, separators=(",", ":")))
