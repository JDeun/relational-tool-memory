"""PIKA. Identify the copying mixtures that match all three-report laws."""

import json
from collections import Counter
from fractions import Fraction as Q
from itertools import combinations, product
from math import prod

WEAK = Q(1, 8), Q(7, 8)
STRONG = WEAK[::-1]
NAMES = "XYZW"


def partitions(n):
    """Restricted growth strings label sources by order of first appearance."""
    if not 1 <= n <= len(NAMES):
        raise ValueError("need one to four reports")
    rows = [""]
    for _ in range(n):
        rows = [p + str(j) for p in rows for j in range(len(set(p)) + 1)]
    return tuple(rows)


def moment(partition, indices, r, b):
    """Only errors with odd multiplicity survive in a product of signs."""
    counts = Counter(partition[i] for i in indices)
    return Q(r) ** (len(indices) % 2) * Q(b) ** sum(c % 2 for c in counts.values())


def law(partition, r, b):
    """Expand the indicator product prod_i (1 + x_i X_i)/2."""
    n = len(partition)
    moments = {
        idx: moment(partition, idx, r, b)
        for k in range(n + 1)
        for idx in combinations(range(n), k)
    }
    probabilities = {
        x: sum(mu * prod(x[i] for i in idx) for idx, mu in moments.items()) / 2**n
        for x in product((-1, 1), repeat=n)
    }
    if min(probabilities.values()) < 0 or sum(probabilities.values()) != 1:
        raise ArithmeticError("invalid law")
    return probabilities


def marginal(probabilities, indices):
    out = dict.fromkeys(product((-1, 1), repeat=len(indices)), Q(0))
    for x, p in probabilities.items():
        out[tuple(x[i] for i in indices)] += p
    return out


def tv(left, right):
    if left.keys() != right.keys():
        raise ValueError("different supports")
    return sum(abs(p - right[x]) for x, p in left.items()) / 2


def label(indices):
    return "".join(NAMES[i] for i in indices)


def certificate(partition, r, b):
    """For every pair ij in triple ijk, form E[XYZ]/E[X] - E[XY].

    With fixed nonzero E[X] these gaps are affine in the mixing law. They
    vanish for three independent sources and for one common source. With
    exactly two sources, the two cross-source pairs have gap 1-b^2 each.
    A partition with a repeated source and any other source contains such
    a triple. Thus a zero sum forces support on the two extreme partitions.
    """
    mean = Q(r) * b
    if not mean or abs(b) >= 1:
        raise ValueError("need a nonzero mean and a noisy reference")
    gaps = {}
    for triple in combinations(range(len(partition)), 3):
        scaled = moment(partition, triple, r, b) / mean
        two_sources = len({partition[i] for i in triple}) == 2
        for pair in combinations(triple, 2):
            gap = scaled - moment(partition, pair, r, b)
            i, j = pair
            expected = 1 - b**2 if two_sources and partition[i] != partition[j] else 0
            if gap != expected or gap < 0:
                raise ArithmeticError("gap identity failed")
            gaps[label(triple) + "/" + label(pair)] = gap
    return {"gaps": gaps, "sum": sum(gaps.values(), Q(0))}


def evaluate():
    parts = partitions(4)
    shared, independent = "0000", "0123"
    if len(set(parts)) != 15 or len(parts) != 15:
        raise ArithmeticError("partition enumeration failed")
    target = law(independent, *WEAK)
    if WEAK[0] * WEAK[1] != STRONG[0] * STRONG[1]:
        raise ArithmeticError("single-report means differ")
    if certificate(independent, *WEAK)["sum"]:
        raise ArithmeticError("target must have zero gap")
    certs = {p: certificate(p, *STRONG) for p in parts}
    support = [p for p in parts if not certs[p]["sum"]]
    if support != [shared, independent]:
        raise ArithmeticError("unexpected zero-gap partitions")

    # The pair means at the endpoints are distinct. One pair fixes the
    # weight uniquely, and every other subset is checked below.
    c, d = WEAK[1] ** 2, STRONG[1] ** 2
    q = (c - d) / (1 - d)
    if not 0 < q < 1:
        raise ArithmeticError("no interior mixture")
    weights = {shared: q, independent: 1 - q}
    laws = {p: law(p, *STRONG) for p in parts}
    mixture = {x: sum(w * laws[p][x] for p, w in weights.items()) for x in target}
    subsets = {}
    for n in range(1, 5):
        for idx in combinations(range(4), n):
            left, right = marginal(target, idx), marginal(mixture, idx)
            distance = tv(left, right)
            delta = sum(prod(x) * (right[x] - left[x]) for x in left)
            expected = q * (1 - q) * (1 - d) ** 2 if n == 4 else Q(0)
            if delta != expected or distance != expected / 2:
                raise ArithmeticError("moment or variation identity failed")
            subsets[label(idx)] = {
                "weak": list(left.values()),
                "mixture": list(right.values()),
                "equal": left == right,
                "tv": distance,
                "moment_difference": delta,
                "partition_tv": {
                    p: tv(left, marginal(row, idx)) for p, row in laws.items()
                },
            }
    return {
        "parameters": {"weak": WEAK, "strong": STRONG},
        "order": {str(n): list(product((-1, 1), repeat=n)) for n in range(1, 5)},
        "certificates": certs,
        "zero_gap_support": support,
        "weights": weights,
        "subsets": subsets,
    }


if __name__ == "__main__":
    print(json.dumps(evaluate(), default=str, separators=(",", ":"), sort_keys=True))
