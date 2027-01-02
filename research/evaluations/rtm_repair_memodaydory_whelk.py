"""WHELK. Distinguish the policy's live memory from the data law."""

import json
from collections import Counter
from itertools import combinations, permutations, product
from math import prod

S = (-1, 1)
HISTORIES = tuple(product(S, repeat=2))
PLANS = tuple(product(S, repeat=3))


def monomial(mask, row):
    return prod(v for j, v in enumerate(row) if mask & (1 << j))


COLUMNS = {
    row: [monomial(mask, row) for mask in range(32)] for row in product(S, repeat=5)
}


def choose(terms, x, w):
    def score(a, z, b):
        v = COLUMNS[x, w, a, z, b]
        return sum(c * v[m] for m, c in terms)

    values = {(a, z, b): score(a, z, b) for a, z, b in PLANS}

    def value(plan):
        a, low, high = plan
        return values[a, -1, low] + values[a, 1, high]

    # Equal probability of both replies. Lexicographic tie order a,b(-),b(+).
    winner = max(PLANS, key=lambda t: (value(t), t))
    by_a = {
        a: tuple(max(S, key=lambda b, z=z, a=a: (values[a, z, b], b)) for z in S)
        for a in S
    }
    best = max(S, key=lambda a: (value((a, *by_a[a])), a))
    if winner != (best, *by_a[best]):
        raise ArithmeticError("action mismatch")
    return winner


def width(plans):
    size = []
    for a in S:
        pairs = [p[1:] for p in plans if p[0] == a]
        labels = sorted(set(pairs))
        codes = [labels.index(row) for row in pairs]
        if any(labels[c] != row for c, row in zip(codes, pairs, strict=True)):
            raise ArithmeticError("encoding")
        for left, right in combinations(labels, 2):
            if all(left[i] == right[i] for i in range(2)):
                raise ArithmeticError("indistinguishable labels")
        size.append(len(labels))
    return max(size)


def circuit(terms):
    policies = [choose(terms, x, w) for x, w in HISTORIES]
    states = width(policies)
    return {
        "terms": terms,
        "policy": policies,
        "states": states,
        "bits": (states - 1).bit_length(),
    }


def sweep(big):
    hist = Counter()
    examples = {}
    for a, b in permutations(range(1, 32), 2):
        for s, t in HISTORIES:
            row = circuit(((a, big * s), (b, t)))
            k = row["states"]
            hist[k] += 1
            examples.setdefault(k, row)
    if sum(hist.values()) != 31 * 30 * 4:
        raise ArithmeticError("coverage")
    return {"histogram": dict(hist), "maximum": max(hist), "examples": examples}


if __name__ == "__main__":
    print(
        json.dumps(
            {
                "unequal": sweep(2),
                "tied": sweep(1),
                "histories": HISTORIES,
                "four": circuit(((17, 1), (25, -1), (18, 1), (26, 1))),
                "note": "Ordered signed terms, not probabilities or counts of independent tasks.",
            },
            sort_keys=True,
        )
    )
