"""Minimal fixed-length encodings of source scores for a finite edit set."""

import json
from itertools import combinations, product


def outcomes(values):
    n = len(values)
    signs = tuple(a > 4 for a in values)
    changes = tuple(
        a * k + (4 - k) * b > 16 for a, b in combinations(values, 2) for k in (1, 2, 3)
    )
    return signs + changes + (sum(values) > 4 * n,)


def audit(n):
    vectors = list(product(range(1, 8), repeat=n))
    edits = {v: outcomes(v) for v in vectors}
    classes = [
        len({w[:n] for w in edits.values()}),
        len(set(edits.values())),
        len(edits),
    ]
    bits = [(k - 1).bit_length() for k in classes]
    first = {}
    example = None
    for v, x in edits.items():
        u = first.setdefault(x[:n], v)
        if edits[u] != x and example is None:
            example = (
                u,
                v,
                next(
                    i
                    for i, (a, b) in enumerate(zip(edits[u], x, strict=True))
                    if a != b
                ),
            )
    return {"states": classes, "width": bits, "example": example}


if __name__ == "__main__":
    print(json.dumps({str(n): audit(n) for n in (2, 3)}, sort_keys=True))
