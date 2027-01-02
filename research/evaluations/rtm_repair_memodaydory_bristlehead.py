"""BRISTLEHEAD. Decision and probability summaries with late channel selection."""

import json
from collections import defaultdict
from fractions import Fraction as Q
from itertools import product
from math import prod

SIGNS = (-1, 1)
PRIOR = {1: 3, -1: 3, 0: 2}
DENOM = 64 * 16**10
STATES = tuple(product(SIGNS, SIGNS, SIGNS, PRIOR))


def label(x):
    return "".join("+" if v == 1 else "-" for v in x)


def weights(record, views, a, b):
    """Integers over DENOM. The two channel strengths are supplied in quarters."""
    x0, x1, t0, t1, t2, j = record
    v0, v1, w0, w1 = views
    joint = [0, 0]
    for left, right, r, c in STATES:
        primary = (8 + 2 * a * left * x0) * (8 + 2 * a * right * x1)
        route = prod(8 + 4 * r * t for t in (t0, t1, t2))
        control = 8 + 3 * c * j
        if c == 1:
            extra = 64 * (8 + 2 * b * right * v0) * (8 + 2 * b * left * v1)
        elif c == -1:
            extra = 64 * (8 - 2 * b * right * w0) * (8 - 2 * b * left * w1)
        else:
            extra = 8**4
        chosen = left if r < 0 else right
        joint[chosen > 0] += PRIOR[c] * primary * route * control * extra
    return tuple(joint)


def partition(rows):
    """All corrections are available. Distinct rows need different state IDs."""
    cells = defaultdict(list)
    for raw, answers in rows.items():
        cells[answers].append(raw)
    classes = sorted(sorted(cell) for cell in cells.values())
    count = len(classes)
    bits = (count - 1).bit_length()
    return {"classes": classes, "count": count, "bits": bits, "under_four": bits < 4}


def summaries(table):
    binary = partition(
        {k: tuple(p >= Q(1, 2) for p in row) for k, row in table.items()}
    )
    exact = partition(table)
    assert binary["count"] <= exact["count"]
    return {"binary": binary, "posterior": exact}


def combine(tables):
    """Keys of the new partition are all channel-response rows concatenated."""
    first = next(iter(tables.values()))
    return {v: tuple(p for k in sorted(tables) for p in tables[k][v]) for v in first}


def evaluate(a, b):
    table = {}
    mass = hits = ties = 0
    for view in product(SIGNS, repeat=4):
        answers = []
        for record in product(SIGNS, repeat=6):
            neg, pos = weights(record, view, a, b)
            mass += neg + pos
            hits += max(neg, pos)
            ties += int(neg == pos)
            answers.append(Q(pos, neg + pos))
        table[label(view)] = tuple(answers)
    assert mass == DENOM
    return {
        "a": str(Q(a, 4)),
        "b": str(Q(b, 4)),
        "full_accuracy": str(Q(hits, mass)),
        "ties": ties,
        **summaries(table),
    }, table


def study():
    rows = {}
    tables = {}
    for a, b in product(range(1, 4), repeat=2):
        key = f"{a}{b}"
        rows[key], tables[key] = evaluate(a, b)
    common = summaries(combine(tables))
    for metric in common:
        assert all(
            row[metric]["count"] <= common[metric]["count"] for row in rows.values()
        )
    return {"rows": rows, "common": common, "view_order": ["V0", "V1", "W0", "W1"]}


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, default=str, separators=(",", ":")))
