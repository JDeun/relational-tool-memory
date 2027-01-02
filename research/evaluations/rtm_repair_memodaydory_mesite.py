"""MESITE. Minimal binary summaries of four projections for record corrections."""

import json
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import combinations, product
from math import prod

SIGNS = (-1, 1)
C_PRIOR = {1: 2, -1: 1, 0: 1}
RECORD = ("X0", "X1", "t0", "t1", "t2", "J")
VIEWS = ("V0", "V1", "W0", "W1")
STATES = tuple(product(SIGNS, SIGNS, SIGNS, C_PRIOR))
DENOM = 32 ** (1 + len(RECORD) + len(VIEWS))


def signals(state):
    """Expected signs in units of rho. Null observations retain fair noise."""
    left, right, route, c = state
    keep = int(c == 1)
    flip = int(c == -1)
    return (
        left,
        right,
        route,
        route,
        route,
        c,
        keep * right,
        keep * left,
        -flip * right,
        -flip * left,
    )


def weights(observations):
    """Joint integer weights (answer -, answer +) on a common denominator."""
    answer = [0, 0]
    for state in STATES:
        left, right, route, c = state
        target = right if route == 1 else left
        answer[target == 1] += C_PRIOR[c] * prod(
            16 + 9 * x * mu for x, mu in zip(observations, signals(state), strict=True)
        )
    return tuple(answer)


def label(signs):
    return "".join("+" if x == 1 else "-" for x in signs)


def classify(table, columns):
    """A summary code identifies a response row restricted to these columns."""
    groups = defaultdict(list)
    for raw, row in table.items():
        groups["".join(row[k] for k in columns)].append(raw)
    # Distinct signatures have a separating correction. The class index
    # also suffices, via lookup at the corrected record.
    classes = [
        {"pattern": key, "views": members} for key, members in sorted(groups.items())
    ]
    return {
        "classes": classes,
        "count": len(classes),
        "bits": (len(classes) - 1).bit_length(),
    }


def conditional(table, records, mutable):
    """Both encoder and decoder know the immutable record coordinates."""
    subsets = defaultdict(list)
    known = [i for i in range(len(RECORD)) if i not in mutable]
    for k, x in enumerate(records):
        subsets[label(x[i] for i in known)].append(k)
    rows = {
        key: {"columns": cols, **classify(table, cols)} for key, cols in subsets.items()
    }
    worst = max(rows, key=lambda k: rows[k]["count"])
    count = rows[worst]["count"]
    bits = rows[worst]["bits"]
    return {
        "known": [RECORD[j] for j in known],
        "worst_known": worst,
        "max_classes": count,
        "bits": bits,
        "under_four": bits < 4,
        "cases": rows,
    }


def separating(classes):
    """One column witnessing inequality for every pair of distinct classes."""
    proof = []
    for a, b in combinations(classes, 2):
        p, q = a["pattern"], b["pattern"]
        j = next(k for k in range(len(p)) if p[k] != q[k])
        proof.append([a["views"][0], b["views"][0], j])
    return proof


def one_change(table, records):
    """Same current answer, different answers after changing one field."""
    index = {x: i for i, x in enumerate(records)}
    examples = {}
    for j, field in enumerate(RECORD):
        for i, x in enumerate(records):
            corrected = x[:j] + (-x[j],) + x[j + 1 :]
            if corrected not in index:
                continue
            k = index[corrected]
            pair = next(
                (
                    (a, b)
                    for a, b in combinations(table, 2)
                    if table[a][i] == table[b][i] and table[a][k] != table[b][k]
                ),
                None,
            )
            if pair:
                examples[field] = {
                    "views": pair,
                    "before": label(x),
                    "after": label(corrected),
                    "original": table[pair[0]][i],
                    "revised": [table[a][k] for a in pair],
                }
                break
    return examples


def study():
    records = tuple(product(SIGNS, repeat=len(RECORD)))
    table = {}
    hits = mass = ties = 0
    for views in product(SIGNS, repeat=len(VIEWS)):
        bits = []
        for x in records:
            neg, pos = weights(x + views)
            hits += max(neg, pos)
            mass += neg + pos
            ties += int(neg == pos)
            bits.append("1" if pos >= neg else "0")
        table[label(views)] = "".join(bits)
    assert mass == DENOM and len(table) == 16 and len(records) == 64
    # Permuting the three route reports does not alter any posterior.
    for row in table.values():
        by_count = defaultdict(set)
        for x, bit in zip(records, row, strict=True):
            by_count[x[:2], sum(x[2:5]), x[5]].add(bit)
        assert all(len(v) == 1 for v in by_count.values())
    full = classify(table, range(len(records)))
    proof = separating(full["classes"])
    assert len(proof) == full["count"] * (full["count"] - 1) // 2
    assert Counter(v for c in full["classes"] for v in c["views"]) == Counter(
        table.keys()
    )
    return {
        "full_accuracy": str(Fraction(hits, mass)),
        "ties": ties,
        "record_order": RECORD,
        "view_order": VIEWS,
        "positive_bit": "1",
        "columns": [label(x) for x in records],
        "full": full,
        "separating_columns": proof,
        "one_bit_witnesses": one_change(table, records),
        "J_only": conditional(table, records, (5,)),
        "t_only": conditional(table, records, (2, 3, 4)),
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, separators=(",", ":")))
