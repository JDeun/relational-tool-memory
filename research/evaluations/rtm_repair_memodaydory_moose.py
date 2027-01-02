"""MOOSE. Exact grading after the relation family and report are disclosed."""

import json
import sys
from fractions import Fraction as Q
from itertools import product
from pathlib import Path

NOISE = ((13, 1, 1, 1), (7, 5, 3, 1), (4, 4, 4, 4))
LABELS = range(4)
FAMILIES = range(3)
CELLS = tuple(product(FAMILIES, LABELS))
PAYLOADS = tuple(product(LABELS, repeat=4))
ROWS = len(CELLS) * len(PAYLOADS)
METHODS = (
    "center",
    "packed",
    "direct",
    "uniform",
    "reverse",
    "off",
    "joint",
    "joint_packed",
)
CONTRASTS = {
    "packed": ("center", "uniform", "off", "reverse", "direct"),
    "joint_packed": ("joint", "packed"),
}
DENOM = 16 * len(PAYLOADS)


def posterior(family, report, payload):
    """The uniform location prior makes the four posterior numerators sum to 16."""
    row = [0] * 4
    for position, label in enumerate(payload):
        row[label] += NOISE[family][(report - position) % 4]
    return row


def optimal(row):
    """Optimize Hamming and exact-pair scores separately, using only the posterior."""
    first = 2 * (row[2] + row[3]) > sum(row)
    second = 2 * (row[1] + row[3]) > sum(row)
    return 2 * int(first) + int(second), row.index(max(row))


def cases():
    for f, j in CELLS:
        for payload in PAYLOADS:
            yield posterior(f, j, payload)


def policies(codes, rows):
    fixed = {}
    for name in METHODS:
        seq = codes[name]
        if not isinstance(seq, str) or len(seq) != ROWS or set(seq) - set("0123"):
            raise ValueError("invalid frozen decisions")
        fixed[name] = tuple(map(int, seq))
    fixed["oracle_bit"], fixed["oracle_joint"] = zip(
        *(optimal(row) for row in rows), strict=True
    )
    return fixed


def rates(numerators, mass):
    first, second, joint = numerators
    return {
        "bit": Q(first + second, 2 * mass),
        "joint": Q(joint, mass),
        "first": Q(first, mass),
        "second": Q(second, mass),
    }


def summarize(seq, rows):
    totals = [0] * 3
    families = [[0] * 3 for _ in FAMILIES]
    for index, (choice, row) in enumerate(zip(seq, rows, strict=True)):
        family = index // (len(PAYLOADS) * 4)
        wins = (
            row[choice] + row[choice ^ 1],
            row[choice] + row[choice ^ 2],
            row[choice],
        )
        for k, value in enumerate(wins):
            totals[k] += value
            families[family][k] += value
    return {
        **rates(totals, DENOM * len(CELLS)),
        "by_family": [rates(t, DENOM * 4) for t in families],
    }


def differences(a, b, truth):
    """Count changes separately for the two bits, allowing simultaneous fix and loss."""
    aa, bb = a ^ truth, b ^ truth
    wins = (aa & 2 == 0, aa & 1 == 0, aa == 0)
    base = (bb & 2 == 0, bb & 1 == 0, bb == 0)
    fixes = tuple(int(x and not y) for x, y in zip(wins, base, strict=True))
    losses = tuple(int(y and not x) for x, y in zip(wins, base, strict=True))
    return fixes, losses


def paired(left, right, rows):
    fixes = [[0] * 3 for _ in CELLS]
    losses = [[0] * 3 for _ in CELLS]
    changed = 0
    for index, (a, b, row) in enumerate(zip(left, right, rows, strict=True)):
        if a == b:
            continue
        changed += 1
        cell = index // len(PAYLOADS)
        for truth, weight in enumerate(row):
            if weight:
                win, loss = differences(a, b, truth)
                for k in range(3):
                    fixes[cell][k] += weight * win[k]
                    losses[cell][k] += weight * loss[k]

    def summary(ids):
        return {
            "fixes": rates(
                [sum(fixes[i][k] for i in ids) for k in range(3)], DENOM * len(ids)
            ),
            "losses": rates(
                [sum(losses[i][k] for i in ids) for k in range(3)], DENOM * len(ids)
            ),
        }

    all_ids = range(len(CELLS))
    full = summary(all_ids)
    by_family = [
        summary([i for i, (g, _) in enumerate(CELLS) if g == f]) for f in FAMILIES
    ]
    drop_cell = [summary([i for i in all_ids if i != k]) for k in all_ids]
    drop_report = [
        summary([i for i, (_, j) in enumerate(CELLS) if j != k]) for k in LABELS
    ]

    def metric(name):
        def stats(row):
            plus = row["fixes"][name]
            minus = row["losses"][name]
            return {"mean": plus - minus, "fixes": plus, "losses": minus}

        cells = [stats(row) for row in drop_cell]
        reports = [stats(row) for row in drop_report]
        return {
            **stats(full),
            "by_family": [stats(row) for row in by_family],
            "drop_cell": cells,
            "drop_report": reports,
            "min_drop_cell": min(row["mean"] for row in cells),
            "min_drop_report": min(row["mean"] for row in reports),
        }

    return {"changed": changed, **{name: metric(name) for name in ("bit", "joint")}}


def evaluate(elk):
    rows = tuple(cases())
    if len(rows) != ROWS or any(sum(row) != 16 for row in rows):
        raise ArithmeticError("invalid stratum weights")
    rules = policies(elk["codes"], rows)
    scores = {name: summarize(seq, rows) for name, seq in rules.items()}
    for obj in ("bit", "joint"):
        if max(row[obj] for row in scores.values()) > scores["oracle_" + obj][obj]:
            raise ArithmeticError("attainable upper bound exceeded")
    comparisons = {}
    for left, others in CONTRASTS.items():
        comparisons[left] = {}
        for right in others:
            gap = paired(rules[left], rules[right], rows)
            for obj in ("bit", "joint"):
                if gap[obj]["mean"] != scores[left][obj] - scores[right][obj]:
                    raise ArithmeticError("inconsistent paired score")
            comparisons[left][right] = gap
    return {"cells": CELLS, "rows": ROWS, "methods": scores, "comparisons": comparisons}


if __name__ == "__main__":
    result = evaluate(json.loads(Path(sys.argv[1]).read_text()))
    print(json.dumps(result, sort_keys=True, default=str, separators=(",", ":")))
