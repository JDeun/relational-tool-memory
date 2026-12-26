"""WREN learns signed products of control variables from independent checks."""

import json
import sys
from fractions import Fraction
from itertools import product
from math import prod
from pathlib import Path

CONTROLS = tuple(product((-1, 1), repeat=4))
INDEX = {condition: i for i, condition in enumerate(CONTROLS)}
PORTS = 8
# Each column corresponds to a control setting. Mask 0 gives the constant +1.
PRODUCTS = tuple(
    tuple(
        prod(value for bit, value in enumerate(condition) if mask & (1 << bit))
        for condition in CONTROLS
    )
    for mask in range(16)
)


def count(rows):
    counts = [0] * len(CONTROLS)
    sums = [[0] * PORTS for _ in CONTROLS]
    for row in rows:
        if len(row) != 4 + PORTS or any(value not in (-1, 1) for value in row):
            raise ValueError("expected four control signs and eight port signs")
        i = INDEX[tuple(row[:4])]
        counts[i] += 1
        for j, sign in enumerate(row[4:]):
            sums[i][j] += sign
    return counts, sums


def infer(counts, sums):
    """Store unsmoothed agreement counts so the estimate stays exact."""
    total = sum(counts)
    ports = []
    for column in zip(*sums, strict=True):
        correlations = [
            sum(a * b for a, b in zip(column, signs, strict=True)) for signs in PRODUCTS
        ]
        mask = max(range(16), key=lambda m: abs(correlations[m]))
        correlation = correlations[mask]
        ports.append(
            {
                "mask": mask,
                "sign": -1 if correlation < 0 else 1,
                "correct": (total + abs(correlation)) // 2,
                "total": total,
            }
        )
    return ports


def reliability(port):
    """Add half an observation to both agreement and disagreement."""
    return Fraction(2 * port["correct"] + 1, 2 * port["total"] + 2)


def fit(device):
    counts, sums = count(device["rows"])
    return {
        "seed": device["seed"],
        "counts": counts,
        "sums": sums,
        "ports": infer(counts, sums),
    }


if __name__ == "__main__":
    devices = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    print(json.dumps([fit(device) for device in devices], sort_keys=True, indent=2))
