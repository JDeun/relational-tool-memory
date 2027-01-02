"""ELK. Freeze decisions for every delayed report, with no target labels."""

import json
import sys
from itertools import product
from pathlib import Path

import rtm_repair_memodaydory_sable as s

PAIRS = tuple(product((-1, 1), repeat=2))
PAYLOADS = tuple(product(range(4), repeat=4))


def dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


def vote(cols, w):
    return 2 * int(dot(cols[0], w) > 0) + int(dot(cols[1], w) > 0)


def joint(xs, w):
    counts = [0] * 4
    for d, mass in zip(xs, w, strict=True):
        counts[d] += mass
    return counts.index(max(counts))


def views(xs):
    cols = tuple(zip(*(PAIRS[x] for x in xs)))
    centered = []
    recovered = []
    for col in cols:
        projection = s.encode(col, packed=False)
        centered.append(tuple(dot(row, projection) for row in zip(*s.H)))
        recovered.append(s.decode(s.encode(col, packed=True)))
    digits = tuple(PAIRS.index(pair) for pair in zip(*recovered))
    return cols, centered, recovered, digits


def decisions(counts):
    if len(counts) != 12 or any(len(row) != 4 or min(row) < 0 for row in counts):
        raise ValueError("expected 12 count vectors")
    rows = [tuple(c + 1 for c in row) for row in counts]
    xs_table = [views(xs) for xs in PAYLOADS]
    codes = {
        name: []
        for name in (
            "center",
            "packed",
            "direct",
            "uniform",
            "reverse",
            "off",
            "joint",
            "joint_packed",
        )
    }
    for i, w in enumerate(rows):
        start = i - i % 4
        off = [1 + sum(col) for col in zip(*counts[start : start + 4])]
        for xs, (cols, centered, packed, digits) in zip(
            PAYLOADS, xs_table, strict=True
        ):
            for name, code in (
                ("center", vote(centered, w)),
                ("packed", vote(packed, w)),
                ("direct", vote(cols, w)),
                ("uniform", vote(cols, (1,) * 4)),
                ("reverse", vote(cols, rows[i ^ 3])),
                ("off", vote(cols, off)),
                ("joint", joint(xs, w)),
                ("joint_packed", joint(digits, w)),
            ):
                codes[name].append(str(code))
    return {k: "".join(v) for k, v in codes.items()}


def minimum(codes, n=256):
    # Two inputs can be merged iff every admissible question has the same answer.
    if not codes or any(len(v) % n or not v for v in codes):
        raise ValueError("invalid answer table")
    signatures = {tuple(v[i::n] for v in codes) for i in range(n)}
    return {"distinct": len(signatures), "bits": (len(signatures) - 1).bit_length()}


if __name__ == "__main__":
    data = json.loads(Path(sys.argv[1]).read_text())
    codes = decisions(data["counts"])
    detail = {name: minimum([v]) for name, v in codes.items()}
    detail["both"] = minimum([codes["packed"], codes["joint_packed"]])
    print(
        json.dumps(
            {"codes": codes, "memory": detail}, sort_keys=True, separators=(",", ":")
        )
    )
