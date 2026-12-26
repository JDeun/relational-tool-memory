"""ROOK. Exact hull certificates for measured prefix-dependent hidden points."""

import json
from fractions import Fraction as Q

import rtm_repair_memodaydory_wagtail as w
import torch

k = w.k
SEEDS = range(1848101, 1848109)
PREFIX = tuple(range(16, 25))
POWERS = (8, 16, 20)
PATHS = ("matrix", "direct")


def lifted(points):
    """Convert the actual binary64 readings, not rounded display decimals."""
    return [[Q(x) for x in p] + [Q(1)] for p in points]


def eliminate(rows, rhs=None):
    """Rational elimination; only a full column rank system yields a witness."""
    width = len(rows[0])
    if any(len(row) != width for row in rows):
        raise ValueError("ragged matrix")
    b = [0] * len(rows) if rhs is None else rhs
    work = [[Q(v) for v in row] + [Q(z)] for row, z in zip(rows, b, strict=True)]
    rank = 0
    for j in range(width):
        pivot = next((i for i in range(rank, len(work)) if work[i][j]), None)
        if pivot is None:
            continue
        work[rank], work[pivot] = work[pivot], work[rank]
        divisor = work[rank][j]
        work[rank] = [z / divisor for z in work[rank]]
        for i, row in enumerate(work):
            if i != rank and row[j]:
                factor = row[j]
                work[i] = [a - factor * b for a, b in zip(row, work[rank], strict=True)]
        rank += 1
    if rank != width or any(row[-1] for row in work[rank:]):
        return rank, None
    return rank, [row[-1] for row in work[:rank]]


def verify(points, other, weights):
    """Independently check every coordinate on the original unlifted points."""
    if (
        len(points) != len(weights)
        or not weights
        or min(weights) < 0
        or sum(weights) != 1
    ):
        raise ArithmeticError("invalid convex weights")
    for a, b in zip(zip(*points, strict=True), zip(*other, strict=True), strict=True):
        lhs = sum(q * Q(z) for q, z in zip(weights, a, strict=True))
        rhs = sum(Q(z) for z in b) / len(other)
        if lhs != rhs:
            raise ArithmeticError("convex combinations differ")


def certificate(points, other):
    """Prove that the centroid of 'other' lies in the hull of 'points'."""
    columns = list(zip(*lifted(points), strict=True))
    target = [sum(row) / len(other) for row in zip(*lifted(other), strict=True)]
    rank, q = eliminate(columns, target)
    ok = q is not None and min(q) >= 0
    if ok:
        verify(points, other, q)
    return {
        "rank": rank,
        "certified": ok,
        "minimum": None if q is None else float(min(q)),
    }, q if ok else None


def geometry(values, example):
    rank, _ = eliminate(lifted(values[0]))
    bands = {}
    witness = None
    for j, power in enumerate(POWERS):
        pos, neg = values[1 + 2 * j], values[2 + 2 * j]
        band = {}
        for label, source, target in (("positive", pos, neg), ("negative", neg, pos)):
            report, q = certificate(source, target)
            band[label] = report
            if example and witness is None and q is not None:
                witness = {
                    "power": power,
                    "weighted_sign": label,
                    "coefficients": [str(z) for z in q],
                    "weighted_points": source,
                    "centroid_points": target,
                }
        band["certified"] = any(v["certified"] for v in band.values())
        bands[str(power)] = band
    return {"zero_rank": rank, "bands": bands}, witness


def measure(stack, tick, key, writes, direct):
    values = []
    for token in PREFIX:
        altered = w.advance(stack, token)
        trace = k.drive(altered, tick, 4, key, writes, direct)
        # In KITTIWAKE the first of the two conflict rows is token 13.
        values.append(trace.hidden[tick, :, 0, :])
    points = torch.stack(values, dim=1)
    if points.shape != (len(writes), 9, 8) or not bool(torch.isfinite(points).all()):
        raise ArithmeticError("invalid prefix point cloud")
    return points


def summarize(rows):
    return {
        "full_rank": sum(row["zero_rank"] == 9 for row in rows),
        "certified": {
            str(p): sum(row["bands"][str(p)]["certified"] for row in rows)
            for p in POWERS
        },
        "both_directions": {
            str(p): sum(
                all(
                    row["bands"][str(p)][d]["certified"]
                    for d in ("positive", "negative")
                )
                for row in rows
            )
            for p in POWERS
        },
    }


@torch.no_grad()
def evaluate():
    ts = torch.tensor(
        [0.0] + [sign * 2.0 ** (-p) for p in POWERS for sign in (1, -1)], dtype=k.DT
    )
    writes = torch.stack((ts, -ts), -1)
    cases, examples = [], {}
    for seed in SEEDS:
        stack = k.t.make(seed)
        queries = k.drive(stack).queries
        for tick in (0, 1):
            key = k.key_fit(queries[tick, 4])
            case = {"seed": seed, "tick": tick}
            readings = {}
            for path in PATHS:
                value = measure(stack, tick, key, writes, path == "direct")
                readings[path] = value
                details, witness = geometry(value.tolist(), path not in examples)
                case[path] = details
                if witness is not None:
                    examples[path] = {"seed": seed, "tick": tick, **witness}
            case["max_abs_vs_direct"] = k.errors(
                [readings["matrix"]], [readings["direct"]]
            )
            cases.append(case)
    return {
        "prefix": PREFIX,
        "token": 13,
        "cases": cases,
        "examples": examples,
        "summary": {path: summarize([row[path] for row in cases]) for path in PATHS},
    }


if __name__ == "__main__":
    k.t.setup()
    print(
        json.dumps(evaluate(), sort_keys=True, separators=(",", ":"), allow_nan=False)
    )
