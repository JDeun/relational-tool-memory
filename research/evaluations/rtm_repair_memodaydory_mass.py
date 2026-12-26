"""Information ceilings for a two-group mean and a small count code."""

import json
import sys
from fractions import Fraction
from math import comb
from pathlib import Path


def sizes(n):
    return {
        "none": [0] * (n - 1),
        "majority": [int(2 * c > n) for c in range(1, n)],
        "three": [int(2 * c >= n) + int(2 * c > n) for c in range(1, n)],
        "count": list(range(n - 1)),
    }


def table(n):
    rows = []
    for c in range(1, n):
        for a in range(n - c + 1):
            for b in range(c + 1):
                if a + b:
                    weight = comb(n, c) * comb(n - c, a) * comb(c, b)
                    for bit in (0, 1):
                        rows.append(
                            [
                                c,
                                bit,
                                str(Fraction(a, n - c)),
                                str(Fraction(b, c)),
                                a * weight,
                                b * weight,
                            ]
                        )
    return rows


def codes(n, prefix=(0,)):
    if len(prefix) == n - 1:
        yield prefix
    else:
        for k in range(max(prefix) + 2):
            yield from codes(n, (*prefix, k))


def bins(rows, code):
    out = {}
    for c, t, p, q, a, b in rows:
        k = t, p, q, code[c - 1]
        if k in out:
            u, v = out[k]
            a += u
            b += v
        out[k] = (a, b)
    return out.values()


def measure(rows, code):
    counts = list(bins(rows, code))
    n = sum(a + b for a, b in counts)
    brier = sum(Fraction(a * b, a + b) for a, b in counts) / n
    return {
        "worlds": n,
        "states": len(counts),
        "correct": sum(max(a, b) for a, b in counts),
        "brier": str(brier),
    }


def seal(n):
    rows = table(n)
    scores = {k: measure(rows, v) for k, v in sizes(n).items()}
    opt = scores["count"]
    result = {}
    partitions = sorted(codes(n), key=lambda code: max(code))
    for code in partitions:
        if sum(max(a, b) for a, b in bins(rows, code)) != opt["correct"]:
            continue
        result.setdefault("choices", list(code))
        if measure(rows, code)["brier"] == opt["brier"]:
            result["probabilities"] = list(code)
            break
    return {
        "width": n,
        "tables": sorted(rows),
        "scores": scores,
        "partitions": len(partitions),
        "minimal": result,
    }


if __name__ == "__main__":
    with Path(sys.argv[1]).open("x") as f:
        json.dump(seal(8), f, sort_keys=True, separators=(",", ":"))
        f.write("\n")
