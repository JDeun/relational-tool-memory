"""FARRO. Exact transfer of frozen two-axis decisions under correlated sources."""

import json
import sys
from fractions import Fraction as Q
from functools import cache
from itertools import product
from math import comb
from pathlib import Path
from statistics import mean

import rtm_repair_memodaydory_kamut as k
import rtm_repair_memodaydory_rice as r

N = 128
GROUPS = tuple(product((Q(1, 16), Q(9, 16), Q(13, 16)), repeat=3))
MODES = ("ideal", "both", "second", "none")


@cache
def probability(rho, sign, mode):
    if mode == "ideal":
        return Q(1, 2) + rho / 8
    from rtm_repair_memodaydory_flax import law

    agreement = Q(0)
    for t, u in r.ANSWERS:
        mass = (1 + t * u * rho) / 4
        pair = law(t, u, t, sign * u, mode)
        if len(pair) != 4 or sum(pair) != 1 or min(pair) < 0:
            raise ArithmeticError("invalid conditional report law")
        agreement += mass * (pair[0] + pair[3])
    return agreement


@cache
def counts(p, n):
    """Unreduced integer weights for 0 through n matches."""
    if not 0 <= p <= 1 or n < 0:
        raise ValueError("invalid count law")
    yes, den = p.numerator, p.denominator
    return tuple(
        comb(n, j) * yes**j * (den - yes) ** (n - j) for j in range(n + 1)
    ), den**n


def mix(indices, p, q):
    """Rows count role matches, columns count transmission matches."""
    x, dx = counts(p, len(indices) - 1)
    y, dy = counts(q, len(indices) - 1)
    nums = {}
    for a, row in zip(x, indices, strict=True):
        for b, key in zip(y, row, strict=True):
            nums[key] = nums.get(key, 0) + a * b
    if sum(nums.values()) != dx * dy:
        raise ArithmeticError("policy mass lost")
    return {key: Q(num, dx * dy) for key, num in nums.items() if num}


def summary(rows, calls):
    avg = [mean(col) for col in zip(*rows, strict=True)]
    after = {}
    for h in k.HORIZONS:
        fee = Q(calls, 64 * h)
        nets = [row[-2] - fee for row in rows]
        gaps = [row[-1] - fee for row in rows]
        worst = (sum(gaps) - max(gaps)) / (len(gaps) - 1)
        after[h] = {
            "groups": k.small(nets),
            "mean": round(float(mean(nets)), 12),
            "margin": round(float(mean(gaps)), 12),
            "minimum_delete_one": round(float(worst), 12),
            "strict_drop": worst > 0,
            "losses": [i for i, gap in enumerate(gaps) if gap < 0],
        }
    return {"groups": list(map(k.small, rows)), "mean": k.small(avg), "after": after}


def evaluate(data):
    book = k.read(data)
    indices = data["indices"]
    if len(indices) != N + 1 or any(
        len(row) != N + 1
        or any(type(v) is not int or not 0 <= v < len(book) for v in row)
        for row in indices
    ):
        raise ValueError("incomplete CHIA index table")

    @cache
    def frequencies(p, q):
        return mix(indices, p, q)

    @cache
    def grade(g, p, q):
        freq = frequencies(p, q)
        values = [(wt, r.grade(g, book[key])) for key, wt in freq.items()]
        hit, call, reverse, score = (
            sum(wt * t[j] for wt, t in values) for j in range(4)
        )
        if (
            score != hit - call / 64
            or not 0 <= reverse <= call <= 1
            or not 0 <= hit <= 1
        ):
            raise ArithmeticError("inconsistent integrated score")
        return hit, call, reverse, score

    half = r.policy((Q(1, 2),) * 3)
    baseline = [r.grade(g, half) for g in GROUPS]
    cases = {}
    for label, sign in (("same", 1), ("opposite", -1)):
        reference = None
        cases[label] = {}
        for mode in MODES:
            rows = []
            for g, base in zip(GROUPS, baseline, strict=True):
                p, q = (probability(g[j], sign, mode) for j in (0, 2))
                scored = grade(g, p, q)
                rows.append((p, q, *scored, scored[-1] - base[-1]))
            if mode == "ideal":
                reference = rows
            equal = {
                "counts": all(
                    a[:2] == b[:2] for a, b in zip(rows, reference, strict=True)
                ),
                "policy_mass": all(
                    frequencies(*a[:2]) == frequencies(*b[:2])
                    for a, b in zip(rows, reference, strict=True)
                ),
                "grades": all(
                    a[2:] == b[2:] for a, b in zip(rows, reference, strict=True)
                ),
            }
            cases[label][mode] = {"equals_ideal": equal, **summary(rows, 4 * N)}
    return {
        "experiment": "FARRO",
        "groups": list(map(k.small, GROUPS)),
        "fields": ["p_r", "p_c", "hit", "call", "reverse", "score", "score_minus_half"],
        "after_units": "net per question after calibration, margins and zero-based losses relative to half",
        "pairs_per_axis": N,
        "calibration_calls": 4 * N,
        "half_fields": ["hit", "call", "reverse", "score"],
        "half": list(map(k.small, baseline)),
        "cases": cases,
    }


if __name__ == "__main__":
    print(
        json.dumps(
            evaluate(json.loads(Path(sys.argv[1]).read_text())),
            sort_keys=True,
            allow_nan=False,
            separators=(",", ":"),
        )
    )
