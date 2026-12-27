"""WHEATEAR. FP32 storage and multiplication ledger.

A lookup retains all six input projections for each token ID. A miss additionally
retains their input matrices and projects one distinct token. Full convolution
taps, including padding, are counted. All direct dictionaries use one scalar
output and are shared across reads. No temporary storage is counted.
"""

import json
from fractions import Fraction as F
from itertools import combinations_with_replacement

WIDTH = 3072
WIDTHS = (2, 4, 8, 16)
LENGTHS = (16, 32, 64, 128, 256)
TYPES = (32, 128, 512, 2048)
READS = (1, 2, 3)
MODES = ("hit", "oneMiss")


def triangle(n):
    return n * (n + 1) // 2


def direct():
    anchors, active, dimension = 512, 24, 4096
    refs = {
        "anchors": {
            "multiplications": anchors * (active + 2),
            "bytes": 4 * anchors * (2 * active + 1),
            "anchors": anchors,
            "dimension": dimension,
            "active": active,
        }
    }
    for name, count in (("shared", 1), ("blocks", dimension // active)):
        # Every block occurs at least once. Only the constant coefficient
        # is shared across disjoint blocks. Each index is one packed uint32.
        assert count <= anchors
        linear = count * active
        quadratic = count * triangle(active)
        total = 1 + linear + quadratic
        refs[name] = {
            "blocks": count,
            "linear": linear,
            "quadratic": quadratic,
            "nonzero": total,
            "bytes": 8 * total,
            "multiplications": active + triangle(active),
        }
    return refs


def compact(anchors, x):
    """Sum w*(1+a.x)^2 with the common 1/4 already absorbed in w."""
    const = F()
    linear = {}
    upper = {}
    for weight, a in anchors:
        const += weight
        for i, value in a.items():
            linear[i] = linear.get(i, F()) + 2 * weight * value
        for i, j in combinations_with_replacement(sorted(a), 2):
            upper[i, j] = upper.get((i, j), F()) + weight * a[i] * a[j] * (
                1 if i == j else 2
            )
    folded = const
    for i, xi in x.items():
        row = linear.get(i, F()) + sum(
            upper.get((i, j), F()) * xj for j, xj in x.items() if j >= i
        )
        folded += xi * row
    original = sum(
        w * (1 + sum(ai * x.get(i, 0) for i, ai in a.items())) ** 2 for w, a in anchors
    )
    if original != folded:
        raise ArithmeticError("Polynomial reduction mismatch")
    return {
        "original": original,
        "factored": folded,
        "equal": True,
        "nonzero": 1 + len(linear) + len(upper),
    }


def examples():
    a = {0: F(1, 2), 1: F(3, 4)}
    x = {0: F(2, 5), 1: F(1, 3)}
    return {
        name: compact([(F(1, 7), a), (F(2, 9), b)], x)
        for name, b in (
            ("shared", {0: F(1, 4), 1: F(1, 5)}),
            ("blocks", {2: F(1, 4), 3: F(1, 5)}),
        )
    }


def recurrent(d, t):
    """At zero-based i, 3i old steps decay. The three keys and final
    query visit (3i)+(3i+1)+(3i+2)+(3i+3) prior terms.
    Each visit spends d multiplies on the dot and d on a weighted vector.
    """
    past = 3 * t * (t - 1) // 2
    visits = 4 * past + 6 * t
    matrix = (8 * d * d + 3 * d) * t
    folded = (past + 2 * visits + 3 * t) * d
    return {
        "matrix": matrix,
        "expansion": folded,
        "matrixState": d * d,
        "expansionState": 6 * t * d,
        "matrixLessWork": matrix < folded,
        "matrixLessState": d * d < 6 * t * d,
        "conv": 28 * d * t,
    }


def ledger(d, t, types, miss):
    projected = 8 * d + 4
    input_weights = WIDTH * projected if miss else 0
    rec = recurrent(d, t)
    elements = 7 * d * (4 + 3) + rec["matrixState"] + projected * types + input_weights
    return {
        "multiplications": rec["matrix"] + rec["conv"] + input_weights,
        "bytes": 4 * elements,
    }


def limits(d, miss, reference, reads):
    """Zero denotes an empty positive-integer range. Bounds are strict."""
    base = ledger(d, 0, 0, miss)
    per_token = 8 * d * d + 31 * d
    per_type = 4 * (8 * d + 4)
    return {
        "maxLength": max(
            0,
            (reads * reference["multiplications"] - base["multiplications"] - 1)
            // per_token,
        ),
        "maxTypes": max(0, (reference["bytes"] - base["bytes"] - 1) // per_type),
    }


def compare(attempt, reference, reads):
    direct_work = reads * reference["multiplications"]
    direct_bytes = reference["bytes"]
    saved = attempt["multiplications"] < direct_work
    smaller = attempt["bytes"] < direct_bytes
    # A fraction p falls back. Expected work is attempt + p * direct_work.
    # The two dictionaries are simultaneously resident even for rare fallback.
    resident = attempt["bytes"] + direct_bytes
    return {
        "fewerMultiplies": saved,
        "fewerBytes": smaller,
        "both": saved and smaller,
        "fallbackBelow": 1 - F(attempt["multiplications"], direct_work),
        "fallbackBytes": resident,
        "fallbackLessStorage": resident < direct_bytes,
    }


def study():
    refs = direct()
    dimensions = {}
    rows = []
    totals = {}
    for mode in MODES:
        totals[mode] = {}
        for name in refs:
            totals[mode][name] = {
                str(reads): {
                    "both": 0,
                    "fewerBytes": 0,
                    "fewerMultiplies": 0,
                    "fallbackLessStorage": 0,
                }
                for reads in READS
            }
    for d in WIDTHS:
        thresholds = {}
        for mode in MODES:
            thresholds[mode] = {
                name: {str(n): limits(d, mode == "oneMiss", ref, n) for n in READS}
                for name, ref in refs.items()
            }
        dimensions[str(d)] = {
            "limits": thresholds,
            "perToken": 8 * d * d + 31 * d,
            "perTypeBytes": 4 * (8 * d + 4),
            "projection": WIDTH * (8 * d + 4),
            "convElements": 28 * d,
            "historyElements": 21 * d,
            "lengths": {str(t): recurrent(d, t) for t in LENGTHS},
        }
        for t in LENGTHS:
            for v in TYPES:
                for mode in MODES:
                    arm = ledger(d, t, v, mode == "oneMiss")
                    comparisons = {}
                    for name, ref in refs.items():
                        comparisons[name] = {}
                        for n in READS:
                            trial = compare(arm, ref, n)
                            limit = thresholds[mode][name][str(n)]
                            if trial["both"] != (
                                t <= limit["maxLength"] and v <= limit["maxTypes"]
                            ):
                                raise ArithmeticError("Inconsistent strict bound")
                            for key in totals[mode][name][str(n)]:
                                totals[mode][name][str(n)][key] += int(trial[key])
                            comparisons[name][str(n)] = trial
                    rows.append(
                        {
                            "d": d,
                            "length": t,
                            "types": v,
                            "mode": mode,
                            **arm,
                            "vs": comparisons,
                        }
                    )
    recs = [r for item in dimensions.values() for r in item["lengths"].values()]
    summary = {
        "comparisonsPerModeAndReader": len(WIDTHS) * len(LENGTHS) * len(TYPES),
        "counts": totals,
        "matrixVsExpansion": {
            "cases": len(recs),
            "matrixLessWork": sum(r["matrixLessWork"] for r in recs),
            "matrixLessState": sum(r["matrixLessState"] for r in recs),
        },
        "bestHitWork": min(r["multiplications"] for r in rows if r["mode"] == "hit"),
        "bestMissWork": min(
            r["multiplications"] for r in rows if r["mode"] == "oneMiss"
        ),
        "anyWinOverPolynomial": any(
            totals[mode][name][str(n)]["both"]
            for mode in MODES
            for name in ("shared", "blocks")
            for n in READS
        ),
    }
    return {
        "summary": summary,
        "direct": refs,
        "dimensions": dimensions,
        "examples": examples(),
        "rows": rows,
        "note": (
            "FP32 value storage. Sparse indices cost four bytes each, including the constant in the polynomial table. "
            "Counts use one common dictionary across reads. Limits are inclusive maxima, zero means no positive value. "
            "Fallback saves expected work only for a fallback rate strictly below the uncapped signed bound. "
            "A positive fallback bound means some fallback rates can still save work. Both paths stay resident. Recurrence work excludes common convolution and projection. "
            "An expansion may be refactored back into a matrix. The comparison concerns these implementations only. "
            "No table construction, token lookup index, lookup work, branching, feature extraction, trained final reader "
            "on the recurrent path, normalization, gates, sigmoid, bias, extra writes or scratch buffers. "
            "No accuracy, timing, peak RSS or lower bound is inferred."
        ),
    }


if __name__ == "__main__":
    print(
        json.dumps(
            study(), default=str, sort_keys=True, allow_nan=False, separators=(",", ":")
        )
    )
