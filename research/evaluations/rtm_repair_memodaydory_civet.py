"""CIVET. Check calibrated integer votes, exact device accuracy and correction classes."""

import json
import sys
from fractions import Fraction
from itertools import product
from math import prod
from pathlib import Path

SIGNS = (-1, 1)
POSITIONS = tuple(product(SIGNS, repeat=2))
VECTORS = tuple(product(SIGNS, repeat=4))
STARTS = tuple(range(7, 11))
SEEDS = tuple(str(x) for x in range(1806201, 1806205))
MODES = ("plain", "margin")
METHODS = ("direct", "slot", "fp64", "bf16", "checked")
ROWS = len(VECTORS) ** 2 * len(STARTS)
DEN = 8 * 16**4 * len(VECTORS) * len(STARTS)


def likelihood(location, obs):
    """Joint numerator for (location, observed signs), integrating the hidden source."""
    a, b = location
    return sum(
        prod(
            8 + d * y
            for d, y in zip(
                (5 * a - 2 * s, 6 * b + s, 6 * a * b - s, 4 * s), obs, strict=True
            )
        )
        for s in SIGNS
    )


def votes(counts):
    if len(counts) != len(VECTORS) or any(
        len(row) != 4 or any(type(n) is not int or n < 0 for n in row) for row in counts
    ):
        raise ValueError("expected a 16 by 4 nonnegative integer count matrix")
    return [
        [
            sum((n + 1) * s for n, s in zip(row, signals, strict=True))
            for signals in VECTORS
        ]
        for row in counts
    ]


def storage(scores):
    """A class index suffices. Any two classes differ on at least one correction."""
    groups = {}
    for index, column in enumerate(zip(*scores, strict=True)):
        signature = "".join(str(int(v > 0)) for v in column)
        groups.setdefault(signature, []).append(index)
    fixed = [(len({x > 0 for x in row}) - 1).bit_length() for row in scores]
    return {
        "fixed_bits": fixed,
        "classes": len(groups),
        "bits": (len(groups) - 1).bit_length(),
        "members": groups,
    }


def cases(scores):
    """For each cell keep its integer label and masses for answers minus and plus."""
    for obs, row in zip(VECTORS, scores, strict=True):
        masses = [likelihood(loc, obs) for loc in POSITIONS]
        for signs, score in zip(VECTORS, row, strict=True):
            plus = sum(m for m, s in zip(masses, signs, strict=True) if s > 0)
            for _ in STARTS:
                yield str(int(score > 0)), score == 0, (sum(masses) - plus, plus)


def verify(row):
    for key in (*METHODS, "flags"):
        seq = row[key]
        if not isinstance(seq, str) or len(seq) != ROWS or not set(seq) <= set("01"):
            raise ValueError(f"malformed binary vector {key}")
    for flag, slot, rounded, checked in zip(
        row["flags"], row["slot"], row["bf16"], row["checked"], strict=True
    ):
        if checked != (slot if flag == "1" else rounded):
            raise ArithmeticError(
                "checked decisions do not implement the fallback mask"
            )


def rate(n, d):
    return str(Fraction(n, d)) if d else None


def summarize(data, plans):
    """Unweighted disagreements count decisions. Accuracy averages using device mass."""
    subset = {"all": list(range(len(data))), "tie": [], "non_tie": []}
    for i, (_, tie, _) in enumerate(data):
        subset["tie" if tie else "non_tie"].append(i)
    output = {}
    for key, idx in subset.items():
        size = len(idx) * len(plans)
        prob = sum(sum(data[i][2]) for i in idx) * len(plans)
        flags = [i for plan in plans for i in idx if plan["flags"][i] == "1"]
        misses = {}
        accuracy = {}
        for name in METHODS:
            misses[name] = sum(
                plan[name][i] != data[i][0] for plan in plans for i in idx
            )
            correct = sum(data[i][2][int(plan[name][i])] for plan in plans for i in idx)
            accuracy[name] = rate(correct, prob)
        output[key] = {
            "rows": size,
            "disagreements": misses,
            "fallback": len(flags),
            "fallback_rate": rate(len(flags), size),
            "weighted_fallback_rate": rate(sum(sum(data[i][2]) for i in flags), prob),
            "accuracy": accuracy,
        }
    return output


def evaluate(panther, cheetah):
    scores = votes(panther["counts"])
    data = list(cases(scores))
    if len(data) != ROWS or sum(sum(pair) for _, _, pair in data) != DEN:
        raise ArithmeticError("device mass mismatch")
    integer = sum(pair[int(code)] for code, _, pair in data)
    oracle = sum(max(pair) for _, _, pair in data)
    modes = {}
    for mode in MODES:
        plans = {s: cheetah["nets"][s][mode] for s in SEEDS}
        for row in plans.values():
            verify(row)
        summary = summarize(data, list(plans.values()))
        summary["seeds"] = {s: summarize(data, [p])["all"] for s, p in plans.items()}
        modes[mode] = summary
    bits = storage(scores)
    counts = modes["margin"]["all"]["disagreements"]
    return {
        "integer_accuracy": rate(integer, DEN),
        "oracle_accuracy": rate(oracle, DEN),
        "modes": modes,
        "storage": bits,
        "vectors": VECTORS,
        "margin_agrees": all(counts[k] == 0 for k in ("slot", "fp64", "checked")),
        "direct_agrees": all(
            mode["all"]["disagreements"]["direct"] == 0 for mode in modes.values()
        ),
        "storage_agrees": bits["bits"] == 4 and set(bits["fixed_bits"]) == {1},
    }


if __name__ == "__main__":
    print(
        json.dumps(
            evaluate(*(json.loads(Path(name).read_text()) for name in sys.argv[1:])),
            sort_keys=True,
            separators=(",", ":"),
        )
    )
