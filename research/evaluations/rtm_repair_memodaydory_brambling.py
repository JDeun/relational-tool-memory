"""BRAMBLING. Exact deterministic answers after a dependent source check.

All utilities condition on the observed passive signal. The missing command's
probability arrives after the purchase decision, even for the no-check policy.
"""

import json
from fractions import Fraction as Q
from itertools import product

ERRORS = (1, 4, 6, 10, 12, 15)
RULES = tuple(product((0, 1), repeat=6))
COST = Q(1, 64)


def bounds(h):
    """Frechet bounds for both errors together, in sixty-fourths."""
    return max(0, 4 * h - 48), min(16, 4 * h)


def channel(source, z, h, overlap):
    """Joint masses for Z=z and recheck responses 0,1 given source."""
    low, high = bounds(h)
    if not low <= overlap <= high:
        raise ValueError("infeasible simultaneous error rate")
    if source == z:
        # The passive sensor is correct. Exclude all its errors.
        right, wrong = 48 - 4 * h + overlap, 4 * h - overlap
    else:
        right, wrong = 16 - overlap, overlap
    return (wrong, right) if source else (right, wrong)


def outcomes(q, a, h, z, overlaps):
    """Return integer (negative, positive) masses for each (b, response)."""
    left = channel(0, z, h, overlaps[0])
    right = channel(1, z, h, overlaps[1])
    out = []
    for b, bit in product((0, 2, 4), (0, 1)):
        wa, wb = (8 - q) * left[bit], q * right[bit]
        yes = wa * a + wb * b
        out.append((wa * (4 - a) + wb * (4 - b), yes))
    return tuple(out)


def collapse(table):
    """Without checking, the response is unavailable but b is observed."""
    return tuple(
        tuple(x + y for x, y in zip(table[i], table[i + 1], strict=True))
        for i in (0, 2, 4)
    )


def rule(table):
    return tuple(int(yes > no) for no, yes in table)


def hits(table, answers):
    return sum(row[bit] for row, bit in zip(table, answers, strict=True))


def evaluate(q, a, h, z):
    """q in eighths, a in quarters, h in sixteenths. z is the passive bit."""
    if q not in range(1, 8) or a not in range(5) or h not in ERRORS or z not in (0, 1):
        raise ValueError("condition outside the registered grid")
    # Independence gives overlap (1/4)*(h/16) for each source.
    nominal = outcomes(q, a, h, z, (h, h))
    skip = collapse(nominal)
    denom = 12 * ((8 - q) * (16 if z else 48) + q * (48 if z else 16))
    overlaps = tuple(product(bounds(h), repeat=2))
    corners = [outcomes(q, a, h, z, x) for x in overlaps]
    if sum(map(sum, skip)) != denom or any(collapse(t) != skip for t in corners):
        raise ArithmeticError("passive likelihood or no-check outcomes changed")
    skip_rule = rule(skip)
    fixed_rule = rule(nominal)
    skip_value = Q(hits(skip, skip_rule), denom)
    expected = Q(hits(nominal, fixed_rule), denom) - COST
    # The conditional normalizer does not depend on either overlap. Each
    # rule is affine in them, so these four corners attain its minimum.
    floors = {bits: min(hits(t, bits) for t in corners) for bits in RULES}
    robust_rule = max(RULES, key=floors.__getitem__)
    fixed = Q(floors[fixed_rule], denom) - COST
    robust = Q(floors[robust_rule], denom) - COST
    if not fixed <= robust <= expected or robust < skip_value - COST:
        raise ArithmeticError("invalid guarantee or independence upper bound")
    return {
        "input": {"q": Q(q, 8), "a": Q(a, 4), "h": Q(h, 16), "z": z},
        "skipRule": skip_rule,
        "fixedRule": fixed_rule,
        "robustRule": robust_rule,
        "skip": skip_value,
        "expected": expected,
        "fixed": fixed,
        "robust": robust,
        "fixedBuy": fixed > skip_value,
        "robustBuy": robust > skip_value,
        "forcedGain": robust - fixed,
        "optionalGain": max(robust, skip_value) - max(fixed, skip_value),
        "corners": [
            {
                "overlap": [Q(x, 64) for x in joint],
                "fixed": Q(hits(t, fixed_rule), denom) - COST,
                "robust": Q(hits(t, robust_rule), denom) - COST,
            }
            for joint, t in zip(overlaps, corners, strict=True)
        ],
    }


def summarize(rows):
    n = len(rows)
    return {
        "conditions": n,
        "differentRule": sum(r["fixedRule"] != r["robustRule"] for r in rows),
        "forcedBetter": sum(r["forcedGain"] > 0 for r in rows),
        "optionalBetter": sum(r["optionalGain"] > 0 for r in rows),
        "fixedBuy": sum(r["fixedBuy"] for r in rows),
        "robustBuy": sum(r["robustBuy"] for r in rows),
        "fixedBelowSkip": sum(r["fixed"] < r["skip"] for r in rows),
        "robustBelowSkip": sum(r["robust"] < r["skip"] for r in rows),
        "maxForcedGain": max(r["forcedGain"] for r in rows),
        "maxOptionalGain": max(r["optionalGain"] for r in rows),
        "maxOptimism": max(r["expected"] - r["fixed"] for r in rows),
        "maxFixedLossVsSkip": max(r["skip"] - r["fixed"] for r in rows),
        "meanNet": {
            k: sum(r[k] for r in rows) / n for k in ("fixed", "robust", "skip")
        },
        "meanOptionalNet": {
            k: sum(max(r["skip"], r[k]) for r in rows) / n for k in ("fixed", "robust")
        },
    }


def study():
    rows = [evaluate(*args) for args in product(range(1, 8), range(5), ERRORS, (0, 1))]
    examples = {
        "maxForcedGain": max(rows, key=lambda r: r["forcedGain"]),
        "maxOptimism": max(rows, key=lambda r: r["expected"] - r["fixed"]),
        "maxFixedLossVsSkip": max(rows, key=lambda r: r["skip"] - r["fixed"]),
    }
    if any(r["optionalGain"] > 0 for r in rows):
        examples["maxOptionalGain"] = max(rows, key=lambda r: r["optionalGain"])
    return {
        "summary": summarize(rows),
        "bySignal": {
            str(z): summarize([r for r in rows if r["input"]["z"] == z]) for z in (0, 1)
        },
        "examples": examples,
        "note": (
            "All values condition on Z. Settings have equal weight. Fixed uses the independence-optimal answers, "
            "robust searches 64 deterministic rules. Both are scored at their worst corner after cost 1/64. "
            "Expected uses independence. Optional purchases require strict improvement over skipping. "
            "Rules list b=0,1/2,1 in order, then responses 0,1 within b. Overlaps are ordered A,B."
        ),
    }


if __name__ == "__main__":
    print(json.dumps(study(), default=str, sort_keys=True, separators=(",", ":")))
