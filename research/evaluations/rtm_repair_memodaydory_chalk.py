"""CHALK. Enumerate decisions with hidden polarity and independent controls."""

import json
from fractions import Fraction as Q
from itertools import product
from math import prod

ERRORS = (Q(1, 8), Q(1, 4), Q(1, 32))
CUES = tuple(product((0, 1), repeat=3))
HALF = Q(1, 2)


def channel(observed, source, error):
    return 1 - error if observed == source else error


def joint(world, cues, need):
    """Probability of this need and cue triple given one fixed world."""
    first = need ^ world
    return HALF * prod(
        channel(bit, source, error)
        for bit, source, error in zip(
            cues, (first, first, 1 - first), ERRORS, strict=True
        )
    )


def risk(pairs, mask):
    """Bit i predicts the need on the i-th lexicographically ordered triple."""
    return sum(pair[1 - ((mask >> i) & 1)] for i, pair in enumerate(pairs))


def best(pairs):
    mask = sum((one > zero) << i for i, (zero, one) in enumerate(pairs))
    return {"mask": mask, "error": risk(pairs, mask)}


def likelihood(world, reports):
    return prod((channel(bit, 1 - world, ERRORS[0]) for bit in reports), start=Q(1))


def controlled(laws, count):
    """All controls are fresh here. Mix worlds only after conditioning jointly."""
    rows = []
    for reports in product((0, 1), repeat=count):
        weights = [HALF * likelihood(w, reports) for w in (0, 1)]
        mass = sum(weights)
        pairs = [
            tuple(
                sum(weights[w] * laws[w][i][n] for w in (0, 1)) / mass for n in (0, 1)
            )
            for i in range(len(CUES))
        ]
        rows.append({"reports": reports, "mass": mass, **best(pairs)})
    if sum(row["mass"] for row in rows) != 1:
        raise ArithmeticError("invalid control law")
    return {
        "error": sum(row["mass"] * row["error"] for row in rows),
        "branches": rows,
    }


def study():
    laws = [[(joint(w, cues, 0), joint(w, cues, 1)) for cues in CUES] for w in (0, 1)]
    marginals = [[sum(pair) for pair in law] for law in laws]
    if any(sum(row) != 1 for row in marginals):
        raise ArithmeticError("invalid cue law")
    rules = []
    for mask in range(1 << len(CUES)):
        errors = [risk(law, mask) for law in laws]
        rules.append(
            {
                "mask": mask,
                "errors": errors,
                "mean": HALF * sum(errors),
                "worst": max(errors),
            }
        )
    known = [best(law) for law in laws]
    return {
        "cues": CUES,
        "marginals": marginals,
        "identical": marginals[0] == marginals[1],
        "rules": rules,
        "min_mean": min(r["mean"] for r in rules),
        "min_worst": min(r["worst"] for r in rules),
        "known": known,
        "known_error": HALF * sum(r["error"] for r in known),
        "one": controlled(laws, 1),
        "three": controlled(laws, 3),
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, default=str, allow_nan=False))
