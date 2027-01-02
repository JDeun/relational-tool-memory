"""BELAY. Exact role/value binding limits with one shared order observation.

A has sign +1 and B has sign -1. The order reader reports the first role.
All mass counters use eight units per scene; the summary divides these out.
No scored answers or decisions from the other mode enter the decoder.
"""

import json
from collections import Counter, defaultdict
from itertools import product

SIGNS = (1, -1)
EDITS = ("keep", "invert", "forceMinus", "forcePlus")
READERS = ("pooled", "slots", "readProduct", "boundProduct")
MASS = 8


def edit(value, action):
    if action == "keep":
        return value
    if action == "invert":
        return -value
    if action == "forceMinus":
        return -1
    if action == "forcePlus":
        return 1
    raise ValueError("Unknown final instruction")


def encode(reader, first_role, left, right, observed):
    """Bind before role information disappears, or use only the public read."""
    total = left + right
    if reader == "pooled":
        # The two role signs always sum to zero.
        return (0, total)
    if reader == "slots":
        return (left, right, observed)
    if reader == "boundProduct":
        # This branch alone preserves the original local role/value products.
        role = first_role
    elif reader == "readProduct":
        # No order observation: the same fixed orientation tie as slots.
        role = 1 if observed is None else observed
    else:
        raise ValueError("Unknown reader")
    return total, role * (left - right)


def decode(reader, feature, query, action):
    """Answer one request using only its own available features."""
    if reader == "pooled":
        _, total = feature
        # If the values differ, the deterministic tie convention assumes
        # A positive, B negative. This does not consult the other request.
        value = total // 2 if total else query
    elif reader == "slots":
        left, right, observed = feature
        first = 1 if observed is None else observed
        value = left if first == query else right
    elif reader in ("readProduct", "boundProduct"):
        total, contrast = feature
        value = (total + query * contrast) // 2
    else:
        raise ValueError("Unknown reader")
    return edit(value, action)


def channel(first, errors):
    """Exact masses conditional on first role. None is missing, not a flip."""
    if errors is None:
        return ((None, MASS),)
    return ((first, MASS - errors), (-first, errors))


def _counts():
    return {
        "mass": 0,
        "hits": 0,
        "both": 0,
        "bothWrong": 0,
        "changed": 0,
        "matched": 0,
        "fixedForB": 0,
        "lostForB": 0,
    }


def _measure(cell, answers, truth, mass):
    a, b = answers
    x, y = truth
    cell["mass"] += mass
    cell["hits"] += mass * ((a == x) + (b == y))
    cell["both"] += mass * (a == x and b == y)
    cell["bothWrong"] += mass * (a != x and b != y)
    cell["changed"] += mass * (a != b)
    cell["matched"] += mass * ((a != b) == (x != y))
    # Score the A-to-B switch against the B request, after both answers exist.
    cell["fixedForB"] += mass * (a != y and b == y)
    cell["lostForB"] += mass * (a == y and b != y)


def _maximum(buckets):
    # Offline upper bound for any decoder: choose one label per observable cell.
    return sum(max(counts.values()) for counts in buckets.values())


def _normalize(counts):
    if any(k % MASS for k in counts.values()):
        raise ArithmeticError("Non-integral normalized count")
    return {name: v // MASS for name, v in counts.items()}


def score(reader, errors):
    single = defaultdict(Counter)
    paired = defaultdict(Counter)
    strata = {"flip": _counts(), "hold": _counts()}
    for a, b, first, action in product(SIGNS, SIGNS, SIGNS, EDITS):
        left, right = (a, b) if first == 1 else (b, a)
        for reported, mass in channel(first, errors):
            if not mass:
                continue
            feature = encode(reader, first, left, right, reported)
            answers = tuple(decode(reader, feature, q, action) for q in SIGNS)
            truth = edit(a, action), edit(b, action)
            # The following labels are only for scoring and the separate
            # upper bounds. The decoder has already answered each request.
            for q, target in zip(SIGNS, truth, strict=True):
                single[feature, action, q][target] += mass
            paired[feature, action][truth] += mass
            key = "flip" if truth[0] != truth[1] else "hold"
            _measure(strata[key], answers, truth, mass)
    hits = sum(s["hits"] for s in strata.values())
    both = sum(s["both"] for s in strata.values())
    count = sum(s["mass"] for s in strata.values())
    upper = _maximum(single)
    joint = _maximum(paired)
    if count != 32 * MASS or (hits, both) != (upper, joint):
        raise ArithmeticError("Decoder failed to attain the information bound")
    result = _normalize(
        {
            "questions": 2 * count,
            "pairs": count,
            "hits": hits,
            "both": both,
            "maxHits": upper,
            "maxBoth": joint,
        }
    )
    result.update({label: _normalize(row) for label, row in strata.items()})
    return result


def report():
    result = {}
    for numerator in (None, 0, 1, 2, 4):
        label = "lost" if numerator is None else f"{numerator}/{MASS}"
        rows = {r: score(r, numerator) for r in READERS}
        if rows["slots"] != rows["readProduct"]:
            raise ArithmeticError("Matched conditional and product controls differ")
        if rows["boundProduct"]["both"] != 32:
            raise ArithmeticError("Lost an intact binding")
        result[label] = rows
    return {"orderError": result}


if __name__ == "__main__":
    print(json.dumps(report(), indent=2, sort_keys=True))
