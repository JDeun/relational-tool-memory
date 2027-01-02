"""FRUITEATER: exact per-device decision capacity under report corrections."""

import json
from itertools import combinations_with_replacement, product
from math import gcd

ACTIONS = "NEGLV"
SIGNS = (1, -1)


def weights(actions, reports):
    """Return unnormalized masses in C = +1, -1, 0 order.

    Multiply likelihood numerators before summing over shared faults. The
    omitted common denominator is 4**4 * 32**len(actions).
    """
    events = tuple(zip(actions, reports, strict=True))
    result = []
    for c, prior in ((1, 2), (-1, 1), (0, 1)):
        total = 0
        for k, g, link in product(SIGNS, SIGNS, (1, 0)):
            mass = prior * (2 + k) * (2 + g) * (1 + 2 * link)
            means = {"N": c * k * g * link, "E": k, "G": g, "L": 2 * link - 1, "V": c}
            for action, x in events:
                mass *= 16 + 9 * x * means[action]
            total += mass
        result.append(total)
    return tuple(result)


def primitive(vector):
    """Canonical representative of an unoriented integral line."""
    divisor = gcd(*vector)
    if not divisor:
        raise ValueError("zero vector has no direction")
    if next(t for t in vector if t) < 0:
        divisor = -divisor
    return tuple(t // divisor for t in vector)


def intersection(u, v):
    a, b, c = u
    d, e, f = v
    return primitive((b * f - c * e, c * d - a * f, a * e - b * d))


def regions(normals):
    seen = set()
    count = 1
    for vector in normals:
        normal = primitive(vector)
        if normal in seen:
            continue
        lines = {intersection(normal, other) for other in seen}
        # Each distinct line contributes two rays on the new plane.
        count += 2 * len(lines) if seen else 1
        seen.add(normal)
    return count


def analyze(actions):
    vectors = [
        weights(actions, reports) for reports in product(SIGNS, repeat=len(actions))
    ]
    assert all(min(v) > 0 for v in vectors)
    assert sum(map(sum, vectors)) == 4**4 * 32 ** len(actions)
    directions = {primitive(v) for v in vectors}
    # For a finite set of positive normals, moving a boundary point slightly
    # along (-1,-1,-1) retains every strict sign and makes all ties negative.
    patterns = regions(sorted(directions))
    bits = (patterns - 1).bit_length()
    assert bits <= len(directions) <= len(vectors)
    return {
        "directions": len(directions),
        "patterns": patterns,
        "bits": bits,
        "table_bits": len(vectors),
        "direction_table_bits": len(directions),
    }


def study():
    rows = {}
    for n in range(3):
        for extra in combinations_with_replacement(ACTIONS, n):
            key = "".join(extra)
            rows[key] = analyze("NN" + key)
    assert len(rows) == 21
    return {"rows": rows}


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, separators=(",", ":")))
