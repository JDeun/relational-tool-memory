"""HOLMIUM. Exact dimensions of linear future preactivation maps.

The window is ordered oldest first. A length-four depthwise filter has
three past taps per channel. The current input tap cancels in differences
between histories followed by the same tokens. No nonlinearity or downstream
readout is included.
"""

import json
from collections import Counter
from fractions import Fraction as F
from itertools import product

HORIZONS = (1, 2, 3)


def influence(taps):
    """Time-major rows and channel-major history columns."""
    if not taps or any(len(t) != 3 for t in taps):
        raise ValueError("three past taps are required in each channel")
    return [
        [
            F(taps[c][j - time]) if c == channel and j >= time else F(0)
            for c in range(len(taps))
            for j in range(3)
        ]
        for time in range(3)
        for channel in range(len(taps))
    ]


def rank(matrix):
    rows = [list(map(F, line)) for line in matrix]
    if not rows or any(len(line) != len(rows[0]) for line in rows):
        raise ValueError("expected a nonempty rectangular matrix")
    k = 0
    for col in range(len(rows[0])):
        pivot = next((i for i in range(k, len(rows)) if rows[i][col]), None)
        if pivot is None:
            continue
        rows[pivot], rows[k] = rows[k], rows[pivot]
        denom = rows[k][col]
        rows[k] = [v / denom for v in rows[k]]
        for i in range(k + 1, len(rows)):
            if rows[i][col]:
                ratio = rows[i][col]
                rows[i] = [v - ratio * u for v, u in zip(rows[i], rows[k], strict=True)]
        k += 1
    return k


def dot(x, y):
    return sum((F(a) * b for a, b in zip(x, y, strict=True)), F())


def multiply(left, right):
    cols = list(zip(*right, strict=True))
    return [[dot(row, c) for c in cols] for row in left]


def effective(taps):
    return next((3 - index for index, value in enumerate(taps) if value), 0)


def profile(taps, write=None):
    """Each rank is the least width of a linear bottleneck for the prefix."""
    matrix = influence(taps)
    active = [effective(t) for t in taps]
    ranks = [rank(matrix[: k * len(taps)]) for k in HORIZONS]
    if ranks != [sum(min(d, k) for d in active) for k in HORIZONS]:
        raise ArithmeticError("prefix rank mismatch")
    result = {"history_width": len(matrix[0]), "active": active, "ranks": ranks}
    if write is not None:
        projected = multiply(matrix, write)
        width = len(write[0])
        latent_rank = rank(write)
        dims = [rank(projected[: k * len(taps)]) for k in HORIZONS]
        if any(d > min(r, latent_rank) for d, r in zip(dims, ranks, strict=True)):
            raise ArithmeticError("rank increased under restriction")
        result.update(
            {
                "coefficients": width,
                "dense_entries": len(write) * width,
                "nonzero_entries": sum(bool(v) for row in write for v in row),
                "write_rank": latent_rank,
                "effective_ranks": dims,
            }
        )
    return result


def collision(taps):
    """Two histories with identical first effects but distinct second effects."""
    a, b, c = map(F, taps)
    if not a and not b:
        return None
    delta = [-b, a, 0] if a else [0, -c, b]
    x = [F(1), F(-1), F(2)]
    y = [v + d for v, d in zip(x, delta, strict=True)]
    matrix = influence([taps])
    u, v = ([dot(row, z) for row in matrix] for z in (x, y))
    if u[0] != v[0] or u[1] == v[1]:
        raise ArithmeticError("invalid collision")
    return {"histories": [x, y], "effects": [u, v]}


def basis(channels, position, weights):
    """Embed a fixed channel-by-coefficient basis at one position."""
    if len(weights) != channels or not 0 <= position < 3:
        raise ValueError("invalid basis")
    return [
        list(row) if t == position else [0] * len(row)
        for row in weights
        for t in range(3)
    ]


def examples():
    # Fixed examples of a learned linear parameterization, not fitted weights.
    full = [(1, 2, -1)] * 6
    mixed = [(1, 2, -1), (2, 0, 1), (0, 1, 2), (0, -2, 1), (0, 0, 3), (0, 0, 0)]
    eye = [[int(i == j) for j in range(6)] for i in range(6)]
    narrow = [[1, i, i * i] for i in range(6)]
    redundant = [[*row, row[0] - row[1]] for row in narrow]
    spread = [[int(i == j) for j in range(3)] for _ in range(6) for i in range(3)]
    cases = {
        "oldest_six": (full, basis(6, 0, eye)),
        "oldest_three": (full, basis(6, 0, narrow)),
        "oldest_redundant": (full, basis(6, 0, redundant)),
        "oldest_mixed": (mixed, basis(6, 0, narrow)),
        "newest_mixed": (mixed, basis(6, 2, narrow)),
        "all_slots_shared": (full, spread),
    }
    return {
        name: {"taps": taps, "basis": write, **profile(taps, write)}
        for name, (taps, write) in cases.items()
    }


def audit():
    counts = Counter()
    for taps in product((-1, 0, 1), repeat=3):
        dims = tuple(profile([taps])["ranks"])
        if (collision(taps) is not None) != (dims[1] > dims[0]):
            raise ArithmeticError("inconsistent witness")
        counts[dims] += 1
    points = ((F(1, 2), -1, 2), (0, F(-1, 3), 2), (0, 0, 1), (0, 0, 0))
    return {
        "horizons": HORIZONS,
        "grid": [{"ranks": r, "count": k} for r, k in sorted(counts.items())],
        "single": [
            {"taps": t, "collision": collision(t), **profile([t])} for t in points
        ],
        "multi": examples(),
    }


if __name__ == "__main__":
    print(json.dumps(audit(), sort_keys=True, default=str))
