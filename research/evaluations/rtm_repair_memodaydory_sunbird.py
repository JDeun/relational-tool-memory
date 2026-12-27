"""SUNBIRD. Compare full state, transposed read and a coordinate-only shortcut.

An exact rational model of one head, not a Dory checkpoint. The two
directions only receive the same public input stream and query index.
"""

import json
from fractions import Fraction as Q
from itertools import product
from random import Random

DECAY = Q(3, 4)
FAMILIES = ("first", "cycle", "dense")
SEED = 4201401
WIDTH = 2


def axis(d, j):
    return tuple(int(i == j) for i in range(d))


def draw(rng, family, d, steps):
    def signs(width):
        return tuple(rng.choice((-1, 1)) for _ in range(width))

    def key(i):
        if family == "first":
            return axis(d, 0)
        if family == "cycle":
            return axis(d, i % d)
        if family == "dense":
            return signs(d)
        raise ValueError(family)

    return tuple(
        tuple((key(3 * t + j), signs(WIDTH)) for j in range(3)) for t in range(steps)
    )


def dot(x, y):
    return sum(a * b for a, b in zip(x, y, strict=True))


def forward(stream, d):
    state = [[Q(0)] * WIDTH for _ in range(d)]
    for token in stream:
        state = [[x * DECAY for x in row] for row in state]
        for u, v in token:
            scale = 2 * dot(u, u)
            for j in range(WIDTH):
                a = (v[j] - sum(u[i] * state[i][j] for i in range(d))) / scale
                for i in range(d):
                    state[i][j] += u[i] * a
    return tuple(map(tuple, state))


def project(stream, index):
    row = [Q(0)] * WIDTH
    for token in stream:
        row = [DECAY * x for x in row]
        for u, v in token:
            b = Q(u[index], 2 * dot(u, u))
            row = [x + b * (y - u[index] * x) for x, y in zip(row, v, strict=True)]
    return tuple(row)


def backward(stream, d, index):
    q = list(map(Q, axis(d, index)))
    out = [Q(0)] * WIDTH
    active = 1
    for token in reversed(stream):
        for u, v in reversed(token):
            b = dot(q, u) / (2 * dot(u, u))
            for j in range(WIDTH):
                out[j] += b * v[j]
            q = [x - b * y for x, y in zip(q, u, strict=True)]
            active = max(active, sum(x != 0 for x in q))
        q = [DECAY * x for x in q]
    return tuple(out), active


def ambiguity():
    # Identical first coordinate, different last. Same query selector in both worlds.
    states = [forward((((axis(2, 1), (s, s)),) * 3,), 2) for s in (-1, 1)]
    if states[0][0] != states[1][0] or states[0][1] == states[1][1]:
        raise ArithmeticError("no witness")
    return [[[str(x) for x in row] for row in state] for state in states]


def trial(stream, d, index):
    state = forward(stream, d)
    exact, active = backward(stream, d, index)
    if state[index] != exact:
        raise ArithmeticError("direct and recurrent disagree")
    return {
        "query": index,
        "direct": True,
        "restricted": project(stream, index) == state[index],
        "active": active,
    }


def study():
    rng = Random(SEED)
    rows = []
    summary = {}
    for family in FAMILIES:
        results = []
        for d, n in product((2, 4, 8, 16), (1, 4, 16)):
            stream = draw(rng, family, d, n)
            checks = [trial(stream, d, j) for j in (0, d - 1)]
            results.extend(checks)
            rows.append(
                {
                    "family": family,
                    "d": d,
                    "n": n,
                    "queries": checks,
                    "state": WIDTH * d,
                    "vector": d,
                    "accumulator": WIDTH,
                    "retainedDenseStream": 3 * n * (d + WIDTH),
                }
            )
        summary[family] = {
            "tests": len(results),
            "direct": sum(t["direct"] for t in results),
            "restricted": sum(t["restricted"] for t in results),
            "maxActive": max(t["active"] for t in results),
        }
    return {
        "summary": summary,
        "rows": rows,
        "witness": ambiguity(),
        "seed": SEED,
        "note": "Exact read ties disqualify this method. Counts are per one query, scalar slots for mathematical state, vector and two output sums. Dense stream slots count key/value storage only if not already available for backward access. They exclude encoding, scratch, weights, history and recomputation. No timing or RSS claim.",
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, separators=(",", ":")))
