"""FENNEL. Estimate a conditional event tree without seeing the simulator."""

import json
import sys
from fractions import Fraction as F
from itertools import product
from math import prod
from pathlib import Path

S = (-1, 1)
PAIRS = tuple(product(S, repeat=2))
CONTROLS = tuple(product(S, repeat=5))
HIST = CONTROLS
TRAIN = (F(1, 8), F(1, 2), F(7, 8))
ACTIONS = tuple(product(range(3), (1, -1)))
COST = F(1, 64)


def rates(data, mode="fit"):
    """Estimate emission probabilities from positive counts, smoothing only after pooling."""
    if mode not in ("fit", "unlinked", "all", "common", "reverse"):
        raise ValueError("unknown estimation model")
    stats = data["stats"]
    if len(stats) != len(CONTROLS):
        raise ValueError("bad controls")

    def rate(column, **terms):
        cells = [
            row
            for z, row in zip(CONTROLS, stats, strict=True)
            if all(z["xylcu".index(k)] == v for k, v in terms.items())
        ]
        return F(
            2 * sum(row[column] for row in cells) + 1,
            2 * sum(row[0] for row in cells) + 2,
        )

    linked = data["port"]
    forward = data["cause"] == "forward"
    if mode == "reverse":
        forward = not forward
    if mode == "common":
        forward = False

    def port(x, y, l, u, j, c):
        terms = {"x": x, "y": y}
        if mode == "all":
            terms.update(l=l, u=u, c=c)
        elif j == linked and mode != "unlinked":
            terms.update(l=l, u=u)
            if l == 1 and forward:
                terms.update(c=c)
        return rate(6 + j, **terms)

    return {
        (x, y, l): (
            tuple(rate(j, x=x, y=y) for j in (1, 2, 3, 4)),
            rate(5, l=l),
            {u: tuple(port(x, y, l, u, j, c) for j, c in ACTIONS) for u in S},
        )
        for x, y in PAIRS
        for l in S
    }


def masses(law, q, h, marker="learned"):
    """Rows are stop, then -/+ response masses per action. Columns index XY."""
    if not 0 < q < 1 or marker not in ("learned", "blind", "perfect", "reverse"):
        raise ValueError("unknown prior or marker")
    m = [[F(0)] * 4 for _ in range(13)]
    for k, (x, y) in enumerate(PAIRS):
        for l in S:
            first, sensor, z = law[x, y, l]
            if marker == "blind":
                sensor = F(1, 2)
            elif marker == "perfect":
                sensor = F(l > 0)
            elif marker == "reverse":
                sensor = 1 - sensor
            weight = (
                (q if l > 0 else 1 - q)
                * prod(
                    p if v > 0 else 1 - p
                    for v, p in zip(h, (*first, sensor), strict=True)
                )
                / 4
            )
            m[0][k] += weight
            for j, p in enumerate(z[h[3]]):
                m[1 + 2 * j][k] += weight * (1 - p)
                m[2 + 2 * j][k] += weight * p
    if any(
        [u + v for u, v in zip(m[i], m[i + 1], strict=True)] != m[0]
        for i in range(1, 13, 2)
    ):
        raise ArithmeticError("inconsistent branches")
    return m


def decide(m, passive=False):
    size = sum(m[0])
    if not size:
        raise ArithmeticError("unseen history")
    gains = [
        max(m[0]),
        *[max(m[i]) + max(m[i + 1]) - COST * size for i in range(1, 13, 2)],
    ]
    active = (0, 1, 3, 5) if passive else range(7)
    a = max(active, key=gains.__getitem__)
    return [a, *[max(range(4), key=v.__getitem__) for v in m]]


def grid(law, q, marker="learned", passive=False):
    total = 0
    out = []
    for h in HIST:
        m = masses(law, q, h, marker)
        total += sum(m[0])
        out.append({"h": list(h), "mass": m, "policy": decide(m, passive)})
    if total != 1:
        raise ArithmeticError("incorrect normalization")
    return out


def teach(data):
    law = rates(data)
    return {"seed": data["seed"], "grids": {str(q): grid(law, q) for q in TRAIN}}


if __name__ == "__main__":
    fits = json.loads(Path(sys.argv[1]).read_text())
    print(json.dumps([teach(d) for d in fits], default=str, sort_keys=True))
