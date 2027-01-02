"""FINCH. Plan a second check using estimated signs and half-count smoothing."""

import json
import sys
from fractions import Fraction as F
from itertools import product
from math import prod
from pathlib import Path

import rtm_repair_memodaydory_wren as w

HISTORIES = tuple(product(*[(-1, 1)] * 5, (0, 1)))
TRAIN = (F(1, 8), F(1, 2), F(7, 8))


def rates(fit, mode="product"):
    n = fit["counts"][0]
    if n < 1 or any(x != n for x in fit["counts"]):
        raise ValueError("balanced controls needed")
    if mode == "cells":
        return 2 * n + 2, [[n + s + 1 for s in r] for r in fit["sums"]]
    if mode != "product":
        raise ValueError("unknown estimate")
    total = sum(fit["counts"])
    den = 2 * total + 2

    def num(i, p):
        if p["total"] != total:
            raise ValueError("inconsistent counts")
        match = 2 * p["correct"] + 1
        return match if w.PRODUCTS[p["mask"]][i] * p["sign"] == 1 else den - match

    return den, [[num(i, p) for p in fit["ports"]] for i in range(16)]


def masses(law, q, h, link=None):
    """Return XY masses for stop and D-,D+,V-,V+,K-,K+."""
    den, table = law
    if not 0 < q < 1 or h[-1] not in (0, 1):
        raise ValueError("invalid prior or copy indicator")
    link = F(h[-1]) if link is None else F(link)
    if not 0 <= link <= 1:
        raise ValueError("invalid copy probability")
    out = [[0] * 4 for _ in range(7)]
    for i, ((x, y, _, t), row) in enumerate(zip(w.CONTROLS, table, strict=True)):
        j = 2 * int(x > 0) + int(y > 0)
        prior = q.numerator if t < 0 else q.denominator - q.numerator
        mass = prior * prod(
            p if s > 0 else den - p for s, p in zip(h[:5], row[:5], strict=True)
        )
        full = mass * den * link.denominator
        out[0][j] += full
        for a, p in enumerate(row[5:]):
            plus = p * link.denominator
            if a == 0:
                plus += link.numerator * ((den if h[4] > 0 else 0) - p)
            out[1 + 2 * a][j] += full - mass * plus
            out[2 + 2 * a][j] += mass * plus
    for i in (1, 3, 5):
        if [x + y for x, y in zip(out[i], out[i + 1], strict=True)] != out[0]:
            raise ArithmeticError("missing branch mass")
    return out


def decide(rows):
    scale = sum(rows[0])
    if not scale:
        raise ValueError("zero likelihood")
    answers = [max(range(4), key=row.__getitem__) for row in rows]
    best = [max(rows[0]), *[max(rows[j]) + max(rows[j + 1]) for j in (1, 3, 5)]]
    score = [v * 64 - scale * (j > 0) for j, v in enumerate(best)]
    action = max(range(4), key=score.__getitem__)
    force = max(range(1, 4), key=score.__getitem__)
    return {"answers": answers, "action": action, "force": force, "best": best}


def grid(law, q, link=None):
    records = []
    for h in HISTORIES:
        m = masses(law, q, h, link)
        choice = decide(m)
        if (
            h[-1]
            and link is None
            and (choice["action"] == 1 or sum(m[1 + int(h[4] < 0)]))
        ):
            raise ArithmeticError("linked copy received weight")
        records.append({"history": list(h), "mass": m, **choice})
    if (
        link is None
        and sum(sum(r["mass"][0]) for r in records) != 16 * q.denominator * law[0] ** 6
    ):
        raise ArithmeticError("incorrect total")
    return records


def prepare(fit):
    return {
        "seed": fit["seed"],
        "grids": {
            mode: {str(q): grid(rates(fit, mode), q) for q in TRAIN}
            for mode in ("product", "cells")
        },
    }


if __name__ == "__main__":
    print(
        json.dumps(
            [prepare(d) for d in json.loads(Path(sys.argv[1]).read_text())],
            sort_keys=True,
        )
    )
