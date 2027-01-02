"""RAVEN. Six evidence coordinates and an exact two-case moment readout."""

import json
import sys
from fractions import Fraction as F
from pathlib import Path

import rtm_repair_memodaydory_finch as finch
from rtm_repair_memodaydory_wren import reliability

# WREN labels subsets of (X,Y,R,T) by bits 1,2,4,8.
AXES = (1 | 4, 2 | 4, 4)  # I = XR, J = YR, W = R
SWITCH = 8
PAIRS = ((-1, -1), (-1, 1), (1, -1), (1, 1))


def weight(port):
    return port["sign"] * (2 * reliability(port) - 1)


def encode(fit, q, h):
    """Turn observations into means of I,J,W,T, signed U evidence and link."""
    ports = fit["ports"]
    if len(h) != 6 or h[-1] not in (0, 1) or not 0 < q < 1:
        raise ValueError("invalid history or switch prior")
    first = {p["mask"]: weight(p) * h[i] for i, p in enumerate(ports[:3])}
    if set(first) != set(AXES) or ports[3]["mask"] != SWITCH:
        raise ValueError("learned ports do not identify the initial axes and switch")
    a, b, c = (first[axis] for axis in AXES)
    prior = 1 - 2 * F(q)
    evidence = weight(ports[3]) * h[3]
    d = (prior + evidence) / (1 + prior * evidence)
    e = weight(ports[4]) * h[4]
    return a, b, c, d, e, F(2 * h[5] - 1)


def update(moments, port, strength):
    """Multiply one axis by 1 + strength * axis, retaining its mass and moment."""
    index = AXES.index(port["mask"] ^ SWITCH)
    s, m = moments[index]
    out = list(moments)
    out[index] = (s + strength * m, m + strength * s)
    return out


def pairs(moments):
    """Four times each answer mass from 1, IW, JW and IJ."""
    (si, mi), (sj, mj), (sw, mw) = moments
    total = si * sj * sw
    x_mean = mi * sj * mw
    y_mean = si * mj * mw
    xy_mean = mi * mj * sw
    return [total + x * x_mean + y * y_mean + x * y * xy_mean for x, y in PAIRS]


def masses(fit, state):
    """Return P(X,Y) and P(X,Y,reply) for D, V, K in FINCH column order."""
    scalar = float if any(isinstance(v, float) for v in state) else F
    a, b, c, d, e, link = map(scalar, state)
    ports = fit["ports"]
    checks = [(port, scalar(weight(port))) for port in ports[5:]]
    out = [[scalar(0) for _ in PAIRS] for _ in range(7)]
    for t in (-1, 1):
        prior = 1 + d * t
        base = update([(1, a), (1, b), (1, c)], ports[4], t * e)
        for j, mass in enumerate(pairs(base)):
            out[0][j] += prior * mass
        for i, (port, w) in enumerate(checks):
            if i == 0 and link > 0:
                continue
            for row, reply in enumerate((-1, 1), start=1 + 2 * i):
                after = update(base, port, t * reply * w)
                for j, mass in enumerate(pairs(after)):
                    out[row][j] += prior * mass / 2
    if link > 0:
        # Replay observed U, with its original polarity. If evidence was erased,
        # neither sign can be recovered and the replay supplies no information.
        observed = e * ports[4]["sign"]
        if observed:
            out[1 + int(observed > 0)] = out[0].copy()
        else:
            for row in (1, 2):
                out[row] = [mass / 2 for mass in out[0]]
    # Moment cancellation near a deterministic answer may round zero below zero.
    if scalar is float:
        out = [[max(0.0, value) for value in row] for row in out]
    scale = sum(out[0])
    if scale <= 0:
        raise ValueError("zero history mass")
    return [[mass / scale for mass in row] for row in out]


def verify(item):
    """Check the learned product teacher on every registered training history."""
    fit, teacher = item["fit"], item["teacher"]
    if not item["seed"] == fit["seed"] == teacher["seed"]:
        raise ValueError("inconsistent device identifiers")
    histories = zero_rows = 0
    for q in finch.TRAIN:
        rows = teacher["grids"]["product"][str(q)]
        for h, row in zip(finch.HISTORIES, rows, strict=True):
            if tuple(row["history"]) != h:
                raise ValueError("unexpected teacher history order")
            actual = masses(fit, encode(fit, q, h))
            scale = sum(row["mass"][0])
            expected = [[F(x, scale) for x in branch] for branch in row["mass"]]
            if actual != expected:
                raise ArithmeticError(f"teacher mismatch at q={q}, h={h}")
            if any(x < 0 for branch in actual for x in branch):
                raise ArithmeticError("negative probability")
            if h[-1] and any(actual[1 + int(h[4] < 0)]):
                raise ArithmeticError("impossible copy received mass")
            histories += 1
            zero_rows += sum(sum(branch) == 0 for branch in actual)
    return {
        "seed": item["seed"],
        "histories": histories,
        "zero_rows": zero_rows,
        "exact_cells": histories * 7 * 4,
    }


if __name__ == "__main__":
    items = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    print(json.dumps([verify(item) for item in items], sort_keys=True, indent=2))
