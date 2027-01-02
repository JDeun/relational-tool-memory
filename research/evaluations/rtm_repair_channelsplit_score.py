"""R7178. Measure the held-out gate and average contribution across all term orders."""

from itertools import permutations

import numpy as np
import rtm_repair_channelsplit_policy as p

io, PINS = p.io, p.PINS
DEST = p.file(7178, "score")
LOCK = "01e25a72c77d5084d1140efc9425d86875e59c97ac3d8eb7788dd67eba44a1af"
COMMIT = "abf581082b5167dfeb9aadb03551b4a029007748"


def evaluate(choice, subset, close, index):
    if (
        choice.shape != (4, 128)
        or subset.shape != (32, 128)
        or close.shape != (128,)
        or close.dtype.kind != "b"
        or not np.isin(choice, (-1, 0, 1)).all()
        or not np.isin(subset, (-1, 0, 1)).all()
        or index.shape != (128, 3)
        or not np.isin(index[:, 1:], (0, 1)).all()
        or not np.array_equal(np.sort(index[:, 0]), np.repeat(np.arange(8), 16))
    ):
        raise ValueError("Invalid panel")
    truth = 1 - 2 * index[:, 2]
    hit = np.where(choice == 0, 0.5, choice == truth)
    gaps = hit[2] - hit[[0, 1, 3]]
    delta = gaps.mean(-1)
    leave = np.stack([gaps[:, index[:, 0] != k].mean(-1) for k in range(8)])
    scores = np.where(subset == 0, 0.5, subset == truth).mean(-1)
    orders = np.array(list(permutations(range(5))))
    path = np.cumsum(1 << orders, axis=1)
    jumps = np.diff(scores[path], axis=1, prepend=scores[0])
    credit = np.take_along_axis(jumps, np.argsort(orders, axis=1), axis=1).mean(0)
    if abs(credit.sum() - scores[-1] + 0.5) > 1e-12:
        raise ValueError("Missing term attribution")
    cells = np.array(
        [
            [
                keep.sum(),
                (choice[0, keep] != choice[1, keep]).sum(),
                int(2 * (hit[0, keep] - hit[1, keep]).sum()),
            ]
            for keep in (close, ~close)
        ]
    )
    return {
        "mean": hit.mean(1),
        "delta": delta,
        "leave": leave,
        "accepted": (delta >= 0.01) & (leave.min(0) > 0),
        "subset": scores,
        "credit": credit,
        "cells": cells,
    }


def report():
    if PINS[7177] != LOCK:
        raise ValueError("Gate or ablation changed")
    frozen = io.load(p.DEST, LOCK)
    results = []
    for j, (n, module) in enumerate(p.PANELS):
        index = io.load(module.src.DEST, PINS[n])["index"]
        results.append(
            evaluate(
                frozen["choice"][j], frozen["subset"][j], frozen["close"][j], index
            )
        )
    return {
        "run": 7178,
        "registration": p.REG,
        "sources": [LOCK, *[PINS[n] for n, _ in p.PANELS]],
        "freeze": LOCK,
        "commit": COMMIT,
        "methods": p.METHODS,
        "terms": p.TERMS,
        "layout": "Gaps against u, s and the reverse gate. Cells are close or strong, with ticket count, differing predictions and doubled hybrid minus learned hits. Credit is the average marginal accuracy over 120 orders, relative to ties. Only the final panel determines adoption.",
    }, {k: np.stack([r[k] for r in results]) for k in results[0]}


if __name__ == "__main__":
    io.save(DEST, *report())
