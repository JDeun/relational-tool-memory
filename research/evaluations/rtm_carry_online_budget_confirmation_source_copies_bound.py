"""R5750. Exact conditional risk when receipts share an origin."""

from fractions import Fraction as F
from itertools import product
from math import prod

import numpy as np
import rtm_carry_online_budget_confirmation_source_service_replay as prior

score = prior.score
REG = "f78ef60eeaa426e84d54de98079872a684f5eec1"
DEST = score.path(5750, "copies_bound")
NAMES = ("oldOnly", "rows", "equalReliability", "source")
COPIES = (1, 3, 5)
SIGNALS = tuple(product(range(2), repeat=4))
RELIABILITY = (F(3, 4), F(4, 5), F(4, 5), F(4, 5))
HALF = F(1, 2)
MARGIN = F(1, 1000)
KEYS = ("run", "registration", "arms", "copies", "fields", "checks")


def joint(bits, z):
    return HALF * prod(
        r if b == z else 1 - r for b, r in zip(bits, RELIABILITY, strict=True)
    )


def posterior(bits, odds):
    odds1 = prod(r if b else 1 / r for b, r in zip(bits, map(F, odds), strict=True))
    return odds1 / (odds1 + 1)


def predict(bits, replicas):
    return tuple(
        posterior(bits, odds)
        for odds in (
            (3, 1, 1, 1),
            (3**3, 4**replicas, 4, 4),
            (4, 4, 4, 4),
            (3, 4, 4, 4),
        )
    )


def report():
    mass = [(joint(x, 0), joint(x, 1)) for x in SIGNALS]
    assert sum(a + b for a, b in mass) == 1
    truth = [b / (a + b) for a, b in mass]
    floor = sum(a * b / (a + b) for a, b in mass)
    predictions = [[predict(x, k) for x in SIGNALS] for k in COPIES]
    scores = []
    for rows in predictions:
        result = []
        for p in zip(*rows, strict=True):
            risk = sum(
                a * q**2 + b * (1 - q) ** 2 for (a, b), q in zip(mass, p, strict=True)
            )
            acc = sum(
                a if q < HALF else b if q > HALF else (a + b) * HALF
                for (a, b), q in zip(mass, p, strict=True)
            )
            excess = sum(
                (a + b) * (q - r) ** 2
                for (a, b), q, r in zip(mass, p, truth, strict=True)
            )
            assert excess == risk - floor
            result.append((risk, acc, excess))
        scores.append(result)
    changes = [
        max(
            max(column) - min(column)
            for column in zip(
                *(tuple(row[j] for row in rows) for rows in predictions), strict=True
            )
        )
        for j in range(len(NAMES))
    ]
    gap = scores[COPIES.index(3)][1][0] - scores[COPIES.index(3)][3][0]
    room = scores[COPIES.index(3)][3][2]
    doc = {
        "run": 5750,
        "registration": REG,
        "arms": NAMES,
        "copies": COPIES,
        "checks": (0, 3, 3, 3),
        "fields": ("brier", "accuracy", "excess"),
        "margin": float(MARGIN),
        "exactFloor": str(floor),
        "floor": float(floor),
        "directRoom": float(room),
        "suitableForSuperiority": room >= MARGIN,
        "gap": float(gap),
        "maxChange": list(map(float, changes)),
        "scores": np.asarray(scores, dtype=float).tolist(),
        "passed": gap >= MARGIN and changes[-1] == 0,
        "axes": {
            "mass": "signal pattern, Z",
            "scores": "copies, arm, field",
            "predictions": "copies, signal pattern, arm",
            "signals": "O A B C",
        },
    }
    arrays = {"signals": np.array(SIGNALS)}
    for k, v in (
        ("mass", mass),
        ("predictions", predictions),
        ("scores", scores),
        ("maxChange", changes),
    ):
        arrays[k] = np.asarray(v, dtype=float)
        arrays[k + "Fraction"] = np.asarray(v, dtype=str)
    return doc, arrays


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    score.source.store_results(*report(), DEST, KEYS)
