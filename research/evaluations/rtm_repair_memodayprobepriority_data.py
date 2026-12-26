"""R9612. Spend fixed probes first where source choice could change more answers."""

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaymixgain_fit as base
from rtm_prefix_locks import PINS

REG = "d1eecaabd561dc22c2931a34cda688e2a655985f"
NAMES = ("data", "measure", "policy", "score", "verify")
ARMS = (
    "priority",
    "random",
    "prior",
    "priorityX",
    "priorityZ",
    "priorityAvgX",
    "priorityAvgZ",
    "priorityPost",
    "randomX",
)


def file(n, label):
    if n not in range(9612, 9617) or label != NAMES[n - 9612]:
        raise ValueError("Unexpected priority stage")
    return (
        io.ROOT
        / f"rtm-autoresearch-{n}-prefix-repair-memodayprobepriority-{label}.json"
    )


def read(n):
    return io.load(file(n, NAMES[n - 9612]), PINS[n])


def priority(prob, scores):
    if (
        prob.shape != (2, 16, 16)
        or scores.shape != (2, 26, 3, 16, 16)
        or not ((prob >= 0) & (prob <= 1)).all()
        or not np.isfinite(scores).all()
    ):
        raise ValueError("Expected graded probabilities and paired response grids")
    x = scores[:, 5] > 0
    return (prob * (x[:, 0] != x[:, 2])).sum(-1)


def report():
    data = base.read(9599)
    return {
        "run": 9612,
        "registration": REG,
        "sources": [PINS[9599]],
        "layout": "Per model and context, sum relevance over items whose graded plain X prediction changes with the selected source. No answer labels, no history. Descending, random tie resolution.",
    }, {"priority": priority(data["prob"], data["scores"])}


if __name__ == "__main__":
    io.save(file(9612, "data"), *report())
