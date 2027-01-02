"""R9636. Cross the historical and observed directions with the estimated explanation."""

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaycausewrite_data as original
from rtm_prefix_locks import PINS
from rtm_repair_memodayresolve_policy import choose

REG = "dfd7b4503ef87c330fccda8a37ca29b3be0f3865"
NAMES = ("policy", "score", "verify")
READERS = (0, 3, 4)
EFFECTS = ("A-D", "A-B", "A-C", "C-D", "B-D", "A-B-C+D")


def file(n, label):
    if n not in range(9636, 9639) or label != NAMES[n - 9636]:
        raise ValueError("Unexpected factorial source stage")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodaycausefact-{label}.json"


def read(n):
    return io.load(file(n, NAMES[n - 9636]), PINS[n])


def cross(hard, past, bank):
    if any(
        x.shape != hard.shape or x.dtype != np.uint8 or x.max() > 2
        for x in (hard, past, bank)
    ):
        raise ValueError("Three levels required for each route")
    return np.stack((bank * 3 + hard, bank * 3 + past, 6 + hard, 6 + past))


def report():
    source = original.read(9624)
    data = original.read(9618)
    groups = choose(
        data["old"], *(data[k][..., 4, :] for k in ("site", "reply", "prob"))
    )["groups"]
    return {
        "run": 9636,
        "registration": REG,
        "sources": [PINS[n] for n in (9618, 9624, 9631)],
        "readers": READERS,
        "effects": EFFECTS,
        "layout": "Use each sealed score tensor (full or selectively masked). Index the flattened bank and source by A observed, B old source only, C pooled bank only, D old source and pooled. Evidence groups from probes relative to history. No endpoint labels.",
    }, {
        "positions": cross(source["ticks"], source["prior"], source["cause"]),
        "groups": groups,
    }


if __name__ == "__main__":
    io.save(file(9636, "policy"), *report())
