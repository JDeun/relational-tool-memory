"""R9112. Every possible path of three serial diagnostic policies."""

from itertools import product

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaydoublecheck_data as base
from rtm_prefix_locks import PINS
from rtm_repair_memodaydoublecheck_policy import index, inspect

REG = "8f2281b7e9da47eb6151564a18d50330ad880664"
NAMES = ("paths", "schedule", "verify")
CAPS = (1, 2, 4, 7, 8)


def file(n, label):
    if n not in range(9112, 9115) or label != NAMES[n - 9112]:
        raise ValueError("Unknown schedule result")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodaywaitproof-{label}.json"


def read(n):
    return io.load(file(n, NAMES[n - 9112]), PINS[n])


def generate(plan):
    # Site identity is exchanged within and across groups. All historical
    # actions are normalized to zero. Each recorded response is a change bit.
    groups = np.arange(64).reshape(8, 8)
    past = np.zeros(64, int)
    table = index(plan)
    log = np.empty((3, 256, 8, 2), np.int16)
    decision = np.empty((3, 256, 64), np.int8)
    weights = np.empty((3, 3, 256), np.int64)
    denominator = 2 * 8**8
    for i, bits in enumerate(product((0, 1), repeat=8)):
        for j, a in enumerate((0, 1, 3)):
            stream = iter(bits)
            out, trace = inspect(
                past, groups, table, lambda _i, stream=stream: next(stream), a
            )
            decision[j, i] = out
            log[j, i] = trace
            for h, num in enumerate((2, 1, 3)):
                same = ind = 1
                seen = {}
                for site, bit in trace:
                    chance = num if bit else 8 - num
                    ind *= chance
                    key = site // 8
                    if key not in seen:
                        seen[key] = bit
                        same *= chance
                    else:
                        same *= 8 if seen[key] == bit else 0
                weights[j, h, i] = same + ind
    if not (weights.sum(-1) == denominator).all():
        raise ValueError("Missing response path mass")
    return {
        "log": log,
        "decision": decision,
        "weights": weights,
        "denominator": np.array(denominator),
    }


def report():
    return {
        "run": 9112,
        "registration": REG,
        "sources": [PINS[9093]],
        "layout": "Adaptive, share, confirm once. For each possible eight-bit transcript, log the site and response and final changes. Weights by policy, rate (25%, 12.5%, 37.5%), path. Equal mixture and a shared integer denominator.",
    }, generate(base.read(9093))


if __name__ == "__main__":
    io.save(file(9112, "paths"), *report())
