"""R6096. Unlabelled queries for twelve genuinely new pairs of functions."""

import json

import numpy as np
import rtm_repair_data as base
import rtm_repair_fresh_text as text
import rtm_repair_fresh_values as values
from rtm_prefix_locks import PINS

REG = "1dbd6317012523d28d6b0bf65893b39792055f38"
io = base.io
file = base.file
MODELS = base.MODELS
DEST = file(6096, "fresh")
N = 12


def tools():
    items = values.pairs() + text.pairs()
    seen = {op[0] for pair in base.tools() for op in pair}
    for pair in items:
        if len(pair) != 2:
            raise ValueError("Incomplete pair")
        for name, _, inputs in pair:
            if name in seen or len(inputs) != 6 or len(set(map(repr, inputs))) != 6:
                raise ValueError(f"Repeated operation or input for {name}")
            seen.add(name)
    if len(items) != N:
        raise ValueError("Wrong pair count")
    return items


def schedule():
    rng = np.random.default_rng(609601)
    return np.stack([rng.permutation(4) for _ in range(N)])


def report():
    v = base.cases(tools(), schedule())
    versions = []
    for i, name in enumerate(MODELS):
        path = file(6082 + i, "fit-" + name)
        trained = io.load(path, PINS[6082 + i])
        v[name + "_directions"] = trained["directions"]
        versions.append(json.loads(path.read_text())["revision"])
    return {
        "run": 6096,
        "registration": REG,
        "sources": [PINS[6082], PINS[6083]],
        "revisions": versions,
        "layout": "Two past incidents, then four shuffled queries per pair. Last axis is option order. Frozen write directions. No current labels, probe results or mask assignments.",
    }, v


if __name__ == "__main__":
    io.save(DEST, *report())
