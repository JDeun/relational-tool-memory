"""R6333. Lock ten choices for each possible history before querying the new tools."""

import json

import numpy as np
import rtm_repair_follow_data as data
import rtm_repair_offset_run as run
import rtm_repair_scope_policy as scope
from rtm_repair_offset_policy import combine

io = data.io
PINS = data.PINS
DEST = data.file(6333, "policy")
NAMES = scope.NAMES
ARMS = (*run.ARMS, "off", "direct", "subtract", "half", "linear", "tanh")
margin = scope.margin


def models(i, name):
    raw = io.load(data.file(6329 + i, name), PINS[6329 + i])
    path = data.file(6331 + i, "apply-" + name)
    u = io.load(path, PINS[6331 + i])
    meta = json.loads(path.read_text())
    if tuple(m["seed"] for m in meta["details"]) != run.SEEDS:
        raise ValueError("Seeds")
    for m in meta["details"]:
        if (
            m["gap"] > 0.001
            or m["ratio"] > 0.10001
            or m["live"][0] != 24
            or m["live"][1] > 0.001
        ):
            raise ValueError("Inexact model replay")
    if (
        u["ordinary_flipCount"][:, 1].any()
        or u["ordinary_maxLogit"][:, 1].max() > 0.001
    ):
        raise ValueError("General control failed")
    return raw, u


def report():
    b = io.load(scope.previous.train.DEST, PINS[6274])
    outputs = []
    for i, name in enumerate(NAMES):
        raw, u = models(i, name)
        outputs.append(combine(u, raw, b["probability"][:, 0]))
    scores = np.stack(outputs)
    return {
        "run": 6333,
        "registration": data.REG,
        "models": NAMES,
        "arms": ARMS,
        "sources": [PINS[k] for k in (6274, 6329, 6330, 6331, 6332)],
        "layout": "Signed score and selected inspection by model, seed, method, ticket, linkage, history. A negative score selects operation 1.",
    }, {"scores": scores, "choice": (scores < 0).astype(np.int8)}


if __name__ == "__main__":
    io.save(DEST, *report())
