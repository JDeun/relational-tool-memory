"""R6344. Save midpoint and existing choices before rescoring development reports."""

import json

import numpy as np
import rtm_repair_follow_data as data
import rtm_repair_follow_policy as previous
import rtm_repair_midpoint_run as run
import rtm_repair_scope_policy as scope
from rtm_repair_offset_policy import combine

io = data.io
PINS = data.PINS


def file(n, label):
    return run.path(io.ROOT, n, label)


DEST = file(6344, "policy")
NAMES = scope.NAMES
ARMS = (
    "centered",
    "episode",
    "relation",
    "linear",
    "tanh",
    *("previous-" + k for k in previous.ARMS),
)
margin = scope.margin


def models(i, name):
    raw = io.load(data.file(6329 + i, name), PINS[6329 + i])
    path = file(6342 + i, "apply-" + name)
    u = io.load(path, PINS[6342 + i])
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
    orig = io.load(previous.DEST, PINS[6333])["scores"]
    outputs = []
    for i, name in enumerate(NAMES):
        raw, u = models(i, name)
        part = combine(u, raw, b["probability"][:, 0])
        np.testing.assert_allclose(
            part[:, [1, 4, 5, 6, 7]], orig[i][:, [1, 4, 5, 6, 7]], rtol=0, atol=0.00001
        )
        outputs.append(np.concatenate([part[:, [0, 2, 3, 8, 9]], orig[i]], 1))
    scores = np.stack(outputs)
    return {
        "run": 6344,
        "registration": run.REG,
        "models": NAMES,
        "arms": ARMS,
        "sources": [PINS[k] for k in (6274, 6329, 6330, 6333, 6342, 6343)],
        "layout": "Signed score and selected inspection by model, seed, method, ticket, linkage, history. A negative score selects operation 1.",
    }, {"scores": scores, "choice": (scores < 0).astype(np.int8)}


if __name__ == "__main__":
    io.save(DEST, *report())
