"""R6309. Lock ten choices for each possible history before querying the new tools."""

import json

import numpy as np
import rtm_repair_offset_data as data
import rtm_repair_offset_run as run
import rtm_repair_scope_policy as scope

io = data.io
PINS = data.PINS
DEST = data.file(6309, "policy")
NAMES = scope.NAMES
ARMS = (*run.ARMS, "off", "direct", "subtract", "half", "linear", "tanh")
margin = scope.margin


def combine(u, raw, trust):
    # Keep the original activation score in the definition of the learned gain.
    current = margin(raw["logits"][:96].astype(float).reshape(48, 2, 2))
    internal = margin(u["logits"]) - current[:, None, None]
    w = np.stack([trust, 1 - trust], -1)
    signs = u["link"][None, :, :, None] * w[:, None, None]
    direct = []
    for factor in (0.0, 1.0, 0.5):
        per_channel = current[:, None] - factor * u["features"][:, :, 1]
        direct.append((per_channel[None, :, None, None] * signs).sum(-1))
    off = np.broadcast_to(current[:, None, None], direct[0].shape)
    scores = np.concatenate([internal, np.stack([off, *direct], 1), u["external"]], 1)
    if scores.shape != (2, len(ARMS), 48, 4, 64) or not np.isfinite(scores).all():
        raise ValueError("Invalid choice grid")
    return scores


def models(i, name):
    raw = io.load(data.file(6305 + i, name), PINS[6305 + i])
    path = data.file(6307 + i, "apply-" + name)
    u = io.load(path, PINS[6307 + i])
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
        "run": 6309,
        "registration": data.REG,
        "models": NAMES,
        "arms": ARMS,
        "sources": [PINS[k] for k in (6274, 6305, 6306, 6307, 6308)],
        "layout": "Signed score and selected inspection by model, seed, method, ticket, linkage, history. A negative score selects operation 1.",
    }, {"scores": scores, "choice": (scores < 0).astype(np.int8)}


if __name__ == "__main__":
    io.save(DEST, *report())
