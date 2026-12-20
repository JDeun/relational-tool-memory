"""R6352. Freeze policy scores and label-free bounds before the new probes."""

import json

import numpy as np
import rtm_repair_dual_data as data
import rtm_repair_dual_run as run
import rtm_repair_follow_score as previous
from rtm_repair_dual_bound import bound
from rtm_repair_offset_policy import margin

io = data.io
PINS = data.PINS
file = data.file
DEST = file(6352, "policy")
NAMES = ("qwen", "gemma")
ARMS = (
    *run.ARMS,
    "off",
    "raw",
    "subtract",
    "contrast",
    "sum",
    "ridge",
    "linear",
    "tanh",
)
EXTERNAL = tuple(range(6, len(ARMS)))


def models(i, name):
    raw = io.load(data.file(6348 + i, name), PINS[6348 + i])
    path = file(6350 + i, "apply-" + name)
    u = io.load(path, PINS[6350 + i])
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


def combine(u, raw, trust):
    current = margin(raw["logits"][:96].astype(float).reshape(48, 2, 2))
    internal = margin(u["logits"]) - current[:, None, None]
    w = np.stack([trust, 1 - trust], -1)
    signs = u["link"][None, :, :, None] * w[:, None, None]
    feature = u["features"]
    x, y = feature[..., 0], feature[..., 1]
    fused = x / u["scale"][:, 0] + y / u["scale"][:, 1]
    direct = []
    for per in (current[:, None], x, y, fused, u["ridge"][:, None]):
        direct.append((per[None, :, None, None] * signs).sum(-1))
    off = np.broadcast_to(current[:, None, None], direct[0].shape)
    scores = np.concatenate([internal, np.stack([off, *direct], 1), u["external"]], 1)
    if scores.shape != (2, len(ARMS), 48, 4, 64) or not np.isfinite(scores).all():
        raise ValueError("Unexpected policy")
    return scores


def report():
    a = io.load(data.DEST, PINS[6347])
    b = io.load(previous.probe.policy.scope.previous.train.DEST, PINS[6274])
    law = io.load(previous.ex.dev.DEST, PINS[6311])["law"]
    rates = io.load(previous.DEST, PINS[6339])["rates"]
    outputs = []
    for i, name in enumerate(NAMES):
        raw, u = models(i, name)
        outputs.append(combine(u, raw, b["probability"][:, 0]))
    scores = np.stack(outputs)
    choice = (scores < 0).astype(np.int8)
    disagreement, loose, tight = bound(choice, a["cases"], law, rates)
    return {
        "run": 6352,
        "registration": data.REG,
        "models": NAMES,
        "arms": ARMS,
        "sources": [PINS[k] for k in (6274, 6311, 6339, 6347, 6348, 6349, 6350, 6351)],
        "layout": "Signed score and chosen operation by model, seed, method, ticket, linkage and history. Upper bounds are computed without the held key. All methods have both prompts and both option orders.",
    }, {
        "scores": scores,
        "choice": choice,
        "disagreement": disagreement,
        "loose": loose,
        "tight": tight,
    }


if __name__ == "__main__":
    io.save(DEST, *report())
