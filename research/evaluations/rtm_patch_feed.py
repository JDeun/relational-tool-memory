"""R6005. Two possible role observations, identical neutral queries, fixed writers."""

import json

import numpy as np
import rtm_polar_plan as source

d = source.d
REG = "9563b41c1d2a70b85e1a5dcb14573a94e1d6ebc0"
DEST = d.file(6005, "patch-feed")
PROMPTS = (
    "Which endpoint changed?\nA. sender\nB. receiver\nAnswer:",
    "Which endpoint changed?\nA. receiver\nB. sender\nAnswer:",
)


def update(role):
    if not np.isfinite(role).all() or np.any(abs(role) > 1):
        raise ValueError("Invalid role score")
    z = 0.5 * np.tanh(4 * role)
    belief = np.array([-0.8, 0.8])[:, None]
    posterior = (z + belief) / (1 + belief * z)
    return z, posterior


def report():
    v = d.io.load(source.DEST, d.PINS[6002])
    np.testing.assert_array_equal(v["words"][0, ..., 1], v["words"][1, ..., 1])
    event = v["words"][0, ..., 1].reshape(-1)
    fields = {"prompts": np.array(PROMPTS)}
    revisions = []
    for i, name in enumerate(d.feed.MODELS):
        role = v["axes"][i, 0, :, 0, :, 0].reshape(-1)
        z, a = update(role)
        f = d.file(5979 + i, "binding-" + name)
        g = d.io.load(f, d.PINS[5979 + i])
        revisions.append(json.loads(f.read_text())["revision"])
        fields[name + "_directions"] = g["directions"]
        fields[name + "_axes"] = np.stack([a, np.broadcast_to(event, a.shape)], -1)
        fields[name + "_prior"] = z
    return {
        "run": 6005,
        "registration": REG,
        "models": d.feed.MODELS,
        "revisions": revisions,
        "sources": [d.PINS[n] for n in (5979, 5980, 6002)],
        "layout": "Axes: hypothetical bit, reordered notice in two fields, (posterior role, literal event). No outcomes.",
    }, fields


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    d.io.save(DEST, *report())
