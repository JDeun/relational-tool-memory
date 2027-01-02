"""R7512. Lock joint versus added effects at identical hidden states."""

import numpy as np
import rtm_repair_memobranch_data as src
from rtm_repair_memobind_policy import choose, gap

io, PINS = src.io, src.PINS
REG = "53d7bf74bed82cedfd3900f08f747f4a1f79379a"
METHODS = (
    "joint",
    "addition",
    "episode",
    "relation",
    "half interaction",
    "half episode",
)


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memojoint-{label}.json"


DEST = file(7512, "policy")


def read(r):
    x = r["logits"]
    if x.shape != (13, 2, 1024, 2) or not np.array_equal(x[0, 0], x[0, 1]):
        raise ValueError("Invalid baseline")
    g = gap(x.reshape(13, 2, 32, 2, 4, 2, 2, 2)).transpose(0, 2, 3, 4, 5, 1)
    g = np.take(g, [0, 3], axis=3)
    j, e, b = (g[i] - g[0] for i in (1, 11, 12))
    return np.stack([j, e + b, e, b, (j + e + b) / 2, e / 2 + b], -1)


def policy(raw, locked):
    margins = np.stack([read(r) for r in raw])
    votes = choose(margins)
    paths = locked["paths"][..., 0].reshape(2, 32, 2, 4, 2, 2)
    channel = locked["channels"].reshape(2, 32, 2, 4, 2, 2, 2)
    if not np.array_equal(paths[:, :, :, [0, 3]], votes[..., 0]) or not np.array_equal(
        channel[:, :, :, [0, 3]], votes[..., 2:4]
    ):
        raise ValueError("Different intervention, request or display order")
    return {"votes": votes, "margin": margins, "methods": np.array(METHODS)}


def report():
    raw = [io.load(src.file(n, m), PINS[n]) for n, m in enumerate(src.MODELS, 7504)]
    z = io.load(src.file(7506, "policy"), PINS[7506])
    return {
        "run": 7512,
        "registration": REG,
        "sources": [PINS[n] for n in (7504, 7505, 7506)],
        "layout": "Function-only choices and paired logit increments. Joint, sum, episode, relation, half interaction, half episode.",
    }, policy(raw, z)


if __name__ == "__main__":
    io.save(DEST, *report())
