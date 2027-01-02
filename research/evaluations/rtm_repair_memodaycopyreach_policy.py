"""R9474. Map the six trust estimates into actual discrete addresses."""

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaycopybound_theory as prior
from rtm_prefix_locks import PINS

REG = "555c69543bfff72037ba18c9c161b9bb6e0b496c"
NAMES = ["policy", "score", "verify"]


def file(n, label):
    if n not in range(9474, 9477) or label != NAMES[n - 9474]:
        raise ValueError("Unexpected stage")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodaycopyreach-{label}.json"


def read(n):
    return io.load(file(n, NAMES[n - 9474]), PINS[n])


ARMS = ("shift", "post", "logit", "avgX")


def assign(p, old):
    if not np.all((p >= 0) & (p <= 1)) or not np.isin(old, (-1, 1)).all():
        raise ValueError("Invalid history or probability")
    left = np.where(old[:, None, None, None, None, :] > 0, 1 - p, p)
    return np.rint(8 * left).astype(np.uint8)


def report():
    raw = prior.read(9470)
    old = prior.read(9469)["old"]
    p = np.concatenate([raw["prob"], raw["candidateProb"][..., None, :]], axis=-2)
    tick = assign(p, old)
    if not np.array_equal(tick[:, :, :, :2], tick[:, :, :, 2:]):
        raise ValueError("Tick replay failed")
    delta = np.abs(p[:, :, :, 1] - p[:, :, :, 1, -1:, :])
    changed = tick[:, :, :, 1] != tick[:, :, :, 1, -1:, :]
    return {
        "run": 9474,
        "registration": REG,
        "sources": [PINS[k] for k in (9469, 9470, 9473)],
        "layout": "History, world, twin, phase, reader, site. Mean absolute posterior change per site and different addresses per 32 versus bounded.",
    }, {
        "tick": tick,
        "delta": delta.mean((0, 2, 4)),
        "changed": changed.sum(-1).mean((0, 2)),
    }


if __name__ == "__main__":
    io.save(file(9474, "policy"), *report())
