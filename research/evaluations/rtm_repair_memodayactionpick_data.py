"""R9256. Measure binary sensitivity of paired scores before picking an intervention."""

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaybundle_data as b  # noqa: F401
import rtm_repair_memodaycenterwrite_data as center
from rtm_prefix_locks import PINS
from rtm_repair_memodaywal_route import discover

REG = "c908c394b8514e3d05102d3117cabda4e50853c0"
NAMES = ("data", "measure", "score", "verify")
READERS = (0, 5, 3, 4, 6, 7, 1)
ARMS = tuple(center.ARMS[k] for k in READERS)


def file(n, label):
    if n not in range(9256, 9260) or label != NAMES[n - 9256]:
        raise ValueError("Unknown intervention stage")
    return (
        io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodayactionpick-{label}.json"
    )


def read(n):
    return io.load(file(n, NAMES[n - 9256]), PINS[n])


def sensitivity(pred):
    if pred.shape != (6, 2, 64, 4) or not np.isin(pred, [0, 1]).all():
        raise ValueError("Need responses at both sources")
    return 2 * (pred[:, 0] != pred[:, 1]).reshape(6, 32, 8).sum(2)


def report():
    history = np.empty((64, 31, 32), np.int8)
    weight = np.ones((64, 32), int)
    for i in range(64):
        rng = np.random.default_rng(9257000 + i)
        pos = rng.permutation(32)
        cuts = rng.permutation(np.arange(1, 32))
        history[i] = (pos[None] >= cuts[:, None]) ^ rng.integers(2, size=(31, 1))
        weight[i, np.random.default_rng([925703, i]).permutation(32)[:4]] = 9
    order = np.stack([discover(row) for row in history])
    limit = sensitivity(center.read(9253)["pred"][0, list(READERS[:-1])])
    return {
        "run": 9256,
        "registration": REG,
        "sources": [PINS[9253]],
        "arms": ARMS[:-1],
        "seeds": [9257000, 925703],
        "layout": "Public training history, inferred order, per-site demand, and count of actions changing with source by reader. No live map or assessment labels.",
    }, {"history": history, "weight": weight, "order": order, "limit": limit}


if __name__ == "__main__":
    io.save(file(9256, "data"), *report())
