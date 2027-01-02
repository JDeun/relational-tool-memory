"""R9162. Per-site reduction in expected errors after an optional read."""

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodayninth_data as old
from rtm_prefix_locks import PINS

REG = "e42ee28a794f356e1196c4f0a9197c1649a1a5e2"
NAMES = ("data", "policy", "score", "verify")
ARMS = ("stop", "uniform", "weighted", "local", "stale")


def file(n, label):
    if n not in range(9162, 9166) or label != NAMES[n - 9162]:
        raise ValueError("Unknown demand stage")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodaydemand-{label}.json"


def read(n):
    return io.load(file(n, NAMES[n - 9162]), PINS[n])


def risk(p):
    return np.minimum(p, 1 - p)


def build(table, plan):
    p = table["posterior"]
    after = plan["after"]
    if (
        p.shape != (256, 32)
        or after.shape != (256, 32, 2, 32)
        or not np.isfinite(after).all()
        or not np.isfinite(p).all()
        or np.any((p < 0) | (p > 1))
        or np.any((after < 0) | (after > 1))
    ):
        raise ValueError("Invalid before/after probabilities")
    w = np.stack([1 - p, p], axis=-1)
    gain = risk(p)[:, None, :] - (w[..., None] * risk(after)).sum(2)
    seen = (np.arange(256)[:, None], table["ranks"])
    gain[seen] = 0.0
    net = gain.sum(-1)
    net[seen] = -1
    np.testing.assert_allclose(net, plan["gain"], rtol=0, atol=1e-10)
    if gain.min() < -1e-10:
        raise ValueError("Negative expected information")
    return {"gain": gain}


def report():
    return {
        "run": 9162,
        "registration": REG,
        "sources": [PINS[9128], PINS[9134]],
        "layout": "Per transcript and optional rank, reduction in risk at each of the 32 ranks. Previously observed ranks are not eligible. Computed without any future demand or hidden target.",
    }, build(old.table.read(9128), old.read(9134))


if __name__ == "__main__":
    io.save(file(9162, "data"), *report())
