"""R7515. Recover visible receipt choices and name mention order from the text."""

import re

import numpy as np
import rtm_repair_memobranch_data as src

io, PINS = src.io, src.PINS
REG = "c70e57aed7c329a072b3f9f23acc8a7a6c60c045"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memocap-{label}.json"


DEST = file(7515, "policy")


def policy(d, x):
    copy = np.empty((32, 2), np.int8)
    mention = np.empty((32, 2, 2), np.int64)
    for i in range(32):
        labels = d["aliases"][i].tolist()
        options = list(d["runs"][i, 2, 1:])
        for j, slip in enumerate(options):
            if options.count(slip) != 1:
                raise ValueError("No unique printed option")
            copy[i, j] = 1 - 2 * options.index(slip)
        for l, k in np.ndindex(2, 2):
            order = re.findall('"([A-Za-z]{4})"', d["instructions"][i, l, k])
            if sorted(order) != sorted(labels):
                raise ValueError("Missing alias")
            mention[i, l, k] = labels.index(order[0])
    g = x["gates"]
    if (
        g.shape != (2, 32, 2, 2, 2, 4)
        or g.dtype.kind != "b"
        or x["paths"].shape != (2, 32, 2, 2, 2, 2, 2, 16)
        or not np.array_equal(d["styles"], np.arange(32) % 16)
    ):
        raise ValueError("Changed layout")
    true = np.broadcast_to(np.eye(2, dtype=bool), g.shape[:-1])
    return {
        "read": x["paths"][..., [0, 2, 3, 4, 5]],
        "source": np.concatenate([g, true[..., None]], -1),
        "copy": copy,
        "mention": mention,
    }


def report():
    d = io.load(src.DEST, PINS[7503])
    x = io.load(src.file(7506, "policy"), PINS[7506])
    return {
        "run": 7515,
        "registration": REG,
        "sources": [PINS[7503], PINS[7506]],
        "layout": "Post-hoc shared receipt copy fallback and four observed gates plus perfect-source diagnostic. Header identity and mention order are independent of the two world bits.",
    }, policy(d, x)


if __name__ == "__main__":
    io.save(DEST, *report())
