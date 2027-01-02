"""R7945. Hold R7930 as a development panel and reuse only R7918 training."""

import numpy as np
import rtm_repair_memoparallel_data as train

io, PINS, MODELS, TRUST = train.io, train.PINS, train.MODELS, train.TRUST
REG = "baa71f190abaf92e6e1752d7fb504ac180af78df"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memoseparate-{label}.json"


DEST = file(7945, "data")


def combine(d, t):
    for k in ("trainKey", "trainTrust", "trainMass", "profiles", "general"):
        np.testing.assert_array_equal(t[k], d[k], err_msg=k)
    np.testing.assert_array_equal(d["profiles"], TRUST)
    if set(t["trainText"].ravel()) & set(d["testText"].ravel()):
        raise ValueError("Training text overlap")
    np.testing.assert_array_equal(t["trainKey"][::2], -t["trainKey"][1::2])
    np.testing.assert_array_equal(t["trainTrust"][:, ::2], t["trainTrust"][:, 1::2])
    np.testing.assert_array_equal(t["trainMass"][:, ::2], t["trainMass"][:, 1::2, ::-1])
    return {**d, "trainText": t["trainText"]}


def report():
    import rtm_repair_memopersist_data as dev

    return {
        "run": 7945,
        "registration": REG,
        "sources": [PINS[7918], PINS[7930]],
        "layout": "R7918 training only. Use R7930 panel again for development; in each display pair row two reverses candidate order.",
    }, combine(io.load(dev.DEST, PINS[7930]), io.load(train.DEST, PINS[7918]))


if __name__ == "__main__":
    io.save(DEST, *report())
