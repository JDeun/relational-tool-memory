"""R7828. Choose between keeping, replacing and combining two actual replies."""

import numpy as np
import rtm_repair_memocalc_data as src

io, PINS = src.io, src.PINS
REG = "4d9c9e6968c707d752b29ce49a7f3bbb228196ec"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memocalctrust-{label}.json"


DEST = file(7828, "policy")
NAMES = (
    "common or reliable",
    "joint",
    "past",
    "probe",
    "reliable",
    "common or probe",
    "common or inverted",
)
DRIFT = np.array([0, 0.25, 0.5])
QUALITY = np.array([0.6, 0.8, 1.0])


def route(common, drift, quality):
    common, old, q = np.broadcast_arrays(common, 1 - drift, quality)
    reliable = (q >= old).astype(np.int8)
    reverse = (q <= old).astype(np.int8)
    return np.stack(
        [
            np.where(common, 2, reliable),
            np.full_like(reliable, 2),
            np.zeros_like(reliable),
            np.ones_like(reliable),
            reliable,
            np.where(common, 2, 1),
            np.where(common, 2, reverse),
        ],
        -1,
    ).astype(np.int8)


def policy(d):
    a = d["support"]
    if a.shape != (64, 2, 4, 2, 3, 2) or (a < 0).any():
        raise ValueError("Invalid hypothesis bank")
    # Unroll observed responses before any true version or rate is assigned.
    support = a[..., 0, :, :].sum((-1, -2)) > 0
    common = np.stack([support[:, [0, 1], [2, 3]], support[:, [0, 1], [3, 2]]], 1)
    choice = route(common[..., None, None], DRIFT[:, None], QUALITY)
    np.testing.assert_array_equal(choice[::4, 0], choice[::4, 1])
    return {"route": choice, "common": common, "drift": DRIFT, "quality": QUALITY}


def report():
    return {
        "run": 7828,
        "registration": REG,
        "sources": [PINS[7822]],
        "policies": NAMES,
        "layout": "Tool, observed earlier version, observed check version, drift, reliability, policy. 0 reads only the earlier execution, 1 only the newer execution, 2 reads both.",
    }, policy(io.load(src.DEST, PINS[7822]))


if __name__ == "__main__":
    io.save(DEST, *report())
