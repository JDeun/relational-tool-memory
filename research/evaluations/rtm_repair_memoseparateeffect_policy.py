"""R7957. Pin which observation values can change on an exact recheck."""

import numpy as np
import rtm_repair_memoseparatecheck_policy as parent

io, PINS, src = parent.io, parent.PINS, parent.src
REG = "216b1ee3bec3d395170faaa896bf7492bd086b2c"


def file(n, label):
    return (
        io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memoseparateeffect-{label}.json"
    )


DEST = file(7957, "policy")


def policy(d, y):
    fresh = y["returns"]
    if (
        fresh.shape != (64, 2, 2)
        or fresh.dtype.kind not in "iu"
        or d["runs"].shape != (64, 3, 3)
    ):
        raise ValueError("Expected integer rechecks of both original observations")
    np.testing.assert_array_equal(fresh, d["runs"][:, :2, 1:].astype(np.int64))
    eligible = fresh[..., 0] != fresh[..., 1]
    if not np.array_equal(np.bincount(eligible.sum(1), minlength=3), [0, 32, 32]):
        raise ValueError("Unexpected collision groups")
    return {"eligible": np.stack((eligible, eligible[:, ::-1]), 1)}


def report():
    return {
        "run": 7957,
        "registration": REG,
        "sources": [PINS[7945], PINS[7952]],
        "layout": "Whether the two implementations differ at the observation. Indexed by tool, order and slot. For post-hoc measurement only, never available to a selection rule.",
    }, policy(
        io.load(src.DEST, PINS[7945]), io.load(parent.file(7952, "score"), PINS[7952])
    )


if __name__ == "__main__":
    io.save(DEST, *report())
