"""R7746. Prioritize one of two requests by the size of its stale-evidence margin."""

import numpy as np
import rtm_repair_memocontext_data as src
import rtm_repair_memocontext_policy as prev
from rtm_repair_memodepend_policy import execute

io, PINS = src.io, src.PINS
REG = "3b40b88f57ab2fa235da55e8039a78f11ba0fae0"
READERS = np.array([0, 11, 12, 18])


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memoallocation-{label}.json"


DEST = file(7746, "policy")


def pairs():
    family, combo, u, v, k = np.indices((16, 6, 4, 4, 16)).reshape(5, -1)
    within = np.array(np.triu_indices(4, 1))[:, combo]
    return ((4 * family + within) * 16 + k).T, np.stack([u, v], -1)


def policy(margins):
    if margins.shape != (2, 4, 1024, 36) or not np.isfinite(margins).all():
        raise ValueError("Bad margins")
    index, old = pairs()
    lookup = np.moveaxis(margins[..., READERS], 0, 2)
    sizes = abs(lookup[old, index])
    order = np.sign(sizes[:, 0] - sizes[:, 1]).astype(np.int8)
    return {"order": order, "index": index, "old": old, "readers": READERS}


def report():
    d = io.load(src.DEST, PINS[7737])
    r = io.load(prev.DEST, PINS[7740])
    repeat = execute(src.factories())
    np.testing.assert_array_equal(repeat, d["runs"][:, :, 0])
    if (repeat[:, :, 1] == repeat[:, :, 2]).any():
        raise ValueError("Indistinguishable versions")
    return {
        "run": 7746,
        "registration": REG,
        "sources": [PINS[7737], PINS[7740]],
        "layout": "Larger absolute margin is +1 for first, -1 for second, 0 for equal. Each scheduled one-request check uses only the old left input. Materialized both versions of each old tool for validation.",
    }, dict(repeat=repeat, **policy(r["margins"]))


if __name__ == "__main__":
    io.save(DEST, *report())
