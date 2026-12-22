"""R7837. Require increased discrimination before pooling observations."""

import numpy as np
import rtm_repair_memocalc_data as src

io, PINS = src.io, src.PINS
REG = "5018b460194b4f370eef77a40840d0b69620b08e"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memocalcselect-{label}.json"


DEST = file(7837, "policy")
NAMES = ("sharpen", "trusted", "common", "joint", "probe", "old", "fewer", "nonstrict")


def decide(single, both, anchor):
    if (single < 0).any() or (both < 0).any() or (both > single).any():
        raise ValueError("Pooling must restrict the hypotheses")
    a, b = single.T
    c, d = both.T
    common = (c + d) > 0
    more = abs(c - d) * (a + b) - abs(a - b) * (c + d)
    shrink = (c + d) < (a + b)
    base = np.full(len(a), anchor, dtype=np.int8)

    def pool(when):
        return np.where(when, 2, base)

    return np.stack(
        [
            pool(more > 0),
            base,
            pool(common),
            base * 0 + 2,
            base * 0 + 1,
            base * 0,
            pool(common & shrink),
            pool(common & (more >= 0)),
        ],
        -1,
    )


def policy(d):
    support = d["support"]
    if support.shape != (64, 2, 4, 2, 3, 2) or support.dtype.kind not in "iu":
        raise ValueError("Bad counts")
    np.testing.assert_array_equal(support[:, :, :, 0], support[:, :, :, 1, :, ::-1])
    counts = support[:, :, :, 0].sum(-2).astype(np.int64)
    routes = np.zeros((64, 2, 2, 2, 8), np.int8)
    for h, b in np.ndindex(2, 2):
        pooled = counts[:, b, 2 + (h != b)]
        for anchor, single in enumerate([counts[:, h, 0], counts[:, b, 1]]):
            routes[:, h, b, anchor] = decide(single, pooled, anchor)
    np.testing.assert_array_equal(routes[::4, 0], routes[::4, 1])
    return {"route": routes, "counts": counts}


def report():
    return {
        "run": 7837,
        "registration": REG,
        "sources": [PINS[7822]],
        "paths": NAMES,
        "layout": "Tool, older and more recent observed implementation, trusted single observation, policy. 0 uses earlier record, 1 recent, 2 both.",
    }, policy(io.load(src.DEST, PINS[7822]))


if __name__ == "__main__":
    io.save(DEST, *report())
