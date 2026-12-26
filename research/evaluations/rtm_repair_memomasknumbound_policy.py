"""R7915. Freeze differences between predictions under the same evidence."""

import numpy as np
import rtm_repair_memomasknum_data as src

io, PINS = src.io, src.PINS
REG = "cb754d633f1c69955d78209160dd3ecdceb3c98c"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memomasknumbound-{label}.json"


DEST = file(7915, "policy")


def policy(z):
    v = z["vote"]
    if v.shape != (2, 64, 2, 2, 2, 19) or not np.isin(v, [-1, 0, 1]).all():
        raise ValueError("Unexpected frozen votes")
    v = v.astype(np.int16)
    controls = v[..., [[4, 5], [8, 9]]]
    return {"gap": v[..., :2, None] - controls}


def report():
    return {
        "run": 7915,
        "registration": REG,
        "sources": [PINS[7903]],
        "layout": "Internal minus comparator vote on identical input, in half-point units for true answer zero. Last axes masked/full and external/constant.",
    }, policy(io.load(src.file(7903, "policy"), PINS[7903]))


if __name__ == "__main__":
    io.save(DEST, *report())
