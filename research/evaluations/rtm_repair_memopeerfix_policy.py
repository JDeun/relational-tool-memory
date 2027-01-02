"""R8269. Ask independent stored cases before reversing the best match."""

import numpy as np
import rtm_repair_memoauditwhich_policy as base
from rtm_repair_memopeerfix_choose import choose

io, PINS = base.io, base.PINS
REG = "0aca7c3eabffa6ba78dcf89bc34ce0f51cf870a8"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memopeerfix-{label}.json"


DEST = file(8269, "policy")


def decide(permit, stored):
    # In either world the rule only sees the stored version of the top case.
    if (
        permit.shape != (2, 2, 128)
        or stored.shape != permit.shape
        or permit.dtype.kind != "b"
        or stored.dtype.kind != "b"
    ):
        raise ValueError("Expected peer preferences and observed memory bits")
    disagrees = stored[..., None] != np.array([0, 1])
    return np.stack(
        (disagrees & permit[..., None], disagrees, np.zeros_like(disagrees)), -1
    )


def report():
    p = base.p
    d = io.load(p.DEST, PINS[8254])
    h = io.load(base.DEST, PINS[8266])
    rows = [
        choose(io.load(p.file(n, name), PINS[n])["emb"], d["bits"], d["train"])
        for n, name in enumerate(p.MODELS, 8255)
    ]
    index = np.stack([r["index"] for r in rows])
    np.testing.assert_array_equal(index, h["index"])
    permit = np.stack([r["permit"] for r in rows], 1)
    support = np.stack([r["support"] for r in rows], 1)
    return {
        "run": 8269,
        "registration": REG,
        "sources": [PINS[n] for n in (8254, 8255, 8256, 8266)],
        "layout": "For either delivered bit and stored orientation: peer-supported repair, always repair conflict, never repair. Do not query past cases.",
    }, {
        "index": index,
        "permit": permit,
        "support": support,
        "reverse": decide(permit, h["stored"]),
    }


if __name__ == "__main__":
    io.save(DEST, *report())
