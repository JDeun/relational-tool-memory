"""R7798. Buy a check only where the two available histories disagree, if possible."""

import numpy as np
import rtm_repair_memofixedref_data as anchor
import rtm_repair_memointentcheck_policy as old

io, PINS = old.io, old.PINS
REG = "87fbd986959ea417dfe7c7575f1981e128806821"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memointentvalue-{label}.json"


DEST = file(7798, "policy")


def policy(d, prior):
    v = d["vote"][..., [0, 4]]
    if v.shape != (2, 4, 1024, 2, 2) or not np.isin(v, [-1, 0, 1]).all():
        raise ValueError("Need two stored histories per side")
    for k in range(2):
        np.testing.assert_array_equal(
            v[:, :, :, k], v[:, :, :, k][:, np.arange(4) ^ (1 << k)]
        )
    # For an individual side we can evaluate both records without the active
    # mapping. Whether the two votes differ is invariant to record order.
    change = (v[:, 0] != v[:, 3]).astype(np.int8)
    changed = change.reshape(2, 64, 2, 8, 2, 2)
    move = changed[..., 0, :] - changed[..., 1, :]
    move = move[:, :, :, None, None, :, None, :]
    low = prior["order"][..., :3][..., None, :, None]
    if low.shape != (2, 64, 2, 2, 2, 1, 3, 1) or not np.isin(low, [-1, 0, 1]).all():
        raise ValueError("Invalid semantic priority")
    a, b = np.broadcast_arrays(low, move)
    return {
        "order": np.stack([a, b, np.where(b == 0, a, b)], -2).astype(np.int8),
        "change": changed,
    }


def report():
    d = io.load(anchor.file(7780, "policy"), PINS[7780])
    prior = io.load(old.DEST, PINS[7795])
    np.testing.assert_array_equal(prior["version"], np.broadcast_to([0, 1], (64, 2, 2)))
    return {
        "run": 7798,
        "registration": REG,
        "sources": [PINS[7780], PINS[7795]],
        "layout": "Model, item, language, left and right intents, display, router, rule (low confidence, changes answer, changes then low), reader (internal, mimic). No pooling across displays.",
    }, policy(d, prior)


if __name__ == "__main__":
    io.save(DEST, *report())
