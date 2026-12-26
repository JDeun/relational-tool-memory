"""R8084. Descriptive replication of timing contrasts on fresh streams."""

import numpy as np
import rtm_repair_memoquotapanel_policy as p

io, PINS = p.io, p.PINS
LOCK = "1fcfee5b66de529c81127ce3fa830ec56d2c921171cc50d0e2def25880ce36b3"
COMMIT = "e19f2a07ae61d7fa65a80de3975da7db62d76186"
DEST = p.file(8084, "score")


def compare(acc, switched, direct):
    gain = acc[..., 1] - acc[..., 0]
    recovery = switched[..., 1] - switched[..., 0]
    ok = (gain >= 0.01) & (recovery >= 0.05) & (acc[..., 1] >= acc[..., 2])
    return {
        "gain": gain,
        "recovery": recovery,
        "pass": ok,
        "stable": ok.sum(0) >= 2,
        "internal": acc[..., 1] >= np.max(direct[4:6]) + 0.02,
    }


def score(d, x, truth):
    mode = truth["mode"]
    t, pref, marker, past = np.moveaxis(x["public"][..., :4], -1, 0)
    index = np.ravel_multi_index((t, pref, marker, past, mode), (2, 2, 2, 2, 4)) + 64
    target = d["target"][index]
    correct = (x["actions"] == target[..., None, :]).all(-1)
    direct = (x["direct"] == target[..., None, :]).all(-1).mean((0, 1, 2))
    off = (x["off"] == target).all(-1).mean((1, 2, 3))
    acc = correct.mean((3, 4, 5))
    switched = np.zeros_like(mode, dtype=bool)
    changed = np.diff(truth["state"], axis=1) != 0
    switched[:, 1:] = np.take_along_axis(changed, t[:, 1:], axis=2)
    if not switched.any():
        raise ValueError("No transitions")
    rec = correct[:, :, :, switched, :].mean(3)
    return {
        "accuracy": acc,
        "switched": rec,
        "direct": direct,
        "off": off,
        **compare(acc, rec, direct),
    }


def report():
    if PINS[8083] != LOCK:
        raise ValueError("Changed frozen actions")
    x = io.load(p.DEST, LOCK)
    d = io.load(p.base.DEST, PINS[8071])
    truth = p.timing.prior.build(p.SEED)
    for k in ("public", "audit"):
        np.testing.assert_array_equal(x[k], truth.pop(k))
    return {
        "run": 8084,
        "registration": p.REG,
        "sources": [PINS[8071], LOCK],
        "commit": COMMIT,
        "freeze": LOCK,
        "arms": p.ARMS,
        "layout": "Timing sensitivity by initialization, training order and model. Switched excludes the first block. A numerical screen without new confidence bounds.",
    }, {**truth, **score(d, x, truth)}


if __name__ == "__main__":
    io.save(DEST, *report())
