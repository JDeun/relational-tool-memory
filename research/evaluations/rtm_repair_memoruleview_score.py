"""R8237. Compare the rule at the top of the query and the actual model conclusion."""

import numpy as np
import rtm_repair_memoruleview_policy as p

io, PINS = p.io, p.PINS
LOCK = "b8426c3c3668fafeb0fddcfb3ab35e2f828e887cde6bd16e9e48a7fb778b8ecc"
COMMIT = "e1038d36f7c229cdc4f389cf13324f5a2d58b078"
DEST = p.file(8237, "score")


def compare(n):
    fixed = n[..., [12, 2, 6, 4]]
    best = n[..., 21:45].max(axis=-1, keepdims=True)
    return n[..., :1] - np.concatenate((fixed, best), axis=-1)


def metrics(actions, target, keep, group):
    if (
        actions.shape != (2, 128, 8, 45)
        or actions.dtype.kind != "b"
        or target.shape != (128, 8)
        or not np.isin(target, (0, 1)).all()
    ):
        raise ValueError("Invalid prediction or target")
    if (
        keep.shape != (2, 128, 8)
        or keep.dtype.kind != "b"
        or not (keep.sum(-1) == 7).all()
        or not np.array_equal(np.sort(group), np.repeat(np.arange(16), 8))
    ):
        raise ValueError("Expected seven retained rows and sixteen families")
    hits = (actions == target[None, :, :, None]) & keep[..., None]
    correct = hits.sum(2) == 7
    n = correct.sum(1, dtype=np.int64)
    d = compare(n)
    family = correct[:, group.argsort()].reshape(2, 16, 8, 45).sum(2, dtype=np.int64)
    draw = np.random.default_rng(823604).integers(8, size=(4096, 2, 8))
    draw[:, 1] += 8
    weights = np.zeros((4096, 16), np.int64)
    np.add.at(weights, (np.arange(4096)[:, None], draw.reshape(4096, -1)), 1)
    interval = np.quantile(
        compare(weights @ family) / 128, [0.025, 0.975], axis=1
    ).transpose(1, 2, 0)
    good = (d >= [8, 8, 2, 2, 2]) & (interval[..., 0] > 0)
    return {
        "counts": n,
        "rows": hits.sum((1, 2), dtype=np.int64),
        "delta": d / 128,
        "interval": interval,
        "readLoss": good[:, 0],
        "learned": good[:, 1],
        "distinct": good[:, 2:].all(1),
    }


def report():
    if PINS.get(8236) != LOCK:
        raise ValueError("Missing frozen predictions")
    h = io.load(p.DEST, LOCK)
    r = io.load(p.p.file(8233, "policy"), PINS[8233])
    z = io.load(p.p.file(8234, "score"), PINS[8234])
    a = np.concatenate((h["actions"], r["actions"]), axis=-1)
    actions = a[np.arange(2)[:, None], np.arange(128), z["reply"]]
    return {
        "run": 8237,
        "registration": p.REG,
        "commit": COMMIT,
        "freeze": LOCK,
        "sources": [PINS[8233], PINS[8234], LOCK],
        "layout": "Twelve direct query decoders, nine transformer outputs, 24 direct controls. Same seven retained states.",
    }, metrics(actions, z["target"], z["keep"], z["group"])


if __name__ == "__main__":
    io.save(DEST, *report())
