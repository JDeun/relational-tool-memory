"""R8213. Compare held-out row and whole-profile accuracy on identical reports."""

import numpy as np
import rtm_repair_memoagreecheck_data as data
import rtm_repair_memobitloss_policy as p
import rtm_repair_memogapcheck_policy as history
from rtm_repair_memobitloss_metrics import metrics

io, PINS = p.io, p.PINS
DEST = p.file(8213, "score")
LOCK = "fd7fbd5ff3139b34f3189ac5bf3ea4afa6553ef3d275eab72c78d50a4f5111f6"
COMMIT = "3880643431f6382f49b3a4ed0ef7f42d6dce7677"


def compare(y, h, z, record, s):
    order = h["order"][s]
    answers = y["decisions"][s]
    replies = record["reported"][s].astype(int)
    where = np.arange(2)[:, None], np.arange(8192)
    selected = answers[*where, replies]
    route = h["gate"][s, :, :, 0]
    code = np.where(route == 0, 0, 1 + (replies ^ (route == 2)))
    slot = h["actions"][np.arange(2)[:, None], order, code, :, 0]
    combined = np.concatenate([slot[..., None], selected], axis=-1)
    target = z["target"][order]
    active = z["keep"][:, order]
    hit = (combined == target[None, ..., None])[active].reshape(2, 8192, 7, 3)
    np.testing.assert_equal(hit[..., 0].sum(-1), record["hits"][s, :, :, 0, 0])
    v = metrics(hit, z["group"][order], 821204 + s)
    passed = (v["delta"][:, 2:] >= 0.01).all(1) & (v["interval"][:, 2:, 0] > 0).all(1)
    return dict(internal=passed, **v)


def report():
    if PINS.get(8212) != LOCK:
        raise ValueError("Missing decision lock")
    y = io.load(p.DEST, LOCK)
    h = io.load(history.DEST, PINS[8209])
    z = io.load(data.file(8207, "score"), PINS[8207])
    record = io.load(history.file(8210, "score"), PINS[8210])
    results = [compare(y, h, z, record, s) for s in (0, 1)]
    return {
        "run": 8213,
        "registration": p.REG,
        "sources": [PINS[8207], PINS[8209], PINS[8210], LOCK],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "Three readers: similarity-threshold slot, whole-profile MAP, marginal. Compare both registered objectives separately.",
    }, {k: np.stack([v[k] for v in results]) for k in results[0]}


if __name__ == "__main__":
    io.save(DEST, *report())
