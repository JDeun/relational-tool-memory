"""R8324. Reopen one local check per problem and score by error count."""

import numpy as np
import rtm_repair_memotimeomit_policy as p
from rtm_repair_memopair_observe import draws, present

io, PINS = p.io, p.PINS
DEST = p.file(8324, "score")
LOCK = "76a080404d34ece2c5c4a4265f73f754856c3c0efd1b09f2b0ed066a2380d718"
COMMIT = "92a239b6391c7138d8483c727177ee3fe03ba9fd"


def gaps(x):
    pre, keep, drop, post = np.moveaxis(x, -1, 0)
    return np.stack(
        (pre - keep, pre - drop, post - keep, post - drop, post - pre), axis=-1
    )


def evaluate(actions, reply, keep, base):
    if not (keep.sum(axis=-1) == 7).all():
        raise ValueError("Invalid intervention")
    m, i = np.ogrid[:256, :128]
    chosen = actions[m, i, reply]
    correct = ((chosen == base["target"][None, :, :, None]) | ~keep[:, :, :, None]).all(
        2
    )
    size = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=-1).sum(-1)
    scores = np.stack([correct[size == k].sum(0) for k in range(9)])
    totals = np.array([(size == k).sum() * 128 for k in range(9)])
    counts = scores.sum(1)
    delta = gaps(counts) / totals[:, None]
    boot = draws(base["group"], 832304) @ scores.reshape(9, 128, 4)
    ci = np.quantile(
        gaps(boot) / totals[:, None, None], (0.025, 0.975), axis=1
    ).transpose(1, 2, 0)
    good = (delta >= 0.01) & (ci[:, :, 0] > 0)
    return {
        "counts": counts,
        "totals": totals,
        "delta": delta,
        "interval": ci,
        "passed": np.column_stack([good[:, :2].all(1), good[:, 2:].all(1)]),
    }


def report():
    if PINS[8323] != LOCK:
        raise ValueError("Missing mask lock")
    h = io.load(p.DEST, LOCK)
    base = io.load(p.p.file(8276, "score"), PINS[8276])
    source = io.load(p.p.old.old.DEST, PINS[8167])
    d = io.load(p.p.DEST, PINS[8272])
    reply, keep = present(source, d, h["choice"])
    rows = [evaluate(h["actions"][j], reply[j], keep[j], base) for j in range(2)]
    return {
        "run": 8324,
        "registration": p.REG,
        "sources": [PINS[n] for n in (8167, 8272, 8276, 8323)],
        "commit": COMMIT,
        "freeze": LOCK,
        "layout": "Counts pooled within error count. Confirmation routed only to its own instance. Intervals cluster both languages and all masks before resampling.",
    }, {**p.stack(rows), "reply": reply, "keep": keep}


if __name__ == "__main__":
    io.save(DEST, *report())
