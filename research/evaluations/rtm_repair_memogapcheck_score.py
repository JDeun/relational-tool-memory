"""R8210. Apply noisy reports to frozen predictions and independent audits."""

import numpy as np
import rtm_repair_memogapcheck_policy as p
from rtm_repair_memoauditroute_metrics import metrics

io, PINS = p.io, p.PINS
LOCK = "dc80637da8ce76a446bb52e32733858f242d6409663c65c865c40fc718a8b300"
COMMIT = "3880643431f6382f49b3a4ed0ef7f42d6dce7677"
DEST = p.file(8210, "score")


def score(h, z, s):
    audit, order, error, state = p.old.world(s, seed=820901)
    for k, v in {"audit": audit, "order": order}.items():
        np.testing.assert_equal(h[k][s], v)
    reported = z["reply"][:, order].astype(bool) ^ error
    gate = h["gate"][s]
    branch = np.where(gate == 0, 0, 1 + (reported[..., None] ^ (gate == 2)))
    target = z["target"][order]
    keep = z["keep"][:, order]
    actions = h["actions"]
    hits = np.empty((2, 8192, 5, 26), np.int8)
    for m in (0, 1):
        chosen = actions[m, order[:, None], branch[m]]
        hit = chosen == target[:, None, :, None]
        hits[m] = (hit & keep[m, :, None, :, None]).sum(2)
    result = metrics(hits, z["group"][order], 820904 + s)
    return dict(state=state, error=error, reported=reported, hits=hits, **result)


def report():
    if PINS.get(8209) != LOCK:
        raise ValueError("Missing routing lock")
    h = io.load(p.DEST, LOCK)
    z = io.load(p.p.file(8207, "score"), PINS[8207])
    rows = [score(h, z, s) for s in (0, 1)]
    return {
        "run": 8210,
        "registration": p.REG,
        "commit": COMMIT,
        "freeze": LOCK,
        "sources": [LOCK, PINS[8207]],
        "layout": "Quality regime, model, strategy, reader. The report, audit and conditional decisions never use one of the seven scored targets.",
    }, {k: np.stack([v[k] for v in rows]) for k in rows[0]}


if __name__ == "__main__":
    io.save(DEST, *report())
