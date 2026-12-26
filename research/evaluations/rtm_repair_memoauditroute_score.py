"""R8198. Apply noisy reports to frozen predictions and independent audits."""

import numpy as np
import rtm_repair_memoauditroute_policy as p
from rtm_repair_memoauditroute_metrics import metrics

io, PINS = p.io, p.PINS
LOCK = "eeec52da065439dc28426fe502edfd3b22529a43ee78aac68aacc9056b3ca83e"
COMMIT = "8584c5de79aac3873f4cf46be9a1b50c401341dd"
DEST = p.file(8198, "score")


def score(h, z, s):
    audit, order, error, state = p.world(s)
    for k, v in {"audit": audit, "order": order}.items():
        np.testing.assert_equal(h[k][s], v)
    reported = z["reply"][:, order].astype(bool) ^ error
    gate = np.repeat(h["gate"][s].reshape(-1, 5), 8, axis=0)
    branch = np.where(gate == 0, 0, 1 + (reported[..., None] ^ (gate == 2)))
    target = z["target"][order]
    keep = z["keep"][:, order]
    actions = h["actions"]
    hits = np.empty((2, 8192, 5, 26), np.int8)
    for m in (0, 1):
        chosen = actions[m, order[:, None], branch[m]]
        hit = chosen == target[:, None, :, None]
        hits[m] = (hit & keep[m, :, None, :, None]).sum(2)
    result = metrics(hits, z["group"][order], 819704 + s)
    return dict(state=state, error=error, reported=reported, hits=hits, **result)


def report():
    if PINS.get(8197) != LOCK:
        raise ValueError("Missing routing lock")
    h = io.load(p.DEST, LOCK)
    z = io.load(p.p.file(8195, "score"), PINS[8195])
    rows = [score(h, z, s) for s in (0, 1)]
    return {
        "run": 8198,
        "registration": p.REG,
        "commit": COMMIT,
        "freeze": LOCK,
        "sources": [LOCK, PINS[8195]],
        "layout": "Quality regime, model, strategy, reader. The report, audit and conditional decisions never use one of the seven scored targets.",
    }, {k: np.stack([v[k] for v in rows]) for k in rows[0]}


if __name__ == "__main__":
    io.save(DEST, *report())
