"""R8201. Evaluate in-scope versus out-of-scope audits under a paired disturbance."""

import numpy as np
import rtm_repair_memoauditscope_policy as p
from rtm_repair_memoauditroute_metrics import metrics

io, PINS = p.io, p.PINS
LOCK = "843bd7b98394adc2324bab3ed8f827b8533bb68e8e70d1347bd172e28025eb7e"
COMMIT = "8584c5de79aac3873f4cf46be9a1b50c401341dd"
DEST = p.file(8201, "score")


def assess(h, z, s):
    v = p.world(s)
    for k in ("order", "outside", "inside"):
        np.testing.assert_equal(v[k], h[k][s])
    order = v["order"]
    reports = z["reply"][:, order] ^ v["error"]
    route = h["gate"][s].reshape(1024, 5).repeat(8, axis=0)
    use = np.where(route == 0, 0, 1 + (reports[..., None] ^ (route == 2)))
    hits = np.empty((2, 8192, 5, 26), np.int8)
    for j in (0, 1):
        a = h["actions"][j, order[:, None], use[j]]
        hit = (a == z["target"][order, None, :, None]) & z["keep"][
            j, order, None, :, None
        ]
        hits[j] = hit.sum(2)
    if not s:
        np.testing.assert_equal(hits[:, :, 0], hits[:, :, 1])
    result = metrics(hits, z["group"][order], 820004 + s)
    return dict(
        hits=hits,
        state=v["state"],
        inversion=v["inversion"],
        error=v["error"],
        **result,
    )


def report():
    if PINS.get(8200) != LOCK:
        raise ValueError("Expected a locked audit plan")
    h = io.load(p.DEST, LOCK)
    z = io.load(p.previous.p.file(8195, "score"), PINS[8195])
    rows = [assess(h, z, s) for s in (0, 1)]
    return {
        "run": 8201,
        "registration": p.REG,
        "sources": [LOCK, PINS[8195]],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "First panel tests identical channels. Only the second, with scope shift, is used for the decision thresholds.",
    }, {k: np.stack([r[k] for r in rows]) for k in rows[0]}


if __name__ == "__main__":
    io.save(DEST, *report())
