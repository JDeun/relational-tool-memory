"""R8366. Replay an audit or a split with equal two-check budgets."""

import numpy as np
import rtm_repair_memostillprobe_policy as p
from rtm_repair_memopair_observe import ask
from rtm_repair_memostillprobe_metrics import metrics

d, h, io, PINS = p.d, p.h, p.io, p.PINS
DEST = d.file(8366, "score")
LOCK = "899daccfb64ec06772b856c9ea52b57e953091394266fff3de2839f8bb0c0f60"
COMMIT = "7f403814b393f9edf8051a8d92de3a4b5d976b1c"


def observe(v, z, catalog, caller=ask):
    source = {k: z[k] for k in ("lane", "transport")}
    source["kind"] = z["rule"] ^ 1
    i = np.arange(256)
    q = catalog["probes"][i, z["reply"]]
    result = np.column_stack(
        [caller(source, i, v["bits"][128:], column)[0] for column in q.T]
    )
    return result


def evaluate(a, z, answers, j):
    i = np.arange(256)
    first = z["reply"]
    pick = a["pick"][j, i, :, first]
    padded = np.column_stack((answers, np.zeros(len(i), int)))
    reply = padded[i[:, None, None], pick]
    branches = a["actions"][j, i, :, first]
    pred = np.where(reply[..., None, :], branches[:, :, 1], branches[:, :, 0])
    success = (
        (pred == z["target"][:, None, :, None]) | ~z["keep"][:, None, :, None]
    ).all(-2)
    return {
        "success": success,
        "asked": (pick[..., None] == np.arange(4)).sum(0),
        **metrics(success, z["group"]),
    }


def report():
    if PINS[8365] != LOCK:
        raise ValueError("Missing frozen second questions")
    v = io.load(h.p.DEST, PINS[8350])
    z = io.load(h.p.file(8354, "score"), PINS[8354])
    catalog = io.load(d.DEST, PINS[8362])
    a = io.load(p.DEST, LOCK)
    answers = observe(v, z, catalog)
    return {
        "run": 8366,
        "registration": p.REG,
        "sources": [PINS[n] for n in (8350, 8354, 8362, 8365)],
        "commit": COMMIT,
        "freeze": LOCK,
        "arms": p.NAMES,
        "layout": "Estimate potential outcomes of the three allowed second checks. Only the selected one enters each forecast. The skip method receives no extra answer.",
    }, {"answers": answers, **h.stack([evaluate(a, z, answers, j) for j in range(2)])}


if __name__ == "__main__":
    io.save(DEST, *report())
