"""R7241. Compare the live adapter to the selected counterfactual for each request."""

import numpy as np
import rtm_repair_livevalue_policy as p
from rtm_repair_gainpair_policy import base

io, PINS, src = p.io, p.PINS, p.src
DEST = src.file(7241, "score")
LOCK = "7a0edeb4f7ab6070fdc0d0e95ed7d139c6fde98b50a1af12f366869c1024bd1e"
COMMIT = "6b60b2115ecc8e07c4af7302045ea017b37c26e0"


def evaluate(group, plan, previous, live):
    def pred(v):
        return base.vote(base.margin(v))

    errors = []
    changes = []
    wrong = []
    counts = []
    for m, (prior, raw) in enumerate(zip(previous, live, strict=True)):
        mode = plan["mode"][m]
        choice = np.choose(
            mode, [np.zeros_like(mode), 24 + plan["state"], 28 + plan["state"]]
        )
        target = prior["logits"][choice, np.arange(128)]
        x = raw["logits"]
        pairs = [(x, target), (x[1, group != 2], x[0, group != 2]), (x[2], x[0])]
        errors.append(
            [*(np.max(np.abs(a - b)) for a, b in pairs), raw["ordinaryError"].max()]
        )
        changes.append(
            [
                *(np.count_nonzero(pred(a) != pred(b)) for a, b in pairs),
                np.count_nonzero(raw["ordinaryFirst"] != raw["ordinaryLast"]),
            ]
        )
        wrong.append(np.count_nonzero(raw["mode"] != mode))
        counts.append(np.bincount(raw["mode"].ravel(), minlength=3))
    error = np.asarray(errors, dtype=float)
    changed = np.asarray(changes)
    missed = np.array(wrong)
    passed = (missed == 0) & (changed.max(1) == 0) & (error.max(1) <= 0.002)
    return {
        "error": error,
        "changed": changed,
        "mismatch": missed,
        "counts": np.array(counts),
        "passed": passed,
        "both": np.array(passed.all()),
    }


def inputs():
    if PINS[7240] != LOCK:
        raise ValueError("Changed live plan")
    index = io.load(src.DEST, PINS[7237])["index"]
    plan = io.load(p.DEST, LOCK)
    previous = (
        io.load(src.source.file(n, name), PINS[n])
        for n, name in enumerate(src.MODELS, 7226)
    )
    live = (
        io.load(src.file(n, name), PINS[n]) for n, name in enumerate(src.MODELS, 7238)
    )
    return index, plan, previous, live


def report():
    index, plan, previous, live = inputs()
    return {
        "run": 7241,
        "registration": p.REG,
        "sources": [PINS[n] for n in (7226, 7227, 7237, 7238, 7239, 7240)],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "Maximum errors and changed paired choices for all, outside one edited group, restored, ordinary. Counts by actual mode. Same requests as R7225.",
    }, evaluate(index[:, 0], plan, previous, live)


if __name__ == "__main__":
    io.save(DEST, *report())
