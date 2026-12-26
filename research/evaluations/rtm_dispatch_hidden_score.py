"""R5970. Run the registered repairs from hidden-state readouts."""

import numpy as np
import rtm_dispatch_hidden as h
import rtm_dispatch_outcome as task

d = h.d
DEST = d.file(5970, "hidden-score")
CONTROLS = (1, 2, 3, 4, 5, 6)


def report():
    v = d.io.load(h.DEST, d.PINS[5969])
    for k, a in h.report()[1].items():
        np.testing.assert_array_equal(v[k], a)
    out = task.compute(v)
    out["keep"] = (out["primary"] & out["robust"])[:, CONTROLS].all(-1)
    out["prediction"] = out["delta"][:, 4, 0] >= 0.01
    old = d.io.load(task.DEST, d.PINS[5967])
    for k in (
        "choice",
        "status",
        "calls",
        "pair",
        "cost",
        "rates",
        "action",
        "bit",
        "receipts",
    ):
        np.testing.assert_array_equal(out[k][:, [4, 5, 6]], old[k][:, [0, 4, 6]])
    return {
        "run": 5970,
        "registration": h.REG,
        "sources": [d.PINS[5969], d.PINS[5967]],
        "models": d.feed.MODELS,
        "arms": h.ARMS,
        "controls": CONTROLS,
        "status": task.p.p.STATUS,
        "worlds": task.WORLDS,
        "candidate": bool(out["keep"].all()),
        "axes": "As R5967, now relative to signed hidden reader. prediction compares with original joint word score.",
    }, out


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    d.io.save(DEST, *report())
