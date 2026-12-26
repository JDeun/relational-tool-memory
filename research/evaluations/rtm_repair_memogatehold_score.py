"""R7985. Grade frozen write masks on new tools and test general preservation."""

import numpy as np
import rtm_repair_memogatehold_policy as p
import rtm_repair_memogatelearn_score as development
from rtm_repair_memoseparatecheck_score import _collisions

io, PINS, src = p.io, p.PINS, p.src
LOCK = "28cd60aa933cfe3e82acfeb6d37a2dd73da0f404d5a6a7a79fe4a4636b2c5aee"
COMMIT = "d260674bda06e7950f2b6673f4c120ee56e2ed04"
DEST = src.file(7985, "score")


def recheck(d):
    from rtm_repair_memogatehold_first import pairs as first
    from rtm_repair_memogatehold_second import pairs as second

    rows = (*first(), *second())
    if len(rows) != 64:
        raise ValueError("Missing pairs")
    fresh = np.empty((64, 2, 2), np.int64)
    for t, (name, _, functions, h, b, _, answers) in enumerate(rows):
        if name != d["names"][t]:
            raise ValueError("Tool changed")
        for slot, args in enumerate((h, b)):
            if repr(args) != d["runs"][t, slot, 0]:
                raise ValueError("Wrong intervention")
            for j, fn in enumerate(functions):
                value = fn(*args)
                if (
                    type(value) is not int
                    or value != answers[2 * slot + j]
                    or repr(value) != d["runs"][t, slot, 1 + j]
                ):
                    raise ValueError("Wrong response")
                fresh[t, slot, j] = value
    return fresh


def controls(raw):
    data = np.stack(
        [np.concatenate((r["control"][None], r["maskedControl"]), axis=0) for r in raw]
    )
    if data.shape != (2, 3, 3, 2, 120, 4) or not np.isfinite(data).all():
        raise ValueError("Unexpected controls")
    disabled, divergence, base, forced = np.moveaxis(data, -1, 0)
    np.testing.assert_array_equal(base, np.broadcast_to(base[:, :1], base.shape))
    kl = divergence.mean(-1)
    changed = (base != forced).mean(-1)
    preserved = ((disabled == 0).all(-1) & (kl <= 0.02) & (changed <= 0.05)).all(
        (1, 2, 3)
    )
    # If a different action were selected on every prompt, a pointwise
    # maximum bounds its average. This is a diagnostic, not a new gate.
    maxkl = divergence.max(1).mean(-1)
    maxchanged = (base != forced).any(1).mean(-1)
    return {
        "kl": kl,
        "changed": changed,
        "preserved": preserved,
        "maxKL": maxkl,
        "maxChanged": maxchanged,
    }


def report():
    if PINS[7984] != LOCK:
        raise ValueError("Changed prediction file")
    d = io.load(src.DEST, PINS[7981])
    x = io.load(p.DEST, LOCK)
    raw = [
        io.load(src.file(7982 + i, m), PINS[7982 + i]) for i, m in enumerate(src.MODELS)
    ]
    fresh = recheck(d)
    _collisions(d, x["actions"])
    _collisions(d, x["vote"])
    result = development.evaluate(x, x)
    result.update(controls(raw))
    result["superior"] &= result["preserved"]
    return {
        "run": 7985,
        "registration": src.REG,
        "sources": [PINS[n] for n in (7981, 7982, 7983, 7984)],
        "freeze": LOCK,
        "commit": COMMIT,
        "methods": p.gate.METHODS,
        "layout": "Model, field, rates, no check or one exact random check, readout. Same 19 methods and gates as R7979. Controls by model, action, profile, display. Additional per-prompt upper bounds maxKL and maxChanged. Returns by tool, slot, version.",
    }, {**result, "returns": fresh}


if __name__ == "__main__":
    io.save(DEST, *report())
