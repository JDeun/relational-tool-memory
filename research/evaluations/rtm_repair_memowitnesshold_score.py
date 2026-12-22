"""R8006. Grade joint-only overrides under one shared recheck."""

import numpy as np
import rtm_repair_memowitnesshold_policy as p
from rtm_repair_memofixedmix_score import controls
from rtm_repair_memowitness_score import compare, integrate, selection

io, PINS, src = p.io, p.PINS, p.src
LOCK = "5e28e243576cedc8cd020c73312f17acc703d65e16ae5a3f25779cc987e9f7b6"
COMMIT = "791c3c7a1f2b9152185c8f4881d9aafd398bf32a"
DEST = src.file(8006, "score")


def recheck(d):
    from rtm_repair_memowitness_first import pairs as first
    from rtm_repair_memowitness_second import pairs as second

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


def evaluate(x, raw):
    y = compare(integrate(x["base"], x["flip"]), 7, 9, 7)
    y.update(controls(raw))
    y["promote"] &= y["preserved"]
    y["internal"] &= y["preserved"]
    return y


def report():
    if PINS[8005] != LOCK:
        raise ValueError("Frozen votes changed")
    d = io.load(src.DEST, PINS[8002])
    x = io.load(p.DEST, LOCK)
    raw = [
        io.load(src.file(8003 + j, m), PINS[8003 + j]) for j, m in enumerate(src.MODELS)
    ]
    returns = recheck(d)
    y = evaluate(x, raw)
    y.update(returns=returns, selection=selection(d["runs"], d["witness"]))
    return {
        "run": 8006,
        "registration": src.REG,
        "freeze": LOCK,
        "commit": COMMIT,
        "sources": [PINS[n] for n in (8002, 8003, 8004, 8005)],
        "methods": p.NAMES,
        "layout": "R8000 groups and choice diagnostic. 14 rule, 18 control and two drop-joint contrasts. Original state fixed. Returns re-executed for both initial inputs. Selection is about hard replacement only.",
    }, y


if __name__ == "__main__":
    io.save(DEST, *report())
