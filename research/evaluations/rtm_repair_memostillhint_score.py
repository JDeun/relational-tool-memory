"""R8375. Assess the marginal value of uncertainty from an internal soft write."""

import numpy as np
import rtm_repair_memostillhint_policy as p
from rtm_repair_memostillhint_metrics import metrics, selected

io, PINS = p.io, p.PINS
DEST = p.file(8375, "score")
LOCK = "3c5f557d8b8664050ec8f0438a955f4c6e48f2a0e08be513ef0c5f333e27d8ca"
COMMIT = "7f403814b393f9edf8051a8d92de3a4b5d976b1c"


def evaluate(a, z, prior, j):
    gap = a["gap"][j, np.arange(256), z["reply"]]
    choose = selected(gap)
    out = metrics(gap, prior["one"][j], prior["two"][j], z["group"])
    # Columns shared with R8360: random, margin priorities and three direct arms.
    p.h.eq(
        out["counts"][[1, 4, 5, 6, 7, 8, 9]], prior["counts"][j, [1, 0, 3, 4, 5, 6, 7]]
    )
    p.h.eq(choose[:, 3:], prior["selected"][j][:, [0, 2, 3]])
    return {"selected": choose, **out}


def report():
    if PINS.get(8374) != LOCK:
        raise ValueError("Missing frozen logits")
    a = io.load(p.DEST, LOCK)
    z = io.load(p.h.p.file(8354, "score"), PINS[8354])
    prior = io.load(p.b.file(8360, "score"), PINS[8360])
    return {
        "run": 8375,
        "registration": p.REG,
        "sources": [PINS[n] for n in (8354, 8360, 8374)],
        "commit": COMMIT,
        "freeze": LOCK,
        "arms": p.NAMES,
        "layout": "One identical allocation budget and unchanged hard-write outcomes. DirectWithSoft uses the same soft model signal to select the requests.",
    }, p.h.stack([evaluate(a, z, prior, j) for j in range(2)])


if __name__ == "__main__":
    io.save(DEST, *report())
