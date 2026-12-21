"""R7120. Reuse the frozen R7111 methods on independently executed tools."""

import numpy as np
import rtm_repair_farbank_data as src
import rtm_repair_reliant_policy as frozen

io, PINS = src.io, src.PINS
DEST = src.file(7120, "policy")
METHODS = frozen.METHODS
DAMAGED = frozen.DAMAGED


def extra(raw):
    logits = raw["logits"]
    if logits.shape != (16, 128, 2, 2):
        raise ValueError("Expected all 16 independent stages")
    top = frozen.vote(frozen.margin(logits)).astype(np.int8)
    return top[13:15], np.array(
        [abs(logits[15] - logits[5]).max(), (top[15] != top[5]).sum()]
    )


def report():
    data = io.load(src.DEST, PINS[7117])
    route = data["index"][:, :2].copy()
    hidx = data["historyIndex"]
    labels, weight, rows = frozen.readers(
        data["historyExample"], data["example"], route, data["receipt"], hidx
    )
    result = []
    last = []
    for j, name in enumerate(src.MODELS):
        raw = io.load(src.file(7118 + j, name), PINS[7118 + j])
        result.append(
            frozen.decisions(
                raw, labels, weight, rows, data["order"], hidx[:, 3], route[:, 0]
            )
        )
        last.append(extra(raw))
    choice, damaged, values, checks, errors = (
        np.stack(z) for z in zip(*result, strict=True)
    )
    single, restore = (np.stack(z) for z in zip(*last, strict=True))
    passed = (
        (checks[:, :3] <= 0.002).all(1)
        & (checks[:, 3:6] == 0).all(1)
        & (errors <= [1e-8, 0, 1e-8, 0]).all(1)
        & (restore <= [0.002, 0]).all(1)
    )
    return {
        "run": 7120,
        "registration": src.REG,
        "sources": [PINS[n] for n in (7117, 7118, 7119)],
        "methods": METHODS,
        "damaged": DAMAGED,
        "direct": frozen.COMPARISONS,
        "layout": "Same paired choices, states, checks and comparison rules as R7111. Extra stores the measured choices when the sole surviving pair of labels is reversed (0-, -0). Restore is the maximum candidate logit error and paired decision changes in the last clean stage.",
    }, {
        "choice": choice,
        "damaged": damaged,
        "values": values,
        "checks": checks,
        "errors": errors,
        "passed": passed,
        "weight": weight,
        "readers": rows,
        "labels": labels,
        "extra": single,
        "restore": restore,
        "pairs": np.array([1] * 6 + [0] * 12 + [1] * 14),
    }


if __name__ == "__main__":
    io.save(DEST, *report())
