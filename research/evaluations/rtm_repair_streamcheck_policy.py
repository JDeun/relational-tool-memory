"""R7087. Fixed two-call strategies using only current and past requests."""

import numpy as np
import rtm_repair_unique_data as prev
from rtm_repair_pairaudit_policy import SIGNS, decisions, observe

io, PINS = prev.io, prev.PINS
REG = "f0df60d8008af22fbbeb7fbcba2304145e867c53"
STRATEGIES = (
    "replayBoth",
    "diagnoseAndReplay",
    "diagnoseTwice",
    "firstTwo",
    "none",
    "randomTwo",
)
LENGTHS = (4, 8, 16, 32)


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-streamcheck-{label}.json"


DEST = file(7087, "policy")


def positions(groups):
    if groups.shape != (256,):
        raise ValueError("Incomplete stream")
    counter = np.zeros(8, dtype=int)
    result = np.empty_like(groups)
    for t, g in enumerate(groups):
        if not 0 <= g < 8:
            raise ValueError("Unknown group")
        result[t] = counter[g]
        counter[g] += 1
    if not (counter == 32).all():
        raise ValueError("Unbalanced stream")
    return result


def report():
    data = io.load(prev.DEST, PINS[7081])
    out = observe(data)
    if len(np.unique(out["parsed"][:, 0])) != 256:
        raise ValueError("Expected distinct inputs")
    out["plan"] = decisions(out["observed"], out["diagnosis"])
    out["position"] = positions(data["index"][:, 0])
    out["calls"] = np.array([2, 2, 2, 2, 0, 2])
    out["states"] = SIGNS
    return {
        "run": 7087,
        "registration": REG,
        "sources": [PINS[7081], PINS[7084]],
        "strategies": STRATEGIES,
        "lengths": LENGTHS,
        "layout": "First-position responses as in R7078. Zero-based arrival order in each group. For firstTwo replace requests 0 and 1 with live responses. For randomTwo preselect two distinct positions uniformly in each stated horizon. Unselected requests in both arms use the unchanged estimate and records.",
    }, out


if __name__ == "__main__":
    io.save(DEST, *report())
