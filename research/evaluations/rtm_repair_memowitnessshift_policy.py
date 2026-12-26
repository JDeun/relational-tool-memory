"""R8017. Freeze marginal and joint shifts in check reliability and tool fields."""

import numpy as np
import rtm_repair_memowitnessbudget_policy as budget

io, PINS = budget.io, budget.PINS
REG = "623181e95f25b019ea7d2c77f5e0e25568a0183a"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memowitnessshift-{label}.json"


DEST = file(8017, "policy")


def report():
    return {
        "run": 8017,
        "registration": REG,
        "sources": [PINS[8014]],
        "layout": "Rule pairs from R8014. Thresholds for Qwen gain, Gemma gain and expected calls saved. Vary the check-rate mixture, field mixture or joint mixture, keeping other dimensions uniform.",
    }, {
        "pairs": np.array([[0, 2], [5, 2], [0, 1]], np.int8),
        "limits": np.array(
            [[-0.002, -0.002, 0.15], [-0.002, -0.002, 0.15], [0.005, 0.005, 0]]
        ),
    }


if __name__ == "__main__":
    io.save(DEST, *report())
