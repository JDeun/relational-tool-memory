"""R7777. Freeze a constant reference in saturated relation coordinates."""

import numpy as np
import rtm_repair_memoeditmap_data as base

io, PINS, MODELS = base.io, base.PINS, base.MODELS
REG = "fed7272121a81397e906c8770e39dd5f9417c0f0"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memofixedref-{label}.json"


DEST = file(7777, "data")


def report():
    return {
        "run": 7777,
        "registration": REG,
        "sources": [PINS[7771]],
        "layout": "Use the same reference for all displays, arms and backbones. No tool outcomes enter the reference.",
    }, {
        "anchor": np.full(3, 0.25),
        "rows": base.ROWS.copy(),
        "worlds": base.WORLDS.copy(),
    }


if __name__ == "__main__":
    io.save(DEST, *report())
