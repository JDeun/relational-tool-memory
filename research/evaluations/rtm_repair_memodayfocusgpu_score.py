"""R9299. Matched reader throughput, incremental peaks and energy per correct decision."""

import numpy as np
import rtm_repair_memodayfocusgpu_measure as m
from rtm_repair_memodayfocuslayout_score import grade


def extra(raw, hits):
    allocated = raw["peak"] - raw["baseline"]
    delta = raw["counter"][..., 1] - raw["counter"][..., 0]
    if (
        (allocated < 0).any()
        or (delta < 0).any()
        or (raw["energyWall"] <= 0).any()
        or (hits <= 0).any()
    ):
        raise ValueError("Invalid energy, allocation or answer accounting")
    valid = (delta > 0).all(0)
    return {
        "peakBytes": allocated.max(0),
        "energyValid": valid,
        "energyMj": np.where(valid, delta.sum(0) / (4 * 1024 * hits), 0.0),
    }


def report():
    raw = m.read(9298)
    result = grade(
        m.focus.read(9270), m.focus.read(9271), m.focus.read(9272), raw, resample=929901
    )
    result.update(extra(raw, result["hits"]))
    return {
        "run": 9299,
        "registration": m.REG,
        "sources": [m.PINS[n] for n in (9270, 9271, 9272, 9298)],
        "seed": 929901,
        "arms": m.ARMS,
        "layout": "R9293 timing contrasts for FP32 CUDA. Additional peak allocated bytes and gross GPU mJ per correct decision. Invalid energy intervals never establish a saving.",
    }, result


if __name__ == "__main__":
    m.io.save(m.file(9299, "score"), *report())
