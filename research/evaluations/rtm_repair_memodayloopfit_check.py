"""R9748. Independent timings and count reconstruction."""

import numpy as np
import rtm_repair_memodayloopfit_data as m
from rtm_repair_memodayfocuspair_panel import _labels
from rtm_repair_memodayloopfit_timing import audit


def report():
    panel, bank, seal, flags, cost = map(m.read, (9737, 9738, 9744, 9746, 9747))
    labels = _labels(panel["index"], 973701).reshape(16, 16, 2)
    rows = [
        audit(
            m.read(9742 + i),
            seal["indices"],
            seal["scores"][i],
            bank["truth"],
            labels,
            flags["hooks"][i],
            flags["internal"][i],
        )
        for i in range(2)
    ]
    out = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
    if out.keys() != cost.keys():
        raise ValueError("Inconsistent cost keys")
    for k, v in out.items():
        if k == "p95Ms":
            np.testing.assert_allclose(cost[k], v, atol=1e-12, rtol=1e-12, strict=True)
        else:
            np.testing.assert_array_equal(cost[k], v, strict=True)
    return m.meta(
        9748,
        [9737, 9738, 9742, 9743, 9744, 9746, 9747],
        "Independent verification including exact cost ratios and measured answer alignment.",
    ), {"reproduced": np.asarray(True), **out}


if __name__ == "__main__":
    m.io.save(m.file(9748, "check"), *report())
