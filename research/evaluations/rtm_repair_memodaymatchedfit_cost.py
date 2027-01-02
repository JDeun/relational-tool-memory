"""R9711. Measure the matched wall, CPU and GPU resource tradeoff."""

import numpy as np
import rtm_repair_memodaymatchedfit_data as m
from rtm_repair_memodayhinge_cost import compare, schedule


def report():
    recorded, policy, checks = m.prev.read(9695), m.read(9708), m.read(9710)
    plan = schedule(recorded["indices"])
    for k, v in plan.items():
        np.testing.assert_array_equal(recorded[k], v, strict=True)
    flags = [checks[k] for k in ("hooks", "retained", "internal")]
    grid = policy["scores"]
    if grid.shape != (2, 15, 3, 3, 16, 16) or any(
        x.shape != (2,) or x.dtype != np.bool_ for x in flags
    ):
        raise ValueError("Expected both models and verified boolean decisions")
    rows = [
        compare(m.read(9706 + i), plan, grid[i], *(v[i] for v in flags))
        for i in range(2)
    ]
    return m.meta(
        9711,
        [9695, 9706, 9707, 9708, 9710],
        "Model by merged, pair, X, Z, plainX, plainZ, post. Median of five wall and CPU totals, linear p95 over 640 wall batches, maximum added bytes. Raw comparisons against pair, X, Z require at least 10% lower wall time and no higher peak. Saves requires retention against pair and wins requires internal superiority against both learned baselines. Both require valid measurements and hooks.",
    ), {k: np.stack([r[k] for r in rows]) for k in rows[0]}


if __name__ == "__main__":
    m.io.save(m.file(9711, "cost"), *report())
