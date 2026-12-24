"""R9712. Verify the matched wall, CPU and GPU resource tradeoff."""

import numpy as np
import rtm_repair_memodaymatchedfit_data as m
from rtm_repair_memodayhinge_check import audit, reconstruct, same


def report():
    steps, order = reconstruct(m.prev.read(9695))
    grid = m.read(9708)["scores"]
    checks, measured = m.read(9710), m.read(9711)
    flags = [checks[k] for k in ("hooks", "retained", "internal")]
    if grid.shape != (2, 15, 3, 3, 16, 16) or any(
        x.shape != (2,) or x.dtype != np.bool_ for x in flags
    ):
        raise ValueError("Missing model or audit flag")
    rows = [
        audit(m.read(9706 + i), steps, order, grid[i], *(v[i] for v in flags))
        for i in range(2)
    ]
    if measured.keys() != rows[0].keys():
        raise ValueError("Unexpected timing result keys")
    replay = {k: np.stack([row[k] for row in rows]) for k in measured}
    for k, v in replay.items():
        if k == "p95Ms":
            np.testing.assert_allclose(
                measured[k], v, rtol=1e-12, atol=1e-12, strict=True
            )
        else:
            same(measured[k], v, strict=True)
    return m.meta(
        9712,
        [9695, 9706, 9707, 9708, 9710, 9711],
        "Independent site replay and score restoration, median trial sums, exact rational p95 interpolation and gated pair and learned direct comparisons.",
    ), {"reproduced": np.asarray(True), **replay}


if __name__ == "__main__":
    m.io.save(m.file(9712, "check"), *report())
