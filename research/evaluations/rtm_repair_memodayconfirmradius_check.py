"""R9725. Independently rebuild timing arrays from the four capture blocks."""

import numpy as np
import rtm_repair_memodayconfirmradius_data as m
from rtm_repair_memodayhinge_check import audit, reconstruct, same


def report():
    steps, order = reconstruct(m.read(9718))
    grid, flags, cost = map(m.read, (9721, 9723, 9724))
    raws = [m.read(n) for n in (9719, 9720)]
    out = {}
    for first, type_name in (("old_", "original"), ("", "matched")):
        for suffix, tag in (("", ""), ("odd_", "Odd")):
            prefix = type_name + tag + "_"
            rows = []
            for i, raw in enumerate(raws):
                data = {
                    k: raw[(first if k in ("scores", "ns") else "") + suffix + k]
                    for k in ("ns", "scores", "order", "steps")
                }
                checks = [
                    flags[prefix + k][i]
                    for k in ("hooks", "retained", "both" if tag else "internal")
                ]
                rows.append(
                    audit(data, steps, order, grid[prefix + "scores"][i], *checks)
                )
            for k in rows[0]:
                key = prefix + k
                out[key] = np.stack([r[k] for r in rows])
                if k == "p95Ms":
                    np.testing.assert_allclose(
                        out[key], cost[key], atol=1e-12, rtol=1e-12, strict=True
                    )
                else:
                    same(out[key], cost[key], strict=True)
    if cost.keys() != out.keys():
        raise ValueError("Unexpected timing result keys")
    return m.meta(
        9725,
        [9718, 9719, 9720, 9721, 9723, 9724],
        "Independent raw replay for original and matched coefficients, each with and without the odd projection.",
    ), {"reproduced": np.asarray(True), **out}


if __name__ == "__main__":
    m.io.save(m.file(9725, "check"), *report())
