"""R6510. Cross impact and conflict priority under per-request matched budgets."""

import numpy as np
import rtm_repair_allocation_policy as p

prev = p.prev
io = p.io
PINS = p.PINS
DEST = p.file(6510, "score")
COMPS = ((0, 1), (2, 0), (2, 3))


def compare(values):
    # Model, error, policy, seed, reader, group, metric.
    internal = values[:, 2, :, :, 0]
    diff = np.stack([internal[:, a] - internal[:, b] for a, b in COMPS], 1)
    criteria = np.stack(
        [diff[..., 0] >= 0.001 - 1e-12, diff[..., 1] <= 0.001 + 1e-12], -1
    )
    return diff, criteria


def report():
    k, u, sign, c = prev.core.inputs()
    s = io.load(p.DEST, PINS[6509])
    old = io.load(prev.DEST, PINS[6505])
    z = np.stack(
        [
            prev.sweep(
                sign[m], k["gate"][m, 0], k["off"][m], u["topic"], c, s["inspect"][m]
            )
            for m in range(2)
        ]
    )
    np.testing.assert_allclose(z[:, :, 0], old["values"][:, :, 0], atol=1e-12, rtol=0)
    cost_error = abs(z[..., 2:] - z[:, :, :1, ..., 2:])
    np.testing.assert_allclose(cost_error, 0, atol=1e-12, rtol=0)
    diff, criteria = compare(z)
    margins = prev.verdict(z)["margins"]
    unique = (margins >= np.array([0.03, 0.01, 0.01]) - 1e-12).all(-1)
    return {
        "run": 6510,
        "registration": p.REG,
        "sources": [PINS[i] for i in (6441, 6462, 6466, 6469, 6470, 6498, 6505, 6509)],
        "rules": p.RULES,
        "pairs": COMPS,
        "layout": "R6505 values with four matched policies. Differences at 40 percent damage for the learned internal action in order impact minus constant, combined minus impact, combined minus constant with conflict. Criteria: action and report protection.",
    }, {
        "values": z,
        "maxCostError": np.array(cost_error.max()),
        "diff": diff,
        "criteria": criteria,
        "margins": margins,
        "unique": unique,
    }


if __name__ == "__main__":
    io.save(DEST, *report())
