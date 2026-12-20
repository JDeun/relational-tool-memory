"""R6325. Stress the selective rule on the development and new joint rates."""

import numpy as np
import rtm_repair_fifth_switch as switch
import rtm_repair_fifth_transfer as transfer

dep = switch.dep
io = dep.io
PINS = dep.PINS
DEST = dep.policy.file(6325, "budget")


def report():
    a = io.load(dep.DEST, PINS[6321])
    t = io.load(switch.DEST, PINS[6324])
    # For a fixed rule the first-observation mass does not depend on joint
    # rate; the remaining loss varies affinely between the two endpoints.
    ends = np.stack([a["rates"][:, :, [0, 3], 3], a["byCount"][:, :, [0, 3], 5]], -2)
    q = t["rates"][None, None, :, None, None] * 8
    values = (1 - q) * ends[:, :, 0:1] + q * ends[:, :, 1:2]
    weights = t["probability"].T[None, None, :, :, None]
    switched = (1 - weights) * values[:, :, :, 0:1] + weights * values[:, :, :, 1:2]
    full = np.concatenate([values, switched], axis=-2)
    np.testing.assert_allclose(
        full[:, :, :4, 0], a["rates"][:, :, :, 3], rtol=0, atol=1e-12
    )
    np.testing.assert_allclose(
        full[:, :, :4, 1], a["byCount"][:, :, :, 5], rtol=0, atol=1e-12
    )
    avg = full.mean(-1)
    checks = []
    for j in (2, 3):
        alloc = a["rates"].copy()
        alloc[:, :, :, 5] = full[:, :, :4, j]
        repeated = transfer.checks(alloc)["new"]
        novel = avg[:, :, 4:, j]
        better = novel.mean(-1) > avg[:, :, 4:, 0].mean(-1)
        safe = (novel >= a["rates"][:, :, 0, 0].mean(-1)[..., None] - 1e-12).all(-1)
        checks.append(np.concatenate([repeated, np.stack([better, safe], -1)], -1))
    checks = np.stack(checks, 2)
    return {
        "run": 6325,
        "registration": switch.REG,
        "sources": [PINS[6321], PINS[6324]],
        "rules": ["fixed", "alwaysHigh", "bothOnly", "fullCounts"],
        "layout": "Model, seed, rate, priority rule and environment. Checks by model, seed, switch rule then four existing and two transfer criteria.",
    }, {"values": full, "average": avg, "checks": checks, "passed": checks.all(-1)}


if __name__ == "__main__":
    io.save(DEST, *report())
