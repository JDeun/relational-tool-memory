"""R7894. Accept a noisy recheck only when it has fewer independent audit errors."""

import numpy as np
import rtm_repair_memoprecise_data as src
from rtm_repair_memoreviseorder_policy import RATES, law

io, PINS = src.io, src.PINS
REG = "7a964897cfc303fdb7e4ae95dc222972d53c378a"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memopreciseaudit-{label}.json"


DEST = file(7894, "policy")
ERROR = np.array([0, 0.10, 0.25, 0.45])
NAMES = (
    "conditional last",
    "always last",
    "ignore",
    "conditional same position",
    "conditional reliability order",
    "always reliability order",
)


def branches(i, j, k):
    if not all(0 <= x <= 12 for x in (i, j, k)):
        raise ValueError("Expected errors in twelve audits")
    actions = np.zeros((6, 3, 2))
    for asked, prob in [
        (1, float(i > j) + 0.5 * (i == j)),
        (2, float(i < j) + 0.5 * (i == j)),
    ]:
        if prob == 0:
            continue
        accepted = asked if k < max(i, j) else 0
        for policy, slot in enumerate((accepted, asked, 0, accepted, accepted, asked)):
            if policy >= 4:
                a = k if slot == 1 else i
                b = k if slot == 2 else j
                rev = float(a < b) + 0.5 * (a == b)
            else:
                rev = float(policy <= 1 and slot == 1)
            actions[policy, slot] += prob * np.array([1 - rev, rev])
    return actions


def policy():
    table = np.array([branches(i, j, k) for i, j, k in np.ndindex(13, 13, 13)])
    weight = np.einsum(
        "ia,ja,kb->abijk", law(12, RATES[:, 0]), law(12, RATES[:, 1]), law(12, ERROR)
    )
    action = (weight.reshape(20, -1) @ table.reshape(len(table), -1)).reshape(
        5, 4, 6, 3, 2
    )
    np.testing.assert_allclose(action.sum((-1, -2)), 1, atol=1e-12, rtol=0)
    return {"action": action, "rates": RATES, "error": ERROR}


def report():
    return {
        "run": 7894,
        "registration": REG,
        "sources": [PINS[7891]],
        "policies": NAMES,
        "layout": "Original rates, new error, policy, replacement (none, earlier, later), swap. One verification request. Source audits independent.",
    }, policy()


if __name__ == "__main__":
    io.save(DEST, *report())
