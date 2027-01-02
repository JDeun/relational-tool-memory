"""R7662. Compare cheap observations, then reserve a trusted read for one of two tools."""

import numpy as np
import rtm_repair_memonumeric_data as src
from rtm_repair_memodepend_policy import execute

io, PINS = src.io, src.PINS
REG = "a0039de256711b7061a4974419b40fd86abb9c31"
# Old observation error is the high bit. First row favors the repeat.
RISK = np.array([[57, 8, 31, 4], [57, 31, 8, 4]], dtype=np.int64)
SWITCH = np.array([0, 0.1, 0.25, 0.5, 0.75, 1.0])
METHODS = (
    "audit uncertainty",
    "random side",
    "conflict only",
    "always repeat",
    "always old",
    "coin",
    "known source",
)
K = np.arange(-4, 5)


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memoconfirm-{label}.json"


DEST = file(7662, "policy")


def history():
    h = np.array(list(np.ndindex(4, 4, 4, 4)))
    k = (h == 2).sum(1) - (h == 1).sum(1)
    mass = RISK[:, h].prod(-1) @ (k[:, None] == K)
    if not (mass.sum(-1) == 100**4).all():
        raise ArithmeticError("Incomplete audits")
    return mass


def priority(left, right):
    # Only disagreements are eligible for the secondary ranking by confidence.
    if left != right:
        return float(left)
    return 0.5


def decisions():
    use = (1 + np.sign(K)) / 2
    check = np.empty((9, 9, 2, 2))
    for i, j, a, b in np.ndindex(check.shape):
        if a and b:
            check[i, j, a, b] = 0.5 + 0.5 * np.sign(abs(K[j]) - abs(K[i]))
        else:
            check[i, j, a, b] = priority(a, b)
    return {
        "checkLeft": check,
        "repeatChoice": use,
        "historyMass": history(),
        "risk": RISK.copy(),
        "switch": SWITCH.copy(),
        "names": np.array(METHODS),
    }


def observations(d, items):
    # Collect both possible histories and both actual rechecks on past arguments.
    repeat = execute(items)
    trusted = execute(items)
    if (
        not np.array_equal(repeat, trusted)
        or not np.array_equal(trusted, d["runs"][:, :, 0])
        or np.any(trusted[:, :, 1] == trusted[:, :, 2])
    ):
        raise ValueError("Past intervention did not resolve the competing rules")
    # A selector sees only the indexed event and equality bit, never a true rule.
    events = np.empty((2, 4, 64, 2, 3), dtype=repeat.dtype)
    for world, error in np.ndindex(2, 4):
        events[world, error, ..., 0] = d["runs"][:, :, 0, 1 + (world ^ (error >> 1))]
        events[world, error, ..., 1] = repeat[:, :, 1 + (world ^ (error & 1))]
        events[world, error, ..., 2] = trusted[:, :, 1 + world]
    conflict = events[..., 0] != events[..., 1]
    np.testing.assert_array_equal(
        conflict,
        np.broadcast_to(np.array([0, 1, 1, 0])[None, :, None, None], conflict.shape),
    )
    return events


def report():
    d = io.load(src.DEST, PINS[7656])
    return {
        "run": 7662,
        "registration": REG,
        "sources": [PINS[7656]],
        "layout": "Four independent paired audits per source. Historical score ranges from -4 to 4. Check left indexed by left and right scores and disagreement flags. Reference interventions on old arguments only, with both potential responses materialized.",
    }, dict(**decisions(), events=observations(d, src.factories()))


if __name__ == "__main__":
    io.save(DEST, *report())
