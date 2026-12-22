"""R7669. Compare paired contrast accuracy, invariance and final choices."""

import numpy as np
import rtm_repair_memoorbit_policy as p
from rtm_repair_memobind_score import holm
from rtm_repair_memonumeric_score import signs

io, PINS = p.io, p.PINS
LOCK = "3a0765c85df24246a662cab544a38219887390b0e4660cc25677597def4c62ed"
COMMIT = "4e7d8c7e87fc9a6cda05f2155a30ffc92d3d73d5"
DEST = p.file(7669, "score")


def evaluate(z):
    v = z["vote"]
    if v.shape != (5, 2, 64, 8, 4, 18) or not np.isin(v, (-1, 0, 1)).all():
        raise ValueError("Incomplete paired display votes")
    aligned = (v * signs().reshape(1, 1, 64, 8, 4, 1)).reshape(5, 2, 16, 4, 2, 4, 4, 18)
    groups = (1 + aligned.mean((3, 4, 5, 6))) / 2
    expected = groups.mean(2)
    domain = groups.reshape(5, 2, 2, 8, 18).mean(3)
    language = (1 + aligned.mean((2, 3, 5, 6))) / 2
    inconsistent = (np.ptp(aligned, axis=5) > 0).mean((2, 3, 4, 5))
    if inconsistent[-1].any() or (groups[..., 11:14] != 0.5).any():
        raise ValueError("Invalid sign normalization or memory dependence")
    control = np.stack(
        [groups[0, ..., 0], *[groups[1, ..., k] for k in [5, 7, 17]]], axis=-1
    )
    delta = groups[1, ..., :1] - control
    flip = 1 - 2 * ((np.arange(65536)[:, None] >> np.arange(16)) & 1)
    raw = (abs(flip @ delta) >= abs(delta.sum(1))[:, None]).mean(1)
    adjusted = holm(raw)
    gain = delta.mean(1)
    retain = (
        (gain[:, 0] >= 0.01)
        & (inconsistent[1, :, 0] <= 0.5 * inconsistent[0, :, 0])
        & ((domain[1, :, :, 0] - domain[0, :, :, 0]) >= -0.01).all(1)
        & (expected[1, :, 14] >= expected[0, :, 14])
    )
    direct = retain.all() and np.min(gain[:, 1:]) >= 0.02 and np.max(adjusted) <= 0.05
    return {
        "groups": groups,
        "expected": expected,
        "language": language,
        "domain": domain,
        "inconsistent": inconsistent,
        "p": raw,
        "adjusted": adjusted,
        "gain": gain,
        "retain": retain,
        "direct": np.array(direct),
    }


def report():
    if LOCK != PINS[7668]:
        raise ValueError("Changed paired votes")
    return {
        "run": 7669,
        "registration": p.REG,
        "sources": [LOCK],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "Original, simultaneous flip, left, right and all four. Compare simultaneous flip to original, combined features, side product and numeric priority over the same displays.",
    }, evaluate(io.load(p.DEST, LOCK))


if __name__ == "__main__":
    io.save(DEST, *report())
