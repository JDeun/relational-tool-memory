"""R6444. Direct joint enumeration of all observable history pairs."""

import numpy as np
import rtm_repair_source_route as route

src = route.src
PINS = src.PINS
io = src.io
DEST = src.file(6444, "check")


def joint(m, d, s):
    valid = m > 0
    m, d, s = m[valid], d[valid], s[valid]
    total = np.zeros(6)
    for j in range(0, len(m), 64):
        block = slice(j, j + 64)
        left = d[block, None] * m
        right = m[block, None] * d
        x = s[block, None]
        total += (
            np.array(
                [
                    abs(left - right).sum(),
                    abs(left + right).sum(),
                    (abs(left) + abs(right)).sum(),
                    (x * left + s * right).sum(),
                    (-s * left - x * right).sum(),
                    (m[block, None] * m).sum() * 2,
                ]
            )
            / 2
        )
    return total


def report():
    w = io.load(src.DEST, PINS[6441])
    b = io.load(route.bound.DEST, PINS[6442])
    r = io.load(route.DEST, PINS[6443])
    values = np.stack(
        [joint(m, d, w["sign"]) for m, d in zip(w["mass"], w["delta"], strict=True)]
    )
    est = values[:, [0, 1, 1, 2, 3]]
    est[:, 2] = values[:, :2].max(1)
    # Identical observable histories with the same hidden direction. For
    # shared sign maximization the opposite topic signs give sum, not difference.
    d = w["delta"]
    shared = np.maximum(abs(d - d).sum(1), abs(d + d).sum(1)) / 2
    routed = abs(d).sum(1)
    value = 0.61375 + 0.21375 * (
        r["focus"][..., None] * values[:, 3]
        + (1 - r["focus"][..., None]) * values[:, 4]
    )
    errors = np.array(
        [
            abs(est - b["edge"]).max(),
            abs(values[:, 4]).max(),
            abs(values[:, 5] - 1).max(),
            abs(shared - routed).max(),
            abs(value - r["rate"]).max(),
        ]
    )
    np.testing.assert_allclose(errors, 0, rtol=0, atol=1e-12)
    return {
        "run": 6444,
        "registration": src.REG,
        "sources": [PINS[n] for n in (6441, 6442, 6443)],
        "layout": "Enumerated edges for same, opposite, unrestricted, frozen, mistaken source and total mass. Duplicated observations check the shared direction case. Errors include held reader scores.",
    }, {
        "joint": values,
        "duplicated": shared,
        "errors": errors,
        "pairs": (w["mass"] > 0).sum(-1) ** 2,
    }


if __name__ == "__main__":
    io.save(DEST, *report())
