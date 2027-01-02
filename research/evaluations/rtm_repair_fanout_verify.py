"""R6732. Replay each intervention and both sets of routing assumptions."""

from itertools import product

import numpy as np
import rtm_repair_fanout_audit as audit
import rtm_repair_fanout_score as score
import rtm_repair_switchboard_verify as old

src = score.src
io, PINS = src.io, src.PINS
DEST = src.file(6732, "verify")


def alternative():
    """Check the second panel independently, including the order of random draws."""
    rows = list(product(range(4), repeat=4))

    def crossed(m):
        return any(col % 2 != index % 2 for index, col in enumerate(m))

    pools = [
        [m for m in rows if len(set(m)) == 4 and crossed(m)],
        [m for m in rows if sum(i != j for i, j in enumerate(m)) == 1],
        [m for m in rows if len(set(m)) == 2 and crossed(m)],
        [m for m in rows if len(set(m)) == 1],
    ]
    rng = np.random.default_rng(672903)
    identity = np.broadcast_to(np.arange(4), (6, 12, 4))
    return np.stack(
        [identity, *[np.asarray(p)[rng.integers(len(p), size=(6, 12))] for p in pools]]
    )


def verify(w, u, z, stress):
    baseline = old.check(w, u, alternative=alternative() if stress else None)
    check = audit.check(w["seen"], u["flip"][2], u["reply"][2], u["large"], u["prior"])
    np.testing.assert_array_equal(check["mismatch"], 0)
    np.testing.assert_array_equal(baseline["paid"], 96)
    key = z["key"]
    np.testing.assert_array_equal(
        z["exact"], np.concatenate((u["codes"][2], u["large"]), 0) == key
    )
    for name in ("fixed", "bad"):
        np.testing.assert_array_equal(z[name], u[name] == key)
    np.testing.assert_array_equal(z["exact"][-2:], z["fixed"])
    np.testing.assert_array_equal(u["bad"][..., :37, :], u["large"][..., :37, :])
    return {**baseline, **check}


def report():
    a = io.load(src.DEST, PINS[6729])
    b = io.load(score.pred.DEST, PINS[6730])
    c = io.load(score.DEST, PINS[6731])
    out = [
        verify(*(src.unpack(z, j) for z in (a, b, c)), stress=j == 1) for j in (0, 1)
    ]
    return {
        "run": 6732,
        "registration": src.REG,
        "freeze": PINS[6730],
        "sources": [PINS[k] for k in (6729, 6730, 6731)],
        "layout": "Panel-specific budget and previous joint state errors, disagreement counts from independent replay of all decisions for uniform and structured priors.",
    }, {k: np.stack([x[k] for x in out]) for k in out[0]}


if __name__ == "__main__":
    io.save(DEST, *report())
