"""R7594. Tight finite-panel bounds for mixtures of three or five fixed actions."""

import numpy as np
import rtm_repair_memorange_policy as p

io, PINS = p.io, p.PINS
DEST = p.file(7594, "score")
LOCK = "57440c94ef79200f7ceb1479f623ae6d2b559dfc5f4393cb7d10823022b13adc"
COMMIT = "f5132166f7594cb6d7add6f944d5ea2abf7d51b9"
UNIT = 5 * 4 * 20**10
DEN = 4 * UNIT * 256


def joint(z):
    if (
        not np.array_equal(z["rates"], p.audit.RATES)
        or not np.array_equal(z["mass"], p.audit.pmf())
        or not np.array_equal(z["groups"], np.arange(32).reshape(4, 8).T)
    ):
        raise ValueError("Changed audit model")
    law = np.zeros((81, 2, 2), np.int64)
    for i, (a, b) in enumerate(np.rint(20 * z["rates"]).astype(int)):
        for j, (l, r, prior) in enumerate(((a, b, 3), (b, a, 1))):
            obs = np.outer([20 - l, l], [20 - r, r])
            law += prior * z["mass"][i, j].reshape(81, 1, 1) * obs
    np.testing.assert_equal(law.sum(), UNIT)
    return law


def maximize(v, tilt):
    # For the same observed pair the second truth reverses BOTH error bits.
    # The action-dependent term in twice the expected credit is tilt * vote.
    # A random mixture is bounded by its best deterministic action.
    pooled = v.sum(axis=(2, 3), dtype=np.int64).reshape(2, 2, 4, -1)
    score = tilt.reshape(81, 4) @ pooled
    shared = score.max(-1).sum(-1)
    high = v.max(-1).sum(axis=(2, 3), dtype=np.int64)
    low = v.min(-1).sum(axis=(2, 3), dtype=np.int64)
    positive = np.maximum(tilt, 0).sum(0)
    negative = np.minimum(tilt, 0).sum(0)
    local = (positive * high + negative * low).sum((-1, -2))
    return np.stack([shared, local], -1), score.argmax(-1)


def evaluate(z, ref):
    v = z["actions"]
    if (
        v.shape != (2, 2, 32, 8, 2, 2, 5)
        or v.dtype.kind != "i"
        or not np.isin(v, (-1, 0, 1)).all()
    ):
        raise ValueError("Invalid action set")
    law = joint(z)
    tilt = law - law[:, ::-1, ::-1]
    (small, mark), (large, wide) = [maximize(v[..., :k], tilt) for k in (3, 5)]
    free = abs(tilt).sum() * 256
    excess = np.stack([small, large], -2)
    if (
        np.any(large < small)
        or np.any(excess[..., 1] < excess[..., 0])
        or np.any(excess > free)
    ):
        raise ValueError("Nonmonotone bounds")
    ceiling = 0.5 + excess / DEN
    target = ref["mix"][:, 10]
    if (
        not np.isfinite(target).all()
        or (ceiling[:, 0, 0, 0] + 1e-12 < ref["mix"][:, 0]).any()
    ):
        raise ValueError("Bound below a feasible rule")
    gap = ceiling - target[:, None, None, None]
    return {
        "ceiling": ceiling,
        "free": np.array(0.5 + free / DEN),
        "excess": excess,
        "base": target,
        "gap": gap,
        "parity": gap >= -1e-12,
        "twoPoints": gap >= 0.02 - 1e-12,
        "commonThree": mark,
        "commonFive": wide,
    }


def report():
    if LOCK != PINS[7593]:
        raise ValueError("Changed actions")
    ref = io.load(p.audit.file(7591, "score"), PINS[7591])
    return {
        "run": 7594,
        "registration": p.REG,
        "sources": [LOCK, PINS[7591]],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "Ceilings by model, shift/full, three/five actions and common/specific policy. The common policy depends only on four counts. The specific policy may distinguish each observed pair and prompt, but never sees the latent truth.",
    }, evaluate(io.load(p.DEST, LOCK), ref)


if __name__ == "__main__":
    io.save(DEST, *report())
