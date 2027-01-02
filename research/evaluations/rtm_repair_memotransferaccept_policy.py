"""R7972. Decide whether to accept one noisy recheck before the return arrives."""

import numpy as np
import rtm_repair_memotransfercheck_data as src
from rtm_repair_memoseparatecheck_score import _collisions
from rtm_repair_memoseparatelearn_fit import _features
from rtm_repair_memoseparatelearn_policy import inputs

io, PINS = src.io, src.PINS
REG = "7ea6b5d53bcbf735de7c3cc3dc908ec6ad434e15"


def file(n, label):
    return (
        io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memotransferaccept-{label}.json"
    )


DEST = file(7972, "policy")
NAMES = (
    "learned",
    "always",
    "never",
    "audit",
    "ridge accepts",
    "ridge selects and accepts",
    "ridge selects and audit accepts",
)
ERROR = np.array([0, 0.10, 0.25, 0.45])


def benefit(features, weights):
    if weights.shape != (2, 2, 14) or not np.isfinite(weights).all():
        raise ValueError("Need four regressions per reader")
    return np.einsum("...f,srf->...sr", features, weights[..., 1:]) + weights[..., 0]


def decide(prediction, k):
    q = (k + 1) / 14
    return (1 - q) * prediction[..., 0] + q * prediction[..., 1] > 1e-12


def allocate(choice, profile, m, w):
    if choice.shape != (2, 169, 64, 2, 2, 2, 6) or not np.isin(choice, [0, 1, 2]).all():
        raise ValueError("Invalid old-slot allocation")
    np.testing.assert_array_equal(choice[0, ..., 4], choice[1, ..., 4])
    i, j = np.indices((13, 13)).reshape(2, -1)
    np.testing.assert_array_equal(
        profile, np.where(i - j >= 2, 0, np.where(j - i >= 2, 2, 1))
    )
    pred = np.stack(
        [
            benefit(_features(row[profile], i, j), weights)
            for row, weights in zip(m, w, strict=True)
        ]
    )
    if not np.isfinite(pred).all():
        raise ValueError("Nonfinite prediction")

    def slots(index):
        old = choice[..., index]
        return np.stack((old, 2 - old), -1)

    own = slots(0)
    ridge = slots(4)
    out = np.zeros((2, 169, 13, 64, 2, 2, 2, 7, 2), np.int8)
    for k in range(13):
        yes = decide(pred, k)
        audit = np.stack((i > k, j > k), -1)[:, None, None, None, None, :]
        layer = out[:, :, k]
        layer[..., 0, :] = own * yes[:2]
        layer[..., 1, :] = own
        layer[..., 3, :] = own * audit
        layer[..., 4, :] = own * yes[2]
        layer[..., 5, :] = ridge * yes[2]
        layer[..., 6, :] = ridge * audit
    return out


def policy(dev, z, d, x):
    from rtm_repair_memotransferaccept_fit import fit

    weights = fit(dev, z)
    if weights.shape != (3, 2, 2, 14):
        raise ValueError("Unexpected number of regressions")
    # Linearity of ridge on the same design. The exact-acceptance gap
    # must recover the already fixed old-vs-recent allocation function.
    np.testing.assert_allclose(
        weights[:, 0, 0] - weights[:, 1, 0], d["weights"][:, 0], atol=1e-10, rtol=1e-10
    )
    features, _ = inputs(d, x)
    tickets = allocate(x["choice"], x["profile"], features, weights)
    _collisions(d, tickets.reshape(2, 169 * 13, 64, 2, 2, 2, 14))
    return {"tickets": tickets, "error": ERROR, "weights": weights}


def report():
    return {
        "run": 7972,
        "registration": REG,
        "sources": [PINS[n] for n in (7945, 7948, 7966, 7969)],
        "policies": NAMES,
        "layout": "Accepted tickets out of two, model, audit pair, replacement audit errors, tool, time, two observations, rule and rechecked slot. Unused tickets keep the prior result. Weights by reader, slot, accurate versus inaccurate return and raw coefficient.",
    }, policy(
        io.load(src.baseline.DEST, PINS[7945]),
        io.load(src.baseline.file(7948, "policy"), PINS[7948]),
        io.load(src.DEST, PINS[7966]),
        io.load(src.file(7969, "policy"), PINS[7969]),
    )


if __name__ == "__main__":
    io.save(DEST, *report())
